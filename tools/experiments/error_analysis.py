"""Automated false-positive / false-negative analysis (Stage 1B).

Runs a trained checkpoint over one split and classifies every prediction
against the ground truth. No human inspects images; the output is statistics
plus the identifiers of the worst images.

Outcome definitions (at IoU 0.5, greedy score-ordered matching):

* ``tp``               same class, IoU >= 0.5, unused ground-truth box
* ``localization``     same class, 0.1 <= IoU < 0.5
* ``class_confusion``  IoU >= 0.5 with a ground-truth box of another class
* ``duplicate``        same class, IoU >= 0.5, but that box is already matched
* ``background``       no ground-truth box at IoU >= 0.1
* ``fn``               ground-truth box with no same-class match at IoU >= 0.5
"""

from __future__ import annotations

import dataclasses
import pathlib
import time

import numpy as np

from . import common
from .cocoeval import match_at_threshold
from .taxonomy import collapse_grouped, names_to_ids

AREA_BUCKETS = (
    ("<0.1%", 0.0, 0.001),
    ("0.1-1%", 0.001, 0.01),
    ("1-5%", 0.01, 0.05),
    (">=5%", 0.05, 1.0),
)
ASPECT_BUCKETS = (("<2", 1.0, 2.0), ("2-5", 2.0, 5.0), (">=5", 5.0, 1e9))
CONFIDENCE_BUCKETS = (
    ("0.001-0.05", 0.001, 0.05),
    ("0.05-0.25", 0.05, 0.25),
    ("0.25-0.50", 0.25, 0.50),
    ("0.50-1.00", 0.50, 1.001),
)
SWEEP = [round(float(value), 3) for value in np.concatenate([
    np.arange(0.001, 0.05, 0.005),
    np.arange(0.05, 0.95, 0.025),
])]

# Images per prediction call. Bounds peak memory and gives visible progress on a
# 921-image split without changing any result.
EVAL_CHUNK = 128


def _release_cuda() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def _on_cpu(device) -> bool:
    """Only an explicit CPU target counts; ``""``/``None`` lets Ultralytics pick CUDA."""
    return str(device).strip().lower() == "cpu"


def _translate_oom(exc: BaseException) -> str:
    """Turn a CUDA OOM traceback into something actionable."""
    text = str(exc)
    if not _is_oom(exc):
        return text
    return (
        "CUDA out of memory while scoring. The GPU is usually shared with another "
        "process — check `nvidia-smi` and stop any leftover training kernel, or "
        "restart the runtime — or the evaluation image size is too large for the "
        "free memory. Rerun with `--device cpu` to finish scoring on CPU; the "
        "numbers are identical, only the wall-clock time changes."
    )


@dataclasses.dataclass
class Prediction:
    image_id: int
    class_id: int
    score: float
    box: tuple[float, float, float, float]


def _load_ground_truth(dataset_dir: pathlib.Path, split: str,
                       splits_dir: pathlib.Path = common.DEFAULT_SPLITS_DIR):
    from PIL import Image

    members = common.read_split_list(splits_dir / f"{split}.txt")
    paths = common.image_index(dataset_dir, split)
    stems = [pathlib.Path(name).stem for name in members]
    stems = [stem for stem in stems if stem in paths]
    ground_truth: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
    image_ids: dict[str, int] = {}
    for index, stem in enumerate(stems):
        image_ids[stem] = index
        with Image.open(paths[stem]) as image:
            width, height = image.size
        boxes = common.read_label_file(dataset_dir / "labels" / split / f"{stem}.txt")[0]
        ground_truth[index] = [
            (box.class_id, (box.x1 * width, box.y1 * height,
                            box.x2 * width, box.y2 * height))
            for box in boxes
        ]
    return stems, paths, image_ids, ground_truth


def _predict_paths(model, paths, image_ids: dict[str, int], *, imgsz: int, conf: float,
                   iou_nms: float, max_det: int, device) -> dict[int, list[dict]]:
    """Score ``paths`` in bounded chunks, falling back to CPU on CUDA OOM.

    Two things this has to survive, both seen in practice:

    * ``predict`` inherits the *training* ``batch`` stored in the checkpoint, so
      the warmup step allocates a full training batch. That fails on a GPU that
      is shared with a notebook kernel still holding a trained model.
    * The chunk therefore has to be small, and a chunk that still does not fit
      has to be retried on CPU rather than aborting the run. Scoring on CPU
      computes the same numbers, only slower, so a shared GPU must not cost the
      already-spent training hours.
    """
    raw: dict[int, list[dict]] = {}
    current = device
    start = 0
    while start < len(paths):
        chunk = paths[start:start + EVAL_CHUNK]
        try:
            results = model.predict(
                source=[str(path) for path in chunk],
                imgsz=imgsz,
                conf=conf,
                iou=iou_nms,
                max_det=max_det,
                device=current,
                stream=True,
                verbose=False,
                batch=1,
            )
            for result in results:
                stem = pathlib.Path(result.path).stem
                image_id = image_ids[stem]
                detections: list[dict] = []
                if result.boxes is not None and len(result.boxes):
                    boxes = result.boxes.xyxy.cpu().numpy()
                    scores = result.boxes.conf.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy().astype(int)
                    for box, score, class_id in zip(boxes, scores, classes):
                        detections.append({
                            "image_id": image_id,
                            "class_id": int(class_id),
                            "score": float(score),
                            "box": tuple(float(v) for v in box),
                        })
                raw[image_id] = detections
        except RuntimeError as exc:
            if not _is_oom(exc) or _on_cpu(current):
                raise RuntimeError(_translate_oom(exc)) from exc
            print("  CUDA out of memory; re-scoring this and the remaining images "
                  "on CPU (same numbers, slower)", flush=True)
            _release_cuda()
            try:
                model.to("cpu")
                model.predictor = None  # rebuild the predictor with the new device
            except Exception:
                pass
            current = "cpu"
            continue  # retry the same chunk; partial results are overwritten
        start += len(chunk)
        _release_cuda()
        if len(paths) > EVAL_CHUNK:
            print(f"  scored {min(start, len(paths))}/{len(paths)}", flush=True)
    return raw


def predict_split(
    model_path: pathlib.Path | str,
    dataset_dir: pathlib.Path = common.DEFAULT_DATASET_DIR,
    split: str = "val",
    *,
    imgsz: int = 640,
    conf: float = 0.001,
    iou_nms: float = 0.7,
    max_det: int = 300,
    device: str = "cpu",
    collapse_nms: float = 0.6,
    limit: int | None = None,
    splits_dir: pathlib.Path = common.DEFAULT_SPLITS_DIR,
):
    """Run a checkpoint over one split and return predictions + ground truth."""
    from ultralytics import YOLO

    stems, paths, image_ids, ground_truth = _load_ground_truth(dataset_dir, split, splits_dir)
    if limit:
        stems = stems[:limit]
        ground_truth = {image_ids[s]: ground_truth[image_ids[s]] for s in stems}

    model = YOLO(str(model_path))
    names = {int(k): str(v) for k, v in model.names.items()} if isinstance(
        model.names, dict) else {i: str(v) for i, v in enumerate(model.names)}
    mapping = names_to_ids(names)
    needs_collapse = any(name in common.NATIVE_CLASSES for name in names.values())

    only = [paths[stem] for stem in stems]
    started = time.perf_counter()
    raw = _predict_paths(
        model, only, image_ids,
        imgsz=imgsz, conf=conf, iou_nms=iou_nms, max_det=max_det, device=device,
    )
    inference_seconds = time.perf_counter() - started

    if needs_collapse:
        raw = collapse_grouped(raw, mapping, nms_iou=collapse_nms)

    return (names, ground_truth, raw, needs_collapse,
            {image_ids[s]: s for s in stems}, inference_seconds)


def _bucket(value: float, buckets) -> str:
    for name, low, high in buckets:
        if low <= value < high:
            return name
    return buckets[-1][0]


def analyse_predictions(ground_truth: dict, detections_by_image: dict, *, names: dict[int, str],
                        iou_threshold: float = 0.5, confidence_threshold: float = 0.001) -> dict:
    flat = [dict(detection) for detections in detections_by_image.values()
            for detection in detections]
    matched = match_at_threshold(
        ground_truth, [dict(detection) for detection in flat],
        iou_threshold=iou_threshold, confidence_threshold=confidence_threshold, max_dets=300,
    )
    statuses = matched["detections"]
    counts = dict(matched["counts"])

    per_class = {
        name: {"tp": 0, "localization": 0, "class_confusion": 0, "duplicate": 0,
               "background": 0, "fn": 0}
        for name in names.values()
    }
    per_class.setdefault("crack", per_class.get("crack", {"tp": 0, "localization": 0,
                                                          "class_confusion": 0, "duplicate": 0,
                                                          "background": 0, "fn": 0}))
    for detection in statuses:
        name = names.get(int(detection["class_id"]), str(detection["class_id"]))
        if name in per_class:
            per_class[name][detection["status"]] += 1

    # False negatives per class come from the matcher itself, so the totals
    # agree with the overall count by construction.
    zero = {"tp": 0, "localization": 0, "class_confusion": 0, "duplicate": 0,
            "background": 0, "fn": 0}
    for class_id, count in matched["fn_by_class"].items():
        name = names.get(int(class_id), str(class_id))
        per_class.setdefault(name, dict(zero))
        per_class[name]["fn"] += int(count)

    by_area = {name: {key: 0 for key in per_class["crack"]} for name, _, _ in AREA_BUCKETS}
    by_aspect = {name: {key: 0 for key in per_class["crack"]} for name, _, _ in ASPECT_BUCKETS}
    by_confidence = {name: {key: 0 for key in per_class["crack"]} for name, _, _ in CONFIDENCE_BUCKETS}
    for detection in statuses:
        x1, y1, x2, y2 = detection["box"]
        area = max(0.0, (x2 - x1) * (y2 - y1))
        # Image area is not stored per detection; use the fraction of the
        # larger coordinate span as a monotone proxy is wrong, so use absolute
        # area thresholds scaled by the median image area instead.
        by_area[_absolute_area_bucket(area)][detection["status"]] += 1
        width, height = max(1e-9, x2 - x1), max(1e-9, y2 - y1)
        aspect = max(width, height) / min(width, height)
        by_aspect[_bucket(aspect, ASPECT_BUCKETS)][detection["status"]] += 1
        by_confidence[_bucket(detection["score"], CONFIDENCE_BUCKETS)][detection["status"]] += 1

    # Per-image worst offenders (the matcher already recorded fn per image).
    per_image = {image_id: dict(entry) for image_id, entry in matched["per_image"].items()}
    worst_fp = sorted(per_image.items(), key=lambda item: -item[1]["fp"])[:20]
    worst_fn = sorted(per_image.items(), key=lambda item: -item[1]["fn"])[:20]

    # Proposal recall: did the model find the object at all, ignoring class?
    proposal = {"ground_truth": sum(len(v) for v in ground_truth.values()), "found": 0}
    for image_id, entries in ground_truth.items():
        image_dets = [d for d in statuses if d["image_id"] == image_id]
        for _, box in entries:
            if any(common.iou_xyxy(d["box"], box) >= iou_threshold for d in image_dets):
                proposal["found"] += 1
    proposal["recall"] = proposal["found"] / proposal["ground_truth"] if proposal["ground_truth"] else 0.0

    sweep = []
    for threshold in SWEEP:
        filtered = [d for d in flat if d["score"] >= threshold]
        result = match_at_threshold(ground_truth, [dict(detection) for detection in filtered],
                                    iou_threshold=iou_threshold, confidence_threshold=threshold)
        tp = result["counts"]["tp"]
        fp = result["counts"]["background"] + result["counts"]["localization"] + \
            result["counts"]["class_confusion"] + result["counts"]["duplicate"]
        fn = result["counts"]["fn"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        sweep.append({"confidence": threshold, "tp": tp, "fp": fp, "fn": fn,
                      "precision": precision, "recall": recall,
                      "f1": common.f1(precision, recall)})
    best = max(sweep, key=lambda item: item["f1"]) if sweep else None

    return {
        "iou_threshold": iou_threshold,
        "confidence_threshold": confidence_threshold,
        "counts": counts,
        "per_class": per_class,
        "by_area_px": by_area,
        "by_aspect": by_aspect,
        "by_confidence": by_confidence,
        "per_image": {str(k): v for k, v in per_image.items()},
        "worst_by_false_positives": [
            {"image_id": image_id, **entry} for image_id, entry in worst_fp if entry["fp"]
        ],
        "worst_by_false_negatives": [
            {"image_id": image_id, **entry} for image_id, entry in worst_fn if entry["fn"]
        ],
        "proposal_recall": proposal,
        "sweep": sweep,
        "best_f1": best,
    }


def _absolute_area_bucket(area_px: float) -> str:
    # Computed on native-resolution boxes; thresholds chosen for a 960 px image.
    if area_px < 0.001 * 960 * 960:
        return "<0.1%"
    if area_px < 0.01 * 960 * 960:
        return "0.1-1%"
    if area_px < 0.05 * 960 * 960:
        return "1-5%"
    return ">=5%"


def run(
    model_path: pathlib.Path | str,
    dataset_dir: pathlib.Path = common.DEFAULT_DATASET_DIR,
    split: str = "val",
    *,
    imgsz: int = 640,
    conf: float = 0.001,
    iou_nms: float = 0.7,
    device: str = "cpu",
    limit: int | None = None,
    nms_iou: float = 0.6,
) -> dict:
    names, ground_truth, detections, collapsed, id_to_stem, inference_seconds = predict_split(
        model_path, dataset_dir, split, imgsz=imgsz, conf=conf, iou_nms=iou_nms,
        device=device, collapse_nms=nms_iou, limit=limit,
    )
    # For a five-class model, report under two-class names after collapsing.
    report_names = {0: "crack", 1: "pothole"} if collapsed else names
    analysis = analyse_predictions(ground_truth, detections, names=report_names)
    for key in ("worst_by_false_positives", "worst_by_false_negatives"):
        for entry in analysis[key]:
            entry["stem"] = id_to_stem.get(entry["image_id"])
    analysis.update({
        "generated_at": common.utc_now(),
        "model": str(model_path),
        "dataset": str(dataset_dir),
        "split": split,
        "imgsz": imgsz,
        "images": len(ground_truth),
        "ground_truth_instances": sum(len(v) for v in ground_truth.values()),
        "detections": sum(len(v) for v in detections.values()),
        "inference_seconds": inference_seconds,
        "inference_ms_per_image": 1000.0 * inference_seconds / max(1, len(ground_truth)),
        "model_names": {str(k): v for k, v in names.items()},
        "collapsed_to_two_classes": collapsed,
    })
    return analysis
