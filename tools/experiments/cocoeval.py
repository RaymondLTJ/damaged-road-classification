"""Self-contained COCO-style detection evaluator.

Implemented instead of pycocotools so evaluation works in any environment and
is unit-testable. It follows the standard COCO definitions:

* greedy matching in descending score order, IoU >= threshold, highest-IoU
  unmatched ground-truth box per detection;
* precision/recall envelope, 101-point interpolated AP;
* AP averaged over IoU 0.5:0.05:0.95;
* average recall with at most ``max_dets`` detections per image and class.

Crowd/ignore regions do not exist in this dataset, so they are not modelled.
"""

from __future__ import annotations

import numpy as np

from .common import iou_matrix

IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


def _average_precision(tp: np.ndarray, fp: np.ndarray, npos: int) -> tuple[float, float]:
    """Return ``(ap, recall_at_full)`` for one class and one IoU threshold."""
    if npos == 0:
        return float("nan"), float("nan")
    if len(tp) == 0:
        return 0.0, 0.0
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / npos
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    # Make precision monotonically non-increasing to the right (COCO envelope).
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])
    recall_levels = np.linspace(0.0, 1.0, 101)
    interpolated = np.zeros_like(recall_levels)
    for index, level in enumerate(recall_levels):
        candidates = precision[recall >= level]
        interpolated[index] = candidates.max() if candidates.size else 0.0
    return float(interpolated.mean()), float(recall[-1])


def evaluate(
    ground_truth: dict[int, list[tuple[int, tuple[float, float, float, float]]]],
    detections: list[dict],
    *,
    class_names: dict[int, str],
    iou_thresholds: tuple[float, ...] = IOU_THRESHOLDS,
    max_dets: int = 100,
) -> dict:
    """Compute COCO metrics.

    ``ground_truth`` maps an image id to ``(class_id, xyxy)`` pairs.
    ``detections`` is a list of ``{"image_id", "class_id", "score", "box"}``.
    """
    gt_by_image: dict[int, dict[int, list[tuple[float, float, float, float]]]] = {}
    positives: dict[int, int] = {}
    for image_id, entries in ground_truth.items():
        per_class: dict[int, list] = {}
        for class_id, box in entries:
            per_class.setdefault(class_id, []).append(tuple(float(v) for v in box))
            positives[class_id] = positives.get(class_id, 0) + 1
        gt_by_image[image_id] = per_class

    dets_by_image_class: dict[tuple[int, int], list[tuple[float, tuple]]] = {}
    for detection in detections:
        key = (int(detection["image_id"]), int(detection["class_id"]))
        dets_by_image_class.setdefault(key, []).append(
            (float(detection["score"]), tuple(float(v) for v in detection["box"]))
        )
    for key, values in dets_by_image_class.items():
        values.sort(key=lambda item: -item[0])
        dets_by_image_class[key] = values[:max_dets]

    classes = sorted(set(positives) | {int(d["class_id"]) for d in detections})
    per_class: dict[str, dict] = {}
    ap_table = {cls: [] for cls in classes}
    ar_table = {cls: [] for cls in classes}

    for class_id in classes:
        npos = positives.get(class_id, 0)
        image_ids = sorted(set(gt_by_image) | {k[0] for k in dets_by_image_class if k[1] == class_id})
        for threshold in iou_thresholds:
            rows: list[tuple[float, int, bool]] = []  # score, image_id, matched
            for image_id in image_ids:
                gt_boxes = np.asarray(
                    gt_by_image.get(image_id, {}).get(class_id, []), dtype=float
                ).reshape(-1, 4)
                dets = dets_by_image_class.get((image_id, class_id), [])
                if not dets:
                    continue
                det_boxes = np.asarray([box for _, box in dets], dtype=float)
                overlaps = iou_matrix(det_boxes, gt_boxes)
                matched = np.zeros(len(gt_boxes), dtype=bool)
                for index, (score, _) in enumerate(dets):
                    best_iou, best_j = 0.0, -1
                    if overlaps.shape[1]:
                        available = np.where(~matched)[0]
                        if available.size:
                            candidates = overlaps[index, available]
                            position = int(np.argmax(candidates))
                            best_iou = float(candidates[position])
                            best_j = int(available[position])
                    if best_j >= 0 and best_iou >= threshold:
                        matched[best_j] = True
                        rows.append((score, image_id, True))
                    else:
                        rows.append((score, image_id, False))
            rows.sort(key=lambda item: -item[0])
            tp = np.asarray([1.0 if row[2] else 0.0 for row in rows], dtype=float)
            fp = np.asarray([0.0 if row[2] else 1.0 for row in rows], dtype=float)
            ap, recall = _average_precision(tp, fp, npos)
            ap_table[class_id].append(ap)
            ar_table[class_id].append(recall)
        ap_values = np.asarray(ap_table[class_id], dtype=float)
        ar_values = np.asarray(ar_table[class_id], dtype=float)
        per_class[class_names.get(class_id, str(class_id))] = {
            "class_id": class_id,
            "ground_truth_instances": int(npos),
            "ap50": float(ap_values[0]) if ap_values.size else float("nan"),
            "ap75": float(ap_values[5]) if ap_values.size > 5 else float("nan"),
            "ap50_95": float(np.nanmean(ap_values)) if ap_values.size else float("nan"),
            "ar50": float(ar_values[0]) if ar_values.size else float("nan"),
            "ar50_95": float(np.nanmean(ar_values)) if ar_values.size else float("nan"),
        }

    valid = [entry for entry in per_class.values() if entry["ground_truth_instances"] > 0]
    return {
        "iou_thresholds": list(iou_thresholds),
        "max_dets": max_dets,
        "per_class": per_class,
        "map50": float(np.mean([entry["ap50"] for entry in valid])) if valid else float("nan"),
        "map75": float(np.mean([entry["ap75"] for entry in valid])) if valid else float("nan"),
        "map50_95": float(np.mean([entry["ap50_95"] for entry in valid])) if valid else float("nan"),
        "mar50": float(np.mean([entry["ar50"] for entry in valid])) if valid else float("nan"),
        "mar50_95": float(np.mean([entry["ar50_95"] for entry in valid])) if valid else float("nan"),
        "images": len(ground_truth),
        "detections": len(detections),
    }


def match_at_threshold(
    ground_truth: dict[int, list[tuple[int, tuple[float, float, float, float]]]],
    detections: list[dict],
    *,
    iou_threshold: float = 0.5,
    confidence_threshold: float = 0.0,
    max_dets: int = 300,
) -> dict:
    """Greedy matching used by the error analysis (TP/FP/FN accounting).

    Returns per-detection ``status`` in ``{"tp", "localization", "class_confusion",
    "duplicate", "background"}`` plus per-image and aggregate counts.
    """
    gt_by_image: dict[int, list[tuple[int, tuple]]] = {
        image_id: [(int(c), tuple(float(v) for v in box)) for c, box in entries]
        for image_id, entries in ground_truth.items()
    }
    det_by_image: dict[int, list[dict]] = {}
    for detection in detections:
        if float(detection["score"]) < confidence_threshold:
            continue
        det_by_image.setdefault(int(detection["image_id"]), []).append(detection)
    for values in det_by_image.values():
        values.sort(key=lambda item: -float(item["score"]))
        del values[max_dets:]

    counts = {"tp": 0, "localization": 0, "class_confusion": 0, "duplicate": 0, "background": 0,
              "fn": 0}
    fn_by_class: dict[int, int] = {}
    per_image: dict[int, dict] = {}

    for image_id in sorted(set(gt_by_image) | set(det_by_image)):
        entries = gt_by_image.get(image_id, [])
        dets = det_by_image.get(image_id, [])
        gt_boxes = np.asarray([box for _, box in entries], dtype=float).reshape(-1, 4)
        gt_classes = np.asarray([cls for cls, _ in entries], dtype=int)
        matched = np.zeros(len(entries), dtype=bool)

        image_counts = {"tp": 0, "fp": 0, "fn": 0}
        for detection in dets:
            det_box = np.asarray([detection["box"]], dtype=float)
            overlaps = iou_matrix(det_box, gt_boxes)[0] if len(gt_boxes) else np.empty(0)
            det_cls = int(detection["class_id"])
            status = "background"
            if overlaps.size:
                same_class = gt_classes == det_cls
                best_same = np.where(same_class)[0]
                best_same_iou = float(overlaps[best_same].max()) if best_same.size else 0.0
                if best_same_iou >= iou_threshold:
                    # Pick the best *unmatched* same-class box and require that
                    # box's own IoU to clear the threshold. Without this check a
                    # detection could be assigned to an unrelated unmatched box.
                    candidates = best_same[~matched[best_same]]
                    if candidates.size:
                        position = int(candidates[np.argmax(overlaps[candidates])])
                        if float(overlaps[position]) >= iou_threshold:
                            matched[position] = True
                            status = "tp"
                        else:
                            status = "duplicate"
                    else:
                        # The only same-class ground truth is already taken.
                        status = "duplicate"
                elif best_same_iou >= 0.1:
                    status = "localization"
                else:
                    other = np.where(~same_class)[0]
                    other_iou = float(overlaps[other].max()) if other.size else 0.0
                    if other_iou >= iou_threshold:
                        status = "class_confusion"
                    else:
                        status = "background"
            counts[status] += 1
            image_counts["tp" if status == "tp" else "fp"] += 1
            detection["status"] = status

        for position in np.where(~matched)[0]:
            fn_by_class[int(gt_classes[position])] = fn_by_class.get(int(gt_classes[position]), 0) + 1
        image_fn = int((~matched).sum())
        counts["fn"] += image_fn
        image_counts["fn"] = image_fn
        if dets or entries:
            per_image[image_id] = image_counts

    return {"counts": counts, "fn_by_class": fn_by_class, "per_image": per_image,
            "detections": detections}
