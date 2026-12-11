"""Advisory probe for possible missing labels (Stage 1C).

Finds high-confidence predictions that overlap *nothing* in the ground truth and
clusters them per image. A cluster is evidence that something object-like is
there; it is **not** proof of a missing annotation. Ground truth is never
modified, and suspected regions are never fed back as labels automatically.

No independent road-damage detector is used: none is licensed or available for
this dataset, so the check is model self-consistency only.
"""

from __future__ import annotations

import pathlib

import numpy as np

from . import common
from .error_analysis import predict_split
from .taxonomy import names_to_ids

MAX_SHEETS = 40


def _cluster(boxes: list[tuple], scores: list[float], iou_threshold: float) -> list[dict]:
    """Greedy clustering of detections that overlap each other."""
    clusters: list[dict] = []
    assigned = [False] * len(boxes)
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    for index in order:
        if assigned[index]:
            continue
        members = [index]
        assigned[index] = True
        for other in order:
            if assigned[other]:
                continue
            if common.iou_xyxy(boxes[index], boxes[other]) >= iou_threshold:
                members.append(other)
                assigned[other] = True
        x1 = min(boxes[i][0] for i in members)
        y1 = min(boxes[i][1] for i in members)
        x2 = max(boxes[i][2] for i in members)
        y2 = max(boxes[i][3] for i in members)
        clusters.append({
            "box": (x1, y1, x2, y2),
            "members": len(members),
            "max_score": max(scores[i] for i in members),
        })
    return clusters


def run(
    model_path: pathlib.Path | str,
    dataset_dir: pathlib.Path = common.DEFAULT_DATASET_DIR,
    split: str = "val",
    *,
    imgsz: int = 640,
    probe_confidence: float = 0.7,
    min_iou_to_ground_truth: float = 0.10,
    cluster_iou: float = 0.30,
    device: str = "cpu",
    limit: int | None = None,
) -> dict:
    names, ground_truth, detections, collapsed, id_to_stem, inference_seconds = predict_split(
        model_path, dataset_dir, split,
        imgsz=imgsz, conf=probe_confidence, iou_nms=0.7, device=device, limit=limit,
    )
    report_names = {0: "crack", 1: "pothole"} if collapsed else names

    flagged_images: list[dict] = []
    total_candidates = 0
    by_class: dict[str, int] = {name: 0 for name in report_names.values()}
    for image_id, image_detections in sorted(detections.items()):
        gt_boxes = [box for _, box in ground_truth.get(image_id, [])]
        candidates = []
        for detection in image_detections:
            if float(detection["score"]) < probe_confidence:
                continue
            overlaps = [common.iou_xyxy(detection["box"], box) for box in gt_boxes]
            best = max(overlaps, default=0.0)
            if best < min_iou_to_ground_truth:
                candidates.append(detection)
                name = report_names.get(int(detection["class_id"]), str(detection["class_id"]))
                by_class[name] = by_class.get(name, 0) + 1
        if not candidates:
            continue
        total_candidates += len(candidates)
        clusters = _cluster([tuple(d["box"]) for d in candidates],
                            [float(d["score"]) for d in candidates], cluster_iou)
        flagged_images.append({
            "image_id": image_id,
            "stem": id_to_stem.get(image_id),
            "candidate_detections": len(candidates),
            "clusters": len(clusters),
            "max_score": max(float(d["score"]) for d in candidates),
            "clusters_detail": clusters,
        })

    flagged_images.sort(key=lambda entry: -entry["candidate_detections"])
    return {
        "generated_at": common.utc_now(),
        "model": str(model_path),
        "dataset": str(dataset_dir),
        "split": split,
        "imgsz": imgsz,
        "probe_confidence": probe_confidence,
        "min_iou_to_ground_truth": min_iou_to_ground_truth,
        "cluster_iou": cluster_iou,
        "images": len(ground_truth),
        "images_with_candidates": len(flagged_images),
        "candidate_detections": total_candidates,
        "by_class": by_class,
        "flagged_images": flagged_images,
        "advisory": (
            "A flagged region is an unlabelled area the model believes is damage. "
            "It may be a missing label, a false positive, or damage outside the two "
            "target classes. Do not convert these into labels without review."
        ),
    }


def write_contact_sheets(report: dict, dataset_dir: pathlib.Path, split: str,
                         out_dir: pathlib.Path | None = None) -> list[str]:
    """Annotated examples of flagged images, for machine-assisted inspection."""
    from PIL import Image, ImageDraw, ImageFont

    out_dir = out_dir or (common.REPORTS_DIR / "missing_labels" / "sheets")
    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir = dataset_dir / "images" / split
    entries = report["flagged_images"][:MAX_SHEETS]
    if not entries:
        return []

    thumb, columns, padding = 360, 3, 20
    rows = (min(9, len(entries)) + columns - 1) // columns
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:
        font = ImageFont.load_default()

    written: list[str] = []
    for start in range(0, len(entries), 9):
        chunk = entries[start:start + 9]
        sheet = Image.new("RGB", (columns * thumb, rows * (thumb + padding)), "white")
        draw = ImageDraw.Draw(sheet)
        for slot, entry in enumerate(chunk):
            col, row = slot % columns, slot // columns
            x0, y0 = col * thumb, row * (thumb + padding)
            path = image_dir / f"{entry['stem']}.jpg"
            if not path.is_file():
                matches = [candidate for candidate in image_dir.glob(f"{entry['stem']}.*")
                           if candidate.suffix.lower() in common.IMAGE_EXTENSIONS]
                if not matches:
                    continue
                path = matches[0]
            with Image.open(path) as image:
                picture = image.convert("RGB")
                scale = min(thumb / picture.width, thumb / picture.height)
                picture = picture.resize((int(picture.width * scale), int(picture.height * scale)))
            sheet.paste(picture, (x0, y0))
            for cluster in entry["clusters_detail"]:
                x1, y1, x2, y2 = cluster["box"]
                draw.rectangle([(x0 + x1 * scale, y0 + y1 * scale),
                                (x0 + x2 * scale, y0 + y2 * scale)],
                               outline=(220, 0, 0), width=3)
            draw.text((x0 + 4, y0 + thumb - 16),
                      f"{entry['stem']} n={entry['candidate_detections']}", fill="black", font=font)
        path = out_dir / f"probe_{start // 9:03d}.png"
        sheet.save(path)
        written.append(str(path))
    return written
