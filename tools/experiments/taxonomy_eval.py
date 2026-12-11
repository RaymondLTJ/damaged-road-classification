"""Evaluate any checkpoint against the fixed two-class ground truth.

This is the harness that makes a five-class model comparable to a two-class
model: predictions are merged back to ``crack`` / ``pothole`` (with post-merge
NMS) and scored with a self-contained COCO evaluator on the *same* labels.

It never touches the test split unless asked. Selection is validation-only.
"""

from __future__ import annotations

import pathlib

from . import cocoeval, common
from .error_analysis import analyse_predictions, predict_split


def run(
    model_path: pathlib.Path | str,
    gt_dataset: pathlib.Path = common.DEFAULT_DATASET_DIR,
    split: str = "val",
    *,
    imgsz: int = 640,
    conf: float = 0.001,
    iou_nms: float = 0.7,
    device: str = "cpu",
    limit: int | None = None,
    nms_iou: float = 0.6,
    max_dets: int = 100,
) -> dict:
    """Return COCO metrics plus a best-F1 operating point on ``split``."""
    names, ground_truth, detections, collapsed, id_to_stem, inference_seconds = predict_split(
        model_path, gt_dataset, split, imgsz=imgsz, conf=conf, iou_nms=iou_nms,
        device=device, collapse_nms=nms_iou, limit=limit,
    )
    flat = [dict(detection) for values in detections.values() for detection in values]

    metrics = cocoeval.evaluate(
        ground_truth,
        flat,
        class_names={0: "crack", 1: "pothole"},
        max_dets=max_dets,
    )
    analysis = analyse_predictions(
        ground_truth, detections,
        names={0: "crack", 1: "pothole"},
        iou_threshold=0.5,
        confidence_threshold=conf,
    )

    # Micro precision/recall at the best-F1 threshold, over both classes.
    best = analysis.get("best_f1") or {}
    return {
        "generated_at": common.utc_now(),
        "model": str(model_path),
        "gt_dataset": str(gt_dataset),
        "split": split,
        "imgsz": imgsz,
        "images": metrics["images"],
        "ground_truth_instances": sum(len(v) for v in ground_truth.values()),
        "detections": metrics["detections"],
        "inference_seconds": inference_seconds,
        "inference_ms_per_image": 1000.0 * inference_seconds / max(1, metrics["images"]),
        "model_names": {str(k): v for k, v in names.items()},
        "collapsed_to_two_classes": collapsed,
        "post_merge_nms_iou": nms_iou if collapsed else None,
        "map50": metrics["map50"],
        "map75": metrics["map75"],
        "map50_95": metrics["map50_95"],
        "mar50": metrics["mar50"],
        "mar50_95": metrics["mar50_95"],
        "per_class": metrics["per_class"],
        "precision_at_best_f1": best.get("precision"),
        "recall_at_best_f1": best.get("recall"),
        "f1_at_best_f1": best.get("f1"),
        "best_f1_confidence": best.get("confidence"),
        "proposal_recall": analysis["proposal_recall"],
        "error_counts": analysis["counts"],
        "evaluator": "tools/experiments/cocoeval.py",
    }
