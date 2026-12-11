"""Unit tests for the merge/NMS and COCO AP logic (no GPU, no model needed)."""

from __future__ import annotations

import numpy as np
import pytest

from tools.experiments.cocoeval import evaluate, match_at_threshold
from tools.experiments.common import classwise_nms, iou_xyxy, nms
from tools.experiments.taxonomy import (
    NATIVE_TO_TARGET,
    collapse,
    names_to_ids,
)


def test_iou_identical_boxes() -> None:
    assert iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_iou_half_overlap() -> None:
    # Intersection 5x10=50; union 100+100-50=150.
    assert iou_xyxy((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_nms_keeps_highest_score() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    scores = np.array([0.9, 0.8, 0.7])
    kept = nms(boxes, scores, 0.5)
    assert kept.tolist() == [0, 2]


def test_classwise_nms_does_not_cross_suppress() -> None:
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=float)
    scores = np.array([0.9, 0.8])
    classes = np.array([0, 1])
    kept = classwise_nms(boxes, scores, classes, 0.5)
    assert sorted(kept.tolist()) == [0, 1]


def test_names_to_ids_accepts_native_and_target_names() -> None:
    native = {i: name for i, name in enumerate(
        ["longitudinal", "lateral", "alligator", "pothole", "others"]
    )}
    assert names_to_ids(native) == NATIVE_TO_TARGET
    assert names_to_ids({0: "crack", 1: "pothole"}) == {0: 0, 1: 1}


def test_names_to_ids_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        names_to_ids({0: "banana"})


def test_collapse_merges_subtypes_and_drops_others() -> None:
    boxes = np.array(
        [
            [0, 0, 100, 20],     # longitudinal, nearly the same crack
            [0, 0, 100, 22],     # lateral, duplicate after merge
            [200, 200, 260, 260],  # pothole
            [400, 400, 460, 460],  # others -> dropped
        ],
        dtype=float,
    )
    scores = np.array([0.9, 0.8, 0.7, 0.99])
    native = np.array([0, 1, 3, 4])
    out_boxes, out_scores, out_classes = collapse(
        boxes, scores, native, NATIVE_TO_TARGET, nms_iou=0.5
    )
    assert out_classes.tolist() == [0, 1]
    assert out_scores.tolist() == pytest.approx([0.9, 0.7])
    assert out_boxes.shape == (2, 4)


def test_collapse_preserves_distinct_cracks() -> None:
    boxes = np.array([[0, 0, 100, 20], [0, 40, 100, 60]], dtype=float)
    scores = np.array([0.9, 0.8])
    native = np.array([0, 2])
    _, _, classes = collapse(boxes, scores, native, NATIVE_TO_TARGET, nms_iou=0.5)
    assert classes.tolist() == [0, 0]


def test_cocoeval_perfect_predictions() -> None:
    gt = {1: [(0, (0, 0, 10, 10))], 2: [(1, (0, 0, 10, 10))]}
    dets = [
        {"image_id": 1, "class_id": 0, "score": 0.9, "box": (0, 0, 10, 10)},
        {"image_id": 2, "class_id": 1, "score": 0.8, "box": (0, 0, 10, 10)},
    ]
    result = evaluate(gt, dets, class_names={0: "crack", 1: "pothole"})
    assert result["map50"] == pytest.approx(1.0)
    assert result["map50_95"] == pytest.approx(1.0)
    assert result["mar50"] == pytest.approx(1.0)


def test_cocoeval_no_detections_scores_zero() -> None:
    gt = {1: [(0, (0, 0, 10, 10))]}
    result = evaluate(gt, [], class_names={0: "crack", 1: "pothole"})
    assert result["map50"] == pytest.approx(0.0)
    assert result["per_class"]["crack"]["ground_truth_instances"] == 1


def test_cocoeval_duplicate_detection_does_not_increase_ap() -> None:
    gt = {1: [(0, (0, 0, 10, 10))]}
    dets = [
        {"image_id": 1, "class_id": 0, "score": 0.9, "box": (0, 0, 10, 10)},
        {"image_id": 1, "class_id": 0, "score": 0.8, "box": (0, 0, 10, 10)},
    ]
    result = evaluate(gt, dets, class_names={0: "crack", 1: "pothole"})
    assert result["map50"] == pytest.approx(1.0)
    assert result["per_class"]["crack"]["ap50"] <= 1.0


def test_match_at_threshold_categories() -> None:
    gt = {
        1: [(0, (0, 0, 10, 10))],
        2: [(0, (50, 50, 60, 60))],
        3: [(1, (100, 100, 110, 110))],
    }
    dets = [
        # true positive
        {"image_id": 1, "class_id": 0, "score": 0.9, "box": (0, 0, 10, 10)},
        # localization error: same class, IoU between 0.1 and 0.5
        {"image_id": 2, "class_id": 0, "score": 0.8, "box": (50, 50, 75, 60)},
        # class confusion: correct box, wrong class
        {"image_id": 3, "class_id": 0, "score": 0.7, "box": (100, 100, 110, 110)},
        # background
        {"image_id": 2, "class_id": 1, "score": 0.6, "box": (0, 0, 5, 5)},
    ]
    result = match_at_threshold(gt, dets, iou_threshold=0.5)
    statuses = [d["status"] for d in result["detections"]]
    assert statuses == ["tp", "localization", "class_confusion", "background"]
    assert result["counts"]["tp"] == 1
    assert result["counts"]["fn"] == 2


def test_ground_truth_loading_ignores_disk_cache_files(tmp_path) -> None:
    """Regression: `cache: disk` writes <stem>.npy beside <stem>.jpg and crashed
    evaluation with UnidentifiedImageError on the .npy file."""
    from PIL import Image

    from tools.experiments import error_analysis

    dataset = tmp_path / "datasets" / "yolo"
    splits = tmp_path / "splits"
    (dataset / "images" / "val").mkdir(parents=True)
    (dataset / "labels" / "val").mkdir(parents=True)
    splits.mkdir()
    Image.new("RGB", (32, 32), "gray").save(dataset / "images" / "val" / "10.png")
    (dataset / "images" / "val" / "10.npy").write_bytes(b"\x93NUMPY not an image")
    (dataset / "labels" / "val" / "10.txt").write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    (splits / "val.txt").write_text("10.png\n", encoding="utf-8")

    stems, paths, image_ids, ground_truth = error_analysis._load_ground_truth(
        dataset, "val", splits
    )
    assert stems == ["10"]
    assert paths["10"].name == "10.png"
    assert len(ground_truth[image_ids["10"]]) == 1


def test_match_at_threshold_duplicate() -> None:
    gt = {1: [(0, (0, 0, 10, 10))]}
    dets = [
        {"image_id": 1, "class_id": 0, "score": 0.9, "box": (0, 0, 10, 10)},
        {"image_id": 1, "class_id": 0, "score": 0.8, "box": (0, 0, 10, 10)},
    ]
    result = match_at_threshold(gt, dets, iou_threshold=0.5)
    assert [d["status"] for d in result["detections"]] == ["tp", "duplicate"]


def test_match_at_threshold_does_not_steal_unrelated_ground_truth() -> None:
    """A high IoU with an already-matched box must not mark a distant box matched."""
    gt = {1: [(0, (0, 0, 10, 10)), (0, (500, 500, 510, 510))]}
    dets = [
        {"image_id": 1, "class_id": 0, "score": 0.9, "box": (0, 0, 10, 10)},
        # IoU ~0.65 with the first box (already matched), 0 with the second.
        {"image_id": 1, "class_id": 0, "score": 0.8, "box": (0, 0, 10, 13)},
    ]
    result = match_at_threshold(gt, dets, iou_threshold=0.5)
    assert [d["status"] for d in result["detections"]] == ["tp", "duplicate"]
    assert result["counts"]["fn"] == 1
    assert result["fn_by_class"] == {0: 1}
