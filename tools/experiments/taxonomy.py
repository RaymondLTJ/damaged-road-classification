"""Taxonomy handling: train on the native five classes, report two.

The application contract is fixed at ``crack`` / ``pothole``. RDDC2024-ID,
however, labels three distinct crack morphologies (``longitudinal``, ``lateral``,
``alligator``) plus ``pothole`` and ``others``. Training on the native classes
removes within-class shape variance; at evaluation and at inference time the
subtypes are merged back into the two application classes.

Merging three crack subtypes can produce several overlapping boxes for one
physical crack, so a per-class NMS pass runs *after* the remap. NMS stays
class-wise: a crack box never suppresses a pothole box.
"""

from __future__ import annotations

import numpy as np

from .common import classwise_nms

# Native id order from RDDC2024-ID's classes.txt.
NATIVE_NAMES: dict[int, str] = {
    0: "longitudinal",
    1: "lateral",
    2: "alligator",
    3: "pothole",
    4: "others",
}

# Target class ids used by the application and by the committed 2-class labels.
TARGET_IDS: dict[str, int] = {"crack": 0, "pothole": 1}

# Native id -> target id. ``others`` is None: it is trained as an auxiliary
# class but never emitted as a crack or a pothole.
NATIVE_TO_TARGET: dict[int, int | None] = {
    0: TARGET_IDS["crack"],   # longitudinal
    1: TARGET_IDS["crack"],   # lateral
    2: TARGET_IDS["crack"],   # alligator
    3: TARGET_IDS["pothole"],
    4: None,
}

# For configs that name classes instead of ids.
NAME_TO_TARGET: dict[str, int | None] = {
    "longitudinal": TARGET_IDS["crack"],
    "lateral": TARGET_IDS["crack"],
    "alligator": TARGET_IDS["crack"],
    "pothole": TARGET_IDS["pothole"],
    "others": None,
}


def names_to_ids(names: dict[int, str]) -> dict[int, int | None]:
    """Translate a model's ``names`` mapping into native-id -> target-id.

    Accepts either the native five-class names or the two-class names, so the
    same code path evaluates both baseline and taxonomy models.
    """
    mapping: dict[int, int | None] = {}
    for class_id, name in names.items():
        lowered = name.strip().lower()
        if lowered in NAME_TO_TARGET:
            mapping[int(class_id)] = NAME_TO_TARGET[lowered]
        elif lowered in TARGET_IDS:
            mapping[int(class_id)] = TARGET_IDS[lowered]
        else:
            raise ValueError(f"unknown class name {name!r} in model names {names}")
    return mapping


def collapse(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    mapping: dict[int, int | None],
    *,
    nms_iou: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remap predictions to the two application classes and run post-merge NMS.

    Inputs are ``(n, 4)`` xyxy boxes, ``(n,)`` scores and ``(n,)`` native class
    ids. Returns the filtered arrays in descending score order.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    class_ids = np.asarray(class_ids, dtype=int).reshape(-1)
    if not (len(boxes) == len(scores) == len(class_ids)):
        raise ValueError("boxes, scores and class_ids must have the same length")

    keep_rows: list[int] = []
    target_ids: list[int] = []
    for row, native_id in enumerate(class_ids):
        target = mapping.get(int(native_id), None)
        if target is None:
            continue
        keep_rows.append(row)
        target_ids.append(int(target))

    if not keep_rows:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

    rows = np.asarray(keep_rows, dtype=int)
    kept_boxes = boxes[rows]
    kept_scores = scores[rows]
    kept_classes = np.asarray(target_ids, dtype=int)

    selected = classwise_nms(kept_boxes, kept_scores, kept_classes, nms_iou)
    return kept_boxes[selected], kept_scores[selected], kept_classes[selected]


def collapse_detections(
    detections: list[dict],
    mapping: dict[int, int | None],
    *,
    nms_iou: float = 0.6,
) -> list[dict]:
    """Dict-based wrapper used by the evaluator and the error analysis."""
    if not detections:
        return []
    boxes = np.asarray([d["box"] for d in detections], dtype=float)
    scores = np.asarray([d["score"] for d in detections], dtype=float)
    classes = np.asarray([d["class_id"] for d in detections], dtype=int)
    new_boxes, new_scores, new_classes = collapse(
        boxes, scores, classes, mapping, nms_iou=nms_iou
    )
    return [
        {
            "image_id": None,  # caller restores this
            "class_id": int(new_classes[i]),
            "score": float(new_scores[i]),
            "box": tuple(float(v) for v in new_boxes[i]),
        }
        for i in range(len(new_boxes))
    ]


def collapse_grouped(
    detections_by_image: dict[int, list[dict]],
    mapping: dict[int, int | None],
    *,
    nms_iou: float = 0.6,
) -> dict[int, list[dict]]:
    """Collapse predictions per image, preserving the image id."""
    out: dict[int, list[dict]] = {}
    for image_id, detections in detections_by_image.items():
        collapsed = collapse_detections(detections, mapping, nms_iou=nms_iou)
        for detection in collapsed:
            detection["image_id"] = image_id
        out[image_id] = collapsed
    return out
