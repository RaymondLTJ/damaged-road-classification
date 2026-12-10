"""Annotation parsing, box geometry and perceptual hashing."""

from __future__ import annotations

import numpy as np
from PIL import Image

from tools.dataset_pipeline.imaging import (
    Box,
    FRAME_EPSILON,
    covered_area,
    dhash_image,
    iou,
    parse_annotation,
)

NAMES = {0: "crack", 1: "pothole", 2: "others"}


def _write(tmp_path, text: str):
    path = tmp_path / "a.txt"
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_line_is_parsed(tmp_path) -> None:
    annotation = parse_annotation(_write(tmp_path, "0 0.5 0.5 0.2 0.4\n"), NAMES)
    assert annotation.malformed_lines == 0
    assert annotation.invalid_boxes == 0
    box = annotation.boxes[0]
    assert (box.class_name, round(box.x1, 3), round(box.x2, 3)) == ("crack", 0.4, 0.6)


def test_border_rounding_is_clamped_not_dropped(tmp_path) -> None:
    # exactly the pattern RDDC2024-ID writes: cx=0.5 w=1.0 -> x1 lands at -5e-6
    annotation = parse_annotation(_write(tmp_path, "0 0.50000 0.40859 1.00000 0.81719\n"), NAMES)
    assert len(annotation.boxes) == 1
    assert annotation.clamped_boxes == 1
    assert annotation.invalid_boxes == 0
    assert annotation.boxes[0].x1 == 0.0


def test_box_genuinely_outside_frame_is_invalid(tmp_path) -> None:
    annotation = parse_annotation(_write(tmp_path, "0 0.05 0.5 0.5 0.2\n"), NAMES)
    assert annotation.invalid_boxes == 1
    assert not annotation.boxes


def test_malformed_and_unknown_class(tmp_path) -> None:
    text = "0 0.5 0.5 0.2\n9 0.5 0.5 0.2 0.2\n0 a b c d\n"
    annotation = parse_annotation(_write(tmp_path, text), NAMES)
    assert annotation.malformed_lines == 3
    assert not annotation.boxes


def test_degenerate_box_is_invalid(tmp_path) -> None:
    annotation = parse_annotation(_write(tmp_path, "0 0.5 0.5 0 0.2\n"), NAMES)
    assert annotation.invalid_boxes == 1
    assert FRAME_EPSILON < 1e-3


def test_iou_and_covered_area() -> None:
    a = Box(0, "crack", 0.0, 0.0, 0.5, 0.5)
    b = Box(2, "others", 0.0, 0.0, 0.5, 0.5)
    inside = Box(2, "others", 0.1, 0.1, 0.2, 0.2)
    assert iou(a, b) == 1.0
    assert round(covered_area(inside, (a,)), 6) == 1.0
    assert iou(a, Box(2, "others", 0.6, 0.6, 0.9, 0.9)) == 0.0


def test_dhash_is_stable_and_discriminates() -> None:
    rng = np.random.default_rng(0)
    first = Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
    same = first.copy()
    other = Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
    assert dhash_image(first) == dhash_image(same)
    assert dhash_image(first) != dhash_image(other)
    assert 0 <= dhash_image(first) < 2**64
