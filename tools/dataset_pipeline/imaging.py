"""Image and annotation primitives shared by the pipeline stages.

Everything here is deliberately small and side-effect free so it can be unit
tested with synthetic files:

* ``image_info``  - decode once, return size + SHA-256 + perceptual dHash
* ``parse_annotation`` - YOLO ``class cx cy w h`` -> validated corner boxes
* ``iou`` / ``covered_area`` - geometry used by the ``others`` triage rule
"""

from __future__ import annotations

import dataclasses
import hashlib
import pathlib

import numpy as np
from PIL import Image

# Unreadable images, malformed lines and invalid boxes are counted, never
# silently repaired.


class UnreadableImage(Exception):
    """PIL could not decode the file."""


@dataclasses.dataclass(frozen=True)
class Box:
    """One annotation box in normalised corner coordinates (0..1)."""

    class_id: int
    class_name: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclasses.dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int
    sha256: str
    dhash: int


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash_image(image: Image.Image) -> int:
    """64-bit difference hash: 8x8 comparisons of horizontally adjacent pixels."""
    grey = image.convert("L").resize((9, 8), Image.BILINEAR)
    pixels = np.asarray(grey, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def image_info(path: pathlib.Path) -> ImageInfo:
    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            dhash = dhash_image(image)
    except Exception as exc:  # PIL raises a variety of types
        raise UnreadableImage(f"{path.name}: {exc}") from exc
    return ImageInfo(width=width, height=height, sha256=sha256_file(path), dhash=dhash)


@dataclasses.dataclass(frozen=True)
class Annotation:
    boxes: tuple[Box, ...]
    malformed_lines: int
    invalid_boxes: int
    clamped_boxes: int = 0


# YOLO coordinates are written with 5 decimals, so a box that touches the image
# border can land 5e-6 outside it purely from rounding. Clamp that, but reject a
# box that is genuinely outside the frame.
FRAME_EPSILON = 1e-4


def parse_annotation(path: pathlib.Path, class_names: dict[int, str]) -> Annotation:
    """Parse a YOLO label file.

    A line is *malformed* when it does not have exactly five numeric fields or
    its class id is unknown. A box is *invalid* when it is degenerate, inverted,
    or outside the image. Both are counted and skipped; nothing is guessed.
    Border boxes are clamped within ``CLAMP_EPSILON`` and reported separately.
    """
    boxes: list[Box] = []
    malformed = 0
    invalid = 0
    clamped = 0
    text = path.read_text(encoding="utf-8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            malformed += 1
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            malformed += 1
            continue
        if cls not in class_names:
            malformed += 1
            continue
        if not all(np.isfinite(v) for v in (cx, cy, w, h)):
            malformed += 1
            continue
        x1, y1 = cx - w / 2.0, cy - h / 2.0
        x2, y2 = cx + w / 2.0, cy + h / 2.0
        if not (x2 > x1 and y2 > y1) or w <= 0 or h <= 0:
            invalid += 1
            continue
        if min(x1, y1) < -FRAME_EPSILON or max(x2, y2) > 1.0 + FRAME_EPSILON:
            invalid += 1
            continue
        if min(x1, y1) < 0.0 or max(x2, y2) > 1.0:
            clamped += 1
        boxes.append(
            Box(
                class_id=cls,
                class_name=class_names[cls],
                x1=max(0.0, x1),
                y1=max(0.0, y1),
                x2=min(1.0, x2),
                y2=min(1.0, y2),
            )
        )
    return Annotation(boxes=tuple(boxes), malformed_lines=malformed, invalid_boxes=invalid,
                      clamped_boxes=clamped)


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def covered_area(target: Box, others: tuple[Box, ...]) -> float:
    """Fraction of ``target``'s area covered by the union of ``others``.

    Summing intersections over-counts overlaps, so the result is capped at 1.0.
    That is accurate enough for the triage decision and much simpler than
    rasterising.
    """
    if target.area <= 0:
        return 0.0
    total = 0.0
    for other in others:
        ix1, iy1 = max(target.x1, other.x1), max(target.y1, other.y1)
        ix2, iy2 = min(target.x2, other.x2), min(target.y2, other.y2)
        total += max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return min(1.0, total / target.area)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def dhash_matrix(stems: list[str], dhashes: dict[str, int]) -> np.ndarray:
    """(n, n) unsigned Hamming-distance matrix for the given stems."""
    values = np.array([dhashes[s] for s in stems], dtype=np.uint64)
    size = len(stems)
    out = np.zeros((size, size), dtype=np.uint8)
    popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    chunk = 512
    for start in range(0, size, chunk):
        stop = min(start + chunk, size)
        xor = values[start:stop, None] ^ values[None, :]
        as_bytes = xor.view(np.uint8).reshape(stop - start, size, 8)
        out[start:stop] = popcount[as_bytes].sum(axis=2)
    return out
