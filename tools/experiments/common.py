"""Small, dependency-light helpers shared by the experiment scripts.

The audit and the evaluator deliberately avoid pandas / pycocotools so that
results are reproducible from a plain Python install. Ultralytics is imported
lazily by the scripts that actually need a model.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
from datetime import datetime, timezone
from typing import Iterable, Sequence

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = REPO_ROOT / "datasets" / "rddc-id2024" / "yolo-rddc2024id"

# Extensions treated as decodable images when scanning a dataset directory.
# Anything else (notably the `.npy` cache files Ultralytics writes when
# `cache: disk` is set) must be ignored rather than treated as an image.
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_SPLITS_DIR = REPO_ROOT / "splits" / "rddc2024id" / "p1_dhash"
DEFAULT_RAW_AUDIT = REPO_ROOT / "datasets" / "rddc-id2024" / "derived" / "audit" / "rddc2024id.json"
DEFAULT_TRIAGE = REPO_ROOT / "datasets" / "rddc-id2024" / "derived" / "triage" / "rddc2024id.json"
REPORTS_DIR = REPO_ROOT / "reports"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"

SPLITS = ("train", "val", "test")

# Native RDDC2024-ID taxonomy, in the order of the release's classes.txt.
NATIVE_CLASSES = ("longitudinal", "lateral", "alligator", "pothole", "others")
NATIVE_CRACK_CLASSES = ("longitudinal", "lateral", "alligator")
TARGET_CLASSES = ("crack", "pothole")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: pathlib.Path, payload) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=False), encoding="utf-8")
    return path


def read_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


# -- statistics ------------------------------------------------------------

def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile; returns NaN for an empty input."""
    if not len(values):
        return float("nan")
    ordered = np.sort(np.asarray(values, dtype=float))
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * min(max(q, 0.0), 1.0)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def summary_stats(values: Sequence[float]) -> dict:
    """Percentiles plus a robust upper outlier fence (median + 3.5 * MAD)."""
    if not len(values):
        return {"n": 0}
    array = np.asarray(values, dtype=float)
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "min": float(array.min()),
        "p01": quantile(array, 0.01),
        "p10": quantile(array, 0.10),
        "median": median,
        "p90": quantile(array, 0.90),
        "p99": quantile(array, 0.99),
        "max": float(array.max()),
        "mad": mad,
        # 1.4826 * MAD is the usual robust sigma estimate for normal data.
        "robust_upper": median + 3.5 * 1.4826 * mad,
    }


# -- YOLO label I/O --------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class LabelBox:
    """One YOLO box in normalised corner coordinates."""

    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def aspect(self) -> float:
        small = max(min(self.width, self.height), 1e-9)
        return max(self.width, self.height) / small

    def to_xyxy(self, width: int, height: int) -> tuple[float, float, float, float]:
        return (self.x1 * width, self.y1 * height, self.x2 * width, self.y2 * height)


def read_split_list(path: pathlib.Path) -> list[str]:
    """Return the image filenames listed in a committed split file."""
    if not path.is_file():
        raise FileNotFoundError(f"split list not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_label_file(path: pathlib.Path) -> tuple[list[LabelBox], int, int]:
    """Parse a YOLO label file.

    Returns ``(boxes, malformed_lines, invalid_boxes)``. A line is malformed if
    it does not have five numeric fields; a box is invalid if it is degenerate,
    non-finite, or outside the unit square (beyond rounding tolerance).
    """
    boxes: list[LabelBox] = []
    malformed = invalid = 0
    if not path.is_file():
        return boxes, malformed, invalid
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            malformed += 1
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(value) for value in parts[1:])
        except ValueError:
            malformed += 1
            continue
        if not all(math.isfinite(value) for value in (cx, cy, w, h)) or w <= 0 or h <= 0:
            invalid += 1
            continue
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        if min(x1, y1) < -1e-4 or max(x2, y2) > 1.0 + 1e-4:
            invalid += 1
            continue
        boxes.append(LabelBox(cls, min(max(x1, 0.0), 1.0), min(max(y1, 0.0), 1.0),
                              min(max(x2, 0.0), 1.0), min(max(y2, 0.0), 1.0)))
    return boxes, malformed, invalid


def read_labels(dataset_dir: pathlib.Path, split: str) -> dict[str, list[LabelBox]]:
    out: dict[str, list[LabelBox]] = {}
    for path in sorted((dataset_dir / "labels" / split).glob("*.txt")):
        out[path.stem] = read_label_file(path)[0]
    return out


def image_index(dataset_dir: pathlib.Path, split: str) -> dict[str, pathlib.Path]:
    """stem -> image path, ignoring everything that is not an image.

    Ultralytics with ``cache: disk`` writes ``<stem>.npy`` next to each image, and
    ``.npy`` sorts after ``.jpg`` in the same directory. A stem-keyed index built
    from *every* file therefore silently replaces the image with its cache file,
    which is not decodable as an image.
    """
    index: dict[str, pathlib.Path] = {}
    for path in sorted((dataset_dir / "images" / split).iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            index[path.stem] = path
    return index


def dataset_names(dataset_dir: pathlib.Path) -> dict[int, str]:
    """Read the class names from ``dataset.yaml`` without a YAML dependency."""
    path = dataset_dir / "dataset.yaml"
    names: dict[int, str] = {}
    in_names = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith("names:"):
            in_names = True
            continue
        if in_names:
            if not line.startswith(" "):
                break
            key, _, value = line.strip().partition(":")
            if key.isdigit():
                names[int(key)] = value.strip()
    return names


# -- geometry --------------------------------------------------------------

def iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix for two ``(n, 4)`` / ``(m, 4)`` arrays of xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    ax1, ay1, ax2, ay2 = (a[:, i][:, None] for i in range(4))
    bx1, by1, bx2, by2 = (b[:, i][None, :] for i in range(4))
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    area_a = np.clip(ax2 - ax1, 0, None) * np.clip(ay2 - ay1, 0, None)
    area_b = np.clip(bx2 - bx1, 0, None) * np.clip(by2 - by1, 0, None)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression; returns the kept indices (score order)."""
    if len(boxes) == 0:
        return np.empty(0, dtype=int)
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        overlaps = iou_matrix(boxes[current: current + 1], boxes[order[1:]])[0]
        order = order[1:][overlaps <= iou_threshold]
    return np.asarray(keep, dtype=int)


def classwise_nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray,
                  iou_threshold: float) -> np.ndarray:
    """NMS applied independently inside each class id."""
    if len(boxes) == 0:
        return np.empty(0, dtype=int)
    selected: list[np.ndarray] = []
    for cls in np.unique(classes):
        mask = np.flatnonzero(classes == cls)
        kept = nms(boxes[mask], scores[mask], iou_threshold)
        selected.append(mask[kept])
    if not selected:
        return np.empty(0, dtype=int)
    result = np.concatenate(selected)
    return result[np.argsort(-scores[result], kind="stable")]


# -- small utilities -------------------------------------------------------

def percentage(part: float, whole: float) -> float:
    return float(part) / float(whole) if whole else 0.0


def f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def human_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def round_floats(node, digits: int = 4):
    """Recursively round floats so reports stay diffable in Git."""
    if isinstance(node, float):
        return None if math.isnan(node) else round(node, digits)
    if isinstance(node, dict):
        return {key: round_floats(value, digits) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return [round_floats(value, digits) for value in node]
    return node


def iter_with_progress(items: Iterable, label: str, every: int = 500):
    """Print a heartbeat so long CPU loops do not look hung."""
    total = len(items) if hasattr(items, "__len__") else None
    for index, item in enumerate(items, start=1):
        if index % every == 0 or (total and index == total):
            suffix = f"/{total}" if total else ""
            print(f"  {label}: {index}{suffix}", flush=True)
        yield item
