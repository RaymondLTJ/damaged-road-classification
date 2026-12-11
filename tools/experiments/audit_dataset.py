"""Automated annotation and dataset audit (Stage 1A).

Runs without a GPU and without a human in the loop. It reads the committed
split lists, the built two-class labels, and (when available) the pipeline's
cached raw audit index, then reports:

* label validity and out-of-bounds boxes;
* box-size and aspect-ratio distributions with robust outlier fences;
* suspicious geometry: tiny/huge boxes, extreme aspect ratio, same-class
  duplicates, cross-class overlap;
* exact and perceptual duplicate images, including cross-split pairs;
* the native five-class composition of every split (taxonomy head-room);
* raw -> built reconciliation, so a silent label change would be detected;
* which currently excluded images a five-class variant could reuse.

Original annotations are never modified. Everything is advisory.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections import Counter, defaultdict
from typing import Iterable

import numpy as np

from . import common
from .common import LabelBox, SPLITS, NATIVE_CLASSES, NATIVE_CRACK_CLASSES

# Thresholds are documented defaults, not hidden magic.
SUSPICIOUS = {
    "tiny_area_fraction": 0.0002,      # 0.02% of the image
    "huge_area_fraction": 0.80,
    "extreme_aspect": 12.0,
    "same_class_duplicate_iou": 0.90,
    "cross_class_overlap_iou": 0.70,
}


@dataclasses.dataclass
class SplitData:
    name: str
    stems: list[str]
    labels: dict[str, list[LabelBox]]
    image_sizes: dict[str, tuple[int, int]]
    image_paths: dict[str, pathlib.Path]
    malformed_lines: int = 0
    invalid_boxes: int = 0


def _stem(filename: str) -> str:
    return pathlib.Path(filename).stem


def load_splits(dataset_dir: pathlib.Path, splits_dir: pathlib.Path) -> dict[str, SplitData]:
    """Load split membership, built labels, and native image sizes."""
    out: dict[str, SplitData] = {}
    for split in SPLITS:
        members = common.read_split_list(splits_dir / f"{split}.txt")
        stems = [_stem(name) for name in members]
        labels: dict[str, list[LabelBox]] = {}
        malformed = invalid = 0
        for stem in stems:
            boxes, bad_lines, bad_boxes = common.read_label_file(
                dataset_dir / "labels" / split / f"{stem}.txt"
            )
            labels[stem] = boxes
            malformed += bad_lines
            invalid += bad_boxes
        images = common.image_index(dataset_dir, split)
        missing_labels = sorted(set(stems) - set(labels))
        missing_images = sorted(set(stems) - set(images))
        if missing_labels or missing_images:
            raise FileNotFoundError(
                f"{split}: {len(missing_labels)} missing labels, "
                f"{len(missing_images)} missing images (e.g. {missing_labels[:3]})"
            )
        out[split] = SplitData(split, stems, labels, {}, images, malformed, invalid)
    return out


def _attach_image_sizes(splits: dict[str, SplitData], raw_audit: dict | None,
                        dataset_dir: pathlib.Path) -> None:
    """Prefer cached native sizes; fall back to a single PIL probe."""
    for split in splits.values():
        for stem in split.stems:
            record = (raw_audit or {}).get("images", {}).get(stem)
            if record and record.get("width"):
                split.image_sizes[stem] = (int(record["width"]), int(record["height"]))
                continue
            path = split.image_paths[stem]
            from PIL import Image

            with Image.open(path) as image:
                split.image_sizes[stem] = image.size


def _box_rows(split: SplitData, class_names: dict[int, str]) -> Iterable[tuple]:
    for stem in split.stems:
        width, height = split.image_sizes[stem]
        for box in split.labels[stem]:
            yield stem, class_names.get(box.class_id, str(box.class_id)), box, width, height


def _geometry(splits: dict[str, SplitData], class_names: dict[int, str]) -> dict:
    per_split: dict[str, dict] = {}
    for split in splits.values():
        by_class: dict[str, list[dict]] = defaultdict(list)
        for stem, name, box, width, height in _box_rows(split, class_names):
            by_class[name].append(
                {
                    "stem": stem,
                    "area_fraction": box.area,
                    "width_px": box.width * width,
                    "height_px": box.height * height,
                    "area_px": box.area * width * height,
                    "aspect": box.aspect,
                }
            )

        entry: dict[str, dict] = {"images": len(split.stems)}
        for name, rows in sorted(by_class.items()):
            areas = [r["area_fraction"] for r in rows]
            entry.setdefault("classes", {})[name] = {
                "boxes": len(rows),
                "images": len({r["stem"] for r in rows}),
                "fraction_below_1pct_area": sum(1 for value in areas if value < 0.01) / len(areas),
                "fraction_below_32px_side": sum(
                    1 for r in rows if min(r["width_px"], r["height_px"]) < 32
                ) / len(rows),
                "area_fraction": common.summary_stats(areas),
                "area_px": common.summary_stats([r["area_px"] for r in rows]),
                "width_px": common.summary_stats([r["width_px"] for r in rows]),
                "height_px": common.summary_stats([r["height_px"] for r in rows]),
                "aspect": common.summary_stats([r["aspect"] for r in rows]),
            }
        boxes_per_image = [len(split.labels[stem]) for stem in split.stems]
        entry["boxes_per_image"] = common.summary_stats(boxes_per_image)
        entry["images_by_class"] = {
            name: sum(1 for stem in split.stems
                      if any(class_names.get(b.class_id) == name for b in split.labels[stem]))
            for name in class_names.values()
        }
        per_split[split.name] = entry
    return per_split


def _annotation_flags(splits: dict[str, SplitData], class_names: dict[int, str]) -> dict:
    """Count and identify suspicious boxes without changing them."""
    flags: dict[str, dict] = {}
    total = {
        "malformed_lines": sum(split.malformed_lines for split in splits.values()),
        "invalid_boxes": sum(split.invalid_boxes for split in splits.values()),
    }
    all_flagged: dict[str, list[str]] = defaultdict(list)

    for split in splits.values():
        split_flags = {
            "malformed_lines": split.malformed_lines,
            "invalid_boxes": split.invalid_boxes,
            "tiny_area": [],
            "huge_area": [],
            "extreme_aspect": [],
            "same_class_duplicate": [],
            "cross_class_overlap": [],
        }
        for stem in split.stems:
            boxes = split.labels[stem]
            for box in boxes:
                if box.area < SUSPICIOUS["tiny_area_fraction"]:
                    split_flags["tiny_area"].append(stem)
                if box.area > SUSPICIOUS["huge_area_fraction"]:
                    split_flags["huge_area"].append(stem)
                if box.aspect > SUSPICIOUS["extreme_aspect"]:
                    split_flags["extreme_aspect"].append(stem)
            # pairwise geometry inside one image
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    overlap = common.iou_xyxy(
                        (boxes[i].x1, boxes[i].y1, boxes[i].x2, boxes[i].y2),
                        (boxes[j].x1, boxes[j].y1, boxes[j].x2, boxes[j].y2),
                    )
                    if boxes[i].class_id == boxes[j].class_id:
                        if overlap > SUSPICIOUS["same_class_duplicate_iou"]:
                            split_flags["same_class_duplicate"].append(stem)
                    elif overlap > SUSPICIOUS["cross_class_overlap_iou"]:
                        split_flags["cross_class_overlap"].append(stem)
        for key in ("tiny_area", "huge_area", "extreme_aspect",
                    "same_class_duplicate", "cross_class_overlap"):
            split_flags[key] = sorted(set(split_flags[key]))
            all_flagged[key].extend(split_flags[key])
        flags[split.name] = split_flags

    return {
        "thresholds": SUSPICIOUS,
        "per_split": flags,
        "totals": {key: len(set(values)) for key, values in all_flagged.items()},
        "flagged_stems": {key: sorted(set(values)) for key, values in all_flagged.items()},
        **total,
    }


def _native_composition(splits: dict[str, SplitData], raw_audit: dict | None) -> dict:
    """Native five-class counts per split, read from the cached raw audit."""
    if not raw_audit:
        return {"available": False}
    native_by_stem = {
        stem: record.get("boxes", []) for stem, record in raw_audit.get("images", {}).items()
    }
    out: dict[str, dict] = {}
    for split in splits.values():
        boxes = Counter()
        images = Counter()
        for stem in split.stems:
            present = set()
            for entry in native_by_stem.get(stem, []):
                name = entry[0]
                if name in NATIVE_CLASSES:
                    boxes[name] += 1
                    present.add(name)
            for name in present:
                images[name] += 1
        out[split.name] = {
            name: {"boxes": boxes.get(name, 0), "images": images.get(name, 0)}
            for name in NATIVE_CLASSES
        }
    combined = Counter()
    for entry in out.values():
        for name, value in entry.items():
            combined[name] += value["boxes"]
    out["all"] = {name: {"boxes": combined[name]} for name in NATIVE_CLASSES}
    return {"available": True, "per_split": out}


def _duplicate_analysis(splits: dict[str, SplitData], raw_audit: dict | None) -> dict:
    """Exact and perceptual duplicates, including cross-split pairs."""
    if not raw_audit:
        return {"available": False}

    stem_split = {stem: split.name for split in splits.values() for stem in split.stems}
    sha_to_stems: dict[str, list[str]] = defaultdict(list)
    dhash: dict[str, int] = {}
    for stem in stem_split:
        record = raw_audit.get("images", {}).get(stem, {})
        if record.get("sha256"):
            sha_to_stems[record["sha256"]].append(stem)
        if record.get("dhash"):
            dhash[stem] = int(record["dhash"], 16)

    exact_groups = [sorted(group) for group in sha_to_stems.values() if len(group) > 1]
    exact_cross = [group for group in exact_groups
                   if len({stem_split[s] for s in group}) > 1]

    stems = sorted(stem_split)
    values = np.asarray([dhash[s] for s in stems], dtype=np.uint64)
    near_pairs: list[tuple[str, str, int]] = []
    chunk = 512
    popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    for start in range(0, len(stems), chunk):
        stop = min(start + chunk, len(stems))
        xor = values[start:stop, None] ^ values[None, :]
        as_bytes = xor.view(np.uint8).reshape(stop - start, len(stems), 8)
        distances = popcount[as_bytes].sum(axis=2)
        rows, cols = np.where(distances <= 6)
        for row, col in zip(rows, cols):
            left, right = start + int(row), int(col)
            if left < right:  # each unordered pair once
                near_pairs.append((stems[left], stems[right], int(distances[row, col])))

    near_cross = [pair for pair in near_pairs if stem_split[pair[0]] != stem_split[pair[1]]]
    return {
        "available": True,
        "exact_duplicate_groups": len(exact_groups),
        "exact_redundant_images": sum(len(group) - 1 for group in exact_groups),
        "exact_groups_spanning_splits": len(exact_cross),
        "near_duplicate_pairs": len(near_pairs),
        "near_duplicate_pairs_spanning_splits": len(near_cross),
        "near_duplicate_examples": [
            {"a": a, "b": b, "hamming": distance, "same_split": stem_split[a] == stem_split[b]}
            for a, b, distance in sorted(near_pairs, key=lambda p: p[2])[:20]
        ],
        "exact_examples": exact_groups[:10],
        "threshold_hamming": 6,
    }


def _reconciliation(splits: dict[str, SplitData], raw_audit: dict | None,
                    class_names: dict[int, str]) -> dict:
    """Every built box must correspond to a mapped raw box on the same image."""
    if not raw_audit:
        return {"available": False}
    name_to_target = {
        "longitudinal": "crack",
        "lateral": "crack",
        "alligator": "crack",
        "pothole": "pothole",
    }
    built_to_name = {cid: name for cid, name in class_names.items()}
    tolerance = 2e-5
    checked = matched = 0
    mismatches: list[dict] = []
    for split in splits.values():
        for stem in split.stems:
            expected = []
            for entry in raw_audit.get("images", {}).get(stem, {}).get("boxes", []):
                target = name_to_target.get(entry[0])
                if target is None:
                    continue
                expected.append((target, float(entry[2]), float(entry[3]),
                                 float(entry[4]), float(entry[5])))
            actual = [
                (built_to_name.get(box.class_id, "?"), box.x1, box.y1, box.x2, box.y2)
                for box in split.labels[stem]
            ]
            checked += len(actual)
            used = [False] * len(expected)
            image_matched = 0
            for entry in actual:
                same = [i for i, candidate in enumerate(expected)
                        if not used[i] and candidate[0] == entry[0]]
                best_i, best_delta = -1, float("inf")
                for i in same:
                    delta = max(abs(entry[j + 1] - expected[i][j + 1]) for j in range(4))
                    if delta < best_delta:
                        best_i, best_delta = i, delta
                if best_i >= 0 and best_delta <= tolerance:
                    used[best_i] = True
                    image_matched += 1
            matched += image_matched
            if image_matched != len(actual) or len(actual) != len(expected):
                mismatches.append(
                    {"split": split.name, "stem": stem, "expected_boxes": len(expected),
                     "built_boxes": len(actual), "matched_boxes": image_matched}
                )
    return {
        "available": True,
        "boxes_checked": checked,
        "boxes_matched": matched,
        "images_with_mismatch": len(mismatches),
        "mismatch_examples": mismatches[:20],
        "ok": not mismatches,
    }


def _recoverable(splits: dict[str, SplitData], triage: dict | None,
                 raw_audit: dict | None) -> dict:
    """Images a five-class variant could reuse, with a leakage check."""
    if not triage:
        return {"available": False}
    decisions = triage.get("decisions", {})
    reusable_reasons = {
        "exclude_excluded_box_disjoint",
        "exclude_excluded_class_only",
        "exclude_excluded_box_pending_review",
    }
    candidates = sorted(
        stem for stem, decision in decisions.items()
        if decision.get("reason") in reusable_reasons
    )
    if not candidates:
        return {"available": True, "candidates": 0, "usable_in_train": 0}

    val_test = set()
    for split in ("val", "test"):
        val_test.update(splits[split].stems)
    val_test_dhash = {
        int(raw_audit["images"][s]["dhash"], 16)
        for s in val_test
        if raw_audit and s in raw_audit.get("images", {})
    }
    blocked: list[str] = []
    if val_test_dhash:
        for stem in candidates:
            record = raw_audit.get("images", {}).get(stem) if raw_audit else None
            if not record:
                continue
            value = int(record["dhash"], 16)
            if any((value ^ other).bit_count() <= 6 for other in val_test_dhash):
                blocked.append(stem)
    usable = sorted(set(candidates) - set(blocked))
    by_reason = Counter(decisions[stem].get("reason") for stem in candidates)
    return {
        "available": True,
        "candidates": len(candidates),
        "usable_in_train": len(usable),
        "blocked_by_near_duplicate_val_test": len(blocked),
        "by_reason": dict(by_reason),
        "usable_stems": usable,
        "blocked_stems": blocked,
        "note": (
            "These images are excluded from the two-class dataset because they contain "
            "`others` boxes. In a five-class variant `others` is a real class, so they "
            "become valid training images and must be added to train only."
        ),
    }


def run(
    dataset_dir: pathlib.Path = common.DEFAULT_DATASET_DIR,
    splits_dir: pathlib.Path = common.DEFAULT_SPLITS_DIR,
    raw_audit_path: pathlib.Path | None = common.DEFAULT_RAW_AUDIT,
    triage_path: pathlib.Path | None = common.DEFAULT_TRIAGE,
    *,
    with_sheets: bool = False,
    sheets_dir: pathlib.Path | None = None,
) -> dict:
    raw_audit = common.read_json(raw_audit_path) if raw_audit_path and raw_audit_path.is_file() else None
    triage = common.read_json(triage_path) if triage_path and triage_path.is_file() else None
    class_names = common.dataset_names(dataset_dir)
    splits = load_splits(dataset_dir, splits_dir)
    _attach_image_sizes(splits, raw_audit, dataset_dir)

    members = {split: set(data.stems) for split, data in splits.items()}
    leakage = [pair for a in SPLITS for b in SPLITS if a < b
               for pair in (members[a] & members[b])]
    duplicate_assignments = sum(len(data.stems) - len(set(data.stems)) for data in splits.values())

    report = {
        "generated_at": common.utc_now(),
        "dataset_dir": str(dataset_dir),
        "splits_dir": str(splits_dir),
        "class_names": class_names,
        "splits": {
            split: {
                "images": len(data.stems),
                "boxes": sum(len(data.labels[stem]) for stem in data.stems),
                "class_names": class_names,
            }
            for split, data in splits.items()
        },
        "split_integrity": {
            "images_total": sum(len(data.stems) for data in splits.values()),
            "membership_overlap": len(leakage),
            "duplicate_assignments": duplicate_assignments,
            "ok": not leakage and duplicate_assignments == 0,
        },
        "geometry": _geometry(splits, class_names),
        "annotation_flags": _annotation_flags(splits, class_names),
        "native_classes": _native_composition(splits, raw_audit),
        "duplicates": _duplicate_analysis(splits, raw_audit),
        "reconciliation": _reconciliation(splits, raw_audit, class_names),
        "recoverable": _recoverable(splits, triage, raw_audit),
        "raw_audit_available": raw_audit is not None,
        "policy_note": "Ground truth is never modified by this audit.",
    }

    if with_sheets:
        report["sheets"] = _write_sheets(splits, report, sheets_dir)
    return report


def _write_sheets(splits: dict[str, SplitData], report: dict,
                  out_dir: pathlib.Path | None) -> list[str]:
    """Annotated contact sheets for flagged images. Purely for machine-assisted
    inspection; nothing depends on a human looking at them."""
    from PIL import Image, ImageDraw, ImageFont

    out_dir = out_dir or (common.REPORTS_DIR / "audit" / "sheets")
    out_dir.mkdir(parents=True, exist_ok=True)
    stems: list[tuple[str, str]] = []
    for split in splits.values():
        for stem in split.stems:
            reasons = [key for key, values in report["annotation_flags"]["flagged_stems"].items()
                       if stem in set(values)]
            if reasons:
                stems.append((split.name, stem))
    stems = stems[:120]
    if not stems:
        return []

    thumb = 320
    columns, padding = 4, 18
    rows = (min(12, len(stems)) + columns - 1) // columns
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:
        font = ImageFont.load_default()

    written: list[str] = []
    for index in range(0, len(stems), 12):
        chunk = stems[index:index + 12]
        sheet = Image.new("RGB", (columns * thumb, rows * (thumb + padding)), "white")
        draw = ImageDraw.Draw(sheet)
        for slot, (split, stem) in enumerate(chunk):
            col, row = slot % columns, slot // columns
            x0, y0 = col * thumb, row * (thumb + padding)
            path = splits[split].image_paths.get(stem)
            if path is None:
                continue
            with Image.open(path) as image:
                picture = image.convert("RGB")
                picture.thumbnail((thumb, thumb))
            sheet.paste(picture, (x0, y0))
            for box in splits[split].labels[stem]:
                draw.rectangle(
                    [(x0 + box.x1 * picture.width, y0 + box.y1 * picture.height),
                     (x0 + box.x2 * picture.width, y0 + box.y2 * picture.height)],
                    outline=(0, 200, 0) if box.class_id == 0 else (0, 120, 255), width=3,
                )
            draw.text((x0 + 4, y0 + thumb - 16), f"{split}:{stem}", fill="black", font=font)
        path = out_dir / f"flagged_{index // 12:03d}.png"
        sheet.save(path)
        written.append(str(path))
    return written
