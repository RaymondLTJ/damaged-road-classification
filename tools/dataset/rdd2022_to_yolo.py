#!/usr/bin/env python3
"""Convert the RDD2022 road-damage dataset from Pascal VOC to YOLO format.

Why this script exists
----------------------
RoadWatch trains a two-class model (`crack`, `pothole`), but RDD2022 ships
four inspection classes (`D00`, `D10`, `D20`, `D40`). This script performs the
class remap, normalises bounding boxes, and builds a train/val split that does
NOT leak near-duplicate frames across the split.

Input layout (extracted from RDD2022_released_through_CRDDC2022.zip):

    RDD2022/
      <Country>/
        train/images/*.jpg
        train/annotations/xmls/*.xml      <- Pascal VOC
        test/images/*.jpg                  <- unlabelled, ignored here

Output layout (Ultralytics `dataset.yaml` compatible):

    datasets/yolo-rdd2022/
      images/{train,val}/    <- hard links to the originals (no extra disk space)
      labels/{train,val}/*.txt
      dataset.yaml
      manifest.json          <- counts used by docs/DATASET_RDD2022.md

Usage
-----
    python tools/dataset/rdd2022_to_yolo.py \
        --source datasets/rdd2022/RDD2022 \
        --output  datasets/yolo-rdd2022

Run it again after changing --countries / --block-size / --val-blocks-every.
It clears only its own output directories.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Class policy — documented in docs/DATASET_RDD2022.md. Never silently relabel:
# every RDD class is mapped explicitly, and anything outside this table is
# counted as `skipped_unknown_class` instead of being coerced.
# ---------------------------------------------------------------------------
CLASS_MAP: dict[str, str] = {
    "D00": "crack",   # longitudinal crack
    "D10": "crack",   # transverse crack
    "D20": "crack",   # alligator (alligating) crack
    "D40": "pothole",  # pothole
}
CLASS_NAMES = ["crack", "pothole"]  # index == YOLO class id

DEFAULT_COUNTRIES = [
    "Japan",
    "India",
    "Czech",
    "United_States",
    "China_MotorBike",
    "Norway",
    "China_Drone",  # aerial viewpoint; excluded by --skip-country by default
]

# frame_key() is called on BOTH the .xml annotation and the .jpg image, so the
# extension must be generic — matching only jpg|jpeg/png made every XML parse as
# index -1, which collapsed the whole dataset into a single split block and put
# 100% of the frames into val/.
FILENAME_RE = re.compile(r"^(?P<prefix>[A-Za-z_]+?)_(?P<index>\d+)\.[A-Za-z0-9]+$", re.I)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=Path("datasets/rdd2022/RDD2022"), help="Extracted RDD2022 root")
    parser.add_argument("--output", type=Path, default=Path("datasets/yolo-rdd2022"), help="YOLO dataset output root")
    parser.add_argument("--countries", nargs="+", default=None, help="Countries to include (default: all found)")
    parser.add_argument(
        "--skip-country",
        action="append",
        default=["China_Drone"],
        help="Country to exclude (repeatable; default: China_Drone, an aerial viewpoint unlike dashcam footage)",
    )
    parser.add_argument("--block-size", type=int, default=100, help="Consecutive frames grouped into one split block")
    parser.add_argument("--val-blocks-every", type=int, default=5, help="Every Nth block goes to val (1 = all train)")
    parser.add_argument("--seed", type=int, default=20221029, help="RNG seed for block shuffling")
    parser.add_argument("--mode", choices=["hardlink", "copy"], default="hardlink", help="How images reach the output dir")
    parser.add_argument("--clear", action="store_true", help="Delete the output directory first")
    return parser.parse_args()


def find_countries(source: Path) -> list[str]:
    if not source.is_dir():
        raise SystemExit(f"Source directory not found: {source}\nExtract the figshare ZIP first.")
    return sorted(
        p.name for p in source.iterdir() if p.is_dir() and (p / "train" / "annotations" / "xmls").is_dir()
    )


def frame_key(path: Path) -> tuple[str, int]:
    match = FILENAME_RE.match(path.name)
    if not match:
        return path.stem, -1
    return match.group("prefix"), int(match.group("index"))


def assign_split(index: int, block_size: int, val_every: int) -> str:
    """Whole contiguous frame blocks land in one split.

    Adjacent frames in a road survey are near-duplicates; splitting them
    individually leaks the same pothole into train and val. We do not know the
    real video IDs, so contiguous filename blocks are the honest approximation.
    """
    if val_every <= 1 or block_size <= 0:
        return "train"
    return "val" if (index // block_size) % val_every == 0 else "train"


def normalise_box(box: dict[str, float], width: int, height: int) -> tuple[float, float, float, float] | None:
    if width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
    # Clamp, then reject degenerate boxes (x2>x1 and y2>y1 required by the spec).
    x1, x2 = max(0.0, min(x1, x2)), min(float(width), max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(float(height), max(y1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
        return None
    return cx, cy, w, h


def place_image(src: Path, dst: Path, mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)  # same volume -> no extra disk usage, no admin rights
            return "hardlink"
        except OSError:
            mode = "copy"  # fall back, e.g. cross-volume or a filesystem without links
    shutil.copy2(src, dst)
    return "copy"


def main() -> int:
    args = parse_args()

    available = find_countries(args.source)
    skip = set(args.skip_country or [])
    selected = args.countries or [c for c in available if c not in skip]
    unknown = [c for c in selected if c not in available]
    if unknown:
        raise SystemExit(f"Unknown countries {unknown}. Available: {available}")
    if not selected:
        raise SystemExit("No countries selected after applying --skip-country.")

    if args.clear and args.output.exists():
        shutil.rmtree(args.output)

    images_dir = args.output / "images"
    labels_dir = args.output / "labels"
    stats: dict[str, dict] = {}
    counters: dict[str, Counter] = defaultdict(Counter)
    rng = random.Random(args.seed)
    placement: dict[str, Counter] = defaultdict(Counter)
    processed = 0

    for country in selected:
        xml_dir = args.source / country / "train" / "annotations" / "xmls"
        img_dir = args.source / country / "train" / "images"
        xmls = sorted(xml_dir.glob("*.xml"), key=frame_key)
        if not xmls:
            stats[country] = {"xml_files": 0, "note": "no annotations found"}
            continue

        # Deterministic shuffle of blocks so the val set is not just one country.
        blocks: dict[int, list[Path]] = defaultdict(list)
        for xml in xmls:
            key, index = frame_key(xml)
            blocks[index // max(args.block_size, 1)].append(xml)
        block_ids = sorted(blocks)
        rng.shuffle(block_ids)
        val_blocks = set(block_ids[:: args.val_blocks_every]) if args.val_blocks_every > 1 else set()

        for block_id in block_ids:
            split = "val" if block_id in val_blocks else "train"
            for xml in blocks[block_id]:
                try:
                    root = ET.parse(xml).getroot()
                except ET.ParseError:
                    counters[country]["xml_parse_error"] += 1
                    continue

                filename = (root.findtext("filename") or xml.with_suffix(".jpg").name).strip()
                image_path = img_dir / filename
                if not image_path.is_file():
                    matches = list(img_dir.glob(xml.stem + ".*"))
                    if len(matches) == 1:
                        image_path = matches[0]
                    else:
                        counters[country]["missing_image"] += 1
                        continue

                size = root.find("size")
                width = int(float(size.findtext("width") or 0)) if size is not None else 0
                height = int(float(size.findtext("height") or 0)) if size is not None else 0
                if width <= 0 or height <= 0:
                    counters[country]["missing_size"] += 1
                    continue

                rows: list[str] = []
                for obj in root.findall("object"):
                    raw_class = (obj.findtext("name") or "").strip()
                    mapped = CLASS_MAP.get(raw_class)
                    if mapped is None:
                        counters[country][f"skipped_unknown_class:{raw_class or '<empty>'}"] += 1
                        continue
                    bnd = obj.find("bndbox")
                    if bnd is None:
                        counters[country]["missing_bndbox"] += 1
                        continue
                    box = {
                        # Pascal VOC spells the vertical corners ymin/ymax.
                        # Reading a tag that does not exist would default to 0
                        # and silently stretch every box to the image top.
                        "x1": float(bnd.findtext("xmin") or 0),
                        "y1": float(bnd.findtext("ymin") or 0),
                        "x2": float(bnd.findtext("xmax") or 0),
                        "y2": float(bnd.findtext("ymax") or 0),
                    }
                    if box["x2"] <= box["x1"] or box["y2"] <= box["y1"]:
                        counters[country]["degenerate_box_dropped"] += 1
                        continue
                    normalised = normalise_box(box, width, height)
                    if normalised is None:
                        counters[country]["out_of_frame_box_dropped"] += 1
                        continue
                    cx, cy, w, h = normalised
                    rows.append(f"{CLASS_NAMES.index(mapped)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                    counters[country][f"boxes:{mapped}"] += 1

                # Keep every labelled frame, even ones whose boxes all failed
                # validation (they become an empty label = hard negative).
                how = place_image(image_path, images_dir / split / image_path.name, args.mode)
                placement[country][f"{split}:{how}"] += 1
                label_path = labels_dir / split / (image_path.stem + ".txt")
                label_path.parent.mkdir(parents=True, exist_ok=True)
                label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
                counters[country][f"images:{split}"] += 1
                processed += 1
                if processed % 5000 == 0:
                    # 38k frames take minutes; without this the run looks hung.
                    print(f"  ... {processed} frames written (latest: {country}/{split})", flush=True)

        stats[country] = {
            "xml_files": len(xmls),
            "counts": dict(sorted(counters[country].items())),
            "placement": dict(sorted(placement[country].items())),
        }

    total_images = sum(c.get("images:train", 0) + c.get("images:val", 0) for c in counters.values())
    total_boxes = Counter()
    for c in counters.values():
        for key, value in c.items():
            if key.startswith("boxes:"):
                total_boxes[key.split(":", 1)[1]] += value

    dataset_yaml = args.output / "dataset.yaml"
    dataset_yaml.write_text(
        "path: {path}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "{names}\n".format(
            path=args.output.resolve().as_posix(),
            names="".join(f"  {i}: {name}\n" for i, name in enumerate(CLASS_NAMES)),
        ),
        encoding="utf-8",
    )

    manifest = {
        "source": "RDD2022 (CRDDC'2022), figshare DOI 10.6084/m9.figshare.21431547.v1",
        "class_map": CLASS_MAP,
        "class_names": CLASS_NAMES,
        "countries": selected,
        "skipped_countries": sorted(skip),
        "split_policy": {
            "block_size_frames": args.block_size,
            "val_block_every": args.val_blocks_every,
            "seed": args.seed,
            "note": "Contiguous filename blocks are grouped and assigned to one split, so adjacent near-duplicate "
                    "survey frames cannot straddle train and val. RDD2022 does not publish video IDs.",
        },
        "per_country": stats,
        "totals": {
            "labelled_frames": total_images,
            "boxes_by_class": dict(sorted(total_boxes.items())),
        },
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Output      : {args.output}")
    print(f"Countries   : {', '.join(selected)}")
    print(f"Frames      : {total_images} labelled "
          f"(train={sum(c.get('images:train', 0) for c in counters.values())}, "
          f"val={sum(c.get('images:val', 0) for c in counters.values())})")
    print(f"Boxes       : {dict(sorted(total_boxes.items()))}")
    # Surface everything that was NOT turned into a training label, so a big
    # exclusion (e.g. thousands of D44/D50 boxes) can never pass unnoticed.
    excluded = {
        k: v
        for c in counters.values()
        for k, v in c.items()
        if k.endswith("_dropped")
        or k in {"missing_image", "xml_parse_error"}
        or k.startswith("skipped_unknown_class")
    }
    if excluded:
        print(f"Excluded    : {excluded}")
        outside_map = sum(v for k, v in excluded.items() if k.startswith("skipped_unknown_class"))
        print(f"Outside map : {outside_map} boxes (classes absent from label_map.pbtxt)")
    print(f"Dataset YAML: {dataset_yaml}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
