#!/usr/bin/env python3
"""Convert the RDDC2024-ID road-damage dataset from YOLO format to our 2-class YOLO format.

Why this script exists
---------------------
RoadWatch trains a two-class model (`crack`, `pothole`), but RDDC2024-ID ships
five classes (0-4). This script performs the class remap, validates bounding boxes,
and builds a train/val/test split that does NOT leak near-duplicate frames
across splits (since frames come from continuous video).

Input layout (extracted from the Google Drive zip, expected structure):

    RDDC2024-ID/
      Images/                      # or "RDDC 2024_image"
        *.jpg / *.png
      Labels/                      # or "RDDC 2024_label"
        *.txt          <- YOLO format, 5 classes (0-4)

Output layout (Ultralytics `dataset.yaml` compatible):

    datasets/yolo-rddc2024id/
      images/{train,val,test}/
      labels/{train,val,test}/*.txt
      dataset.yaml
      manifest.json          <- counts used by docs/DATASET_RDDC2024ID.md

Usage
-----
    python tools/dataset/rddc2024id_to_yolo.py \
        --source datasets/rddc2024id/RDDC2024-ID \
        --output datasets/yolo-rddc2024id

Run it again after changing --block-size / --val-blocks-every / --test-blocks-every.
It clears only its own output directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

# -----------------------------------------------------------------------------
# Class policy — documented in docs/DATASET_RDDC2024ID.md (to be created).
# Never silently relabel: every RDDC2024-ID class is mapped explicitly, and
# anything outside this table is counted as `skipped_unknown_class`.
# -----------------------------------------------------------------------------
CLASS_MAP: dict[int, str] = {
    0: "crack",      # Longitudinal Crack
    1: "crack",      # Lateral Crack
    2: "crack",      # Alligator Crack
    3: "pothole",    # Pothole
    # 4: Other -> skipped by design (no severity, unknown damage type)
}
CLASS_NAMES = ["crack", "pothole"]  # index == YOLO class id
RDDC2024ID_CLASS_NAMES = [
    "Longitudinal Crack",
    "Lateral Crack",
    "Alligator Crack",
    "Pothole",
    "Other",
]

# Filenames are like "frame_000001.jpg" or "video_12_000456.jpg" — we use the
# numeric tail to group contiguous frames into blocks.
FILENAME_RE = re.compile(r"^(?P<prefix>.+?)_(?P<index>\d+)\.[A-Za-z0-9]+$", re.I)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source", type=Path, default=Path("datasets/rddc2024id/RDDC2024-ID"),
        help="Extracted RDDC2024-ID root (with Images/ and Labels/, or RDDC 2024_image/ and RDDC 2024_label/)"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("datasets/yolo-rddc2024id"),
        help="YOLO dataset output root"
    )
    parser.add_argument(
        "--block-size", type=int, default=100,
        help="Consecutive frames grouped into one split block (for block split mode)"
    )
    parser.add_argument(
        "--val-blocks-every", type=int, default=10,
        help="Every Nth block goes to val (1 = all train)"
    )
    parser.add_argument(
        "--test-blocks-every", type=int, default=20,
        help="Every Nth block goes to test (1 = all train; must be > val-blocks-every)"
    )
    parser.add_argument("--seed", type=int, default=20240624, help="RNG seed for block shuffling")
    parser.add_argument(
        "--mode", choices=["hardlink", "copy"], default="hardlink",
        help="How images reach the output dir"
    )
    parser.add_argument("--clear", action="store_true", help="Delete the output directory first")

    # New options
    parser.add_argument(
        "--split-mode", choices=["hash", "block", "random"], default="hash",
        help="Split strategy: hash=near-duplicate grouped via dHash (default), block=filename blocks, random=shuffle all"
    )
    parser.add_argument(
        "--hash-threshold", type=int, default=6,
        help="dHash Hamming distance threshold for near-duplicate grouping (default 6)"
    )
    parser.add_argument(
        "--train-ratio", type=float, default=0.7,
        help="Train ratio for hash/random split (default 0.7)"
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.15,
        help="Val ratio for hash/random split (default 0.15)"
    )
    parser.add_argument(
        "--include-unlabeled", action="store_true",
        help="Include images without label files as hard negatives (empty label)"
    )

    return parser.parse_args()


def frame_key(path: Path) -> tuple[str, int]:
    match = FILENAME_RE.match(path.name)
    if not match:
        # Pure numeric filenames like "6748.jpg" -> index = number, prefix = ""
        if path.stem.isdigit():
            return "", int(path.stem)
        return path.stem, -1
    return match.group("prefix"), int(match.group("index"))


def assign_split(block_id: int, block_size: int, val_every: int, test_every: int) -> str:
    """Assign whole contiguous frame blocks to one split.

    Adjacent frames in a road survey are near-duplicates; splitting them
    individually leaks the same pothole into train and val/test. We group
    contiguous filename blocks and assign each block to exactly one split.
    """
    if val_every <= 1 and test_every <= 1:
        return "train"
    # Test has priority (larger interval), then val, then train
    if test_every > 1 and block_id % test_every == 0:
        return "test"
    if val_every > 1 and block_id % val_every == 0:
        return "val"
    return "train"


def validate_yolo_box(parts: list[str], img_width: int, img_height: int) -> tuple[float, float, float, float] | None:
    """Validate YOLO box (cx, cy, w, h normalized 0-1). Return None if invalid."""
    if len(parts) != 5:
        return None
    try:
        cls_id = int(parts[0])
        cx, cy, w, h = map(float, parts[1:])
    except ValueError:
        return None
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
        return None
    if w <= 0 or h <= 0:
        return None
    # Optionally check pixel bounds (cx±w/2, cy±h/2 within image)
    x1 = (cx - w / 2) * img_width
    y1 = (cy - h / 2) * img_height
    x2 = (cx + w / 2) * img_width
    y2 = (cy + h / 2) * img_height
    if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0 or x2 > img_width or y2 > img_height:
        return None
    return cx, cy, w, h


def sorted_image_files(images_dir: Path) -> list[Path]:
    """List supported images in a stable order before seeded splitting."""
    image_files = []
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        image_files.extend(images_dir.glob(f"*{ext}"))
    return sorted(image_files, key=lambda p: (p.name.casefold(), p.name))


def place_image(src: Path, dst: Path, mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            mode = "copy"
    shutil.copy2(src, dst)
    return "copy"


def dhash_uint64(path: Path, size: int = 8) -> int:
    """Compute 64-bit dHash of an image."""
    from PIL import Image
    import numpy as np
    with Image.open(path) as im:
        im = im.convert("L").resize((size + 1, size), Image.LANCZOS)
        a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def find_near_duplicates(image_paths: list[Path], threshold: int, seed: int = 20240624) -> list[list[int]]:
    """Group near-duplicate images using dHash + Union-Find.

    Returns list of groups (each group is a list of indices into image_paths).
    """
    import numpy as np
    from PIL import Image

    n = len(image_paths)
    if n == 0:
        return []

    # Compute hashes
    hashes = []
    for p in image_paths:
        try:
            hashes.append(dhash_uint64(p))
        except Exception:
            hashes.append(0)  # Will be its own group

    # Fast popcount lookup
    popcnt = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    Hb = np.array(hashes, dtype=np.uint64).view(np.uint8).reshape(-1, 8)

    # Union-Find
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Chunked all-pairs to avoid O(n^2) memory
    CH = 400
    for s in range(0, n, CH):
        e = min(s + CH, n)
        x = Hb[s:e, None, :] ^ Hb[None, :, :]
        d = popcnt[x].sum(axis=2).astype(np.uint8)

        # Self and lower triangle
        for k in range(e - s):
            d[k, :s + k + 1] = 255

        js, is_ = np.where(d <= threshold)
        for j, i in zip(js, is_):
            union(i, s + j)

    # Collect components
    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)

    # Return groups (as lists of indices), sorted by size descending
    groups = list(comps.values())
    groups.sort(key=len, reverse=True)
    return groups


def main() -> int:
    args = parse_args()

    # Support both folder naming conventions
    images_dir = args.source / "Images"
    labels_dir = args.source / "Labels"
    if not images_dir.is_dir():
        images_dir = args.source / "RDDC 2024_image"
    if not labels_dir.is_dir():
        labels_dir = args.source / "RDDC 2024_label"

    if not images_dir.is_dir():
        raise SystemExit(f"Images directory not found: {images_dir} (tried Images/ and RDDC 2024_image/)")
    if not labels_dir.is_dir():
        raise SystemExit(f"Labels directory not found: {labels_dir} (tried Labels/ and RDDC 2024_label/)")

    if args.clear and args.output.exists():
        shutil.rmtree(args.output)

    out_images = args.output / "images"
    out_labels = args.output / "labels"

    # Collect all label files
    label_files = sorted(labels_dir.glob("*.txt"), key=lambda p: p.stem)
    labeled_stems = {p.stem for p in label_files}

    # Find all images in a stable order before seeded split assignment.
    image_files = sorted_image_files(images_dir)

    # Partition into labeled and unlabeled
    labeled_images = [p for p in image_files if p.stem in labeled_stems]
    unlabeled_images = [p for p in image_files if p.stem not in labeled_stems]

    print(f"Found {len(image_files)} images, {len(label_files)} label files")
    print(f"  Labeled pairs: {len(labeled_images)}")
    print(f"  Unlabeled images: {len(unlabeled_images)}")

    if not labeled_images and not (args.include_unlabeled and unlabeled_images):
        raise SystemExit("No labeled images found and --include-unlabeled not set")

    # Build list of items to process
    items = []  # (image_path, label_path_or_None, is_labeled)
    for p in labeled_images:
        items.append((p, labels_dir / (p.stem + ".txt"), True))

    if args.include_unlabeled:
        for p in unlabeled_images:
            items.append((p, None, False))

    if not items:
        raise SystemExit("No items to process")

    # Assign splits
    rng = random.Random(args.seed)

    if args.split_mode == "block":
        # Block split by filename index
        blocks: dict[int, list[int]] = defaultdict(list)
        for idx, (img, _, _) in enumerate(items):
            _, index = frame_key(img)
            if index >= 0:
                blocks[index // max(args.block_size, 1)].append(idx)
        block_ids = sorted(blocks)
        rng.shuffle(block_ids)
        split_of = {}
        for block_id in block_ids:
            split = assign_split(block_id, args.block_size, args.val_blocks_every, args.test_blocks_every)
            for item_idx in blocks[block_id]:
                split_of[item_idx] = split

    elif args.split_mode == "hash":
        # Hash-based near-duplicate grouping
        image_paths = [item[0] for item in items]
        groups = find_near_duplicates(image_paths, args.hash_threshold, args.seed)
        print(f"Near-duplicate grouping: {len(groups)} groups, largest={len(groups[0]) if groups else 0}")

        # Assign each group to a split based on ratios
        split_of = {}
        group_splits = []
        for g in groups:
            group_splits.append(g)

        rng.shuffle(group_splits)
        n_train = int(len(group_splits) * args.train_ratio)
        n_val = int(len(group_splits) * args.val_ratio)
        for i, g in enumerate(group_splits):
            if i < n_train:
                s = "train"
            elif i < n_train + n_val:
                s = "val"
            else:
                s = "test"
            for item_idx in g:
                split_of[item_idx] = s

    else:  # random
        indices = list(range(len(items)))
        rng.shuffle(indices)
        n_train = int(len(items) * args.train_ratio)
        n_val = int(len(items) * args.val_ratio)
        split_of = {}
        for i, idx in enumerate(indices):
            if i < n_train:
                split_of[idx] = "train"
            elif i < n_train + n_val:
                split_of[idx] = "val"
            else:
                split_of[idx] = "test"

    # Process items
    counters: Counter = Counter()
    placement: Counter = Counter()
    processed = 0

    for idx, (image_path, label_path, is_labeled) in enumerate(items):
        split = split_of.get(idx, "train")

        # Get image dimensions (for box validation)
        try:
            from PIL import Image
            with Image.open(image_path) as im:
                img_width, img_height = im.size
        except Exception:
            counters["image_open_error"] += 1
            continue

        # Read and convert labels
        rows: list[str] = []
        if is_labeled and label_path is not None:
            try:
                label_text = label_path.read_text(encoding="utf-8").strip()
            except OSError:
                counters["label_read_error"] += 1
                continue

            if label_text:
                for line in label_text.splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        counters["malformed_label_line"] += 1
                        continue
                    try:
                        orig_cls = int(parts[0])
                    except ValueError:
                        counters["malformed_label_line"] += 1
                        continue

                    mapped = CLASS_MAP.get(orig_cls)
                    if mapped is None:
                        # Class 4 (Other) or any unknown -> skip, but count
                        cls_name = RDDC2024ID_CLASS_NAMES[orig_cls] if 0 <= orig_cls < len(RDDC2024ID_CLASS_NAMES) else f"unknown_{orig_cls}"
                        counters[f"skipped_unknown_class:{cls_name}"] += 1
                        continue

                    validated = validate_yolo_box(parts, img_width, img_height)
                    if validated is None:
                        counters["invalid_box_dropped"] += 1
                        continue
                    cx, cy, w, h = validated
                    rows.append(f"{CLASS_NAMES.index(mapped)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                    counters[f"boxes:{mapped}"] += 1

        # Place image and write label (keep even empty labels as hard negatives)
        how = place_image(image_path, out_images / split / image_path.name, args.mode)
        placement[f"{split}:{how}"] += 1
        label_out = out_labels / split / (image_path.stem + ".txt")
        label_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        counters[f"images:{split}"] += 1
        if is_labeled:
            counters[f"images_labeled:{split}"] += 1
        else:
            counters[f"images_unlabeled:{split}"] += 1
        processed += 1

        if processed % 2000 == 0:
            print(f"  ... {processed} frames written (latest: {split})", flush=True)

    # Build manifest
    total_images = sum(counters.get(f"images:{s}", 0) for s in ("train", "val", "test"))
    total_labeled = sum(counters.get(f"images_labeled:{s}", 0) for s in ("train", "val", "test"))
    total_unlabeled = sum(counters.get(f"images_unlabeled:{s}", 0) for s in ("train", "val", "test"))
    total_boxes = {k.split(":", 1)[1]: v for k, v in counters.items() if k.startswith("boxes:")}

    # Ensure output directory exists even if no images processed
    args.output.mkdir(parents=True, exist_ok=True)

    dataset_yaml = args.output / "dataset.yaml"
    dataset_yaml.write_text(
        "path: {path}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "{names}\n".format(
            path=args.output.resolve().as_posix(),
            names="".join(f"  {i}: {name}\n" for i, name in enumerate(CLASS_NAMES)),
        ),
        encoding="utf-8",
    )

    manifest = {
        "source": "RDDC2024-ID (Endurance Challenge Indonesia), GitHub endurancechallengeindonesia/RDDC2024-ID, MIT License",
        "class_map": {str(k): v for k, v in CLASS_MAP.items()},
        "class_names": CLASS_NAMES,
        "original_class_names": RDDC2024ID_CLASS_NAMES,
        "split_policy": {
            "mode": args.split_mode,
            "block_size_frames": args.block_size,
            "val_block_every": args.val_blocks_every,
            "test_block_every": args.test_blocks_every,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "hash_threshold": args.hash_threshold,
            "seed": args.seed,
            "image_order": "filename casefold, then filename",
            "note": "Near-duplicate groups (dHash Hamming <= threshold) assigned to one split. "
                    "RDDC2024-ID does not publish video IDs; blocks are derived from filename numeric sequence. "
                    "For hash mode, groups are formed by dHash then assigned to splits by ratio.",
        },
        "totals": {
            "all_images": len(image_files),
            "labeled_frames": total_labeled,
            "unlabeled_frames_included": total_unlabeled if args.include_unlabeled else 0,
            "unlabeled_frames_excluded": len(unlabeled_images) if not args.include_unlabeled else 0,
            "boxes_by_class": dict(sorted(total_boxes.items())),
        },
        "excluded_counts": {
            k: v for k, v in sorted(counters.items())
            if k.startswith("skipped_") or k.endswith("_dropped") or k.endswith("_error") or k.startswith("missing_image:")
        },
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Output      : {args.output}")
    print(f"Frames      : {total_images} total "
          f"(train={counters.get('images:train', 0)}, "
          f"val={counters.get('images:val', 0)}, "
          f"test={counters.get('images:test', 0)})")
    print(f"  Labeled   : {total_labeled}")
    if args.include_unlabeled:
        print(f"  Unlabeled : {total_unlabeled}")
    else:
        print(f"  Unlabeled : 0 (excluded {len(unlabeled_images)})")
    print(f"Boxes       : {dict(sorted(total_boxes.items()))}")

    excluded = {k: v for k, v in sorted(counters.items())
                if k.startswith("skipped_") or k.endswith("_dropped") or k.endswith("_error")}
    if excluded:
        print(f"Excluded    : {excluded}")
        outside_map = sum(v for k, v in excluded.items() if k.startswith("skipped_unknown_class"))
        print(f"Outside map : {outside_map} boxes (classes absent from CLASS_MAP)")
    print(f"Dataset YAML: {dataset_yaml}")
    return 0


if __name__ == "__main__":
    sys.exit(main())