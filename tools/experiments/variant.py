"""Materialise an alternative-class taxonomy dataset on the *same* images.

The committed two-class dataset is immutable. This builder writes a new dataset
directory whose images and split membership are copied from the committed split
lists, but whose labels keep the native five classes. That makes the taxonomy
experiment controlled: the only difference between the two datasets is the
class space.

Optionally it appends currently excluded images to **train only**. Those images
are only valid in a five-class world (they contain `others` boxes), so they are
part of the separate data-size experiment and never touch val/test.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import shutil

from . import common

VALID_TARGETS = ("longitudinal", "lateral", "alligator", "pothole", "others")

# Native class name -> native id, in the release's classes.txt order.
NATIVE_IDS = {name: index for index, name in enumerate(common.NATIVE_CLASSES)}


class VariantError(RuntimeError):
    pass


@dataclasses.dataclass
class VariantResult:
    dataset_dir: pathlib.Path
    dataset_yaml: pathlib.Path
    manifest: pathlib.Path
    counts: dict
    recovered_in_train: int


def _guard(path: pathlib.Path) -> None:
    resolved = path.resolve()
    if len(resolved.parts) < 3 or "datasets" not in resolved.parts:
        raise VariantError(f"refusing to write a variant dataset outside datasets/: {resolved}")


def _list_members(path: pathlib.Path) -> list[str]:
    return [pathlib.Path(line.strip()).stem
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _index_images(source) -> dict[str, pathlib.Path]:
    """stem -> raw image path, across every configured image directory."""
    index: dict[str, pathlib.Path] = {}
    for pattern in source.image_dirs:
        base = source.raw_dir / pattern
        files = sorted(base.rglob("*")) if base.is_dir() else sorted(source.raw_dir.glob(pattern))
        for path in files:
            if path.is_file() and path.suffix.lower() in source.image_extensions:
                index[path.stem] = path
    return index


def _link_or_copy(src: pathlib.Path, dst: pathlib.Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    if mode == "symlink":
        try:
            dst.symlink_to(src.resolve())
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _label_text(stem: str, raw_labels: pathlib.Path, target_ids: dict[str, int],
                drop: set[str], class_names: dict[int, str]) -> str:
    path = raw_labels / f"{stem}.txt"
    if not path.is_file():
        return ""
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            native_id = int(float(parts[0]))
            cx, cy, w, h = (float(value) for value in parts[1:])
        except ValueError:
            continue
        name = class_names.get(native_id)
        if name is None or name in drop or name not in target_ids:
            continue
        if not (0 < w <= 1 and 0 < h <= 1):
            continue
        x1, y1 = cx - w / 2, cy - h / 2
        x2, y2 = cx + w / 2, cy + h / 2
        if x1 < -1e-4 or y1 < -1e-4 or x2 > 1 + 1e-4 or y2 > 1 + 1e-4:
            continue
        lines.append(
            f"{target_ids[name]} {min(max(cx,0.0),1.0):.6f} {min(max(cy,0.0),1.0):.6f} "
            f"{min(max(w,0.0),1.0):.6f} {min(max(h,0.0),1.0):.6f}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def build(
    policy,
    source,
    *,
    source_dataset: pathlib.Path = common.DEFAULT_DATASET_DIR,
    split_lists: pathlib.Path = common.DEFAULT_SPLITS_DIR,
    output_dir: pathlib.Path | None = None,
    recover_stems: list[str] | None = None,
    link_mode: str = "hardlink",
) -> VariantResult:
    """Write the variant dataset described by ``policy``.

    ``policy`` is expected to declare the native five classes as target classes
    (``configs/dataset_policy_5class.yaml``). ``recover_stems`` is the vetted
    list from the automated audit; it is appended to train only.
    """
    target_names = [tc.name for tc in policy.target_classes]
    unknown = sorted(set(target_names) - set(VALID_TARGETS))
    if unknown:
        raise VariantError(f"variant target classes must be native RDDC2024 classes, got {unknown}")
    target_ids = {name: policy.class_id(name) for name in target_names}
    drop = set(source.excluded_classes)

    output_dir = output_dir or policy.outputs.dataset_dir
    _guard(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    class_names = {}
    for native_id, name in enumerate(common.NATIVE_CLASSES):
        class_names[native_id] = name
    raw_labels = source.raw_dir / source.label_dirs[0]
    images = _index_images(source)
    recover_stems = sorted(set(recover_stems or []))

    members: dict[str, list[str]] = {}
    for split in common.SPLITS:
        members[split] = _list_members(split_lists / f"{split}.txt")
    overlap = set(members["train"]) & set(recover_stems)
    members["train"] = sorted(set(members["train"]) | set(recover_stems))

    missing_images = [stem for stem in members["train"] + members["val"] + members["test"]
                      if stem not in images]
    if missing_images:
        raise VariantError(f"{len(missing_images)} images not found in the raw tree, "
                           f"e.g. {missing_images[:5]}")

    fingerprint = hashlib.sha256()
    counts: dict[str, dict] = {}
    for split in common.SPLITS:
        counts[split] = {"images": 0, "total_boxes": 0,
                         **{name: 0 for name in target_names}}
        for stem in members[split]:
            text = _label_text(stem, raw_labels, target_ids, drop, class_names)
            if not text:
                # Never write an image with no usable label into the variant:
                # an empty label would be a false negative.
                continue
            source_image = images[stem]
            _link_or_copy(source_image, output_dir / "images" / split / source_image.name, link_mode)
            (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
            (output_dir / "labels" / split / f"{stem}.txt").write_text(text, encoding="utf-8")
            counts[split]["images"] += 1
            counts[split]["total_boxes"] += len(text.splitlines())
            for line in text.splitlines():
                target_id = int(line.split()[0])
                counts[split][target_names[target_id]] += 1
            fingerprint.update(f"{split}|{stem}|{text}".encode("utf-8"))

    names = "\n".join(f"  {policy.class_id(name)}: {name}" for name in target_names)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_yaml = output_dir / "dataset.yaml"
    dataset_yaml.write_text(
        "# Generated by tools/experiments/variant.py - do not edit by hand.\n"
        f"# derived from {split_lists.as_posix()}\n"
        f"path: {output_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )

    manifest = {
        "generated_at": common.utc_now(),
        "kind": "taxonomy_variant",
        "policy_fingerprint": policy.fingerprint(),
        "source_dataset": source_dataset.as_posix(),
        "split_lists": split_lists.as_posix(),
        "target_classes": {policy.class_id(name): name for name in target_names},
        "dropped_native_classes": sorted(drop),
        "native_classes": list(common.NATIVE_CLASSES),
        "counts": counts,
        "totals": {
            "images": sum(entry["images"] for entry in counts.values()),
            "boxes": sum(entry["total_boxes"] for entry in counts.values()),
        },
        "recovered_in_train": len(set(recover_stems) - overlap),
        "recovered_already_in_train": len(overlap),
        "dataset_fingerprint": fingerprint.hexdigest(),
        "notes": [
            "Images and split membership come from the committed p1_dhash lists.",
            "Recovered images are appended to train only; val and test are unchanged.",
            "Labels keep the native class ids declared in dataset.yaml.",
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    return VariantResult(output_dir, dataset_yaml, manifest_path, counts,
                         manifest["recovered_in_train"])
