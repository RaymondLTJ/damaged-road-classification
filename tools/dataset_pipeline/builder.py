"""Stage 5 - materialise the YOLO dataset and the committed split lists.

Images are hard-linked (falling back to a copy) so three protocol variants do
not cost three copies of the data on a local disk. Only the tiny split lists
and metadata are written outside the generated dataset directory.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import re
import shutil
from datetime import datetime, timezone

from .audit import Record
from .policy import REPO_ROOT, Policy, SourcePolicy
from .splitting import SPLITS, SplitResult
from .triage import TriageResult

_SAFE_STEM = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class BuildError(RuntimeError):
    """The dataset cannot be written safely."""


@dataclasses.dataclass
class BuildResult:
    dataset_dir: pathlib.Path
    dataset_yaml: pathlib.Path
    manifest: pathlib.Path
    splits_dir: pathlib.Path
    fingerprint: str
    counts: dict


def _guard_dataset_dir(path: pathlib.Path) -> None:
    """Only ever delete a directory we created under the configured datasets root."""
    resolved = path.resolve()
    if resolved.parent == resolved or len(resolved.parts) < 3:
        raise BuildError(f"refusing to use {resolved} as a dataset directory")
    if "datasets" not in resolved.parts:
        raise BuildError(f"refusing to write a dataset outside the datasets/ directory: {resolved}")


def _link_or_copy(src: pathlib.Path, dst: pathlib.Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass  # different volume or filesystem without hard links
    if mode == "symlink":
        try:
            dst.symlink_to(src.resolve(), target_is_directory=False)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _label_text(boxes, source: SourcePolicy, policy: Policy) -> str:
    lines = []
    for box in sorted(boxes, key=lambda b: (b.class_name, b.x1, b.y1)):
        target = source.class_map.get(box.class_name)
        if target is None:
            continue
        cid = policy.class_id(target)
        cx = (box.x1 + box.x2) / 2.0
        cy = (box.y1 + box.y2) / 2.0
        w = box.x2 - box.x1
        h = box.y2 - box.y1
        if w <= 0 or h <= 0:
            continue
        lines.append(
            f"{cid} {min(max(cx,0.0),1.0):.6f} {min(max(cy,0.0),1.0):.6f} "
            f"{min(max(w,0.0),1.0):.6f} {min(max(h,0.0),1.0):.6f}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


@dataclasses.dataclass
class Contents:
    """Everything the split lists and the dataset are derived from."""

    fingerprint: str
    labels: dict[str, str]
    counts: dict[str, dict[str, int]]
    filenames: dict[str, list[str]]


def collect_contents(
    policy: Policy,
    source: SourcePolicy,
    records: dict[str, Record],
    keep: TriageResult,
    split_result: SplitResult,
) -> Contents:
    """Compute labels, counts and the dataset fingerprint without writing files."""
    fingerprint = hashlib.sha256()
    labels: dict[str, str] = {}
    counts = {split: {"images": 0, "labels": 0, "crack_boxes": 0, "pothole_boxes": 0} for split in SPLITS}
    filenames: dict[str, list[str]] = {split: [] for split in SPLITS}

    for stem in sorted(split_result.assignment):
        split = split_result.assignment[stem]
        record = records[stem]
        label = _label_text(keep.keep[stem].boxes, source, policy)
        labels[stem] = label

        fingerprint.update(f"{split}|{stem}|{record.sha256}|{label}".encode("utf-8"))
        counts[split]["images"] += 1
        counts[split]["labels"] += 1
        for line in label.splitlines():
            first = line.split()[0]
            if first == str(policy.class_id("crack")):
                counts[split]["crack_boxes"] += 1
            elif first == str(policy.class_id("pothole")):
                counts[split]["pothole_boxes"] += 1
        filenames[split].append(f"{stem}{record.suffix}")

    return Contents(fingerprint.hexdigest(), labels, counts, filenames)


def write_split_lists(
    policy: Policy,
    source: SourcePolicy,
    split_result: SplitResult,
    contents: Contents,
    triage_stats: dict,
    *,
    built: bool = False,
    generated_at: str | None = None,
    dataset_yaml: pathlib.Path | None = None,
) -> tuple[pathlib.Path, str]:
    """Write the committed split lists and their reproducible metadata."""
    splits_dir = policy.outputs.splits_dir / source.key / split_result.protocol
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        listing = "\n".join(sorted(contents.filenames[split])) + "\n"
        (splits_dir / f"{split}.txt").write_text(listing, encoding="utf-8")

    generated_at = generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta = {
        "source": source.key,
        "protocol": split_result.protocol,
        "seed": policy.split.seed,
        "policy_fingerprint": policy.fingerprint(),
        "dataset_fingerprint": contents.fingerprint,
        "generated_at": generated_at,
        "built": built,
        "counts": contents.counts,
        "split_stats": split_result.stats,
        "triage": triage_stats,
        "class_share_metric": split_result.stats["class_share_metric"],
    }
    if built and dataset_yaml is not None:
        meta["dataset_yaml"] = dataset_yaml.as_posix()
    (splits_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return splits_dir, generated_at


def build(
    policy: Policy,
    source: SourcePolicy,
    records: dict[str, Record],
    keep: TriageResult,
    split_result: SplitResult,
    audit_summary: dict,
) -> BuildResult:
    for stem in split_result.assignment:
        if not _SAFE_STEM.match(stem):
            raise BuildError(
                f"stem {stem!r} contains characters that should not be published in a split "
                "list; inspect the filenames before committing"
            )

    dataset_dir = policy.outputs.dataset_dir
    _guard_dataset_dir(dataset_dir)
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    for split in SPLITS:
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    contents = collect_contents(policy, source, records, keep, split_result)
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for stem in sorted(split_result.assignment):
        split = split_result.assignment[stem]
        record = records[stem]
        image_name = f"{stem}{record.suffix}"
        _link_or_copy(
            REPO_ROOT / record.image_path,
            dataset_dir / "images" / split / image_name,
            policy.outputs.link_mode,
        )
        (dataset_dir / "labels" / split / f"{stem}.txt").write_text(
            contents.labels[stem], encoding="utf-8"
        )

    dataset_fingerprint = contents.fingerprint
    counts = contents.counts

    names = "\n".join(f"  {tc.id}: {tc.name}" for tc in policy.target_classes)
    dataset_yaml = dataset_dir / "dataset.yaml"
    dataset_yaml.write_text(
        "# Generated by tools/dataset_pipeline - do not edit by hand.\n"
        f"# protocol: {split_result.protocol}  seed: {policy.split.seed}\n"
        f"# policy fingerprint: {policy.fingerprint()}\n"
        f"path: {dataset_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )

    # -- committed split lists ---------------------------------------------
    triage_stats = keep.stats()
    splits_dir, generated_at = write_split_lists(
        policy,
        source,
        split_result,
        contents,
        triage_stats,
        built=True,
        generated_at=generated_at,
        dataset_yaml=dataset_yaml,
    )

    manifest = {
        "source": source.key,
        "source_label": source.label,
        "generated_at": generated_at,
        "protocol": split_result.protocol,
        "seed": policy.split.seed,
        "policy_fingerprint": policy.fingerprint(),
        "dataset_fingerprint": dataset_fingerprint,
        "class_share_metric": split_result.stats["class_share_metric"],
        "target_classes": {tc.id: tc.name for tc in policy.target_classes},
        "counts": counts,
        "totals": {
            "images": sum(c["images"] for c in counts.values()),
            "crack_boxes": sum(c["crack_boxes"] for c in counts.values()),
            "pothole_boxes": sum(c["pothole_boxes"] for c in counts.values()),
        },
        "split_stats": split_result.stats,
        "triage": triage_stats,
        "raw_audit_counts": audit_summary["counts"],
        "files": {
            "dataset_yaml": dataset_yaml.as_posix(),
            "splits": splits_dir.as_posix(),
        },
        "notes": [
            "Images are hard-linked from the raw tree; the raw files are never modified.",
            "Split lists contain dataset filenames only (numeric stems, no personal data).",
        ],
    }
    manifest_path = dataset_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    return BuildResult(
        dataset_dir=dataset_dir,
        dataset_yaml=dataset_yaml,
        manifest=manifest_path,
        splits_dir=splits_dir,
        fingerprint=dataset_fingerprint,
        counts=counts,
    )
