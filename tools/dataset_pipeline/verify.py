"""Stage 6 - independently verify what was built.

This never trusts the builder: it re-reads every label, decodes every image,
checks that no leakage group spans splits, and measures how far the nearest
training neighbour is for every test image. Any failure is returned as a list
so the CLI can exit non-zero.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np
from PIL import Image

from .audit import Record
from .grouping import GroupingResult
from .imaging import dhash_matrix
from .policy import Policy, SourcePolicy

REQUIRED_FIELDS = 5


@dataclasses.dataclass
class VerifyResult:
    ok: bool
    checks: dict
    failures: list[str]

    def to_json(self) -> dict:
        return {"ok": self.ok, "checks": self.checks, "failures": self.failures}


def verify(
    policy: Policy,
    source: SourcePolicy,
    records: dict[str, Record],
    assignment: dict[str, str],
    grouping: GroupingResult,
    dataset_dir: pathlib.Path,
) -> VerifyResult:
    failures: list[str] = []
    checks: dict = {}

    # -- file presence and disjointness ------------------------------------
    seen: dict[str, str] = {}
    per_split: dict[str, int] = {}
    duplicates = 0
    for split in ("train", "val", "test"):
        images = sorted((dataset_dir / "images" / split).glob("*"))
        labels = sorted((dataset_dir / "labels" / split).glob("*.txt"))
        per_split[split] = len(images)
        for image in images:
            if image.stem in seen:
                duplicates += 1
                failures.append(f"stem {image.stem} appears in both {seen[image.stem]} and {split}")
            seen[image.stem] = split
        if len(images) != len(labels):
            failures.append(
                f"{split}: {len(images)} images but {len(labels)} label files"
            )
    checks["images_per_split"] = per_split
    checks["images_total"] = len(seen)
    checks["duplicate_stems_across_splits"] = duplicates
    if len(seen) != len(assignment):
        failures.append(
            f"built {len(seen)} images but split assignment has {len(assignment)}"
        )

    # -- label validity -----------------------------------------------------
    bad_labels = 0
    box_counts = {"crack": 0, "pothole": 0}
    names = {tc.id: tc.name for tc in policy.target_classes}
    for split in ("train", "val", "test"):
        for label in (dataset_dir / "labels" / split).glob("*.txt"):
            for line in label.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != REQUIRED_FIELDS:
                    bad_labels += 1
                    continue
                try:
                    cid = int(parts[0])
                    cx, cy, w, h = (float(v) for v in parts[1:])
                except ValueError:
                    bad_labels += 1
                    continue
                if cid not in names or w <= 0 or h <= 0:
                    bad_labels += 1
                    continue
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and w <= 1.0 and h <= 1.0):
                    bad_labels += 1
                    continue
                box_counts[names[cid]] += 1
    checks["invalid_label_lines"] = bad_labels
    checks["box_counts"] = box_counts
    if bad_labels:
        failures.append(f"{bad_labels} invalid label lines in the built dataset")

    # -- images decode ------------------------------------------------------
    unreadable = 0
    for split in ("train", "val", "test"):
        for image in (dataset_dir / "images" / split).glob("*"):
            try:
                with Image.open(image) as handle:
                    handle.verify()
            except Exception:
                unreadable += 1
    checks["unreadable_images"] = unreadable
    if unreadable:
        failures.append(f"{unreadable} images could not be decoded")

    # -- leakage groups never span splits ----------------------------------
    spanning = [
        group_id
        for group_id, members in grouping.groups.items()
        if len({assignment[stem] for stem in members if stem in assignment}) > 1
    ]
    checks["leakage_groups_spanning_splits"] = len(spanning)
    if spanning:
        failures.append(f"{len(spanning)} leakage groups span more than one split")

    # -- empirical leak audit ----------------------------------------------
    leak = _leak_audit(policy, records, assignment, grouping)
    checks["leak_audit"] = leak
    if leak["pairs_at_or_below_threshold"]:
        failures.append(
            f"{leak['pairs_at_or_below_threshold']} test images have a train neighbour "
            f"within dHash {leak['threshold']}"
        )

    return VerifyResult(ok=not failures, checks=checks, failures=failures)


def _leak_audit(
    policy: Policy,
    records: dict[str, Record],
    assignment: dict[str, str],
    grouping: GroupingResult,
) -> dict:
    threshold = policy.leakage.dhash_distance
    test = sorted(s for s, split in assignment.items() if split == "test" and records[s].dhash)
    train = sorted(s for s, split in assignment.items() if split == "train" and records[s].dhash)
    result = {
        "threshold": threshold,
        "test_images": len(test),
        "train_images": len(train),
        "min_distance": None,
        "median_min_distance": None,
        "pairs_at_or_below_threshold": 0,
        "histogram": {},
    }
    if not test or not train:
        return result
    ordered = test + train
    dhashes = {stem: records[stem].dhash for stem in ordered}
    matrix = dhash_matrix(ordered, dhashes)
    window = matrix[: len(test), len(test):]
    minima = window.min(axis=1)
    result["min_distance"] = int(minima.min())
    result["median_min_distance"] = float(np.median(minima))
    result["pairs_at_or_below_threshold"] = int((minima <= threshold).sum())
    values, counts = np.unique(minima, return_counts=True)
    result["histogram"] = {str(int(v)): int(c) for v, c in zip(values, counts)}
    # how similar are same-group neighbours, for context
    result["use_sequences"] = grouping.options.get("use_sequences", False)
    result["use_dhash"] = grouping.options.get("use_dhash", False)
    return result
