"""End-to-end: synthetic raw tree -> audit -> triage -> split -> build -> verify."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image

from tools.dataset_pipeline import audit, builder, grouping, report, triage, verify
from tools.dataset_pipeline.splitting import SplitResult, split

IMAGE_COUNT = 300


def _write_raw_tree(tmp_path):
    raw = tmp_path / "datasets" / "raw"
    images = raw / "images"
    labels = raw / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    (labels / "classes.txt").write_text("crack\npothole\nothers\n", encoding="utf-8")

    rng = np.random.default_rng(1234)
    for index in range(1, IMAGE_COUNT + 1):
        array = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        Image.fromarray(array).save(images / f"{index}.png")
        lines = ["0 0.500000 0.500000 0.400000 0.400000"]
        if index % 3 == 0:
            lines.append("1 0.200000 0.200000 0.100000 0.100000")
        (labels / f"{index}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_pipeline_end_to_end(tmp_path, make_policy) -> None:
    _write_raw_tree(tmp_path)
    policy = make_policy()
    source = policy.active_source()

    audit_result = audit.scan(source)
    assert audit_result.summary["counts"]["images"] == IMAGE_COUNT
    assert audit_result.summary["counts"]["images_missing_annotation"] == 0

    keep = triage.classify(audit_result.records, policy, source, {})
    assert len(keep.keep) == IMAGE_COUNT

    groups = grouping.build(
        list(keep.keep),
        {stem: record.dhash for stem, record in audit_result.records.items()},
        policy,
        "p1_dhash",
    )
    result = split(groups, keep, policy)

    build = builder.build(policy, source, audit_result.records, keep, result, audit_result.summary)
    assert sum(entry["images"] for entry in build.counts.values()) == IMAGE_COUNT

    dataset_yaml = build.dataset_yaml.read_text(encoding="utf-8")
    assert "0: crack" in dataset_yaml
    assert "1: pothole" in dataset_yaml

    verdict = verify.verify(
        policy, source, audit_result.records, result.assignment, groups, build.dataset_dir
    )
    assert verdict.ok, verdict.failures
    assert verdict.checks["images_total"] == IMAGE_COUNT
    assert verdict.checks["leakage_groups_spanning_splits"] == 0
    assert verdict.checks["invalid_label_lines"] == 0

    meta_path = build.splits_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["seed"] == policy.split.seed
    assert meta["protocol"] == "p1_dhash"
    assert meta["policy_fingerprint"] == policy.fingerprint()
    assert meta["dataset_fingerprint"] == build.fingerprint
    for name in ("train", "val", "test"):
        listing = (build.splits_dir / f"{name}.txt").read_text(encoding="utf-8")
        assert listing.strip()

    text = report.render(
        policy,
        source,
        audit_result.summary,
        keep.stats(),
        {"p1_dhash": result.stats},
        {},
        build,
        verdict,
        build.splits_dir / "train.txt",
        build.splits_dir / "meta.json",
    )
    assert "image-level presence" in text
    assert policy.outputs.docs.is_file()

    # The fingerprint must identify the split layout, not just the file set.
    swapped = dict(result.assignment)
    first = next(stem for stem, split in swapped.items() if split == "train")
    second = next(stem for stem, split in swapped.items() if split == "val")
    swapped[first], swapped[second] = swapped[second], swapped[first]
    moved = SplitResult(protocol=result.protocol, assignment=swapped, stats=result.stats)
    moved_contents = builder.collect_contents(
        policy, source, audit_result.records, keep, moved
    )
    assert moved_contents.fingerprint != build.fingerprint
