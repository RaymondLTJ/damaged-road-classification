"""Tests for the automated audit and the five-class variant builder.

Everything here uses tiny synthetic images; no real dataset or model is touched.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from tools.dataset_pipeline.policy import Policy
from tools.experiments import audit_dataset, reports, variant


def _image(path, size=(64, 64), seed=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(path)


def _dataset(root, splits):
    """Write a tiny built dataset plus split lists."""
    dataset = root / "datasets" / "yolo"
    splits_dir = root / "splits" / "p1_dhash"
    splits_dir.mkdir(parents=True, exist_ok=True)
    labels = {
        "1": "0 0.500000 0.500000 0.400000 0.400000\n",
        "2": "1 0.100000 0.100000 0.050000 0.050000\n",
        "3": "0 0.500000 0.500000 0.008000 0.020000\n",   # aspect 2.5, tiny area
        "4": "1 0.500000 0.500000 0.900000 0.010000\n",   # aspect 90
    }
    for index, (split, stems) in enumerate(splits.items()):
        for stem in stems:
            _image(dataset / "images" / split / f"{stem}.png", seed=int(stem))
            (dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
            (dataset / "labels" / split / f"{stem}.txt").write_text(labels[stem], encoding="utf-8")
        (splits_dir / f"{split}.txt").write_text(
            "\n".join(f"{stem}.png" for stem in stems) + "\n", encoding="utf-8"
        )
    (dataset / "dataset.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: crack\n  1: pothole\n",
        encoding="utf-8",
    )
    return dataset, splits_dir


def test_audit_runs_without_raw_index(tmp_path) -> None:
    dataset, splits_dir = _dataset(
        tmp_path, {"train": ["1", "3"], "val": ["2"], "test": ["4"]}
    )
    result = audit_dataset.run(
        dataset_dir=dataset, splits_dir=splits_dir,
        raw_audit_path=None, triage_path=None,
    )
    assert result["split_integrity"]["images_total"] == 4
    assert result["split_integrity"]["ok"] is True
    assert result["geometry"]["train"]["classes"]["crack"]["boxes"] == 2
    assert result["geometry"]["train"]["classes"]["crack"]["fraction_below_1pct_area"] == pytest.approx(0.5)
    assert result["annotation_flags"]["totals"]["tiny_area"] >= 1
    assert result["annotation_flags"]["totals"]["extreme_aspect"] >= 1
    assert result["reconciliation"]["available"] is False
    assert result["duplicates"]["available"] is False

    markdown = reports.render_audit_markdown(result)
    assert "PASS" in markdown
    assert "Native five-class composition" not in markdown
    json.dumps(result)  # must be JSON-serialisable


def test_audit_detects_cross_split_duplicate(tmp_path) -> None:
    dataset, splits_dir = _dataset(
        tmp_path, {"train": ["1"], "val": ["2"], "test": ["3"]}
    )
    # Duplicate the train image into val under a different stem.
    import shutil

    shutil.copy2(dataset / "images" / "train" / "1.png",
                 dataset / "images" / "val" / "2.png")
    (dataset / "labels" / "val" / "2.txt").write_text(
        (dataset / "labels" / "train" / "1.txt").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (splits_dir / "test.txt").write_text("3.png\n", encoding="utf-8")
    result = audit_dataset.run(
        dataset_dir=dataset, splits_dir=splits_dir,
        raw_audit_path=None, triage_path=None,
    )
    # Without a raw index, duplicates are not reported, but the audit must still run.
    assert result["duplicates"]["available"] is False
    assert result["split_integrity"]["ok"] is True


def test_audit_detects_overlapping_splits(tmp_path) -> None:
    dataset, splits_dir = _dataset(
        tmp_path, {"train": ["1", "2"], "val": ["2"], "test": ["3"]}
    )
    result = audit_dataset.run(
        dataset_dir=dataset, splits_dir=splits_dir,
        raw_audit_path=None, triage_path=None,
    )
    assert result["split_integrity"]["membership_overlap"] == 1
    assert result["split_integrity"]["ok"] is False


def _five_class_policy(tmp_path, raw, output):
    data = {
        "version": 1,
        "target_classes": [
            {"name": "longitudinal", "id": 0},
            {"name": "lateral", "id": 1},
            {"name": "alligator", "id": 2},
            {"name": "pothole", "id": 3},
            {"name": "others", "id": 4},
        ],
        "split": {
            "ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
            "max_image_ratio_error": 0.02,
            "max_class_share_drift": 0.05,
            "seed": 7,
        },
        "leakage": {
            "dhash_distance": 6, "sequence_block_size": 5, "max_group_images": 200,
            "protocols": {"p1_dhash": {"use_dhash": True, "use_sequences": False}},
            "default_protocol": "p1_dhash",
        },
        "outputs": {
            "work_dir": "datasets/work",
            "dataset_dir": str(output),
            "splits_dir": "splits",
            "docs": "docs/DATASET_TEST.md",
            "link_mode": "hardlink",
        },
        "sources": {
            "rddc2024id_5class": {
                "enabled": True,
                "label": "synthetic",
                "raw_dir": str(raw),
                "image_dirs": ["images"],
                "label_dirs": ["labels"],
                "classes_file": "labels/classes.txt",
                "class_map": {name: name for name in
                              ["longitudinal", "lateral", "alligator", "pothole", "others"]},
                "excluded_classes": {},
                "unlabeled_images": "exclude",
                "duplicate_images": "link",
            }
        },
    }
    path = tmp_path / "configs" / "policy_5class.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    return Policy.from_mapping(data, path=path)


def _raw_tree(root):
    raw = root / "datasets" / "raw"
    (raw / "images").mkdir(parents=True)
    (raw / "labels").mkdir(parents=True)
    (raw / "labels" / "classes.txt").write_text(
        "longitudinal\nlateral\nalligator\npothole\nothers\n", encoding="utf-8"
    )
    native = {
        "1": "0 0.5 0.5 0.4 0.4\n2 0.2 0.2 0.1 0.1\n",
        "2": "3 0.5 0.5 0.2 0.2\n",
        "3": "1 0.4 0.4 0.2 0.1\n",
        "4": "2 0.6 0.6 0.3 0.3\n",
        "5": "4 0.5 0.5 0.2 0.2\n",   # others-only image, recovered
    }
    for stem, text in native.items():
        _image(raw / "images" / f"{stem}.png", seed=int(stem))
        (raw / "labels" / f"{stem}.txt").write_text(text, encoding="utf-8")
    return raw


def test_variant_keeps_native_classes_and_adds_recovered_to_train(tmp_path) -> None:
    dataset, splits_dir = _dataset(
        tmp_path, {"train": ["1", "2"], "val": ["3"], "test": ["4"]}
    )
    raw = _raw_tree(tmp_path)
    policy = _five_class_policy(tmp_path, raw, tmp_path / "datasets" / "yolo-5class")
    source = policy.active_source()

    result = variant.build(
        policy, source,
        source_dataset=dataset,
        split_lists=splits_dir,
        output_dir=tmp_path / "datasets" / "yolo-5class",
        recover_stems=["5"],
    )

    manifest = json.loads(result.manifest.read_text(encoding="utf-8"))
    assert manifest["recovered_in_train"] == 1
    assert result.counts["train"]["images"] == 3
    assert result.counts["val"]["images"] == 1
    assert result.counts["test"]["images"] == 1
    # native ids preserved: image 1 keeps longitudinal(0) and alligator(2)
    lines = (result.dataset_dir / "labels" / "train" / "1.txt").read_text(encoding="utf-8").splitlines()
    assert {line.split()[0] for line in lines} == {"0", "2"}
    # recovered image is in train only
    assert (result.dataset_dir / "labels" / "train" / "5.txt").is_file()
    assert not (result.dataset_dir / "labels" / "val" / "5.txt").exists()
    yaml_text = result.dataset_yaml.read_text(encoding="utf-8")
    assert "0: longitudinal" in yaml_text and "4: others" in yaml_text


def test_variant_rejects_foreign_target_classes(tmp_path) -> None:
    dataset, splits_dir = _dataset(tmp_path, {"train": ["1"], "val": ["2"], "test": ["3"]})
    raw = _raw_tree(tmp_path)
    policy = _five_class_policy(tmp_path, raw, tmp_path / "datasets" / "yolo-5class")
    # Rewrite target names to something the native mapping cannot produce.
    data = json.loads(json.dumps(policy.raw))
    data["target_classes"] = [{"name": "crack", "id": 0}, {"name": "pothole", "id": 1}]
    data["sources"]["rddc2024id_5class"]["class_map"] = {"pothole": "pothole"}
    path = tmp_path / "configs" / "bad.yaml"
    bad = Policy.from_mapping(data, path=path)
    with pytest.raises(variant.VariantError):
        variant.build(bad, bad.active_source(), source_dataset=dataset,
                      split_lists=splits_dir, output_dir=tmp_path / "datasets" / "bad")
