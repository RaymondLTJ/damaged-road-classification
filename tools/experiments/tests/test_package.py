"""Tests for dataset packaging/remap used to move data to the training runtime."""

from __future__ import annotations

import json
import zipfile

import pytest

from tools.experiments import package_dataset


def _built_dataset(root):
    dataset = root / "yolo"
    for split, stems in {"train": ["1", "2"], "val": ["3"], "test": ["4"]}.items():
        (dataset / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
        for stem in stems:
            (dataset / "images" / split / f"{stem}.png").write_bytes(b"not really an image")
            (dataset / "labels" / split / f"{stem}.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )
    (dataset / "dataset.yaml").write_text(
        "path: C:/elsewhere/yolo\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: crack\n  1: pothole\n",
        encoding="utf-8",
    )
    (dataset / "manifest.json").write_text(
        json.dumps({"dataset_fingerprint": "abc"}), encoding="utf-8"
    )
    return dataset


def test_package_contains_every_split_and_a_checksum(tmp_path) -> None:
    dataset = _built_dataset(tmp_path)
    out = tmp_path / "dist" / "dataset.zip"
    result = package_dataset.build(dataset, out)

    assert out.is_file()
    assert result["bytes"] == out.stat().st_size
    assert len(result["sha256"]) == 64
    assert result["counts"]["images"] == {"train": 2, "val": 1, "test": 1}

    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
    assert {"dataset.yaml", "manifest.json"} <= names
    assert "images/train/1.png" in names
    assert "labels/val/3.txt" in names


def test_package_requires_a_manifest(tmp_path) -> None:
    dataset = _built_dataset(tmp_path)
    (dataset / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError):
        package_dataset.build(dataset, tmp_path / "out.zip")


def test_package_ignores_cache_files_next_to_images(tmp_path) -> None:
    """`cache: disk` leaves <stem>.npy beside each image; it is not dataset content."""
    dataset = _built_dataset(tmp_path)
    (dataset / "images" / "train" / "1.npy").write_bytes(b"\x93NUMPY")
    out = tmp_path / "dataset.zip"
    result = package_dataset.build(dataset, out)

    assert result["counts"]["images"] == {"train": 2, "val": 1, "test": 1}
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
    assert "images/train/1.npy" not in names
    assert "images/train/1.png" in names


def test_image_index_prefers_the_image_over_its_cache_file(tmp_path) -> None:
    from tools.experiments import common

    dataset = _built_dataset(tmp_path)
    (dataset / "images" / "train" / "1.npy").write_bytes(b"\x93NUMPY")
    index = common.image_index(dataset, "train")
    assert index["1"].name == "1.png"
    assert "1" in index and len(index) == 2


def test_remap_points_the_yaml_at_the_new_location(tmp_path) -> None:
    dataset = _built_dataset(tmp_path)
    path = package_dataset.remap(dataset)
    text = path.read_text(encoding="utf-8")
    assert f"path: {dataset.resolve().as_posix()}" in text
    assert "C:/elsewhere" not in text
    # The rest of the file is untouched.
    assert "names:\n  0: crack\n  1: pothole" in text
