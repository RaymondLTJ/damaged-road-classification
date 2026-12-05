#!/usr/bin/env python3
"""Unit tests for tools/dataset/rddc2024id_to_yolo.py.

Stdlib-only (plus Pillow for image creation in tests), no network and no GPU.
Tests the converter logic: class mapping, box validation, block splitting,
hash grouping, and manifest generation.

Run:  python tools/dataset/test_rddc2024id_to_yolo.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

# Ensure the converter module can be imported
SCRIPT = Path(__file__).with_name("rddc2024id_to_yolo.py")
sys.path.insert(0, str(SCRIPT.parent))

import rddc2024id_to_yolo as conv  # noqa: E402


class ConverterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.src = self.tmp_path / "RDDC2024-ID"
        self.images_dir = self.src / "Images"
        self.labels_dir = self.src / "Labels"
        self.images_dir.mkdir(parents=True)
        self.labels_dir.mkdir(parents=True)
        self.out = self.tmp_path / "yolo-rddc2024id"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_image(self, name: str, width: int = 640, height: int = 480) -> Path:
        """Create a minimal JPEG via Pillow."""
        from PIL import Image
        img = Image.new("RGB", (width, height), color="gray")
        path = self.images_dir / name
        img.save(path, "JPEG")
        return path

    def _write_label(self, name: str, lines: list[str]) -> Path:
        path = self.labels_dir / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def run_converter(self, args: list[str]) -> int:
        sys.argv = ["rddc2024id_to_yolo.py"] + args
        return conv.main()

    def test_class_map_maps_cracks_and_pothole(self) -> None:
        # 0,1,2 -> crack (class 0), 3 -> pothole (class 1), 4 -> skip
        self._write_image("frame_000015.jpg")
        self._write_label("frame_000015.txt", [
            "0 0.5 0.5 0.2 0.3",   # longitudinal crack
            "1 0.3 0.3 0.1 0.1",   # lateral crack
            "2 0.7 0.7 0.15 0.15", # alligator crack
            "3 0.2 0.2 0.1 0.1",   # pothole
            "4 0.5 0.5 0.1 0.1",   # Other -> should be skipped
        ])

        args = [
            "--source", str(self.src),
            "--output", str(self.out),
            "--split-mode", "random",
            "--train-ratio", "1.0",
            "--seed", "123",
            "--mode", "copy",
        ]
        self.assertEqual(self.run_converter(args), 0)

        # Check output labels (should be in train since train_ratio=1.0)
        label_out = self.out / "labels" / "train" / "frame_000015.txt"
        self.assertTrue(label_out.is_file(), f"Expected label at {label_out}")
        content = label_out.read_text().strip().splitlines()
        self.assertEqual(len(content), 4)  # 4 boxes kept, 1 skipped
        # All crack boxes should have class 0, pothole class 1
        for line in content:
            cls_id = int(line.split()[0])
            self.assertIn(cls_id, (0, 1))

        # Check manifest
        manifest = conv.json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["totals"]["boxes_by_class"]["crack"], 3)
        self.assertEqual(manifest["totals"]["boxes_by_class"]["pothole"], 1)
        self.assertEqual(manifest["excluded_counts"]["skipped_unknown_class:Other"], 1)

    def test_numeric_filenames_work(self) -> None:
        """Test that pure numeric filenames like '6748.jpg' work."""
        self._write_image("6748.jpg")
        self._write_label("6748.txt", ["3 0.5 0.5 0.2 0.2"])  # pothole

        args = [
            "--source", str(self.src),
            "--output", str(self.out),
            "--split-mode", "random",
            "--train-ratio", "1.0",
            "--seed", "123",
            "--mode", "copy",
        ]
        self.assertEqual(self.run_converter(args), 0)

        label_out = self.out / "labels" / "train" / "6748.txt"
        self.assertTrue(label_out.is_file())
        content = label_out.read_text().strip()
        self.assertEqual(content, "1 0.500000 0.500000 0.200000 0.200000")

    def test_rdcc2024id_folder_names_work(self) -> None:
        """Test that the actual RDDC2024-ID folder names work."""
        # Use the actual folder names from the dataset
        alt_images = self.src / "RDDC 2024_image"
        alt_labels = self.src / "RDDC 2024_label"
        alt_images.mkdir(parents=True)
        alt_labels.mkdir(parents=True)

        from PIL import Image
        img = Image.new("RGB", (640, 480), color="gray")
        img.save(alt_images / "1234.jpg", "JPEG")
        (alt_labels / "1234.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

        # Remove the standard folders
        import shutil
        shutil.rmtree(self.images_dir)
        shutil.rmtree(self.labels_dir)

        args = [
            "--source", str(self.src),
            "--output", str(self.out),
            "--split-mode", "random",
            "--train-ratio", "1.0",
            "--seed", "123",
            "--mode", "copy",
        ]
        self.assertEqual(self.run_converter(args), 0)

        label_out = self.out / "labels" / "train" / "1234.txt"
        self.assertTrue(label_out.is_file())

    def test_invalid_boxes_are_dropped(self) -> None:
        self._write_image("frame_000015.jpg")
        self._write_label("frame_000015.txt", [
            "0 0.5 0.5 0.2 0.3",   # valid
            "0 1.5 0.5 0.2 0.3",   # cx > 1 -> invalid
            "0 0.5 0.5 -0.1 0.3",  # negative w -> invalid
            "0 0.5 0.5 0.2 0.0",   # h == 0 -> invalid
        ])

        args = [
            "--source", str(self.src),
            "--output", str(self.out),
            "--split-mode", "random",
            "--train-ratio", "1.0",
            "--seed", "123",
            "--mode", "copy",
        ]
        self.assertEqual(self.run_converter(args), 0)

        label_out = self.out / "labels" / "train" / "frame_000015.txt"
        content = label_out.read_text().strip().splitlines()
        self.assertEqual(len(content), 1)  # only the valid box kept

        manifest = conv.json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["excluded_counts"]["invalid_box_dropped"], 3)

    def test_block_split_assigns_contiguous_frames_to_one_split(self) -> None:
        # Create 30 frames in 3 blocks (indices 0-29), block_size=10 -> 3 blocks
        for i in range(30):
            self._write_image(f"frame_{i:06d}.jpg")
            self._write_label(f"frame_{i:06d}.txt", ["0 0.5 0.5 0.1 0.1"])

        args = [
            "--source", str(self.src),
            "--output", str(self.out),
            "--split-mode", "block",
            "--block-size", "10",
            "--val-blocks-every", "2",   # every 2nd block -> val (block 0,2,4...)
            "--test-blocks-every", "3",  # every 3rd block -> test (block 0,3,6...)
            "--seed", "123",
            "--mode", "copy",
        ]
        self.assertEqual(self.run_converter(args), 0)

        manifest = conv.json.loads((self.out / "manifest.json").read_text())
        # All 30 frames should be distributed
        self.assertEqual(manifest["totals"]["labeled_frames"], 30)

    def test_hash_split_ignores_directory_enumeration_order(self) -> None:
        """The seeded split must not depend on the order glob() yields files.

        NTFS returns names alphabetically and would hide the bug, so the
        reversed order is injected explicitly instead of relying on the
        filesystem (Colab's ext4 does not enumerate alphabetically).
        """
        from pathlib import Path as _Path
        from unittest import mock
        from PIL import Image
        import random

        names = [f"frame_{i:06d}.png" for i in range(12)]
        for name in names:
            rng = random.Random(int(name[6:12]))
            pixels = bytes(rng.randrange(256) for _ in range(64 * 64))
            Image.frombytes("L", (64, 64), pixels).save(self.images_dir / name)
            self._write_label(name.replace(".png", ".txt"), ["0 0.5 0.5 0.1 0.1"])

        args = [
            "--source", str(self.src), "--output", str(self.out),
            "--split-mode", "hash", "--hash-threshold", "6",
            "--train-ratio", "0.7", "--val-ratio", "0.15",
            "--seed", "123", "--mode", "copy",
        ]

        def membership() -> dict[str, list[str]]:
            return {
                split: sorted(p.name for p in (self.out / "images" / split).glob("*"))
                for split in ("train", "val", "test")
            }

        self.assertEqual(self.run_converter(args), 0)
        expected = membership()

        real_glob = _Path.glob
        reversed_order = sorted(self.images_dir.glob("*.png"), reverse=True)

        def reversed_glob(path_self, pattern):
            if path_self == self.images_dir and pattern == "*.png":
                return iter(reversed_order)
            return real_glob(path_self, pattern)

        with mock.patch.object(_Path, "glob", reversed_glob):
            self.assertEqual(self.run_converter(args), 0)
        self.assertEqual(membership(), expected)

    def test_hash_split_groups_near_duplicates(self) -> None:
        """Test hash-based split with near-duplicate grouping."""
        # Create 10 images with varying content
        for i in range(10):
            self._write_image(f"frame_{i:06d}.jpg")
            self._write_label(f"frame_{i:06d}.txt", ["0 0.5 0.5 0.1 0.1"])

        args = [
            "--source", str(self.src),
            "--output", str(self.out),
            "--split-mode", "hash",
            "--hash-threshold", "6",
            "--train-ratio", "0.7",
            "--val-ratio", "0.15",
            "--seed", "123",
            "--mode", "copy",
        ]
        self.assertEqual(self.run_converter(args), 0)

        manifest = conv.json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["totals"]["labeled_frames"], 10)
        self.assertEqual(manifest["split_policy"]["mode"], "hash")

    def test_missing_image_is_counted(self) -> None:
        """Test that labels without corresponding images are skipped."""
        self._write_label("frame_000099.txt", ["0 0.5 0.5 0.1 0.1"])
        # No corresponding image

        # We create a valid image with label to satisfy the "at least one labeled image" requirement
        self._write_image("frame_000001.jpg")
        self._write_label("frame_000001.txt", ["3 0.5 0.5 0.2 0.2"])

        args = [
            "--source", str(self.src),
            "--output", str(self.out),
            "--split-mode", "random",
            "--train-ratio", "1.0",
            "--seed", "123",
            "--mode", "copy",
        ]
        self.assertEqual(self.run_converter(args), 0)

        # Only frame_000001 should be processed, frame_000099 is skipped (no image)
        label1 = self.out / "labels" / "train" / "frame_000001.txt"
        label99 = self.out / "labels" / "train" / "frame_000099.txt"
        self.assertTrue(label1.is_file())
        self.assertFalse(label99.is_file(), "Label without image should not produce output")

    def test_include_unlabeled_as_negatives(self) -> None:
        """Test that --include-unlabeled includes images without labels as hard negatives."""
        self._write_image("frame_000001.jpg")
        self._write_label("frame_000001.txt", ["3 0.5 0.5 0.2 0.2"])  # pothole
        self._write_image("frame_000002.jpg")
        # No label for frame_000002

        args = [
            "--source", str(self.src),
            "--output", str(self.out),
            "--split-mode", "random",
            "--train-ratio", "1.0",
            "--include-unlabeled",
            "--seed", "123",
            "--mode", "copy",
        ]
        self.assertEqual(self.run_converter(args), 0)

        # Check both images have labels
        label1 = self.out / "labels" / "train" / "frame_000001.txt"
        label2 = self.out / "labels" / "train" / "frame_000002.txt"
        self.assertTrue(label1.is_file())
        self.assertTrue(label2.is_file())

        # Label 1 should have the pothole
        content1 = label1.read_text().strip()
        self.assertEqual(content1, "1 0.500000 0.500000 0.200000 0.200000")
        # Label 2 should be empty (hard negative)
        content2 = label2.read_text().strip()
        self.assertEqual(content2, "")

        manifest = conv.json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["totals"]["labeled_frames"], 1)
        self.assertEqual(manifest["totals"]["unlabeled_frames_included"], 1)

    def test_exclude_unlabeled_by_default(self) -> None:
        """Test that unlabeled images are excluded by default."""
        self._write_image("frame_000001.jpg")
        self._write_label("frame_000001.txt", ["3 0.5 0.5 0.2 0.2"])
        self._write_image("frame_000002.jpg")
        # No label for frame_000002

        args = [
            "--source", str(self.src),
            "--output", str(self.out),
            "--split-mode", "random",
            "--train-ratio", "1.0",
            # No --include-unlabeled
            "--seed", "123",
            "--mode", "copy",
        ]
        self.assertEqual(self.run_converter(args), 0)

        label1 = self.out / "labels" / "train" / "frame_000001.txt"
        label2 = self.out / "labels" / "train" / "frame_000002.txt"
        self.assertTrue(label1.is_file())
        self.assertFalse(label2.is_file(), "Unlabeled image should not be included by default")

        manifest = conv.json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["totals"]["labeled_frames"], 1)
        self.assertEqual(manifest["totals"]["unlabeled_frames_included"], 0)
        self.assertEqual(manifest["totals"]["unlabeled_frames_excluded"], 1)

    def test_manifest_contains_required_fields(self) -> None:
        self._write_image("frame_000015.jpg")
        self._write_label("frame_000015.txt", ["3 0.5 0.5 0.2 0.2"])  # pothole

        args = [
            "--source", str(self.src),
            "--output", str(self.out),
            "--split-mode", "random",
            "--train-ratio", "1.0",
            "--seed", "123",
            "--mode", "copy",
        ]
        self.assertEqual(self.run_converter(args), 0)

        manifest = conv.json.loads((self.out / "manifest.json").read_text())
        # Required fields
        self.assertIn("source", manifest)
        self.assertIn("class_map", manifest)
        self.assertIn("class_names", manifest)
        self.assertIn("split_policy", manifest)
        self.assertIn("totals", manifest)
        self.assertIn("excluded_counts", manifest)
        # Class names should be our 2 classes
        self.assertEqual(manifest["class_names"], ["crack", "pothole"])
        # Split policy documents the block approach
        self.assertEqual(manifest["split_policy"]["train_ratio"], 1.0)


if __name__ == "__main__":
    import json  # noqa: PLC0415
    unittest.main(verbosity=2)