#!/usr/bin/env python3
"""Unit tests for tools/dataset/rdd2022_to_yolo.py.

Stdlib-only on purpose: `unittest` + temporary directories, so the test runs
without installing pytest (which only lands in `backend/requirements.txt`
once the virtual environment exists).

Run:  python tools/dataset/test_rdd2022_to_yolo.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("rdd2022_to_yolo.py")
sys.path.insert(0, str(SCRIPT.parent))

import rdd2022_to_yolo as conv  # noqa: E402


VOC_TEMPLATE = """<?xml version="1.0"?>
<annotation>
  <filename>{filename}</filename>
  <size><width>{width}</width><height>{height}</height><depth>3</depth></size>
  {objects}
</annotation>
"""

OBJECT_TEMPLATE = """
<object>
  <name>{name}</name>
  <bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox>
</object>
"""


def write_case(root: Path, country: str, filename: str, objects: list[dict], width=100, height=200) -> Path:
    xml_dir = root / country / "train" / "annotations" / "xmls"
    img_dir = root / country / "train" / "images"
    xml_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    body = "".join(OBJECT_TEMPLATE.format(**o) for o in objects)
    xml_dir.joinpath(Path(filename).stem + ".xml").write_text(
        VOC_TEMPLATE.format(filename=filename, width=width, height=height, objects=body),
        encoding="utf-8",
    )
    img_dir.joinpath(filename).write_bytes(b"\xff\xd8\xff")  # tiny placeholder jpg
    return root / country


class ClassMappingTests(unittest.TestCase):
    def test_mapping_is_complete_and_two_class(self):
        self.assertEqual(set(conv.CLASS_MAP), {"D00", "D10", "D20", "D40"})
        self.assertEqual(set(conv.CLASS_MAP.values()), {"crack", "pothole"})
        self.assertEqual(conv.CLASS_NAMES, ["crack", "pothole"])
        self.assertEqual(conv.CLASS_MAP["D40"], "pothole")
        for crack_class in ("D00", "D10", "D20"):
            self.assertEqual(conv.CLASS_MAP[crack_class], "crack")

    def test_unknown_class_is_not_relabelled(self):
        # The converter must count, never coerce.
        self.assertNotIn("D43", conv.CLASS_MAP)
        self.assertIsNone(conv.CLASS_MAP.get("D43"))


class BoxNormalisationTests(unittest.TestCase):
    def test_centre_and_size_are_normalised(self):
        # box spans x 20..60, y 40..80 in a 100x200 image
        result = conv.normalise_box({"x1": 20, "y1": 40, "x2": 60, "y2": 80}, 100, 200)
        self.assertIsNotNone(result)
        cx, cy, w, h = result
        self.assertAlmostEqual(cx, 0.4)   # (20+60)/2 / 100
        self.assertAlmostEqual(cy, 0.3)   # (40+80)/2 / 200
        self.assertAlmostEqual(w, 0.4)     # 40/100
        self.assertAlmostEqual(h, 0.2)     # 40/200

    def test_degenerate_box_is_rejected(self):
        # x2 == x1 (zero width) — spec requires x2 > x1 and y2 > y1
        self.assertIsNone(conv.normalise_box({"x1": 10, "y1": 10, "x2": 10, "y2": 50}, 100, 200))
        self.assertIsNone(conv.normalise_box({"x1": 10, "y1": 10, "x2": 50, "y2": 10}, 100, 200))

    def test_zero_sized_image_is_rejected(self):
        self.assertIsNone(conv.normalise_box({"x1": 1, "y1": 1, "x2": 9, "y2": 9}, 0, 0))

    def test_out_of_frame_coordinates_clamp_to_valid_range(self):
        result = conv.normalise_box({"x1": -30, "y1": -10, "x2": 140, "y2": 400}, 100, 200)
        self.assertIsNotNone(result)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in result))


class SplitTests(unittest.TestCase):
    def test_whole_block_lands_in_one_split(self):
        # 100-frame blocks: every frame of a block gets the same answer.
        # Block 0 (frames 0..99) is the first of every 5th block -> val.
        self.assertEqual({conv.assign_split(i, block_size=100, val_every=5) for i in range(100)}, {"val"})
        self.assertEqual({conv.assign_split(i, block_size=100, val_every=5) for i in range(100, 200)}, {"train"})
        self.assertEqual({conv.assign_split(i, block_size=100, val_every=5) for i in range(500, 600)}, {"val"})

    def test_val_ratio_is_roughly_one_block_in_five(self):
        splits = [conv.assign_split(i, 100, 5) for i in range(5000)]
        self.assertAlmostEqual(splits.count("val") / len(splits), 0.2, delta=0.01)

    def test_split_disabled_when_val_every_is_one(self):
        self.assertTrue(all(conv.assign_split(i, 100, 1) == "train" for i in range(1000)))

    def test_frame_key_parses_country_numeric_suffix(self):
        prefix, index = conv.frame_key(Path("Japan_000123.jpg"))
        self.assertEqual(prefix, "Japan")
        self.assertEqual(index, 123)

    def test_frame_key_accepts_annotation_xml(self):
        # Regression: frame_key() is called on the .xml path too. When the
        # extension list only allowed images, every XML returned index -1, so
        # all frames collapsed into one block and 100% of the dataset went to
        # val/ (train/ was never created).
        prefix, index = conv.frame_key(Path("Japan_000000.xml"))
        self.assertEqual(prefix, "Japan")
        self.assertEqual(index, 0)
        self.assertNotEqual(index, -1)
        prefix, index = conv.frame_key(Path("China_MotorBike_000123.xml"))
        self.assertEqual(prefix, "China_MotorBike")
        self.assertEqual(index, 123)


class EndToEndTests(unittest.TestCase):
    """Run the script as a subprocess against a synthetic RDD2022 tree."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="rdd2022-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)  # (path, ignore_errors)
        self.source = self.tmp / "RDD2022"
        self.output = self.tmp / "yolo"

    def run_script(self, *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPT),
             "--source", str(self.source), "--output", str(self.output),
             "--clear", *extra],
            capture_output=True, text=True, check=False,
        )

    def test_remap_and_outputs(self):
        write_case(self.source, "Japan", "Japan_000000.jpg", [
            {"name": "D00", "x1": 10, "y1": 20, "x2": 60, "y2": 90},
            {"name": "D40", "x1": 70, "y1": 100, "x2": 95, "y2": 150},
            {"name": "D43", "x1": 1, "y1": 1, "x2": 5, "y2": 5},   # not mapped
            {"name": "D10", "x1": 10, "y1": 10, "x2": 10, "y2": 40},  # degenerate
        ])
        write_case(self.source, "India", "India_000001.jpg", [
            {"name": "D20", "x1": 0, "y1": 0, "x2": 50, "y2": 50},
        ])

        result = self.run_script("--block-size", "1", "--val-blocks-every", "1")
        self.assertEqual(result.returncode, 0, msg=result.stderr)

        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["class_names"], ["crack", "pothole"])
        japan = manifest["per_country"]["Japan"]["counts"]
        self.assertEqual(japan["boxes:crack"], 1)          # D00 kept
        self.assertEqual(japan["boxes:pothole"], 1)          # D40 kept
        self.assertEqual(japan["skipped_unknown_class:D43"], 1)  # counted, not coerced
        self.assertEqual(japan["degenerate_box_dropped"], 1)

        # The console summary must surface exclusions too (regression: the
        # filter matched only *_dropped, hiding skipped unknown-class boxes).
        self.assertIn("skipped_unknown_class:D43", result.stdout)
        self.assertIn("Outside map", result.stdout)

        # labels exist and are valid YOLO rows: <class> cx cy w h in [0,1]
        labels = list((self.output / "labels").rglob("*.txt"))
        self.assertEqual(len(labels), 2)
        for label in labels:
            for line in label.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                self.assertEqual(len(parts), 5, msg=f"bad row: {line!r}")
                self.assertIn(parts[0], {"0", "1"})
                for value in map(float, parts[1:]):
                    self.assertTrue(0.0 <= value <= 1.0, msg=f"out of range: {line!r}")

        yaml_text = (self.output / "dataset.yaml").read_text(encoding="utf-8")
        self.assertIn("train: images/train", yaml_text)
        self.assertIn("1: pothole", yaml_text)

        # Pin the exact geometry so a mistagged ymin/ymax read cannot slip
        # through: D00 box (10,20)-(60,90) in a 100x200 image.
        japan_label = next(p for p in labels if p.stem == "Japan_000000")
        rows = [line.split() for line in japan_label.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)  # D00 + D40 kept; D43 skipped; D10 degenerate
        crack_row = next(r for r in rows if r[0] == "0")
        expected = [0.35, 0.275, 0.5, 0.35]
        for got, want in zip(map(float, crack_row[1:]), expected):
            self.assertAlmostEqual(got, want, places=5)

    def test_unlabelled_test_split_is_ignored(self):
        # only train/ is read; a stray test/ image must not be picked up
        self.source.mkdir(exist_ok=True)
        write_case(self.source, "Czech", "Czech_000000.jpg", [{"name": "D40", "x1": 1, "y1": 1, "x2": 9, "y2": 9}])
        test_dir = self.source / "Czech" / "test" / "images"
        test_dir.mkdir(parents=True, exist_ok=True)
        (test_dir / "Czech_999999.jpg").write_bytes(b"\xff\xd8\xff")

        result = self.run_script("--block-size", "1", "--val-blocks-every", "1")
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        images = list((self.output / "images").rglob("*.jpg"))
        self.assertEqual(len(images), 1)
        self.assertNotIn("999999.jpg", images[0].name)

    def test_split_reaches_both_train_and_val(self):
        # Regression: when frame_key() returned -1 for every .xml, all frames
        # collapsed into a single block and train/ was never created (100% val).
        for i in range(6):
            write_case(
                self.source,
                "Japan",
                f"Japan_{i:06d}.jpg",
                [{"name": "D40", "x1": 1, "y1": 1, "x2": 9, "y2": 9}],
            )
        result = self.run_script("--block-size", "1", "--val-blocks-every", "2")
        self.assertEqual(result.returncode, 0, msg=result.stderr)

        train_imgs = sorted(p.stem for p in (self.output / "images" / "train").glob("*.jpg"))
        val_imgs = sorted(p.stem for p in (self.output / "images" / "val").glob("*.jpg"))
        self.assertEqual(len(train_imgs) + len(val_imgs), 6)
        self.assertEqual(len(train_imgs), 3, msg=f"train={train_imgs} val={val_imgs}")
        self.assertEqual(len(val_imgs), 3, msg=f"train={train_imgs} val={val_imgs}")

        # Labels must mirror images one-for-one in both splits.
        self.assertEqual(
            sorted(p.stem for p in (self.output / "labels" / "train").glob("*.txt")),
            train_imgs,
        )
        self.assertEqual(
            sorted(p.stem for p in (self.output / "labels" / "val").glob("*.txt")),
            val_imgs,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
