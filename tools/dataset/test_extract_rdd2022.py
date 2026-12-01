#!/usr/bin/env python3
"""Unit tests for tools/dataset/extract_rdd2022.py.

Stdlib-only, like the converter tests: temporary directories and synthetic
nested ZIPs, so no 13 GB download is needed to prove the layout handling,
the test/ exclusion, or the path-traversal guard.

Run:  python tools/dataset/test_extract_rdd2022.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).with_name("extract_rdd2022.py")
sys.path.insert(0, str(SCRIPT.parent))

import extract_rdd2022 as ext  # noqa: E402


def write_zip(path: Path, entries: dict[str, bytes]) -> None:
    """Write a zip whose entries keep the exact names given (incl. tricks)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)


def make_outer(path: Path, nested: dict[str, dict[str, bytes]]) -> None:
    """Build an outer archive that contains one nested zip per country."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as outer:
        for nested_name, entries in nested.items():
            nested_path = path.parent / "_tmp_nested.zip"
            write_zip(nested_path, entries)
            outer.write(nested_path, nested_name)
            nested_path.unlink()


class ExtractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="rdd2022-extract-test-"))
        self.dest = self.tmp / "RDD2022"

    def tearDown(self) -> None:
        # Temp dirs contain nested folders, so rmtree (not unlink-per-file).
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_extracts_only_train_entries(self) -> None:
        archive = self.tmp / "outer.zip"
        make_outer(
            archive,
            {
                "RDD2022/Czech.zip": {
                    "Czech/train/": b"",
                    "Czech/train/images/": b"",
                    "Czech/train/images/Czech_000000.jpg": b"jpeg-bytes",
                    "Czech/train/annotations/xmls/Czech_000000.xml": b"<annotation/>",
                    # No annotations: must be skipped.
                    "Czech/test/images/Czech_000003.jpg": b"unlabelled",
                }
            },
        )

        counts = ext.extract_archive(archive, self.dest)

        self.assertTrue((self.dest / "Czech/train/images/Czech_000000.jpg").is_file())
        self.assertEqual(
            (self.dest / "Czech/train/images/Czech_000000.jpg").read_bytes(), b"jpeg-bytes"
        )
        self.assertTrue(
            (self.dest / "Czech/train/annotations/xmls/Czech_000000.xml").is_file()
        )
        self.assertFalse((self.dest / "Czech/test/images/Czech_000003.jpg").exists())
        self.assertEqual(counts["Czech.zip"]["found"], 2)
        self.assertEqual(counts["Czech.zip"]["written"], 2)

    def test_multiple_countries_and_backslash_entries(self) -> None:
        # Windows-created archives may store backslashes; they must normalise.
        archive = self.tmp / "outer.zip"
        make_outer(
            archive,
            {
                "RDD2022/Japan.zip": {
                    "Japan\\train\\images\\Japan_000001.jpg": b"jp"
                },
                "RDD2022/India.zip": {
                    "India/train/images/India_000002.jpg": b"in"
                },
            },
        )

        counts = ext.extract_archive(archive, self.dest)

        self.assertTrue((self.dest / "Japan/train/images/Japan_000001.jpg").is_file())
        self.assertTrue((self.dest / "India/train/images/India_000002.jpg").is_file())
        self.assertEqual(counts["Japan.zip"]["written"], 1)
        self.assertEqual(counts["India.zip"]["written"], 1)

    def test_path_traversal_entries_are_rejected(self) -> None:
        archive = self.tmp / "outer.zip"
        make_outer(
            archive,
            {
                "RDD2022/Evil.zip": {
                    "../train/images/escape1.jpg": b"nope",           # .. as country
                    "Czech/train/images/..": b"nope",                 # .. as filename
                    "Czech/train/images/../../../escape2.jpg": b"nope",
                    "C:/train/images/drive.jpg": b"nope",             # drive letter
                    "/train/images/absolute.jpg": b"nope",            # absolute
                    "Czech/train/images/ok.jpg": b"yes",              # the only real one
                }
            },
        )

        counts = ext.extract_archive(archive, self.dest)

        self.assertEqual(counts["Evil.zip"]["found"], 1)
        self.assertEqual(counts["Evil.zip"]["written"], 1)
        self.assertTrue((self.dest / "Czech/train/images/ok.jpg").is_file())

        # Nothing may exist outside the destination directory.
        self.assertFalse((self.tmp / "escape1.jpg").exists())
        self.assertFalse((self.tmp / "escape2.jpg").exists())
        self.assertFalse((self.tmp / "train/images/escape1.jpg").exists())
        self.assertEqual(
            [p for p in self.tmp.rglob("*.jpg") if "Czech" not in p.parts], []
        )

    def test_is_safe_relative_path_unit(self) -> None:
        self.assertTrue(ext.is_safe_relative_path("Czech/train/images/a.jpg"))
        self.assertFalse(ext.is_safe_relative_path("../train/images/a.jpg"))
        self.assertFalse(ext.is_safe_relative_path("Czech/train/images/.."))
        self.assertFalse(ext.is_safe_relative_path("C:/train/images/a.jpg"))
        self.assertFalse(ext.is_safe_relative_path("/train/images/a.jpg"))
        self.assertFalse(ext.is_safe_relative_path(""))
        self.assertFalse(ext.is_safe_relative_path("Czech/train/images/"))

    def test_skip_existing_resumes(self) -> None:
        archive = self.tmp / "outer.zip"
        make_outer(
            archive,
            {
                "RDD2022/Czech.zip": {
                    "Czech/train/images/a.jpg": b"one",
                    "Czech/train/images/b.jpg": b"two",
                }
            },
        )

        first = ext.extract_archive(archive, self.dest, skip_existing=True)
        second = ext.extract_archive(archive, self.dest, skip_existing=True)

        self.assertEqual(first["Czech.zip"]["written"], 2)
        self.assertEqual(second["Czech.zip"]["written"], 0)
        self.assertEqual(second["Czech.zip"]["existing"], 2)
        # Skipped files must still be present and unchanged.
        self.assertEqual((self.dest / "Czech/train/images/a.jpg").read_bytes(), b"one")


if __name__ == "__main__":
    unittest.main(verbosity=2)
