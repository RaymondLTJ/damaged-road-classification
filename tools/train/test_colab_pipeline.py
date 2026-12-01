#!/usr/bin/env python3
"""Unit tests for tools/train/colab_pipeline.py.

Stdlib-only, like the dataset tests: temporary directories, no network and no
GPU. What is pinned here is the logic the Colab driver depends on - file
checksums, metric parsing, path layout, and the failure exits that must not
silently look like success.

Run:  python tools/train/test_colab_pipeline.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("colab_pipeline.py")
sys.path.insert(0, str(SCRIPT.parent))

import colab_pipeline as pipe  # noqa: E402


class HelperTests(unittest.TestCase):
    def test_md5_of_known_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "abc.bin"
            target.write_bytes(b"abc")
            # Well-known digest, so a broken hashing loop cannot pass.
            self.assertEqual(pipe.md5_of(target), "900150983cd24fb0d6963f7d28e17f72")

    def test_last_metrics_distinguishes_map50_from_map50_95(self) -> None:
        header = (
            "epoch,time,train/box_loss,metrics/precision(B),metrics/recall(B),"
            "metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss\n"
        )
        rows = (
            "0,10.0,1.1,0.41,0.52,0.45,0.27,1.0\n"
            "1,20.0,0.9,0.63,0.71,0.68,0.44,0.8\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "results.csv"
            csv_path.write_text(header + rows, encoding="utf-8")
            metrics = pipe.last_metrics(csv_path)

        self.assertEqual(metrics["epoch"], "1")          # latest row, not first
        self.assertEqual(metrics["precision"], "0.63")
        self.assertEqual(metrics["recall"], "0.71")
        self.assertEqual(metrics["mAP50"], "0.68")
        self.assertEqual(metrics["mAP50-95"], "0.44")    # must not collapse into mAP50

    def test_last_metrics_tolerates_missing_or_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.csv"
            empty = Path(tmp) / "empty.csv"
            empty.write_text("", encoding="utf-8")
            self.assertEqual(pipe.last_metrics(missing), {})
            self.assertEqual(pipe.last_metrics(empty), {})

    def test_paths_layout_matches_converter_output(self) -> None:
        loc = pipe.paths_for(Path("/content"))
        # The extractor writes <dest>/<Country>/train/..., and the converter is
        # pointed at that same directory, so source and dest must agree.
        self.assertEqual(loc["source"], Path("/content/rdd2022/RDD2022"))
        self.assertEqual(loc["dataset_yaml"], Path("/content/yolo-rdd2022/dataset.yaml"))
        self.assertEqual(loc["archive"].name, pipe.ARCHIVE_NAME)


class CliTests(unittest.TestCase):
    def test_train_defaults_are_the_smoke_test(self) -> None:
        args = pipe.build_parser().parse_args(["train"])
        self.assertEqual(args.epochs, 2)
        self.assertEqual(args.model, "yolov8n")
        self.assertEqual(args.seed, 20221029)  # same seed as the dataset split

    def test_train_overrides(self) -> None:
        args = pipe.build_parser().parse_args(
            ["train", "--epochs", "30", "--model", "yolov8s", "--name", "baseline"]
        )
        self.assertEqual(args.epochs, 30)
        self.assertEqual(args.model, "yolov8s")
        self.assertEqual(args.name, "baseline")

    def test_status_reports_not_started(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(pipe.main(["--work", tmp, "status"]), 0)

    def test_collect_without_weights_fails_loudly(self) -> None:
        # Missing best.pt must be a failure, never a fake success.
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(pipe.main(["--work", tmp, "collect"]), 1)

    def test_train_without_dataset_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(pipe.main(["--work", tmp, "train"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
