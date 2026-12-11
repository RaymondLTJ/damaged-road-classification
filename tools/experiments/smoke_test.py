"""Prove the training plumbing works on a tiny subset before spending GPU hours.

A full A-run costs hours on borrowed GPU time, and the usual way to waste that
time is a config key Ultralytics does not accept, a dataset path that does not
resolve, or an evaluator that crashes after training finished. This command
builds a small subset of the real dataset and pushes it through the *same*
runner and evaluator, on CPU, in a couple of minutes.

It writes only under ``reports/smoke/`` so a smoke run can never masquerade as a
real experiment record.
"""

from __future__ import annotations

import pathlib
import shutil

import yaml

from . import common

SUBSET = {"train": 40, "val": 16}


def _subset_dataset(dataset_dir: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split, count in SUBSET.items():
        image_dir = dataset_dir / "images" / split
        label_dir = dataset_dir / "labels" / split
        images = sorted(path for path in image_dir.iterdir() if path.is_file())[:count]
        if not images:
            raise FileNotFoundError(f"no images found in {image_dir}")
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image in images:
            shutil.copy2(image, out_dir / "images" / split / image.name)
            label = label_dir / f"{image.stem}.txt"
            (out_dir / "labels" / split / f"{image.stem}.txt").write_text(
                label.read_text(encoding="utf-8") if label.is_file() else "",
                encoding="utf-8",
            )
    yaml_path = out_dir / "dataset.yaml"
    yaml_path.write_text(
        f"path: {out_dir.as_posix()}\n"
        "train: images/train\nval: images/val\n"
        "names:\n  0: crack\n  1: pothole\n",
        encoding="utf-8",
    )
    return yaml_path


def run(*, epochs: int = 2, imgsz: int = 320, device: str = "cpu") -> dict:
    from . import run_experiment

    work = common.REPORTS_DIR / "smoke"
    dataset_yaml = _subset_dataset(common.DEFAULT_DATASET_DIR, work / "dataset")
    config = {
        "id": "SMOKE",
        "hypothesis": "training, evaluation and record writing all work end to end",
        "model": "yolov8n.pt",
        "data": str(dataset_yaml),
        "gt_dataset": str(work / "dataset"),
        "project": str(work / "runs"),
        "name": "smoke",
        "train": {
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": 8,
            "device": device,
            "workers": 0,
            "optimizer": "AdamW",
            "lr0": 0.001667,
            "lrf": 0.01,
            "warmup_epochs": 1.0,
            "patience": 5,
            "seed": 42,
            "deterministic": True,
            "cache": False,
            "mosaic": 0.2,
            "close_mosaic": 1,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "scale": 0.5,
            "save_period": 1,
            "plots": False,
            "verbose": False,
        },
        "eval": {"mode": "taxonomy", "split": "val", "conf": 0.001, "nms_iou": 0.6},
    }
    config_path = work / "smoke.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    original = run_experiment.common.EXPERIMENTS_DIR
    run_experiment.common.EXPERIMENTS_DIR = work / "experiments"
    try:
        record = run_experiment.run(config_path)
    finally:
        run_experiment.common.EXPERIMENTS_DIR = original
    record["config_path"] = str(config_path)
    return record
