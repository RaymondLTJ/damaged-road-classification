"""Generate the self-service Colab notebook for the A1-A3 screen.

Kept as a generator rather than hand-edited JSON so the notebook text stays
readable in review and this file is a normal, diffable source file.
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "RoadWatch_Experiments.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(True),
    }


CELLS = [
    md(
        """
# RoadWatch — training experiments (A1–A3)

Self-service notebook. Nothing here talks to an external agent service: you run
the cells, the GPU runs the jobs, and the numbers land in
`experiments/records/` where they are comparable.

## Before you start

1. Upload `dist/rddc2024id-yolo-2class.zip` to **My Drive › roadwatch/** once.
   The checksum is checked below, so a truncated upload fails loudly.
2. Push the repository (a fresh clone needs `tools/experiments/`), or change
   `REPO_URL` in the next cell to a fork you control.
3. Runtime → Change runtime type → **T4 GPU**.

## Rules this notebook enforces

- Selection uses the **validation** split only. The test split is not touched.
- Every run is scored through the two-class harness, so results are comparable
  even if a later run uses the five-class taxonomy.
- Checkpoints are written to Drive, so a disconnect costs at most 10 epochs.
"""
    ),
    code(
        """
# @title 1. What to run, and where things live
EXPERIMENTS = ["A1"]            # ["A1"]  ->  ["A2"]  ->  ["A3"]; or all three at once
EVAL_DEVICE = "0"               # set to "cpu" if scoring reports CUDA out of memory
DRIVE_ROOT = "/content/drive/MyDrive/roadwatch"
REPO_URL   = "https://github.com/RaymondLTJ/damaged-road-classification.git"
REPO_DIR   = "/content/roadwatch"

DATASET_ZIP = f"{DRIVE_ROOT}/rddc2024id-yolo-2class.zip"
# Checksum of the archive built by `cli package` on the development machine.
# If you rebuild the archive, recompute it and paste the new value here; the
# cell refuses to train on data that does not match.
EXPECTED_SHA256 = "20b095caa8c4f390fcf45d598acb1244747d51845f69cc0f7f86e4f5cf07663c"

DATASET_DIR = "datasets/rddc-id2024/yolo-rddc2024id"
EXPECTED_IMAGES = {"train": 4097, "val": 921, "test": 834}
print("will run:", EXPERIMENTS)
"""
    ),
    code(
        """
# @title 2. GPU check and dependency pin
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# Pinned to the version the records were produced with. If this line breaks the
# runtime, rerun it without the ==8.4.226 pin and note the version in the record.
!pip -q install "ultralytics==8.4.226"
import torch, ultralytics
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("ultralytics", ultralytics.__version__)
"""
    ),
    code(
        """
# @title 3. Mount Drive and get the code at a known commit
from google.colab import drive
drive.mount("/content/drive")

import os, pathlib, subprocess
if pathlib.Path(REPO_DIR).is_dir():
    !cd {REPO_DIR} && git fetch --quiet origin && git reset --hard origin/main
else:
    !git clone --quiet {REPO_URL} {REPO_DIR}
%cd {REPO_DIR}

commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
print("commit:", commit)
print("dirty :", bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()))
"""
    ),
    code(
        """
# @title 4. Unpack the dataset, verify the checksum, point the YAML at this machine
import hashlib, pathlib, zipfile

zip_path = pathlib.Path(DATASET_ZIP)
dataset = pathlib.Path(DATASET_DIR)
assert zip_path.is_file(), f"missing {zip_path} — upload the archive from dist/ first"

digest = hashlib.sha256()
with zip_path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        digest.update(chunk)
print("sha256:", digest.hexdigest())
assert digest.hexdigest() == EXPECTED_SHA256, "archive does not match the packaged dataset"

if not (dataset / "dataset.yaml").is_file():
    dataset.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(dataset)

!python -m tools.experiments.cli package --remap --dataset {DATASET_DIR}

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
counts = {split: sum(1 for path in (dataset / "images" / split).iterdir()
                     if path.is_file() and path.suffix.lower() in IMAGE_EXT)
          for split in EXPECTED_IMAGES}
print("images:", counts)
assert counts == EXPECTED_IMAGES, "dataset is incomplete"
# After a `cache: disk` training run Ultralytics leaves <stem>.npy files next to
# the images. They are expected, and they are not images.
stray = sum(1 for split in EXPECTED_IMAGES
            for path in (dataset / "images" / split).iterdir()
            if path.is_file() and path.suffix.lower() not in IMAGE_EXT)
print("non-image files in images/ (ignored):", stray)
print("ok")
"""
    ),    code(
        """
# @title 5. Keep checkpoints on Drive, so a disconnect cannot lose the run
!mkdir -p {DRIVE_ROOT}/experiments/runs
!ln -sfn {DRIVE_ROOT}/experiments/runs experiments/runs
!ls -1 experiments/configs
"""
    ),
    code(
        """
# @title 6. Smoke test — catches a bad config in ~1 minute, not after hours
!python -m tools.experiments.cli smoke --device 0 --epochs 2 --imgsz 320
"""
    ),
    md(
        """
### Optional: reproduce the baseline before trusting the harness

Put the v1 checkpoint on Drive as `roadwatch/best_v1.pt`, then run the cell
below. It should print a validation `mAP50` close to **0.258**. If it prints
something very different, the harness is not measuring what the recorded
baseline measured, and the A-runs would not be comparable — stop and report.
"""
    ),
    code(
        """
# @title 7. Baseline reproduction check (optional)
import pathlib
v1 = pathlib.Path(f"{DRIVE_ROOT}/best_v1.pt")
if v1.is_file():
    !python -m tools.experiments.cli taxonomy-eval --model {v1} --split val --device 0
else:
    print(f"skipped: put best.pt at {v1} to enable this check")
"""
    ),
    code(
        """
# @title 8. Train (resumable — rerunning this cell continues from last.pt)
import glob, pathlib

for experiment in EXPERIMENTS:
    matches = sorted(glob.glob(f"experiments/configs/{experiment}_*.yaml"))
    assert len(matches) == 1, f"expected one config for {experiment}, found {matches}"
    print("=" * 70)
    print(experiment, "→", matches[0])
    print("=" * 70)
    # --resume is a no-op on a fresh run and continues from last.pt otherwise.
    !python -m tools.experiments.cli train --config {matches[0]} --resume
"""
    ),
    code(
        """
# @title 9. If training finished but scoring failed, re-score without retraining
# Training and scoring are separate risks. A crash in the evaluator must not
# cost the GPU hours that already produced a checkpoint.
# If the GPU is still busy with a finished training kernel, scoring falls back
# to CPU by itself; EVAL_DEVICE = "cpu" skips the fallback.
import glob
for experiment in EXPERIMENTS:
    matches = sorted(glob.glob(f"experiments/configs/{experiment}_*.yaml"))
    !python -m tools.experiments.cli evaluate --config {matches[0]} --device {EVAL_DEVICE}
"""
    ),
    code(
        """
# @title 10. Results table
import pandas as pd
pd.set_option("display.width", 200)
summary = pd.read_csv("experiments/summary.csv")
summary[["id", "status", "model", "imgsz", "map50", "map50_95", "precision",
         "recall", "f1", "best_confidence", "train_hours", "eval_split"]]
"""
    ),
    code(
        """
# @title 11. Copy the evidence back (records are tiny; weights stay on Drive)
import pathlib, shutil

backup = pathlib.Path(f"{DRIVE_ROOT}/experiments/records-backup")
backup.mkdir(parents=True, exist_ok=True)
for path in pathlib.Path("experiments/records").glob("*.json"):
    shutil.copy2(path, backup / path.name)
shutil.copy2("experiments/summary.csv", backup / "summary.csv")

print("records backed up to", backup)
for run in sorted(pathlib.Path(f"{DRIVE_ROOT}/experiments/runs").glob("*/weights/best.pt")):
    print("weights:", run, f"{run.stat().st_size / 1e6:.1f} MB")

# Also leave a single small zip you can download from the file browser.
shutil.make_archive("/content/experiment-records", "zip", "experiments/records")
print("download: /content/experiment-records.zip")
"""
    ),
    md(
        """
## Reading the result

A gain counts only if it clears the validation noise floor (~0.015 mAP50):

| Observation | Next |
|---|---|
| A2 − A1 ≥ 0.015 | capacity matters — continue on `yolov8s` |
| A2 − A1 < 0.015 | nano is enough — spend the budget on data/resolution |
| A3 − A2 ≥ 0.015 | 960 px helps — promote it, consider 1280 for the final run |
| A3 − A2 < 0.015 | 640 px is enough — use the budget on data/labels |

Both below the floor means architecture is not the lever, and the next runs are
`T1` (five-class taxonomy) and `D1` (add the 1,219 recovered images).

Send back `experiments/summary.csv` (or the zip from cell 11) and the next step
is decided from measured numbers, not guesses.
"""
    ),
]


def main() -> pathlib.Path:
    notebook = {
        "cells": CELLS,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    OUT.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(main())
