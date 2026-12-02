#!/usr/bin/env python3
"""Run the RDD2022 -> YOLOv8 training pipeline on a Google Colab runtime.

Why subcommands: the Colab MCP ``execute_code`` tool cuts a call off after
600 s (the code keeps running, but the call returns). Splitting the pipeline
into short, restartable steps lets the driver call one step, re-attach or move
on, and poll training with ``status`` instead of blocking for hours.

Sequence (see tools/train/README.md):

    python colab_pipeline.py fetch    # download + MD5-check the 13.3 GB archive
    python colab_pipeline.py build    # extract train/ + convert to YOLO format
    python colab_pipeline.py deps     # install ultralytics, report the GPU
    python colab_pipeline.py train    # start training in the background
    python colab_pipeline.py status   # tail the log, show the latest metrics
    python colab_pipeline.py collect  # copy best.pt out and print final metrics

Standard library only (plus curl and, after ``deps``, ultralytics). The
dataset helpers live next to this file in ``tools/dataset/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Verified against docs/DATASET_RDD2022.md before any download is trusted.
FIGSHARE_URL = "https://ndownloader.figshare.com/files/38030910"
EXPECTED_MD5 = "b62bd51d2ffcfaa76c60f234f0cc2bb3"
ARCHIVE_NAME = "RDD2022_released_through_CRDDC2022.zip"

TOOLS_DIR = Path(__file__).resolve().parent
DATASET_TOOLS = TOOLS_DIR.parent / "dataset"
EXTRACT_SCRIPT = DATASET_TOOLS / "extract_rdd2022.py"
CONVERT_SCRIPT = DATASET_TOOLS / "rdd2022_to_yolo.py"

COPY_CHUNK = 8 * 1024 * 1024


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def md5_of(path: Path, chunk: int = COPY_CHUNK) -> str:
    """MD5 of a file, streamed so a 13 GB archive never sits in memory."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def run(cmd: list, **kwargs) -> subprocess.CompletedProcess:
    """Run a command, echoing it first so logs show exactly what happened."""
    printable = " ".join(str(part) for part in cmd)
    print(f"$ {printable}", flush=True)
    return subprocess.run([str(part) for part in cmd], **kwargs)


def tail(path: Path, lines: int) -> str:
    if not path.is_file():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def process_alive(pid: int) -> bool:
    """True while *pid* exists (signal 0 does not actually send anything)."""
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def last_metrics(csv_path: Path) -> dict[str, str]:
    """Latest row of an ultralytics results.csv, keyed by what it measures.

    Column names vary slightly between ultralytics releases, so the keys are
    matched by meaning instead of by exact spelling.
    """
    try:
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return {}
    if not rows:
        return {}

    found: dict[str, str] = {}
    for raw_key, value in rows[-1].items():
        if raw_key is None or value is None:
            continue
        key = raw_key.strip().lower()
        if "epoch" == key:
            found["epoch"] = value.strip()
        elif "precision" in key:
            found["precision"] = value.strip()
        elif "recall" in key:
            found["recall"] = value.strip()
        elif "map50-95" in key or "map50:95" in key:
            found["mAP50-95"] = value.strip()
        elif "map50" in key:
            found["mAP50"] = value.strip()
    return found


def gpu_device() -> tuple[str, str]:
    """``(device arg, description)`` - uses the GPU when one is visible."""
    code = (
        "import torch;"
        "print('0' if torch.cuda.is_available() else 'cpu');"
        "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu-only')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    lines = (result.stdout or "").strip().splitlines()
    if len(lines) >= 2:
        return lines[0], lines[1]
    return "cpu", "unknown"


def paths_for(work: Path) -> dict[str, Path]:
    """Every location the pipeline uses, derived from one work directory."""
    return {
        "archive": work / ARCHIVE_NAME,
        "extract_root": work / "rdd2022",
        "source": work / "rdd2022" / "RDD2022",
        "output": work / "yolo-rdd2022",
        "dataset_yaml": work / "yolo-rdd2022" / "dataset.yaml",
        "runs": work / "runs",
        "log": work / "train.log",
        "pid": work / "train.pid",
    }


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #
def cmd_fetch(args) -> int:
    """Download the archive and verify its MD5 before anything trusts it."""
    archive = paths_for(args.work)["archive"]
    if archive.is_file() and md5_of(archive) == EXPECTED_MD5:
        print(f"Archive already present and verified: {archive}")
        return 0

    archive.parent.mkdir(parents=True, exist_ok=True)
    size_before = archive.stat().st_size if archive.is_file() else 0
    print(f"Downloading {FIGSHARE_URL}", flush=True)
    # -C - resumes a partial file after a disconnect.
    result = run(
        [
            "curl", "-L", "--fail", "--retry", "5", "--retry-delay", "5",
            "--connect-timeout", "30", "-C", "-", "-o", archive, FIGSHARE_URL,
        ]
    )

    if not archive.is_file():
        print("Download failed: no file was written.")
        return 1

    actual = md5_of(archive)
    size_after = archive.stat().st_size
    print(f"size={size_after} bytes (was {size_before}) md5={actual}")
    print(f"expect={EXPECTED_MD5}")

    if actual == EXPECTED_MD5:
        print("MD5 verified.")
        return 0

    if result.returncode == 0:
        archive.unlink()
        print("MD5 mismatch on a complete download; deleted it. Re-run 'fetch'.")
    elif size_after <= size_before:
        archive.unlink()
        print("No progress made (file may be corrupt and blocking resume); "
              "deleted it so the next run starts fresh.")
    else:
        print("Partial download kept. Re-run 'fetch' to resume.")
    return 1


def cmd_build(args) -> int:
    """Extract train/ images + XMLs, then convert them to YOLO labels."""
    loc = paths_for(args.work)
    for script in (EXTRACT_SCRIPT, CONVERT_SCRIPT):
        if not script.is_file():
            print(f"Missing helper script: {script}")
            return 1
    if not loc["archive"].is_file():
        print("Archive not found; run 'fetch' first.")
        return 1

    step = run(
        [
            sys.executable, EXTRACT_SCRIPT,
            "--archive", loc["archive"],
            "--dest", loc["source"],
            "--skip-existing",
        ]
    )
    if step.returncode != 0:
        print("Extraction failed.")
        return step.returncode

    step = run(
        [
            sys.executable, CONVERT_SCRIPT,
            "--source", loc["source"],
            "--output", loc["output"],
            "--clear",
        ]
    )
    if step.returncode != 0:
        print("Conversion failed.")
        return step.returncode

    if not loc["dataset_yaml"].is_file():
        print(f"Conversion reported success but {loc['dataset_yaml']} is missing.")
        return 1
    print(f"Dataset ready: {loc['dataset_yaml']}")
    return 0


def cmd_deps(args) -> int:
    """Install ultralytics and report whether a GPU is actually usable."""
    step = run([sys.executable, "-m", "pip", "install", "--quiet", "ultralytics"])
    if step.returncode != 0:
        print("pip install failed.")
        return step.returncode

    code = (
        "import torch, ultralytics;"
        "print('torch       ', torch.__version__);"
        "print('ultralytics ', ultralytics.__version__);"
        "print('cuda        ', torch.cuda.is_available());"
        "print('device      ', torch.cuda.get_device_name(0) "
        "if torch.cuda.is_available() else 'cpu-only')"
    )
    return run([sys.executable, "-c", code]).returncode


def cmd_train(args) -> int:
    """Start training as a background process so 'status' can poll it."""
    loc = paths_for(args.work)
    if not loc["dataset_yaml"].is_file():
        print(f"{loc['dataset_yaml']} not found; run 'build' first.")
        return 1

    if loc["pid"].is_file():
        try:
            old_pid = int(loc["pid"].read_text().strip())
        except (OSError, ValueError):
            old_pid = 0
        if old_pid and process_alive(old_pid):
            print(f"Training already running (pid {old_pid}); use 'status'.")
            return 0

    device, description = gpu_device()
    print(f"device: {device} ({description})")

    # ultralytics 8.4 dropped `python -m ultralytics`, so launch through the
    # `yolo` console script when present, else through cfg.entrypoint().
    yolo_bin = shutil.which("yolo")
    launcher = [yolo_bin] if yolo_bin else [
        sys.executable, "-c",
        "import sys; from ultralytics.cfg import entrypoint; "
        "sys.argv = ['yolo'] + sys.argv[1:]; sys.exit(entrypoint())",
    ]
    cmd = launcher + [
        "detect", "train",
        f"model={args.model}",
        f"data={loc['dataset_yaml']}",
        f"epochs={args.epochs}",
        f"imgsz={args.imgsz}",
        f"batch={args.batch}",
        f"device={device}",
        f"project={loc['runs']}",
        f"name={args.name}",
        f"seed={args.seed}",
        "exist_ok=True",
    ]
    print("$ " + " ".join(str(part) for part in cmd), flush=True)

    # The log is truncated only when a run actually starts.
    with loc["log"].open("wb") as log_handle:
        process = subprocess.Popen(
            [str(part) for part in cmd],
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            cwd=str(args.work),
            start_new_session=True,  # survives the driver's call ending
        )
    loc["pid"].write_text(str(process.pid), encoding="utf-8")
    print(f"Started: pid={process.pid} log={loc['log']}")
    print(f"Poll with: python {Path(__file__).name} status")
    return 0


def find_run_dir(runs: Path, name: str) -> Path:
    """Locate a training run directory across ultralytics versions.

    Older releases wrote ``runs/detect/<name>``; current ones (8.4.x) write
    ``runs/<name>`` directly, so check both instead of hardcoding one.
    """
    for candidate in (runs / "detect" / name, runs / name):
        if candidate.is_dir():
            return candidate
    return runs / "detect" / name  # neither exists yet; keep the classic path


def cmd_status(args) -> int:
    """Report running/finished state, latest metrics, and a log tail."""
    loc = paths_for(args.work)
    run_dir = find_run_dir(loc["runs"], args.name)
    results = run_dir / "results.csv"

    pid = 0
    if loc["pid"].is_file():
        try:
            pid = int(loc["pid"].read_text().strip())
        except (OSError, ValueError):
            pid = 0
    alive = bool(pid and process_alive(pid))
    state = "running" if alive else ("finished" if pid else "not-started")
    print(f"state: {state}" + (f" (pid {pid})" if pid else ""))

    if results.is_file():
        metrics = last_metrics(results)
        print("latest: " + (", ".join(f"{k}={v}" for k, v in metrics.items()) or "no rows"))
    else:
        print("latest: results.csv not written yet")

    print("--- log tail ---")
    print(tail(loc["log"], args.tail) or "(no log yet)")

    if state == "finished":
        if results.is_file():
            print("outcome: completed")
            return 0
        print("outcome: FAILED - process exited without results.csv (see log tail)")
        return 1
    return 0


def cmd_collect(args) -> int:
    """Copy best.pt out of the run directory and report honest metrics."""
    loc = paths_for(args.work)
    run_dir = find_run_dir(loc["runs"], args.name)
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        print(f"best.pt not found at {best}")
        if run_dir.is_dir():
            print("run directory contains: " + ", ".join(sorted(p.name for p in run_dir.iterdir())))
        return 1

    dest = args.dest or (args.work / "best.pt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dest)
    print(f"copied -> {dest}")
    print(f"size={dest.stat().st_size} bytes md5={md5_of(dest)}")

    results = run_dir / "results.csv"
    if results.is_file():
        metrics = last_metrics(results)
        print("final: " + (", ".join(f"{k}={v}" for k, v in metrics.items()) or "no rows"))
        print("NOTE: these are RDD2022 val metrics, not a held-out Indonesian "
              "test set (docs/DATASET_RDD2022.md §6).")
    else:
        print("WARNING: results.csv missing; no metrics to report.")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    default_work = Path(os.environ.get("ROADWATCH_COLAB_WORK", "/content"))
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=default_work,
        help="Working directory on the runtime (default: /content, or "
             "$ROADWATCH_COLAB_WORK)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("fetch", help="Download the figshare archive and verify its MD5")
    sub.add_parser("build", help="Extract train/ and convert it to YOLO format")
    sub.add_parser("deps", help="Install ultralytics and report GPU availability")

    train = sub.add_parser("train", help="Start training in the background")
    train.add_argument("--model", default="yolov8n",
                       help="Ultralytics model name (default: yolov8n)")
    train.add_argument("--epochs", type=int, default=2,
                       help="Epochs (default: 2 = smoke test; raise for a baseline)")
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--batch", type=int, default=16)
    train.add_argument("--seed", type=int, default=20221029,
                       help="Matches the dataset split seed in manifest.json")
    train.add_argument("--name", default="roadwatch",
                       help="Run name; results land in runs/<name>/ "
                            "(older ultralytics: runs/detect/<name>/)")

    status = sub.add_parser("status", help="Show progress, metrics and log tail")
    status.add_argument("--name", default="roadwatch")
    status.add_argument("--tail", type=int, default=30)

    collect = sub.add_parser("collect", help="Copy best.pt out and print metrics")
    collect.add_argument("--name", default="roadwatch")
    collect.add_argument("--dest", type=Path, default=None,
                         help="Where to copy best.pt (default: <work>/best.pt)")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.work = args.work.expanduser()
    handlers = {
        "fetch": cmd_fetch,
        "build": cmd_build,
        "deps": cmd_deps,
        "train": cmd_train,
        "status": cmd_status,
        "collect": cmd_collect,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
