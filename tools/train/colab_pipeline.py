#!/usr/bin/env python3
"""Run the RoadWatch training pipeline on a Google Colab runtime.

Supports two dataset pipelines:
  - RDD2022 (multi-country, figshare) -> 2-class crack/pothole
  - RDDC2024-ID (Indonesian, Google Drive) -> 2-class crack/pothole

Why subcommands: the Colab MCP ``execute_code`` tool cuts a call off after
600 s (the code keeps running, but the call returns). Splitting the pipeline
into short, restartable steps lets the driver call one step, re-attach or move
on, and poll training with ``status`` instead of blocking for hours.

Sequence (see tools/train/README.md):

RDD2022 pipeline:
    python colab_pipeline.py fetch    # download + MD5-check the 13.3 GB archive
    python colab_pipeline.py build    # extract train/ + convert to YOLO format
    python colab_pipeline.py deps     # install ultralytics, report the GPU
    python colab_pipeline.py train    # start training in the background
    python colab_pipeline.py status   # tail the log, show the latest metrics
    python colab_pipeline.py collect  # copy best.pt out and print final metrics

RDDC2024-ID pipeline:
    python colab_pipeline.py fetch-id    # download RDDC2024-ID from Google Drive
    python colab_pipeline.py build-id    # convert 5-class -> 2-class, block split
    python colab_pipeline.py deps        # install ultralytics, report the GPU
    python colab_pipeline.py train       # start training (resume with --resume)
    python colab_pipeline.py status      # tail the log, show the latest metrics
    python colab_pipeline.py stop        # gracefully stop at epoch boundary
    python colab_pipeline.py collect     # copy best.pt out and print final metrics

Standard library only (plus curl, Pillow, and after ``deps``, ultralytics).
The dataset helpers live next to this file in ``tools/dataset/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

# Verified against docs/DATASET_RDD2022.md before any download is trusted.
FIGSHARE_URL = "https://ndownloader.figshare.com/files/38030910"
EXPECTED_MD5 = "b62bd51d2ffcfaa76c60f234f0cc2bb3"
ARCHIVE_NAME = "RDD2022_released_through_CRDDC2022.zip"

# RDDC2024-ID: Google Drive file ID (from the repo's download link)
# https://drive.google.com/uc?id=1AbNe-dhK2ikaK05ATsPUcJXWW_bsz-pp
RDDC2024ID_DRIVE_ID = "1AbNe-dhK2ikaK05ATsPUcJXWW_bsz-pp"
RDDC2024ID_ARCHIVE = "RDDC2024-ID.zip"

TOOLS_DIR = Path(__file__).resolve().parent
DATASET_TOOLS = TOOLS_DIR.parent / "dataset"
EXTRACT_SCRIPT = DATASET_TOOLS / "extract_rdd2022.py"
CONVERT_SCRIPT = DATASET_TOOLS / "rdd2022_to_yolo.py"
CONVERT_ID_SCRIPT = DATASET_TOOLS / "rddc2024id_to_yolo.py"

COPY_CHUNK = 8 * 1024 * 1024

# Local checkpoint backup directory (relative to repo root)
REPO_ROOT = TOOLS_DIR.parent.parent
CHECKPOINT_DIR = Path(os.environ.get("ROADWATCH_CHECKPOINT_DIR", 
    str(REPO_ROOT / "backend" / "models" / "checkpoints")))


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


def paths_for(work: Path, dataset: str = "rdd2022") -> dict[str, Path]:
    """Every location the pipeline uses, derived from one work directory and dataset."""
    if dataset == "rddc2024id":
        return {
            "archive": work / RDDC2024ID_ARCHIVE,
            "extract_root": work / "rddc2024id",
            "source": work / "rddc2024id" / "RDDC2024-ID",
            "output": work / "yolo-rddc2024id",
            "dataset_yaml": work / "yolo-rddc2024id" / "dataset.yaml",
            "runs": work / "runs",
            "log": work / "train.log",
            "pid": work / "train.pid",
            "stop_flag": work / "train.stop",
        }
    return {
        "archive": work / ARCHIVE_NAME,
        "extract_root": work / "rdd2022",
        "source": work / "rdd2022" / "RDD2022",
        "output": work / "yolo-rdd2022",
        "dataset_yaml": work / "yolo-rdd2022" / "dataset.yaml",
        "runs": work / "runs",
        "log": work / "train.log",
        "pid": work / "train.pid",
        "stop_flag": work / "train.stop",
    }


def ensure_checkpoint_dir() -> Path:
    """Ensure the local checkpoint backup directory exists."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    return CHECKPOINT_DIR


def backup_checkpoint(run_dir: Path, name: str, epoch: int | None = None) -> list[Path]:
    """Copy last.pt and best.pt to local checkpoint directory with epoch suffix.

    Returns list of copied files.
    """
    copied = []
    ensure_checkpoint_dir()

    for weight_name in ("last.pt", "best.pt"):
        src = run_dir / "weights" / weight_name
        if not src.is_file():
            continue
        suffix = f"_epoch{epoch}" if epoch is not None else ""
        dst = CHECKPOINT_DIR / f"{name}{suffix}_{weight_name}"
        shutil.copy2(src, dst)
        copied.append(dst)
        print(f"Backed up checkpoint: {dst}")
    return copied


def restore_latest_checkpoint(name: str, run_dir: Path) -> Path | None:
    """Find the latest local checkpoint for this run and copy it to the run dir.

    Returns the path to the restored last.pt in the run dir, or None if not found.
    """
    ensure_checkpoint_dir()
    pattern = f"{name}_*_last.pt"
    checkpoints = sorted(CHECKPOINT_DIR.glob(pattern))
    if not checkpoints:
        return None
    latest = checkpoints[-1]
    dest = run_dir / "weights" / "last.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(latest, dest)
    print(f"Restored checkpoint: {latest} -> {dest}")
    return dest


def read_epoch_from_results(results_csv: Path) -> int | None:
    """Read the latest epoch number from results.csv."""
    try:
        with results_csv.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return None
        last = rows[-1]
        for key, val in last.items():
            if key.strip().lower() == "epoch":
                return int(val.strip())
    except Exception:
        pass
    return None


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
    """Start training as a background process so 'status' can poll it.

    Supports --resume to continue from the latest checkpoint (local backup
    or Ultralytics' own last.pt in the run directory).
    """
    dataset = getattr(args, "dataset", "rdd2022")
    loc = paths_for(args.work, dataset)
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

    # Determine model path: resume from local checkpoint or use provided model
    model_path = args.model
    run_dir = find_run_dir(loc["runs"], args.name)
    results_csv = run_dir / "results.csv"

    if args.resume:
        # First try Ultralytics' own last.pt in the run directory
        last_pt = run_dir / "weights" / "last.pt"
        if last_pt.is_file():
            model_path = str(last_pt)
            print(f"Resuming from Ultralytics last.pt: {model_path}")
        else:
            # Fall back to local checkpoint backup
            restored = restore_latest_checkpoint(args.name, run_dir)
            if restored:
                model_path = str(restored)
                print(f"Resuming from local backup: {model_path}")
            else:
                print("No checkpoint found to resume from; starting fresh.")
    else:
        # Clear stop flag if starting fresh
        loc["stop_flag"].unlink(missing_ok=True)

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
        f"model={model_path}",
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
    if args.resume:
        cmd.append("resume=True")
    print("$ " + " ".join(str(part) for part in cmd), flush=True)

    # Start a background monitor that backs up checkpoints every N epochs
    if args.backup_every > 0:
        import threading
        def backup_monitor():
            """Monitor results.csv for new epochs and backup checkpoints."""
            last_backed_up = -1
            while process_alive(pid) if 'pid' in dir() else False:
                time.sleep(30)  # check every 30 seconds
                if results_csv.is_file():
                    epoch = read_epoch_from_results(results_csv)
                    if epoch is not None and epoch > last_backed_up and epoch % args.backup_every == 0:
                        backup_checkpoint(run_dir, args.name, epoch)
                        last_backed_up = epoch

        # We'll start this after we have the PID
        monitor_thread = None

    # The log is truncated only when a run actually starts.
    with loc["log"].open("wb") as log_handle:
        process = subprocess.Popen(
            [str(part) for part in cmd],
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            cwd=str(args.work),
            start_new_session=True,  # survives the driver's call ending
        )
    pid = process.pid
    loc["pid"].write_text(str(pid), encoding="utf-8")
    print(f"Started: pid={pid} log={loc['log']}")
    print(f"Poll with: python {Path(__file__).name} status")
    print(f"Stop gracefully: python {Path(__file__).name} stop")

    # Start backup monitor if requested
    if args.backup_every > 0:
        def backup_monitor():
            last_backed_up = -1
            while process_alive(pid):
                time.sleep(30)
                if results_csv.is_file():
                    epoch = read_epoch_from_results(results_csv)
                    if epoch is not None and epoch > last_backed_up and epoch % args.backup_every == 0:
                        backup_checkpoint(run_dir, args.name, epoch)
                        last_backed_up = epoch

        monitor_thread = threading.Thread(target=backup_monitor, daemon=True)
        monitor_thread.start()
        print(f"Checkpoint backup enabled: every {args.backup_every} epochs -> {CHECKPOINT_DIR}")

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
    loc = paths_for(args.work, getattr(args, "dataset", "rdd2022"))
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
    loc = paths_for(args.work, getattr(args, "dataset", "rdd2022"))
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
        dataset_note = "RDD2022" if getattr(args, "dataset", "rdd2022") == "rdd2022" else "RDDC2024-ID"
        print("final: " + (", ".join(f"{k}={v}" for k, v in metrics.items()) or "no rows"))
        print(f"NOTE: these are {dataset_note} val metrics; for Indonesian performance, "
              "evaluate on a held-out Indonesian test set.")
    else:
        print("WARNING: results.csv missing; no metrics to report.")
    return 0


def cmd_fetch_id(args) -> int:
    """Download the RDDC2024-ID archive from Google Drive and verify it exists."""
    loc = paths_for(args.work, "rddc2024id")
    archive = loc["archive"]
    if archive.is_file() and archive.stat().st_size > 0:
        print(f"Archive already present: {archive} ({archive.stat().st_size} bytes)")
        return 0

    archive.parent.mkdir(parents=True, exist_ok=True)
    # Use gdown for Google Drive downloads (handles confirmation tokens)
    print(f"Downloading RDDC2024-ID from Google Drive (file ID: {RDDC2024ID_DRIVE_ID})", flush=True)
    result = run([
        sys.executable, "-m", "pip", "install", "--quiet", "gdown"
    ])
    if result.returncode != 0:
        print("Failed to install gdown.")
        return 1

    result = run([
        sys.executable, "-m", "gdown", RDDC2024ID_DRIVE_ID, "-O", str(archive),
        "--fuzzy",  # handle drive URLs that need confirmation
    ])
    if result.returncode != 0 or not archive.is_file():
        print("Download failed.")
        return 1

    print(f"Downloaded: {archive} ({archive.stat().st_size} bytes)")
    return 0


def cmd_build_id(args) -> int:
    """Extract and convert RDDC2024-ID from 5-class YOLO to 2-class crack/pothole."""
    loc = paths_for(args.work, "rddc2024id")
    archive = loc["archive"]
    if not archive.is_file():
        print("Archive not found; run 'fetch-id' first.")
        return 1

    # Extract the zip
    extract_root = loc["extract_root"]
    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True)
    print(f"Extracting {archive} -> {extract_root}")
    import zipfile
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(extract_root)

    # The zip may extract to a subdirectory; find Images/ and Labels/
    source = loc["source"]
    if not source.is_dir():
        # Search for the extracted folder (supports both naming conventions)
        candidates = list(extract_root.glob("**/Images"))
        if not candidates:
            candidates = list(extract_root.glob("**/RDDC 2024_image"))
        if candidates:
            source = candidates[0].parent
        else:
            print(f"Could not find Images/ or RDDC 2024_image/ in extracted archive under {extract_root}")
            return 1

    # Verify source has the expected structure (support both folder naming conventions)
    has_images = (source / "Images").is_dir() or (source / "RDDC 2024_image").is_dir()
    has_labels = (source / "Labels").is_dir() or (source / "RDDC 2024_label").is_dir()
    if not has_images or not has_labels:
        print(f"Expected Images/Labels or RDDC 2024_image/RDDC 2024_label under {source}")
        return 1

    # Run converter with new hash-based split (default)
    cmd = [
        sys.executable, CONVERT_ID_SCRIPT,
        "--source", str(source),
        "--output", str(loc["output"]),
        "--split-mode", args.split_mode,
        "--train-ratio", str(args.train_ratio),
        "--val-ratio", str(args.val_ratio),
        "--hash-threshold", str(args.hash_threshold),
        "--seed", str(args.seed),
        "--mode", args.mode,
        "--clear",
    ]
    if args.include_unlabeled:
        cmd.append("--include-unlabeled")

    step = run(cmd)
    if step.returncode != 0:
        print("Conversion failed.")
        return step.returncode

    if not loc["dataset_yaml"].is_file():
        print(f"Conversion reported success but {loc['dataset_yaml']} is missing.")
        return 1
    print(f"Dataset ready: {loc['dataset_yaml']}")
    return 0


def cmd_stop(args) -> int:
    """Gracefully stop training at the next epoch boundary.

    Writes a stop flag file that the training process checks. The training
    loop in ultralytics doesn't natively support this, so we send SIGINT
    (Ctrl-C) which causes ultralytics to save last.pt and exit cleanly.
    """
    loc = paths_for(args.work, getattr(args, "dataset", "rdd2022"))
    pid_file = loc["pid"]
    if not pid_file.is_file():
        print("No training PID found; nothing to stop.")
        return 0

    try:
        pid = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        print("Invalid PID file.")
        return 1

    if not process_alive(pid):
        print(f"Process {pid} is not running.")
        pid_file.unlink(missing_ok=True)
        return 0

    print(f"Sending SIGINT to training process (pid {pid})...")
    print("This will cause ultralytics to finish the current epoch, save last.pt, and exit.")
    try:
        os.kill(pid, signal.SIGINT)
    except OSError as e:
        print(f"Failed to send signal: {e}")
        return 1

    # Wait for process to exit (with timeout)
    for _ in range(60):  # up to 60 seconds
        if not process_alive(pid):
            print("Training process stopped.")
            break
        time.sleep(1)
    else:
        print("Timeout waiting for process to stop; it may still be shutting down.")
        return 1

    pid_file.unlink(missing_ok=True)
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
    sub.add_parser("fetch-id", help="Download the RDDC2024-ID archive from Google Drive")
    sub.add_parser("build", help="Extract train/ and convert it to YOLO format")
    build_id = sub.add_parser("build-id", help="Convert RDDC2024-ID from 5-class -> 2-class")
    build_id.add_argument("--split-mode", choices=["hash", "block", "random"], default="hash",
                         help="Split strategy (default: hash = near-duplicate grouped via dHash)")
    build_id.add_argument("--train-ratio", type=float, default=0.7, help="Train ratio for hash/random split")
    build_id.add_argument("--val-ratio", type=float, default=0.15, help="Val ratio for hash/random split")
    build_id.add_argument("--hash-threshold", type=int, default=6, help="dHash Hamming threshold for near-duplicate grouping")
    build_id.add_argument("--seed", type=int, default=20240624, help="RNG seed")
    build_id.add_argument("--mode", choices=["hardlink", "copy"], default="hardlink",
                         help="How images reach output dir (default: hardlink)")
    build_id.add_argument("--include-unlabeled", action="store_true",
                         help="Include images without labels as hard negatives")
    sub.add_parser("deps", help="Install ultralytics and report GPU availability")

    train = sub.add_parser("train", help="Start training in the background")
    train.add_argument("--dataset", default="rdd2022", help="Which dataset pipeline to use (rdd2022|rddc2024id)")
    train.add_argument("--model", default="yolov8n", help="Ultralytics model name (default: yolov8n)")
    train.add_argument("--epochs", type=int, default=2, help="Epochs (default: 2 = smoke test; raise for a baseline)")
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--batch", type=int, default=16)
    train.add_argument("--seed", type=int, default=20221029, help="Matches the dataset split seed in manifest.json")
    train.add_argument("--name", default="roadwatch", help="Run name; results land in runs/<name>/ (older ultralytics: runs/detect/<name>/)")
    train.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if available")
    train.add_argument("--backup-every", type=int, default=0, help="Number of epochs between local checkpoint backups; 0 disables")

    status = sub.add_parser("status", help="Show progress, metrics and log tail")
    status.add_argument("--name", default="roadwatch")
    status.add_argument("--tail", type=int, default=30)
    status.add_argument("--dataset", default="rdd2022", help="Which dataset pipeline (rdd2022|rddc2024id)")

    stop = sub.add_parser("stop", help="Gracefully stop training at epoch boundary")
    stop.add_argument("--name", default="roadwatch")
    stop.add_argument("--dataset", default="rdd2022", help="Which dataset pipeline (rdd2022|rddc2024id)")

    collect = sub.add_parser("collect", help="Copy best.pt out and print metrics")
    collect.add_argument("--name", default="roadwatch")
    collect.add_argument("--dest", type=Path, default=None, help="Where to copy best.pt (default: <work>/best.pt)")
    collect.add_argument("--dataset", default="rdd2022", help="Which dataset pipeline (rdd2022|rddc2024id)")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.work = args.work.expanduser()
    handlers = {
        "fetch": cmd_fetch,
        "fetch-id": cmd_fetch_id,
        "build": cmd_build,
        "build-id": cmd_build_id,
        "deps": cmd_deps,
        "train": cmd_train,
        "status": cmd_status,
        "stop": cmd_stop,
        "collect": cmd_collect,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
