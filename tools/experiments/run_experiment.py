"""Config-driven, resumable experiment runner.

One YAML/JSON config describes one run. The runner trains, evaluates on the
validation split through the two-class harness, and appends a compact record to
``experiments/`` so results stay auditable without committing weights.

Example config (``experiments/configs/A2_yolov8s_640.yaml``)::

    id: A2
    hypothesis: "Model capacity, not resolution, is the bottleneck"
    model: yolov8s.pt
    data: datasets/rddc-id2024/yolo-rddc2024id/dataset.yaml
    gt_dataset: datasets/rddc-id2024/yolo-rddc2024id
    project: experiments/runs
    name: A2_yolov8s_640
    train:
      epochs: 60
      imgsz: 640
      batch: 16
      device: 0
      patience: 15
      seed: 42
      cache: disk
      save_period: 10
    eval:
      mode: taxonomy
      split: val

Resume after a disconnect::

    python -m tools.experiments.cli train --config experiments/configs/A2.yaml --resume
"""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import subprocess
import time
import traceback

import yaml

from . import common

SUMMARY_FIELDS = [
    "id", "status", "hypothesis", "model", "imgsz", "epochs", "map50", "map50_95",
    "precision", "recall", "f1", "best_confidence", "crack_ap50", "pothole_ap50",
    "crack_ap50_95", "pothole_ap50_95", "train_hours", "inference_ms",
    "params_m", "weights_mb", "seed", "git_commit", "config_hash", "eval_split",
    "selected_weights",
]


def _resolve(value: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(value)
    return path if path.is_absolute() else (common.REPO_ROOT / path)


def load_config(path: pathlib.Path) -> dict:
    text = pathlib.Path(path).read_text(encoding="utf-8")
    if str(path).lower().endswith(".json"):
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if not isinstance(data, dict) or "id" not in data:
        raise ValueError(f"{path} must be a mapping with an `id`")
    return data


def _config_hash(config: dict) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _git() -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=common.REPO_ROOT, text=True
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=common.REPO_ROOT, text=True
        ).strip())
        return commit, dirty
    except Exception:
        return "unknown", False


def _parameters(model) -> int:
    try:
        return int(sum(parameter.numel() for parameter in model.model.parameters()))
    except Exception:
        return 0


def _train(config: dict, resume: bool) -> dict:
    from ultralytics import YOLO

    train_cfg = dict(config.get("train", {}))
    project = _resolve(config.get("project", "experiments/runs"))
    name = str(config.get("name") or config["id"])
    run_dir = project / name
    last = run_dir / "weights" / "last.pt"

    train_cfg.setdefault("project", str(project))
    train_cfg.setdefault("name", name)
    train_cfg.setdefault("exist_ok", True)
    train_cfg.setdefault("save", True)
    train_cfg.setdefault("save_period", 10)

    if resume and last.is_file():
        print(f"Resuming from {last}")
        model = YOLO(str(last))
        started = time.perf_counter()
        model.train(resume=True)
        elapsed = time.perf_counter() - started
        resumed = True
    else:
        weights = config.get("model")
        if not weights:
            raise ValueError("config.model is required when not resuming")
        weights_path = _resolve(weights)
        model = YOLO(str(weights_path) if weights_path.is_file() else str(weights))
        started = time.perf_counter()
        model.train(data=str(_resolve(config["data"])), **train_cfg)
        elapsed = time.perf_counter() - started
        resumed = False

    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(
            f"training finished but no checkpoint exists at {best}; "
            "check the `project`/`name` values in the config"
        )
    # Free the trainer and its cached blocks before the scoring pass that runs in
    # this same process, otherwise scoring starts on a GPU that is still full of
    # training activations and has to fall back to CPU.
    del model
    from . import error_analysis

    error_analysis._release_cuda()
    return {
        "run_dir": run_dir,
        "best": best,
        "last": last,
        "train_seconds": elapsed,
        "resumed": resumed,
        "parameters": _parameters(YOLO(str(best))),
    }


def evaluate_checkpoints(config: dict, training: dict,
                         device: str | None = None) -> tuple[dict, dict]:
    """Score ``best.pt`` and ``last.pt`` on the *two-class* validation split.

    Ultralytics picks ``best.pt`` with its own five-class fitness when the model
    is trained on the native taxonomy, which is not our metric. Scoring both
    checkpoints through the same two-class harness and taking the higher one
    makes selection match the product objective. Both scores are recorded so
    the choice stays visible.

    ``device`` overrides the config's evaluation device, so a GPU that is still
    busy with a training kernel does not block scoring.
    """
    evaluation_config = config
    if device:
        evaluation_config = {**config, "eval": {**config.get("eval", {}), "device": device}}
    best_metrics = evaluate(evaluation_config, training["best"])
    candidates = {"best": best_metrics}
    last = training.get("last")
    if last is not None and pathlib.Path(last).is_file():
        candidates["last"] = evaluate(evaluation_config, last)
    chosen = max(candidates.items(), key=lambda item: item[1].get("map50") or 0.0)
    metrics = dict(chosen[1])
    metrics["selected_weights"] = chosen[0]
    metrics["selection_metric"] = "map50 on the two-class validation split"
    metrics["candidates"] = {
        name: {"map50": entry.get("map50"), "map50_95": entry.get("map50_95")}
        for name, entry in candidates.items()
    }
    return metrics, {"weights_chosen": chosen[0],
                     "checkpoint": str(training["best"] if chosen[0] == "best" else last)}


def evaluate_only(config_path: pathlib.Path, *, best: pathlib.Path | str | None = None,
                  last: pathlib.Path | str | None = None,
                  device: str | None = None) -> dict:
    """Score an existing checkpoint and write the record, without retraining.

    This exists because training and scoring are separate risks: a run can spend
    hours producing a usable checkpoint and then fail in the evaluator (a bad
    image index, a missing dependency, a full disk). Throwing the checkpoint away
    and retraining would waste the GPU hours that were already spent.

    The previous record is kept so training time and any earlier failure stay
    visible in the record that this call produces.
    """
    config = load_config(config_path)
    experiment_id = str(config["id"])
    previous: dict = {}
    path = record_path(experiment_id)
    if path.is_file():
        previous = common.read_json(path)

    project = _resolve(config.get("project", "experiments/runs"))
    name = str(config.get("name") or experiment_id)
    best = pathlib.Path(best) if best else project / name / "weights" / "best.pt"
    last = pathlib.Path(last) if last else project / name / "weights" / "last.pt"
    if not best.is_file():
        raise FileNotFoundError(
            f"no checkpoint at {best}; train first or pass --best"
        )

    metrics, selection = evaluate_checkpoints(config, {"best": best, "last": last}, device=device)
    commit, dirty = _git()
    record = dict(previous)
    record.update({
        "id": experiment_id,
        # Re-scoring is also where a stale description gets fixed: these two are
        # copied from the config at training time, so keep them in step with it.
        "hypothesis": config.get("hypothesis", previous.get("hypothesis", "")),
        "notes": config.get("notes", previous.get("notes", "")),
        "config": config,
        "config_hash": _config_hash(config),
        "git_commit": commit,
        "git_dirty": dirty,
        "metrics": metrics,
        "best_checkpoint": str(best),
        "weights_mb": best.stat().st_size / 1_000_000,
        "status": "completed",
        "evaluated_without_training": True,
        **selection,
    })
    if previous.get("status") == "failed":
        record["previous_failure"] = {
            "error": previous.get("error"),
            "at": previous.get("finished_at"),
        }
    record.pop("error", None)
    record.pop("traceback", None)
    record["finished_at"] = common.utc_now()

    common.write_json(path, common.round_floats(record))
    rebuild_summary()
    return record


def evaluate(config: dict, best: pathlib.Path) -> dict:
    from . import taxonomy_eval

    eval_cfg = dict(config.get("eval", {}))
    mode = str(eval_cfg.get("mode", "taxonomy"))
    split = str(eval_cfg.get("split", "val"))
    imgsz = int(eval_cfg.get("imgsz", config.get("train", {}).get("imgsz", 640)))
    device = str(eval_cfg.get("device", config.get("train", {}).get("device", "cpu")))

    if mode == "taxonomy":
        return taxonomy_eval.run(
            best,
            gt_dataset=_resolve(eval_cfg.get("gt_dataset", config.get(
                "gt_dataset", common.DEFAULT_DATASET_DIR))),
            split=split,
            imgsz=imgsz,
            device=device,
            conf=float(eval_cfg.get("conf", 0.001)),
            iou_nms=float(eval_cfg.get("iou_nms", 0.7)),
            nms_iou=float(eval_cfg.get("nms_iou", 0.6)),
        )

    # Raw Ultralytics validation, kept as a cross-check for two-class models.
    from ultralytics import YOLO

    model = YOLO(str(best))
    metrics = model.val(
        data=str(_resolve(config["data"])), split=split, imgsz=imgsz,
        batch=int(eval_cfg.get("batch", 16)), device=device,
    )
    names = metrics.names if isinstance(metrics.names, dict) else dict(enumerate(metrics.names))
    per_class = {}
    for index, class_name in names.items():
        per_class[class_name] = {
            "ap50": float(metrics.box.ap50[index]) if index < len(metrics.box.ap50) else None,
            "ap50_95": float(metrics.box.ap[index]) if index < len(metrics.box.ap) else None,
        }
    return {
        "split": split,
        "imgsz": imgsz,
        "map50": float(metrics.box.map50),
        "map75": float(metrics.box.map75),
        "map50_95": float(metrics.box.map),
        "precision_at_best_f1": float(metrics.box.mp),
        "recall_at_best_f1": float(metrics.box.mr),
        "f1_at_best_f1": common.f1(float(metrics.box.mp), float(metrics.box.mr)),
        "per_class": per_class,
        "inference_ms_per_image": float(getattr(metrics, "speed", {}).get("inference", 0.0)),
        "evaluator": "ultralytics",
    }


def record_path(experiment_id: str) -> pathlib.Path:
    return common.EXPERIMENTS_DIR / "records" / f"{experiment_id}.json"


def rebuild_summary() -> pathlib.Path:
    records = []
    for path in sorted((common.EXPERIMENTS_DIR / "records").glob("*.json")):
        records.append(common.read_json(path))
    out = common.EXPERIMENTS_DIR / "summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for record in records:
            metrics = record.get("metrics") or {}
            per_class = (metrics.get("per_class") or {})
            crack = per_class.get("crack", {})
            pothole = per_class.get("pothole", {})
            writer.writerow({
                "id": record.get("id"),
                "status": record.get("status"),
                "hypothesis": record.get("hypothesis", ""),
                "model": record.get("model", ""),
                "imgsz": record.get("imgsz", ""),
                "epochs": record.get("epochs_requested", ""),
                "map50": _num(metrics.get("map50")),
                "map50_95": _num(metrics.get("map50_95")),
                "precision": _num(metrics.get("precision_at_best_f1")),
                "recall": _num(metrics.get("recall_at_best_f1")),
                "f1": _num(metrics.get("f1_at_best_f1")),
                "best_confidence": _num(metrics.get("best_f1_confidence")),
                "crack_ap50": _num(crack.get("ap50")),
                "pothole_ap50": _num(pothole.get("ap50")),
                "crack_ap50_95": _num(crack.get("ap50_95")),
                "pothole_ap50_95": _num(pothole.get("ap50_95")),
                "train_hours": _num(record.get("training_hours")),
                "inference_ms": _num(metrics.get("inference_ms_per_image")),
                "params_m": _num(record.get("parameters_m")),
                "weights_mb": _num(record.get("weights_mb")),
                "seed": record.get("seed", ""),
                "git_commit": record.get("git_commit", ""),
                "config_hash": record.get("config_hash", ""),
                "eval_split": metrics.get("split", ""),
                "selected_weights": metrics.get("selected_weights", ""),
            })
    return out


def _num(value) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _merge_training_segments(previous_record: pathlib.Path, seconds: float,
                             resumed: bool) -> tuple[list[dict], float]:
    """Accumulate wall-clock training time across resumed segments.

    A run that was interrupted and resumed trains twice but is not two runs.
    Keeping the segments and summing them reports the real cost of producing the
    checkpoint; `training_seconds` alone would only describe the last segment.
    """
    segments: list[dict] = []
    if previous_record.is_file():
        try:
            existing = common.read_json(previous_record)
            segments = [dict(entry) for entry in existing.get("training_segments") or []]
        except (ValueError, OSError):
            segments = []
    segments.append({"seconds": round(seconds, 1), "resumed": bool(resumed),
                     "at": common.utc_now()})
    total = sum(float(entry.get("seconds", 0.0)) for entry in segments)
    return segments, total


def run(config_path: pathlib.Path, *, resume: bool = False) -> dict:
    config = load_config(config_path)
    experiment_id = str(config["id"])
    commit, dirty = _git()
    started_at = common.utc_now()
    record = {
        "id": experiment_id,
        "hypothesis": config.get("hypothesis", ""),
        "notes": config.get("notes", ""),
        "config_path": str(pathlib.Path(config_path)),
        "config": config,
        "config_hash": _config_hash(config),
        "git_commit": commit,
        "git_dirty": dirty,
        "started_at": started_at,
        "model": config.get("model", ""),
        "data": config.get("data", ""),
        "gt_dataset": config.get("gt_dataset", ""),
        "imgsz": int(config.get("train", {}).get("imgsz", 640)),
        "epochs_requested": int(config.get("train", {}).get("epochs", 0)),
        "seed": int(config.get("train", {}).get("seed", 0)),
        "status": "running",
    }

    try:
        training = _train(config, resume)
        segments, total = _merge_training_segments(
            record_path(experiment_id), training["train_seconds"], training["resumed"]
        )
        record.update({
            "training_segments": segments,
            "training_seconds": total,
            "training_hours": total / 3600.0,
            "best_checkpoint": str(training["best"]),
            "weights_mb": training["best"].stat().st_size / 1_000_000,
            "parameters": training["parameters"],
            "parameters_m": training["parameters"] / 1_000_000,
        })
        metrics, selection = evaluate_checkpoints(config, training)
        record["metrics"] = metrics
        record.update(selection)
        record["status"] = "completed"
    except Exception as exc:  # a failed run is still evidence
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-4000:]
    record["finished_at"] = common.utc_now()

    common.write_json(record_path(experiment_id), common.round_floats(record))
    rebuild_summary()
    return record
