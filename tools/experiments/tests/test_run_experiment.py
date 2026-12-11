"""Tests for the experiment record/summary layer.

No training is started here: only the parts that turn a record into the
committed comparison table are exercised.
"""

from __future__ import annotations

import csv
import json

from tools.experiments import run_experiment


def _record(experiment_id: str = "A9") -> dict:
    return {
        "id": experiment_id,
        "status": "completed",
        "hypothesis": "synthetic",
        "model": "yolov8n.pt",
        "imgsz": 640,
        "epochs_requested": 50,
        "seed": 42,
        "git_commit": "abc1234",
        "config_hash": "deadbeef",
        "training_hours": 1.5,
        "parameters_m": 3.01,
        "weights_mb": 6.2,
        "metrics": {
            "split": "val",
            "map50": 0.2641,
            "map50_95": 0.1140,
            "precision_at_best_f1": 0.372,
            "recall_at_best_f1": 0.305,
            "f1_at_best_f1": 0.334,
            "best_f1_confidence": 0.12,
            "inference_ms_per_image": 35.5,
            "per_class": {
                "crack": {"ap50": 0.3141, "ap50_95": 0.1416},
                "pothole": {"ap50": 0.2140, "ap50_95": 0.0865},
            },
        },
    }


def test_rebuild_summary_writes_one_row_per_record(tmp_path, monkeypatch) -> None:
    records = tmp_path / "records"
    records.mkdir()
    (records / "A9.json").write_text(json.dumps(_record()), encoding="utf-8")
    monkeypatch.setattr(run_experiment.common, "EXPERIMENTS_DIR", tmp_path)

    path = run_experiment.rebuild_summary()
    assert path == tmp_path / "summary.csv"

    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == "A9"
    assert row["map50"] == "0.2641"
    assert row["crack_ap50"] == "0.3141"
    assert row["pothole_ap50"] == "0.2140"
    assert row["eval_split"] == "val"
    assert list(row) == run_experiment.SUMMARY_FIELDS


def test_summary_keeps_failed_runs_visible(tmp_path, monkeypatch) -> None:
    records = tmp_path / "records"
    records.mkdir()
    failed = _record("A8")
    failed.update({"status": "failed", "metrics": {}, "error": "CUDA out of memory"})
    (records / "A8.json").write_text(json.dumps(failed), encoding="utf-8")
    monkeypatch.setattr(run_experiment.common, "EXPERIMENTS_DIR", tmp_path)

    with run_experiment.rebuild_summary().open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["status"] == "failed"
    assert rows[0]["map50"] == ""


def test_config_hash_is_stable_and_order_independent() -> None:
    first = {"id": "A1", "train": {"imgsz": 640, "batch": 16}}
    second = {"train": {"batch": 16, "imgsz": 640}, "id": "A1"}
    assert run_experiment._config_hash(first) == run_experiment._config_hash(second)
    changed = {"id": "A1", "train": {"imgsz": 960, "batch": 16}}
    assert run_experiment._config_hash(first) != run_experiment._config_hash(changed)


def test_training_time_accumulates_across_resumes(tmp_path) -> None:
    record = tmp_path / "A1.json"
    segments, total = run_experiment._merge_training_segments(record, 3600.0, False)
    assert total == 3600.0
    record.write_text(json.dumps({"training_segments": segments}), encoding="utf-8")

    segments, total = run_experiment._merge_training_segments(record, 600.0, True)
    assert total == 4200.0
    assert [entry["resumed"] for entry in segments] == [False, True]


def test_training_time_survives_a_corrupt_previous_record(tmp_path) -> None:
    record = tmp_path / "A1.json"
    record.write_text("{not json", encoding="utf-8")
    segments, total = run_experiment._merge_training_segments(record, 120.0, False)
    assert total == 120.0
    assert len(segments) == 1


def test_evaluate_only_scores_an_existing_checkpoint(tmp_path, monkeypatch) -> None:
    """A finished checkpoint must not be thrown away because scoring crashed."""
    import yaml

    runs = tmp_path / "runs" / "A1" / "weights"
    runs.mkdir(parents=True)
    (runs / "best.pt").write_bytes(b"weights")
    config = {
        "id": "A1",
        "model": "yolov8n.pt",
        "data": "data.yaml",
        "project": str(tmp_path / "runs"),
        "name": "A1",
        "train": {"epochs": 50, "imgsz": 640},
        "eval": {"mode": "taxonomy", "split": "val"},
    }
    config_path = tmp_path / "configs" / "A1.yaml"
    config_path.parent.mkdir()
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(run_experiment, "evaluate_checkpoints",
                        lambda cfg, training, device=None: ({"map50": 0.31, "map50_95": 0.12,
                                                "precision_at_best_f1": 0.4,
                                                "recall_at_best_f1": 0.3,
                                                "selected_weights": "best"},
                                               {"weights_chosen": "best",
                                                "checkpoint": str(runs / "best.pt")}))
    monkeypatch.setattr(run_experiment.common, "EXPERIMENTS_DIR", tmp_path / "experiments")

    record = run_experiment.evaluate_only(config_path)
    assert record["status"] == "completed"
    assert record["metrics"]["map50"] == 0.31
    assert record["evaluated_without_training"] is True
    assert record["weights_chosen"] == "best"

    written = json.loads((tmp_path / "experiments" / "records" / "A1.json").read_text())
    assert written["status"] == "completed"
    assert (tmp_path / "experiments" / "summary.csv").is_file()


def test_evaluate_only_keeps_the_earlier_failure_and_training_time(tmp_path, monkeypatch) -> None:
    import yaml

    runs = tmp_path / "runs" / "A1" / "weights"
    runs.mkdir(parents=True)
    (runs / "best.pt").write_bytes(b"weights")
    config = {"id": "A1", "model": "yolov8n.pt", "project": str(tmp_path / "runs"),
              "name": "A1", "train": {"epochs": 50}, "eval": {"mode": "taxonomy"}}
    config_path = tmp_path / "A1.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    records = tmp_path / "experiments" / "records"
    records.mkdir(parents=True)
    (records / "A1.json").write_text(json.dumps({
        "id": "A1", "status": "failed", "error": "UnidentifiedImageError: 10.npy",
        "finished_at": "2026-12-11T15:50:13+00:00",
        "training_hours": 1.3365,
        "training_segments": [{"seconds": 4811.4, "resumed": False}],
    }), encoding="utf-8")

    monkeypatch.setattr(run_experiment, "evaluate_checkpoints",
                        lambda cfg, training, device=None: ({"map50": 0.3, "map50_95": 0.1},
                                               {"weights_chosen": "best", "checkpoint": "x"}))
    monkeypatch.setattr(run_experiment.common, "EXPERIMENTS_DIR", tmp_path / "experiments")

    record = run_experiment.evaluate_only(config_path)
    assert record["status"] == "completed"
    assert record["training_hours"] == 1.3365
    assert record["previous_failure"]["error"].startswith("UnidentifiedImageError")
    assert "error" not in record


def test_shipped_configs_load_and_match_their_ids() -> None:
    from pathlib import Path

    configs = Path(run_experiment.common.REPO_ROOT) / "experiments" / "configs"
    paths = sorted(configs.glob("A*.yaml"))
    assert paths, "expected the A1-A3 screen configs to be committed"
    for path in paths:
        config = run_experiment.load_config(path)
        assert config["id"] in path.name
        assert config["train"]["imgsz"] in (640, 960)
        assert config["eval"]["split"] == "val"
