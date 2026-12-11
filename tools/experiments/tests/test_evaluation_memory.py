"""Scoring must survive a GPU that is already in use.

A finished checkpoint is expensive; the evaluator is not allowed to throw it
away because another kernel holds the GPU. These tests pin the two behaviours
that came out of A1: never inherit the checkpoint's training batch size, and
fall back to CPU instead of aborting.
"""

from __future__ import annotations

import pytest

from tools.experiments import error_analysis


class _FakeResult:
    def __init__(self, path) -> None:
        self.path = str(path)
        self.boxes = None


class _FakeModel:
    def __init__(self, fail_devices=("0",)) -> None:
        self.fail_devices = set(fail_devices)
        self.devices: list[object] = []
        self.batches: list[object] = []
        self.moved_to = None
        self.predictor = object()

    def predict(self, source=None, **kwargs):
        self.devices.append(kwargs.get("device"))
        self.batches.append(kwargs.get("batch"))
        if str(kwargs.get("device")) in self.fail_devices:
            raise RuntimeError(
                "CUDA out of memory. Tried to allocate 4.22 GiB. GPU 0 has a total "
                "capacity of 14.56 GiB of which 1.76 GiB is free."
            )
        return [_FakeResult(path) for path in source]

    def to(self, device):
        self.moved_to = device
        return self


def test_predict_paths_retries_on_cpu_after_cuda_oom(tmp_path) -> None:
    paths = [tmp_path / "1.jpg", tmp_path / "2.jpg"]
    model = _FakeModel()

    raw = error_analysis._predict_paths(
        model, paths, {"1": 0, "2": 1},
        imgsz=640, conf=0.001, iou_nms=0.7, max_det=300, device="0",
    )

    assert set(raw) == {0, 1}
    assert model.devices == ["0", "cpu"], "must retry the same batch on CPU"
    assert model.moved_to == "cpu"
    assert model.predictor is None, "predictor must be rebuilt for the new device"


def test_predict_paths_never_inherits_the_training_batch_size(tmp_path) -> None:
    """`predict` inherits batch from the checkpoint; warmup then allocates a lot."""
    model = _FakeModel(fail_devices=())
    error_analysis._predict_paths(
        model, [tmp_path / "1.jpg"], {"1": 0},
        imgsz=640, conf=0.001, iou_nms=0.7, max_det=300, device="0",
    )
    assert model.batches == [1]


def test_predict_paths_reraises_a_non_oom_error(tmp_path) -> None:
    class _Broken(_FakeModel):
        def predict(self, source=None, **kwargs):
            raise RuntimeError("model file is corrupt")

    with pytest.raises(RuntimeError, match="model file is corrupt"):
        error_analysis._predict_paths(
            _Broken(), [tmp_path / "1.jpg"], {"1": 0},
            imgsz=640, conf=0.001, iou_nms=0.7, max_det=300, device="0",
        )


def test_predict_paths_does_not_swallow_oom_on_cpu(tmp_path) -> None:
    """A CPU OOM is a real failure; retrying on CPU would loop forever."""

    class _AlwaysOom(_FakeModel):
        def predict(self, source=None, **kwargs):
            raise RuntimeError("DefaultCPUAllocator: can't allocate memory")

    with pytest.raises(RuntimeError):
        error_analysis._predict_paths(
            _AlwaysOom(fail_devices=("0", "cpu")), [tmp_path / "1.jpg"], {"1": 0},
            imgsz=640, conf=0.001, iou_nms=0.7, max_det=300, device="cpu",
        )


def test_evaluate_checkpoints_honours_a_device_override(monkeypatch) -> None:
    from tools.experiments import run_experiment

    seen: list[str] = []

    def fake_evaluate(config, checkpoint):
        seen.append(str(config.get("eval", {}).get("device")))
        return {"map50": 0.2, "map50_95": 0.1}

    monkeypatch.setattr(run_experiment, "evaluate", fake_evaluate)
    config = {"eval": {"mode": "taxonomy", "device": "0"}}

    run_experiment.evaluate_checkpoints(config, {"best": "best.pt"}, device="cpu")
    assert seen == ["cpu"]
    assert config["eval"]["device"] == "0", "the config is not mutated"

    run_experiment.evaluate_checkpoints(config, {"best": "best.pt"})
    assert seen[-1] == "0"
