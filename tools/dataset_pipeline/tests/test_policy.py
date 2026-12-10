"""Policy loading, validation and the repository's real configuration."""

from __future__ import annotations

import pytest

from tools.dataset_pipeline.policy import DEFAULT_CONFIG_PATH, Policy, PolicyError


def test_repository_policy_is_valid() -> None:
    policy = Policy.load()
    assert [t.name for t in policy.target_classes] == ["crack", "pothole"]
    assert policy.enabled_source_keys == ["rddc2024id"]
    assert policy.leakage.default_protocol == "p1_dhash"
    assert "p2_blocks_dhash" in policy.leakage.protocols
    assert policy.active_source().class_map["longitudinal"] == "crack"


def test_repository_policy_exists() -> None:
    assert DEFAULT_CONFIG_PATH.is_file()


def test_ratios_must_sum_to_one(make_policy) -> None:
    with pytest.raises(PolicyError):
        make_policy(split={
            "ratios": {"train": 0.7, "val": 0.2, "test": 0.2},
            "max_image_ratio_error": 0.02,
            "max_class_share_drift": 0.05,
            "seed": 1,
        })


def test_class_map_must_only_target_known_classes(make_policy) -> None:
    with pytest.raises(PolicyError):
        make_policy(sources={
            "rddc2024id": {
                "enabled": True,
                "raw_dir": "datasets/raw",
                "image_dirs": ["images"],
                "label_dirs": ["labels"],
                "classes_file": "labels/classes.txt",
                "class_map": {"crack": "crack", "pothole": "scratch"},
            }
        })


def test_class_cannot_be_mapped_and_excluded(make_policy) -> None:
    with pytest.raises(PolicyError):
        make_policy(sources={
            "rddc2024id": {
                "enabled": True,
                "raw_dir": "datasets/raw",
                "image_dirs": ["images"],
                "label_dirs": ["labels"],
                "classes_file": "labels/classes.txt",
                "class_map": {"crack": "crack"},
                "excluded_classes": {"crack": "contradiction"},
            }
        })


def test_unknown_protocol_is_rejected(make_policy) -> None:
    policy = make_policy()
    with pytest.raises(PolicyError):
        policy.protocol("nope")


def test_fingerprint_is_stable(make_policy, tmp_path) -> None:
    first = make_policy()
    second = Policy.from_mapping(
        __import__("copy").deepcopy(first.raw),
        path=tmp_path / "configs" / "other.yaml",
    )
    assert first.fingerprint() == second.fingerprint()
