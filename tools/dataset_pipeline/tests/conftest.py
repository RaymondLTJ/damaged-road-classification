import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.dataset_pipeline.policy import Policy  # noqa: E402


def base_policy_data(**overrides):
    data = {
        "version": 1,
        "target_classes": [
            {"name": "crack", "id": 0},
            {"name": "pothole", "id": 1},
        ],
        "split": {
            "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
            "max_image_ratio_error": 0.02,
            "max_class_share_drift": 0.05,
            "seed": 7,
        },
        "leakage": {
            "dhash_distance": 6,
            "sequence_block_size": 5,
            "max_group_images": 200,
            "protocols": {
                "p0_random": {"use_dhash": False, "use_sequences": False},
                "p1_dhash": {"use_dhash": True, "use_sequences": False},
                "p2_blocks_dhash": {"use_dhash": True, "use_sequences": True},
            },
            "default_protocol": "p1_dhash",
        },
        "outputs": {
            "work_dir": "datasets/work",
            "dataset_dir": "datasets/yolo",
            "splits_dir": "splits",
            "docs": "docs/DATASET_TEST.md",
            "link_mode": "copy",
        },
        "sources": {
            "rddc2024id": {
                "enabled": True,
                "label": "synthetic",
                "raw_dir": "datasets/raw",
                "image_dirs": ["images"],
                "label_dirs": ["labels"],
                "classes_file": "labels/classes.txt",
                "class_map": {"crack": "crack", "pothole": "pothole"},
                "excluded_classes": {"others": "outside the target"},
                "mixed_excluded_class_policy": {
                    "coverage_iou_min": 0.30,
                    "coverage_area_min": 0.60,
                    "default_for_unflagged_review": "exclude",
                },
                "unlabeled_images": "exclude",
                "duplicate_images": "link",
            }
        },
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key] = {**data[key], **value}
        else:
            data[key] = value
    return data


@pytest.fixture
def make_policy(tmp_path):
    def factory(**overrides) -> Policy:
        path = tmp_path / "configs" / "dataset_policy.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        return Policy.from_mapping(base_policy_data(**overrides), path=path)

    return factory
