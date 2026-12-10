"""Source-agnostic road-damage dataset preparation pipeline.

The pipeline never trains a model. It reads raw dataset archives, applies an
explicit policy (``configs/dataset_policy.yaml``), and produces a validated
two-class YOLO dataset plus audit and split artifacts.

Entry point::

    python -m tools.dataset_pipeline.cli all --source rddc2024id
"""

__all__ = ["policy"]
