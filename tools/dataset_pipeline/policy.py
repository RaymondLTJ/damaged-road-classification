"""Load and validate ``configs/dataset_policy.yaml``.

Everything dataset-specific (class mapping, exclusions, split ratios, leakage
grouping) lives in the policy file. This module turns it into frozen
dataclasses so the rest of the pipeline cannot mutate it by accident, and fails
loudly if the file is inconsistent.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
from typing import Any

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "dataset_policy.yaml"


class PolicyError(ValueError):
    """The policy file is missing, malformed, or internally inconsistent."""


@dataclasses.dataclass(frozen=True)
class TargetClass:
    name: str
    id: int


@dataclasses.dataclass(frozen=True)
class SplitPolicy:
    ratios: dict[str, float]
    max_image_ratio_error: float
    max_class_share_drift: float
    seed: int


@dataclasses.dataclass(frozen=True)
class LeakagePolicy:
    dhash_distance: int
    sequence_block_size: int
    max_group_images: int
    protocols: dict[str, dict[str, bool]]
    default_protocol: str


@dataclasses.dataclass(frozen=True)
class MixedClassPolicy:
    coverage_iou_min: float
    coverage_area_min: float
    default_for_unflagged_review: str


@dataclasses.dataclass(frozen=True)
class SourcePolicy:
    key: str
    enabled: bool
    label: str
    archive: pathlib.Path | None
    raw_dir: pathlib.Path
    image_dirs: tuple[str, ...]
    label_dirs: tuple[str, ...]
    image_extensions: tuple[str, ...]
    classes_file: str | None
    class_map: dict[str, str]
    excluded_classes: dict[str, str]
    mixed_policy: MixedClassPolicy
    unlabeled_images: str
    duplicate_images: str


@dataclasses.dataclass(frozen=True)
class OutputPolicy:
    work_dir: pathlib.Path
    dataset_dir: pathlib.Path
    splits_dir: pathlib.Path
    docs: pathlib.Path
    link_mode: str


@dataclasses.dataclass(frozen=True)
class Policy:
    path: pathlib.Path
    raw: dict[str, Any]
    version: int
    target_classes: tuple[TargetClass, ...]
    split: SplitPolicy
    leakage: LeakagePolicy
    outputs: OutputPolicy
    sources: dict[str, SourcePolicy]

    # -- derived helpers ----------------------------------------------------
    @property
    def target_names(self) -> tuple[str, ...]:
        return tuple(tc.name for tc in self.target_classes)

    def class_id(self, name: str) -> int:
        for tc in self.target_classes:
            if tc.name == name:
                return tc.id
        raise PolicyError(f"{name!r} is not a target class")

    @property
    def enabled_source_keys(self) -> list[str]:
        return [k for k, s in self.sources.items() if s.enabled]

    def source(self, key: str) -> SourcePolicy:
        try:
            return self.sources[key]
        except KeyError:
            raise PolicyError(
                f"unknown dataset source {key!r}; configured: {sorted(self.sources)}"
            ) from None

    def active_source(self, key: str | None = None) -> SourcePolicy:
        """Return the requested source, defaulting to the single enabled one."""
        enabled = self.enabled_source_keys
        if key is None:
            if len(enabled) != 1:
                raise PolicyError(
                    f"expected exactly one enabled source when none is given, found {enabled}"
                )
            key = enabled[0]
        source = self.source(key)
        if not source.enabled:
            raise PolicyError(f"dataset source {key!r} is disabled in the policy")
        return source

    def fingerprint(self) -> str:
        """Stable hash of the policy content (paths included, comments excluded)."""
        canonical = json.dumps(self.raw, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def protocol(self, name: str | None = None) -> tuple[str, dict[str, bool]]:
        name = name or self.leakage.default_protocol
        try:
            return name, dict(self.leakage.protocols[name])
        except KeyError:
            raise PolicyError(
                f"unknown split protocol {name!r}; configured: {sorted(self.leakage.protocols)}"
            ) from None

    # -- construction -------------------------------------------------------
    @classmethod
    def load(cls, path: pathlib.Path | str | None = None) -> "Policy":
        path = pathlib.Path(path) if path else DEFAULT_CONFIG_PATH
        if not path.is_file():
            raise PolicyError(f"dataset policy not found: {path}")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise PolicyError(f"{path} is not valid YAML: {exc}") from exc
        return cls.from_mapping(data, path=path)

    @classmethod
    def from_mapping(cls, data: Any, path: pathlib.Path | None = None) -> "Policy":
        if not isinstance(data, dict):
            raise PolicyError("policy must be a mapping at the top level")

        def need(node: Any, key: str, where: str) -> Any:
            if not isinstance(node, dict) or key not in node:
                raise PolicyError(f"missing {where}.{key}")
            return node[key]

        base = (path.parent.parent if path else REPO_ROOT)

        def resolve(value: str) -> pathlib.Path:
            p = pathlib.Path(value)
            return p if p.is_absolute() else (base / p)

        version = int(need(data, "version", "policy"))

        targets: list[TargetClass] = []
        for item in need(data, "target_classes", "policy"):
            targets.append(TargetClass(name=str(item["name"]), id=int(item["id"])))
        if len({t.name for t in targets}) != len(targets):
            raise PolicyError("duplicate target class name")
        if len({t.id for t in targets}) != len(targets):
            raise PolicyError("duplicate target class id")
        if sorted(t.id for t in targets) != list(range(len(targets))):
            raise PolicyError("target class ids must be 0..n-1")

        split_raw = need(data, "split", "policy")
        ratios = {k: float(v) for k, v in need(split_raw, "ratios", "split").items()}
        if sorted(ratios) != ["test", "train", "val"]:
            raise PolicyError(f"split.ratios must have exactly train/val/test, got {sorted(ratios)}")
        if abs(sum(ratios.values()) - 1.0) > 1e-6:
            raise PolicyError("split.ratios must sum to 1.0")

        split = SplitPolicy(
            ratios=ratios,
            max_image_ratio_error=float(need(split_raw, "max_image_ratio_error", "split")),
            max_class_share_drift=float(need(split_raw, "max_class_share_drift", "split")),
            seed=int(need(split_raw, "seed", "split")),
        )

        leak_raw = need(data, "leakage", "policy")
        protocols = {}
        for name, cfg in need(leak_raw, "protocols", "leakage").items():
            protocols[name] = {
                "use_dhash": bool(cfg.get("use_dhash", False)),
                "use_sequences": bool(cfg.get("use_sequences", False)),
            }
        leakage = LeakagePolicy(
            dhash_distance=int(need(leak_raw, "dhash_distance", "leakage")),
            sequence_block_size=int(need(leak_raw, "sequence_block_size", "leakage")),
            max_group_images=int(need(leak_raw, "max_group_images", "leakage")),
            protocols=protocols,
            default_protocol=str(need(leak_raw, "default_protocol", "leakage")),
        )
        if leakage.default_protocol not in protocols:
            raise PolicyError(
                f"leakage.default_protocol {leakage.default_protocol!r} is not in leakage.protocols"
            )

        out_raw = need(data, "outputs", "policy")
        outputs = OutputPolicy(
            work_dir=resolve(str(need(out_raw, "work_dir", "outputs"))),
            dataset_dir=resolve(str(need(out_raw, "dataset_dir", "outputs"))),
            splits_dir=resolve(str(need(out_raw, "splits_dir", "outputs"))),
            docs=resolve(str(need(out_raw, "docs", "outputs"))),
            link_mode=str(need(out_raw, "link_mode", "outputs")),
        )
        if outputs.link_mode not in {"hardlink", "copy", "symlink"}:
            raise PolicyError("outputs.link_mode must be hardlink, copy or symlink")

        sources: dict[str, SourcePolicy] = {}
        for key, node in need(data, "sources", "policy").items():
            class_map = {str(k): str(v) for k, v in need(node, "class_map", key).items()}
            unknown = sorted(set(class_map.values()) - set(t.name for t in targets))
            if unknown:
                raise PolicyError(f"source {key!r} maps to unknown target classes {unknown}")
            excluded = {
                str(k): str(v) for k, v in (node.get("excluded_classes") or {}).items()
            }
            overlap = sorted(set(class_map) & set(excluded))
            if overlap:
                raise PolicyError(f"source {key!r} class {overlap} is both mapped and excluded")

            mixed_raw = node.get("mixed_excluded_class_policy") or {}
            mixed = MixedClassPolicy(
                coverage_iou_min=float(mixed_raw.get("coverage_iou_min", 0.30)),
                coverage_area_min=float(mixed_raw.get("coverage_area_min", 0.60)),
                default_for_unflagged_review=str(
                    mixed_raw.get("default_for_unflagged_review", "exclude")
                ),
            )
            if mixed.default_for_unflagged_review not in {"exclude", "keep"}:
                raise PolicyError("mixed_excluded_class_policy.default_for_unflagged_review")

            unlabeled = str(node.get("unlabeled_images", "exclude"))
            if unlabeled not in {"exclude", "negatives"}:
                raise PolicyError(f"source {key!r}: unlabeled_images must be exclude|negatives")
            duplicates = str(node.get("duplicate_images", "link"))
            if duplicates not in {"link", "drop"}:
                raise PolicyError(f"source {key!r}: duplicate_images must be link|drop")

            archive_value = node.get("archive")
            sources[key] = SourcePolicy(
                key=key,
                enabled=bool(node.get("enabled", False)),
                label=str(node.get("label", key)),
                archive=resolve(str(archive_value)) if archive_value else None,
                raw_dir=resolve(str(need(node, "raw_dir", key))),
                image_dirs=tuple(str(x) for x in need(node, "image_dirs", key)),
                label_dirs=tuple(str(x) for x in need(node, "label_dirs", key)),
                image_extensions=tuple(
                    e.lower() for e in node.get("image_extensions", [".jpg", ".jpeg", ".png"])
                ),
                classes_file=(
                    str(node["classes_file"]) if node.get("classes_file") else None
                ),
                class_map=class_map,
                excluded_classes=excluded,
                mixed_policy=mixed,
                unlabeled_images=unlabeled,
                duplicate_images=duplicates,
            )

        if not sources:
            raise PolicyError("policy defines no dataset sources")

        return cls(
            path=path or DEFAULT_CONFIG_PATH,
            raw=data,
            version=version,
            target_classes=tuple(targets),
            split=split,
            leakage=leakage,
            outputs=outputs,
            sources=sources,
        )


def get_policy(path: pathlib.Path | str | None = None) -> Policy:
    """Convenience wrapper used by the CLI."""
    return Policy.load(path)
