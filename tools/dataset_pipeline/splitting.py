"""Stage 4 - assign whole leakage groups to train / val / test.

Constraints (all checked, none relaxed silently):

* image counts close to the requested ratios (``max_image_ratio_error``)
* for every split and every target class, the **image-level presence share**
  may differ from the whole dataset by at most ``max_class_share_drift``
* no leakage group may span splits (guaranteed by construction)

If the constraints cannot be met, the stage raises ``SplitError`` with the best
attempt's statistics instead of returning a split that looks fine but is not.
"""

from __future__ import annotations

import dataclasses
import random

from .grouping import GroupingResult
from .policy import Policy
from .triage import TriageResult

SPLITS = ("train", "val", "test")


class SplitError(RuntimeError):
    """The requested ratios/class balance are unreachable without breaking groups."""


@dataclasses.dataclass
class GroupMeta:
    stems: tuple[str, ...]
    n_images: int
    n_crack: int          # images containing at least one crack box
    n_pothole: int
    n_crack_boxes: int
    n_pothole_boxes: int


@dataclasses.dataclass
class SplitResult:
    protocol: str
    assignment: dict[str, str]
    stats: dict


def _group_meta(
    grouping: GroupingResult, keep: TriageResult, policy: Policy
) -> dict[str, GroupMeta]:
    class_map = policy.source(keep.source).class_map
    meta: dict[str, GroupMeta] = {}
    for group_id, members in grouping.groups.items():
        n_crack = n_pothole = cb = pb = 0
        for stem in members:
            decision = keep.keep.get(stem)
            if decision is None:
                continue
            names = {class_map.get(box.class_name, box.class_name) for box in decision.boxes}
            if "crack" in names:
                n_crack += 1
            if "pothole" in names:
                n_pothole += 1
            for box in decision.boxes:
                if class_map.get(box.class_name) == "crack":
                    cb += 1
                elif class_map.get(box.class_name) == "pothole":
                    pb += 1
        meta[group_id] = GroupMeta(
            stems=members,
            n_images=len(members),
            n_crack=n_crack,
            n_pothole=n_pothole,
            n_crack_boxes=cb,
            n_pothole_boxes=pb,
        )
    return meta


def _blank() -> dict[str, float]:
    return {"images": 0, "crack": 0, "pothole": 0, "crack_boxes": 0, "pothole_boxes": 0}


def _add(agg: dict[str, float], meta: GroupMeta, sign: int = 1) -> None:
    agg["images"] += sign * meta.n_images
    agg["crack"] += sign * meta.n_crack
    agg["pothole"] += sign * meta.n_pothole
    agg["crack_boxes"] += sign * meta.n_crack_boxes
    agg["pothole_boxes"] += sign * meta.n_pothole_boxes


def _score(
    agg: dict[str, dict[str, float]],
    totals: dict[str, float],
    target: dict[str, float],
    tol_ratio: float,
    tol_drift: float,
) -> float:
    score = 0.0
    n_total = totals["images"]
    for split in SPLITS:
        counts = agg[split]
        if n_total:
            error = abs(counts["images"] - target[split]) / n_total
            score += max(0.0, error - tol_ratio) * 100.0
            score += error * 0.01
        if counts["images"]:
            for key in ("crack", "pothole"):
                whole_share = totals[key] / n_total if n_total else 0.0
                share = counts[key] / counts["images"]
                drift = abs(share - whole_share)
                score += max(0.0, drift - tol_drift) * 100.0
                score += drift * 0.01
    return score


def _violations(
    agg: dict[str, dict[str, float]],
    totals: dict[str, float],
    target: dict[str, float],
    tol_ratio: float,
    tol_drift: float,
) -> list[str]:
    problems: list[str] = []
    n_total = totals["images"]
    for split in SPLITS:
        counts = agg[split]
        if n_total:
            error = abs(counts["images"] - target[split]) / n_total
            if error > tol_ratio:
                problems.append(
                    f"{split}: image ratio error {error:.4f} > {tol_ratio:.4f} "
                    f"({int(counts['images'])} images)"
                )
        if not counts["images"]:
            problems.append(f"{split}: empty split")
            continue
        for key in ("crack", "pothole"):
            whole_share = totals[key] / n_total if n_total else 0.0
            share = counts[key] / counts["images"]
            if abs(share - whole_share) > tol_drift:
                problems.append(
                    f"{split}: {key} image share {share:.4f} drifts "
                    f"{abs(share - whole_share):.4f} from {whole_share:.4f}"
                )
    return problems


def split(
    grouping: GroupingResult,
    keep: TriageResult,
    policy: Policy,
    protocol: str | None = None,
) -> SplitResult:
    name = grouping.protocol
    meta = _group_meta(grouping, keep, policy)
    totals = _blank()
    for item in meta.values():
        _add(totals, item)
    n_total = int(totals["images"])
    if n_total == 0:
        raise SplitError("no images survived triage")

    ratios = policy.split.ratios
    target = {s: ratios[s] * n_total for s in SPLITS}
    tol_ratio = policy.split.max_image_ratio_error
    tol_drift = policy.split.max_class_share_drift
    tol_images = max(1.0, tol_ratio * n_total)

    rng = random.Random(policy.split.seed)
    order = sorted(meta)
    rng.shuffle(order)

    assignment: dict[str, str] = {}
    agg = {s: _blank() for s in SPLITS}

    # -- initial fill: val and test take whole groups until close to target --
    for split in ("val", "test"):
        for group_id in order:
            if group_id in assignment:
                continue
            item = meta[group_id]
            if agg[split]["images"] + item.n_images <= target[split] + tol_images:
                assignment[group_id] = split
                _add(agg[split], item)
    for group_id in order:
        assignment.setdefault(group_id, "train")
    for group_id, split in assignment.items():
        if split == "train":
            _add(agg["train"], meta[group_id])

    # -- repair: moves and swaps, deterministic given the seed ---------------
    best = _score(agg, totals, target, tol_ratio, tol_drift)
    for _ in range(6000):
        if best <= 0.0:
            break
        move = rng.random() < 0.5
        a, b = rng.sample(SPLITS, 2)
        candidates_a = [g for g, s in assignment.items() if s == a]
        candidates_b = [g for g, s in assignment.items() if s == b]
        if not candidates_a or not candidates_b:
            continue
        g1 = rng.choice(candidates_a)
        if move:
            g2 = None
            _add(agg[a], meta[g1], -1)
            _add(agg[b], meta[g1], +1)
        else:
            g2 = rng.choice(candidates_b)
            _add(agg[a], meta[g1], -1)
            _add(agg[b], meta[g1], +1)
            _add(agg[b], meta[g2], -1)
            _add(agg[a], meta[g2], +1)
        candidate = _score(agg, totals, target, tol_ratio, tol_drift)
        if candidate < best - 1e-12:
            best = candidate
            if move:
                assignment[g1] = b
            else:
                assignment[g1], assignment[g2] = b, a
        else:
            if g2 is None:
                _add(agg[a], meta[g1], +1)
                _add(agg[b], meta[g1], -1)
            else:
                _add(agg[a], meta[g1], +1)
                _add(agg[b], meta[g1], -1)
                _add(agg[b], meta[g2], +1)
                _add(agg[a], meta[g2], -1)

    problems = _violations(agg, totals, target, tol_ratio, tol_drift)
    stats = _build_stats(name, policy, agg, totals, target, meta, grouping)
    if problems:
        raise SplitError(
            f"protocol {name!r} cannot satisfy the split constraints: " + "; ".join(problems)
        )

    stem_assignment = {
        stem: assignment[group_id]
        for group_id, members in grouping.groups.items()
        for stem in members
        if stem in keep.keep
    }
    return SplitResult(protocol=name, assignment=stem_assignment, stats=stats)


def _build_stats(
    name: str,
    policy: Policy,
    agg: dict[str, dict[str, float]],
    totals: dict[str, float],
    target: dict[str, float],
    meta: dict[str, GroupMeta],
    grouping: GroupingResult,
) -> dict:
    n_total = totals["images"]
    whole = {
        "images": int(n_total),
        "crack_images": int(totals["crack"]),
        "pothole_images": int(totals["pothole"]),
        "crack_image_share": round(totals["crack"] / n_total, 6) if n_total else 0.0,
        "pothole_image_share": round(totals["pothole"] / n_total, 6) if n_total else 0.0,
        "crack_boxes": int(totals["crack_boxes"]),
        "pothole_boxes": int(totals["pothole_boxes"]),
    }
    splits = {}
    for split in SPLITS:
        counts = agg[split]
        n = counts["images"] or 1
        entries = {
            "images": int(counts["images"]),
            "requested_ratio": policy.split.ratios[split],
            "achieved_ratio": round(counts["images"] / n_total, 6) if n_total else 0.0,
            "ratio_error": round(abs(counts["images"] - target[split]) / n_total, 6)
            if n_total
            else 0.0,
            # PRIMARY constraint metric: fraction of images that contain the class
            "crack_images": int(counts["crack"]),
            "crack_image_share": round(counts["crack"] / n, 6),
            "crack_share_drift": round(abs(counts["crack"] / n - totals["crack"] / n_total), 6)
            if n_total
            else 0.0,
            "pothole_images": int(counts["pothole"]),
            "pothole_image_share": round(counts["pothole"] / n, 6),
            "pothole_share_drift": round(
                abs(counts["pothole"] / n - totals["pothole"] / n_total), 6
            )
            if n_total
            else 0.0,
            # SECONDARY, reported only: object/box level distribution
            "crack_boxes": int(counts["crack_boxes"]),
            "crack_box_share": round(counts["crack_boxes"] / max(1.0, counts["crack_boxes"] + counts["pothole_boxes"]), 6),
            "pothole_boxes": int(counts["pothole_boxes"]),
            "pothole_box_share": round(counts["pothole_boxes"] / max(1.0, counts["crack_boxes"] + counts["pothole_boxes"]), 6),
        }
        splits[split] = entries

    return {
        "protocol": name,
        "options": grouping.options,
        "seed": policy.split.seed,
        "policy_fingerprint": policy.fingerprint(),
        "class_share_metric": (
            "primary = image-level presence (frac. of images containing the class); "
            "secondary = object/box share"
        ),
        "constraints": {
            "max_image_ratio_error": policy.split.max_image_ratio_error,
            "max_class_share_drift": policy.split.max_class_share_drift,
            "satisfied": True,
        },
        "whole": whole,
        "splits": splits,
        "groups": grouping.stats(),
    }
