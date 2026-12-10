"""Split assignment: ratios, class-share drift, determinism and honest failure."""

from __future__ import annotations

import pytest

from tools.dataset_pipeline.grouping import GroupingResult
from tools.dataset_pipeline.imaging import Box
from tools.dataset_pipeline.splitting import SplitError, split
from tools.dataset_pipeline.triage import Decision, TriageResult


def make_keep(count: int, pothole_every: int = 3) -> TriageResult:
    decisions = {}
    for index in range(1, count + 1):
        boxes = [Box(0, "crack", 0.1, 0.1, 0.3, 0.3)]
        if index % pothole_every == 0:
            boxes.append(Box(1, "pothole", 0.5, 0.5, 0.7, 0.7))
        stem = str(index)
        decisions[stem] = Decision(stem, "keep", "kept", boxes, len(boxes), 0, 0.0, 0.0)
    return TriageResult(source="rddc2024id", decisions=decisions)


def make_grouping(groups: list[list[str]], protocol: str = "p1_dhash") -> GroupingResult:
    grouped = {members[0]: tuple(members) for members in groups}
    stem_to_group = {
        stem: members[0] for members in groups for stem in members
    }
    return GroupingResult(
        protocol=protocol,
        options={"use_dhash": True, "use_sequences": False},
        stem_to_group=stem_to_group,
        groups=grouped,
    )


def test_split_satisfies_ratio_and_drift(make_policy) -> None:
    policy = make_policy()
    keep = make_keep(300)
    grouping = make_grouping([[str(i)] for i in range(1, 301)])
    result = split(grouping, keep, policy)

    stats = result.stats
    assert stats["constraints"]["satisfied"] is True
    assert "image-level presence" in stats["class_share_metric"]
    for name in ("train", "val", "test"):
        entry = stats["splits"][name]
        assert entry["images"] > 0
        assert entry["ratio_error"] <= policy.split.max_image_ratio_error
        assert entry["crack_share_drift"] <= policy.split.max_class_share_drift
        assert entry["pothole_share_drift"] <= policy.split.max_class_share_drift
    assert sum(e["images"] for e in stats["splits"].values()) == 300


def test_split_is_deterministic(make_policy) -> None:
    policy = make_policy()
    keep = make_keep(120)
    grouping = make_grouping([[str(i)] for i in range(1, 121)])
    first = split(grouping, keep, policy)
    second = split(grouping, keep, policy)
    assert first.assignment == second.assignment


def test_groups_never_cross_splits(make_policy) -> None:
    policy = make_policy()
    keep = make_keep(90)
    grouping = make_grouping([["1", "2", "3"], ["4", "5"], *[[str(i)] for i in range(6, 91)]])
    result = split(grouping, keep, policy)
    for members in grouping.groups.values():
        assert len({result.assignment[stem] for stem in members}) == 1


def test_impossible_constraints_fail_loudly(make_policy) -> None:
    policy = make_policy()
    keep = make_keep(120)
    groups = [[str(i) for i in range(1, 41)], [str(i) for i in range(41, 81)], [str(i) for i in range(81, 121)]]
    grouping = make_grouping(groups)
    with pytest.raises(SplitError) as excinfo:
        split(grouping, keep, policy)
    assert "empty split" in str(excinfo.value) or "ratio" in str(excinfo.value)
