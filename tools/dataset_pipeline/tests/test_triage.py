"""The ``others`` triage rule: keep, drop the redundant box, or exclude."""

from __future__ import annotations

from tools.dataset_pipeline.audit import Record
from tools.dataset_pipeline.imaging import Box
from tools.dataset_pipeline.triage import classify


def make_record(stem: str, boxes: list[Box], with_label: bool = True, unreadable: bool = False) -> Record:
    return Record(
        stem=stem,
        image_path=f"datasets/raw/images/{stem}.png",
        label_path=f"datasets/raw/labels/{stem}.txt" if with_label else None,
        suffix=".png",
        width=32,
        height=32,
        sha256=stem.rjust(64, "0"),
        dhash=0,
        boxes=boxes,
        malformed_lines=0,
        invalid_boxes=0,
        unreadable=unreadable,
    )


def crack(x1=0.0, y1=0.0, x2=0.4, y2=0.4) -> Box:
    return Box(0, "crack", x1, y1, x2, y2)


def others(x1: float, y1: float, x2: float, y2: float) -> Box:
    return Box(2, "others", x1, y1, x2, y2)


def test_plain_target_image_is_kept(make_policy) -> None:
    policy = make_policy()
    source = policy.active_source()
    result = classify({"1": make_record("1", [crack()])}, policy, source)
    assert result.decisions["1"].decision == "keep"
    assert result.decisions["1"].reason == "kept"


def test_missing_annotation_is_excluded_not_a_negative(make_policy) -> None:
    policy = make_policy()
    source = policy.active_source()
    result = classify({"1": make_record("1", [], with_label=False)}, policy, source)
    decision = result.decisions["1"]
    assert (decision.decision, decision.reason) == ("exclude", "missing_annotation")


def test_unreadable_image_is_excluded(make_policy) -> None:
    policy = make_policy()
    source = policy.active_source()
    result = classify({"1": make_record("1", [], unreadable=True)}, policy, source)
    assert result.decisions["1"].reason == "unreadable_image"


def test_others_only_image_is_excluded(make_policy) -> None:
    policy = make_policy()
    source = policy.active_source()
    result = classify({"1": make_record("1", [others(0.1, 0.1, 0.2, 0.2)])}, policy, source)
    decision = result.decisions["1"]
    assert (decision.decision, decision.reason) == ("exclude", "exclude_excluded_class_only")


def test_covered_others_box_is_dropped_and_image_kept(make_policy) -> None:
    policy = make_policy()
    source = policy.active_source()
    box = crack()
    covered = others(0.1, 0.1, 0.2, 0.2)  # fully inside the crack box
    result = classify({"1": make_record("1", [box, covered])}, policy, source)
    decision = result.decisions["1"]
    assert (decision.decision, decision.reason) == ("keep", "keep_excluded_box_redundant")
    assert [b.class_name for b in decision.boxes] == ["crack"]


def test_disjoint_others_box_excludes_the_image(make_policy) -> None:
    policy = make_policy()
    source = policy.active_source()
    result = classify(
        {"1": make_record("1", [crack(), others(0.6, 0.6, 0.9, 0.9)])}, policy, source
    )
    decision = result.decisions["1"]
    assert (decision.decision, decision.reason) == (
        "exclude",
        "exclude_excluded_box_disjoint",
    )
    assert decision.review == "not_needed"


def test_partially_overlapping_others_box_needs_review(make_policy) -> None:
    policy = make_policy()
    source = policy.active_source()
    result = classify(
        {"1": make_record("1", [crack(), others(0.3, 0.3, 0.9, 0.9)])}, policy, source
    )
    decision = result.decisions["1"]
    assert decision.decision == "exclude"
    assert decision.review == "pending"


def test_review_can_rescue_or_confirm_a_pending_image(make_policy) -> None:
    policy = make_policy()
    source = policy.active_source()
    record = make_record("1", [crack(), others(0.3, 0.3, 0.9, 0.9)])

    kept = classify({"1": record}, policy, source, {"1": "keep"})
    assert kept.decisions["1"].decision == "keep"
    assert kept.decisions["1"].reason == "kept_by_review"

    dropped = classify({"1": record}, policy, source, {"1": "exclude"})
    assert dropped.decisions["1"].decision == "exclude"
    assert dropped.decisions["1"].reason == "excluded_by_review"
