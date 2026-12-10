"""Leakage grouping: numeric blocks, perceptual links and the size guard."""

from __future__ import annotations

import pytest

from tools.dataset_pipeline.grouping import GroupingError, build


def _hashes(stems: list[str]) -> dict[str, int]:
    # distinct, non-zero hashes so the dHash pass never links them by accident
    return {stem: (int(stem) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF or 1 for stem in stems}


def test_sequence_blocks_keep_neighbours_together(make_policy) -> None:
    stems = [str(i) for i in range(1, 11)]
    grouping = build(stems, _hashes(stems), make_policy(), "p2_blocks_dhash")
    # block size 5 splits 1..10 into 1-4, 5-9 and 10
    assert sorted(len(group) for group in grouping.groups.values()) == [1, 4, 5]
    assert grouping.stem_to_group["1"] == grouping.stem_to_group["4"]
    assert grouping.stem_to_group["4"] != grouping.stem_to_group["5"]
    assert grouping.stem_to_group["5"] == grouping.stem_to_group["9"]
    assert grouping.stem_to_group["9"] != grouping.stem_to_group["10"]


def test_identical_hash_links_distant_stems(make_policy) -> None:
    stems = ["1", "2", "100", "200"]
    hashes = _hashes(stems)
    hashes["100"] = hashes["1"]  # same perceptual content, far apart in the index
    grouping = build(stems, hashes, make_policy(), "p1_dhash")
    assert grouping.stem_to_group["1"] == grouping.stem_to_group["100"]
    assert grouping.stem_to_group["1"] != grouping.stem_to_group["2"]


def test_p0_random_does_not_group_anything(make_policy) -> None:
    stems = [str(i) for i in range(1, 6)]
    grouping = build(stems, _hashes(stems), make_policy(), "p0_random")
    assert len(grouping.groups) == len(stems)


def test_oversized_group_fails_with_evidence(make_policy) -> None:
    policy = make_policy(leakage={"max_group_images": 3, "sequence_block_size": 25})
    stems = [str(i) for i in range(1, 11)]
    with pytest.raises(GroupingError) as excinfo:
        build(stems, _hashes(stems), policy, "p2_blocks_dhash")
    assert excinfo.value.info["largest_group"] == 10
    assert excinfo.value.info["sequence_block_size"] == 25
