"""Stage 3 - build leakage groups.

An image may not appear in two splits if a near-identical or same-sequence
image appears in the other one. Because neither RDDC2024-ID nor the raw
filenames carry a video identifier, the grouping is *explicitly modelled*:

* ``use_dhash``     - perceptual links (Hamming distance <= threshold)
* ``use_sequences`` - numeric stem blocks (an assumption, documented as such)

Both are unioned, so a group is the transitive closure of all evidence. A group
larger than ``max_group_images`` means the assumption has collapsed (e.g. one
chain swallowing the dataset); the stage fails rather than splitting it.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .imaging import dhash_matrix
from .policy import Policy


class GroupingError(RuntimeError):
    """The grouping produced a group too large to split safely.

    ``info`` carries the evidence that made the assumption collapse, so the CLI
    can persist it next to the failure instead of just a message.
    """

    def __init__(self, message: str, info: dict | None = None) -> None:
        super().__init__(message)
        self.info = info or {}


@dataclasses.dataclass(frozen=True)
class GroupingResult:
    protocol: str
    options: dict[str, bool]
    stem_to_group: dict[str, str]
    groups: dict[str, tuple[str, ...]]

    def stats(self) -> dict:
        sizes = sorted((len(v) for v in self.groups.values()), reverse=True)
        total = sum(sizes)
        return {
            "protocol": self.protocol,
            "options": self.options,
            "groups": len(self.groups),
            "images": total,
            "largest_group": sizes[0] if sizes else 0,
            "mean_group_size": round(total / len(sizes), 3) if sizes else 0.0,
            "multi_image_groups": sum(1 for s in sizes if s > 1),
        }


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # deterministic root choice keeps the output stable across runs
            if ra <= rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def build(
    stems: list[str],
    dhash_by_stem: dict[str, int],
    policy: Policy,
    protocol: str | None = None,
) -> GroupingResult:
    name, options = policy.protocol(protocol)
    uf = _UnionFind()
    for stem in stems:
        uf.find(stem)

    if options["use_sequences"]:
        block = policy.leakage.sequence_block_size
        buckets: dict[str, list[str]] = {}
        for stem in stems:
            try:
                key = f"seq:{int(stem) // block}"
            except ValueError:
                key = f"stem:{stem}"
            buckets.setdefault(key, []).append(stem)
        for members in buckets.values():
            first = members[0]
            for other in members[1:]:
                uf.union(first, other)

    if options["use_dhash"]:
        hashed = [s for s in stems if dhash_by_stem.get(s)]
        if len(hashed) > 1:
            matrix = dhash_matrix(hashed, dhash_by_stem)
            threshold = policy.leakage.dhash_distance
            near = np.triu(matrix <= threshold, k=1)
            pairs = [(int(i), int(j)) for i, j in np.argwhere(near)]
            for i, j in pairs:
                uf.union(hashed[i], hashed[j])
            dhash_evidence = {
                "dhash_pairs": len(pairs),
                "dhash_distance": threshold,
            }
            if options["use_sequences"]:
                block = policy.leakage.sequence_block_size
                distances = []
                same_block = 0
                for i, j in pairs:
                    a, b = hashed[i], hashed[j]
                    try:
                        same_block += int(int(a) // block == int(b) // block)
                        distances.append(abs(int(a) - int(b)))
                    except ValueError:
                        pass
                distances.sort()
                dhash_evidence.update(
                    {
                        "pairs_sharing_a_sequence_block": same_block,
                        "pairs_within_25_stems": sum(1 for d in distances if d <= 25),
                        "median_index_distance": distances[len(distances) // 2] if distances else None,
                    }
                )
        else:
            dhash_evidence = {"dhash_pairs": 0}
    else:
        dhash_evidence = {}

    grouped: dict[str, list[str]] = {}
    for stem in stems:
        grouped.setdefault(uf.find(stem), []).append(stem)

    groups: dict[str, tuple[str, ...]] = {}
    for members in grouped.values():
        members.sort()
        groups[min(members)] = tuple(members)

    largest = max((len(v) for v in groups.values()), default=0)
    if largest > policy.leakage.max_group_images:
        worst = max(groups.values(), key=len)
        info = dict(dhash_evidence)
        info.update(
            {
                "protocol": name,
                "options": options,
                "images": len(stems),
                "largest_group": largest,
                "sequence_block_size": policy.leakage.sequence_block_size,
            }
        )
        raise GroupingError(
            f"protocol {name!r} produced a group of {largest} images "
            f"(limit {policy.leakage.max_group_images}), e.g. stems "
            f"{worst[:3]}..{worst[-3:]}. Refusing to split a leakage group; "
            "review the grouping thresholds instead.",
            info,
        )

    stem_to_group: dict[str, str] = {}
    for group_id, members in groups.items():
        for stem in members:
            stem_to_group[stem] = group_id

    return GroupingResult(
        protocol=name,
        options=options,
        stem_to_group=stem_to_group,
        groups=groups,
    )
