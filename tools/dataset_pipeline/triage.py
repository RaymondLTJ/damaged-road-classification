"""Stage 2 - decide what happens to every raw image.

Four outcomes, all recorded:

* ``keep``                       - only target-class boxes, kept as-is
* ``keep_excluded_redundant``    - excluded-class boxes are fully covered by a
                                   crack/pothole box, so dropping them leaves no
                                   visible damage unlabelled
* ``exclude_excluded_only``      - the image only contains excluded classes
                                   (e.g. RDDC2024-ID ``others``), so it is *not*
                                   turned into a negative sample
* ``exclude_missing_annotation`` - no annotation file; also never a negative

Images whose excluded boxes are only partially covered need a human decision.
They are written to a review CSV together with annotated contact sheets and are
excluded until the review file says otherwise.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import pathlib

from PIL import Image, ImageDraw, ImageFont

from .audit import Record
from .imaging import Box, covered_area, iou
from .policy import REPO_ROOT, Policy, SourcePolicy


@dataclasses.dataclass
class Decision:
    stem: str
    decision: str            # keep | exclude
    reason: str
    boxes: list[Box]         # boxes to keep (target classes only)
    n_mapped: int
    n_excluded: int
    min_iou: float
    min_coverage: float
    review: str = "not_needed"   # not_needed | pending | reviewed


@dataclasses.dataclass
class TriageResult:
    source: str
    decisions: dict[str, Decision]

    @property
    def keep(self) -> dict[str, Decision]:
        return {k: v for k, v in self.decisions.items() if v.decision == "keep"}

    def stats(self) -> dict:
        reasons: dict[str, int] = {}
        for decision in self.decisions.values():
            reasons[decision.reason] = reasons.get(decision.reason, 0) + 1
        return {
            "kept": len(self.keep),
            "excluded": len(self.decisions) - len(self.keep),
            "reasons": dict(sorted(reasons.items())),
            "review_pending": sum(
                1 for d in self.decisions.values() if d.review == "pending"
            ),
            "review_reviewed": sum(
                1 for d in self.decisions.values() if d.review == "reviewed"
            ),
        }


def _read_review(path: pathlib.Path | None) -> dict[str, str]:
    if not path:
        return {}
    rows: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            stem = (row.get("stem") or "").strip()
            verdict = (row.get("decision") or "").strip().lower()
            if not stem:
                continue
            if verdict not in {"keep", "exclude"}:
                raise ValueError(f"{path}: row {stem!r} has decision {verdict!r}")
            rows[stem] = verdict
    return rows


def classify(
    records: dict[str, Record],
    policy: Policy,
    source: SourcePolicy,
    review: dict[str, str] | None = None,
) -> TriageResult:
    review = review or {}
    decisions: dict[str, Decision] = {}

    for stem, record in sorted(records.items()):
        if record.unreadable:
            decisions[stem] = Decision(stem, "exclude", "unreadable_image", [], 0, 0, 0.0, 0.0)
            continue
        if record.label_path is None:
            decisions[stem] = Decision(
                stem, "exclude", "missing_annotation", [], 0, 0, 0.0, 0.0
            )
            continue
        if not record.boxes:
            decisions[stem] = Decision(
                stem, "exclude", "empty_annotation", [], 0, 0, 0.0, 0.0
            )
            continue

        mapped = [b for b in record.boxes if b.class_name in source.class_map]
        excluded = [b for b in record.boxes if b.class_name in source.excluded_classes]

        if not excluded:
            decisions[stem] = Decision(
                stem, "keep", "kept", list(mapped), len(mapped), 0, 0.0, 0.0
            )
            continue
        if not mapped:
            decisions[stem] = Decision(
                stem, "exclude", "exclude_excluded_class_only", [], 0, len(excluded), 0.0, 0.0
            )
            continue

        best_ious: list[float] = []
        coverages: list[float] = []
        for box in excluded:
            best_ious.append(max(iou(box, other) for other in mapped))
            coverages.append(covered_area(box, tuple(mapped)))
        min_iou = min(best_ious)
        min_cov = min(coverages)

        redundant = all(
            iou_value >= source.mixed_policy.coverage_iou_min
            or cov >= source.mixed_policy.coverage_area_min
            for iou_value, cov in zip(best_ious, coverages)
        )

        verdict = review.get(stem)
        if verdict == "keep":
            decisions[stem] = Decision(
                stem, "keep", "kept_by_review", list(mapped), len(mapped), len(excluded),
                min_iou, min_cov, review="reviewed",
            )
        elif verdict == "exclude":
            decisions[stem] = Decision(
                stem, "exclude", "excluded_by_review", [], len(mapped), len(excluded),
                min_iou, min_cov, review="reviewed",
            )
        elif redundant:
            decisions[stem] = Decision(
                stem, "keep", "keep_excluded_box_redundant", list(mapped), len(mapped),
                len(excluded), min_iou, min_cov,
            )
        elif not any(value > 0.0 for value in best_ious):
            # The excluded box shares no pixels with any retained box, so dropping
            # it would leave visible damage unlabelled. No review can change that.
            decisions[stem] = Decision(
                stem, "exclude", "exclude_excluded_box_disjoint", [], len(mapped),
                len(excluded), min_iou, min_cov,
            )
        else:
            decisions[stem] = Decision(
                stem, "exclude", "exclude_excluded_box_pending_review", [], len(mapped),
                len(excluded), min_iou, min_cov, review="pending",
            )

    return TriageResult(source=source.key, decisions=decisions)


# -- artifacts -------------------------------------------------------------

def write_csv(result: TriageResult, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "stem", "decision", "reason", "review", "n_mapped", "n_excluded",
                "min_iou_with_mapped", "min_covered_area",
            ]
        )
        for decision in sorted(result.decisions.values(), key=lambda d: d.stem):
            if decision.n_excluded == 0:
                continue
            writer.writerow(
                [
                    decision.stem,
                    decision.decision,
                    decision.reason,
                    decision.review,
                    decision.n_mapped,
                    decision.n_excluded,
                    f"{decision.min_iou:.4f}",
                    f"{decision.min_coverage:.4f}",
                ]
            )


def write_review_template(result: TriageResult, path: pathlib.Path) -> None:
    """Pre-filled review file: change `decision` to keep|exclude for each row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stem", "decision", "note"])
        for decision in sorted(result.decisions.values(), key=lambda d: d.stem):
            if decision.review != "pending":
                continue
            writer.writerow([decision.stem, "exclude", "only `others` box not covered by a retained box"])


_COLOURS = {
    "crack": (0, 200, 0),
    "pothole": (0, 120, 255),
}


def write_contact_sheets(
    result: TriageResult,
    records: dict[str, Record],
    out_dir: pathlib.Path,
    *,
    per_sheet: int = 12,
    thumb: int = 320,
) -> list[pathlib.Path]:
    """Annotated grids of the images that need a human decision."""
    pending = [d for d in result.decisions.values() if d.review == "pending"]
    pending.sort(key=lambda d: d.stem)
    if not pending:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = 4
    rows = (per_sheet + columns - 1) // columns
    padding = 18
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:  # older Pillow
        font = ImageFont.load_default()

    written: list[pathlib.Path] = []
    for index in range(0, len(pending), per_sheet):
        chunk = pending[index : index + per_sheet]
        sheet = Image.new("RGB", (columns * thumb, rows * (thumb + padding)), "white")
        draw = ImageDraw.Draw(sheet)
        for slot, decision in enumerate(chunk):
            record = records[decision.stem]
            col, row = slot % columns, slot // columns
            x0, y0 = col * thumb, row * (thumb + padding)
            try:
                with Image.open(REPO_ROOT / record.image_path) as image:
                    picture = image.convert("RGB")
                    picture.thumbnail((thumb, thumb))
            except Exception:
                draw.text((x0 + 6, y0 + 6), f"{decision.stem} (unreadable)", fill="red", font=font)
                continue
            sheet.paste(picture, (x0, y0))
            scale_x = picture.width
            scale_y = picture.height
            for box in record.boxes:
                colour = _COLOURS.get(box.class_name, (255, 0, 0))
                draw.rectangle(
                    [
                        (x0 + box.x1 * scale_x, y0 + box.y1 * scale_y),
                        (x0 + box.x2 * scale_x, y0 + box.y2 * scale_y),
                    ],
                    outline=colour,
                    width=3,
                )
            caption = f"{decision.stem}  others={decision.n_excluded} iou={decision.min_iou:.2f}"
            draw.text((x0 + 4, y0 + thumb - 16), caption, fill="black", font=font)
        path = out_dir / f"pending_{index // per_sheet:03d}.png"
        sheet.save(path)
        written.append(path)
    return written


def save(result: TriageResult, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": result.source,
        "stats": result.stats(),
        "decisions": {
            d.stem: {
                "decision": d.decision,
                "reason": d.reason,
                "review": d.review,
                "n_mapped": d.n_mapped,
                "n_excluded": d.n_excluded,
                "min_iou": d.min_iou,
                "min_coverage": d.min_coverage,
            }
            for d in result.decisions.values()
        },
    }
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
