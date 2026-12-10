"""Stage 1 - audit the raw dataset without modifying it.

Reads every configured image and annotation once and records what is actually
there: decodability, annotation validity, class histogram, duplicate stems and
byte-identical images. The output is both a machine-readable index (reused by
later stages) and a summary used by the generated documentation.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections import Counter, defaultdict

from . import imaging
from .imaging import Box, UnreadableImage
from .policy import REPO_ROOT, Policy, SourcePolicy


class AuditError(RuntimeError):
    """The raw data cannot be audited safely (e.g. ambiguous class names)."""


@dataclasses.dataclass
class Record:
    stem: str
    image_path: str          # relative to the repository root
    label_path: str | None
    suffix: str
    width: int
    height: int
    sha256: str
    dhash: int
    boxes: list[Box]
    malformed_lines: int
    invalid_boxes: int
    unreadable: bool
    clamped_boxes: int = 0

    @property
    def class_presence(self) -> set[str]:
        return {box.class_name for box in self.boxes}


@dataclasses.dataclass
class AuditResult:
    source: str
    records: dict[str, Record]
    summary: dict


def _rel(path: pathlib.Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def read_class_names(source: SourcePolicy) -> dict[int, str]:
    if not source.classes_file:
        raise AuditError(
            f"source {source.key!r} has no classes_file; label class ids need an ordered name list"
        )
    path = source.raw_dir / source.classes_file
    if not path.is_file():
        raise AuditError(f"classes file not found: {path}")
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise AuditError(f"classes file is empty: {path}")
    return dict(enumerate(names))


def _collect(files: list[pathlib.Path], suffix_filter: tuple[str, ...] | None) -> dict[str, pathlib.Path]:
    found: dict[str, pathlib.Path] = {}
    for path in files:
        if not path.is_file():
            continue
        if suffix_filter is not None and path.suffix.lower() not in suffix_filter:
            continue
        if path.stem in found:
            raise AuditError(
                f"duplicate file stem {path.stem!r}: {found[path.stem]} and {path}"
            )
        found[path.stem] = path
    return found


def scan(source: SourcePolicy) -> AuditResult:
    class_names = read_class_names(source)

    image_files: list[pathlib.Path] = []
    for pattern in source.image_dirs:
        image_files.extend(sorted(source.raw_dir.glob(pattern)))
        # a pattern may point at a directory rather than a glob
        if (source.raw_dir / pattern).is_dir():
            image_files.extend(sorted((source.raw_dir / pattern).rglob("*")))

    label_files: list[pathlib.Path] = []
    for pattern in source.label_dirs:
        label_files.extend(sorted(source.raw_dir.glob(pattern)))
        if (source.raw_dir / pattern).is_dir():
            label_files.extend(sorted((source.raw_dir / pattern).rglob("*.txt")))

    classes_path = source.raw_dir / source.classes_file if source.classes_file else None
    images = _collect(image_files, source.image_extensions)
    labels = _collect(
        [p for p in label_files if classes_path is None or p.resolve() != classes_path.resolve()],
        (".txt",),
    )

    known = set(class_names.values())
    handled = set(source.class_map) | set(source.excluded_classes)
    unhandled = sorted(known - handled)
    if unhandled:
        raise AuditError(
            f"source {source.key!r} ships classes {unhandled} that are neither mapped nor "
            "explicitly excluded; decide on them in configs/dataset_policy.yaml"
        )

    records: dict[str, Record] = {}
    for stem, path in sorted(images.items()):
        label_path = labels.get(stem)
        malformed = invalid = clamped = 0
        boxes: list[Box] = []
        if label_path is not None:
            annotation = imaging.parse_annotation(label_path, class_names)
            boxes = list(annotation.boxes)
            malformed = annotation.malformed_lines
            invalid = annotation.invalid_boxes
            clamped = annotation.clamped_boxes
        try:
            info = imaging.image_info(path)
        except UnreadableImage:
            records[stem] = Record(
                stem=stem, image_path=_rel(path), label_path=_rel(label_path) if label_path else None,
                suffix=path.suffix.lower(), width=0, height=0, sha256="", dhash=0,
                boxes=[], malformed_lines=malformed, invalid_boxes=invalid, unreadable=True,
                clamped_boxes=clamped,
            )
            continue
        records[stem] = Record(
            stem=stem,
            image_path=_rel(path),
            label_path=_rel(label_path) if label_path else None,
            suffix=path.suffix.lower(),
            width=info.width,
            height=info.height,
            sha256=info.sha256,
            dhash=info.dhash,
            boxes=boxes,
            malformed_lines=malformed,
            invalid_boxes=invalid,
            unreadable=False,
            clamped_boxes=clamped,
        )

    summary = _summarise(records, class_names, set(labels), source)
    return AuditResult(source=source.key, records=records, summary=summary)


def _summarise(
    records: dict[str, Record],
    class_names: dict[int, str],
    label_stems: set[str],
    source: SourcePolicy,
) -> dict:
    boxes_by_class: Counter[str] = Counter()
    images_by_class: Counter[str] = Counter()
    only_class: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    by_sha: defaultdict[str, list[str]] = defaultdict(list)

    missing_annotation = empty_annotation = unreadable = 0
    malformed = invalid = clamped = 0

    for record in records.values():
        if record.unreadable:
            unreadable += 1
            continue
        sizes[f"{record.width}x{record.height}"] += 1
        if record.label_path is None:
            missing_annotation += 1
        elif not record.boxes:
            empty_annotation += 1
        malformed += record.malformed_lines
        invalid += record.invalid_boxes
        clamped += record.clamped_boxes
        present = record.class_presence
        for name in present:
            images_by_class[name] += 1
        if len(present) == 1:
            only_class[next(iter(present))] += 1
        for box in record.boxes:
            boxes_by_class[box.class_name] += 1
        if record.sha256:
            by_sha[record.sha256].append(record.stem)

    duplicate_groups = {sha: stems for sha, stems in by_sha.items() if len(stems) > 1}
    duplicate_images = sum(len(stems) - 1 for stems in duplicate_groups.values())

    ordered_classes = [class_names[i] for i in sorted(class_names)]
    return {
        "source": source.key,
        "label": source.label,
        "raw_dir": _rel(source.raw_dir),
        "class_names": ordered_classes,
        "counts": {
            "images": len(records),
            "annotation_files": len(label_stems),
            "images_with_annotation": sum(1 for r in records.values() if r.label_path),
            "images_missing_annotation": missing_annotation,
            "empty_annotation_files": empty_annotation,
            "orphan_annotation_files": sorted(label_stems - set(records)),
            "unreadable_images": unreadable,
            "malformed_lines": malformed,
            "invalid_boxes": invalid,
            "clamped_border_boxes": clamped,
        },
        "classes": {
            name: {
                "boxes": boxes_by_class.get(name, 0),
                "images": images_by_class.get(name, 0),
                "images_only_this_class": only_class.get(name, 0),
            }
            for name in ordered_classes
        },
        "image_sizes": dict(sizes.most_common()),
        "duplicates": {
            "identical_image_groups": len(duplicate_groups),
            "redundant_identical_images": duplicate_images,
            "example_groups": list(duplicate_groups.values())[:5],
        },
    }


# -- persistence -----------------------------------------------------------

def _record_to_json(record: Record) -> dict:
    return {
        "image": record.image_path,
        "label": record.label_path,
        "suffix": record.suffix,
        "width": record.width,
        "height": record.height,
        "sha256": record.sha256,
        "dhash": format(record.dhash, "016x"),
        "unreadable": record.unreadable,
        "malformed_lines": record.malformed_lines,
        "invalid_boxes": record.invalid_boxes,
        "clamped_boxes": record.clamped_boxes,
        "boxes": [
            [b.class_name, b.class_id, b.x1, b.y1, b.x2, b.y2] for b in record.boxes
        ],
    }


def save(result: AuditResult, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": result.summary,
        "images": {stem: _record_to_json(rec) for stem, rec in sorted(result.records.items())},
    }
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def load(path: pathlib.Path) -> tuple[dict, dict[str, Record]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records: dict[str, Record] = {}
    for stem, node in data["images"].items():
        boxes = [
            Box(class_name=b[0], class_id=b[1], x1=b[2], y1=b[3], x2=b[4], y2=b[5])
            for b in node["boxes"]
        ]
        records[stem] = Record(
            stem=stem,
            image_path=node["image"],
            label_path=node["label"],
            suffix=node["suffix"],
            width=node["width"],
            height=node["height"],
            sha256=node["sha256"],
            dhash=int(node["dhash"], 16),
            boxes=boxes,
            malformed_lines=node["malformed_lines"],
            invalid_boxes=node["invalid_boxes"],
            unreadable=node["unreadable"],
            clamped_boxes=node.get("clamped_boxes", 0),
        )
    return data["summary"], records
