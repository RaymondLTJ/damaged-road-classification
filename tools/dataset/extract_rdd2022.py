#!/usr/bin/env python3
"""Extract RDD2022 train/ images and Pascal VOC XMLs from the figshare archive.

The outer archive (``RDD2022_released_through_CRDDC2022.zip``) holds one nested
ZIP per country, and those nested archives store paths *without* the outer
``RDD2022/`` prefix, e.g. ``Czech/train/images/Czech_000003.jpg``.

Each nested archive is written to a temporary file, filtered, and deleted, so
peak extra disk usage is the largest single country (~9.9 GB for Norway)
instead of the whole 13.26 GB archive. The unlabelled ``test/`` images are
skipped on purpose: they have no XML annotations and cannot be used for
supervised training or evaluation.

Standard library only, so the same script runs on Windows and on a Linux
runtime such as Google Colab (see ``tools/train/README.md``).

Usage:
    python tools/dataset/extract_rdd2022.py \
        --archive datasets/rdd2022/RDD2022_released_through_CRDDC2022.zip \
        --dest datasets/rdd2022/RDD2022
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

# Nested country archives have no RDD2022/ prefix. Only train/ images and their
# VOC XMLs are wanted; test/ images have no annotations and are skipped.
TRAIN_ENTRY_RE = re.compile(r"^[^/]+/train/(images|annotations/xmls)/[^/]+$")

# 4 MB copies keep memory flat while still streaming at disk speed.
COPY_CHUNK = 4 * 1024 * 1024


def normalise(name: str) -> str:
    """Zip entries may use backslashes when the archive was made on Windows."""
    return name.replace("\\", "/")


def is_safe_relative_path(name: str) -> bool:
    """True when *name* cannot escape the destination directory.

    The regex already rejects most tricks; this is the explicit guard required
    before joining anything onto the destination directory: no absolute path,
    no drive letter or alternate data stream, and no empty/``.``/``..`` segment.
    """
    if not name or name.startswith("/") or ":" in name:
        return False
    return not any(part in ("", ".", "..") for part in name.split("/"))


def train_entries(archive: zipfile.ZipFile) -> list[tuple[zipfile.ZipInfo, str]]:
    """Wanted entries as ``(zip entry, safe relative path)`` pairs."""
    wanted = []
    for info in archive.infolist():
        if info.is_dir():
            continue
        name = normalise(info.filename)
        if TRAIN_ENTRY_RE.match(name) and is_safe_relative_path(name):
            wanted.append((info, name))
    return wanted


def _write_entry(inner: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with inner.open(info) as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst, COPY_CHUNK)


def extract_archive(
    archive_path: Path, dest: Path, skip_existing: bool = False
) -> dict[str, dict[str, int]]:
    """Unpack train/ files from every nested country archive.

    Returns ``{country_zip: {"found": n, "written": n, "existing": n}}`` so the
    caller can report honest counts instead of assuming success.
    """
    dest.mkdir(parents=True, exist_ok=True)
    per_country: dict[str, dict[str, int]] = {}

    with zipfile.ZipFile(archive_path) as outer:
        nested = [
            info
            for info in outer.infolist()
            if not info.is_dir() and normalise(info.filename).lower().endswith(".zip")
        ]
        if not nested:
            raise SystemExit(f"No nested country archives found in {archive_path}")

        print(f"{len(nested)} nested country archives in {archive_path.name}", flush=True)
        for info in nested:
            label = Path(normalise(info.filename)).name
            handle, tmp_name = tempfile.mkstemp(suffix=".zip", prefix="rdd2022-country-")
            os.close(handle)
            tmp_path = Path(tmp_name)
            try:
                # Too big to hold in Norway's case (9.9 GB), so stream to disk.
                with outer.open(info) as src, open(tmp_path, "wb") as dst:
                    shutil.copyfileobj(src, dst, COPY_CHUNK)

                counts = {"found": 0, "written": 0, "existing": 0}
                with zipfile.ZipFile(tmp_path) as inner:
                    entries = train_entries(inner)
                    counts["found"] = len(entries)
                    for zip_info, name in entries:
                        target = dest / name
                        if skip_existing and target.exists():
                            counts["existing"] += 1
                            continue
                        _write_entry(inner, zip_info, target)
                        counts["written"] += 1
                        if counts["written"] % 5000 == 0:
                            print(f"  {label}: {counts['written']}/{counts['found']}", flush=True)

                per_country[label] = counts
                print(
                    f"{label}: {counts['written']} written, "
                    f"{counts['existing']} already present (found {counts['found']})",
                    flush=True,
                )
            finally:
                tmp_path.unlink(missing_ok=True)

    return per_country


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Extract RDD2022 train/ images + VOC XMLs from the figshare archive.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=repo_root / "datasets/rdd2022/RDD2022_released_through_CRDDC2022.zip",
        help="Outer figshare archive",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=repo_root / "datasets/rdd2022/RDD2022",
        help="Destination root; files land in <dest>/<Country>/train/...",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Leave files already on disk untouched (resume an interrupted run)",
    )
    args = parser.parse_args(argv)

    if not args.archive.is_file():
        raise SystemExit(f"Archive not found: {args.archive}")

    per_country = extract_archive(args.archive, args.dest, args.skip_existing)
    written = sum(c["written"] for c in per_country.values())
    found = sum(c["found"] for c in per_country.values())
    existing = sum(c["existing"] for c in per_country.values())
    print(f"Extracted {written} files ({existing} already present, {found} matched) into {args.dest}")
    if written == 0 and found == 0:
        raise SystemExit("No train/ entries matched - archive layout unexpected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
