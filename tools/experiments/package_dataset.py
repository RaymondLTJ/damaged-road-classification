"""Package a built dataset into one archive for transfer to the training runtime.

The built dataset is git-ignored, so the runtime has to receive it another way.
A single archive is easier to move than eleven thousand files, and a checksum
makes it possible to prove the copy on the other machine is the same data.

Archive members are stored, not deflated: the payload is JPEG, which does not
compress, and skipping the attempt saves several minutes for no size benefit.
"""

from __future__ import annotations

import hashlib
import pathlib
import zipfile

from . import common

SPLITS = ("train", "val", "test")


def _count(path: pathlib.Path, extensions: tuple[str, ...] | None = None) -> int:
    if not path.is_dir():
        return 0
    if extensions is None:
        return sum(1 for entry in path.iterdir() if entry.is_file())
    return sum(1 for entry in path.iterdir()
               if entry.is_file() and entry.suffix.lower() in extensions)


def build(dataset_dir: pathlib.Path, out_zip: pathlib.Path) -> dict:
    dataset_dir = pathlib.Path(dataset_dir).resolve()
    manifest_path = dataset_dir / "manifest.json"
    dataset_yaml = dataset_dir / "dataset.yaml"
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"{dataset_yaml} not found; is this a built dataset?")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} not found; rebuild the dataset first")

    counts = {
        "images": {split: _count(dataset_dir / "images" / split, common.IMAGE_EXTENSIONS)
                   for split in SPLITS},
        "labels": {split: _count(dataset_dir / "labels" / split) for split in SPLITS},
    }

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED,
                         allowZip64=True) as archive:
        for name in ("dataset.yaml", "manifest.json"):
            archive.write(dataset_dir / name, arcname=name)
        for split in SPLITS:
            for kind in ("images", "labels"):
                folder = dataset_dir / kind / split
                if not folder.is_dir():
                    continue
                for file in sorted(folder.iterdir()):
                    if not file.is_file():
                        continue
                    if kind == "images" and file.suffix.lower() not in common.IMAGE_EXTENSIONS:
                        continue  # e.g. the .npy cache files `cache: disk` writes
                    archive.write(file, arcname=f"{kind}/{split}/{file.name}")
        # Hash the archive after closing, in one pass, to keep memory flat.
    with out_zip.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return {
        "archive": str(out_zip),
        "bytes": out_zip.stat().st_size,
        "sha256": digest.hexdigest(),
        "counts": counts,
        "source": str(dataset_dir),
    }


def remap(dataset_dir: pathlib.Path) -> pathlib.Path:
    """Rewrite ``path:`` in dataset.yaml to the absolute local dataset directory.

    Ultralytics resolves a relative ``path`` against its own global datasets
    directory rather than the YAML's parent, so after moving the dataset to
    another machine the absolute path has to be refreshed deliberately.
    """
    dataset_dir = pathlib.Path(dataset_dir).resolve()
    yaml_path = dataset_dir / "dataset.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"{yaml_path} not found")
    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    replaced = False
    for index, line in enumerate(lines):
        if line.startswith("path:"):
            lines[index] = f"path: {dataset_dir.as_posix()}"
            replaced = True
    if not replaced:
        lines.insert(1, f"path: {dataset_dir.as_posix()}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path
