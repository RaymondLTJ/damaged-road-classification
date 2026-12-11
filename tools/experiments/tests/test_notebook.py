"""Guards for the generated Colab notebook.

The notebook is generated, so it can silently drift from the configs it points
at. These tests fail if it does, and they catch a malformed notebook before it
reaches a browser.
"""

from __future__ import annotations

import json
import re

from tools.experiments import build_notebook, common


def _notebook() -> dict:
    return json.loads((common.REPO_ROOT / "RoadWatch_Experiments.ipynb")
                      .read_text(encoding="utf-8"))


def test_notebook_is_in_sync_with_its_generator() -> None:
    on_disk = json.loads((common.REPO_ROOT / "RoadWatch_Experiments.ipynb")
                         .read_text(encoding="utf-8"))
    assert on_disk["cells"] == build_notebook.CELLS, (
        "RoadWatch_Experiments.ipynb is stale; run tools/experiments/build_notebook.py"
    )


def test_notebook_is_valid_json_with_code_cells() -> None:
    notebook = _notebook()
    assert notebook["nbformat"] == 4
    kinds = [cell["cell_type"] for cell in notebook["cells"]]
    assert kinds[0] == "markdown"
    assert kinds.count("code") >= 8


def test_every_referenced_experiment_has_a_config() -> None:
    source = "".join(
        line for cell in _notebook()["cells"] if cell["cell_type"] == "code"
        for line in cell["source"]
    )
    match = re.search(r"^EXPERIMENTS = \[(.*?)\]", source, re.MULTILINE)
    assert match, "the notebook must declare EXPERIMENTS"
    ids = re.findall(r"\"([A-Z]\d+)\"", match.group(1))
    assert ids
    for experiment in ids:
        configs = list((common.REPO_ROOT / "experiments" / "configs").glob(f"{experiment}_*.yaml"))
        assert len(configs) == 1, f"{experiment} has {len(configs)} configs"


def test_dataset_checksum_is_a_full_sha256() -> None:
    source = "".join(
        line for cell in _notebook()["cells"] if cell["cell_type"] == "code"
        for line in cell["source"]
    )
    match = re.search(r"^EXPECTED_SHA256 = \"([0-9a-f]+)\"", source, re.MULTILINE)
    assert match, "the notebook must pin the dataset checksum"
    assert len(match.group(1)) == 64
