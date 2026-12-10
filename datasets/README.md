# datasets/

Working directory for raw road-damage archives and everything derived from
them. Nothing here is committed: `.gitignore` ignores every child except this
README, because raw data and generated datasets must never enter Git.

## Layout

```text
datasets/
  README.md                                  (committed)
  rddc-id2024/
    Road Data Driven Challenge 2024.zip      original archive, untouched
    raw/                                     extracted archive, never modified
      RDDC 2024_image/
      RDDC 2024_label/                       includes classes.txt
    derived/                                 generated, git-ignored
      audit/rddc2024id.json                  per-image index (size, sha256, dHash, boxes)
      triage/rddc2024id_others.csv           decision for every image with an excluded class
      triage/rddc2024id_review_template.csv  editable file for pending-review images
      triage/sheets/rddc2024id/              annotated contact sheets for that review
      splits/rddc2024id-<protocol>.json      per-protocol statistics
      verify/rddc2024id-<protocol>.json      independent verification result
    yolo-rddc2024id/                         built dataset (images are hard links)
      dataset.yaml
      manifest.json
      images/{train,val,test}/               .jpg / .png
      labels/{train,val,test}/               .txt
```

The pipeline reads `raw/` and never writes to it. The built dataset hard-links
the original images, so it does not consume a second copy of the bytes. Deleting
the built tree does not touch the raw files.

## Pipeline

Every rule is in [`configs/dataset_policy.yaml`](../configs/dataset_policy.yaml):
target classes, the per-source class mapping, excluded classes, split ratios,
leakage grouping, and output paths. The Python modules under
[`tools/dataset_pipeline/`](../tools/dataset_pipeline) contain no dataset-specific
values, so a new source is added as another `sources:` block plus a `class_map`.

Run from the repository root with the backend virtualenv:

```powershell
backend\.venv\Scripts\python.exe -m tools.dataset_pipeline.cli all
```

Individual stages: `audit`, `triage`, `split`, `build`, `verify`, `report`.
`all` runs them in order for every configured protocol, builds the default one,
verifies it, and regenerates `docs/DATASET_RDDC2024ID.md`.

What is committed from a run:

- `splits/<source>/<protocol>/{train,val,test}.txt` and `meta.json` - the
  reproducible split lists (seed, protocol, policy fingerprint, dataset
  fingerprint, per-split statistics).
- `docs/DATASET_RDDC2024ID.md` - the generated report.

What is **not** committed, and must not be: the archive, `raw/`, `derived/`,
the built dataset, model weights, or any media.

## Class contract

The application stores inference results in a table constrained to
`class_label IN ('crack', 'pothole')`
(`backend/app/models/__init__.py`). Any dataset used to train a model for this
app must therefore end up as exactly two classes, in this order:

| YOLO id | Class |
|---|---|
| `0` | `crack` |
| `1` | `pothole` |

Anything else must be remapped or excluded deliberately, with the decision
recorded in the policy file and in the generated report - never silently
relabelled.

## Adding a dataset

1. Confirm the license permits training and derived artifacts.
2. Put the archive here and extract it to a sibling directory (leave the
   archive untouched).
3. Add a `sources:` block to `configs/dataset_policy.yaml`: paths, extensions,
   `classes_file`, `class_map`, `excluded_classes`, and how unlabeled and
   duplicate images are treated.
4. Run `audit` first and read the summary before triaging. If the source ships a
   class that is neither mapped nor excluded, the audit fails on purpose.
5. Do not treat unlabeled images as background, and do not invent a class
   mapping for a class the model cannot learn.

Training itself is out of scope for this directory and for the application
code; the backend only runs inference.
