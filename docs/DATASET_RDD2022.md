# Dataset Card — RDD2022 (baseline training data)

Status: verified 2026-12-01. This card exists because `docs/TEST_PLAN.md §3`
requires recording the test-set source and license, and `AGENTS.md` forbids
inventing dataset contents — every number below is either published by the
dataset authors or counted by a script in this repository.

## 1. Source

| Field | Value |
|---|---|
| Dataset | RDD2022 — *The multi-national Road Damage Dataset released through CRDDC'2022* |
| Released through | Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022), an IEEE BigData Cup |
| DOI (figshare) | `10.6084/m9.figshare.21431547.v1` |
| Archive | `RDD2022_released_through_CRDDC2022.zip` — 13,264,172,619 bytes |
| MD5 | `b62bd51d2ffcfaa76c60f234f0cc2bb3` |
| Official repo | `github.com/sekilab/RoadDamageDetector` |
| Data article | Arya et al., *RDD2022: A multi-national image dataset for automatic road damage detection*, Geoscience Data Journal 11(4):846–862, 2024 |

**Access note:** the `bigdatacup.s3.ap-northeast-1.amazonaws.com` links in the
official README returned **HTTP 403** for us on 2026-12-01, so the download came
from the figshare mirror, whose GET requests succeed (its HEAD requests are
blocked, which is why a plain `HEAD` probe looks like a failure).

## 2. License — two official statements that disagree

| Source | Statement |
|---|---|
| figshare record 21431547 | **CC BY 4.0** (`license` field in the figshare API) |
| Official GitHub README, `# License` | **CC BY-SA 4.0** — *"Images on this dataset are available under the Creative Commons Attribution-ShareAlike 4.0 International License"* |

We follow the **stricter** of the two (CC BY-SA 4.0) and still attribute:

- keep the citation below in any report, thesis, or model card that uses this
  data or a model trained on it;
- if we ever redistribute images or derived annotations publicly, the
  ShareAlike condition applies — **do not** publish them under a more
  permissive license.

The README also states a privacy treatment: *"when a person's face or a car
license plate are clearly reflected in the image, they are blurred out."*
RoadWatch does not add any personal-data feature: `AGENTS.md` forbids face
recognition, plate recognition, and person identification.

### Citation

```bibtex
@article{arya2024rdd2022,
  title   = {RDD2022: A multi-national image dataset for automatic road damage detection},
  author  = {Arya, Deeksha and Maeda, Hiroya and Ghosh, Sanjay Kumar and Toshniwal, Durga and Sekimoto, Yoshihide},
  journal = {Geoscience Data Journal},
  volume  = {11},
  number  = {4},
  pages   = {846--862},
  year    = {2024}
}
@dataset{arya2022rdd2022,
  title  = {RDD2022 - The multi-national Road Damage Dataset released through CRDDC'2022},
  author = {Arya, Deeksha and Maeda, Hiroya and Sekimoto, Yoshihide and others},
  year   = {2022},
  doi    = {10.6084/m9.figshare.21431547.v1}
}
```

## 3. Contents

- **47,420 images** in six country groups (published figure; it matches the
  file count we parsed from the authors' `File_List_CRDDC_RDD2022.txt`).
- **38,385 Pascal-VOC XML annotations** on the train split — this is *our*
  count of `*.xml` entries in the official file list, not a published number.
- Test split is **images only** (no labels), so it cannot be used for supervised
  evaluation; RoadWatch holds out a labelled `val` split instead.

Per-country breakdown, counted from the official `File_List`:

| Folder | images (train+test) | labelled XML |
|---|---|---|
| Japan | 13,133 | 10,506 |
| Norway | 10,201 | 8,161 |
| India | 9,665 | 7,706 |
| United_States | 6,005 | 4,805 |
| Czech | 3,538 | 2,829 |
| China_MotorBike | 2,477 | 1,977 |
| China_Drone | 2,401 | 2,401 |
| **Total** | **47,420** | **38,385** |

Labels come from the authors' `label_map.pbtxt`: `D00`, `D10`, `D20`, `D40`.

### Conversion output (measured, this machine)

Produced by `tools/dataset/rdd2022_to_yolo.py` with the defaults
(`--block-size 100 --val-blocks-every 5 --seed 20221029`, `China_Drone`
excluded). Counts come from the run's `manifest.json` — reproduce with
`python tools/dataset/report_manifest.py datasets/yolo-rdd2022/manifest.json`.

| Folder | labelled XML | images/train | images/val | kept boxes (crack / pothole) | excluded boxes |
|---|---|---|---|---|---|
| Japan | 10,506 | 8,357 | 2,149 | 16,469 (14,226 / 2,243) | 8,284 |
| Norway | 8,161 | 6,461 | 1,700 | 11,229 (10,768 / 461) | 0 |
| India | 7,706 | 6,143 | 1,563 | 6,831 (3,644 / 3,187) | 1,372 |
| United_States | 4,805 | 3,805 | 1,000 | 11,014 (10,879 / 135) | 0 |
| Czech | 2,829 | 2,199 | 630 | 1,745 (1,548 / 197) | 0 |
| China_MotorBike | 1,977 | 1,577 | 400 | 4,650 (4,415 / 235) | 277 |
| China_Drone | 2,401 | — excluded by default — | | | |
| **Total** | **35,984** | **28,542** | **7,442** | **51,938 (45,480 / 6,458)** | **9,933** |

- Split ratio is **79.3 % train / 20.7 % val** — as designed (~1 in 5 blocks).
- Every image is **hard-linked**, not copied, so the YOLO tree adds ~0 bytes.
- **9,933 of 61,871 annotated boxes (16.0 %) were excluded** — see §4.1.
  They are counted in the manifest, never silently dropped and never relabelled.
- One box was dropped as geometrically degenerate (`degenerate_box_dropped: 1`,
  Japan); no `missing_image` or `xml_parse_error` occurred.

## 4. Class mapping (RoadWatch)

RoadWatch is a **two-class** application: `crack` and `pothole`
(`docs/DATA_MODEL.md`, `docs/REQUIREMENTS.md FR-004`). The mapping is explicit
and is applied by `tools/dataset/rdd2022_to_yolo.py` — nothing is relabelled
silently, and any class outside this table is counted as
`skipped_unknown_class:<name>`:

| RDD class | Original meaning | RoadWatch class | YOLO id |
|---|---|---|---|
| `D00` | Longitudinal crack | `crack` | 0 |
| `D10` | Transverse crack | `crack` | 0 |
| `D20` | Alligator crack | `crack` | 0 |
| `D40` | Pothole | `pothole` | 1 |

Consequence to remember when reading metrics: three visually distinct
defect types collapse into one label, so "crack" precision/recall is a
combined figure, not a per-crack-type figure.

### 4.1 Boxes excluded (classes outside the official label map)

The RDD2022 XMLs contain **more object names than the authors' own
`label_map.pbtxt` defines** (that file lists exactly `D00`, `D10`, `D20`,
`D40`). RoadWatch follows the official map and excludes everything else,
counting each occurrence as `skipped_unknown_class:<name>` in `manifest.json`
and printing it in the run summary. Nothing is guessed into a class.

| Code | Meaning | Boxes | Where it appears |
|---|---|---|---|
| `D44` | white-line / lane-line blur (road marking) | 5,057 | Japan 3,995, India 1,062 |
| `D50` | manhole / utility-hole cover | 3,581 | Japan 3,553, India 28 |
| `D43` | crosswalk / intersection blur (road marking) | 793 | Japan 736, India 57 |
| `Repair` | repaired/patched area, not a crack or pothole | 277 | China_MotorBike |
| `D01` | longitudinal seam/spike crack | 179 | India |
| `D11` | transverse seam/spike crack | 45 | India |
| `D0w0` | listed in RDD2020's class list; no definition found in the sources we checked | 1 | India |
| **Total** | | **9,933** | |

Sources for the code meanings: the RDD2022 data descriptor
(Arya et al., *Geoscience Data Journal*, table of damage classes — `D43`
crosswalk blur, `D44` white-line blur) and the RDD2020 paper
(arXiv:2008.13101 §class definition — pavement deterioration
`D00/D01/D10/D11/D20/D40` vs road-marking deterioration `D43/D44`).
`D50` = manhole cover is reported consistently by several third-party papers
using RDD, but it is **not** in the official label map, so it is excluded
either way.

**Honest caveat:** of the 9,933 excluded boxes, only **224 (`D01` + `D11`, all
in India) are genuine pavement cracks** that the four-class map does not
cover. The remaining 9,709 are road markings, manhole covers, or repairs —
correctly outside a `crack`/`pothole` model. This is the one real label
trade-off in the conversion, and it follows the authors' own label map rather
than a RoadWatch choice.

## 5. Split policy

RDD2022 does not publish video/sequence IDs, but adjacent frames from a road
survey are near-duplicates. A random per-image split would put the same
pothole in train and val and inflate every metric.

The converter therefore groups **contiguous filename blocks**
(`--block-size`, default 100 frames) and assigns whole blocks to one split
(`--val-blocks-every`, default every 5th block → ~20% val), with a fixed seed.
The rule and seed are recorded in `manifest.json` so the split is reproducible.

## 6. Limitations (must be stated in any report)

1. **No Indonesian coverage.** All six vehicle-view countries are Japan,
   India, Czech Republic, Norway, United States, and China. Metrics from this
   dataset do **not** justify a claim about Indonesian roads — the same warning
   already appears in `docs/TEST_PLAN.md §3`.
2. **Domain gap:** RDD2022 is dashcam/phone/drone imagery; the app also runs on
   uploaded user media and a simulated RTSP stream. Camera height, angle,
   compression, and lighting all differ.
3. **Not a severity source.** Detection confidence is model certainty, not
   damage severity (`AGENTS.md`, `docs/DECISIONS.md ADR-006`).
4. **`China_Drone` is excluded by default** — an aerial viewpoint unlike the
   road-level views the app handles. Re-enable with `--skip-country`/`--countries`.
5. The **held-out evaluation** for the thesis should be locally collected
   Indonesian footage, not this dataset's `val` split. Until that exists, report
   only RDD2022-derived numbers and label them as such.

## 7. Reproduce

```bash
# 1. download (figshare; S3 links in the upstream README are dead)
curl -L -o datasets/rdd2022/RDD2022_released_through_CRDDC2022.zip \
     https://ndownloader.figshare.com/files/38030910
# 2. verify integrity (expect MD5 b62bd51d2ffcfaa76c60f234f0cc2bb3)
certutil -hashfile datasets/rdd2022/RDD2022_released_through_CRDDC2022.zip MD5
# 3. extract train/ only (7 nested country ZIPs; skips the unlabelled test/ split)
powershell -ExecutionPolicy Bypass -File tools/dataset/extract_rdd2022.ps1
# 4. convert to YOLO (stdlib only, no pip install needed)
python tools/dataset/rdd2022_to_yolo.py \
    --source datasets/rdd2022/RDD2022 --output datasets/yolo-rdd2022 --clear
# 5. audit the result: per-country/split/class counts + every excluded box
python tools/dataset/report_manifest.py datasets/yolo-rdd2022/manifest.json
```

Step 3 writes `datasets/rdd2022/RDD2022/<Country>/train/{images,annotations/xmls}/`
and removes each nested archive afterwards, so peak extra disk is one country
(~9.9 GB for Norway) rather than the whole 13.26 GB archive.

```bash
# tests for the dataset tooling (stdlib unittest, no pytest needed)
python tools/dataset/test_extract_rdd2022.py
python tools/dataset/test_rdd2022_to_yolo.py
python tools/train/test_colab_pipeline.py
```

Training itself runs on Google Colab (ADR-007): see `tools/train/README.md`.
Report any resulting metrics as **RDD2022 val metrics only**, never as
Indonesian-road performance.

`datasets/` is git-ignored (`.gitignore`), so no images, annotations, or
derived labels are ever committed.
