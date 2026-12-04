# Model Improvements — RDDC2024-ID

This document records **measured** model results and the experiment plan for
making the RoadWatch detector more effective. Every number in section 3 and 5
comes from a real training run; nothing here is estimated except the GPU time
forecasts in section 4, which are explicitly labelled as forecasts.

## 1. Why this document exists

The first Indonesian model is a **working but weak baseline**. Rather than
quietly overstate it, this file holds:

- the exact dataset that was used (counts, split, licence);
- the baseline config and its held-out test metrics;
- the diagnosis of *why* it is weak;
- a fixed experiment plan (E1–E5) so each run changes one variable;
- a results table that only ever contains measured numbers.

Run presets live in `tools/train/RoadWatch_Colab_Training.ipynb` (cell 2).

## 2. Dataset — RDDC2024-ID

### 2.1 Source and licence

| | |
|---|---|
| Name | RDDC2024-ID (Endurance Challenge Indonesia) |
| Licence | **MIT** |
| Content | Crowdsourced Indonesian road imagery with 5-class labels |
| Drive file ID | `1AbNe-dhK2ikaK05ATsPUcJXWW_bsz-pp` |

Labels are **crowdsourced**, so label noise is expected and is one reason the
metrics below are modest.

### 2.2 Class mapping

The app supports exactly two classes. RDDC's five classes are collapsed, and
class 4 is **never** silently relabelled:

| RDDC class | index | RoadWatch class |
|---|---|---|
| Longitudinal Crack | 0 | `crack` |
| Lateral Crack | 1 | `crack` |
| Alligator Crack | 2 | `crack` |
| Pothole | 3 | `pothole` |
| Other | 4 | **skipped and counted** |

### 2.3 Split policy

| | |
|---|---|
| Mode | dHash near-duplicate grouping (Union-Find) |
| Threshold | Hamming distance **6** |
| Ratios | 70% train / 15% val / 15% test |
| Seed | `20240624` |
| Guarantee | whole near-duplicate group goes to one split, so adjacent frames from the same survey cannot leak across the boundary |

### 2.4 Real counts

From `roadwatch-id_manifest.json` (produced by the converter, not hand-written):

| | |
|---|---|
| Total images in archive | **9,048** |
| Labeled pairs used | **7,101** |
| Unlabeled, excluded | **1,947** (21.5% of the archive, currently unused) |
| Train / val / test | **4,970 / 1,067 / 1,064** |
| Boxes — `crack` | **12,039** |
| Boxes — `pothole` | **6,188** |
| Total usable boxes | **18,227** |
| Excluded — `Other` boxes | 1,728 |
| Excluded — invalid boxes | 256 |

Class imbalance is mild (~1.95 crack : 1 pothole), so imbalance is **not** the
main reason pothole detection is weak.

## 3. Baseline run (E0)

### 3.1 Configuration

| Knob | Value |
|---|---|
| Base weights | existing 2-class `best.pt` (RDD2022 smoke test) |
| Architecture | YOLOv8n (~3.2M params) |
| Epochs | **40 of 40** (no early stop) |
| `imgsz` / `batch` | 640 / 16 |
| `lr0` | 0.001 |
| `cos_lr` | False (default linear decay to ~0) |
| `patience` / `close_mosaic` | 20 / 10 |
| Seed | 20240624 |
| Wall time on T4 | **4,564.6 s ≈ 76 min** (≈ **114 s/epoch**) |

Exported weights: `roadwatch-id_best_20261204-132202.pt`
(6,505,706 bytes, SHA-256 `C74294D6784196CD1D2509B70BADAB0510C8561DF4B32BA56CD9E0C0B2129386`)

### 3.2 Held-out test-split metrics

| Metric | Value |
|---|---|
| mAP50 | **0.2461** |
| mAP50-95 | **0.1075** |
| Precision | 0.3190 |
| Recall | 0.3188 |
| `crack` mAP50 / mAP50-95 | 0.3114 / 0.1442 |
| `pothole` mAP50 / mAP50-95 | **0.1807** / 0.0708 |

For reference only, the earlier 2-epoch RDD2022 smoke-test model scored mAP50
0.194 / mAP50-95 0.079 — but on a **different dataset and split**, so it is a
rough reference, not a valid comparison.

### 3.3 Diagnosis — undertrained, and the LR schedule is already spent

From `roadwatch-id_results.csv`:

- Val mAP50 was **still climbing at the end**: first-10-epoch average
  **0.1214** vs last-10-epoch average **0.2464**. Peak was **0.2544 @ epoch 37**;
  epoch 40 read 0.2489. **No plateau.**
- Train losses were still falling: box 2.122 → **1.741**, cls 3.075 → **2.139**.
  Val losses also still trending down (box 2.292 → 1.907).
- The learning rate decayed from a peak of **1.082e-3** to **5.79e-5** at
  epoch 40 — about **5% of peak**. The schedule finished.

**Consequence:** you cannot resume `best.pt` and train 40 more epochs — with the
LR near zero it would barely move. Improvement requires a **fresh run with a
longer schedule**, which is what the presets do.

Two separate faults are therefore confirmed:

1. **Too few epochs** for a schedule that decays to zero.
2. **`lr0 = 0.001` is timid** for a model that was effectively restarting from
   a 2-epoch checkpoint.

## 4. Experiment plan (E1–E5)

Set `PRESET` in cell 2 of the notebook, then run all cells. Each preset changes
one thing so the result is attributable. Time figures are **forecasts** from the
measured 114 s/epoch baseline, not measurements.

| Preset | Changes | Question it answers | Est. T4 time |
|---|---|---|---|
| **E1** | 100 ep, `imgsz 640`, `lr0 0.01`, `cos_lr`, base **COCO `yolov8n.pt`** | Is it just undertrained? (also the A/B against E0's checkpoint base) | ~3.2 h |
| **E2** | 60 ep, **`imgsz 960`**, `batch 8`, `lr0 0.01`, `cos_lr` | Do thin cracks survive downscaling to 640? | ~4.3 h |
| **E3** | 60 ep, **`yolov8s`**, `imgsz 640`, `batch 8`, `lr0 0.01`, `cos_lr` | Is the ~3.2M-param model too small? | ~5 h (check pace after epoch 1) |
| **E4** | E1's config **+ the 1,947 unlabeled images as negatives** | Does free data cut false positives? | ~3.2 h |
| **E5** | E1's config, **dHash threshold 10** | Is the test number honest at a stricter split? | ~3.2 h |

### Order and caveats

1. **Run E1 first.** It is the cheapest and directly fixes both confirmed faults.
2. **Run E4 only after eyeballing a sample of the unlabeled images.** Some may
   be unlabeled damage; teaching the model to ignore them would *hurt*.
   E4's config is based on E1 — if E2 wins, swap in E2's `IMGSZ`/`BATCH` first.
3. **E5 will probably report a lower number.** That is the point: a stricter
   split is harder to inflate. Do not treat the drop as a regression.
4. `yolov8s` at `imgsz 960` is ~3× the FLOPs of `yolov8n` and will **not** fit a
   free T4 session. E3 is deliberately held at `imgsz 640` to isolate capacity.

### Match inference to training

If a run wins at `imgsz 960`, set `IMAGE_SIZE=960` in `backend/.env` too.
Serving at 640 a model trained at 960 throws the gain away.

## 5. Results table

Only measured values go in this table. Copy each row from the run's
`<NAME>_metrics.json`.

| Preset | Base | Epochs | imgsz | mAP50 | mAP50-95 | P | R | crack mAP50 | pothole mAP50 | T4 time |
|---|---|---|---|---|---|---|---|---|---|---|
| **E0 (baseline)** | 2-class `best.pt` | 40 | 640 | **0.2461** | **0.1075** | 0.3190 | 0.3188 | 0.3114 | 0.1807 | 76 min |
| E1 | | | | | | | | | | |
| E2 | | | | | | | | | | |
| E3 | | | | | | | | | | |
| E4 | | | | | | | | | | |
| E5 | | | | | | | | | | |

## 6. Rules for a fair comparison

- **Same split and seed** (`20240624`) for every run, or the numbers are not
  comparable. E5 is the deliberate exception and must be read as its own row.
- **One variable at a time.** If a run changes two things, its result explains
  nothing.
- **Install the winner only after it beats the incumbent on the same split.**
  Keep `backend/models/best-rdd2022-smoke.pt` and the E0 weights until then.
- Report **per-class AP, precision and recall**, not mAP50 alone. Pothole is the
  weak class and an aggregate can hide it.
- Record the **hardware and `imgsz`** with every number.

## 7. Honest reporting notes

- This is a **baseline on one crowd-sourced Indonesian dataset**, evaluated on a
  held-out slice **of that same dataset**. It is not external validation, and it
  does **not** show the model works on all Indonesian roads.
- **Confidence is not severity.** Do not derive damage severity from a
  confidence score.
- The 1,947 unused images and the 1,728 skipped `Other` boxes are known gaps,
  not accidents — they are documented here so they are not quietly forgotten.
- No metric in this file may be replaced by an estimate. If a run has not been
  executed, its row stays empty.
