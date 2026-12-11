# Experiment protocol and plan

This document is the contract for how training experiments are run, compared, and
reported. It exists so that a result can be checked without guessing what was
changed. `experiments/records/*.json` holds the measured evidence;
`experiments/summary.csv` is generated from those records.

## 1. Rules

1. **Selection uses validation only.** The 921-image `val` split decides which
   model and which settings continue. The 834-image `test` split is evaluated
   once, for the frozen final model.
2. **One change per run.** A run that changes two things cannot attribute its
   result. The exception is a fallback run explicitly labelled as combined.
3. **Every run is recorded**, including failed runs. A failed run is still
   evidence that a configuration does not work on the available hardware.
4. **No manual image review as a gate.** Diagnostics come from
   `docs/DIAGNOSTICS.md` and `docs/DATASET_AUDIT.md`, which are generated.
5. **Five-class models are scored as two-class models.** Every run goes through
   `python -m tools.experiments.cli taxonomy-eval`, which merges the native
   classes back to `crack`/`pothole` with post-merge NMS before computing AP.
   Scores from Ultralytics' own validator are not comparable across taxonomies
   and are not used for selection.
6. **A difference smaller than the noise floor is a tie.** On 921 validation
   images the floor is roughly 0.01–0.015 mAP50. Anything smaller is written as
   "no measurable change", not as a win.

## 2. Baseline to beat (measured, not estimated)

The v1 checkpoint is a two-class `yolov8n` trained at 640 px with Ultralytics'
default augmentation recipe and evaluated on the sealed test split.

| Split | Images | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| test | 834 | 0.372 | 0.305 | **0.2641** | **0.1140** |

| Class | AP50 | AP50-95 |
|---|---|---|
| crack | 0.3141 | 0.1416 |
| pothole | 0.2140 | 0.0865 |

Validation at the best epoch was mAP50 0.258 / mAP50-95 0.113, on a run that
stopped at epoch 93 with its best epoch at 73. The target of mAP50 ≥ 0.85 is a
stretch goal, not a promise: nothing measured so far supports assuming it is
reachable on this dataset.

## 3. What the automated diagnostics measured

Full numbers: `docs/DATASET_AUDIT.md` and `docs/DIAGNOSTICS.md`. The parts that
change the plan:

| Finding | Value | Consequence |
|---|---|---|
| Split integrity | PASS, 0 cross-split near-duplicates | the comparison is not inflated by leakage |
| Raw → built label reconciliation | 16,503 / 16,503 boxes | no labels lost in conversion |
| Recoverable images (excluded only because they hold `others`) | 1,219, all train-safe | a real data-size lever exists, tested separately |
| Proposal recall at IoU 0.5 (any class) | 2,283 / 2,626 = **86.9 %** | the model already *finds* most damage; AP is lost on ranking and box quality |
| Best F1 operating point | 0.355 @ confidence 0.12 | the current default threshold is far from the F1 optimum |
| Class confusion | 617 = **2.2 %** of matched predictions | taxonomy is a secondary lever, not the main one |
| Localisation errors vs class confusion | > 5× | resolution and box-regression capacity come first |

Interpretation: this is not a detection-recall problem, it is a
precision/ranking problem. The plan therefore starts with capacity and input
resolution, and only then spends budget on taxonomy and augmentation.

## 4. Screen A1–A3 (approved, 12–15 GPU-hour budget)

All three runs use the same dataset (`p1_dhash` two-class split), the same
optimizer, the same low-mosaic recipe, the same seed, and the same evaluation
harness. The only differences are the ones named in the table.

| ID | Model | imgsz | Epochs | Batch | Isolates | GPU-h (measured / est.) |
|---|---|---|---|---|---|---|
| A1 | `yolov8n` | 640 | 50 | 16 | reference point under the shared recipe | **1.34 measured** |
| A2 | `yolov8s` | 640 | 50 | 16 | **capacity** (A2 − A1) | ≈3–4 est. |
| A3 | `yolov8s` | 960 | 40 | 8 | **resolution** (A3 − A2) | ≈5.5–7 est. |

The hour figures are estimates for a T4 at those resolutions and will be
replaced by the measured `train_hours` in each record after the run. A3 uses 40
epochs because 960 px costs about 2.25× the compute per epoch: A3 − A2 is
therefore an **iso-compute** comparison, not an iso-epoch one, and is reported
that way. A1 − A2 is iso-epoch.

Why this recipe differs from v1: `mosaic: 0.2` with `close_mosaic: 10` instead
of the default 1.0, `mixup: 0` and `copy_paste: 0`. v1 peaked late (epoch 73 of
93) which is consistent with heavy mosaic slowing convergence on a dataset whose
objects are long, thin, and often already partially occluded. This is a
hypothesis under test, not an established fact.

A1 was expected to land *below* v1's 0.258 validation mAP50, because it trains for
50 epochs where v1 trained for 93. It did not; see below. The only comparison
that decides anything is A1 vs A2 vs A3, which share the epoch budget.

Augmentation ratio note: `scale: 0.5` and the low mosaic keep more of each
crack's original geometry, which matters because crack aspect ratio p90 ≈ 7 and
aggressive mosaic cuts cracks into fragments the annotator never labelled.

### A1 measured (2026-12-11)

`yolov8n@640`, 50 epochs (50/50, no early stop), **1.34 GPU-h** at 96 s/epoch,
`best.pt` 6.51 MB / 3.14 M parameters, run at `git_commit` `d0f11c2`. Scored
with `tools/experiments/taxonomy_eval.py` on the 921-image validation split
(2,626 ground-truth boxes).

| Metric | v1 (val, best epoch 73) | A1 (val, epoch 50) | Δ |
|---|---|---|---|
| mAP50 | 0.258 | **0.2652** | +0.007 |
| mAP50-95 | 0.113 | **0.1011** | −0.012 |
| mAP75 | — | 0.0570 | — |
| precision @ best F1 | — | 0.4147 | — |
| recall @ best F1 | — | 0.3241 | — |
| F1 | 0.355 @ conf 0.12 | **0.3638 @ conf 0.15** | +0.009 |

Per class on validation (v1 has no per-class validation figures, so there is no
column to compare against — these are A1 only):

| Class | AP50 | AP50-95 |
|---|---|---|
| crack | 0.3242 | 0.1285 |
| pothole | 0.2062 | 0.0736 |

Both mAP deltas sit inside the 0.015 noise floor, so at 50 epochs the low-mosaic
recipe is a **tie** with v1's 93-epoch default recipe — recorded as "no
measurable change", not as a win. What it does establish is that the shared
recipe does not cost accuracy while cutting the epoch budget by ~46 %, which is
what makes A2 and A3 affordable.

The error profile did not move: proposal recall is 2,273/2,626 = **86.6 %**
(v1: 86.9 %), and at conf 0.001 the 98,632 predictions contain 24,502
localisation errors against 710 class-confusion errors. `mAP75` at 0.057 says
the same thing from the other side: the boxes are found but not tight. Capacity
and input resolution therefore remain the next lever, so A2 runs as planned.

`best.pt` and `last.pt` scored identically (0.2652 / 0.1011), i.e. the best epoch
*was* the final one; `patience: 15` never fired.

### Decision rules

Read the validation column of `experiments/summary.csv` after all three finish.
A1 is in: 0.2652 mAP50 / 0.1011 mAP50-95, so every A2 reading below is compared
against that, not against the estimates above.

| Observation | Decision |
|---|---|
| A2 − A1 ≥ 0.015 mAP50 | capacity matters: continue with `yolov8s` as the base for T1/D1 |
| A2 − A1 < 0.015 | nano is not the bottleneck: run the next stage on `yolov8n` and spend the saved hours on data and resolution |
| A3 − A2 ≥ 0.015 | resolution matters: promote 960 px to the base recipe, and consider 1280 px for the final run if the budget allows |
| A3 − A2 < 0.015 | 640 px is sufficient: drop 960 px and put the budget into data and labels |
| both < 0.015 | architecture is not the lever. Go to D1 (data size) and to the loss/augmentation experiment before trying larger models |

No further experiment is scheduled until these numbers exist. The list below is
a dependency graph, not a queue.

## 5. Follow-ups (defined, not yet run)

| ID | Change | Depends on | Why it is separate |
|---|---|---|---|
| T1 | native five-class taxonomy, same images, same splits | A1–A3 winner | isolates the class space only; post-merge NMS keeps output two-class |
| D1 | add the 1,219 recovered `others`-only images to **train only** | T1 (they need a five-class label space) | isolates dataset size from taxonomy |
| R1 | winner at 1280 px | A3 showing resolution helps | only worth the compute if the trend is established |
| L1 | box-loss / anchor trade-off, e.g. `box: 7.5`, `cls: 0.5`, and DIoU vs CIoU | A1–A3 result | long thin boxes are a known YOLO weakness; test after resolution is settled |

`T1` and `D1` are built and ready: `configs/dataset_policy_5class.yaml`,
`python -m tools.experiments.cli variant`, and the 5-class dataset at
`datasets/rddc-id2024/yolo-rddc2024id-5class` (train 5,316 / val 921 / test 834,
identical val/test membership to the two-class dataset).

## 6. Budget

| Batch | Runs | Est. GPU-h | Status |
|---|---|---|---|
| Screen | A1, A2, A3 | 12 | A1 done (1.34 h); A2 next |
| Attributions | T1, D1 | 8–9 | defined, starts after the screen result |
| Conditional | R1, L1 | 6–10 | only if the decision rules call for them |

Resume support: `--resume` loads `<project>/<name>/weights/last.pt`, and
`save_period: 10` keeps `last.pt` current, so a disconnect costs at most ten
epochs. Point `project` at the mounted Drive directory so checkpoints survive a
runtime reset.

## 7. Colab runbook

Two things must be true before a run: the built dataset must be carried over
once (it is git-ignored), and the repository must be pushed so the runtime can
clone `tools/experiments/`.

The supported path is the notebook `RoadWatch_Experiments.ipynb`: open it in
Colab, set the experiment list in cell 1, and run top to bottom. It verifies the
dataset checksum, runs the smoke test, trains, and copies the records back. The
commands below are the same steps by hand.

```bash
# 0. verify the plumbing locally before spending GPU time (CPU, ~2 min)
python -m tools.experiments.cli smoke

# 1. package the built dataset once (2.4 GB, written to dist/, git-ignored)
python -m tools.experiments.cli package
#    -> dist/rddc2024id-yolo-2class.zip + sha256 to compare after transfer
```

Then, on the runtime:

```bash
# 2. get the code and the data
git clone <repo> roadwatch && cd roadwatch
unzip -q /content/drive/MyDrive/roadwatch/rddc2024id-yolo-2class.zip \
  -d datasets/rddc-id2024/yolo-rddc2024id
#    the YAML still points at the old Windows path
python -m tools.experiments.cli package --remap \
  --dataset datasets/rddc-id2024/yolo-rddc2024id

# 3. keep checkpoints outside the session so a disconnect cannot lose them
mkdir -p /content/drive/MyDrive/roadwatch/experiments/runs
ln -s /content/drive/MyDrive/roadwatch/experiments/runs experiments/runs

# 4. one run at a time, resumable
python -m tools.experiments.cli smoke          # optional GPU sanity check
python -m tools.experiments.cli train --config experiments/configs/A1_yolov8n_640.yaml
python -m tools.experiments.cli train --config experiments/configs/A1_yolov8n_640.yaml --resume

# 5. rebuild the comparison table
python -m tools.experiments.cli summary
```

`experiments/records/*.json` and `experiments/summary.csv` are the only files
that need to come back into Git. Weights stay on Drive.

If training finished but scoring failed, the checkpoint is not wasted — re-score
it without retraining, and keep the hours that produced it:

```bash
python -m tools.experiments.cli evaluate --config experiments/configs/A1_yolov8n_640.yaml
```

Scoring is built to survive a busy GPU: it predicts one image at a time in
chunks (never inheriting the checkpoint's training batch size) and, if a chunk
still hits CUDA out of memory, re-scores that chunk and the rest on CPU and says
so. The numbers are identical either way; only the wall-clock time changes. Add
`--device cpu` to go straight to CPU when the GPU is still holding a training
kernel, or restart the Colab runtime to get the GPU back.

Two things the smoke command catches that would otherwise cost GPU hours: a
training key Ultralytics silently ignores or rejects, and a dataset path that
does not resolve on the other machine.

When a run finishes, also record the operating point the application should use:

```bash
python -m tools.experiments.cli taxonomy-eval \
  --model experiments/runs/A2_yolov8s_640/weights/best.pt --split val
```

The reported `best_f1_confidence` is the threshold to put in the application
settings; the current 0.25 default is not the F1 optimum for this data.

## 8. Known limitations

- **Validation noise** at 921 images is roughly 0.01–0.015 mAP50. Single-seed
  differences below that are not claims.
- **`p1_dhash` only blocks perceptually near-identical images.** Same-video
  frames that changed enough to differ perceptually can still cross splits, so
  the reported score is an upper bound on generalisation.
- **Inference timing measured on this machine is CPU-only** and is not
  comparable to Colab GPU timings. It is reported for the local application,
  not for ranking models.
- **The audit cannot find unlabelled damage.** The missing-label probe is
  advisory and never writes labels.
- **Confidence is not severity**, and none of these metrics say a road needs
  repair.
