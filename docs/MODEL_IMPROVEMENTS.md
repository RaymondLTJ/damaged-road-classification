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
| `lr0` | 0.001 *requested* — **not applied**; `optimizer="auto"` overrode it (§3.4) |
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

Two faults were proposed at the time:

1. **Too few epochs** for a schedule that decays to zero.
2. **`lr0 = 0.001` is timid** for a model that was effectively restarting from
   a 2-epoch checkpoint.

> **Update 1 — fault 2 was wrong, and for a subtle reason.** It assumed `lr0`
> was in force. It was not: the notebook passed `lr0` but never `optimizer`, so
> ultralytics used its default `optimizer="auto"`, which **ignores `lr0`
> entirely** and picks its own rate. See §3.4. The learning rate was never
> timid — it was never ours to set.

> **Update 2 — fault 1 was real, but the remedy failed.** E1 tested it directly
> (§5.1) with 92 epochs and a cosine schedule. It did not improve the model. The
> diagnosis correctly described E0's curve; it incorrectly implied that more
> training was the remedy.

### 3.4 Correction — `lr0` was never applied

Found while building E6: the notebook's `model.train()` call passed `lr0` but
not `optimizer`, and ultralytics defaults `optimizer` to `"auto"`. Under `"auto"`
it **discards `lr0`** and chooses the optimizer and the learning rate itself:

```text
optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and determining
best 'optimizer' and 'lr0' automatically...
AdamW(lr=0.001667, momentum=0.9)
```

The recorded runs confirm it — both peaked at essentially the same rate:

| Run | `lr0` requested | Peak `lr/pg0` recorded |
|---|---|---|
| E0 | 0.001 | **0.001583** |
| E1 | 0.01 | **0.001664** |

E1 asked for ten times E0's learning rate and received the same one. Three
consequences:

- **E0 and E1 did not differ in learning-rate magnitude.** They differed in base
  weights, epoch count, and schedule *shape* (linear → cosine).
- **`LR0` was a no-op in both runs.** It is now documented as inert under
  `OPTIMIZER="auto"`, and cell 20 passes `optimizer=OPTIMIZER`, so the knob
  becomes real only when someone deliberately sets `"sgd"` or `"adamw"`.
- **Learning-rate magnitude is still an untested lever.** Changing it would move
  the effective rate away from E0/E1 and break comparability, so it is *not*
  folded into E6 — E6 must stay a clean base-weights A/B.

The notebook keeps `OPTIMIZER="auto"` as its default precisely so that E6
reproduces E0's training regime exactly.

## 4. Experiment plan (E0b–E6)

Set `PRESET` in cell 2 of the notebook, then run all cells. Each preset changes
one thing so the result is attributable.

**E0 is not a usable baseline.** It started from a 2-epoch smoke-test checkpoint
and trained with `optimizer="auto"`, which silently discarded `lr0` (§3.4) — so
neither its starting weights nor its effective learning rate were recorded.
**E0b replaces it:** official COCO `yolov8n.pt`, explicit `optimizer="adamw"` +
`lr0=0.001`, `epochs=50` with early stopping at `patience=15` on the val split.
Compare every new run to **E0b**, never to E0. E0 stays in the results table
only as the legacy, non-clean reference.

**The runs did not use the same GPU**, which matters for every time figure here:

| Run | Colab runtime | Pace (yolov8n, `imgsz 640`, batch 16) |
|---|---|---|
| E0 | **T4** | 114.1 s/epoch |
| E1 | **L4** | 48.9 s/epoch |

The L4 is **2.33×** the T4 on this workload. That fully accounts for the gap
§5.1 previously recorded as unexplained — it was hardware, not contention.
**All estimates below assume the L4**; the same preset on a T4 takes ~2.3×
longer. Check the real pace after epoch 1 and correct the table.

Per-epoch cost scales with FLOPs, measured at `imgsz 640` with ultralytics'
own profiler:

| Model | Params | GFLOPs | vs yolov8n |
|---|---|---|---|
| `yolov8n` | 3,157,200 | 8.9 | 1.00× |
| **YOLO12s (E6 base)** | 9,255,071 | **23.5** | **2.64×** |
| `yolov8s` (E3) | 11,166,560 | 28.8 | 3.24× |

| Preset | Changes | Question it answers | Est. L4 time |
|---|---|---|---|
| **E0b** ~~**done**~~ | official COCO `yolov8n.pt`, explicit `adamw` + `lr0 0.001`, early stop `patience 15`, 50 ep | What is a clean, defensible baseline? **Answer: §5.2 — and the base was never the limit** | **41 min actual** |
| ~~**E1**~~ **done** | 100 ep, `imgsz 640`, cosine schedule, base COCO `yolov8n.pt` | Is it just undertrained? **Answer: no — §5.1** | **75 min actual** |
| **E6** | E0b's config verbatim, base **YOLO12s trained on RDD2022** | Does road-damage pre-training transfer better than COCO? | **~1.4 h** |
| **E2** | E0b's config with **`imgsz 960`**, `batch 8` | Do thin cracks survive downscaling to 640? | ~1.3 h |
| **E3** | 60 ep, **`yolov8s`**, `imgsz 640`, `batch 8`, base COCO | Is the ~3.2M-param model too small? | ~2.8 h |
| **E4** | + the 1,947 unlabeled images as negatives | Does free data cut false positives? | ~1.4 h+ |
| **E5** | dHash threshold 10 | Is the test number honest at a stricter split? | ~1.4 h |

E2/E3 also drop to `batch 8`, which adds a little fixed per-batch overhead on
top of the FLOPs ratio; E4 grows the training set, so its epoch gets longer.
Treat those two as ±20%.

### Order and caveats

**E1 is done — see §5.1. It ruled out more epochs and a different schedule. It
did *not* test learning-rate magnitude (§3.4), and it only tried COCO as an
alternative base.**

0. ~~**Run E0b first, before anything else.**~~ **Done — §5.2.** The clean
   baseline exists and, more importantly, it **refuted the weak-base
   hypothesis**: a proper COCO base scored 0.2477 against E0's 0.2461, inside
   noise. E1 already ruled out more epochs and a different schedule, and E0b has
   now ruled out base quality, so the next step is **error analysis on E0b**
   (free), before any further GPU time. It is what decides whether localization,
   missed boxes or class confusion is the actual failure mode — and therefore
   whether E2 (resolution) or domain pre-training (E6) is worth running at all.
   Notebook §12 does this and writes `<NAME>_errors.json` plus a gallery of the
   worst images. ~~**Done — §5.3.**~~ The failure mode is **recall**, not class
   confusion or precision, and the gallery shows the labels, not the resolution,
   are the limit.
1. **E6 is now a domain experiment, not a base-quality one.** Its original
   justification — that E0's base was barely trained — is dead (§5.2: a proper
   COCO base scored the same). What remains is domain similarity: E6's base was
   trained on RDD2022 road damage, the same kind of imagery as RDDC2024-ID.
   Compare it against **E0b** (same epochs, optimiser, `lr0` and `patience`;
   COCO versus RDD2022 base), which makes E0b → E6 a clean single-variable A/B.
   **Held (§5.3):** the analysis did find misses without class confusion, but the
   gallery shows those misses are largely loose region boxes and off-damage
   labels, which a domain prior does not fix.
2. **E2 (resolution) is on hold — §5.3.** Cracks are thin structures that 640 px
   is most likely to destroy, but the analysis shows the misses are not
   predominantly small, cleanly-defined targets. E2 also costs 2.25× the pixels
   at CPU serving time. Revisit it only if §13's label statistics show the boxes
   are small yet consistently defined.
3. **Run E4 only after eyeballing a sample of the unlabeled images.** Some may
   be unlabeled damage; teaching the model to ignore them would *hurt*. Rebase
   E4 on whichever run is the incumbent before running it.
4. **E5 will probably report a lower number.** That is the point: a stricter
   split is harder to inflate. Do not treat the drop as a regression.
5. `yolov8s` at `imgsz 960` is ~3× the FLOPs of `yolov8n` and will **not** fit a
   free T4 session. E3 is deliberately held at `imgsz 640` to isolate capacity.
   E3 must start from COCO `yolov8s.pt` regardless — a `yolov8n` checkpoint
   cannot load into a `yolov8s` backbone — so E3 is only cleanly comparable
   against E1 (also COCO-based), not against E0.
6. **E6 also changes the architecture.** YOLO12s is **23.5 GFLOPs** against
   yolov8n's **8.9** at `imgsz 640` — **2.64×** the compute and 2.9× the
   parameters. Training on an L4 absorbs that comfortably; **local inference
   does not**, because the RoadWatch backend runs CPU-only (`torch+cpu` in
   `backend/.venv`, confirmed on the i7-1355U). Confirm the latency trade is
   acceptable before promoting E6's weights to `backend/models/best.pt`.

### E6 — adopting a third-party base

**Source:** [`rezzzq/yolo12s-road-damage-rdd2022`](https://huggingface.co/rezzzq/yolo12s-road-damage-rdd2022)
on Hugging Face — YOLO12s fine-tuned on RDD2022, 5 classes
(`D00`, `D10`, `D20`, `D40`, `Repair`), 640 px, **MIT licence**.

**Verified locally before committing to the run** (not taken on trust from the
model card):

| Check | Result |
|---|---|
| Download | 19.0 MB `yolo12s_RDD2022_best.pt` |
| Loads in stock ultralytics 8.4.226 | yes — the card's "install this fork" advice is outdated; YOLO12 ships in stock ultralytics, so the backend needs **no new dependency** |
| Head rebuild 5 → 2 classes | proven by an actual 1-epoch fine-tune: ultralytics printed `Overriding model.yaml nc=5 with nc=2`, transferred **685/691** items, and the saved `best.pt` reports `{0: crack, 1: pothole}` |
| Licence | MIT |

**Caveats:**

- **The card publishes no metrics.** `metrics: [mAP]` is only a tag — no mAP,
  precision, recall, epochs, or split. This base is adopted **unverified** and
  must be measured on our held-out test split before any claim is made about it.
- **Only the backbone and neck transfer.** The 5-class detection heads are
  discarded; a fresh 2-class head is trained from scratch. That is expected and
  is what the `ALLOW_FOREIGN_BASE` opt-in in cell 18 exists to acknowledge.
- **RDD2022 is not Indonesian data**, so this does not address the
  generalization question — it only supplies a better starting point. E0's base
  was also trained on RDD2022, so both sides of the A/B share the same
  pre-training source and the comparison is symmetric.
- **It is 2.9× heavier** than yolov8n (see caveat 6 above).

### Match inference to training

If a run wins at `imgsz 960`, set `IMAGE_SIZE=960` in `backend/.env` too.
Serving at 640 a model trained at 960 throws the gain away.

## 5. Results table

Only measured values go in this table. Copy each row from the run's
`<NAME>_metrics.json`.

Since **E0b**, that file also carries `f1` (macro, per-class at each class's
max-F1 confidence threshold), `per_class[].precision/recall/f1`, the
`confusion_matrix` (`rows = predicted, cols = ground truth, index nc =
background`) and `val_speed_ms_per_image_on_colab_gpu`. Those are reported
alongside mAP50/mAP50-95; the GPU speed figure is **not** the app's latency —
the backend is CPU-only, so CPU FPS must be measured separately.

Column headers mark the best value among the three runs so far. `Wall time`
records the runtime because the runs did not share a GPU (§4).

| Preset | Base | Epochs | imgsz | mAP50 | mAP50-95 | P | R | F1 | crack mAP50 | pothole mAP50 | Wall time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **E0b (historical; pre-fix split)** | COCO `yolov8n.pt` | 50 (all) | 640 | 0.2477 | 0.1087 | 0.3433 | 0.3053 | 0.3215 | 0.3088 | 0.1867 | 41 min (L4) |
| **E0 (legacy, non-clean)** | 2-class `best.pt` | 40 | 640 | 0.2461 | 0.1075 | 0.3190 | **0.3188** |  | **0.3114** | 0.1807 | 76 min (T4) |
| E1 | COCO `yolov8n.pt` | 92 (of 100) | 640 | 0.2404 | 0.1017 | 0.3420 | 0.3185 |  | 0.2804 | **0.2003** | 75 min (L4) |
| **E0b-sorted-v1 (current baseline)** | COCO `yolov8n.pt` | 50 (all) | 640 | 0.2552 | 0.1123 | 0.3486 | 0.3272 | 0.3375 | 0.3207 | 0.1898 | 41 min (GPU not recorded) |
| E6 |  |  |  |  |  |  |  |  |  |  |  |
| E2 |  |  |  |  |  |  |  |  |  |  |  |
| E3 |  |  |  |  |  |  |  |  |  |  |  |
| E4 |  |  |  |  |  |  |  |  |  |  |  |
| E5 |  |  |  |  |  |  |  |  |  |  |  |

E0 and E1 have no F1 cell: cell 22 did not emit F1 until E0b, and F1 must not
be back-derived from a P/R pair measured under a different convention.

Bold marks the best value among the **pre-fix** rows only. `E0b-sorted-v1` is a
different split, so it stands alone as the current baseline rather than being
bolded into that group.

### 5.1 What E1 showed — more training is not the bottleneck

E1 **did not beat E0**. Peak held-out mAP50 went *down* 0.2461 → 0.2404, and
peak validation fitness (ultralytics' `0.1·mAP50 + 0.9·mAP50-95`, which is what
selects `best.pt`) went **0.12480 → 0.11849**. E0's checkpoint is still the
better model.

| | E0 | E1 |
|---|---|---|
| Peak val mAP50 | **0.25444** @ ep37 | 0.24678 @ ep88 |
| Peak val mAP50-95 | **0.11039** @ ep37 | 0.10490 @ ep72 |
| Peak val fitness | **0.12480** @ ep37 | 0.11849 @ ep72 |
| Val mAP50 at ep40 | **0.24892** | 0.21687 |
| Train box loss (final) | 1.7412 | **1.6563** |
| Val box loss (final) | **1.9069** | 1.9870 |
| Epochs actually run | 40 (all) | 92 (early-stopped) |

Four things fall out of this:

1. **E0's setup beat E1's at every stage.** This is *not* a clean A/B of base
   weights alone: E1 also ran 92 epochs against E0's 40 and switched to a cosine
   schedule, so base and schedule moved together. Note that **learning rate did
   not differ** — both runs used `optimizer="auto"`, which ignores `lr0` (§3.4),
   so E1's `lr0 0.01` never took effect. What is safe to say: E0 reached a higher
   peak (0.25444 vs 0.24678) and better fitness, and it was already ahead at the
   same epoch count (0.24892 vs 0.21687 at ep40).
2. **E1 overfit.** Its *training* loss finished lower than E0's (1.6563 vs
   1.7412) while its *validation* loss finished higher (1.9870 vs 1.9069).
   Extra epochs bought memorisation, not generalisation.
3. **E1 stopped early at 92 epochs**, not 100 — `patience=20` fired 20 epochs
   after peak fitness at ep72. The schedule was not cut short by the clock.
4. **Both runs plateau at mAP50 ≈ 0.246–0.254.** Two different bases and two
   different schedules converged to the same ceiling. E0's own mAP50 had already
   flattened by roughly ep30–40, and E1's extra 52 epochs did not raise it.
   That is the strong result: **the ceiling is set by something other than
   training time.**

There is a real trade-off hidden in the aggregate: E1 gained **pothole
+0.0196** (0.1807 → 0.2003) and **precision +0.0230**, while losing **crack
−0.0310** (0.3114 → 0.2804). Recall was flat (0.3188 → 0.3185). If pothole
recall matters more than crack AP for the app, that trade may be worth revisiting.

**Conclusion: do not spend the next run on more epochs or a different schedule —
E1 settled those.** Two levers remain genuinely open: **base weights**, because
E1 only tried COCO (which is *worse* than road-damage pre-training, not better)
and E6 tests a properly trained RDD2022 base; and **learning-rate magnitude**,
which E1 never actually varied (§3.4). Beyond those lie resolution (E2),
unused data (E4), and capacity (E3).

*Open question this does **not** settle:* E0 was still losing validation loss at
ep40, so "E0's exact config, more epochs" is technically untested. It ranks below
E6 and E2 because E0's mAP50 had already flattened by then and E1 showed the
direction of travel — but it is cheap if you want a quick check.

#### Note on runtime — resolved

E1 ran at **48.9 s/epoch** against E0's **114.1 s/epoch** with an identical
config. The cause is now known: **E0 ran on a T4, E1 on an L4** — a 2.33×
difference for this workload. Section 4 previously attributed the gap to
"environmental" factors; that was wrong and has been corrected.

Practical effect: E1 finished its 92 epochs in 75 minutes rather than the
~3.2 h originally estimated, and all current forecasts are L4-based.

### 5.2 What E0b showed — the weak-base hypothesis is refuted

E0b **did not beat E0**. On the held-out test split mAP50 moved 0.2461 → 0.2477
(+0.0016) and mAP50-95 0.1075 → 0.1087 (+0.0012). Both sit inside the ±0.003
epoch-to-epoch noise visible in E0b's last five epochs (0.2445–0.2506). E0's
2-epoch smoke-test checkpoint was **not** the limit: swapping it for an official
COCO base changed nothing measurable.

| | E0 | E1 | **E0b** |
|---|---|---|---|
| Test mAP50 | 0.2461 | 0.2404 | **0.2477** |
| Test mAP50-95 | 0.1075 | 0.1017 | **0.1087** |
| Test precision | 0.3190 | 0.3420 | **0.3433** |
| Test recall | **0.3188** | 0.3185 | 0.3053 |
| Test F1 (macro) | — | — | **0.3215** |
| crack mAP50 | **0.3114** | 0.2804 | 0.3088 |
| pothole mAP50 | 0.1807 | **0.2003** | 0.1867 |
| Peak val fitness | 0.12480 | 0.11849 | **0.12552** |
| Val box loss (final) | 1.9069 | 1.9870 | **1.8685** |
| Train box loss (final) | 1.7412 | **1.6563** | 1.7121 |
| Epochs run | 40 | 92 | 50 (all) |
| Wall time | 76 min (T4) | 75 min (L4) | 41 min (L4) |

What survives:

1. **Base quality is not the bottleneck.** Three different starting points — a
   2-epoch checkpoint, COCO weights, and E1's extra epochs plus cosine schedule —
   all land at mAP50 0.240–0.248. E6's RDD2022 base is now justified *only* by
   domain similarity to RDDC2024-ID, not by E0's base having been weak.
2. **E0b generalises best of the three, but only just.** It has the lowest
   validation box loss (1.8685) and the highest peak validation fitness
   (0.12552), and it memorises the training set less hard than E1. That extra
   generalisation is worth ~0.0016 test mAP50 — i.e. nothing.
3. **It still overfits.** Train box 1.7121 against val box 1.8685 is a gap of
   0.156: better than E1 (0.331), no better than E0 (0.166). A gap like that
   points at data scale or label quality, not optimiser setup.
4. **It is plateaued, not undertrained.** Peak val mAP50-95 *and* peak val
   fitness both land on the final epoch, but the last five epochs oscillate
   0.2445–0.2506 around a flat mean while `lr/pg0` has decayed 0.00096 →
   0.00003. That is a spent schedule sitting in noise, not an interrupted climb.
   Fifty epochs was enough; running longer would only repeat E1.
5. **`lr0` really was live this time.** `lr/pg0` peaks at 0.000959 — the
   configured 0.001 after warmup — where E0 and E1 both ran at ultralytics'
   auto-chosen ≈0.00167. The protocol fix worked even though the score did not
   move. That matters for every run that follows: E0b is the first run in this
   table whose learning rate is known.

#### The confusion matrix is at conf 0.001 — not yet a report figure

E0b's stored `confusion_matrix` sums to **193,073** entries for a test split
with roughly 2,724 ground-truth boxes. That is not a bug, and the matrix is
correct:

- Ultralytics sets `args.conf = 0.01 if task == "obb" else 0.001` during
  validation, and `DetectionValidator` builds the matrix with
  `process_batch(..., conf=self.args.conf)`. The matrix is therefore counted at
  **confidence 0.001**, where this model emits about 181 boxes per image.
- Orientation is `matrix[predicted][ground_truth]`, with index `nc` =
  background: `matrix[p][g]` is a hit, `matrix[p][nc]` a false positive and
  `matrix[nc][g]` a miss. The notebook records that wording in
  `confusion_matrix_layout`.
- **The ground-truth totals reconcile.** Column sums are **1,818 crack** and
  **906 pothole**. Scaling the corpus counts (12,039 crack, 6,188 pothole) to a
  1,064-image test split predicts ~1,804 and ~927 — both within 2.5%. The matrix
  is counting the right objects. A later error-analysis pass counted
  **1,779 / 964** on what should have been the same split; see §5.3, which
  records that as an open defect rather than a rounding difference.
- What inflates the total is **190,349 false positives**: the raw candidate pool
  at conf 0.001, where precision is only 1.0–1.25%. The reported precision,
  recall and F1 (0.343 / 0.305 / 0.321) are measured at each class's **max-F1
  threshold** — a completely different operating point.

**Consequence:** this matrix must not be printed beside P/R/F1 in a report, because
the two describe different confidence thresholds. A report-grade confusion matrix
needs an *operating* threshold, and that threshold has to be selected on the
**validation** split first (Phase D), then applied **once** to the test split.
Until that exists, cite mAP50, mAP50-95, P, R and F1, and record this matrix only
with its threshold stated as `conf 0.001`.

### 5.3 What the failure analysis showed — and why E2/E6 are now on hold

Two free passes were added to the notebook (§12 error analysis, §13 label
statistics). The first one has been run. **It ran against `/content/best.pt`,
which is E0's checkpoint, not E0b's** — the `run_name` written inside the output
file is misleading. E0 and E0b are 0.0016 mAP50 apart, and "which failure
dominates" is a property of the data and the architecture rather than of that
difference, so E0 is an adequate stand-in. The numbers below must not be cited
as E0b's.

Operating point: conf 0.25, near-IoU 0.10, 1,064 images, **2,743 ground-truth
boxes**.

| Bucket | crack | pothole | total | share of GT |
|---|---|---|---|---|
| `tp` | 435 | 130 | 565 | 20.6% |
| `localization` | 229 | 31 | 260 | 9.5% |
| `class_confusion` | 2 | 4 | 6 | **0.2%** |
| `missed` | 1,113 | 799 | 1,912 | **69.7%** |
| ground truth | 1,779 | 964 | 2,743 | |

Unmatched predictions: 160 false positives (0.15 per image) and 211 duplicates.

What this settles:

1. **It is a recall problem.** 70% of boxes are never found at conf 0.25;
   precision is not the constraint at this operating point.
2. **Class confusion is not a problem: 6 of 2,743 (0.2%).** That removes E7
   (4-class head, then merge) and the two-stage crop classifier — both were
   aimed at crack/pothole ambiguity that does not exist.
3. **E4 is also removed.** It adds the 1,947 unlabeled images as background
   negatives to suppress false positives; there are 0.15 false positives per
   image to suppress.
4. **Crack and pothole fail differently.** Crack: 62.6% missed *plus* 12.9%
   localization — found, but loosely boxed. Pothole: 82.9% missed against only
   3.2% localization — not proposed at all.

#### The error gallery changes the plan

A 12-image gallery of the worst images (green = ground truth, red = prediction)
shows that the labels, not the resolution, are the binding constraint. The
images are saved locally in `tools/train/roadwatch-id-e0-error-gallery/`
(gitignored — they are derived RDDC2024-ID imagery and are not redistributed
through this repository).

- **Loose "region" boxes.** Several images label a whole broken slab, or a third
  of the frame, when the damage is a thin line inside it. A tight and *correct*
  prediction scores IoU well under 0.5 against such a box and is counted as a
  miss; a region-sized prediction scores on those images and fails the sliver
  ones. The model visibly learned both conventions — on four images its own
  predictions are region-sized.
- **Sub-resolution slivers.** Some images label thin strips that are only a few
  pixels tall at `imgsz 640`.
- **Labels off the damage.** One image labels the gravel shoulder; another labels
  the curb and roadside rocks.
- **Overlapping labels.** Several images carry two or more boxes over one patch,
  which turns a single prediction into one `tp` plus one `missed`.

No prediction in the whole gallery exceeds **0.44** confidence. That is a
statement about what the model can claim, not a basis for choosing a threshold:
12 hand-picked worst-case images cannot set a product default. The configured
default stays **0.25** until it is selected on the validation split (Phase D);
the gallery only establishes that the default will have to stay low and that
results shown near it must be labelled low-confidence indications.

**Consequence — E2 (960) is on hold and E6 stays deferred.** E2 costs ~1.3 h of
L4 and 2.25× the pixels at serving time, and the backend is CPU-only. It helps
targets that are small but *correctly defined*; it cannot repair a loose region
box, a label on the curb, or a duplicate label. The measured `missed` count is not
predominantly "small object at low resolution", so the data does not indicate E2.
E6's case was always weaker and this result does not strengthen it.

The order of work is now: **run §13** (label statistics — seconds, no GPU) to put
numbers on the gallery; build the independent field-photo set; and only then
consider re-annotating a slice of the test set. E2 and E6 stay in §4 as
*considered and not run*, with the reason recorded.

#### Split reproducibility defect — fixed; historical baseline superseded

The error analysis counted **2,743** test boxes (1,779 crack, 964 pothole);
E0b's validator counted **2,724** (1,818, 906). Ground-truth counts cannot depend
on the model, so the two sessions did not rebuild an identical test set.

Root cause: both converters collected images from `Path.glob()` without sorting
before constructing dHash index groups and applying the seeded shuffle. Filesystem
glob order is not stable across sessions, so the same seed did not guarantee the
same split. The RDDC2024-ID repository converter and the self-contained Colab
notebook now sort image filenames (casefolded name, then original name) before
pairing and hashing; the converter records the ordering rule in `manifest.json`.
A regression test injects a reversed directory enumeration and asserts the split
membership is unchanged; it fails against the pre-fix code (verified by patching
the sort out), so it guards the invariant rather than the host filesystem's
enumeration order.

**All pre-fix RDDC2024-ID results (E0, E1, E0b, plus the E0 error analysis) are
historical and not comparable to the corrected split.** Their measured values
remain recorded above for traceability, but they must not be presented as
comparable experiments or cited as the final baseline. The next baseline must
be a fresh `E0b-sorted-v1` run from the notebook; the run has a new name to
prevent accidental resume/overwrite of the old E0b checkpoints. That run has
now been completed and is recorded in §5.4.

### 5.4 What E0b-sorted-v1 showed — the corrected-split baseline

First run on the fixed, reproducible split (`f056724`). Weights
`roadwatch-id-e0b-sorted-v1_best_20261205-202405.pt` (6,506,986 bytes,
SHA-256 `1D2F43C6C5F8F73D6BA47A20F59B8986CB89E7F2708F6F94A34229B2558F05AB`),
installed as `backend/models/best.pt` (the E0 weights are kept at
`backend/models/backups/best-e0-20261204.pt`).

The checkpoint metadata was inspected, not assumed: `names {0: crack, 1: pothole}`,
`nc 2`, **3,138,246** parameters (YOLOv8n), and `train_args` reproduce the recorded
config exactly — `epochs 50`, `imgsz 640`, `batch 16`, `lr0 0.001`,
`cos_lr false`, `adamw`, `patience 15`, `seed 20240624`.

| Metric | Value |
|---|---|
| mAP50 | 0.2552 |
| mAP50-95 | 0.1123 |
| Precision / Recall / F1 | 0.3486 / 0.3272 / 0.3375 |
| `crack` mAP50 / mAP50-95 | 0.3207 / 0.1546 |
| `pothole` mAP50 / mAP50-95 | 0.1898 / 0.0699 |

Every value is the macro average of the two per-class figures; recomputing it
from `metrics.json` matches to five decimals, and `results.csv` has all 50
epochs with no gaps. The numbers are internally consistent.

**It beats the historical baseline on every metric** — mAP50 +0.0075,
mAP50-95 +0.0036, precision +0.0053, recall +0.0219, F1 +0.0160 — but that
comparison is **directional only**. The historical rows came from the pre-fix
split and are not comparable; this run defines the new reference point and does
not retroactively validate the old numbers.

What is unchanged:

1. **Pothole is still the weak class** — mAP50 0.19 against crack 0.32. Never
   quote the aggregate without it.
2. **Localization is coarse, not tight.** A smoke image pushed through the live
   API returned two *region-sized* boxes (conf 0.36 and 0.34) spanning large
   parts of the road that did contain cracks, not tight boxes around them. That
   agrees with §5.3's gallery and with mAP50-95 stuck near 0.11.
3. **The confusion matrix is at conf 0.001 and remains non-report-grade** —
   this run's matrix sums to about 198k entries for ~2.7k ground-truth boxes.
   Report-grade still needs the Phase D validation-selected operating threshold.
4. **P/R/F1 are max-F1-threshold values, not the app's 0.25 operating point.**
   Behaviour at 0.25 has not been measured on RDDC2024-ID.

CPU latency on the development machine (`torch+cpu`, `imgsz 640`, end-to-end
predict, 10 runs): **~126 ms median, ~132 ms mean**. The 1.8 ms figure in
`metrics.json` is Colab GPU inference and does not describe the app.

## 6. Rules for a fair comparison

- **Same split and seed** (`20240624`) for every run, or the numbers are not
  comparable. E5 is the deliberate exception and must be read as its own row.
- **One variable at a time.** If a run changes two things, its result explains
  nothing.
- **Install the winner only after it beats the incumbent on the same split.**
  `backend/models/best-rdd2022-smoke.pt` is still kept. The E0 weights are at
  `backend/models/backups/best-e0-20261204.pt`; the installed `best.pt` is now
  E0b-sorted-v1 (§5.4), because the split changed and the old incumbent is no
  longer a valid reference.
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
