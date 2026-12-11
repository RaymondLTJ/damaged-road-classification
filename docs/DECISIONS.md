# Architecture Decision Records (ADR)

## ADR-001 — Local-first MVP

**Decision:** Run frontend, backend, database, AI inference, and media storage locally.

**Reason:** This is an academic prototype; local operation avoids cloud costs and keeps the project focused on computer vision and application integration.

**Trade-off:** Other users cannot access the app remotely by default; the app depends on the host computer being on.

## ADR-002 — SQLite instead of Supabase/PostgreSQL

**Decision:** Use SQLite with SQLAlchemy.

**Reason:** Single-user local use does not require a managed database. SQLite is simple to install and back up.

**Trade-off:** Not intended for many concurrent writers or multi-user deployment.

## ADR-003 — Local filesystem for media

**Decision:** Store originals, snapshots, annotated files, and reports on local disk; store only relative paths in SQLite.

**Reason:** Simpler than object storage for local-only use.

**Trade-off:** User must manage local disk capacity and backups.

## ADR-004 — Upload first, RTSP later

**Decision:** Image and video uploads are P0; simulated RTSP is P2.

**Reason:** Upload workflows are deterministic and easier to test. RTSP adds protocol, codec, reconnection, and stream lifecycle complexity.

**Trade-off:** Initial demo does not claim actual CCTV integration.

## ADR-005 — Public CCTV is not assumed reusable

**Decision:** No automatic public CCTV scraping or processing by default.

**Reason:** Public viewing does not necessarily grant permission for automated frame extraction, storage, or model processing.

**Trade-off:** External CCTV integration requires checking the provider's terms and obtaining the required authorization where applicable.

## ADR-006 — Confidence is not severity

**Decision:** Store confidence separately from any human severity assessment.

**Reason:** Model confidence expresses prediction certainty, not physical damage severity.

**Trade-off:** Automated severity classification is deferred until a defensible method and validation data exist.

## ADR-007 — Training runs on Google Colab, the application stays local

**Status: withdrawn (Dec 2026).** The dataset converters, Colab notebooks, and
training scripts under `tools/` were deleted so that a rebuilt dataset and
training pipeline can replace them. The reasoning below is kept as history of
what was tried; no training code currently exists in this repository.

**Decision:** Train YOLOv8 on a Google Colab runtime driven through Google's
official Colab MCP server (`https://colaboratory.googleapis.com/mcp`), then
copy the resulting `best.pt` back to `backend/models/`. Inference, storage,
uploads and the API remain on the local machine.

**Reason:** The development machine is CPU-only and runs Python 3.14, for which
PyTorch wheels may not exist yet; a CPU baseline over 35,984 frames would take
days. Colab supplies a temporary GPU without installing anything locally, and
its runtime fetches the 13.3 GB RDD2022 archive directly from figshare, so no
dataset is uploaded from this machine. Training code lives in `tools/train/`
so a run stays reproducible outside Colab.

**Trade-off:** Training now depends on an external service. GPU capacity and
quota are unpublished and can deny a runtime (`FAILED_PRECONDITION`), sessions
are capped at 12 hours, a fresh runtime re-downloads the dataset, and the OAuth
client used for MCP access needs re-sign-in every 7 days while its consent
screen is in *Testing* status. Access requires a one-time Google Cloud OAuth
client created by the user; secrets live only in environment variables, never
in this repository. No user media leaves the machine — only the public RDD2022
dataset and model weights move through Colab.

## ADR-008 — Dataset rules live in one policy file

**Decision:** Every dataset-specific rule (target classes, per-source class map, excluded classes, split ratios, leakage grouping, output paths) lives in `configs/dataset_policy.yaml`. `tools/dataset_pipeline/` contains no dataset-specific values.

**Reason:** The previous converters hard-coded RDD2022 paths and class names, so replacing the source meant editing code. A declarative policy makes a second dataset a configuration change, and makes every number in the report reproducible from one file whose hash is recorded in `meta.json`.

**Trade-off:** The policy schema must validate itself; a malformed or contradictory entry fails the run instead of being ignored.

## ADR-009 — The `others` class is dropped only when it is redundant

**Decision:** RDDC2024-ID's `others` boxes are dropped only when each one is covered by a retained crack/pothole box (IoU ≥ 0.30 or ≥ 60% of its area). Images containing only `others` are excluded, not used as negatives. Images with a partially overlapping `others` box are excluded pending individual review, with annotated contact sheets and an editable CSV.

**Reason:** `others` is annotated damage the two-class model cannot express. Dropping it from an image with no other label would teach the model that visible damage is background, and treating such images as negatives would be worse.

**Trade-off:** 512 images that only contain `others` and 248 mixed images stay out of training. The mixed ones can be rescued through `--review` once a human decides.

## ADR-010 — Images without annotation files are excluded

**Decision:** The 1,947 images with no label file are excluded from the active dataset with reason `missing_annotation`.

**Reason:** Absence of an annotation file is not evidence of a damage-free road; the release simply does not label them. Using them as background would inject false negatives.

**Trade-off:** The dataset is smaller. The raw images remain untouched and can be annotated later.

## ADR-011 — Class share is measured by image-level presence

**Decision:** The split constraint applies to image-level class presence: the fraction of images in a split that contain at least one box of the class, with a maximum drift of 3 percentage points per class. Object/box-level share is reported separately but not constrained. If the constraints cannot be satisfied without splitting a leakage group, the run fails.

**Reason:** One image can hold many boxes of one class, so box share gives a single image disproportionate weight in a small split and is not what "does the test set look like the whole dataset" means for a detection task.

**Trade-off:** Box-level balance is not guaranteed. The generated report shows both numbers so the difference is visible.

## ADR-012 — Default split protocol is `p1_dhash`, not `p2_blocks_dhash`

**Decision:** Keep `p0_random`, `p1_dhash`, and `p2_blocks_dhash` defined and generated, but make `p1_dhash` the default. `p2_blocks_dhash` is attempted, rejected by the `max_group_images` guard, and documented with evidence instead of being relaxed.

**Reason:** Measured on the 5,852 kept images, only 556 pairs are within dHash ≤ 6; of those, 10 fall within ±25 stem indices, 7 share a 25-stem block, and the median index distance is 1,518. The release does not number frames in sequence order, so numeric blocks bridge the perceptual graph into one 4,962-image component. Splitting it would either leak massively or fail.

**Trade-off:** `p1_dhash` controls only perceptually near-identical images, so it is a lower bound on real same-video leakage. This limitation is stated wherever the splits are used.

## ADR-013 — Split lists are committed, media is not

**Decision:** Commit `splits/<source>/<protocol>/{train,val,test}.txt` plus `meta.json` (seed, protocol, policy fingerprint, dataset fingerprint, counts, per-split statistics). Keep archives, extracted images, labels, derived artifacts, and built datasets git-ignored.

**Reason:** The lists are small and make an evaluation reproducible without redistributing data whose license and size do not belong in Git. Filenames are numeric stems and carry no personal information.

**Trade-off:** A clone still needs the raw archive before it can rebuild the dataset; the committed lists prove which images were used, not what they look like.

## ADR-014 — Train the native five-class taxonomy, emit two classes

**Decision:** Training uses RDDC2024-ID's native classes (`longitudinal`, `lateral`, `alligator`, `pothole`, `others`). Predictions are merged back to `crack` (first three) and `pothole` before evaluation and before the application sees them. `others` is trained and then dropped. A class-wise NMS runs after the merge so overlapping crack subtypes do not duplicate; crack and pothole are never suppressed against each other.

**Reason:** The two-class target forces three visually different crack morphologies into one class, which may cost accuracy at training time even though the product only needs "crack". Keeping the native labels costs nothing and makes the taxonomy question a controlled experiment instead of an assumption. Dropping `others` from the output keeps the application contract unchanged.

**Trade-off:** A five-class model can confuse subtypes at inference. Measured on the v1 checkpoint, class confusion was only 2.2% of matched predictions, so the merge is not expected to dominate. The post-merge NMS adds a small amount of code that must be tested.

## ADR-015 — Diagnostics are automated; manual image review is not a gate

**Decision:** Dataset quality and model error claims come from `tools/experiments/` reports: split integrity, near-duplicate pairs, raw→built reconciliation, annotation geometry outliers, per-class TP/localisation/confusion/duplicate/background/FN counts, and a confidence sweep. Contact sheets exist as an optional convenience but are never required to proceed.

**Reason:** A single reviewer cannot inspect thousands of images consistently, and an unbounded "look at the errors" step has no exit criterion. Every claim in the report is a number that a second person can recompute from committed splits and a checkpoint.

**Trade-off:** The audit cannot detect damage that no annotator marked. The missing-label probe is therefore advisory: it flags unlabelled regions the model scores highly, and never converts them into labels.

## ADR-016 — The experiment record is the evidence; weights are artifacts

**Decision:** Each run writes `experiments/records/<id>.json` containing the full config, its hash, the git commit and dirty flag, timings, parameter count, weight size, and validation metrics. `experiments/summary.csv` is regenerated from those records. Weights, plots, and prediction dumps stay under `experiments/runs/` and are git-ignored.

**Reason:** Results must be auditable from a clone without transferring multi-gigabyte checkpoints. A failed run is recorded too, so a hypothesis is not silently retried forever.

**Trade-off:** Reproducing a number requires retraining or fetching the checkpoint from external storage. The record proves what was configured, not what the weights contain.

## ADR-017 — Selection on validation only; the test split is evaluated once

**Decision:** Model and hyperparameter selection uses the 921-image validation split. The 834-image test split is evaluated once, for the frozen final model, and is not used to pick between runs.

**Reason:** Reusing the test set to choose a model leaks it into the design and inflates the reported score. The measured baseline (`mAP50 = 0.264`) was obtained on this test split and stays comparable only if it is touched once more.

**Trade-off:** Validation noise (roughly 0.01–0.015 mAP50 at this size) limits how confidently small differences can be claimed. Differences below that floor are reported as ties.

## ADR-018 — Taxonomy and dataset size are separate experiments

**Decision:** `T1` changes only the class space, on exactly the same images and splits as the two-class dataset. `D1` adds the 1,219 audit-vetted `others`-only images to the **training split only**, on the same taxonomy as its reference run. The two are never combined in one step until each has been measured alone.

**Reason:** The two interventions have different explanations and different risks. Changing both at once would make a positive or negative result unassignable. The recovered images also only become valid labels in a five-class world, so they cannot be added to a two-class reference run at all.

**Trade-off:** One extra training run is needed to attribute the effect. The recovered images must be near-duplicate-checked against val/test (30 were blocked) so the addition does not leak.
