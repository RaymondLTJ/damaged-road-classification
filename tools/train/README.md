# Training on Google Colab (via the official Colab MCP server)

RoadWatch's app stays local, but **training** runs on a temporary Google Colab
GPU, driven through Google's official MCP server. See `docs/DECISIONS.md
ADR-007` for why.

| | Where it runs |
|---|---|
| Dataset download (13.3 GB), extraction, YOLO conversion | Colab runtime |
| YOLOv8 training | Colab runtime (GPU when quota allows) |
| `best.pt` after training | copied back to `backend/models/best.pt` (git-ignored via `*.pt`) |
| FastAPI, SQLite, uploads, inference | **your machine only** — no user media ever leaves it |

Nothing is installed on this machine: the local Python is 3.14 with no GPU, and
PyTorch wheels for it may not exist yet.

---

## 1. One-time Google setup (only step you must do yourself)

I cannot create credentials for your Google account. This is ~10 minutes, free,
and requires **no billing account**.

1. Open <https://console.cloud.google.com/> → **New project** (e.g.
   `roadwatch-training`) → wait for it to become the active project.
2. **APIs & Services → OAuth consent screen**
   - User type **External** → fill in App name and your email → **Save and
     continue**.
   - **Scopes → Add scope** → search and add
     `https://www.googleapis.com/auth/colaboratory`
     (plus `.../userinfo.email`) → **Save and continue**.
   - **Test users → Add users** → add your own Gmail address → **Save**.
3. **APIs & Services → Credentials → Create credentials → OAuth client ID**
   - Application type: **Desktop app** (not "Web application").
   - Name it `opencode-colab` → **Create** → **copy the Client ID and Client
     secret**.
4. Store the two values as environment variables (PowerShell):

   ```powershell
   setx COLAB_MCP_CLIENT_ID "PASTE_CLIENT_ID_HERE"
   setx COLAB_MCP_CLIENT_SECRET "PASTE_CLIENT_SECRET_HERE"
   ```

   Then **fully restart OpenCode** — it reads its environment at startup.
   Never paste these values into `opencode.jsonc` or any file in this repo
   (`.gitignore` covers `.env`, but env vars are safer still).

### Configuration (already in this repo)

`opencode.jsonc` contains the server definition with placeholders only:

```jsonc
"mcp": {
  "servers": {
    "colab": {
      "type": "remote",
      "url": "https://colaboratory.googleapis.com/mcp",
      "codemode": false,
      "oauth": {
        "client_id": "{env:COLAB_MCP_CLIENT_ID}",
        "client_secret": "{env:COLAB_MCP_CLIENT_SECRET}",
        "scope": "https://www.googleapis.com/auth/colaboratory"
      }
    }
  }
}
```

Google's endpoint supports OAuth discovery but **not** dynamic client
registration, which is exactly why a pre-registered client (step 3) is required.

---

## 2. What runs on the runtime

Three small scripts are uploaded to the runtime (via the `get_runtime` HTTP
proxy, `PUT /api/contents/<path>` — never base64 through a tool call):

```text
/content/roadwatch/tools/dataset/extract_rdd2022.py   # nested-ZIP extractor
/content/roadwatch/tools/dataset/rdd2022_to_yolo.py   # VOC -> YOLO converter
/content/roadwatch/tools/train/colab_pipeline.py      # the step runner below
```

Then each step is one small call, sized to fit the MCP `execute_code` 600 s
limit:

| Command | Purpose |
|---|---|
| `python colab_pipeline.py fetch` | download the figshare archive, **verify MD5** before trusting it; resumes partial downloads |
| `python colab_pipeline.py build` | extract `train/` + convert to YOLO (hard-links, so no extra disk) |
| `python colab_pipeline.py deps` | `pip install ultralytics`, print torch/CUDA/device |
| `python colab_pipeline.py train` | start training **in the background**, write `train.log` + `train.pid` |
| `python colab_pipeline.py status` | state, latest `results.csv` metrics, log tail — returns in seconds |
| `python colab_pipeline.py stop` | gracefully stop training at epoch boundary (SIGINT) |
| `python colab_pipeline.py collect` | copy `best.pt` out, print size/MD5 + final metrics |
| `python colab_pipeline.py fetch-id` | download RDDC2024-ID from Google Drive |
| `python colab_pipeline.py build-id` | convert RDDC2024-ID 5-class → 2-class |

`status` returning quickly is the point: training keeps running while we poll,
so nothing is ever blocked on the 600 s cutoff.

### RDDC2024-ID pipeline (Indonesian data)

The B-lite fine-tuning path starts from the repo's `best.pt` (2-class smoke
test, trained on RDD2022) and fine-tunes on RDDC2024-ID (9k+ Indonesian
images). Class policy: RDDC2024-ID classes 0,1,2 (crack types) → `crack`
(class 0); class 3 (pothole) → `pothole` (class 1); class 4 (Other) is
skipped by design. Split policy: **dHash near-duplicate groups** (default
Hamming threshold 6) never straddle train/val/test, then groups are assigned
70/15/15, so adjacent survey frames are not split across splits.

First run only (downloads and converts RDDC2024-ID):

```bash
python colab_pipeline.py fetch-id   # downloads from Google Drive
python colab_pipeline.py build-id   # 5-class -> 2-class conversion
```

The repository converter sorts image filenames before constructing hash groups
and records that order in `manifest.json`. The self-contained training notebook
uses the same ordering. This is required because filesystem `glob()` order is
not stable across runtime sessions, and image indices feed the seeded split.
The previous E0/E1/E0b metrics were produced before this fix; do not use them as
comparisons to a post-fix split. E0b's notebook run is namespaced
`roadwatch-id-e0b-sorted-v1` so the clean rebaseline cannot resume or overwrite
the historical `roadwatch-id-e0b` run.

Then train (example: 40 epochs on RDDC2024-ID, with checkpoint backups every
5 epochs):

```bash
python colab_pipeline.py train --dataset rddc2024id --epochs 40 \
    --model yolov8n --resume --backup-every 5
```

Resume after disconnect: re-run setup + `train --resume`; ultralytics loads
the latest `last.pt` from the run directory (or from Drive checkpoints saved
with `--backup-every`). RDDC2024-ID defaults: `--split-mode hash`,
`--train-ratio 0.7`, `--val-ratio 0.15`, `--hash-threshold 6`,
`--seed 20240624`.

`yolov8n.pt` is the **COCO-pretrained starting point for fine-tuning only** —
it is never used for inference. The artifact RoadWatch ships is our trained
`best.pt`. For training from scratch instead, pass `--model yolov8n.yaml`.

---

## 3. Manual fallback (no MCP needed)

### Recommended: self-contained notebook

Open `tools/train/RoadWatch_Colab_Training.ipynb` in
<https://colab.research.google.com/> and set **Runtime → Change runtime type →
T4 GPU**. It is self-contained (no repo clone): it downloads RDDC2024-ID,
converts 5 classes to 2, builds a dHash-grouped 70/15/15 split, fine-tunes with
Drive checkpoint backups, evaluates on the held-out test split, runs a free
**error analysis** that splits failures into miss / localization /
class-confusion / false-positive buckets, runs a free **label statistics** pass
(box size at the model input, loose region boxes, overlapping labels, frame
coverage), and exports `best.pt` + metrics.

Run both free cells **before** choosing the next experiment. They cost no GPU
and say whether resolution, domain pre-training or the annotation itself is the
limit, instead of guessing.

#### Experiment presets (cell 2)

Set one knob in cell 2 to switch between experiments — the preset overwrites
only the values it names, then namespaces the run so runs never overwrite each
other in Drive (`roadwatch-id-e1`, `roadwatch-id-e2`, ...). The corrected E0b
baseline runs under `roadwatch-id-e0b-sorted-v1`:

| `PRESET` | What it tests | Config |
|---|---|---|
| `"E0b"` | what is a clean, defensible baseline? | 50 ep, 640, `adamw` + `lr0 0.001`, early stop `patience 15`, base COCO `yolov8n.pt` — **historical run; rebaseline as `E0b-sorted-v1`** |
| `None` | use the manual knobs above | 40 ep, 640, base = whatever `BASE_WEIGHTS` resolves to |
| `"E1"` | is it just undertrained? | 100 ep, 640, `cos_lr`, base COCO `yolov8n.pt` — **did not beat the baseline** |
| `"E6"` | is E0's 2-epoch base the limit? | E0's config verbatim, base **YOLO12s trained on RDD2022** |
| `"E2"` | do thin cracks survive 640? | 40 ep, **960**, `batch 8`, base = **rebase onto the E6/E0b winner first** |
| `"E3"` | is the model too small? | 60 ep, 640, **`yolov8s`**, `batch 8` |
| `"E4"` | free data as negatives | + **the 1,947 unlabeled images** |
| `"E5"` | is the test number honest? | **+ dHash threshold 10** |

**Run order: E0b first, then the two free cells (error analysis, label
statistics), then E6 and E2 on whichever base wins**, then E4/E5. If the label
statistics show mostly tiny targets or loose region boxes, **skip E2**: higher
resolution cannot repair a definition of "object" that the labels never fixed.

**E0 is not a usable baseline.** Its `BASE_WEIGHTS="auto"` resolved to a
2-epoch smoke-test checkpoint and its `optimizer="auto"` discarded `lr0`, so
neither the starting weights nor the learning rate were recorded. E0b replaces
it with an official COCO base and an explicit optimizer; compare new runs to
E0b, never to E0.

`lr0` is **inert while `optimizer="auto"`**: ultralytics ignores it entirely and
picks its own rate (AdamW, ≈0.00167). E0 and E1 both trained at that rate — E1's
`lr0 0.01` never took effect. E0b sets `OPTIMIZER="adamw"`, so `lr0 0.001` really
applies there; that is a deliberate change, which is why E0b is a new baseline
and not a rerun of E0.

**Runtimes differ between runs:** E0 ran on a **T4** (114.1 s/epoch) and E1 on
an **L4** (48.9 s/epoch) — 2.33× apart. All estimates below assume the **L4**;
the same preset on a T4 takes ~2.3× longer.

Baseline: **40 epochs ≈ 76 min on a T4 (≈114 s/epoch)**, ≈32 min on an L4.
E6 uses YOLO12s, measured at **23.5 GFLOPs vs yolov8n's 8.9 at `imgsz 640`
(2.64×)**, so budget roughly **~1.4 h on an L4**. Check the pace after epoch 1
and correct the forecast. Full rationale, dataset counts, and the results table
live in `docs/MODEL_IMPROVEMENTS.md`.

**E6 downloads its base from Hugging Face** on first use (19 MB, MIT licence,
then cached in Drive), and needs `ALLOW_FOREIGN_BASE=True` — which the preset
sets — because that model has 5 road-damage classes rather than our 2.
Ultralytics rebuilds the detection head, so only the backbone and neck weights
transfer. The model card publishes **no metrics**, so E6's result must be
measured on our held-out split before any claim is made about it.

**Weigh the inference cost first:** YOLO12s is **2.64× yolov8n's compute** at
`imgsz 640` (23.5 vs 8.9 GFLOPs), and the RoadWatch backend is **CPU-only**
(`torch+cpu` in `backend/.venv`, running on the i7-1355U). Training speed on an
L4 says nothing about how the app feels locally — check inference latency before
promoting E6's weights to `backend/models/best.pt`.

Only run **E4 after inspecting a sample** of the unlabeled images — some may be
unlabeled damage, and treating those as negatives would teach the model to miss
damage.

### CLI fallback

If MCP auth fails, the identical steps work with the three scripts uploaded to
a plain notebook: run the `colab_pipeline.py` commands above in cells. Only
`status`/`collect`/`stop` would need re-running by hand.

`tools/train/RoadWatch_Training.ipynb` is the older step-by-step notebook; it
still works but the self-contained notebook above is preferred.

---

## 4. After training

1. `collect` prints the path, size and MD5 of `best.pt`.
2. Download it into `backend/models/best.pt` (already covered by `*.pt` in
   `.gitignore` — weights are never committed).
3. **If `imgsz` changed, set `IMAGE_SIZE` in `backend/.env` to match.** Serving
   a 960-trained model at 640 throws the gain away.
4. Record the run in the results table in `docs/MODEL_IMPROVEMENTS.md` — only
   measured values, copied from the run's `<NAME>_metrics.json`.
5. Report metrics as **RDD2022 val metrics only**. They are not a held-out
   Indonesian test set (`docs/DATASET_RDD2022.md §6.5`), and confidence is not
   severity (`AGENTS.md`). RDDC2024-ID metrics should be reported separately as
   held-out Indonesian test-set metrics (`mAP50`, `mAP50-95`, per-class AP,
   confusion matrix).
6. Keep the previous weights until the new model beats it **on the same split
   and seed** — otherwise the comparison is meaningless.

## 5. Limits and risks

| Risk | Behaviour |
|---|---|
| GPU quota / no capacity | `create_runtime` returns `FAILED_PRECONDITION`; I retry another spec, reuse a runtime, or report back |
| Session length | ≤12 h per Colab session; the smoke test is minutes |
| Idle disconnect | avoided — polling keeps the runtime busy |
| Fresh runtime = empty disk | the 13.3 GB archive is re-downloaded and MD5-checked each time (Colab's network, not yours) |
| OAuth refresh token | expires after 7 days in *Testing* status (see §1) |
| Dataset license | RDDC2024-ID: MIT license; RDD2022: CC BY-SA 4.0 + attribution |
| Checkpoint backup consumes Drive space | set `--backup-every 0` to disable if needed |

## 6. Tests

```bash
python tools/dataset/test_extract_rdd2022.py   # layout, test/ skip, traversal guard
python tools/dataset/test_rdd2022_to_yolo.py   # class map, box maths, split policy
python tools/dataset/test_rddc2024id_to_yolo.py   # class map, box maths, split policy for RDDC2024-ID
python tools/train/test_colab_pipeline.py      # checksums, metric parsing, failure exits
```