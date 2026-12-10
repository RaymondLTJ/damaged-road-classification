# RoadWatch Indonesia

A **local-first** web app for screening road damage from images and videos. It
draws bounding boxes for two classes — `crack` and `pothole` — using a
custom-trained YOLOv8 model, and stores every run in SQLite so results can be
reviewed, filtered, and exported.

Everything runs on one computer: no cloud services, no login, no data leaves
your machine. Detection output is a **screening aid**, not an inspection
certificate or a severity score.

> **Status:** image upload → detection, MP4/WebM video processing, history with
> filters and detail, CSV export, and a dashboard are implemented.
> The dataset preparation pipeline (`tools/dataset_pipeline/`) is rebuilt and
> produces a verified two-class dataset plus committed split lists.
> Training and a new `best.pt` are still pending; the optional simulated RTSP
> CCTV demo and PDF export are **on hold**.

---

## Quick start — run it on your computer (Windows PowerShell)

You need **two terminals**: one runs the backend (API + model), the other runs
the frontend (the web page you click on).

### Before you start

Check that the tools are installed. Type each command and expect a version
number, not an error:

```powershell
python --version    # 3.11 or newer
node --version      # 18 or newer
npm --version
```

- A GPU is **not** required. The backend runs on CPU; inference is slower but
  correct.
- Internet is only needed for `pip install` / `npm install`.
- Keep about 1 GB free for dependencies, plus space for your own media.

### Step 1 — Set up the backend (terminal 1)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item ..\.env.example .env
```

If PowerShell refuses to run the activation script, allow it for this window
only, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Place the trained weights at `backend\models\best.pt`. The file is git-ignored
and is **not** included in the repository.

### Step 2 — Start the API (still terminal 1)

```powershell
uvicorn app.main:app --reload --port 8000
```

Leave it running. Open these two URLs to confirm it works:

| URL | Expected |
|---|---|
| <http://127.0.0.1:8000/health> | `"status":"ok"`, `"model_available":true` |
| <http://127.0.0.1:8000/docs> | Interactive API docs |

If `/health` says `"model_available":false`, the weights file is missing —
inference will return `MODEL_NOT_AVAILABLE` instead of inventing detections.
The database (`backend/database/roadwatch.db`) and the storage folders are
created automatically on first start.

### Step 3 — Set up and start the frontend (terminal 2)

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173> (use `localhost`, not `127.0.0.1` — the dev server
binds to `localhost`). The page talks to `http://127.0.0.1:8000` by default.

To point it at a different backend port:

```powershell
$env:VITE_API_ORIGIN="http://127.0.0.1:8001"
npm run dev
```

### Step 4 — Try the app

1. The **Dashboard** should show `ok` and the model name.
2. **Upload** a JPG/JPEG/PNG → you land on the **Result detail** page with the
   annotated image and a detection table.
3. **Upload** an MP4 or WebM (max 250 MB, max 5 minutes) → you land on
   **Processing**, which polls job progress until the run completes or fails.
   On the result page, press play: detections are drawn over the video as it
   runs. They update once per sampled frame (your interval), not every frame,
   and clicking a detection row jumps to that moment.
4. Open **History** to filter and reopen any past run; **Reports** exports CSV.

Confidence in the table is the model's certainty, **not** damage severity.

### Stopping and restarting

Press `Ctrl+C` in each terminal. Your history survives a restart because it
lives in SQLite and on disk. A video job that was still running when the
backend stopped is marked `failed` on the next start (it is never shown as
“completed”).

To start over with an empty history, stop the backend and delete
`backend\database\roadwatch.db` (and optionally `backend\storage`).

### macOS / Linux

Same steps with these differences:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env
uvicorn app.main:app --reload --port 8000
```

### If something goes wrong

| Symptom | Fix |
|---|---|
| `python` / `npm` not recognised | Install Python 3.11+ (tick “Add to PATH”) or Node.js LTS, then reopen the terminal. |
| `Activate.ps1 cannot be loaded` | Run the `Set-ExecutionPolicy -Scope Process` command above. |
| Port 8000 already in use | Find it with `Get-NetTCPConnection -LocalPort 8000`, stop that process, or use `--port 8001` **and** set `VITE_API_ORIGIN` for the frontend. |
| “Cannot reach the backend” in the UI | The API terminal is not running, or the frontend points at the wrong port. |
| CORS error in the browser console | `FRONTEND_ORIGIN` in `backend\.env` must match the exact address you open (`http://localhost:5173`). Restart the backend after editing `.env`. |
| Page is blank at `127.0.0.1:5173` | Open `http://localhost:5173` instead (Vite binds `localhost`). |
| `model_available: false` | Copy the weights to `backend\models\best.pt`, then restart. |
| A video is greyed out in the file picker | Only `.mp4` and `.webm` are accepted. Convert other containers (e.g. `.mov`, `.mkv`) to MP4 first. |
| Video job ends `failed` | The container/codec could not be decoded. Re-export as MP4 (H.264) or WebM (VP8/VP9) and try again. |
| Upload rejected as too large | Defaults are 15 MB for images and 250 MB for video; change `MAX_IMAGE_SIZE_MB` / `MAX_VIDEO_SIZE_MB` in `backend\.env`. |

---

## The model (`best.pt`)

- Default path: `backend/models/best.pt` (override with `MODEL_PATH`).
- It is **git-ignored** — weights are never committed.
- If the file is **missing**, the app still starts. `/health` reports
  `model_available: false`, and inference returns a structured
  `MODEL_NOT_AVAILABLE` error. The app **never** substitutes a generic COCO
  model or fabricates detections.
- Only predictions whose labels are `crack` or `pothole` are stored. Any other
  class from the model is skipped and logged — never silently relabelled.
- **Confidence is not severity.** A high confidence means the model is sure it
  found a crack/pothole, not that the damage is severe.

### Where the weights come from

`backend/models/` is **empty**. The previous training pipeline, its datasets,
and the old weights were removed, so the app runs in the `model_unavailable`
state until you add a new `best.pt`. The dataset side of the rebuild exists
again (see the next section); training is still done separately, outside this
repository.

**Important limitations** for whatever weights you add:

- Report metrics only for the data they were actually measured on. Non-Indonesian
  imagery does **not** justify claims about Indonesian roads without a held-out
  Indonesian test set.
- Training imagery (dashcam/phone/drone) differs from uploaded media in camera
  angle, height, lighting, and compression.
- Do not invent precision/recall/mAP numbers.

---

## Preparing the training dataset

`tools/dataset_pipeline/` turns a raw road-damage archive into a validated
two-class YOLO dataset (`0=crack`, `1=pothole`) plus committed split lists. It
never trains a model and never modifies the raw files.

Every rule lives in `configs/dataset_policy.yaml`: target classes, the
per-source class mapping, which source classes are excluded, split ratios, the
leakage policy, and output paths. Supporting another dataset means adding a
source block and a class map, not editing the Python modules.

Stages: audit the raw data, triage images whose only annotations are excluded
classes, group images that must not be split apart, assign whole groups to
train/val/test, materialise the dataset with hard links, verify the result
independently, and render a report.

Run from the repository root with the backend virtualenv:

```powershell
backend\.venv\Scripts\python.exe -m tools.dataset_pipeline.cli all
```

| Output | Content |
|---|---|
| `datasets/rddc-id2024/yolo-rddc2024id/` | `dataset.yaml` plus hard-linked images/labels per split |
| `splits/rddc2024id/<protocol>/` | committed `train/val/test` filename lists and `meta.json` |
| `datasets/rddc-id2024/derived/` | audit index, triage CSV, review template, contact sheets |
| `docs/DATASET_RDDC2024ID.md` | generated report of every number above |

`datasets/` and the derived artifacts stay git-ignored. Only the split lists,
`meta.json`, the generated report, and the code are committed.

Current result for the RDDC2024-ID release: 9,048 raw images, 5,852 kept after
triage, and a default `p1_dhash` split of 4,097 / 921 / 834 images in
train/val/test. The report records every exclusion, defines the class-share
metric, and explains why the numeric-stem split protocol was rejected instead
of relaxed.

---

## What you can do

| Page | What it does |
|---|---|
| **Dashboard** | Upload / completed / failed counts, crack & pothole totals, five most recent runs, and system/model status. |
| **Upload** | Upload a JPG/JPEG/PNG (runs inference immediately) or an MP4/WebM (queues a background job). Optional road name, city, lat/long, notes. |
| **Processing** | Polls a video job's status and progress. |
| **Result detail** | Shows the annotated image, or the video with detections overlaid in sync with playback, plus the detection table and safe media links. |
| **History** | Filter by media type, status, class, and date range; open any run. |
| **Reports** | Download detections as CSV. |

---

## Configuration

Copy `.env.example` → `backend/.env` and edit as needed. The backend reads
`backend/.env`, and relative paths resolve against `backend/`.

| Variable | Default | Purpose |
|---|---|---|
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | Bind address (loopback by default). |
| `FRONTEND_ORIGIN` | `http://localhost:5173` | Allowed CORS origin. |
| `DATABASE_URL` | `sqlite:///./database/roadwatch.db` | SQLite location. |
| `STORAGE_ROOT` | `./storage` | Media root (uploads + results). |
| `MAX_IMAGE_SIZE_MB` | `15` | Image upload limit. |
| `MAX_VIDEO_SIZE_MB` | `250` | Video upload limit. |
| `MAX_VIDEO_DURATION_SECONDS` | `300` | Video duration limit. |
| `MODEL_PATH` | `./models/best.pt` | YOLO weights. |
| `CONFIDENCE_THRESHOLD` | `0.25` | Minimum prediction confidence. Re-measure it on the new validation split before reporting metrics. |
| `IMAGE_SIZE` | `640` | Inference image size. |
| `VIDEO_SAMPLING_INTERVAL_SECONDS` | `1.0` | One inference frame per second by default. |
| `VIDEO_MAX_SIDE` | `1280` | Downscale longer video side before inference. |
| `MAX_CONCURRENT_VIDEO_JOBS` | `1` | Bounded worker count. |
| `ENABLE_RTSP_DEMO` / `RTSP_DEMO_URL` | `false` / local URL | Reserved for the optional RTSP demo (not active). |

Never commit `backend/.env`, `best.pt`, datasets, the runtime `.db`, or local
media — `.gitignore` already covers them.

---

## How it works

```text
React (Vite, :5173)  ──HTTP──>  FastAPI (:8000)
                                  ├─ routes/        thin HTTP handlers
                                  ├─ services/      validation, inference, video jobs, storage
                                  ├─ repositories/  SQLAlchemy queries
                                  ├─ models/        SQLite tables
                                  └─ schemas/       Pydantic request/response
                       SQLite  <──┘
                       Filesystem (backend/storage)  <──┘
```

- **Image flow:** validate extension/MIME/size/decode → save original → run
  YOLO → save annotated image → persist upload, job, detections → return
  summary + media URLs.
- **Video flow:** validate → save → probe duration → create `queued` job →
  return `202` immediately. A single daemon worker thread samples frames
  (OpenCV), runs inference, saves only frames **with** detections, commits
  progress per frame, and marks the job `completed` or `failed`.
- **Restart behaviour:** jobs left `queued`/`processing` by a previous run are
  marked `failed` on startup, so the UI never shows a stuck job as if it were
  still running.

Media is served only through a controlled route that resolves paths inside
`STORAGE_ROOT`; the API never returns absolute filesystem paths.

---

## Project layout

```text
backend/
  app/
    core/           settings, errors, logging
    db.py           SQLAlchemy engine/session + init
    models/         uploads, processing_jobs, detections
    repositories/   query helpers (history, dashboard, detections, jobs)
    routes/         health, uploads, jobs, history, dashboard, reports, media
    schemas/        Pydantic models
    services/       image pipeline, inference, video probe/worker, storage
  models/best.pt    local weights (git-ignored)
  storage/          uploads/ results/ reports/ temp/ (git-ignored)
  database/         roadwatch.db (git-ignored)
  tests/            pytest suite
frontend/
  src/
    api/client.js   axios + media URL + error-envelope helpers
    components/     layout
    pages/          Dashboard, Upload, Processing, ResultDetail, History
docs/               PRD, requirements, architecture, data model, API contract, ...
configs/            dataset_policy.yaml (one place for every dataset rule)
tools/              dataset_pipeline/ (audit -> triage -> split -> build -> verify)
splits/             committed train/val/test filename lists per protocol
datasets/           raw archives, derived artifacts, built dataset (git-ignored)
```

---

## Testing

Backend (from `backend/`, with the venv active):

```powershell
pytest -q
```

Dataset pipeline (from the repository root):

```powershell
backend\.venv\Scripts\python.exe -m pytest tools\dataset_pipeline\tests -q
```

Frontend (from `frontend/`):

```powershell
npm run build     # production build; fails on compile errors
npm run dev       # manual checks in the browser
```

There is no frontend test runner configured yet; verify UI states manually
(loading, empty, success, error) against `docs/TEST_PLAN.md` §4.

---

## Known limitations

- **Single-user, local only.** No authentication, no multi-tenancy. The API
  binds to `127.0.0.1`; do not expose it on `0.0.0.0` without reviewing
  security.
- **Video jobs are in-process.** Stopping the backend interrupts a running
  job; on restart it is marked `failed` (never silently "completed").
- **RTSP / MediaMTX** is not wired up yet. When added, only explicitly
  configured local/demo or owner-approved sources are allowed — no CCTV
  discovery, scraping, network scanning, or auth bypass. Demo footage must be
  labelled `SIMULATION`.
- **PDF export** is not implemented; CSV is the supported export.
- **Exact damage geolocation** is out of scope. Camera coordinates identify
  the camera's coverage area, not the precise pothole location.
- **No face, plate, or person recognition** — this is not a surveillance tool.
- **No model bundled.** `backend/models/` is empty, so the app reports
  `model_unavailable` until you add weights. Do not present metrics for a model
  that is not in the repository.
- **Dataset leakage is modelled, not known.** RDDC2024-ID ships no video or
  sequence ids, so the default split links only perceptually near-identical
  images (dHash). That is a lower bound on real same-video leakage and should be
  described as such wherever the splits are used.

---

## Documentation

| Document | Contents |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Working rules and product decisions. |
| [`docs/PRD.md`](docs/PRD.md) | Problem, users, goals, scope, journeys. |
| [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md) | Functional / non-functional requirements + acceptance criteria. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Components, data flow, storage layout. |
| [`docs/DATA_MODEL.md`](docs/DATA_MODEL.md) | SQLite tables and relationships. |
| [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md) | Endpoints, payloads, error format. |
| [`docs/TEST_PLAN.md`](docs/TEST_PLAN.md) | Test strategy and manual checklist. |
| [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) | Phased build order. |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Architecture decision records. |
| [`docs/DATASET_RDDC2024ID.md`](docs/DATASET_RDDC2024ID.md) | Generated dataset report: audit, exclusions, splits, leakage checks. |

## License

See [`LICENSE`](LICENSE). No dataset or model weights are distributed with this
repository; the licenses of any data you add remain yours to check.
