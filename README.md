# RoadWatch Indonesia

A **local-first** web app for screening road damage from images and videos. It
draws bounding boxes for two classes — `crack` and `pothole` — using a
custom-trained YOLOv8 model, and stores every run in SQLite so results can be
reviewed, filtered, and exported.

Everything runs on one computer: no cloud services, no login, no data leaves
your machine. Detection output is a **screening aid**, not an inspection
certificate or a severity score.

> **Status:** image upload → detection, MP4 video processing, history with
> filters and detail, CSV export, and a dashboard are implemented.
> The optional simulated RTSP CCTV demo and PDF export are **on hold**.

---

## Quick start (Windows PowerShell)

### Prerequisites

- Python 3.11+ (developed and tested on 3.14, CPU-only)
- Node.js 18+ and npm
- Git

Open **two** terminals: one for the backend, one for the frontend.

### 1. Backend

```powershell
cd backend

# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies (CPU PyTorch is fine for the MVP)
pip install -r requirements.txt

# Create your local config from the template
Copy-Item ..\.env.example .env

# Put the trained weights here (git-ignored):
#   backend\models\best.pt  ->  models\best.pt from this folder

# Run the API on loopback only
uvicorn app.main:app --reload --port 8000
```

- Health: <http://127.0.0.1:8000/health>
- Interactive API docs: <http://127.0.0.1:8000/docs>

The database file and storage folders are created automatically on first
start.

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The frontend talks to `http://127.0.0.1:8000`
by default; override with `VITE_API_ORIGIN` if needed.

### macOS / Linux

Same steps, with these differences:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env
uvicorn app.main:app --reload --port 8000
```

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

The baseline model is fine-tuned on **RDD2022** (Road Damage Dataset 2022),
mapped to two classes: `crack` and `pothole`. Training happens on a temporary
Google Colab GPU, not on your machine. See
[`tools/train/README.md`](tools/train/README.md) and
[`docs/DATASET_RDD2022.md`](docs/DATASET_RDD2022.md).

**Important limitations** (also in `docs/DATASET_RDD2022.md` §6):

- RDD2022 has **no Indonesian coverage**. Metrics from it do **not** justify
  claims about Indonesian roads. A held-out Indonesian test set is still
  needed before reporting thesis-level metrics.
- RDD2022 is dashcam/phone/drone imagery; the app also handles uploaded media
  whose camera angle, height, lighting, and compression differ.
- Report only RDD2022 validation metrics, clearly labelled as such. Do not
  invent precision/recall/mAP numbers.

---

## What you can do

| Page | What it does |
|---|---|
| **Dashboard** | Upload / completed / failed counts, crack & pothole totals, five most recent runs, and system/model status. |
| **Upload** | Upload a JPG/JPEG/PNG (runs inference immediately) or an MP4 (queues a background job). Optional road name, city, lat/long, notes. |
| **Processing** | Polls a video job's status and progress. |
| **Result detail** | Shows the annotated image or processed video, per-frame detections, and safe media links. |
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
| `CONFIDENCE_THRESHOLD` | `0.25` | Minimum prediction confidence. |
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
tools/train/        Colab training pipeline
datasets/           RDD2022 conversion output (git-ignored)
```

---

## Testing

Backend (from `backend/`, with the venv active):

```powershell
pytest -q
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
- **Dataset gap:** see the RDD2022 limitations above. The model is evaluated on
  non-Indonesian imagery; do not overstate its real-world accuracy.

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
| [`docs/DATASET_RDD2022.md`](docs/DATASET_RDD2022.md) | Dataset source, license, mapping, limitations. |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Architecture decision records. |

## License

See [`LICENSE`](LICENSE). The RDD2022 dataset is distributed under its own
license (CC BY-SA 4.0 with attribution); see `docs/DATASET_RDD2022.md` §2
before redistributing data or derived weights.
