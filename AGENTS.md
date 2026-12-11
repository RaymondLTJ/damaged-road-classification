# RoadWatch Indonesia — OpenCode Project Instructions

You are working on **RoadWatch Indonesia**, a local-first academic MVP for detecting road cracks and potholes from images and videos using a custom-trained YOLOv8 model.

## Product decisions (do not change without asking)

- The application runs locally on one computer. It is not a hosted/cloud product for this MVP.
- Frontend: React + Vite + Tailwind CSS.
- Backend: Python + FastAPI.
- AI: PyTorch + Ultralytics YOLO, loaded from a local model file such as `backend/models/best.pt`.
- Database: SQLite using SQLAlchemy.
- Media storage: local filesystem under `backend/storage/`; store paths and metadata in SQLite, never binary video/image blobs in the database.
- Main input modes: image upload (JPG/JPEG/PNG) and video upload (MP4/WebM; other formats only if tested).
- Additional/demo input mode: local simulated RTSP stream using FFmpeg + MediaMTX. This is optional and must not block image/video MVP delivery.
- No Supabase, PostgreSQL, AWS S3, Vercel, cloud deployment, or mandatory login/authentication in the MVP.
- Do not implement automatic discovery, scraping, authentication bypass, or access to private CCTV cameras.
- A third-party/public CCTV source may only be added when its owner explicitly provides a public stream/API and its terms permit automated viewing/processing. Public viewing does not automatically grant permission to extract, store, or process frames.

## Read these documents before implementation

1. `docs/PRD.md` — product scope and user flows.
2. `docs/REQUIREMENTS.md` — functional/non-functional requirements and acceptance criteria.
3. `docs/ARCHITECTURE.md` — components, data flow, local deployment.
4. `docs/DATA_MODEL.md` — SQLite schema and relationships.
5. `docs/API_CONTRACT.md` — API endpoints and request/response behavior.
6. `docs/TEST_PLAN.md` — test strategy and acceptance checks.
7. `docs/IMPLEMENTATION_PLAN.md` — implementation phases and task order.
8. `docs/OPENCODE_WORKFLOW.md` — recommended prompts and agent workflow.
9. `docs/EXPERIMENTS.md` — training experiment protocol, budget, and decision rules.

## Working rules

- Work incrementally. Implement only the phase or task explicitly requested. Do not scaffold the entire application in one pass unless asked.
- Before editing, inspect the existing repository and preserve working code. Do not overwrite files blindly.
- If the repository is empty, create the structure described in `docs/ARCHITECTURE.md`.
- First explain the planned files and approach briefly; then make changes.
- After changes, run relevant tests and report exact commands and results. Never claim a test passed unless it was run successfully.
- Do not invent dataset contents, model metrics, CCTV URLs, permissions, or location coordinates.
- If `best.pt` is missing, the backend should start in a clearly reported `model_unavailable` state for non-inference routes. Do not silently substitute a COCO model or pretend crack/pothole detection works.
- Make model path and inference settings configurable through environment variables.
- Keep AI inference code separate from HTTP route handlers.
- Keep database access in repository/service modules; do not scatter SQL queries through route handlers.
- Use Pydantic request/response schemas and SQLAlchemy models.
- Use `pathlib.Path` for filesystem paths. Sanitize upload filenames and generate server-side unique names.
- Validate MIME type and file extension, enforce configurable upload-size and video-duration limits, and write files only within the configured storage directory.
- Invoke FFmpeg with argument arrays (never shell string interpolation), timeouts, and checked return codes.
- Do not accept arbitrary remote URLs as input sources. For RTSP, use explicit local/demo configuration or an allowlist of trusted hosts. Never scan networks for cameras.
- Do not expose raw stream credentials in API responses, logs, frontend code, or SQLite plaintext fields.
- Use CORS restricted to the local frontend origin during development. Do not use wildcard origins with credentials.
- Do not add facial recognition, license-plate recognition, person identification, or unrelated surveillance features.
- Do not treat YOLO confidence as damage severity. Confidence indicates model prediction confidence, not physical severity.
- Exact damage geolocation is out of scope unless a validated calibration/geolocation method exists. Camera coordinates identify the camera/coverage area, not the exact pothole location.
- Use clear, beginner-friendly naming and comments where they clarify non-obvious logic. Avoid unnecessary abstractions and dependencies.

## Suggested commands

Commands may differ slightly depending on the environment. Update this section only after verifying the actual project scripts.

Backend (from `backend/`):

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend (from `frontend/`):

```bash
npm install
npm run dev
```

## Definition of done

A task is complete only when:

1. The requested behavior is implemented within the agreed scope.
2. Relevant validation and error states are handled.
3. Tests or manual verification are run and results are reported honestly.
4. No secrets, local media, model weights, virtual environments, or generated databases are accidentally committed.
5. Documentation is updated when routes, schema, environment variables, or user-facing behavior change.
