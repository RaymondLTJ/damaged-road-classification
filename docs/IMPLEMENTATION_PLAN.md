# Implementation Plan

Build in small vertical slices. Do not begin RTSP integration before the image and video upload workflows are proven.

## Phase 0 — Repository inspection and setup

Tasks:
- Inspect repository and existing code.
- Create frontend and backend folders only if missing.
- Add Python virtual environment instructions and frontend scripts.
- Add `.gitignore` and `.env.example`.
- Add FastAPI app with `/health` endpoint.
- Add React shell and verify it runs.

Exit criteria:
- Frontend opens on localhost.
- Backend health endpoint responds.
- No model or database dependency is required merely to start the app.

## Phase 1 — SQLite and storage foundation

Tasks:
- Configure SQLAlchemy and SQLite.
- Create `uploads`, `processing_jobs`, and `detections` models.
- Add schema initialization/migrations strategy.
- Add local storage service and path validation.

Exit criteria:
- Database initializes.
- A test upload metadata record can be saved and queried.
- Files are saved under the storage root only.

## Phase 2 — Image inference vertical slice

Tasks:
- Add model loader and model availability status.
- Add image validation.
- Add image upload endpoint.
- Run custom YOLO inference.
- Save annotated image and detection rows.
- Build upload UI and result detail view.

Exit criteria:
- One valid image can be uploaded, processed, persisted, and displayed end-to-end.
- Missing model and invalid image cases are handled.

## Phase 3 — Video processing

Tasks:
- Add MP4/WebM validation and metadata extraction.
- Add bounded local job manager.
- Extract frames by sampling interval.
- Run inference per selected frame.
- Persist progress and detections.
- Show job status in frontend.

Exit criteria:
- Short video completes without blocking health/status API.
- Failed/corrupt video gets a failed state and meaningful message.

## Phase 4 — History and reporting

Tasks:
- Build history filters and detail route.
- Add detection summary aggregations.
- Add CSV export.
- Add PDF export only after CSV works.

Exit criteria:
- Past results survive application restart.
- Exports match database records.

## Phase 5 — Dashboard polish and review workflow

Tasks:
- Add dashboard metrics.
- Add manual verification status if time allows.
- Improve empty/loading/error states.
- Add basic model settings display.

Exit criteria:
- A reviewer can understand the application without reading source code.

## Phase 6 — Optional simulated RTSP CCTV

Tasks:
- Install/run MediaMTX locally.
- Publish a permitted sample road video as an RTSP demo stream using FFmpeg.
- Add a camera configuration for the local demo path.
- Read frames and run inference at a configurable interval.
- Label all demo footage `SIMULATION`.

Exit criteria:
- A local simulated stream is processed end-to-end.
- Stream disconnection and reconnect behavior are visible.

## Phase 7 — Final quality checks

Tasks:
- Run backend tests and frontend build/lint.
- Verify clean setup from README.
- Verify no secrets or large binaries are tracked.
- Record limitations, model metrics, and demonstration steps.

Exit criteria:
- Another student can run the app by following the README.
