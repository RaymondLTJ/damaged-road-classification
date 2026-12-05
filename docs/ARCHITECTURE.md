# System Architecture

## 1. Architecture style

RoadWatch uses a **local monolith + separate frontend development server** for the MVP:

- React/Vite serves the UI locally.
- FastAPI exposes a local REST API.
- FastAPI coordinates inference and storage services.
- YOLOv8 runs in the same local Python environment as the API for the first version.
- SQLite stores metadata.
- Local filesystem stores uploaded media, annotated results, and reports.
- FFmpeg/OpenCV handle video. MediaMTX is optional for RTSP simulation.

No cloud infrastructure is required.

## 2. High-level component diagram

```mermaid
flowchart TD
    U[User] --> FE[React + Vite UI]
    FE -->|HTTP REST| API[FastAPI]
    API --> VAL[File validation]
    API --> DB[(SQLite via SQLAlchemy)]
    API --> FS[(Local media storage)]
    API --> JOB[Local video job manager]
    VAL --> PRE[Preprocessing service]
    PRE --> AI[YOLOv8 inference service]
    JOB --> FFMPEG[FFmpeg / OpenCV frame extraction]
    FFMPEG --> AI
    AI --> FS
    AI --> DB
    DB --> API
    FS --> API
    API --> FE

    MTX[MediaMTX - optional] -->|RTSP demo stream| CAM[Camera processing service]
    CAM --> AI
```

## 3. Image processing sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as React UI
    participant API as FastAPI
    participant Store as Local Storage
    participant AI as YOLOv8
    participant DB as SQLite

    User->>UI: Select image
    UI->>API: POST /api/v1/uploads/image
    API->>API: Validate extension, MIME, size, decode
    API->>Store: Save original file
    API->>AI: Run inference
    AI-->>API: Predictions + annotated image
    API->>Store: Save annotated image
    API->>DB: Save upload, job, detections
    API-->>UI: Return result summary and paths/URLs
    UI-->>User: Show overlay and detections
```

## 4. Video processing sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as React UI
    participant API as FastAPI
    participant Store as Local Storage
    participant Worker as Local Job Worker
    participant Video as FFmpeg/OpenCV
    participant AI as YOLOv8
    participant DB as SQLite

    User->>UI: Select MP4/WebM
    UI->>API: POST /api/v1/uploads/video
    API->>API: Validate file
    API->>Store: Save original video
    API->>DB: Create upload + queued job
    API-->>UI: Return job_id
    Worker->>DB: Mark job processing
    Worker->>Video: Extract sampled frames
    loop For each sampled frame
        Video-->>Worker: Frame
        Worker->>AI: Predict
        AI-->>Worker: Predictions + annotated frame
        Worker->>Store: Save selected snapshots
        Worker->>DB: Save detections + progress
    end
    Worker->>DB: Mark completed or failed
    UI->>API: GET /api/v1/jobs/{job_id}
    API-->>UI: Current status and progress
```

## 5. Backend layers

- `routes/`: HTTP request parsing, dependency injection, and response mapping only.
- `schemas/`: Pydantic request/response models.
- `models/`: SQLAlchemy database models.
- `repositories/`: database queries.
- `services/`: use cases, file persistence, inference, video jobs, reports.
- `core/`: settings, logging, path configuration, error definitions.

Do not run YOLO directly inside route functions. Routes call services.

## 6. Video job execution

For a single-user local MVP, use a bounded in-process worker or a dedicated local worker process. The API must return a `job_id` without waiting for an entire video to finish. Keep only one or a small configurable number of video jobs running concurrently to avoid exhausting RAM/VRAM.

Important limitations:

- An in-process worker loses queued/in-progress work if the application is stopped. This is acceptable for the MVP if surfaced in the UI and documented.
- Do not use FastAPI `BackgroundTasks` as a substitute for a durable distributed queue for long production workloads.
- A later improvement can use a separate worker process and a persistent job queue.

## 7. Local storage layout

```text
backend/storage/
  uploads/
    images/
    videos/
  results/
    annotated_images/
    annotated_frames/
  reports/
  temp/
```

Store relative paths in SQLite. Resolve paths against a configured storage root and reject any path that escapes that root. Clean temporary files after successful processing or according to a retention setting.

## 8. Frontend pages

- Dashboard: aggregate counts and latest jobs.
- Upload: image/video selection, validation, optional location metadata.
- Processing: job status and progress.
- Result detail: original media, annotated result, detection list.
- History: filter and open past jobs.
- Reports: export CSV/PDF.
- Cameras (P2): configured local/demo streams and connection state.
- Settings: model status, confidence threshold, sampling interval, storage usage.

## 9. Local networking

Default development addresses:

- Frontend: `http://localhost:5173`
- Backend: `http://127.0.0.1:8000`
- API docs: `http://127.0.0.1:8000/docs`
- SQLite: `backend/database/roadwatch.db`

Bind the backend to loopback (`127.0.0.1`) by default. Do not expose the API on `0.0.0.0` unless the user explicitly requests LAN access and security settings are reviewed.

## 10. RTSP simulation (optional)

- Use a road video file that the user owns or is permitted to process.
- Publish it to a local MediaMTX RTSP path using FFmpeg.
- Backend reads only the configured local demo RTSP source.
- Label it `SIMULATION` in UI and reports.
- Do not implement camera discovery or arbitrary public URL scraping.
- If external public CCTV is added, require a documented source, permitted processing use, and explicit configuration. Do not infer permission from a page being publicly viewable.

## 11. Failure handling

- Missing model: app health indicates `model_available: false`; inference returns `MODEL_NOT_AVAILABLE`.
- Invalid media: reject before creating an inference job.
- Video decode failure: mark job `failed` with error code and safe message.
- Disk full/write failure: stop processing safely; preserve job state if possible.
- Database unavailable/corrupt: return a clear backend error and log diagnostic details.
- Unexpected inference exception: mark job failed; do not return fabricated partial success.
