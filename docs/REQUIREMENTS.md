# Software Requirements Specification

## 1. Functional requirements

Priority: **P0** = required for MVP; **P1** = important after core; **P2** = optional enhancement.

| ID | Priority | Requirement |
|---|---|---|
| FR-001 | P0 | User can upload JPG, JPEG, or PNG images. |
| FR-002 | P0 | Backend validates extension, content type, file size, and decodability before processing. |
| FR-003 | P0 | Backend runs the configured custom YOLO model on a valid image. |
| FR-004 | P0 | System returns class label, confidence score, and bounding-box coordinates for each prediction. |
| FR-005 | P0 | System saves the original image and an annotated result image locally. |
| FR-006 | P0 | User can upload MP4 or WebM video within configured size and duration limits. |
| FR-007 | P0 | Backend extracts frames at a configurable interval and processes each selected frame. |
| FR-008 | P0 | Video processing has persistent job status: queued, processing, completed, or failed. |
| FR-009 | P0 | User can view processing progress or latest job status. |
| FR-010 | P0 | System stores upload metadata, job metadata, and per-frame detections in SQLite. |
| FR-011 | P0 | User can view upload/job history and open a detail page. |
| FR-012 | P0 | User can filter history by media type, status, class, and date range. |
| FR-013 | P0 | User can export detection results to CSV. |
| FR-014 | P1 | User can export a formatted PDF report. |
| FR-015 | P1 | Dashboard displays totals for uploads, completed jobs, failures, crack detections, and pothole detections. |
| FR-016 | P1 | User can optionally attach a road name, city/area, latitude, longitude, and notes to an upload. |
| FR-017 | P1 | User can manually mark a result as verified, rejected, or pending review. |
| FR-018 | P2 | User can configure a local simulated RTSP camera source. |
| FR-019 | P2 | System can sample frames from an approved local RTSP stream. |
| FR-020 | P2 | Camera page clearly labels demo sources as `SIMULATION`. |

## 2. Non-functional requirements

| ID | Category | Requirement |
|---|---|---|
| NFR-001 | Local-first | Core features must work without cloud services. Internet is only needed for initial package/model/dataset acquisition unless user configures an external stream. |
| NFR-002 | Performance | Image inference should return when the local model finishes; do not promise a fixed latency across hardware. |
| NFR-003 | Video processing | Video processing must not block the API server from responding to health/status requests. |
| NFR-004 | Reliability | Video jobs must expose failures and preserve enough state for the UI to show what happened. |
| NFR-005 | Storage | Media files must be stored on disk; SQLite stores paths and metadata, not media blobs. |
| NFR-006 | Security | Filenames are generated server-side and user-provided paths are never trusted. |
| NFR-007 | Security | Uploaded files are restricted to configured storage directories; path traversal must be prevented. |
| NFR-008 | Security | FFmpeg is invoked with argument arrays, timeout, and return-code checking; never interpolate user input into shell commands. |
| NFR-009 | Privacy | Do not perform face recognition, plate recognition, or person identification. |
| NFR-010 | Privacy | Do not store third-party CCTV footage unless the source terms and permission allow it. |
| NFR-011 | Maintainability | Inference, preprocessing, persistence, and HTTP routes must be separate modules. |
| NFR-012 | Compatibility | Primary development environment is Windows 10/11 64-bit; avoid OS-specific paths in application logic. |
| NFR-013 | Usability | UI must show clear loading, empty, success, and error states. |
| NFR-014 | Observability | Backend logs include job ID and error context but never secrets or full credential-bearing stream URLs. |

## 3. Input constraints (initial defaults; configurable)

- Image formats: `.jpg`, `.jpeg`, `.png`.
- Video formats: `.mp4` and `.webm`. WebM is accepted because the OpenCV build
  in `backend/.venv` was verified to decode VP8/VP9 (the containers browsers
  produce); any other container/codec is rejected until tested the same way.
- Default max image size: 15 MB.
- Default max video size: 250 MB.
- Default max video duration: 5 minutes.
- Default inference confidence threshold: 0.25; configurable. Re-measure this
  on the new validation split once a new model exists.
- Default video sampling interval: 1 frame per second; configurable.
- Default maximum video processing resolution: 1280 px on the longer side; configurable.
- These are project defaults, not universal technical limits. Adjust after testing on the target machine.

## 4. Detection output requirements

Each prediction record should include:

- `class_label`: normalized lowercase class name (`crack` or `pothole`).
- `confidence_score`: float between 0 and 1.
- `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2`: pixel coordinates in the source frame or image coordinate space; document which convention is used.
- `frame_index`: nullable for still images.
- `timestamp_seconds`: nullable for still images; seconds from start of video for video.
- `snapshot_path`: optional path to annotated crop/frame stored locally.
- `model_name` or `model_version` when available.

Do not store severity as a derived value from confidence. For MVP, severity can be omitted or added later as a human-entered assessment with documented criteria.

## 5. Acceptance criteria

### Image flow

- Given a supported and decodable image, when the user starts inference, then a result record is created and the annotated image is viewable.
- Given an unsupported or corrupt image, then no inference is run and the API returns a validation error.
- Given the model file is missing, then the UI displays that the model is unavailable and does not fabricate detections.

### Video flow

- Given a valid MP4 or WebM video, when processing starts, then a job ID is returned promptly and the job status can be polled.
- While processing, status is `processing` and frame progress is updated where practical.
- When processing finishes, the job is `completed`, frame count is recorded, and detections are queryable.
- A completed video can be reviewed with its stored detections overlaid on playback, synced to the sampled frames (not per-frame tracking); clicking a detection seeks the player to that moment.
- If FFmpeg/OpenCV cannot decode the video, the job becomes `failed` with a safe, actionable error.

### History and report

- Each upload and job appears in history.
- Opening a history item returns its detections and file references.
- CSV export includes the agreed detection fields and does not expose absolute machine paths.

### Optional RTSP

- Only explicitly configured local/demo or approved sources can be processed.
- Invalid or unreachable streams show a clear connection error.
- The UI labels simulated sources clearly.

## 6. Out of scope

- Production multi-user authorization.
- Remote access over the public internet.
- Cloud deployment and cloud object storage.
- Automatic CCTV discovery or unrestricted user-supplied remote URL fetching.
- Automatic road repair prioritization or engineering severity certification.
