# API Contract — FastAPI

Base URL: `http://127.0.0.1:8000/api/v1`

All JSON responses use UTF-8. File endpoints use `multipart/form-data` where specified.

## 1. Health, model status, and dashboard

### `GET /health`

Response:

```json
{
  "status": "ok",
  "database": "ok",
  "model_available": true,
  "model_name": "best.pt"
}
```

If the model is missing, the service can still return HTTP 200 for health with `model_available: false`.

### `GET /dashboard`

Aggregate counters for the dashboard plus the five most recent runs.

Response `200`:

```json
{
  "uploads": 18,
  "jobs_completed": 17,
  "jobs_failed": 1,
  "crack_detections": 12,
  "pothole_detections": 5,
  "latest_jobs": [
    {
      "job_id": "e1ccf173-d43b-4f85-9518-df49d9ddaa16",
      "status": "completed",
      "created_at": "2026-12-03T08:05:57.000000Z",
      "error": null,
      "summary": {"total_detections": 1, "crack": 1, "pothole": 0},
      "upload": {"upload_id": 13, "original_filename": "road_demo_hd.mp4", "file_type": "video"}
    }
  ]
}
```

`latest_jobs` items use the same shape as `GET /history` items (section 4) and are ordered newest first; the array is empty when there are no runs. The example is illustrative — do not hardcode these values.

## 2. Image upload and inference

### `POST /uploads/image`

Content type: `multipart/form-data`

Fields:
- `file` (required): JPG/JPEG/PNG.
- `road_name` (optional).
- `city` (optional).
- `latitude` (optional numeric).
- `longitude` (optional numeric).
- `notes` (optional).

Response `201`:

```json
{
  "upload_id": 12,
  "job_id": "a8bcf2a4-1d9a-4a4b-87b3-83a50af6b75a",
  "status": "completed",
  "summary": {
    "total_detections": 2,
    "crack": 1,
    "pothole": 1
  },
  "original_media_url": "/media/uploads/images/example.jpg",
  "annotated_media_url": "/media/results/annotated_images/example_annotated.jpg",
  "detections": [
    {
      "id": 31,
      "class_label": "pothole",
      "confidence_score": 0.91,
      "bbox": {"x1": 80, "y1": 120, "x2": 240, "y2": 300},
      "frame_index": null,
      "timestamp_seconds": null
    }
  ]
}
```

The example is illustrative; do not hardcode these IDs or predictions.

## 3. Video upload and processing

### `POST /uploads/video`

Content type: `multipart/form-data`

Fields:
- `file` (required): MP4 or WebM (`video/mp4`, `video/webm`).
- `sampling_interval_seconds` (optional, default 1.0).
- `confidence_threshold` (optional, defaults from settings).
- Optional road metadata fields as for image upload.

Response `202`:

```json
{
  "upload_id": 13,
  "job_id": "e1ccf173-d43b-4f85-9518-df49d9ddaa16",
  "status": "queued"
}
```

### `GET /jobs/{job_id}`

Response `200`:

```json
{
  "job_id": "e1ccf173-d43b-4f85-9518-df49d9ddaa16",
  "status": "processing",
  "progress_percent": 45,
  "total_frames": 100,
  "processed_frames": 45,
  "summary": {
    "total_detections": 8,
    "crack": 5,
    "pothole": 3
  },
  "error": null
}
```

### `GET /jobs/{job_id}/detections`

Returns paginated detection records for the job.

Query parameters:
- `class_label` optional.
- `limit` default 100, max 500.
- `offset` default 0.

## 4. History

### `GET /history`

Query parameters:
- `file_type`: `image` or `video`.
- `status`: job status.
- `class_label`: `crack` or `pothole`.
- `date_from`, `date_to`: `YYYY-MM-DD` **local calendar dates**, inclusive, in the timezone of the machine running the backend. They filter `uploads.created_at`, which is stored in UTC, so each boundary is converted from local midnight to its UTC instant before comparison. A run made at 00:30 local therefore counts as that local day even when its UTC timestamp still says the previous day.
- `limit`, `offset`.

Response includes upload metadata, related job status, and detection summary. Do not return absolute filesystem paths.

All timestamps in responses are **aware UTC** (serialized with a `Z` suffix), so a browser converts them to local time correctly. Never send an offset-less timestamp: JavaScript reads it as local time and silently shifts it.

### `GET /history/{job_id}`

Returns upload metadata, job details, detections, and safe media URLs.

Video jobs also return `frame_width` and `frame_height`: the pixel size of the
**processed** frame that every `bbox` in `detections` refers to. Frames larger
than `VIDEO_MAX_SIDE` are downscaled before inference, so a client must scale
boxes by `frame_width`/`frame_height` — not the original video's dimensions —
to draw them over the video. Both fields are `null` for image jobs and for
video jobs processed before they were recorded.

## 5. Reports

### `GET /reports/detections.csv`

Query parameters may include `job_id`, `class_label`, `date_from`, and `date_to` (same local-calendar-day semantics as `GET /history`).

Response: `text/csv` attachment.

Cells are written as UTF-8 text. A user-supplied cell (road name, city, filename) that begins with `=`, `+`, `-`, `@`, a tab or a carriage return is prefixed with an apostrophe so spreadsheet software keeps it literal instead of evaluating it as a formula. Numbers and ordinary text are unchanged.

`uploaded_at` is an ISO-8601 timestamp with a `+00:00` offset. Never include absolute filesystem paths.

### `POST /reports/{job_id}/pdf`

Creates a PDF report for a job and returns the report ID and download URL. If PDF generation is not implemented in the first milestone, return a documented `501 FEATURE_NOT_IMPLEMENTED`; do not silently return CSV content under a PDF extension.

### `GET /reports/{report_id}/download`

Returns the generated report file.

## 6. Optional camera endpoints (P2)

### `GET /cameras`
### `POST /cameras`
### `GET /cameras/{camera_id}`
### `PATCH /cameras/{camera_id}`
### `DELETE /cameras/{camera_id}`

Camera creation must accept only configured source types and validated local/demo or explicitly approved stream targets. Do not accept arbitrary remote URLs by default. Never expose credentials in responses.

## 7. Error format

Use a consistent error response:

```json
{
  "error": {
    "code": "UNSUPPORTED_MEDIA_TYPE",
    "message": "Please upload a JPG, JPEG, or PNG image.",
    "details": null
  }
}
```

Suggested codes:

- `UNSUPPORTED_MEDIA_TYPE`
- `FILE_TOO_LARGE`
- `INVALID_MEDIA_FILE`
- `MODEL_NOT_AVAILABLE`
- `JOB_NOT_FOUND`
- `JOB_PROCESSING_FAILED`
- `STORAGE_ERROR`
- `INVALID_PARAMETER`
- `FEATURE_NOT_IMPLEMENTED`

Use appropriate HTTP status codes: 400/413/415/422 for validation, 404 for missing resources, 409 for invalid state, 500 for unexpected failures, 503 if required local dependency is unavailable.

## 8. Media serving

Serve media only through a controlled FastAPI route or a safely mounted static directory under the storage root. Do not accept a filesystem path from the frontend and return arbitrary files. Validate resolved paths remain within the configured storage root.
