# Data Model — SQLite

## 1. Principles

- SQLite is sufficient for a single-user local MVP.
- SQLAlchemy manages schema and transactions.
- Media bytes are stored on disk; database stores relative paths and metadata only.
- Use UTC ISO timestamps in storage. Convert to local timezone in the UI.
- SQLite has no timezone type, so the ORM re-attaches UTC on read and the API always serializes an explicit UTC offset. Date-range filters take local calendar dates and convert each boundary to UTC before comparing (see `docs/API_CONTRACT.md` section 4).
- Use UUID strings or integer primary keys consistently. This spec uses integer IDs for simplicity.

## 2. Tables

### `uploads`

| Column | Type | Notes |
|---|---|---|
| id | INTEGER PK | Auto-increment |
| original_filename | TEXT | Sanitized display filename |
| stored_filename | TEXT | Generated unique filename |
| file_type | TEXT | `image` or `video` |
| mime_type | TEXT | Validated MIME type |
| file_path | TEXT | Relative path under storage root |
| file_size_bytes | INTEGER | Positive integer |
| road_name | TEXT NULL | Optional user-entered metadata |
| city | TEXT NULL | Optional |
| latitude | REAL NULL | Optional camera/scene reference only |
| longitude | REAL NULL | Optional camera/scene reference only |
| notes | TEXT NULL | Optional |
| created_at | DATETIME | UTC |

### `processing_jobs`

| Column | Type | Notes |
|---|---|---|
| id | TEXT PK | UUID job identifier |
| upload_id | INTEGER FK | References uploads.id |
| status | TEXT | `queued`, `processing`, `completed`, `failed`, `cancelled` |
| progress_percent | INTEGER | 0–100 |
| total_frames | INTEGER NULL | Video only |
| processed_frames | INTEGER | Default 0 |
| sampling_interval_seconds | REAL NULL | Video only |
| frame_width | INTEGER NULL | Video only: pixel width of the processed frame that `detections.bbox_*` refer to. Frames larger than `VIDEO_MAX_SIDE` are resized before inference. Null for image jobs and for video jobs processed before this field existed. |
| frame_height | INTEGER NULL | Video only: pixel height of the processed frame (same rules as `frame_width`). |
| confidence_threshold | REAL | 0–1 |
| model_name | TEXT NULL | Local model identifier/version |
| error_code | TEXT NULL | Machine-readable error |
| error_message | TEXT NULL | Safe user-facing message |
| annotated_path | TEXT NULL | Image jobs: relative path under storage root to the annotated result. Video jobs leave this null; per-frame results use `detections.snapshot_path`. |
| started_at | DATETIME NULL | UTC |
| completed_at | DATETIME NULL | UTC |
| created_at | DATETIME | UTC |

### `detections`

| Column | Type | Notes |
|---|---|---|
| id | INTEGER PK | Auto-increment |
| job_id | TEXT FK | References processing_jobs.id |
| class_label | TEXT | `crack` or `pothole` |
| confidence_score | REAL | 0–1 |
| bbox_x1 | REAL | Pixel coordinate |
| bbox_y1 | REAL | Pixel coordinate |
| bbox_x2 | REAL | Pixel coordinate |
| bbox_y2 | REAL | Pixel coordinate |
| frame_index | INTEGER NULL | Null for image |
| timestamp_seconds | REAL NULL | Null for image |
| snapshot_path | TEXT NULL | Relative path under storage root |
| created_at | DATETIME | UTC |

### `cameras` (P2 optional)

| Column | Type | Notes |
|---|---|---|
| id | INTEGER PK | Auto-increment |
| name | TEXT | Display name |
| source_type | TEXT | `local_demo` or `authorized_stream` |
| stream_url | TEXT | Local demo URL or protected configuration reference; do not return secrets to UI |
| road_name | TEXT NULL | Optional |
| city | TEXT NULL | Optional |
| latitude | REAL NULL | Camera coordinate, not exact damage coordinate |
| longitude | REAL NULL | Camera coordinate, not exact damage coordinate |
| is_enabled | BOOLEAN | Default true |
| created_at | DATETIME | UTC |

For a simple demo, consider keeping RTSP credentials in `.env` or a local secret configuration rather than plaintext database fields.

### `reports` (P1)

| Column | Type | Notes |
|---|---|---|
| id | INTEGER PK | Auto-increment |
| job_id | TEXT FK NULL | Optional report for one job |
| report_type | TEXT | `csv` or `pdf` |
| file_path | TEXT | Relative path under reports directory |
| created_at | DATETIME | UTC |

## 3. Relationships

```mermaid
erDiagram
    uploads ||--o{ processing_jobs : has
    processing_jobs ||--o{ detections : produces
    processing_jobs ||--o{ reports : exported_as
    cameras ||--o{ processing_jobs : optional_source
```

If camera-stream jobs are implemented, add nullable `camera_id` to `processing_jobs` and a foreign key to `cameras.id`. Do not add this column until the camera feature is implemented or the migration is needed.

## 4. Indexes

- `uploads.created_at`
- `uploads.file_type`
- `processing_jobs.status`
- `processing_jobs.created_at`
- `processing_jobs.upload_id`
- `detections.job_id`
- `detections.class_label`
- `detections.timestamp_seconds`

## 5. Data validation

- `confidence_score` must be between 0 and 1.
- `progress_percent` must be between 0 and 100.
- Bounding box coordinates must satisfy `x2 > x1` and `y2 > y1`.
- Latitude must be between -90 and 90; longitude between -180 and 180.
- `class_label` must match model class mapping. Unknown classes should be ignored or recorded as unsupported according to a documented policy; never silently relabel them.
- A report path and snapshot path must resolve inside the configured storage root.
