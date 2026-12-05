# Test Plan

## 1. Test levels

### Unit tests

- File extension/MIME/size validation.
- Safe filename generation and storage path containment.
- Bounding-box normalization and validation.
- Class-name mapping (`crack`, `pothole`).
- Confidence threshold behavior.
- SQLite repository operations.
- CSV serialization and PDF report generation (when implemented).

### Integration tests

- FastAPI image upload → file storage → mocked or test model inference → SQLite persistence → response.
- Video upload → job creation → frame extraction fixture → detections persisted → job completed.
- Job failure path when video is corrupt or model inference raises an exception.
- History endpoint returns the right upload/job/detection relationships.
- Media serving rejects traversal paths.

### Frontend tests/manual checks

- Upload form accepts supported formats and rejects unsupported formats.
- Loading and error states are visible.
- Image result overlay and detection table match backend response.
- Video job progress and failed/completed states render correctly.
- History filters and report downloads work.

## 2. Test fixtures

Create a small, documented test fixture set:

- `tests/fixtures/images/valid_road.jpg`
- `tests/fixtures/images/corrupt.jpg`
- `tests/fixtures/videos/short_road.mp4`
- `tests/fixtures/videos/corrupt.mp4`

Only add fixtures that are licensed or owned by the project. Keep large datasets and production videos outside Git.

## 3. Model evaluation

Evaluate the model on a held-out test set, not on the same images used for training. Record:

- precision;
- recall;
- mAP@0.5;
- mAP@0.5:0.95;
- per-class metrics;
- confusion matrix;
- test-set source and license;
- inference hardware and image/video resolution.

For CCTV-like footage, include a separate evaluation slice with distant road surfaces, camera-angle variation, low light, shadows, rain, and compression artifacts when available.

Do not claim the model is suitable for all Indonesian roads based on a small or non-representative dataset.

## 4. Manual acceptance checklist

- [ ] Backend starts when the model file is present.
- [ ] Backend reports model unavailable when `best.pt` is missing.
- [ ] Frontend can reach the backend on the configured local URL.
- [ ] Valid image upload returns real predictions and an annotated image.
- [ ] Invalid image is rejected with a clear message.
- [ ] Valid MP4 or WebM creates a job and processing does not freeze health/status endpoints.
- [ ] A completed video shows its stored detections overlaid during playback, updating at the sampling interval, and clicking a detection row seeks the player.
- [ ] A video whose codec the browser cannot decode shows an explanation instead of a silent black player.
- [ ] Corrupt MP4 marks the job failed.
- [ ] Restart behavior for interrupted jobs is documented and understandable.
- [ ] History remains available after app restart because SQLite and media are persisted.
- [ ] CSV export fields match stored detections.
- [ ] No `.env`, model weights, local media, or runtime database are committed.
- [ ] RTSP demo, if enabled, is clearly labeled as simulation.

## 5. Suggested test commands

Use the actual commands added to the project. Suggested defaults:

Backend:

```bash
pytest -q
```

Frontend:

```bash
npm run lint
npm run build
```

If lint/test scripts are not configured yet, add them before relying on these commands.
