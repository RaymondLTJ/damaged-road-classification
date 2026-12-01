# Architecture Decision Records (ADR)

## ADR-001 — Local-first MVP

**Decision:** Run frontend, backend, database, AI inference, and media storage locally.

**Reason:** This is an academic prototype; local operation avoids cloud costs and keeps the project focused on computer vision and application integration.

**Trade-off:** Other users cannot access the app remotely by default; the app depends on the host computer being on.

## ADR-002 — SQLite instead of Supabase/PostgreSQL

**Decision:** Use SQLite with SQLAlchemy.

**Reason:** Single-user local use does not require a managed database. SQLite is simple to install and back up.

**Trade-off:** Not intended for many concurrent writers or multi-user deployment.

## ADR-003 — Local filesystem for media

**Decision:** Store originals, snapshots, annotated files, and reports on local disk; store only relative paths in SQLite.

**Reason:** Simpler than object storage for local-only use.

**Trade-off:** User must manage local disk capacity and backups.

## ADR-004 — Upload first, RTSP later

**Decision:** Image and video uploads are P0; simulated RTSP is P2.

**Reason:** Upload workflows are deterministic and easier to test. RTSP adds protocol, codec, reconnection, and stream lifecycle complexity.

**Trade-off:** Initial demo does not claim actual CCTV integration.

## ADR-005 — Public CCTV is not assumed reusable

**Decision:** No automatic public CCTV scraping or processing by default.

**Reason:** Public viewing does not necessarily grant permission for automated frame extraction, storage, or model processing.

**Trade-off:** External CCTV integration requires checking the provider's terms and obtaining the required authorization where applicable.

## ADR-006 — Confidence is not severity

**Decision:** Store confidence separately from any human severity assessment.

**Reason:** Model confidence expresses prediction certainty, not physical damage severity.

**Trade-off:** Automated severity classification is deferred until a defensible method and validation data exist.

## ADR-007 — Training runs on Google Colab, the application stays local

**Decision:** Train YOLOv8 on a Google Colab runtime driven through Google's
official Colab MCP server (`https://colaboratory.googleapis.com/mcp`), then
copy the resulting `best.pt` back to `backend/models/`. Inference, storage,
uploads and the API remain on the local machine.

**Reason:** The development machine is CPU-only and runs Python 3.14, for which
PyTorch wheels may not exist yet; a CPU baseline over 35,984 frames would take
days. Colab supplies a temporary GPU without installing anything locally, and
its runtime fetches the 13.3 GB RDD2022 archive directly from figshare, so no
dataset is uploaded from this machine. Training code lives in `tools/train/`
so a run stays reproducible outside Colab.

**Trade-off:** Training now depends on an external service. GPU capacity and
quota are unpublished and can deny a runtime (`FAILED_PRECONDITION`), sessions
are capped at 12 hours, a fresh runtime re-downloads the dataset, and the OAuth
client used for MCP access needs re-sign-in every 7 days while its consent
screen is in *Testing* status. Access requires a one-time Google Cloud OAuth
client created by the user; secrets live only in environment variables, never
in this repository. No user media leaves the machine — only the public RDD2022
dataset and model weights move through Colab.
