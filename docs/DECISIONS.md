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
