# RoadWatch Indonesia — OpenCode Documentation Kit

Dokumentasi ini menjadi sumber acuan untuk membangun MVP RoadWatch Indonesia secara lokal menggunakan OpenCode.

## Scope MVP

- Upload gambar jalan (JPG/JPEG/PNG).
- Upload video jalan (MP4) dan ekstraksi frame.
- Deteksi `crack` dan `pothole` menggunakan custom-trained YOLOv8 model.
- Menyimpan upload, job, dan hasil deteksi ke SQLite.
- Menyimpan media dan snapshot ke local filesystem.
- Dashboard riwayat deteksi dan ekspor CSV/PDF.
- Simulated RTSP CCTV dengan FFmpeg + MediaMTX sebagai fitur tambahan setelah alur upload stabil.

## Buka project di OpenCode

1. Ekstrak folder ini atau salin dokumennya ke root repository project.
2. Pastikan `AGENTS.md` dan `opencode.jsonc` berada di root repository.
3. Buka terminal di root repository.
4. Jalankan `opencode`.
5. Mulai dengan membaca `docs/OPENCODE_WORKFLOW.md`, lalu minta agent mengerjakan Phase 0 dan Phase 1 secara bertahap.

OpenCode membaca `AGENTS.md` sebagai instruksi project. `opencode.jsonc` mendaftarkan dokumen spesifikasi lain melalui properti `instructions`.

## Urutan dokumen

| Dokumen | Isi |
|---|---|
| `AGENTS.md` | Aturan kerja coding agent dan keputusan arsitektur yang tidak boleh berubah sembarangan. |
| `docs/PRD.md` | Masalah, pengguna, tujuan, scope, dan alur produk. |
| `docs/REQUIREMENTS.md` | Functional requirements, non-functional requirements, dan acceptance criteria. |
| `docs/ARCHITECTURE.md` | Diagram komponen, data flow, struktur folder, dan batas tanggung jawab. |
| `docs/DATA_MODEL.md` | Entitas, kolom, relasi, dan indeks SQLite. |
| `docs/API_CONTRACT.md` | Endpoint FastAPI, payload, status, dan format error. |
| `docs/TEST_PLAN.md` | Unit, integration, manual, dan acceptance testing. |
| `docs/IMPLEMENTATION_PLAN.md` | Tahapan implementasi yang aman untuk vibecoding. |
| `docs/OPENCODE_WORKFLOW.md` | Prompt siap pakai untuk OpenCode. |

## Keputusan teknologi

| Layer | Teknologi |
|---|---|
| Frontend | React + Vite + Tailwind CSS |
| Backend | FastAPI + Pydantic |
| AI | PyTorch + Ultralytics YOLOv8 |
| Image/video | OpenCV + FFmpeg |
| Database | SQLite + SQLAlchemy |
| Local media | Filesystem |
| Optional RTSP demo | MediaMTX |

## Catatan penting

- Project ini local-first. Tidak membutuhkan Supabase, PostgreSQL, Vercel, cloud storage, atau akun online.
- `best.pt` adalah model custom yang harus dilatih/fine-tune untuk kelas crack dan pothole. Model COCO default tidak memenuhi kebutuhan deteksi ini.
- Jangan commit `best.pt`, video besar, dataset, SQLite database runtime, `.env`, atau virtual environment.
- CCTV yang bisa dilihat publik belum tentu boleh diambil frame-nya, diproses otomatis, atau disimpan. Gunakan stream hanya jika ketentuan penyedia mengizinkan tujuan tersebut. Jangan bypass login atau mencari endpoint privat.
- Untuk MVP, gunakan file gambar/video yang kamu miliki atau dataset yang lisensinya mengizinkan penggunaan dan pemrosesan.
