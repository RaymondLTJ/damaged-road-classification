# Product Requirements Document (PRD)

## 1. Product overview

**RoadWatch Indonesia** adalah aplikasi web lokal untuk membantu pengguna mengidentifikasi indikasi kerusakan permukaan jalan, khususnya retakan (`crack`) dan lubang (`pothole`), dari gambar dan video menggunakan Computer Vision berbasis custom-trained YOLOv8.

Aplikasi dibuka melalui browser pada komputer yang menjalankan backend dan frontend. Semua pemrosesan, database, dan file disimpan secara lokal. Aplikasi tidak memerlukan layanan cloud untuk MVP.

Mode input utama adalah upload gambar dan upload video. Simulated RTSP CCTV disediakan sebagai fitur demonstrasi opsional setelah pipeline gambar dan video stabil.

## 2. Problem statement

Inspeksi visual jalan dapat memerlukan waktu dan tenaga, terutama saat jumlah lokasi yang harus diperiksa banyak. Dokumentasi kerusakan dari gambar atau video juga dapat sulit ditelusuri jika tidak disimpan secara terstruktur.

RoadWatch membantu proses screening awal dengan:

- mendeteksi indikasi crack dan pothole dari media visual;
- menampilkan bounding box, label kelas, dan confidence score;
- menyimpan hasil analisis beserta sumber dan waktu pemrosesan;
- menyediakan riwayat dan laporan sebagai bahan pemeriksaan lanjutan.

Output sistem adalah **indikasi untuk membantu inspeksi**, bukan keputusan otomatis bahwa suatu jalan harus diperbaiki.

## 3. Goals

1. Pengguna dapat mengunggah gambar dan memperoleh hasil deteksi.
2. Pengguna dapat mengunggah video dan memproses frame secara berkala.
3. Hasil deteksi dapat ditinjau melalui gambar/video beranotasi.
4. Metadata proses dan hasil deteksi tersimpan di SQLite.
5. Pengguna dapat menelusuri riwayat dan mengekspor ringkasan CSV/PDF.
6. Sistem dapat mendemonstrasikan input stream RTSP lokal pada fase lanjutan.

## 4. Non-goals for MVP

- Akses otomatis ke seluruh CCTV Indonesia.
- CCTV discovery, network scanning, scraping, atau bypass autentikasi.
- Integrasi CCTV pemerintah/swasta tanpa sumber stream dan izin pemrosesan yang jelas.
- Deployment cloud, multi-tenant, atau akses publik melalui internet.
- Facial recognition, license-plate recognition, atau identifikasi orang.
- Penentuan koordinat persis kerusakan hanya dari koordinat CCTV.
- Prediksi kapan jalan akan rusak atau rekomendasi perbaikan otomatis.
- Penentuan severity otomatis berdasarkan confidence score.
- Training model di dalam aplikasi. Training dilakukan terpisah; aplikasi hanya menjalankan inference.

## 5. Target users

### Primary

- Mahasiswa/pengembang yang menguji model deteksi kerusakan jalan.
- Petugas atau inspektor yang meninjau hasil identifikasi visual.
- Penguji/dosen yang mengevaluasi alur aplikasi dan performa model.

### User profile for MVP

Single-user local application. Authentication dan role management tidak wajib. Jika multi-user diperlukan kelak, autentikasi harus dirancang terpisah.

## 6. Main user journeys

### Journey A — Image upload

1. Pengguna membuka halaman Upload.
2. Pengguna memilih gambar JPG/JPEG/PNG.
3. Pengguna memulai proses deteksi.
4. Backend memvalidasi file dan menjalankan YOLOv8.
5. Sistem menyimpan file asli, hasil anotasi, metadata, dan hasil deteksi.
6. Pengguna melihat hasil overlay dan ringkasan prediksi.

### Journey B — Video upload

1. Pengguna memilih file MP4 atau WebM.
2. Sistem memvalidasi ukuran, durasi, dan format video.
3. Pengguna menentukan sampling interval atau memakai default.
4. Backend mengekstrak frame dan menjalankan inference pada setiap frame terpilih.
5. Sistem menyimpan status job, jumlah frame yang diproses, snapshot terpilih, dan hasil deteksi per frame.
6. Pengguna melihat ringkasan video dan hasil deteksi, termasuk overlay pada pemutaran video yang mengikuti frame sampel.

### Journey C — Review history

1. Pengguna membuka halaman History.
2. Pengguna memfilter berdasarkan tanggal, tipe media, atau kelas kerusakan.
3. Pengguna membuka detail suatu proses.
4. Sistem menampilkan sumber media, status, waktu, dan hasil deteksi.

### Journey D — Simulated CCTV (optional)

1. Pengguna memilih kamera demo yang telah dikonfigurasi secara lokal.
2. Sistem membaca RTSP stream dari MediaMTX atau sumber lokal yang diizinkan.
3. Sistem mengambil frame pada interval tertentu dan menjalankan inference.
4. Hasil ditampilkan sebagai demo monitoring; kamera diberi label `SIMULATION`.

## 7. Functional overview

- Local dashboard dengan jumlah upload, job selesai/gagal, dan jumlah deteksi per kelas.
- Image upload dan image inference.
- Video upload, frame extraction, dan video inference.
- Detection overlay dengan bounding box, label, dan confidence.
- Riwayat upload/job dan detail deteksi.
- CSV/PDF export.
- Camera configuration dan simulated RTSP sebagai optional phase.

## 8. Model behavior

- Model harus merupakan custom-trained/fine-tuned model dengan kelas `crack` dan `pothole`.
- Model file default: `backend/models/best.pt`, dapat dioverride melalui environment variable.
- Jika model tidak ditemukan, API health tetap dapat melaporkan status aplikasi, tetapi endpoint inference harus mengembalikan error terstruktur `MODEL_NOT_AVAILABLE`.
- Confidence score adalah keyakinan prediksi model. Confidence bukan severity.
- Satu frame dapat menghasilkan nol atau lebih deteksi.
- Hasil per-frame disimpan; penggabungan deteksi lintas frame menjadi satu incident dapat ditambahkan di fase lanjutan.

## 9. Location behavior

- Untuk input manual, lokasi bersifat opsional dan dimasukkan oleh pengguna.
- Untuk kamera, simpan koordinat dan nama area kamera jika tersedia.
- Tanpa kalibrasi kamera, sistem hanya menyatakan lokasi kamera/coverage area, bukan titik pasti crack/pothole.
- Jangan membuat koordinat otomatis atau mengasumsikan EXIF/GPS tersedia.

## 10. Success metrics

- Image inference berhasil untuk file valid dan gagal dengan pesan jelas untuk file tidak valid.
- Video job dapat selesai atau gagal dengan status yang dapat dilihat pengguna.
- Hasil bounding box konsisten dengan output model.
- Seluruh proses memiliki riwayat dan dapat dibuka kembali.
- CSV/PDF berisi data yang sama dengan halaman detail.
- Model dievaluasi menggunakan test set terpisah yang mewakili kondisi kamera/footage target. Laporkan precision, recall, mAP50, mAP50-95, dan confusion matrix jika tersedia.

## 11. Assumptions and constraints

- Aplikasi dijalankan pada satu komputer untuk MVP.
- Pengguna menyediakan custom model dan file media yang sah digunakan.
- Performa inference tergantung CPU/GPU, ukuran model, resolusi, dan interval sampling.
- CCTV eksternal hanya digunakan jika sumber menyediakan akses yang sah dan ketentuannya mengizinkan automated processing.
- Aplikasi bukan pengganti inspeksi lapangan profesional.
