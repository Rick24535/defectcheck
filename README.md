# DefectCheck

**Python 3.11+** | **Lisensi [MIT](LICENSE)** | **CI:** [`.github/workflows/tests.yml`](.github/workflows/tests.yml)

Aplikasi web lokal untuk inspeksi defek otomatis *end-to-end* berbasis **Flask**, **Ultralytics YOLO**, dan akselerator opsional **Rust FFI** (`ctypes`). Mencakup unggah video/gambar, ekstraksi frame, anotasi *bounding box* bawaan, split & augmentasi dataset, training model YOLO, inferensi *real-time*, dan dashboard telemetri.

> **Catatan penting:** Repo ini **hanya memuat kode sumber dan test** — tidak memuat dataset gambar, label produksi, bobot model (`.pt`/`.onnx`/`.engine`), maupun log pengguna. Folder `datasets/`, `storage/`, `models/`, dan `logs/` sengaja disediakan kosong (`.gitkeep`) dan terisi saat aplikasi dipakai.

## Apa yang Dilakukan Aplikasi

1. **Wizard Dataset & Training (6 langkah):**
   - Unggah video/gambar mentah atau impor arsip `.zip` format YOLO/Label Studio, dengan dukungan *undo* unggahan terakhir.
   - Ekstraksi frame otomatis dari video ke folder dataset mentah.
   - Anotasi *bounding box* langsung di browser lewat halaman `/labeling` (termasuk *auto-predict* opsional memakai model terlatih).
   - Validasi label, backup dataset, augmentasi citra & *bounding box* (rotasi, flip, blur, noise, gamma, CLAHE, RGB shift, cutout), serta split `train`/`val`/`test` per grup sumber agar frame dari video yang sama tidak bocor antar-split.
   - Training YOLO di latar belakang (`src/train.py`) dengan log *streaming* SSE dan validasi hyperparameter.
   - Manajemen model: melihat metrik dari `results.csv`, deploy bobot ke inferensi, ekspor format (opsional), atau menghapus run.
2. **Inferensi Live (`/inference`):** Deteksi defek dari kamera/webcam, gambar unggahan, atau video (diputar mengikuti FPS asli) melalui stream MJPEG, dengan pencatatan log CSV per *event* deteksi dan rotasi otomatis pada 5 MB.
3. **Dashboard Telemetri (`/dashboard`):** Ringkasan statistik deteksi, distribusi kelas defek, dan frekuensi deteksi dari log CSV.

Konvensi dataset: subfolder bernama `Normal/` diperlakukan sebagai *baseline* tanpa defek (tanpa *bounding box*; saat split, labelnya dikosongkan sebagai *background*). Setiap subfolder defek lain merepresentasikan satu kelas dan `class_id`-nya dipetakan ulang otomatis saat split.

## Tangkapan Layar

Tangkapan layar antarmuka (tema terang, tema gelap, dan halaman anotasi) menyusul.

## Arsitektur & Modul

Backend dibangun di atas Flask dengan pemisahan blueprint per domain, engine inferensi terpisah, dan jembatan FFI Rust opsional:

| Modul | Peran |
| --- | --- |
| `src/app.py` | Entry point server Flask (`127.0.0.1:5000`), registrasi blueprint, security headers, CSRF origin check, dan statistik dashboard |
| `src/core.py` | Konfigurasi path, state runtime (model, realtime, training), validasi path aman (`is_safe_name`, `get_safe_subpath`), dan cache indeks dataset |
| `src/inference_routes.py` | Blueprint inferensi: kontrol kamera/video/gambar, stream MJPEG, threshold, dan manajemen log CSV |
| `src/inference_engine.py` | Loop inferensi real-time, penangkapan kamera, fallback CUDA → CPU, dan penulisan/rotasi log deteksi |
| `src/training_routes.py` | Blueprint training: validasi hyperparameter, start/stop proses training, dan streaming log SSE |
| `src/models_routes.py` | Blueprint manajemen model: daftar run, parsing metrik `results.csv`, deploy, ekspor, dan hapus |
| `src/dataset_routes.py` | Blueprint dataset: split YOLO, reset, augmentasi, backup, dan validasi label hilang |
| `src/upload_routes.py` | Blueprint upload video/gambar/label `.txt`, impor ZIP, dan undo upload terakhir |
| `src/labeling.py` | Blueprint anotasi bounding box bawaan aplikasi dan auto-predict |
| `src/zip_importer.py` | Impor arsip ZIP format YOLO/Label Studio beserta resolusi konflik berkas |
| `src/rust_accel.py` | Jembatan `ctypes` ke DLL Rust (`crates/defectcheck_rs/src/lib.rs`) dengan fallback Python murni |
| `src/train.py` | CLI training YOLO standalone (dijalankan sebagai subprocess dari web atau manual) |
| `src/augment.py` | Pipeline augmentasi gambar dan transformasi koordinat bounding box |
| `src/buat_dataset.py` | Pembagian dataset `train`/`val`/`test` berbasis grup sumber dan pembuatan `data.yaml` |
| `src/extract_frames.py` | Utilitas ekstraksi frame citra dari berkas video |

Frontend berada di `frontend/templates/` (11 template Jinja: `base.html`, `dashboard.html`, `inference.html`, `labeling.html`, `training.html`, dan 6 partial training) serta `frontend/static/` (CSS, 7 berkas JavaScript per halaman, font ikon lokal, dan favicon).

## Struktur Folder

```text
defectcheck/
├── src/                        # 15 modul backend Flask, pipeline dataset, training, dan inferensi
├── crates/defectcheck_rs/      # Akselerator Rust opsional (FFI)
├── frontend/
│   ├── templates/              # 11 template Jinja2 (4 halaman utama + partials/training/)
│   └── static/                 # CSS, 7 berkas JS per halaman, font lokal, favicon
├── tests/
│   ├── test_*.py               # 18 modul unit & API test Python (termasuk test_frontend.py)
│   ├── smoke_test.py           # 24 pemeriksaan read-only halaman & API pada server nyata
│   └── frontend/               # Harness jsdom + node:test untuk 7 berkas JS frontend
├── datasets/                   # Kosong (.gitkeep): Mentah/, YOLO/, Backup/Mentah/
├── storage/                    # Kosong (.gitkeep): uploads/, outputs/, models/
├── models/                     # Kosong (.gitkeep): hasil run training YOLO
├── logs/                       # Kosong (.gitkeep): training_current.log
├── requirements.txt            # Dependensi Python langsung
├── start.bat                   # Skrip menjalankan aplikasi di Windows lewat venv env/
├── LICENSE                     # Lisensi MIT
└── README.md
```

Saat aplikasi digunakan, subfolder kelas seperti `datasets/Mentah/<Target>/<Kelas>/images` dan `datasets/YOLO/<Target>/{train,val,test}` dibuat otomatis oleh aplikasi.

## Instalasi

Prasyarat: **Windows 10/11** (skrip `start.bat` ditujukan untuk Windows; server Flask sendiri lintas-platform) dan **Python 3.11+**.

1. **Buat virtual environment dan pasang dependensi**
   ```powershell
   python -m venv env
   .\env\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   - **Pengguna GPU NVIDIA (CUDA):** `torch`/`torchvision` di `requirements.txt` mengambil build default PyPI. Untuk akselerasi CUDA, pasang ulang `torch` dan `torchvision` memakai `--extra-index-url` yang sesuai versi CUDA Anda dari indeks resmi PyTorch (misalnya build `cu126`).
   - **Pengguna tanpa GPU NVIDIA (CPU):** langsung pakai `pip install -r requirements.txt`. Aplikasi dan `src/train.py` (`--device auto`) otomatis berjalan di CPU.

2. **Jalankan aplikasi**
   ```powershell
   .\start.bat
   ```
   atau secara langsung:
   ```powershell
   .\env\Scripts\python.exe src\app.py
   ```
   Buka `127.0.0.1:5000` di browser. Base model yang tersedia di UI adalah `yolov8n.pt` (default) dan `yolo11n.pt`; model lain seperti `yolo26n.pt` bisa dipakai melalui CLI `src/train.py --base_model`.

3. **Training via CLI (opsional)**
   ```powershell
   .\env\Scripts\python.exe src\train.py --target ContohTarget --epochs 100 --batch 16 --imgsz 640 --base_model yolo11n.pt
   ```

## Menjalankan Test

Suite test menggunakan direktori sementara (`tempfile.mkdtemp`) sehingga **tidak menyentuh** folder `datasets/`, `storage/`, `models/`, atau `logs/` milik pengguna.

1. **Siapkan dependensi test frontend JS (opsional, sekali saja — butuh Node.js 22+)**
   ```powershell
   npm ci --prefix tests/frontend
   ```
   Jika `node` atau `tests/frontend/node_modules/jsdom` tidak tersedia, `tests/test_frontend.py` akan dilewati secara otomatis.

2. **Jalankan unit & API test (572 test, termasuk 77 test JS jsdom)**
   ```powershell
   .\env\Scripts\python.exe -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"
   ```

3. **Jalankan smoke test lokal (24 pemeriksaan read-only di port `SMOKE_PORT`, default 5056)**
   ```powershell
   .\env\Scripts\python.exe tests\smoke_test.py
   ```
   Smoke test menyalakan server Flask sungguhan untuk memeriksa render halaman dan endpoint read-only; di GitHub Actions CI, yang dijalankan adalah `py_compile` dan `unittest discover` (Python + 77 test JS jsdom) agar eksekusi tetap ringan tanpa mengunduh PyTorch CUDA.

## Akselerator Rust Opsional

Modul `crates/defectcheck_rs/` menyediakan akselerasi native (pencocokan stem label dan normalisasi folder mentah) yang dipanggil dari `src/rust_accel.py`:

```powershell
cargo build --release --manifest-path crates/defectcheck_rs/Cargo.toml
```

Langkah ini **opsional**. Jika pustaka kompilasi Rust tidak ditemukan, `rust_accel.RUST_AVAILABLE` bernilai `False` dan aplikasi otomatis memakai implementasi Python murni tanpa mengurangi fungsionalitas.

## Catatan Keamanan

Aplikasi ini dirancang sebagai **alat lokal satu pengguna** (`single-user`, `127.0.0.1`).

**Yang sudah diterapkan:**
- Server default hanya mendengarkan `127.0.0.1:5000` (dapat diubah via `FLASK_HOST`/`FLASK_PORT`).
- Validasi header `Origin`/`Referer` untuk seluruh request `POST`/`PUT`/`PATCH`/`DELETE` (lintas-origin ditolak `403`).
- Header keamanan HTTP (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store`).
- Validasi nama dan subpath (`core.is_safe_name`, `core.get_safe_subpath`) untuk mencegah *path traversal*, serta allowlist berkas pada `/undo-upload`.
- Batas ukuran unggahan `500 MB` (`MAX_CONTENT_LENGTH`), tanpa penyimpanan kredensial.

**Batasan yang perlu diperhatikan:**
- **Jangan bind ke `0.0.0.0` atau jaringan publik tanpa menambahkan autentikasi dan TLS.** Belum ada login/otorisasi, belum ada CSRF token per-session, belum ada *rate limiting*, dan CSP masih mengizinkan `'unsafe-inline'`/`'unsafe-eval'` untuk skrip template.
- Arsip ZIP/berkas unggahan tidak dipindai antivirus; jangan mengimpor arsip dari sumber tak tepercaya.

## Impor Label Studio

Aplikasi ini **tidak** terhubung langsung ke API server Label Studio. Dukungan yang tersedia adalah **anotasi bounding box bawaan** di halaman `/labeling` serta **importer arsip ZIP** (`src/zip_importer.py`) untuk hasil ekspor format YOLO / Label Studio.

## Status Proyek

- **Berjalan:** seluruh alur unggah → ekstraksi frame → anotasi → split/augmentasi → training YOLO → manajemen model → inferensi live & dashboard telemetri, dijaga oleh 572 test otomatis (Python + 77 test frontend JS via jsdom) dan 24 smoke check.
- **Belum tersedia:** autentikasi & mode multi-user, deployment produksi berbasis kontainer/HTTPS, dataset contoh publik, serta uji otomatis untuk CSS (1.838 baris) dan E2E browser nyata.

## Lisensi

Dirilis di bawah lisensi [MIT](LICENSE) © 2026 M. Rizky Yulianto.
