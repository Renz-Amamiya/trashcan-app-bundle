# Trashcan App Bundle

Repository ini merupakan **bundle/gabungan dua sub-proyek** yang saling berkaitan dalam satu sistem deteksi dan klasifikasi sampah otomatis:

1. **`Model Deteksi Sampah YOLO/`** — proyek Machine Learning untuk melatih model deteksi objek sampah menggunakan YOLOv8 dan YOLO26 (Python).
2. **`trashscanp_app/`** — aplikasi mobile (Flutter) bernama **TrashScan** yang mengonsumsi model hasil training di atas untuk melakukan deteksi sampah secara real-time melalui kamera HP.

Alur kerja proyek secara umum: model dilatih dan dievaluasi di `Model Deteksi Sampah YOLO/` → model terbaik diekspor ke format TFLite (Android) dan Core ML/`.mlpackage` (iOS) → model tersebut ditaruh di `trashscanp_app/assets/models/` → aplikasi Flutter menjalankan inferensi on-device secara real-time.

---

## Daftar Isi

- [Struktur Folder Root](#struktur-folder-root)
- [1. Model Deteksi Sampah YOLO (Python/ML)](#1-model-deteksi-sampah-yolo-pythonml)
- [2. TrashScan App (Flutter)](#2-trashscan-app-flutter)
- [Alur Integrasi Model ke Aplikasi](#alur-integrasi-model-ke-aplikasi)
- [Instalasi Cepat (Ringkasan)](#instalasi-cepat-ringkasan)
- [Catatan Tambahan](#catatan-tambahan)

---

## Struktur Folder Root

```text
trashcan-app-bundle/
├── Model Deteksi Sampah YOLO/     # Proyek ML (Python) — training & evaluasi model YOLO
│   ├── configs/                   # File konfigurasi kelas (class_mapping.yaml, classes_5.yaml)
│   ├── notebooks/                 # Notebook Colab untuk training (train_colab.ipynb)
│   ├── scripts/                   # Script batch Windows (setup, training, download, camera)
│   ├── src/                       # Source code Python (training, evaluasi, deteksi webcam, dll)
│   ├── requirements.txt           # Daftar dependency Python
│   ├── run.txt                    # Catatan perintah menjalankan proyek
│   ├── DATASET_DOWNLOAD_INSTRUCTIONS.md
│   └── README.md                  # Dokumentasi detail proyek model (eksperimen, hasil evaluasi)
│
└── trashscanp_app/                # Aplikasi mobile Flutter (TrashScan)
    ├── lib/                       # Source code Dart aplikasi
    │   ├── main.dart              # Entry point aplikasi
    │   ├── domain/models/         # Model data: ScanResult, ScanStatus, WasteCategory
    │   ├── features/
    │   │   ├── camera/            # Layar kamera realtime + hasil deteksi (state via Riverpod)
    │   │   └── permission/        # Layar & logic izin kamera
    │   └── shared/
    │       ├── theme/             # Warna & typography (AppColors, AppTextStyles)
    │       └── widgets/           # Widget reusable (GlassCard, dll)
    ├── assets/models/             # Model hasil export (.tflite untuk Android, .mlpackage.zip untuk iOS)
    ├── android/                   # Project native Android (Gradle, Kotlin)
    ├── ios/                       # Project native iOS (Xcode, Swift)
    ├── test/                      # Unit/widget test
    ├── scripts/                   # Script deployment model ke Hugging Face Space
    ├── docs/superpowers/specs/    # Spesifikasi desain & MVP aplikasi
    ├── pubspec.yaml               # Daftar dependency Flutter
    ├── run                        # Helper shell script untuk menjalankan app (hp/android/build/web)
    └── AGENTS.md                  # Panduan konteks untuk AI coding agent (arsitektur, rules, dsb.)
```

---

## 1. Model Deteksi Sampah YOLO (Python/ML)

Proyek computer vision untuk mendeteksi jenis sampah (plastik, kertas, logam, organik/tumbuhan, pakaian, dll) menggunakan model YOLOv8 dan YOLO26, dilatih dari dataset Roboflow Universe. Terdapat 4 eksperimen berbeda (variasi jumlah kelas dan arsitektur model), dengan hasil terbaik mencapai **mAP50-95 sebesar 0.894** (Eksperimen 2, YOLOv8s dataset 4 kelas).

### Instalasi

```bash
cd "Model Deteksi Sampah YOLO"

# 1. Buat virtual environment
python -m venv .venv

# 2. Aktifkan (Windows PowerShell)
.venv\Scripts\activate

# 3. Install dependency
pip install -r requirements.txt
pip install -U ultralytics

# 4. Cek instalasi
yolo checks

# 5. Cek ketersediaan CUDA GPU (opsional, untuk training lebih cepat)
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### Download Dataset

```bash
roboflow login
roboflow download -f yolov8 -l ./datasets/rf_exp3_deteksi_sampah_raw latihan-deteksi-objek/deteksi-sampah-8p8u5/3
```

### Training

```bash
# YOLOv8s
yolo task=detect mode=train model=yolov8s.pt data=datasets/rf_exp3_deteksi_sampah_raw/data.yaml epochs=120 imgsz=640 batch=16 device=0 workers=2 name=eksperimen3_dataset_asli_roboflow_yolov8s patience=30 optimizer=AdamW lr0=0.001 cos_lr=True close_mosaic=10 cache=False

# YOLO26m
yolo task=detect mode=train model=yolo26m.pt data=datasets/rf_exp3_deteksi_sampah_raw/data.yaml epochs=120 imgsz=640 batch=8 device=0 workers=2 name=eksperimen4_dataset_asli_roboflow_yolo26m patience=30 cos_lr=True close_mosaic=10 cache=False
```

### Deteksi Real-Time via Webcam

```bash
python src/check_camera_index.py   # cari index kamera (laptop/HP)
python src/webcam_detection.py --model runs/detect/eksperimen4_dataset_asli_roboflow_yolo26m-2/weights/best.pt --camera 1 --conf 0.20 --show-fps
```

### File Penting di `src/`

| File | Fungsi |
|---|---|
| `train.py` | Training model |
| `evaluate.py` | Evaluasi model (precision, recall, mAP) |
| `predict_image.py` | Deteksi pada gambar statis |
| `webcam_detection.py` | Deteksi real-time via kamera/webcam |
| `check_camera_index.py` | Mencari index kamera yang aktif |
| `check_dataset.py` | Validasi struktur dataset |
| `preview_yolo_labels.py` | Preview bounding box dari label YOLO |
| `merge_classes_to_4.py` / `merge_classes_to_5.py` | Menggabungkan/menyederhanakan kelas dataset |
| `export_model.py` | Ekspor model ke format lain (mis. TFLite/ONNX/CoreML) |
| `download_roboflow_dataset.py` | Download dataset dari Roboflow via script |
| `add_organik_dataset.py` | Menambahkan data tambahan untuk kelas organik |
| `inspect_classes.py` | Inspeksi daftar kelas pada dataset |
| `common.py` | Fungsi utilitas bersama |

Dokumentasi lengkap (deskripsi eksperimen, tabel hasil evaluasi tiap eksperimen, kesimpulan perbandingan model, format bounding box YOLO) tersedia di `Model Deteksi Sampah YOLO/README.md`.

> **Catatan:** folder `datasets/`, `runs/`, `outputs/`, `.venv/`, dan file `*.pt`/`*.zip` tidak diikutsertakan di GitHub karena ukurannya besar. Untuk menjalankan ulang dari awal, dataset perlu didownload ulang dari Roboflow dan training diulang, atau file model `best.pt` ditambahkan manual.

---

## 2. TrashScan App (Flutter)

Aplikasi mobile yang menjalankan model YOLO (hasil training di atas) secara **on-device** untuk mendeteksi sampah secara real-time lewat kamera HP, tanpa perlu koneksi internet/API eksternal.

### Tech Stack

| Komponen | Teknologi |
|---|---|
| Framework | Flutter (Dart), SDK `>=3.10.3 <4.0.0` |
| State management | `flutter_riverpod` (Notifier/NotifierProvider) |
| Inferensi model | `ultralytics_yolo` (plugin resmi Ultralytics untuk Flutter) |
| Permission | `permission_handler` |
| UI | Cupertino (iOS-style), tema custom dark/purple + efek glassmorphism |
| Font | `google_fonts` |
| Storage lokal | `path_provider` |

### Arsitektur / Struktur `lib/`

```text
lib/
├── main.dart                          # Entry point, routing berbasis status izin kamera
├── domain/models/                     # ScanResult, ScanStatus, WasteCategory (model data)
├── features/
│   ├── camera/
│   │   ├── camera_screen.dart         # Layar utama: live camera + YOLOView + overlay hasil
│   │   ├── providers/scan_provider.dart   # State management hasil deteksi (Riverpod Notifier)
│   │   └── widgets/
│   │       ├── result_overlay.dart    # Panel hasil deteksi (glass panel bawah)
│   │       ├── status_pill.dart       # Indikator status "Scanning/Paused"
│   │       └── confidence_bar.dart    # Progress bar tingkat keyakinan deteksi
│   └── permission/
│       ├── permission_screen.dart     # Layar minta izin kamera
│       └── permission_provider.dart   # State provider status izin
└── shared/
    ├── theme/
    │   ├── app_colors.dart            # Palet warna (purple/dark)
    │   └── app_text_styles.dart       # Typography
    └── widgets/
        └── glass_card.dart            # Widget kartu blur/glassmorphism reusable
```

### Alur Kerja Aplikasi

1. App dibuka → cek status izin kamera (`permissionProvider`).
2. Jika belum diizinkan → tampilkan `PermissionScreen` (tombol "Berikan Izin" / "Buka Pengaturan").
3. Jika sudah diizinkan → tampilkan `CameraScreen`:
   - `YOLOView` menjalankan live camera + inferensi model secara otomatis (real-time, tanpa tombol scan manual).
   - Model yang dipakai: `assets/models/best_yolo26m_eksperimen4.tflite` (Android) atau `.mlpackage.zip` (iOS), dengan `confidenceThreshold: 0.2` dan `iouThreshold: 0.5`.
   - Hasil deteksi (`onResult`) dan metrik performa (FPS, waktu inferensi) diproses oleh `scanProvider` dan ditampilkan lewat `ResultOverlay`, `StatusPill`, dan indikator FPS.
   - Terdapat logic *miss-count threshold* per kategori (khusus logam memiliki threshold berbeda) agar hasil deteksi tidak "flicker" saat objek sesaat tidak terdeteksi.
   - Tombol pause/resume manual tersedia, dan siklus kamera otomatis berhenti/lanjut mengikuti lifecycle app (background/foreground).

### Instalasi & Menjalankan Aplikasi

**Prasyarat:** Flutter SDK terpasang (Dart `>=3.10.3 <4.0.0`), Android Studio/Xcode sesuai target platform.

```bash
cd trashscanp_app

# 1. Install dependency
flutter pub get

# 2. Cek device yang terhubung
flutter devices

# 3. Jalankan aplikasi (pilih salah satu)
flutter run                 # device default/pilih interaktif
flutter run -d android      # emulator/device Android
flutter run -d chrome       # web (jika didukung)
```

Repo ini juga menyediakan script helper `run` (bash) untuk mempersingkat perintah:

```bash
./run          # flutter run biasa (pilih device interaktif)
./run android  # flutter run -d android
./run hp       # flutter run ke device iPhone spesifik (UDID sudah hardcode di script)
./run release  # flutter run --release ke device iPhone yang sama
./run build    # flutter build ios --release --no-codesign
./run chrome   # flutter run -d chrome (web)
```

> Catatan: opsi `hp` dan `release` pada script `run` menunjuk ke UDID iPhone tertentu (`00008120-000A2D0E2E46601E`) milik developer asli — ganti/hapus UDID tersebut atau gunakan `flutter run -d <device_id_kamu>` secara manual jika UDID tidak cocok dengan device kamu.

**Build APK/Release Android:**

```bash
flutter build apk --release
```

**Build iOS (tanpa code signing, untuk testing):**

```bash
flutter build ios --release --no-codesign
```

### Konfigurasi Native

| Platform | Detail |
|---|---|
| Android | `applicationId: com.example.trashscanp_app`, `minSdk: 26`, `compileSdk: 36`, Kotlin + Java 17, NDK `28.2.13676358`. Asset `.tflite` di-set `noCompress` agar tidak dikompres saat packaging. |
| iOS | Menggunakan model `.mlpackage.zip` (Core ML) yang di-load lewat plugin `ultralytics_yolo`. |

### Dependencies Utama (`pubspec.yaml`)

```yaml
dependencies:
  flutter_riverpod: ^3.3.1      # State management
  permission_handler: ^12.0.3   # Izin kamera
  path_provider: ^2.1.5         # Akses path storage lokal
  google_fonts: ^8.1.0          # Font kustom
  ultralytics_yolo: ^0.6.8      # Inferensi model YOLO on-device
  cupertino_icons: ^1.0.8       # Ikon gaya iOS
```

### Script Tambahan (`scripts/`)

Script Python untuk mengunggah model hasil export ke Hugging Face Hub/Space (opsional, untuk hosting/demo model terpisah dari aplikasi):

| File | Fungsi |
|---|---|
| `upload_to_hf.py` | Upload model ONNX (beberapa varian YOLOv8n/s/m) ke Hugging Face Hub |
| `create_hf_space.py` | Membuat Hugging Face Space |
| `hf_space_server.py` | Server untuk keperluan Hugging Face Space |

### Dokumentasi Desain

Spesifikasi desain awal aplikasi (versi MVP) tersedia di:
`trashscanp_app/docs/superpowers/specs/2026-06-08-trashscan-lightweight-mvp-design.md` — mencakup arsitektur awal, alur deteksi (awalnya berupa mock classifier sebelum model YOLO asli diintegrasikan), dan strategi UI glassmorphism ringan.

---

## Alur Integrasi Model ke Aplikasi

```text
1. Training & evaluasi model  →  "Model Deteksi Sampah YOLO/" (Python, Ultralytics)
2. Export model terbaik       →  format .tflite (Android) & .mlpackage (iOS)
3. Copy hasil export          →  "trashscanp_app/assets/models/"
4. Registrasi asset           →  "trashscanp_app/pubspec.yaml" (flutter > assets)
5. Load model saat runtime    →  "trashscanp_app/lib/features/camera/camera_screen.dart" (YOLOView)
6. Inferensi real-time        →  hasil ditampilkan via scan_provider & result_overlay
```

Model yang saat ini terintegrasi ke aplikasi adalah hasil **Eksperimen 4 (YOLO26m, dataset asli Roboflow)**: `best_yolo26m_eksperimen4.tflite` / `.mlpackage.zip`.

---

## Instalasi Cepat (Ringkasan)

```bash
# Clone repository
git clone https://github.com/Renz-Amamiya/trashcan-app-bundle.git
cd trashcan-app-bundle

# --- Bagian ML (opsional, hanya jika ingin training ulang model) ---
cd "Model Deteksi Sampah YOLO"
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pip install -U ultralytics

# --- Bagian aplikasi Flutter ---
cd ../trashscanp_app
flutter pub get
flutter run
```

---

## Catatan Tambahan

- Kedua sub-proyek memiliki `README.md` masing-masing dengan detail lebih spesifik: `Model Deteksi Sampah YOLO/README.md` (sangat lengkap dengan tabel hasil eksperimen) dan `trashscanp_app/README.md` (masih template default Flutter).
- File besar seperti dataset, hasil training (`runs/`), model weight (`*.pt`), dan virtual environment (`.venv/`) sengaja tidak diikutsertakan di GitHub karena ukurannya besar — perlu di-generate/download ulang sesuai instruksi masing-masing sub-proyek.
- `trashscanp_app/AGENTS.md` berisi panduan navigasi konteks proyek khusus untuk AI coding agent (bukan untuk end-user), berguna jika ingin menggunakan tools seperti Claude Code untuk mengembangkan aplikasi ini lebih lanjut.
- Proyek model dibuat oleh Nur Alif Maulana Syafrudin (Universitas Dian Nuswantoro, Teknik Informatika), sedangkan aplikasi Flutter tampak dikembangkan oleh anggota tim lain (berdasarkan path developer yang tercatat di beberapa script deployment).
