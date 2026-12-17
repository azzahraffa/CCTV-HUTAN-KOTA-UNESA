# SmartPark Vision — CCTV Hutan Kota UNESA

Sistem pemantauan pengunjung dan klasifikasi aktivitas secara *real-time* menggunakan **Python**, **Flask**, **OpenCV**, dan **YOLOv8** (`yolov8n-pose.pt` & `yolov8n.pt`) dengan integrasi log otomatis ke **Google Sheets** dan **Supabase**.

## Fitur Utama
- **Deteksi Pose & Aktivitas**: Mengklasifikasikan aktivitas pengunjung (mis. duduk, berdiri, berjalan, berolahraga, belajar/mengerjakan tugas, melihat hewan) pada titik lokasi `Taman Kebugaran` dan `Hutan Kota UNESA`.
- **Multi-Sumber Kamera**: Mendukung kamera HP (IP Camera / DroidCam / Iriun), CCTV asli (RTSP), dan webcam internal laptop (`0`) melalui pengaturan langsung di *dashboard*.
- **Dashboard Real-Time**: Menampilkan *live video stream*, status koneksi kamera, log aktivitas, serta ringkasan per menit (3 menit pertama).
- **Integrasi Cloud Log**: Mengirim ringkasan data pengunjung secara berkala (maks. 1 data/menit) ke Google Sheets (via Google Apps Script Web App) dan Supabase.

## Struktur Folder (Rekomendasi)
```text
CCTV-HUTAN-KOTA-UNESA/
├── app.py                  # Backend Flask + YOLOv8 + OpenCV (dijalankan di laptop)
├── camera_config.json      # Penyimpanan sumber kamera terakhir
├── requirements.txt        # Daftar library Python
├── .env.example            # Contoh variabel lingkungan (tanpa rahasia asli)
├── .gitignore              # Daftar file yang diabaikan Git
├── yolov8n-pose.pt         # Model pose YOLOv8
├── templates/
│   └── index.html          # Dashboard versi lokal (served oleh Flask)
└── frontend/
    └── index.html          # Dashboard versi statis untuk Vercel (menggunakan BACKEND_URL)
