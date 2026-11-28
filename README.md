---
title: Human Activity Detection YOLOv8
emoji: 📹
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# Human Activity Detection — Flask & YOLOv8

Sistem pemantauan aktivitas pengunjung real-time menggunakan **Flask**, **YOLOv8 (`yolov8n.pt` & `yolov8n-pose.pt`)**, **OpenCV**, dan logging otomatis ke **Google Sheets**.

## Endpoint Utama
- `/` — Dashboard web pemantauan & pengaturan sumber kamera
- `/video` — Stream video MJPEG real-time
- `/activity` — Status aktivitas dan akurasi deteksi (JSON)
- `/location` — Pengaturan lokasi aktif (`POST`)
- `/camera` — Cek/ubah sumber kamera (`GET` / `POST`)
- `/health` — Healthcheck server untuk cloud deployment
