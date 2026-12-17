from flask import Flask, render_template, Response, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
import torch
from collections import deque
from datetime import datetime
import gc
import requests
import threading
import time
import re
import os
import json

app = Flask(__name__)

# ==================================
# KONFIGURASI SUMBER VIDEO (JARAK JAUH / MULTI-JARINGAN)
# ==================================
CONFIG_FILE = "camera_config.json"
DEFAULT_CAMERA_SOURCE = os.environ.get("CAMERA_SOURCE") or None
FRAME_WIDTH = 640
FRAME_HEIGHT = 360
YOLO_IMGSZ = 256
JPEG_QUALITY = 58
DEBUG_ACTIVITY = True

# Pengaturan skip frame, jeda inferensi & hemat CPU/RAM untuk 2 model YOLOv8
PROCESS_EVERY_N_FRAMES = 2
OBJECT_EVERY_N_FRAMES = 5
INFERENCE_MIN_INTERVAL = 0.20
STREAM_YIELD_INTERVAL = 0.12
READER_POLL_SLEEP = 0.02
GC_EVERY_N_INFERENCES = 100
TORCH_NUM_THREADS = 2

# Pengaturan timeout & auto-reconnect stream kamera
REMOTE_OPEN_TIMEOUT_MS = 8000
REMOTE_READ_TIMEOUT_MS = 8000
READ_FAIL_THRESHOLD = 5
STREAM_STALE_TIMEOUT = 8.0
RECONNECT_BASE_DELAY = 1.0
RECONNECT_MAX_DELAY = 5.0

# ==================================
# KONFIGURASI GOOGLE SPREADSHEET
# ==================================
SHEET_WEBHOOK_URL = (
    "https://script.google.com/macros/s/"
    "AKfycbxxKcp1lueL2Biif0n6qaVILsu8lPdEojvjIKVa8YQSCsGC8-9gpWGefjnSRX_OV3xe/exec"
)
SHEET_LOG_INTERVAL = 60.0
EMPTY_LOG_COOLDOWN = 20.0

# Ambang pergerakan
STEP_MIN_THRESHOLD = 0.045
WALK_MOVEMENT_THRESHOLD = 0.22
SPORT_MOVEMENT_THRESHOLD = 0.32
MAX_STATIC_MOVEMENT = 0.22

# Batas toleransi duduk & stabilisasi label
SIT_TORSO_RATIO_MAX = 0.62
SIT_KNEE_ANGLE_MAX = 155.0
SMOOTHING_WINDOW = 10
MIN_CONSISTENT_FRAMES = 7

# Penyesuaian khusus Taman Kebugaran
FITNESS_STEP_MIN_THRESHOLD = 0.06
FITNESS_WALK_THRESHOLD = 0.26
FITNESS_SPORT_THRESHOLD = 0.38
FITNESS_SMOOTHING_WINDOW = 14
FITNESS_MIN_CONSISTENT_FRAMES = 10

ALLOWED_LOCATIONS = ["Taman Kebugaran", "Hutan Kota UNESA"]


# ==================================
# CORS UNTUK AKSES DARI VERCEL / FRONTEND EKSTERNAL
# ==================================
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, ngrok-skip-browser-warning"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


def load_saved_camera_source():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
                src = saved.get("source")
                if src is not None and str(src).strip() != "":
                    return int(src) if isinstance(src, int) or str(src).isdigit() else str(src).strip()
        except Exception as exc:
            print(f"[CONFIG WARNING] Gagal membaca {CONFIG_FILE}: {exc}")
    return DEFAULT_CAMERA_SOURCE


def save_camera_source(source_val):
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump({"source": source_val}, f, indent=2)
    except Exception as exc:
        print(f"[CONFIG WARNING] Gagal menyimpan {CONFIG_FILE}: {exc}")


CAMERA_SOURCE = load_saved_camera_source()


class LatestCameraReader:
    """Pembaca frame kamera di thread terpisah dengan auto-reconnect dan backoff."""

    def __init__(self, source):
        self.source = source
        self.cap = None
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_id = 0
        self.last_frame_time = 0.0
        self.ok = False
        self.running = False
        self.thread = None
        self.candidate_index = 0
        self.active_source = None
        self.status_message = "Menunggu koneksi kamera..."

    def _build_candidate_sources(self):
        if isinstance(self.source, int):
            return [self.source]
        s = str(self.source).strip()
        if not s:
            return []
        if s.lower().startswith(("rtsp://", "rtsps://")):
            return [s]
        candidates = [s]
        m_ip = re.match(r"^(http://)(\d{1,3}(?:\.\d{1,3}){3})(/?)$", s)
        if m_ip:
            proto, host, _ = m_ip.groups()
            candidates.append(f"{proto}{host}:4747/video")
            candidates.append(f"{proto}{host}:4747/mjpegfeed")
        m_domain = re.match(r"^(https?://[^/]+)(/?)$", s)
        if m_domain and not m_ip:
            base = m_domain.group(1)
            if not base.endswith("/video"):
                candidates.append(f"{base}/video")
            if not base.endswith("/mjpegfeed"):
                candidates.append(f"{base}/mjpegfeed")
        seen = set()
        unique_candidates = []
        for item in candidates:
            if item not in seen:
                seen.add(item)
                unique_candidates.append(item)
        return unique_candidates

    def _release_capture(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def _sleep_interruptible(self, seconds):
        deadline = time.monotonic() + seconds
        while self.running and time.monotonic() < deadline:
            time.sleep(0.1)

    def _open_capture(self):
        if self.source is None or not self.running:
            return False
        self._release_capture()
        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                self.cap = cap
                self.active_source = self.source
                self.last_frame_time = time.monotonic()
                if DEBUG_ACTIVITY:
                    print(f"[CAMERA OK] Terhubung ke webcam index {self.source}")
                return True
            try:
                cap.release()
            except Exception:
                pass
            return False

        candidates = self._build_candidate_sources()
        if not candidates:
            return False

        start_idx = self.candidate_index % len(candidates)
        ordered = candidates[start_idx:] + candidates[:start_idx]
        for offset, cand in enumerate(ordered):
            if not self.running:
                return False
            is_rtsp = cand.lower().startswith(("rtsp://", "rtsps://"))
            if is_rtsp:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            else:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "headers;ngrok-skip-browser-warning: true\r\nUser-Agent: Mozilla/5.0\r\n"
                )
            if DEBUG_ACTIVITY:
                print(f"[CAMERA TRY] Mencoba stream: {cand}")
            cap = cv2.VideoCapture(cand, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, REMOTE_OPEN_TIMEOUT_MS)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, REMOTE_READ_TIMEOUT_MS)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                if DEBUG_ACTIVITY:
                    print(f"[CAMERA OK] Terhubung ke: {cand}")
                self.cap = cap
                self.active_source = cand
                self.candidate_index = (start_idx + offset) % len(candidates)
                self.last_frame_time = time.monotonic()
                return True
            try:
                cap.release()
            except Exception:
                pass
        self.candidate_index = (self.candidate_index + 1) % len(candidates)
        return False

    def is_opened(self):
        return self.source is not None and self.cap is not None and self.cap.isOpened()

    def is_connected(self):
        with self.lock:
            if not self.ok or self.latest_frame is None:
                return False
            return (time.monotonic() - self.last_frame_time) <= STREAM_STALE_TIMEOUT

    def start(self):
        if self.source is None or self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _reader_loop(self):
        fail_count = 0
        reconnect_delay = RECONNECT_BASE_DELAY
        while self.running:
            if not self.is_opened():
                with self.lock:
                    self.ok = False
                    self.status_message = "Menghubungkan ke kamera..."
                opened = self._open_capture()
                fail_count = 0
                if not opened:
                    with self.lock:
                        self.status_message = "Kamera terputus, mencoba reconnect..."
                    self._sleep_interruptible(reconnect_delay)
                    reconnect_delay = min(reconnect_delay * 1.5, RECONNECT_MAX_DELAY)
                continue

            success, frame = self.cap.read()
            now_mono = time.monotonic()
            if not success or frame is None:
                fail_count += 1
                stale = (self.last_frame_time > 0) and ((now_mono - self.last_frame_time) > STREAM_STALE_TIMEOUT)
                if fail_count >= READ_FAIL_THRESHOLD or stale:
                    if DEBUG_ACTIVITY:
                        print(f"[CAMERA RECONNECT] Stream terputus (gagal={fail_count}), reconnect dalam {reconnect_delay:.1f}s...")
                    with self.lock:
                        self.ok = False
                        self.status_message = "Koneksi terputus, mencoba reconnect..."
                    self._release_capture()
                    fail_count = 0
                    self._sleep_interruptible(reconnect_delay)
                    reconnect_delay = min(reconnect_delay * 1.5, RECONNECT_MAX_DELAY)
                else:
                    time.sleep(0.08)
                continue

            fail_count = 0
            reconnect_delay = RECONNECT_BASE_DELAY
            if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            with self.lock:
                self.latest_frame = frame
                self.frame_id += 1
                self.last_frame_time = now_mono
                self.ok = True
                self.status_message = "Terhubung"
            time.sleep(READER_POLL_SLEEP)

    def get_latest_frame(self, last_seen_id=-1):
        with self.lock:
            if not self.ok or self.latest_frame is None:
                return False, None, last_seen_id
            if (time.monotonic() - self.last_frame_time) > STREAM_STALE_TIMEOUT:
                self.ok = False
                self.status_message = "Stream kamera macet, mencoba reconnect..."
                return False, None, last_seen_id
            if self.frame_id == last_seen_id:
                return False, None, last_seen_id
            return True, self.latest_frame.copy(), self.frame_id

    def get_status_message(self):
        with self.lock:
            return self.status_message

    def release(self):
        self.running = False
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self._release_capture()
        with self.lock:
            self.latest_frame = None
            self.ok = False


camera = None

# ==================================
# LOAD MODEL YOLO
# ==================================
print("Memuat model YOLOv8...")
try:
    torch.set_num_threads(TORCH_NUM_THREADS)
except Exception:
    pass
pose_model = YOLO("yolov8n-pose.pt")
object_model = YOLO("yolov8n.pt")
print("Model berhasil dimuat!")

# ==================================
# VARIABEL AKTIVITAS, LOKASI & LOG
# ==================================
person_histories = {}
person_label_buffers = {}
person_stable_states = {}
person_movements = {}
current_activity = "Menunggu koneksi kamera..."
current_score = 0
current_people = []
current_location = "Taman Kebugaran"
frame_count = 0
last_detected_objects = []
last_sheet_log_time = 0.0
last_empty_log_time = 0.0
last_logged_minute_key = ""
sheet_log_lock = threading.Lock()

# Riwayat log & ringkasan per menit untuk ditampilkan di frontend
state_lock = threading.Lock()
activity_logs = deque(maxlen=50)
per_minute_summary = deque(maxlen=60)

ANIMALS = [
    "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe"
]


def push_activity_log(message, timestamp_str=None):
    ts = timestamp_str or datetime.now().strftime("%H:%M:%S")
    with state_lock:
        activity_logs.appendleft({
            "timestamp": ts,
            "message": message
        })


def upsert_minute_summary(tanggal_str, pukul_menit_str, location_name, total_orang, status_dominan, detail_gabungan):
    minute_label = f"{tanggal_str} {pukul_menit_str}"
    with state_lock:
        for item in per_minute_summary:
            if item["minute"] == minute_label and item["location"] == location_name:
                item["people_count"] = total_orang
                item["activities"] = f"{status_dominan} — {detail_gabungan}"
                return
        per_minute_summary.appendleft({
            "minute": minute_label,
            "location": location_name,
            "people_count": total_orang,
            "activities": f"{status_dominan} — {detail_gabungan}"
        })


# ==================================
# HITUNG SUDUT TUBUH & STABILISASI
# ==================================
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = (
        np.arctan2(c[1] - b[1], c[0] - b[0])
        - np.arctan2(a[1] - b[1], a[0] - b[0])
    )
    angle = abs(radians * 180.0 / np.pi)
    if angle > 180:
        angle = 360 - angle
    return angle


def smooth_person_label(person_key, raw_activity, raw_score, location_name="Hutan Kota UNESA"):
    is_fitness = (location_name == "Taman Kebugaran")
    win_size = FITNESS_SMOOTHING_WINDOW if is_fitness else SMOOTHING_WINDOW
    min_req = FITNESS_MIN_CONSISTENT_FRAMES if is_fitness else MIN_CONSISTENT_FRAMES
    if person_key not in person_label_buffers:
        person_label_buffers[person_key] = deque(maxlen=win_size)
    elif person_label_buffers[person_key].maxlen != win_size:
        person_label_buffers[person_key] = deque(
            list(person_label_buffers[person_key])[-win_size:],
            maxlen=win_size
        )
    buf = person_label_buffers[person_key]
    buf.append((raw_activity, raw_score))
    counts = {}
    scores_by_act = {}
    for act, sc in buf:
        counts[act] = counts.get(act, 0) + 1
        scores_by_act.setdefault(act, []).append(sc)
    best_act, best_count = max(counts.items(), key=lambda item: item[1])
    best_score = int(np.mean(scores_by_act[best_act]))
    prev_act, prev_score = person_stable_states.get(person_key, (raw_activity, raw_score))
    if prev_act == "Duduk" and raw_activity == "Berdiri" and best_count < win_size:
        return prev_act, prev_score
    if prev_act == raw_activity:
        person_stable_states[person_key] = (raw_activity, raw_score)
        return raw_activity, raw_score
    if best_count >= min_req:
        person_stable_states[person_key] = (best_act, best_score)
        return best_act, best_score
    return prev_act, prev_score


# ==================================
# KLASIFIKASI AKTIVITAS PER ORANG
# ==================================
def classify_activity(keypoints, scores, detected_objects, frame_shape, location_name, person_key):
    global person_histories, person_movements
    if person_key not in person_histories:
        person_histories[person_key] = deque(maxlen=12)
    history = person_histories[person_key]

    left_shoulder = keypoints[5]
    right_shoulder = keypoints[6]
    left_hip = keypoints[11]
    right_hip = keypoints[12]
    left_knee = keypoints[13]
    right_knee = keypoints[14]
    left_ankle = keypoints[15]
    right_ankle = keypoints[16]

    h, w = frame_shape[:2]
    diag = np.sqrt(w ** 2 + h ** 2)
    hip_x = (left_hip[0] + right_hip[0]) / 2
    hip_y = (left_hip[1] + right_hip[1]) / 2
    shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
    torso_height = max(abs(hip_y - shoulder_y), 1.0)
    body_scale = max(torso_height * 2.8, diag * 0.85)

    angles = []
    if min(scores[11], scores[13], scores[15]) >= 0.2:
        angles.append(calculate_angle(left_hip, left_knee, left_ankle))
    if min(scores[12], scores[14], scores[16]) >= 0.2:
        angles.append(calculate_angle(right_hip, right_knee, right_ankle))
    knee_angle = float(np.mean(angles)) if angles else None

    knee_ys = []
    if scores[13] >= 0.2:
        knee_ys.append(left_knee[1])
    if scores[14] >= 0.2:
        knee_ys.append(right_knee[1])
    avg_knee_y = float(np.mean(knee_ys)) if knee_ys else None
    hip_to_knee_y = (avg_knee_y - hip_y) if avg_knee_y is not None else None

    is_sitting_pose = (
        (knee_angle is not None and knee_angle < SIT_KNEE_ANGLE_MAX)
        or (hip_to_knee_y is not None and hip_to_knee_y < torso_height * 0.75)
        or (knee_angle is None and torso_height < (h * SIT_TORSO_RATIO_MAX))
    )

    is_fitness = (location_name == "Taman Kebugaran")
    step_thresh = FITNESS_STEP_MIN_THRESHOLD if is_fitness else STEP_MIN_THRESHOLD
    walk_thresh = FITNESS_WALK_THRESHOLD if is_fitness else WALK_MOVEMENT_THRESHOLD
    sport_thresh = FITNESS_SPORT_THRESHOLD if is_fitness else SPORT_MOVEMENT_THRESHOLD
    static_max = max(MAX_STATIC_MOVEMENT, walk_thresh) if is_fitness else MAX_STATIC_MOVEMENT

    new_pt = np.array([hip_x, hip_y], dtype=np.float32)
    if len(history) > 0:
        prev_pt = np.array(history[-1], dtype=np.float32)
        step_dist = float(np.linalg.norm(new_pt - prev_pt) / body_scale)
        if step_dist >= step_thresh:
            history.append((hip_x, hip_y))
    else:
        history.append((hip_x, hip_y))

    movement = 0.0
    if len(history) >= 5:
        old_position = np.array(history[0], dtype=np.float32)
        current_position = np.array(history[-1], dtype=np.float32)
        movement = float(np.linalg.norm(current_position - old_position) / body_scale)
    person_movements[person_key] = movement

    has_animal = any(obj in ANIMALS for obj in detected_objects)
    has_laptop = "laptop" in detected_objects
    has_book = "book" in detected_objects

    if has_animal:
        return "Melihat Hewan", 88
    if is_fitness and movement > sport_thresh and not is_sitting_pose:
        return "Berolahraga", 88
    if (has_laptop or has_book) and movement <= static_max:
        return "Belajar / Mengerjakan Tugas", 88
    if is_sitting_pose and movement <= static_max:
        return "Duduk", 88
    if movement > walk_thresh and not is_sitting_pose:
        return "Berjalan", 88
    if is_sitting_pose:
        return "Duduk", 86
    return "Berdiri", 85


# ==================================
# KIRIM LOG KE GOOGLE SPREADSHEET (1 BARIS PER 1 MENIT)
# ==================================
def build_people_rows(tanggal_str, pukul_menit_str, people_summary, location_name):
    valid_people = [
        p for p in (people_summary or [])
        if str(p.get("activity", "")).strip() and str(p.get("activity", "")).strip() != "Posisi Tubuh Tidak Jelas"
    ]
    total_orang = len(valid_people)
    if total_orang == 0:
        return [[
            tanggal_str,
            pukul_menit_str,
            "Tidak Ada Orang",
            0,
            f"Tidak ada orang terdeteksi di kamera ({location_name})"
        ]]
    person_details = []
    activities = []
    for p in valid_people:
        act = p.get("activity", "Berdiri")
        sc = int(p.get("score", 0))
        mov = float(person_movements.get(p.get("person", ""), 0.0))
        activities.append(act)
        person_details.append(f"{p['person']} {act.lower()} (akurasi deteksi {sc}%, gerakan {mov:.3f}, {location_name})")
    status_dominan = max(set(activities), key=activities.count)
    detail_gabungan = " | ".join(person_details)
    return [[
        tanggal_str,
        pukul_menit_str,
        status_dominan,
        int(total_orang),
        detail_gabungan
    ]]


def log_to_spreadsheet(activity_label, score_val, people_summary, location_name):
    global last_sheet_log_time, last_empty_log_time, last_logged_minute_key
    if not SHEET_WEBHOOK_URL:
        return
    with sheet_log_lock:
        now_ts = time.time()
        now_dt = datetime.now()
        tanggal_str = now_dt.strftime("%Y-%m-%d")
        pukul_menit_str = now_dt.strftime("%H:%M")
        minute_key = f"{tanggal_str}_{pukul_menit_str}"
        if minute_key == last_logged_minute_key:
            return
        rows = build_people_rows(tanggal_str, pukul_menit_str, people_summary, location_name)
        row = rows[0]
        total_terdeteksi = int(row[3])
        if total_terdeteksi == 0:
            if last_empty_log_time > 0 and (now_ts - last_empty_log_time) < EMPTY_LOG_COOLDOWN:
                return
            last_empty_log_time = now_ts
        else:
            if last_sheet_log_time > 0 and (now_ts - last_sheet_log_time) < SHEET_LOG_INTERVAL:
                return
            last_logged_minute_key = minute_key
            last_sheet_log_time = now_ts

        upsert_minute_summary(tanggal_str, pukul_menit_str, location_name, total_terdeteksi, row[2], row[4])
        push_activity_log(f"[{location_name}] {row[2]} ({total_terdeteksi} orang) — {row[4]}", now_dt.strftime("%H:%M:%S"))

        payload = {
            "tanggal": row[0],
            "pukul": row[1],
            "status": row[2],
            "total_pengunjung": total_terdeteksi,
            "total_orang": total_terdeteksi,
            "detail_pengunjung": row[4],
            "aktivitas_pengunjung": row[4],
            "lokasi": location_name
        }
        if DEBUG_ACTIVITY:
            print(f"[SHEET SEND] {payload}")

    def _worker(data_payload):
        try:
            resp = requests.post(
                SHEET_WEBHOOK_URL,
                json=data_payload,
                timeout=15,
                allow_redirects=True
            )
            if DEBUG_ACTIVITY:
                print(f"[SHEET REPLY] status={resp.status_code} body={resp.text[:300]}")
        except Exception as exc:
            print(f"[SHEET ERROR] {exc}")

    threading.Thread(target=_worker, args=(payload,), daemon=True).start()


# ==================================
# PROSES VIDEO & CACHE INFERENSI
# ==================================
process_lock = threading.Lock()
inference_count = 0
last_inference_time = 0.0
last_processed_raw_id = -1
last_encoded_frame = None
encoded_frame_id = 0


def make_status_frame(message):
    canvas = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), (24, 26, 22), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(message, font, scale, thickness)
    x = max((FRAME_WIDTH - text_w) // 2, 16)
    y = (FRAME_HEIGHT + text_h) // 2
    cv2.putText(canvas, message, (x, y), font, scale, (229, 225, 212), thickness, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        return None
    return (
        b"--frame\r\n"
        b"Content-Type: image/jpeg\r\n\r\n"
        + buf.tobytes()
        + b"\r\n"
    )


def reset_stream_cache():
    global last_processed_raw_id, last_encoded_frame, last_detected_objects
    with process_lock:
        last_processed_raw_id = -1
        last_encoded_frame = None
        last_detected_objects = []


def process_frame_if_due(frame, raw_id):
    global current_activity, current_score, current_people, current_location
    global frame_count, inference_count, last_inference_time, last_processed_raw_id
    global last_encoded_frame, encoded_frame_id, last_detected_objects

    with process_lock:
        if raw_id == last_processed_raw_id and last_encoded_frame is not None:
            return last_encoded_frame, encoded_frame_id
        frame_count += 1
        now_mono = time.monotonic()
        should_skip_frame = (frame_count % PROCESS_EVERY_N_FRAMES != 0)
        too_soon = (now_mono - last_inference_time) < INFERENCE_MIN_INTERVAL
        if last_encoded_frame is not None and (should_skip_frame or too_soon):
            last_processed_raw_id = raw_id
            return last_encoded_frame, encoded_frame_id

        inference_count += 1
        last_inference_time = now_mono
        last_processed_raw_id = raw_id

        with torch.no_grad():
            pose_results = pose_model(
                frame,
                imgsz=YOLO_IMGSZ,
                conf=0.35,
                verbose=False
            )
            run_object_model = (
                inference_count == 1
                or (inference_count % OBJECT_EVERY_N_FRAMES == 0)
            )
            if run_object_model:
                object_results = object_model(
                    frame,
                    imgsz=YOLO_IMGSZ,
                    conf=0.35,
                    verbose=False
                )
                detected_objects = []
                for result in object_results:
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        label = object_model.names[class_id]
                        detected_objects.append(label)
                last_detected_objects = detected_objects
                del object_results
            else:
                detected_objects = last_detected_objects

        people_summary = []
        person_boxes = []
        active_keys = set()

        for result in pose_results:
            frame = result.plot(boxes=False, labels=False, conf=False)
            if result.keypoints is None or len(result.keypoints.data) == 0:
                continue
            num_people = result.keypoints.data.shape[0]
            boxes_xyxy = (
                result.boxes.xyxy.cpu().numpy()
                if result.boxes is not None and result.boxes.xyxy is not None
                else None
            )
            indices = list(range(num_people))
            if boxes_xyxy is not None and len(boxes_xyxy) == num_people:
                indices.sort(key=lambda i: float(boxes_xyxy[i][0]))
            for person_num, idx in enumerate(indices, start=1):
                person_label = f"Person {person_num}"
                active_keys.add(person_label)
                if boxes_xyxy is not None and idx < len(boxes_xyxy):
                    person_boxes.append((person_label, boxes_xyxy[idx]))
                keypoints = result.keypoints.data[idx].cpu().numpy()
                if keypoints.shape[0] < 17:
                    person_movements[person_label] = 0.0
                    people_summary.append({
                        "person": person_label,
                        "activity": "Posisi Tubuh Tidak Jelas",
                        "score": 0
                    })
                    continue
                points = keypoints[:, :2]
                scores = keypoints[:, 2]
                core_points = [5, 6, 11, 12]
                if any(scores[i] < 0.25 for i in core_points):
                    if person_label in person_histories:
                        person_histories[person_label].clear()
                    if person_label in person_label_buffers:
                        person_label_buffers[person_label].clear()
                    person_stable_states.pop(person_label, None)
                    person_movements[person_label] = 0.0
                    people_summary.append({
                        "person": person_label,
                        "activity": "Posisi Tubuh Tidak Jelas",
                        "score": 0
                    })
                    continue
                raw_act, raw_conf = classify_activity(
                    points,
                    scores,
                    detected_objects,
                    frame.shape,
                    current_location,
                    person_label
                )
                act, conf = smooth_person_label(person_label, raw_act, raw_conf, current_location)
                people_summary.append({
                    "person": person_label,
                    "activity": act,
                    "score": conf
                })

        del pose_results
        for stale_key in list(person_histories.keys()):
            if stale_key not in active_keys:
                del person_histories[stale_key]
        for stale_key in list(person_label_buffers.keys()):
            if stale_key not in active_keys:
                del person_label_buffers[stale_key]
        for stale_key in list(person_stable_states.keys()):
            if stale_key not in active_keys:
                del person_stable_states[stale_key]
        for stale_key in list(person_movements.keys()):
            if stale_key not in active_keys:
                del person_movements[stale_key]

        for person_label, box in person_boxes:
            x1, y1, x2, y2 = [int(v) for v in box]
            color = (16, 185, 129)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (text_w, text_h), _ = cv2.getTextSize(
                person_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
            )
            top_y = max(y1 - 6, text_h + 6)
            cv2.rectangle(
                frame,
                (x1, top_y - text_h - 4),
                (x1 + text_w + 8, top_y + 2),
                color,
                -1
            )
            cv2.putText(
                frame,
                person_label,
                (x1 + 4, top_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

        if people_summary:
            current_people = people_summary
            first_valid = next(
                (p for p in people_summary if p["score"] > 0),
                people_summary[0]
            )
            current_activity = first_valid["activity"]
            current_score = first_valid["score"]
        else:
            current_people = []
            current_activity = "Tidak Ada Orang"
            current_score = 0

        log_to_spreadsheet(
            current_activity,
            current_score,
            current_people,
            current_location
        )

        ret, buffer = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        )
        if inference_count % GC_EVERY_N_INFERENCES == 0:
            gc.collect()
        if ret:
            last_encoded_frame = (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )
            encoded_frame_id += 1
        return last_encoded_frame, encoded_frame_id


def generate_frames():
    global current_activity, current_score, current_people
    last_seen_raw_id = -1
    last_sent_encoded_id = -1
    last_placeholder_sent = 0.0

    while True:
        active_cam = camera
        if active_cam is None:
            now_mono = time.monotonic()
            if now_mono - last_placeholder_sent >= 1.0:
                chunk = make_status_frame("Menunggu sumber kamera...")
                if chunk is not None:
                    last_placeholder_sent = now_mono
                    yield chunk
            time.sleep(0.15)
            continue

        success, frame, new_raw_id = active_cam.get_latest_frame(last_seen_raw_id)
        if not success or frame is None:
            if not active_cam.is_connected():
                status_msg = active_cam.get_status_message()
                current_activity = status_msg
                current_score = 0
                current_people = []
                now_mono = time.monotonic()
                if now_mono - last_placeholder_sent >= 1.0:
                    chunk = make_status_frame(status_msg)
                    if chunk is not None:
                        last_placeholder_sent = now_mono
                        yield chunk
            time.sleep(0.05)
            continue

        last_seen_raw_id = new_raw_id
        encoded_chunk, new_encoded_id = process_frame_if_due(frame, new_raw_id)
        if encoded_chunk is not None and new_encoded_id != last_sent_encoded_id:
            last_sent_encoded_id = new_encoded_id
            yield encoded_chunk
        time.sleep(STREAM_YIELD_INTERVAL)


# ==================================
# NORMALISASI & PENGATURAN KAMERA
# ==================================
def normalize_camera_source(source_type, raw_source):
    src_type = (source_type or "").strip().lower()
    raw_str = str(raw_source or "").strip()
    if src_type in ["webcam", "kamera laptop", "kamera internal", "0", "1"]:
        try:
            return int(raw_str) if raw_str.isdigit() else 0
        except Exception:
            return 0
    if not raw_str:
        return None
    if raw_str.isdigit():
        return int(raw_str)
    if src_type in ["cctv", "cctv asli", "cctv rtsp", "rtsp"] and not raw_str.startswith(
        ("rtsp://", "rtsps://", "http://", "https://")
    ):
        raw_str = "rtsp://" + raw_str
    if not raw_str.startswith(("http://", "https://", "rtsp://", "rtsps://")):
        is_public_tunnel = any(
            dom in raw_str.lower()
            for dom in [".ngrok", ".pinggy", ".trycloudflare.com", ".loca.lt", ".serveo.net"]
        )
        raw_str = ("https://" if is_public_tunnel else "http://") + raw_str
    if raw_str.startswith(("rtsp://", "rtsps://")):
        return raw_str
    if raw_str.startswith(("http://", "https://")):
        without_scheme = raw_str.split("://", 1)[1]
        if "/" not in without_scheme:
            if re.match(r"^\d{1,3}(?:\.\d{1,3}){3}$", without_scheme):
                if src_type not in ["cctv", "cctv asli", "cctv rtsp"]:
                    raw_str = f"{raw_str}:4747/video"
            elif without_scheme.endswith(":4747"):
                raw_str = f"{raw_str}/video"
            elif raw_str.startswith("https://"):
                raw_str = f"{raw_str.rstrip('/')}/video"
    return raw_str


# ==================================
# FLASK ROUTES
# ==================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/activity")
def activity():
    valid_people = [
        p for p in (current_people or [])
        if str(p.get("activity", "")).strip() and str(p.get("activity", "")).strip() != "Posisi Tubuh Tidak Jelas"
    ]
    with state_lock:
        logs_snapshot = list(activity_logs)
        summary_snapshot = list(per_minute_summary)
    return jsonify({
        "activity": current_activity,
        "score": current_score,
        "people": current_people,
        "total_people": len(valid_people),
        "location": current_location,
        "logs": logs_snapshot,
        "per_minute": summary_snapshot
    })


@app.route("/location", methods=["POST", "OPTIONS"])
def set_location():
    global current_location
    if request.method == "OPTIONS":
        return ("", 204)
    data = request.get_json(silent=True) or {}
    loc = str(data.get("location", "")).strip()
    if loc in ALLOWED_LOCATIONS:
        current_location = loc
        push_activity_log(f"Lokasi pemantauan diubah menjadi: {current_location}")
        return jsonify({"status": "ok", "location": current_location})
    return jsonify({"status": "error", "message": "Lokasi tidak valid"}), 400


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "models_loaded": True,
        "camera_connected": bool(camera and camera.is_connected()),
        "location": current_location,
        "camera_source": "" if CAMERA_SOURCE is None else str(CAMERA_SOURCE)
    })


@app.route("/camera", methods=["GET", "POST", "OPTIONS"])
def camera_config():
    global camera, CAMERA_SOURCE
    if request.method == "OPTIONS":
        return ("", 204)
    if request.method == "GET":
        is_cam_int = isinstance(CAMERA_SOURCE, int)
        src_str = "" if CAMERA_SOURCE is None else str(CAMERA_SOURCE)
        if is_cam_int:
            detected_type = "webcam"
        elif src_str.lower().startswith(("rtsp://", "rtsps://")):
            detected_type = "cctv"
        else:
            detected_type = "ip"
        return jsonify({
            "status": "ok",
            "source_type": detected_type,
            "source": src_str,
            "connected": bool(camera and camera.is_connected())
        })

    data = request.get_json(silent=True) or {}
    source_type = data.get("source_type", "ip")
    raw_url = data.get("source", "")
    new_source = normalize_camera_source(source_type, raw_url)
    try:
        if camera is not None:
            camera.release()
            camera = None
        reset_stream_cache()
        CAMERA_SOURCE = new_source
        save_camera_source(CAMERA_SOURCE)
        if CAMERA_SOURCE is not None:
            new_cam = LatestCameraReader(CAMERA_SOURCE)
            new_cam.start()
            camera = new_cam
            wait_deadline = time.monotonic() + 1.5
            while time.monotonic() < wait_deadline and not new_cam.is_connected():
                time.sleep(0.1)
        connected = bool(camera and camera.is_connected())
        push_activity_log(f"Sumber kamera diperbarui: {CAMERA_SOURCE or 'Kosong'}")
        return jsonify({
            "status": "ok",
            "source": "" if CAMERA_SOURCE is None else str(CAMERA_SOURCE),
            "connected": connected,
            "message": "Kamera terhubung!" if connected else "Sumber disimpan, menunggu koneksi kamera..."
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


# ==================================
# INISIALISASI KAMERA OPSIONAL (SAAT STARTUP)
# ==================================
if CAMERA_SOURCE is not None:
    camera = LatestCameraReader(CAMERA_SOURCE)
    camera.start()

# ==================================
# JALANKAN SERVER
# ==================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("=" * 45)
    print("HUMAN ACTIVITY DETECTION (REMOTE READY)")
    print("=" * 45)
    print("Menghubungkan ke sumber kamera...")
    print(f"Source     : {CAMERA_SOURCE}")
    print(f"Port       : {port}")
    if camera is None and CAMERA_SOURCE is not None:
        camera = LatestCameraReader(CAMERA_SOURCE)
        camera.start()
    try:
        app.run(
            host="0.0.0.0",
            port=port,
            debug=False,
            threaded=True
        )
    finally:
        if camera is not None:
            camera.release()
