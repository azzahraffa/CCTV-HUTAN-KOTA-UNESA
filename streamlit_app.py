import json
import os
import re
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import requests
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="Human Activity Detection — Monitoring & Koneksi",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==================================
# INJEKSI CSS KUSTOM (SESUAI INDEX.HTML)
# ==================================
st.markdown(
    """
    <style>
    :root {
      --bg-cream: #F5F1E6;
      --card-white: #FFFFFF;
      --forest-green: #1F3A2C;
      --forest-hover: #162B20;
      --charcoal: #2B2B2B;
      --muted: #6E6A60;
      --border: #E3DEC9;
      --log-bg: #F3EFE4;
    }

    /* Sembunyikan elemen bawaan Streamlit yang mengganggu */
    [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="collapsedControl"], section[data-testid="stSidebar"] {
        display: none !important;
    }

    /* Background utama cream */
    .stApp {
        background-color: var(--bg-cream) !important;
        color: var(--charcoal) !important;
        font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif !important;
    }

    /* Container tengah max-width 1080px */
    .block-container {
        max-width: 1080px !important;
        padding-top: 28px !important;
        padding-bottom: 28px !important;
        padding-left: 20px !important;
        padding-right: 20px !important;
    }

    /* Styling Card Utama (Container ber-border di Streamlit) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--card-white) !important;
        border-radius: 16px !important;
        padding: 24px 28px !important;
        box-shadow: 0 4px 18px rgba(31, 58, 44, 0.05) !important;
        border: 1px solid rgba(31, 58, 44, 0.08) !important;
        margin-bottom: 18px !important;
    }

    /* Typography */
    .eyebrow {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        color: var(--muted);
        margin-bottom: 4px;
    }
    .custom-h1 {
        font-family: Georgia, "Times New Roman", serif;
        color: var(--charcoal);
        font-weight: 700;
        font-size: 24px;
        margin: 0 0 12px 0;
    }
    .custom-h2 {
        font-family: Georgia, "Times New Roman", serif;
        color: var(--charcoal);
        font-weight: 700;
        font-size: 22px;
        margin: 0 0 16px 0;
    }

    /* Input & Selectbox */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: var(--card-white) !important;
        border-radius: 8px !important;
        border: 1px solid #C9C3B0 !important;
        color: var(--charcoal) !important;
        min-height: 44px !important;
    }
    div[data-baseweb="select"] > div:focus-within,
    div[data-baseweb="input"] > div:focus-within {
        border-color: var(--forest-green) !important;
    }

    /* Tombol Primary Forest Green */
    button[kind="primary"] {
        background-color: var(--forest-green) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        height: 44px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
    }
    button[kind="primary"]:hover {
        background-color: var(--forest-hover) !important;
    }

    /* Tombol Secondary */
    button[kind="secondary"] {
        background-color: var(--card-white) !important;
        color: var(--charcoal) !important;
        border: 1px solid #DFD9C5 !important;
        border-radius: 8px !important;
        height: 44px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
    }
    button[kind="secondary"]:hover {
        background-color: var(--log-bg) !important;
    }

    /* Video Box & Gambar */
    .video-placeholder {
        background-color: #161A18;
        border-radius: 12px;
        aspect-ratio: 16 / 9;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #A3A3A3;
        font-size: 14px;
        border: 1px solid var(--border);
    }
    [data-testid="stImage"] img {
        border-radius: 12px !important;
        border: 1px solid var(--border) !important;
        background-color: #161A18 !important;
    }

    /* Panel Status Kanan */
    .status-panel {
        background-color: var(--log-bg);
        border-radius: 12px;
        padding: 16px;
        border: 1px solid var(--border);
        margin-bottom: 14px;
    }
    .status-item {
        margin-bottom: 12px;
    }
    .status-item:last-child {
        margin-bottom: 0;
    }
    .status-label {
        font-size: 12px;
        color: var(--muted);
        margin-bottom: 2px;
    }
    .status-value {
        font-size: 15px;
        font-weight: 700;
        color: var(--forest-green);
    }

    /* Kotak Log */
    .log-box {
        background-color: var(--log-bg);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 12px 14px;
        height: 155px;
        overflow-y: auto;
        font-family: Consolas, Monaco, monospace;
        font-size: 12px;
        line-height: 1.55;
        color: var(--charcoal);
    }

    /* Teks Petunjuk & Footer */
    .hint-text {
        margin-top: 8px;
        font-size: 13px;
        color: var(--muted);
    }
    .conn-status {
        font-size: 13px;
        color: var(--muted);
        margin-top: 10px;
    }
    .custom-footer {
        text-align: center;
        padding: 12px 20px 20px;
        font-size: 12.5px;
        color: var(--muted);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==================================
# KONFIGURASI SUMBER VIDEO & LOG
# ==================================

CONFIG_FILE = "camera_config.json"
DEFAULT_CAMERA_SOURCE = None

FRAME_WIDTH = 640
FRAME_HEIGHT = 360
YOLO_IMGSZ = 256
OBJECT_EVERY_N_FRAMES = 5
DEBUG_ACTIVITY = True

REMOTE_OPEN_TIMEOUT_MS = 8000
REMOTE_READ_TIMEOUT_MS = 8000

SHEET_WEBHOOK_URL = (
    "https://script.google.com/macros/s/"
    "AKfycbyM-UMwk_4bg1o_nxaeEecMhTW-gY1jZV5cmYUz_G1PHcJ4atqBpft9lwklL30AuTzY/exec"
)
SHEET_LOG_INTERVAL = 60.0

STEP_MIN_THRESHOLD = 0.045
WALK_MOVEMENT_THRESHOLD = 0.22
SPORT_MOVEMENT_THRESHOLD = 0.32
MAX_STATIC_MOVEMENT = 0.22

SIT_TORSO_RATIO_MAX = 0.62
SIT_KNEE_ANGLE_MAX = 155.0
SMOOTHING_WINDOW = 10
MIN_CONSISTENT_FRAMES = 7

FITNESS_STEP_MIN_THRESHOLD = 0.06
FITNESS_WALK_THRESHOLD = 0.26
FITNESS_SPORT_THRESHOLD = 0.38
FITNESS_SMOOTHING_WINDOW = 14
FITNESS_MIN_CONSISTENT_FRAMES = 10

ALLOWED_LOCATIONS = ["Taman Kebugaran", "Hutan Kota UNESA"]

ANIMALS = [
    "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe",
]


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


def normalize_camera_source(raw_source):
    raw_str = str(raw_source or "").strip()
    if not raw_str:
        return None
    if raw_str.isdigit():
        return int(raw_str)

    if not raw_str.startswith(("http://", "https://", "rtsp://")):
        is_public_tunnel = any(
            dom in raw_str.lower()
            for dom in [".ngrok", ".pinggy", ".trycloudflare.com", ".loca.lt", ".serveo.net"]
        )
        raw_str = ("https://" if is_public_tunnel else "http://") + raw_str

    if raw_str.startswith(("http://", "https://")):
        without_scheme = raw_str.split("://", 1)[1]
        if "/" not in without_scheme:
            if re.match(r"^\d{1,3}(?:\.\d{1,3}){3}$", without_scheme):
                raw_str = f"{raw_str}:4747/video"
            elif without_scheme.endswith(":4747"):
                raw_str = f"{raw_str}/video"
            elif raw_str.startswith("https://"):
                raw_str = f"{raw_str.rstrip('/')}/video"

    return raw_str


class LatestCameraReader:
    def __init__(self, source):
        self.source = source
        self.cap = None
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_id = 0
        self.ok = False
        self.running = False
        self.thread = None
        if self.source is not None:
            self._open_capture()

    def _build_candidate_sources(self):
        if isinstance(self.source, int):
            return [self.source]
        s = str(self.source).strip()
        if not s:
            return []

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

    def _open_capture(self):
        if self.source is None:
            return
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap = cap
            return

        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "headers;ngrok-skip-browser-warning: true\r\nUser-Agent: Mozilla/5.0\r\n"
        )

        for cand in self._build_candidate_sources():
            cap = cv2.VideoCapture(cand, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, REMOTE_OPEN_TIMEOUT_MS)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, REMOTE_READ_TIMEOUT_MS)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                self.cap = cap
                return
            try:
                cap.release()
            except Exception:
                pass

    def set_source(self, new_source):
        with self.lock:
            self.source = new_source
            self.latest_frame = None
            self.ok = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        if self.source is not None:
            self._open_capture()
            if not self.running:
                self.start()

    def is_opened(self):
        return self.source is not None and self.cap is not None and self.cap.isOpened()

    def start(self):
        if self.running or self.source is None:
            return
        self.running = True
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _reader_loop(self):
        fail_count = 0
        while self.running:
            if self.source is None:
                time.sleep(0.3)
                continue
            if not self.is_opened():
                with self.lock:
                    self.ok = False
                time.sleep(1.0)
                self._open_capture()
                fail_count = 0
                continue

            success, frame = self.cap.read()
            if not success or frame is None:
                fail_count += 1
                with self.lock:
                    self.ok = False
                if fail_count >= 8:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                    fail_count = 0
                    time.sleep(1.0)
                else:
                    time.sleep(0.08)
                continue

            fail_count = 0
            resized = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            with self.lock:
                self.latest_frame = resized
                self.frame_id += 1
                self.ok = True

    def get_latest_frame(self, last_seen_id=-1):
        with self.lock:
            if not self.ok or self.latest_frame is None:
                return False, None, last_seen_id
            if self.frame_id == last_seen_id:
                return False, None, last_seen_id
            return True, self.latest_frame.copy(), self.frame_id


@st.cache_resource
def load_models():
    pose_m = YOLO("yolov8n-pose.pt")
    obj_m = YOLO("yolov8n.pt")
    return pose_m, obj_m


@st.cache_resource
def get_camera_reader(initial_source):
    reader = LatestCameraReader(initial_source)
    reader.start()
    return reader


@st.cache_resource
def get_tracker_state():
    return {
        "person_histories": {},
        "person_label_buffers": {},
        "person_stable_states": {},
        "person_movements": {},
        "frame_count": 0,
        "last_detected_objects": [],
        "last_sheet_log_time": 0.0,
        "last_logged_minute_key": "",
        "sheet_log_lock": threading.Lock(),
    }


def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = abs(radians * 180.0 / np.pi)
    if angle > 180:
        angle = 360 - angle
    return angle


def smooth_person_label(state, person_key, raw_activity, raw_score, location_name):
    buffers = state["person_label_buffers"]
    stable_states = state["person_stable_states"]

    is_fitness = location_name == "Taman Kebugaran"
    win_size = FITNESS_SMOOTHING_WINDOW if is_fitness else SMOOTHING_WINDOW
    min_req = FITNESS_MIN_CONSISTENT_FRAMES if is_fitness else MIN_CONSISTENT_FRAMES

    if person_key not in buffers:
        buffers[person_key] = deque(maxlen=win_size)
    elif buffers[person_key].maxlen != win_size:
        buffers[person_key] = deque(list(buffers[person_key])[-win_size:], maxlen=win_size)

    buf = buffers[person_key]
    buf.append((raw_activity, raw_score))

    counts = {}
    scores_by_act = {}
    for act, sc in buf:
        counts[act] = counts.get(act, 0) + 1
        scores_by_act.setdefault(act, []).append(sc)

    best_act, best_count = max(counts.items(), key=lambda item: item[1])
    best_score = int(np.mean(scores_by_act[best_act]))

    prev_act, prev_score = stable_states.get(person_key, (raw_activity, raw_score))
    if prev_act == "Duduk" and raw_activity == "Berdiri" and best_count < win_size:
        return prev_act, prev_score
    if prev_act == raw_activity:
        stable_states[person_key] = (raw_activity, raw_score)
        return raw_activity, raw_score
    if best_count >= min_req:
        stable_states[person_key] = (best_act, best_score)
        return best_act, best_score
    return prev_act, prev_score


def classify_activity(state, keypoints, scores, detected_objects, frame_shape, location_name, person_key):
    histories = state["person_histories"]
    movements = state["person_movements"]

    if person_key not in histories:
        histories[person_key] = deque(maxlen=12)
    history = histories[person_key]

    left_shoulder, right_shoulder = keypoints[5], keypoints[6]
    left_hip, right_hip = keypoints[11], keypoints[12]
    left_knee, right_knee = keypoints[13], keypoints[14]
    left_ankle, right_ankle = keypoints[15], keypoints[16]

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

    is_fitness = location_name == "Taman Kebugaran"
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

    movements[person_key] = movement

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


def build_people_rows(state, tanggal_str, pukul_menit_str, people_summary, location_name):
    movements = state["person_movements"]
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
            f"Tidak ada orang terdeteksi di kamera ({location_name})",
        ]]

    person_details = []
    activities = []
    for p in valid_people:
        act = p.get("activity", "Berdiri")
        sc = int(p.get("score", 0))
        mov = float(movements.get(p.get("person", ""), 0.0))
        activities.append(act)
        person_details.append(
            f"{p['person']} {act.lower()} (akurasi deteksi {sc}%, gerakan {mov:.3f}, {location_name})"
        )

    status_dominan = max(set(activities), key=activities.count)
    detail_gabungan = " | ".join(person_details)

    return [[
        tanggal_str,
        pukul_menit_str,
        status_dominan,
        int(total_orang),
        detail_gabungan,
    ]]


def maybe_log_to_spreadsheet(state, people_summary, location_name):
    webhook_url = SHEET_WEBHOOK_URL
    try:
        if "SHEET_WEBHOOK_URL" in st.secrets:
            webhook_url = st.secrets["SHEET_WEBHOOK_URL"]
    except Exception:
        webhook_url = SHEET_WEBHOOK_URL

    if not webhook_url:
        return

    with state["sheet_log_lock"]:
        now_ts = time.time()
        now_dt = datetime.now()
        tanggal_str = now_dt.strftime("%Y-%m-%d")
        pukul_menit_str = now_dt.strftime("%H:%M")
        minute_key = f"{tanggal_str}_{pukul_menit_str}"

        if minute_key == state["last_logged_minute_key"]:
            return
        if state["last_sheet_log_time"] > 0 and (now_ts - state["last_sheet_log_time"]) < SHEET_LOG_INTERVAL:
            return

        state["last_logged_minute_key"] = minute_key
        state["last_sheet_log_time"] = now_ts

        row = build_people_rows(state, tanggal_str, pukul_menit_str, people_summary, location_name)[0]
        payload = {
            "tanggal": row[0],
            "pukul": row[1],
            "status": row[2],
            "total_pengunjung": row[3],
            "detail_pengunjung": row[4],
            "aktivitas_pengunjung": row[4],
            "lokasi": location_name,
        }

        if DEBUG_ACTIVITY:
            print(f"[SHEET SEND] {payload}")

    def _worker(url, data_payload):
        try:
            resp = requests.post(url, json=data_payload, timeout=15, allow_redirects=True)
            if DEBUG_ACTIVITY:
                print(f"[SHEET REPLY] status={resp.status_code} body={resp.text[:300]}")
        except Exception as exc:
            print(f"[SHEET ERROR] {exc}")

    threading.Thread(target=_worker, args=(webhook_url, payload), daemon=True).start()


def process_frame(state, pose_model, object_model, frame, location_name):
    state["frame_count"] += 1

    pose_results = pose_model(frame, imgsz=YOLO_IMGSZ, conf=0.35, verbose=False)

    if state["frame_count"] % OBJECT_EVERY_N_FRAMES == 0:
        object_results = object_model(frame, imgsz=YOLO_IMGSZ, conf=0.35, verbose=False)
        detected_objects = []
        for result in object_results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                detected_objects.append(object_model.names[class_id])
        state["last_detected_objects"] = detected_objects
    else:
        detected_objects = state["last_detected_objects"]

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
                state["person_movements"][person_label] = 0.0
                people_summary.append({"person": person_label, "activity": "Posisi Tubuh Tidak Jelas", "score": 0})
                continue

            points = keypoints[:, :2]
            scores = keypoints[:, 2]
            if any(scores[i] < 0.25 for i in [5, 6, 11, 12]):
                state["person_histories"].pop(person_label, None)
                state["person_label_buffers"].pop(person_label, None)
                state["person_stable_states"].pop(person_label, None)
                state["person_movements"][person_label] = 0.0
                people_summary.append({"person": person_label, "activity": "Posisi Tubuh Tidak Jelas", "score": 0})
                continue

            raw_act, raw_conf = classify_activity(
                state, points, scores, detected_objects, frame.shape, location_name, person_label
            )
            act, conf = smooth_person_label(state, person_label, raw_act, raw_conf, location_name)
            people_summary.append({"person": person_label, "activity": act, "score": conf})

    for key_map in ("person_histories", "person_label_buffers", "person_stable_states", "person_movements"):
        for stale_key in list(state[key_map].keys()):
            if stale_key not in active_keys:
                del state[key_map][stale_key]

    for person_label, box in person_boxes:
        x1, y1, x2, y2 = [int(v) for v in box]
        color = (16, 185, 129)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (text_w, text_h), _ = cv2.getTextSize(person_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        top_y = max(y1 - 6, text_h + 6)
        cv2.rectangle(frame, (x1, top_y - text_h - 4), (x1 + text_w + 8, top_y + 2), color, -1)
        cv2.putText(frame, person_label, (x1 + 4, top_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    maybe_log_to_spreadsheet(state, people_summary, location_name)
    return frame, people_summary


# ==================================
# STATE & HELPER LOG UI
# ==================================

if "is_running" not in st.session_state:
    st.session_state.is_running = False
if "activity_logs" not in st.session_state:
    st.session_state.activity_logs = deque(maxlen=40)
if "last_log_sig" not in st.session_state:
    st.session_state.last_log_sig = ""


def add_ui_log(msg):
    now_str = datetime.now().strftime("%H:%M:%S")
    st.session_state.activity_logs.appendleft(f"[{now_str}] {msg}")


def render_log_html():
    if not st.session_state.activity_logs:
        return '<div class="log-box"><div>Belum ada catatan aktivitas...</div></div>'
    lines = "".join(f"<div>{line}</div>" for line in st.session_state.activity_logs)
    return f'<div class="log-box">{lines}</div>'


def render_status_panel(loc, act, score):
    return f"""
    <div class="status-panel">
      <div class="status-item">
        <div class="status-label">Lokasi Aktif</div>
        <div class="status-value">{loc}</div>
      </div>
      <div class="status-item">
        <div class="status-label">Aktivitas Terdeteksi</div>
        <div class="status-value">{act}</div>
      </div>
      <div class="status-item">
        <div class="status-label">Akurasi Deteksi</div>
        <div class="status-value">{score}%</div>
      </div>
    </div>
    """


saved_source = load_saved_camera_source()
reader = get_camera_reader(saved_source)
state = get_tracker_state()

if len(st.session_state.activity_logs) == 0:
    if reader.source is not None:
        add_ui_log(f"Kamera tersimpan: {reader.source}")
    else:
        add_ui_log("Masukkan alamat stream lalu klik Hubungkan stream.")

# ==================================
# KARTU 1: PEMANTAUAN REAL-TIME
# ==================================
with st.container(border=True):
    col_title, col_loc, col_run = st.columns([2.2, 1.3, 0.8])
    with col_title:
        st.markdown(
            '<div class="eyebrow">PEMANTAUAN REAL-TIME</div>'
            '<div class="custom-h1">Deteksi Aktivitas Pengunjung</div>',
            unsafe_allow_html=True,
        )
    with col_loc:
        location = st.selectbox(
            "Lokasi Pemantauan",
            ALLOWED_LOCATIONS,
            index=0,
            label_visibility="collapsed",
        )
    with col_run:
        btn_label = "Hentikan" if st.session_state.is_running else "Mulai Deteksi"
        if st.button(btn_label, type="primary", use_container_width=True):
            st.session_state.is_running = not st.session_state.is_running
            add_ui_log("Deteksi dijalankan." if st.session_state.is_running else "Deteksi dihentikan.")
            st.rerun()

    col_video, col_side = st.columns([1.7, 1.0], gap="medium")
    with col_video:
        video_slot = st.empty()
    with col_side:
        status_slot = st.empty()
        log_slot = st.empty()

# ==================================
# KARTU 2: PENGATURAN SUMBER VIDEO & KONEKSI
# ==================================
with st.container(border=True):
    st.markdown(
        '<div class="eyebrow">PENGATURAN</div>'
        '<div class="custom-h2">Sumber video &amp; koneksi</div>',
        unsafe_allow_html=True,
    )

    c_type, c_url, c_btn = st.columns([1.1, 2.2, 1.0], gap="medium")
    with c_type:
        source_type = st.selectbox(
            "Jenis sumber",
            ["IP Camera / Kamera HP", "Kamera Laptop (0)"],
            index=1 if reader.source == 0 else 0,
        )
    with c_url:
        is_webcam = source_type == "Kamera Laptop (0)"
        default_url = "0" if is_webcam else ("" if reader.source in (None, 0) else str(reader.source))
        stream_url_input = st.text_input(
            "URL / alamat stream",
            value=default_url,
            disabled=is_webcam,
            placeholder="Masukkan IP:port atau URL stream (contoh: 192.168.110.216:4747)",
        )
    with c_btn:
        st.markdown('<div style="height: 28px;"></div>', unsafe_allow_html=True)
        if st.button("Hubungkan stream", type="primary", use_container_width=True):
            raw_val = "0" if is_webcam else stream_url_input
            normalized = normalize_camera_source(raw_val)
            save_camera_source(normalized)
            reader.set_source(normalized)
            st.session_state.is_running = True
            add_ui_log(f"Menghubungkan stream -> {normalized}")
            st.rerun()

    st.markdown(
        '<p class="hint-text">'
        "Pastikan aplikasi kamera HP aktif di jaringan yang sama, lalu masukkan IP &amp; port atau URL stream tanpa mengubah kode Python."
        "</p>",
        unsafe_allow_html=True,
    )

    conn_label = (
        f"Status: Terhubung ({reader.source})"
        if reader.source is not None
        else "Status: Menunggu koneksi..."
    )
    st.markdown(f'<div class="conn-status">{conn_label}</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="custom-footer">Sistem Monitoring Aktivitas Pengunjung • YOLOv8 &amp; Google Sheets</div>',
    unsafe_allow_html=True,
)

# ==================================
# LOOP STREAMING & DETEKSI
# ==================================
if st.session_state.is_running:
    pose_model, object_model = load_models()
    last_seen_id = -1

    while st.session_state.is_running:
        ok, frame, last_seen_id = reader.get_latest_frame(last_seen_id)
        if not ok or frame is None:
            video_slot.markdown(
                '<div class="video-placeholder">Menghubungkan ke stream kamera...</div>',
                unsafe_allow_html=True,
            )
            status_slot.markdown(
                render_status_panel(location, "Menunggu frame...", 0),
                unsafe_allow_html=True,
            )
            log_slot.markdown(render_log_html(), unsafe_allow_html=True)
            time.sleep(0.15)
            continue

        annotated_frame, people_summary = process_frame(
            state, pose_model, object_model, frame, location
        )
        video_slot.image(annotated_frame, channels="BGR", use_container_width=True)

        if people_summary:
            act_text = " | ".join(f"{p['person']}: {p['activity']}" for p in people_summary)
            avg_score = int(np.mean([p["score"] for p in people_summary]))
            sig = f"{location}|{act_text}|{avg_score}"
            if sig != st.session_state.last_log_sig:
                st.session_state.last_log_sig = sig
                add_ui_log(f"{act_text} ({avg_score}%) — {location}")
        else:
            act_text = "Menunggu aktivitas..."
            avg_score = 0

        status_slot.markdown(
            render_status_panel(location, act_text, avg_score),
            unsafe_allow_html=True,
        )
        log_slot.markdown(render_log_html(), unsafe_allow_html=True)
        time.sleep(0.03)
else:
    video_slot.markdown(
        '<div class="video-placeholder">Klik <b>Mulai Deteksi</b> atau <b>Hubungkan stream</b> untuk memulai pemantauan.</div>',
        unsafe_allow_html=True,
    )
    status_slot.markdown(
        render_status_panel(location, "Menunggu aktivitas...", 0),
        unsafe_allow_html=True,
    )
    log_slot.markdown(render_log_html(), unsafe_allow_html=True)