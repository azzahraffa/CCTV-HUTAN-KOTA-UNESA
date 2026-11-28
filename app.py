from flask import Flask, render_template, Response, request
from ultralytics import YOLO
import cv2
import numpy as np
from collections import deque
from datetime import datetime
import os
import requests
import threading
import time

app = Flask(__name__)

# ==================================
# KONFIGURASI SUMBER VIDEO (NON-VPN)
# ==================================

CAMERA_SOURCE = os.environ.get("CAMERA_SOURCE") or None
if isinstance(CAMERA_SOURCE, str) and CAMERA_SOURCE.isdigit():
    CAMERA_SOURCE = int(CAMERA_SOURCE)

FRAME_WIDTH = 640
FRAME_HEIGHT = 360
YOLO_IMGSZ = 256
OBJECT_EVERY_N_FRAMES = 5
JPEG_QUALITY = 58
DEBUG_ACTIVITY = True

# ==================================
# KONFIGURASI GOOGLE SPREADSHEET
# ==================================

SHEET_WEBHOOK_URL = os.environ.get(
    "SHEET_WEBHOOK_URL",
    "https://script.google.com/macros/s/"
    "AKfycbyM-UMwk_4bg1o_nxaeEecMhTW-gY1jZV5cmYUz_G1PHcJ4atqBpft9lwklL30AuTzY/exec"
)
SHEET_LOG_INTERVAL = 60.0  # interval kirim log ke Spreadsheet: 60 detik (1 menit)

# Ambang pergerakan (diperlonggar agar gerak kecil saat duduk tidak memicu Berjalan/Berdiri)
STEP_MIN_THRESHOLD = 0.045
WALK_MOVEMENT_THRESHOLD = 0.22
SPORT_MOVEMENT_THRESHOLD = 0.32
MAX_STATIC_MOVEMENT = 0.22

# Batas toleransi duduk & stabilisasi label
SIT_TORSO_RATIO_MAX = 0.62
SIT_KNEE_ANGLE_MAX = 155.0
SMOOTHING_WINDOW = 10
MIN_CONSISTENT_FRAMES = 7

# Penyesuaian khusus Taman Kebugaran agar tidak terlalu sensitif
FITNESS_STEP_MIN_THRESHOLD = 0.06
FITNESS_WALK_THRESHOLD = 0.26
FITNESS_SPORT_THRESHOLD = 0.38
FITNESS_SMOOTHING_WINDOW = 14
FITNESS_MIN_CONSISTENT_FRAMES = 10

ALLOWED_LOCATIONS = ["Taman Kebugaran", "Hutan Kota UNESA"]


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

    def _open_capture(self):
        if self.source is None:
            return
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source)
        else:
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2500)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap

    def is_opened(self):
        return self.source is not None and self.cap is not None and self.cap.isOpened()

    def start(self):
        if self.source is None:
            return
        self.running = True
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _reader_loop(self):
        fail_count = 0
        while self.running:
            if not self.is_opened():
                with self.lock:
                    self.ok = False
                time.sleep(0.4)
                self._open_capture()
                fail_count = 0
                continue

            success, frame = self.cap.read()
            if not success or frame is None:
                fail_count += 1
                with self.lock:
                    self.ok = False
                if fail_count >= 3:
                    self._open_capture()
                    fail_count = 0
                time.sleep(0.05)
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

    def release(self):
        self.running = False
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()


camera = None

# ==================================
# LOAD MODEL YOLO
# ==================================

print("Memuat model YOLOv8...")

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

current_activity = "Menunggu aktivitas..."
current_score = 0
current_people = []
current_location = "Taman Kebugaran"

frame_count = 0
last_detected_objects = []
last_sheet_log_time = 0.0
last_logged_minute_key = ""
sheet_log_lock = threading.Lock()

ANIMALS = [
    "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe"
]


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
    total_orang = len(people_summary) if people_summary else 0

    if not people_summary:
        return [[
            tanggal_str,
            pukul_menit_str,
            "Tidak Ada Orang",
            "0%",
            0,
            location_name
        ]]

    # Gabungkan semua orang menjadi 1 baris per menit
    person_list = [f"{p['person']} ({p['activity']})" for p in people_summary]
    combined_person_str = ", ".join(person_list)

    # Hitung rata-rata akurasi dari orang yang terdeteksi valid
    valid_scores = [int(p.get("score", 0)) for p in people_summary if int(p.get("score", 0)) > 0]
    avg_score = int(round(sum(valid_scores) / len(valid_scores))) if valid_scores else 0
    akurasi_str = f"{avg_score}%"

    return [[
        tanggal_str,
        pukul_menit_str,
        combined_person_str,
        akurasi_str,
        int(total_orang),
        location_name
    ]]


def log_to_spreadsheet(activity_label, score_val, people_summary, location_name):
    global last_sheet_log_time, last_logged_minute_key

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
        if last_sheet_log_time > 0 and (now_ts - last_sheet_log_time) < SHEET_LOG_INTERVAL:
            return

        last_logged_minute_key = minute_key
        last_sheet_log_time = now_ts

        rows = build_people_rows(tanggal_str, pukul_menit_str, people_summary, location_name)
        total_orang = len(people_summary) if people_summary else 0

        payload = {
            "tanggal": tanggal_str,
            "pukul": pukul_menit_str,
            "total_orang": int(total_orang),
            "lokasi": location_name,
            "rows": rows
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
# PROSES VIDEO
# ==================================

def make_status_frame(message):
    """Membuat frame JPEG placeholder saat kamera belum terhubung agar stream MJPEG tidak timeout."""
    canvas = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), (24, 26, 22), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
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
        + buf.tobytes() +
        b"\r\n"
    )


def generate_frames():

    global current_activity, current_score, current_people, current_location
    global frame_count, last_detected_objects, person_histories
    global person_label_buffers, person_stable_states, person_movements

    last_seen_id = -1
    last_placeholder_sent = 0.0

    while True:

        if camera is None:
            now_ts = time.time()
            if now_ts - last_placeholder_sent >= 1.0:
                chunk = make_status_frame("Menunggu sumber kamera...")
                if chunk is not None:
                    last_placeholder_sent = now_ts
                    yield chunk
            time.sleep(0.1)
            continue

        success, frame, last_seen_id = camera.get_latest_frame(last_seen_id)

        if not success or frame is None:
            if not camera.is_opened():
                current_activity = "Menunggu koneksi kamera..."
                current_score = 0
                current_people = []
                now_ts = time.time()
                if now_ts - last_placeholder_sent >= 1.0:
                    chunk = make_status_frame("Menghubungkan ke kamera...")
                    if chunk is not None:
                        last_placeholder_sent = now_ts
                        yield chunk
            time.sleep(0.05)
            continue

        frame_count += 1

        pose_results = pose_model(
            frame,
            imgsz=YOLO_IMGSZ,
            conf=0.35,
            verbose=False
        )

        if frame_count % OBJECT_EVERY_N_FRAMES == 0:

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

        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes +
            b"\r\n"
        )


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

    if not raw_str.startswith(("http://", "https://", "rtsp://")):
        raw_str = "http://" + raw_str

    if raw_str.startswith(("http://", "https://")) and not raw_str.rstrip("/").endswith("/video"):
        if ":4747" in raw_str:
            raw_str = raw_str.rstrip("/") + "/video"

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

    return {
        "activity": current_activity,
        "score": current_score,
        "people": current_people,
        "location": current_location
    }


@app.route("/location", methods=["POST"])
def set_location():

    global current_location

    data = request.get_json(silent=True) or {}
    loc = data.get("location", "")

    if loc in ALLOWED_LOCATIONS:
        current_location = loc
        return {"status": "ok", "location": current_location}

    return {"status": "error", "message": "Lokasi tidak valid"}, 400


@app.route("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": True,
        "camera_connected": bool(camera and camera.is_opened())
    }


@app.route("/camera", methods=["GET", "POST"])
def camera_config():

    global camera, CAMERA_SOURCE

    if request.method == "GET":
        is_cam_int = isinstance(CAMERA_SOURCE, int)
        return {
            "status": "ok",
            "source_type": "webcam" if is_cam_int else "ip",
            "source": "" if CAMERA_SOURCE is None else str(CAMERA_SOURCE),
            "connected": bool(camera and camera.is_opened())
        }

    data = request.get_json(silent=True) or {}
    source_type = data.get("source_type", "ip")
    raw_url = data.get("source", "")
    new_source = normalize_camera_source(source_type, raw_url)

    try:
        if camera is not None:
            camera.release()
        CAMERA_SOURCE = new_source
        new_cam = LatestCameraReader(CAMERA_SOURCE)
        new_cam.start()
        camera = new_cam
        time.sleep(0.5)
        connected = camera.is_opened()
        return {
            "status": "ok",
            "source": "" if CAMERA_SOURCE is None else str(CAMERA_SOURCE),
            "connected": connected,
            "message": "Kamera terhubung!" if connected else "Sumber disimpan, menunggu koneksi kamera..."
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}, 500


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
    print("HUMAN ACTIVITY DETECTION")
    print("=" * 45)

    print("Menghubungkan ke sumber kamera...")
    print(f"Source     : {CAMERA_SOURCE}")
    print(f"Port       : {port}")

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