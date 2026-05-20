# backend.py
import cv2, os, time, sqlite3
import numpy as np
import pandas as pd
import easyocr
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ---------------- PATHS ----------------
BASE_DIR = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE_DIR, "results", "violations.db")
CROP_DIR = os.path.join(BASE_DIR, "results", "crops")
os.makedirs(CROP_DIR, exist_ok=True)

# ---------------- MODELS ----------------
detector = YOLO("yolov8n.pt")
ocr = easyocr.Reader(["en"], gpu=False)

def new_tracker():
    return DeepSort(max_age=30)

# ---------------- DB ----------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS violations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cam_id TEXT,
            track_id INTEGER,
            violation_type TEXT,
            plate TEXT,
            timestamp TEXT,
            image_path TEXT
        )
    """)
    conn.commit()
    conn.close()

# ---------------- HELPERS ----------------
def save_crop(img, prefix):
    ts = int(time.time() * 1000)
    path = os.path.join(CROP_DIR, f"{prefix}_{ts}.jpg")
    cv2.imwrite(path, img)
    return path

def safe_crop(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]

def read_plate(img):
    try:
        res = ocr.readtext(img)
        if res:
            return res[0][1]
    except:
        pass
    return ""

# ---------------- MAIN PIPELINE ----------------
def process_video(
    video_path,
    cam_id="cam1",
    fps_sample=5,
    camera_type="cctv",      # "cctv" or "dashcam"
    allowed_direction="down" # only used for CCTV
):
    init_db()
    tracker = new_tracker()
    violated = set()   # (track_id, violation_type)
    results = []

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(fps // fps_sample))

    track_history = {}
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % step != 0:
            frame_id += 1
            continue

        detections = []
        y = detector(frame, conf=0.45, device="cpu")[0]

        for box in y.boxes:
            cls = int(box.cls[0])
            name = detector.names[cls]

            # ONLY TWO-WHEELERS
            if name not in ["motorbike", "motorcycle"]:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # SIZE FILTER (removes shadows/sky)
            if (x2 - x1) * (y2 - y1) < 4500:
                continue

            detections.append(([x1, y1, x2 - x1, y2 - y1],
                               float(box.conf[0]), "bike"))

        tracks = tracker.update_tracks(detections, frame=frame)

        for t in tracks:
            if not t.is_confirmed():
                continue

            tid = t.track_id
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            cx, cy = int((x1+x2)/2), int((y1+y2)/2)

            # ---------- TRACK HISTORY ----------
            hist = track_history.get(tid, [])
            hist.append((cx, cy))
            track_history[tid] = hist[-10:]

            # ---------- HELMET (ONCE PER VEHICLE) ----------
            key = (tid, "helmet")
            if key not in violated:
                crop = safe_crop(frame, x1, y1, x2, y2)
                if crop is not None:
                    violated.add(key)
                    img_path = save_crop(crop, f"{cam_id}_helmet")
                    plate = read_plate(crop)

                    results.append({
                        "cam_id": cam_id,
                        "track_id": tid,
                        "violation_type": "helmet",
                        "plate": plate,
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "image_path": img_path
                    })

            # ---------- WRONG SIDE (CCTV ONLY) ----------
            if camera_type == "cctv" and len(hist) >= 6:
                dy = hist[-1][1] - hist[0][1]
                direction = "down" if dy > 0 else "up"

                key = (tid, "wrong_side")
                if direction != allowed_direction and key not in violated:
                    violated.add(key)
                    crop = safe_crop(frame, x1, y1, x2, y2)
                    if crop is not None:
                        img_path = save_crop(crop, f"{cam_id}_wrong")
                        plate = read_plate(crop)

                        results.append({
                            "cam_id": cam_id,
                            "track_id": tid,
                            "violation_type": "wrong_side",
                            "plate": plate,
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "image_path": img_path
                        })

        frame_id += 1

    cap.release()

    if results:
        conn = sqlite3.connect(DB_PATH)
        pd.DataFrame(results).to_sql("violations", conn, if_exists="append", index=False)
        conn.close()

    return pd.DataFrame(results)
