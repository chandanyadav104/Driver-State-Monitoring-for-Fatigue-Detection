# app.py
from flask import (
    Flask, render_template, Response, jsonify, request, redirect,
    url_for, send_from_directory
)
import os
import time
import threading
import csv
import json
import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime

app = Flask(__name__)

# ---------- Paths & folders ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
SNAPSHOT_BASE = os.path.join(STATIC_DIR, "snapshots")
VIDEO_FOLDER = os.path.join(STATIC_DIR, "videos")
LOG_FOLDER = os.path.join(STATIC_DIR, "logs")

# Ensure folders exist
os.makedirs(os.path.join(SNAPSHOT_BASE, "drowsy"), exist_ok=True)
os.makedirs(os.path.join(SNAPSHOT_BASE, "sleep"), exist_ok=True)
os.makedirs(os.path.join(SNAPSHOT_BASE, "yawn"), exist_ok=True)
os.makedirs(VIDEO_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

# ---------- Parameters ----------
EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 20
MAR_THRESHOLD = 0.55
MAR_CONSEC = 12

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
UPPER_LIP_IDX = 13
LOWER_LIP_IDX = 14

# ---------- Globals & locks ----------
counter = 0
yawn_counter = 0
status_text = "Normal"
ear_value = 0.0
mar_value = 0.0
running = True
lock = threading.Lock()

# Recording & logging globals
video_writer = None
recording = False
current_log_file = None
log_writer = None
current_video_name = None
current_log_name = None

# ---------- MediaPipe + camera ----------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)  # change index if your camera is different

# ---------- Utility functions ----------
def euclidean(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]
    p1, p2, p3, p4, p5, p6 = pts
    A = euclidean(p2, p6)
    B = euclidean(p3, p5)
    C = euclidean(p1, p4)
    return (A + B) / (2.0 * C) if C else 0

def mouth_aspect_ratio(landmarks, upper_idx, lower_idx, w, h, norm_dist=None):
    up = (int(landmarks[upper_idx].x * w), int(landmarks[upper_idx].y * h))
    low = (int(landmarks[lower_idx].x * w), int(landmarks[lower_idx].y * h))
    vert = euclidean(up, low)
    if norm_dist and norm_dist != 0:
        return vert / norm_dist
    return vert

def save_snapshot(frame, state):
    """
    Save snapshot in category folder and return (category, filename).
    """
    folder = os.path.join(SNAPSHOT_BASE, state.lower())
    os.makedirs(folder, exist_ok=True)
    fname = f"{state}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    path = os.path.join(folder, fname)
    cv2.imwrite(path, frame)
    return state.lower(), fname

def start_recording(w, h):
    global video_writer, recording, current_video_name, current_log_file, log_writer, current_log_name
    if recording:
        return
    # Video filename
    current_video_name = datetime.now().strftime("session_%Y%m%d_%H%M%S.mp4")
    video_path = os.path.join(VIDEO_FOLDER, current_video_name)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(video_path, fourcc, 20.0, (w, h))
    recording = True

    # Start a per-session log file
    current_log_name = datetime.now().strftime("log_%Y%m%d_%H%M%S.csv")
    current_log_path = os.path.join(LOG_FOLDER, current_log_name)
    current_log_file = open(current_log_path, mode="w", newline="")
    log_writer = csv.writer(current_log_file)
    log_writer.writerow(["Timestamp", "EAR", "MAR", "Status"])

    # store in globals (assign back)
    globals()["video_writer"] = video_writer
    globals()["recording"] = recording
    globals()["current_log_file"] = current_log_file
    globals()["log_writer"] = log_writer
    globals()["current_video_name"] = current_video_name
    globals()["current_log_name"] = current_log_name

def stop_recording():
    global video_writer, recording, current_log_file, log_writer, current_video_name, current_log_name
    if video_writer:
        try:
            video_writer.release()
        except:
            pass
        video_writer = None
    recording = False
    if current_log_file:
        try:
            current_log_file.close()
        except:
            pass
        current_log_file = None
    log_writer = None
    current_video_name = None
    current_log_name = None
    globals()["video_writer"] = video_writer
    globals()["recording"] = recording
    globals()["current_log_file"] = current_log_file
    globals()["log_writer"] = log_writer
    globals()["current_video_name"] = current_video_name
    globals()["current_log_name"] = current_log_name

# ---------- Frame generator ----------
def gen_frames():
    global counter, status_text, ear_value, mar_value, yawn_counter
    global video_writer, recording, log_writer

    while True:
        success, frame = cap.read()
        if not success:
            # blank frame fallback
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            ret, buffer = cv2.imencode('.jpg', blank)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.05)
            continue

        h, w = frame.shape[:2]

        with lock:
            is_running = running

        if not is_running:
            # ensure recording/logging stopped
            if recording:
                stop_recording()

            display = frame.copy()
            cv2.putText(display, "Camera stopped - press Start", (40, int(h/2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            ret, buffer = cv2.imencode('.jpg', display)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.05)
            continue

        # Start recording if not started
        if is_running and not recording:
            start_recording(w, h)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        local_ear = 0.0
        local_mar = 0.0
        local_status = "Normal"

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            # EAR
            ear_l = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            ear_r = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            local_ear = (ear_l + ear_r) / 2.0

            # Normalizing distance (inter-ocular)
            left_outer = (int(landmarks[33].x * w), int(landmarks[33].y * h))
            right_outer = (int(landmarks[263].x * w), int(landmarks[263].y * h))
            inter_ocular = euclidean(left_outer, right_outer) if right_outer else 1.0

            # MAR
            raw_mar = mouth_aspect_ratio(landmarks, UPPER_LIP_IDX, LOWER_LIP_IDX, w, h, norm_dist=inter_ocular)
            local_mar = raw_mar

            # EAR logic -> Drowsy / Sleeping
            if local_ear < EAR_THRESHOLD:
                counter += 1
                local_status = f"Drowsy ({counter})"
                # save a single drowsy snapshot early (avoid flooding)
                if counter == 5:
                    save_snapshot(frame, "drowsy")
                if counter >= CONSEC_FRAMES:
                    local_status = "Sleeping!"
                    save_snapshot(frame, "sleep")
            else:
                counter = 0

            # MAR logic -> Yawn
            if local_mar > MAR_THRESHOLD:
                yawn_counter += 1
                if yawn_counter == 5:
                    save_snapshot(frame, "yawn")
                if yawn_counter >= MAR_CONSEC:
                    local_status = "Yawn detected!"
                    save_snapshot(frame, "yawn")
            else:
                yawn_counter = 0

            # Draw overlays for debug
            cv2.putText(frame, f"EAR: {local_ear:.2f}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(frame, f"MAR: {local_mar:.2f}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(frame, f"Status: {local_status}", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0,0,255) if ("Drowsy" in local_status or "Sleeping" in local_status or "Yawn" in local_status) else (0,255,0), 2)

        else:
            local_status = "No face detected"
            counter = 0
            yawn_counter = 0

        # Update shared state
        with lock:
            status_text = local_status
            ear_value = float(local_ear)
            mar_value = float(local_mar)
            globals()["status_text"] = status_text
            globals()["ear_value"] = ear_value
            globals()["mar_value"] = mar_value

        # If recording -> write frame & log
        if recording and video_writer is not None:
            try:
                video_writer.write(frame)
            except Exception as e:
                # if writing fails, stop recording gracefully
                print("Video write error:", e)
                stop_recording()

        if recording and log_writer:
            try:
                log_writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                     round(local_ear, 3), round(local_mar, 3), local_status])
            except Exception as e:
                print("Logging error:", e)

        # stream frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ---------- Flask routes ----------
@app.route('/')
def root():
    return redirect(url_for('home'))

@app.route('/home')
def home():
    return render_template("home.html", active_page="home")

@app.route('/run')
def run_page():
    return render_template("index.html", active_page="run")

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def get_status():
    with lock:
        return jsonify({
            "status": status_text,
            "ear": round(ear_value, 3),
            "mar": round(mar_value, 3)
        })

@app.route('/live_data')
def live_data():
    with lock:
        return jsonify({
            "ear": round(ear_value, 3),
            "mar": round(mar_value, 3),
            "status": status_text,
            "time": datetime.now().strftime("%H:%M:%S")
        })

@app.route('/start', methods=['POST'])
def start_camera():
    global running
    with lock:
        running = True
    return ('', 204)

@app.route('/stop', methods=['POST'])
def stop_camera():
    global running
    with lock:
        running = False
    # stop recording/logging immediately
    stop_recording()
    return ('', 204)

# ---------- Snapshot download/remove ----------
@app.route('/download_snapshot/<category>/<filename>')
def download_snapshot(category, filename):
    safe_dir = os.path.join(SNAPSHOT_BASE, category)
    if os.path.exists(os.path.join(safe_dir, filename)):
        return send_from_directory(safe_dir, filename, as_attachment=True)
    return "File not found", 404

@app.route('/remove_snapshot/<category>/<filename>', methods=['POST'])
def remove_snapshot(category, filename):
    safe_path = os.path.join(SNAPSHOT_BASE, category, filename)
    if os.path.exists(safe_path):
        os.remove(safe_path)
    return redirect(url_for('timeline', filter=category))

# ---------- Videos: list, download, remove ----------
@app.route('/download_video/<filename>')
def download_video(filename):
    if os.path.exists(os.path.join(VIDEO_FOLDER, filename)):
        return send_from_directory(VIDEO_FOLDER, filename, as_attachment=True)
    return "File not found", 404

@app.route('/remove_video/<filename>', methods=['POST'])
def remove_video(filename):
    p = os.path.join(VIDEO_FOLDER, filename)
    if os.path.exists(p):
        os.remove(p)
        return jsonify({"success": True})
    return jsonify({"success": False, "error": "File not found"})

# ---------- Logs: list, preview, download, remove ----------
@app.route('/download_log/<filename>')
def download_log(filename):
    if os.path.exists(os.path.join(LOG_FOLDER, filename)):
        return send_from_directory(LOG_FOLDER, filename, as_attachment=True)
    return "File not found", 404

@app.route('/remove_log/<filename>', methods=['POST'])
def remove_log(filename):
    p = os.path.join(LOG_FOLDER, filename)
    if os.path.exists(p):
        os.remove(p)
        return jsonify({"success": True})
    return jsonify({"success": False, "error": "File not found"})

@app.route('/logs')
def logs():
    logs_list = []
    for f in sorted(os.listdir(LOG_FOLDER), reverse=True):
        if not f.lower().endswith(".csv"):
            continue
        filepath = os.path.join(LOG_FOLDER, f)
        preview = []
        chart_data = {"timestamps": [], "ear": [], "mar": []}

        try:
            with open(filepath, "r") as fh:
                rows = list(csv.reader(fh))
                if len(rows) > 0:
                    header = rows[0]
                    data_rows = rows[1:]
                    last_rows = data_rows[-20:] if len(data_rows) > 0 else []
                    preview = [header] + last_rows
                    for r in last_rows:
                        if len(r) >= 3:
                            chart_data["timestamps"].append(r[0])
                            try:
                                chart_data["ear"].append(float(r[1]))
                            except:
                                chart_data["ear"].append(None)
                            try:
                                chart_data["mar"].append(float(r[2]))
                            except:
                                chart_data["mar"].append(None)
        except Exception as e:
            preview = [["Error reading file"]]

        logs_list.append({
            "name": f,
            "path": url_for('static', filename=f"logs/{f}"),
            "preview": preview,
            "chart": json.dumps(chart_data)
        })

    return render_template("logs.html", logs=logs_list, active_page="logs")

# ---------- Timeline (snapshots + videos) ----------
@app.route('/timeline')
def timeline():
    filter_cat = request.args.get("filter", "all").lower()
    categories = ["drowsy", "sleep", "yawn"]

    images = []
    for cat in categories:
        if filter_cat != "all" and cat != filter_cat:
            continue
        folder = os.path.join(SNAPSHOT_BASE, cat)
        if not os.path.exists(folder):
            continue
        for fn in os.listdir(folder):
            if not fn.lower().endswith(".jpg"):
                continue
            # parse timestamp from filename like state_YYYYMMDD_HHMMSS.jpg
            dt = None
            try:
                parts = fn.split("_")
                if len(parts) >= 3:
                    datepart = parts[1]
                    timepart = parts[2].split(".")[0]
                    dt = datetime.strptime(datepart + timepart, "%Y%m%d%H%M%S")
                else:
                    dt = datetime.fromtimestamp(os.path.getmtime(os.path.join(folder, fn)))
            except:
                dt = datetime.fromtimestamp(os.path.getmtime(os.path.join(folder, fn)))

            images.append({
                "path": url_for('static', filename=f"snapshots/{cat}/{fn}"),
                "category": cat,
                "filename": fn,
                "time": dt.strftime("%d %b %Y, %H:%M:%S"),
                "dt": dt
            })

    # sort newest first
    images.sort(key=lambda x: x["dt"], reverse=True)

    # videos
    videos = []
    for fn in sorted(os.listdir(VIDEO_FOLDER), reverse=True):
        if not fn.lower().endswith(".mp4"):
            continue
        # parse timestamp from filename if exists else use mtime
        dt = None
        try:
            if fn.startswith("session_"):
                ts = fn.replace("session_", "").replace(".mp4", "")
                dt = datetime.strptime(ts, "%Y%m%d_%H%M%S")
            else:
                dt = datetime.fromtimestamp(os.path.getmtime(os.path.join(VIDEO_FOLDER, fn)))
        except:
            dt = datetime.fromtimestamp(os.path.getmtime(os.path.join(VIDEO_FOLDER, fn)))

        videos.append({
            "path": url_for('static', filename=f"videos/{fn}"),
            "name": fn,
            "time": dt.strftime("%d %b %Y, %H:%M:%S"),
            "dt": dt
        })

    videos.sort(key=lambda x: x["dt"], reverse=True)

    return render_template("timeline.html", snapshots=images, videos=videos, filter_cat=filter_cat, active_page="timeline")

# ---------- Run server ----------
if __name__ == "__main__":
    # set debug False for production
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
