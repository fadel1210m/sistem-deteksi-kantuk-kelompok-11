"""
Sistem Informasi Pemantauan Keselamatan Kerja & Deteksi Kantuk (Web App Flask)
Kelompok 11 - Sistem Informasi / Machine Learning (Universitas Andalas)

Menyediakan:
- Dashboard Web Monitoring Live (MJPEG Video Stream + Metrik Real-Time)
- Manajemen Data Pekerja / Pengemudi (CRUD SQLite)
- Pencatatan & Tindak Lanjut Insiden Kantuk oleh Supervisor K3
- Ekspor Laporan Insiden ke CSV
"""

import os
import io
import csv
import time
import threading

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request

from main_app import UniversalFaceMesh, SoundAlarm
from feature_extraction import extract_features_from_landmarks
from rule_based_detector import RuleBasedDrowsinessDetector
from drowsiness_ml_model import DrowsinessMLPredictor
from event_logger import DrowsinessEventLogger
import database as db

app = Flask(__name__)


class CameraAIMonitor:
    """Worker thread untuk menangkap webcam, menjalankan deteksi AI, dan menyimpan state terbaru."""
    def __init__(self):
        self.lock = threading.Lock()
        self.face_mesh = UniversalFaceMesh()
        self.rule_detector = RuleBasedDrowsinessDetector(
            ear_threshold=0.22,
            mar_threshold=0.55,
            blink_max_frames=8,
            drowsy_min_frames=25,
            yawn_min_frames=18
        )
        self.ml_predictor = DrowsinessMLPredictor("drowsiness_model.pkl")
        self.csv_logger = DrowsinessEventLogger("drowsiness_events.csv", cooldown_seconds=3.0)
        self.alarm = SoundAlarm()

        self.active_mode = "MACHINE_LEARNING"  # Default mode di Web App: Machine Learning
        workers = db.get_workers()
        self.active_worker_id = workers[0]["id"] if workers else 1

        self.last_db_log_time = {}
        self.cooldown_seconds = 3.0

        self.latest_jpeg = None
        self.live_state = {
            "status": "MENUNGGU KAMERA...",
            "status_raw": "INIT",
            "ear": 0.0,
            "mar": 0.0,
            "fps": 0.0,
            "total_blinks": 0,
            "total_yawns": 0,
            "drowsy_ratio": 0,
            "alert": False,
            "active_mode": self.active_mode,
            "active_worker_id": self.active_worker_id
        }

        self.running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def _log_to_db_if_needed(self, event_type: str, ear: float, mar: float, conf: float):
        now_ts = time.time()
        last_ts = self.last_db_log_time.get(event_type, 0.0)
        if (now_ts - last_ts) >= self.cooldown_seconds:
            self.last_db_log_time[event_type] = now_ts
            with self.lock:
                w_id = self.active_worker_id
                mode = self.active_mode
            db.insert_log(w_id, mode, event_type, ear, mar, conf)
            self.csv_logger.log_event(event_type, mode, ear, mar, conf)

    def _run_loop(self):
        cap = cv2.VideoCapture(0)
        prev_time = time.time()

        while self.running:
            if not cap.isOpened():
                time.sleep(1.0)
                cap = cv2.VideoCapture(0)
                continue

            success, frame = cap.read()
            if not success:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 30.0
            prev_time = curr_time

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            landmarks = self.face_mesh.process(rgb_frame)

            status_text = "TIDAK ADA WAJAH"
            status_raw = "NO_FACE"
            status_color = (128, 128, 128)
            ear_avg = 0.0
            mar = 0.0
            is_alert = False
            conf = 1.0

            with self.lock:
                mode = self.active_mode
                worker_id = self.active_worker_id

            if landmarks is not None:
                feats = extract_features_from_landmarks(landmarks, w, h)
                ear_avg = feats["ear_avg"]
                mar = feats["mar"]

                # Gambar kontur mata & mulut
                left_eye_arr = np.array([[int(p[0]), int(p[1])] for p in feats["left_eye_pts"]], dtype=np.int32)
                right_eye_arr = np.array([[int(p[0]), int(p[1])] for p in feats["right_eye_pts"]], dtype=np.int32)
                mouth_arr = np.array([[int(p[0]), int(p[1])] for p in feats["mouth_pts"]], dtype=np.int32)

                cv2.polylines(frame, [left_eye_arr], isClosed=True, color=(0, 255, 255), thickness=1)
                cv2.polylines(frame, [right_eye_arr], isClosed=True, color=(0, 255, 255), thickness=1)
                cv2.polylines(frame, [mouth_arr], isClosed=True, color=(255, 100, 255), thickness=1)

                if mode == "RULE_BASED":
                    res = self.rule_detector.update(ear_avg, mar)
                    status_raw = res["status"]
                    is_alert = res["alert"]

                    if status_raw == "MENGANTUK_MICROSLEEP_DAN_MENGUAP":
                        status_text = "BAHAYA: MICROSLEEP + MENGUAP!"
                        status_color = (0, 0, 255)
                        self.alarm.trigger_beep(2000, 350)
                    elif status_raw == "MENGANTUK_MICROSLEEP":
                        status_text = "BAHAYA: MICROSLEEP!"
                        status_color = (0, 0, 255)
                        self.alarm.trigger_beep(1800, 300)
                    elif status_raw == "MENGUAP":
                        status_text = "PERINGATAN: MENGUAP"
                        status_color = (0, 215, 255)
                        self.alarm.trigger_beep(1200, 200)
                    elif status_raw == "MATA_TERTUTUP_RINGAN":
                        status_text = "KEDIPAN NORMAL"
                        status_color = (255, 200, 0)
                    else:
                        status_text = "FOKUS / BUGAR"
                        status_color = (0, 255, 0)
                else:
                    res = self.ml_predictor.predict_frame(
                        ear=ear_avg,
                        mar=mar,
                        ear_left=feats["ear_left"],
                        ear_right=feats["ear_right"]
                    )
                    status_raw = res["status"]
                    is_alert = res["alert"]
                    conf = res.get("confidence", 0.0)

                    if status_raw == "MENGANTUK_MICROSLEEP_DAN_MENGUAP":
                        status_text = f"BAHAYA: MICROSLEEP + MENGUAP ({conf*100:.0f}%)"
                        status_color = (0, 0, 255)
                        self.alarm.trigger_beep(2000, 350)
                    elif status_raw == "MENGANTUK_MICROSLEEP":
                        status_text = f"BAHAYA: MICROSLEEP ({conf*100:.0f}%)"
                        status_color = (0, 0, 255)
                        self.alarm.trigger_beep(1800, 300)
                    elif status_raw == "MENGUAP":
                        status_text = "PERINGATAN: MENGUAP"
                        status_color = (0, 215, 255)
                        self.alarm.trigger_beep(1200, 200)
                    elif status_raw == "KEDIPAN / MATA TERTUTUP":
                        status_text = f"KEDIPAN NORMAL ({res['consecutive_drowsy']} fr)"
                        status_color = (255, 200, 0)
                    else:
                        status_text = f"FOKUS / BUGAR ({conf*100:.0f}%)"
                        status_color = (0, 255, 0)

                if is_alert:
                    self._log_to_db_if_needed(status_raw, ear_avg, mar, conf)

            if mode == "RULE_BASED":
                blinks = self.rule_detector.total_blinks
                yawns = self.rule_detector.total_yawns
                closed_cnt = self.rule_detector.eye_closed_counter
                closed_max = self.rule_detector.drowsy_min_frames
            else:
                blinks = self.ml_predictor.total_blinks
                yawns = self.ml_predictor.total_yawns
                closed_cnt = self.ml_predictor.consecutive_drowsy_frames
                closed_max = self.ml_predictor.drowsy_min_frames

            drowsy_ratio = min(100, int((closed_cnt / max(1, closed_max)) * 100))

            # Overlay minimal & bersih pada video feed web
            if is_alert:
                cv2.rectangle(frame, (0, 0), (w, h), status_color, 8)
            cv2.rectangle(frame, (10, 10), (min(w - 10, 440), 46), (20, 20, 20), -1)
            cv2.putText(frame, status_text, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

            ret, buffer = cv2.imencode(".jpg", frame)
            if ret:
                with self.lock:
                    self.latest_jpeg = buffer.tobytes()
                    self.live_state = {
                        "status": status_text,
                        "status_raw": status_raw,
                        "ear": round(ear_avg, 3),
                        "mar": round(mar, 3),
                        "fps": round(fps, 1),
                        "total_blinks": blinks,
                        "total_yawns": yawns,
                        "drowsy_ratio": drowsy_ratio,
                        "alert": is_alert,
                        "active_mode": mode,
                        "active_worker_id": worker_id
                    }

        cap.release()


# Inisialisasi Database & Camera Monitor
db.init_db()
monitor = CameraAIMonitor()


def generate_mjpeg():
    while True:
        with monitor.lock:
            frame_bytes = monitor.latest_jpeg
        if frame_bytes is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(0.03)


# --- ROUTES HALAMAN & API ---
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/live_status")
def api_live_status():
    with monitor.lock:
        state = dict(monitor.live_state)
    stats = db.get_dashboard_stats()
    return jsonify({"live": state, "stats": stats})


@app.route("/api/switch_mode", methods=["POST"])
def api_switch_mode():
    data = request.get_json(silent=True) or {}
    new_mode = data.get("mode")
    with monitor.lock:
        if new_mode in ("RULE_BASED", "MACHINE_LEARNING"):
            monitor.active_mode = new_mode
        else:
            monitor.active_mode = (
                "RULE_BASED" if monitor.active_mode == "MACHINE_LEARNING" else "MACHINE_LEARNING"
            )
        current = monitor.active_mode
    return jsonify({"active_mode": current})


@app.route("/api/set_worker", methods=["POST"])
def api_set_worker():
    data = request.get_json(silent=True) or {}
    worker_id = int(data.get("worker_id", 1))
    with monitor.lock:
        monitor.active_worker_id = worker_id
    return jsonify({"active_worker_id": worker_id})


@app.route("/api/reset_stats", methods=["POST"])
def api_reset_stats():
    with monitor.lock:
        monitor.rule_detector.reset()
        monitor.ml_predictor.reset()
    return jsonify({"success": True})


@app.route("/api/workers", methods=["GET", "POST"])
def api_workers():
    if request.method == "GET":
        return jsonify(db.get_workers())

    data = request.get_json(silent=True) or {}
    code = data.get("worker_code", "")
    name = data.get("name", "")
    division = data.get("division", "")
    shift = data.get("shift", "")

    if not all([code, name, division, shift]):
        return jsonify({"success": False, "error": "Semua kolom wajib diisi."}), 400

    res = db.add_worker(code, name, division, shift)
    if not res["success"]:
        return jsonify(res), 400
    return jsonify(res), 201


@app.route("/api/workers/<int:worker_id>", methods=["DELETE"])
def api_delete_worker(worker_id):
    db.delete_worker(worker_id)
    return jsonify({"success": True})


@app.route("/api/logs", methods=["GET"])
def api_logs():
    return jsonify(db.get_logs(limit=100))


@app.route("/api/logs/<int:log_id>/handle", methods=["POST"])
def api_handle_log(log_id):
    db.mark_log_handled(log_id)
    return jsonify({"success": True})


@app.route("/api/export_csv")
def api_export_csv():
    logs = db.get_logs(limit=1000)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "ID", "Timestamp", "Kode Pekerja", "Nama Pekerja", "Divisi",
        "Shift", "Mode Deteksi", "Jenis Insiden", "EAR", "MAR", "Confidence", "Status Tindak Lanjut"
    ])
    for row in logs:
        writer.writerow([
            row["id"], row["timestamp"], row["worker_code"], row["worker_name"],
            row["division"], row["shift"], row["mode"], row["event_type"],
            row["ear"], row["mar"], row["confidence"], row["status_tindak_lanjut"]
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=laporan_insiden_kantuk_k3.csv"}
    )


if __name__ == "__main__":
    print("=" * 65)
    print(" SISTEM INFORMASI PEMANTAUAN KANTUK K3 (KELOMPOK 11)")
    print(" Buka browser Anda ke: http://127.0.0.1:5000")
    print("=" * 65)
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
