"""
Aplikasi Utama Deteksi Kantuk Real-Time Berbasis Komputer Vision & Machine Learning
Kelompok 11 - Machine Learning (Universitas Andalas)

Kompatibel dengan semua versi MediaPipe:
- Versi Baru (MediaPipe Tasks API / FaceLandmarker)
- Versi Klasik (mp.solutions.face_mesh)
"""

import os
import sys

# Matikan log verbose TensorFlow / oneDNN agar tampilan terminal bersih
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import time
import urllib.request
import threading
import numpy as np

# Cek pustaka OpenCV & MediaPipe
try:
    import cv2
    import mediapipe as mp
except ImportError:
    print("\n[PERINGATAN] OpenCV atau MediaPipe belum terinstal.")
    print("Silakan jalankan: pip install -r requirements.txt\n")
    sys.exit(1)

from feature_extraction import extract_features_from_landmarks
from rule_based_detector import RuleBasedDrowsinessDetector
from drowsiness_ml_model import DrowsinessMLPredictor
from event_logger import DrowsinessEventLogger

# Cek ketersediaan winsound untuk alarm audio di Windows
try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


class UniversalFaceMesh:
    """
    Adapter universal untuk mendukung:
    1. MediaPipe versi lama (mp.solutions.face_mesh)
    2. MediaPipe versi baru (mp.tasks.vision.FaceLandmarker)
    """
    def __init__(self, model_asset_path: str = "face_landmarker.task"):
        self.model_path = model_asset_path
        self.mode = None

        # Cek apakah mp.solutions tersedia
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self.mode = "SOLUTIONS"
            self.detector = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        else:
            self.mode = "TASKS"
            self._ensure_model_exists()
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            base_options = python.BaseOptions(model_asset_path=self.model_path)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1
            )
            self.detector = vision.FaceLandmarker.create_from_options(options)

    def _ensure_model_exists(self):
        """Otomatis mengunduh model face_landmarker.task jika belum ada (~3.7MB)."""
        if not os.path.exists(self.model_path):
            print(f"[INFO] Mengunduh model pendukung '{self.model_path}' (~3.7MB)...")
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            urllib.request.urlretrieve(url, self.model_path)
            print("[INFO] Unduhan selesai.")

    def process(self, rgb_frame):
        """
        Mengembalikan daftar landmark dari wajah yang terdeteksi, atau None jika tidak ada.
        Format output seragam: objek/list titik dengan properti .x dan .y (0.0 s.d 1.0)
        """
        if self.mode == "SOLUTIONS":
            results = self.detector.process(rgb_frame)
            if results.multi_face_landmarks:
                return results.multi_face_landmarks[0].landmark
            return None
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = self.detector.detect(mp_image)
            if detection_result.face_landmarks and len(detection_result.face_landmarks) > 0:
                return detection_result.face_landmarks[0]
            return None


class SoundAlarm:
    """Pemutar alarm audio di background thread agar tidak memblokir render frame video."""
    def __init__(self):
        self.is_playing = False

    def trigger_beep(self, freq: int = 1500, duration_ms: int = 350):
        if not HAS_WINSOUND or self.is_playing:
            return

        def _play():
            self.is_playing = True
            try:
                winsound.Beep(freq, duration_ms)
            except Exception:
                pass
            finally:
                self.is_playing = False

        thread = threading.Thread(target=_play, daemon=True)
        thread.start()


def main():
    print("=" * 65)
    print(" SISTEM DETEKSI KANTUK SECARA REAL-TIME (KELOMPOK 11)")
    print(" Tekan 'Q' untuk keluar, 'M' untuk ganti mode, 'R' untuk reset")
    print("=" * 65)

    # Inisialisasi Detektor & Universal FaceMesh
    face_mesh = UniversalFaceMesh()
    rule_detector = RuleBasedDrowsinessDetector(
        ear_threshold=0.22,
        mar_threshold=0.55,
        blink_max_frames=8,
        drowsy_min_frames=25,
        yawn_min_frames=18
    )
    ml_predictor = DrowsinessMLPredictor("drowsiness_model.pkl")
    event_logger = DrowsinessEventLogger("drowsiness_events.csv", cooldown_seconds=3.0)
    alarm = SoundAlarm()

    active_mode = "RULE_BASED"  # Pilihan: 'RULE_BASED' atau 'MACHINE_LEARNING'

    # Inisialisasi Kamera Webcam (0: kamera default laptop)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera webcam tidak dapat diakses atau sedang digunakan aplikasi lain.")
        return

    prev_time = time.time()

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("[INFO] Tidak dapat menerima frame dari webcam.")
            break

        # Flip horizontal agar seperti cermin
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Hitung FPS
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 30.0
        prev_time = curr_time

        # Preprocessing: BGR ke RGB untuk MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        landmarks = face_mesh.process(rgb_frame)

        status_text = "TIDAK ADA WAJAH"
        status_color = (128, 128, 128)
        ear_avg = 0.0
        mar = 0.0
        is_alert = False

        if landmarks is not None:
            feats = extract_features_from_landmarks(landmarks, w, h)
            ear_avg = feats["ear_avg"]
            mar = feats["mar"]

            # Visualisasi Landmark & Kontur Mata serta Mulut
            left_eye_arr = np.array([[int(p[0]), int(p[1])] for p in feats["left_eye_pts"]], dtype=np.int32)
            right_eye_arr = np.array([[int(p[0]), int(p[1])] for p in feats["right_eye_pts"]], dtype=np.int32)
            mouth_arr = np.array([[int(p[0]), int(p[1])] for p in feats["mouth_pts"]], dtype=np.int32)

            cv2.polylines(frame, [left_eye_arr], isClosed=True, color=(0, 255, 255), thickness=1)
            cv2.polylines(frame, [right_eye_arr], isClosed=True, color=(0, 255, 255), thickness=1)
            cv2.polylines(frame, [mouth_arr], isClosed=True, color=(255, 100, 255), thickness=1)

            for pt in feats["left_eye_pts"] + feats["right_eye_pts"]:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (0, 255, 255), -1)
            for pt in feats["mouth_pts"]:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (255, 100, 255), -1)

            # Klasifikasi sesuai Mode Aktif
            conf = 1.0
            if active_mode == "RULE_BASED":
                res = rule_detector.update(ear_avg, mar)
                status_raw = res["status"]
                is_alert = res["alert"]

                if status_raw == "MENGANTUK_MICROSLEEP_DAN_MENGUAP":
                    status_text = "BAHAYA: MICROSLEEP + MENGUAP!"
                    status_color = (0, 0, 255)  # Merah
                    alarm.trigger_beep(2000, 400)
                elif status_raw == "MENGANTUK_MICROSLEEP":
                    status_text = "BAHAYA: MENGANTUK / MICROSLEEP!"
                    status_color = (0, 0, 255)  # Merah
                    alarm.trigger_beep(1800, 350)
                elif status_raw == "MENGUAP":
                    status_text = "PERINGATAN: MENGUAP (YAWN)!"
                    status_color = (0, 215, 255)  # Oranye
                    alarm.trigger_beep(1200, 200)
                elif status_raw == "MATA_TERTUTUP_RINGAN":
                    status_text = "KEDIPAN / MATA TERTUTUP"
                    status_color = (255, 200, 0)
                else:
                    status_text = "FOKUS / NORMAL"
                    status_color = (0, 255, 0)  # Hijau

            else:  # MACHINE LEARNING MODE
                res = ml_predictor.predict_frame(
                    ear=ear_avg,
                    mar=mar,
                    ear_left=feats["ear_left"],
                    ear_right=feats["ear_right"]
                )
                status_raw = res["status"]
                is_alert = res["alert"]
                conf = res.get("confidence", 0.0)

                if status_raw == "MENGANTUK_MICROSLEEP_DAN_MENGUAP":
                    status_text = f"BAHAYA: MICROSLEEP + MENGUAP! ({conf*100:.0f}%)"
                    status_color = (0, 0, 255)
                    alarm.trigger_beep(2000, 400)
                elif status_raw == "MENGANTUK_MICROSLEEP":
                    status_text = f"BAHAYA: MICROSLEEP ({conf*100:.0f}%)"
                    status_color = (0, 0, 255)
                    alarm.trigger_beep(1800, 350)
                elif status_raw == "MENGUAP":
                    status_text = "PERINGATAN: MENGUAP (YAWN)!"
                    status_color = (0, 215, 255)
                    alarm.trigger_beep(1200, 200)
                elif status_raw == "KEDIPAN / MATA TERTUTUP":
                    status_text = f"ML: KEDIPAN NORMAL ({res['consecutive_drowsy']} frame)"
                    status_color = (255, 200, 0)
                else:
                    status_text = f"ML: FOKUS / NORMAL ({conf*100:.0f}%)"
                    status_color = (0, 255, 0)

            # Catat kejadian bahaya/menguap ke drowsiness_events.csv (dengan cooldown)
            if is_alert:
                event_logger.log_event(
                    event_type=status_raw,
                    mode=active_mode,
                    ear=ear_avg,
                    mar=mar,
                    confidence=conf
                )

        # Ambil statistik & progress meter sesuai mode aktif
        if active_mode == "RULE_BASED":
            disp_blinks = rule_detector.total_blinks
            disp_yawns = rule_detector.total_yawns
            closed_cnt = rule_detector.eye_closed_counter
            closed_max = rule_detector.drowsy_min_frames
        else:
            disp_blinks = ml_predictor.total_blinks
            disp_yawns = ml_predictor.total_yawns
            closed_cnt = ml_predictor.consecutive_drowsy_frames
            closed_max = ml_predictor.drowsy_min_frames

        # --- HUD (Head-Up Display) Overlay ---
        panel_w = min(w - 20, 560)
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 195), (20, 20, 20), -1)
        # Bottom shortcut bar
        cv2.rectangle(overlay, (0, h - 32), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)

        cv2.putText(frame, "SISTEM DETEKSI KANTUK [Kelompok 11]", (22, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(frame, f"Mode Aktif: {active_mode}", (22, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 255), 1)
        cv2.putText(frame, f"FPS: {fps:.1f}  |  EAR: {ear_avg:.3f}  |  MAR: {mar:.3f}", (22, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
        cv2.putText(frame, f"Kedipan: {disp_blinks}  |  Menguap: {disp_yawns}", (22, 106),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

        # Drowsy Meter Progress Bar
        ratio = min(1.0, closed_cnt / max(1, closed_max))
        bar_x, bar_y, bar_w, bar_h = 22, 120, 220, 12
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (70, 70, 70), -1)
        bar_color = (0, 255, 0) if ratio < 0.4 else ((0, 215, 255) if ratio < 1.0 else (0, 0, 255))
        if ratio > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * ratio), bar_y + bar_h), bar_color, -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
        cv2.putText(frame, f"Drowsy Meter: {int(ratio * 100)}%", (bar_x + bar_w + 12, bar_y + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)

        # Status Banner
        cv2.putText(frame, f"STATUS: {status_text}", (22, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2)

        # Bottom shortcut hint
        cv2.putText(frame, "[M] Ganti Mode   |   [R] Reset Statistik   |   [Q / Esc] Keluar",
                    (15, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1)

        # Border alert jika bahaya
        if is_alert:
            cv2.rectangle(frame, (0, 0), (w, h), status_color, 8)

        cv2.imshow("Kelompok 11 - Drowsiness Detection System", frame)

        # Interaksi Keyboard
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 'q' atau Esc
            break
        elif key == ord('m') or key == ord('M'):
            active_mode = "MACHINE_LEARNING" if active_mode == "RULE_BASED" else "RULE_BASED"
            print(f"[+] Berganti mode ke: {active_mode}")
        elif key == ord('r') or key == ord('R'):
            rule_detector.reset()
            ml_predictor.reset()
            print("[+] Counter statistik di-reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
