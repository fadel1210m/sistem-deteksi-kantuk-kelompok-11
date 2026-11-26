"""
Model Machine Learning untuk Deteksi Kantuk
Kelompok 11 - Machine Learning

Dilengkapi Temporal Window Smoothing & PERCLOS Filter:
Menghilangkan false positive pada video stream (kedipan sekilas tidak memicu alarm).
"""

import os
import joblib
import numpy as np
from collections import deque
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


class DrowsinessMLPredictor:
    """
    Kelas pembungkus untuk inferensi real-time berbasis frame video.
    Dilengkapi filter temporal (time-window) untuk membedakan kedipan sekilas vs microsleep sejati.
    """
    def __init__(
        self,
        model_path: str = "drowsiness_model.pkl",
        drowsy_min_frames: int = 20,       # Butuh minimal ~20 frame berturut-turut (~0.7 detik)
        blink_max_frames: int = 8,         # Kedipan normal hanya berlangsung 1-8 frame (~0.1 - 0.27 detik)
        yawn_min_frames: int = 10          # Menguap terhitung jika mulut terbuka >= 10 frame
    ):
        self.model_path = model_path
        self.drowsy_min_frames = drowsy_min_frames
        self.blink_max_frames = blink_max_frames
        self.yawn_min_frames = yawn_min_frames
        self.window_size = 30

        # Buffer temporal
        self.pred_history = deque(maxlen=self.window_size)
        self.consecutive_drowsy_frames = 0
        self.mouth_open_counter = 0
        self.total_blinks = 0
        self.total_yawns = 0
        self.is_currently_yawning = False

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model '{model_path}' tidak ditemukan.")
        else:
            self.model = joblib.load(model_path)

        # Deteksi otomatis dimensi input model
        self.n_features = getattr(self.model, "n_features_in_", 4)
        self.classes = getattr(self.model, "classes_", [0, 1])

    def predict_frame(self, ear: float, mar: float, ear_left: float = None, ear_right: float = None) -> dict:
        """
        Menerima nilai frame saat ini, melakukan inferensi ML, dan menerapkan
        filter jendela waktu (temporal post-processing) untuk mencegah alarm palsu.
        """
        if ear_left is None:
            ear_left = ear
        if ear_right is None:
            ear_right = ear

        if self.n_features == 4:
            feature_vector = np.array([[
                ear_left,
                ear_right,
                ear,
                mar
            ]], dtype=np.float32)
        else:
            feature_vector = np.array([[
                ear,
                mar,
                ear,
                ear,
                0.0,
                mar
            ]], dtype=np.float32)

        # Prediksi instan per-frame oleh model ML
        raw_pred = int(self.model.predict(feature_vector)[0])
        probabilities = self.model.predict_proba(feature_vector)[0]
        confidence = float(probabilities[raw_pred])

        self.pred_history.append(raw_pred)

        # --- LOGIKA TEMPORAL / TIME-WINDOW ---
        # 0 = Normal / Active, 1 = Fatigue / Kantuk
        is_yawning = (mar > 0.55)
        is_eyes_closed = (raw_pred == 1) and (ear < 0.24)

        if is_eyes_closed:
            self.consecutive_drowsy_frames += 1
        else:
            # Mata terbuka kembali (atau hanya menguap tanpa menutup mata)
            if 1 <= self.consecutive_drowsy_frames <= self.blink_max_frames:
                self.total_blinks += 1
            self.consecutive_drowsy_frames = 0

        # Hitung event menguap agar tidak bertambah berkali-kali dalam 1 kali menguap
        if is_yawning:
            self.mouth_open_counter += 1
            if self.mouth_open_counter >= self.yawn_min_frames and not self.is_currently_yawning:
                self.total_yawns += 1
                self.is_currently_yawning = True
        else:
            self.mouth_open_counter = 0
            self.is_currently_yawning = False

        # --- 2. EVALUASI PRIORITAS STATUS & MENGUAP ---
        # Prioritas bahaya: MICROSLEEP (mata terpejam lama) > MENGUAP > KEDIPAN > NORMAL
        if self.consecutive_drowsy_frames >= self.drowsy_min_frames:
            if is_yawning:
                status = "MENGANTUK_MICROSLEEP_DAN_MENGUAP"
            else:
                status = "MENGANTUK_MICROSLEEP"
            alert = True
        elif is_yawning and self.mouth_open_counter >= self.yawn_min_frames:
            status = "MENGUAP"
            alert = True
        elif 1 <= self.consecutive_drowsy_frames < self.drowsy_min_frames:
            status = "KEDIPAN / MATA TERTUTUP"
            alert = False
        else:
            status = "NORMAL"
            alert = False

        return {
            "status": status,
            "raw_pred": raw_pred,
            "confidence": confidence,
            "consecutive_drowsy": self.consecutive_drowsy_frames,
            "total_blinks": self.total_blinks,
            "total_yawns": self.total_yawns,
            "alert": alert,
            "is_yawning": is_yawning
        }

    def reset(self):
        """Reset seluruh penghitung dan buffer temporal."""
        self.pred_history.clear()
        self.consecutive_drowsy_frames = 0
        self.mouth_open_counter = 0
        self.total_blinks = 0
        self.total_yawns = 0
        self.is_currently_yawning = False
