"""
Model Deteksi Kantuk Berbasis Aturan Geometri & Time-Window (EAR & MAR)
Solusi untuk menghindari false positive akibat kedipan normal sesuai Progress Report 1.
Kelompok 11 - Machine Learning
"""

import time


class RuleBasedDrowsinessDetector:
    def __init__(
        self,
        ear_threshold: float = 0.22,
        mar_threshold: float = 0.55,
        blink_max_frames: int = 8,          # Kedipan normal: 1-8 frame (~0.1 - 0.27 detik pada 30 FPS)
        drowsy_min_frames: int = 25,        # Microsleep / Kantuk: > 25 frame (~0.8 - 1.0+ detik)
        yawn_min_frames: int = 20           # Menguap: > 20 frame berturut-turut
    ):
        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold
        self.blink_max_frames = blink_max_frames
        self.drowsy_min_frames = drowsy_min_frames
        self.yawn_min_frames = yawn_min_frames

        # State counters
        self.eye_closed_counter = 0
        self.mouth_open_counter = 0

        # Statistik akumulatif
        self.total_blinks = 0
        self.total_yawns = 0
        self.is_currently_yawning = False

    def update(self, ear: float, mar: float) -> dict:
        """
        Memperbarui status frame saat ini dan mengembalikan status klasifikasi.
        
        Output:
            dict: {
                'status': 'NORMAL' | 'KEDIPAN' | 'MENGANTUK_MICROSLEEP' | 'MENGUAP',
                'alert': bool,
                'eye_closed_counter': int,
                'mouth_open_counter': int,
                'total_blinks': int,
                'total_yawns': int
            }
        """
        status = "NORMAL"
        alert = False

        # --- 1. Evaluasi Mata (EAR & Time-Window) ---
        if ear < self.ear_threshold:
            self.eye_closed_counter += 1
            if self.eye_closed_counter >= self.drowsy_min_frames:
                status = "MENGANTUK_MICROSLEEP"
                alert = True
            else:
                status = "MATA_TERTUTUP_RINGAN"
        else:
            # Jika mata terbuka kembali setelah tertutup sebentar -> Terhitung sebagai kedipan normal
            if 1 <= self.eye_closed_counter <= self.blink_max_frames:
                self.total_blinks += 1
            self.eye_closed_counter = 0

        # --- 2. Evaluasi Mulut (MAR & Menguap) ---
        if mar > self.mar_threshold:
            self.mouth_open_counter += 1
            if self.mouth_open_counter >= self.yawn_min_frames:
                if status == "MENGANTUK_MICROSLEEP":
                    status = "MENGANTUK_MICROSLEEP_DAN_MENGUAP"
                elif status != "MENGANTUK_MICROSLEEP_DAN_MENGUAP":
                    status = "MENGUAP"
                if not self.is_currently_yawning:
                    self.total_yawns += 1
                    self.is_currently_yawning = True
                alert = True
        else:
            self.mouth_open_counter = 0
            self.is_currently_yawning = False

        # Status default jika tidak ada anomali
        if self.eye_closed_counter == 0 and self.mouth_open_counter == 0 and status == "NORMAL":
            status = "NORMAL"

        return {
            "status": status,
            "alert": alert,
            "eye_closed_counter": self.eye_closed_counter,
            "mouth_open_counter": self.mouth_open_counter,
            "total_blinks": self.total_blinks,
            "total_yawns": self.total_yawns
        }

    def reset(self):
        """Reset seluruh penghitung dan status."""
        self.eye_closed_counter = 0
        self.mouth_open_counter = 0
        self.total_blinks = 0
        self.total_yawns = 0
        self.is_currently_yawning = False
