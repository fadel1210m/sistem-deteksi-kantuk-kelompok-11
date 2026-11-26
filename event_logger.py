"""
Modul Pencatat Kejadian (Event Logger) untuk Sistem Deteksi Kantuk
Kelompok 11 - Machine Learning (Universitas Andalas)

Mencatat setiap kejadian kantuk (Microsleep / Menguap) ke file CSV beserta timestamp,
mode deteksi, nilai EAR, MAR, dan tingkat kepercayaan model.
Dilengkapi mekanisme cooldown agar tidak menulis berulang-ulang pada frame yang sama.
"""

import os
import csv
import time
from datetime import datetime


class DrowsinessEventLogger:
    def __init__(self, log_file: str = "drowsiness_events.csv", cooldown_seconds: float = 3.0):
        self.log_file = log_file
        self.cooldown_seconds = cooldown_seconds
        self.last_logged_time = {}
        self.total_logged = 0

        self._ensure_header()

    def _ensure_header(self):
        """Membuat file CSV dengan header jika file belum ada atau kosong."""
        if not os.path.exists(self.log_file) or os.path.getsize(self.log_file) == 0:
            with open(self.log_file, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "mode",
                    "event_type",
                    "ear",
                    "mar",
                    "confidence"
                ])

    def log_event(
        self,
        event_type: str,
        mode: str,
        ear: float,
        mar: float,
        confidence: float = 1.0
    ) -> bool:
        """
        Mencatat kejadian ke CSV jika melewati masa cooldown untuk event_type tersebut.
        Mengembalikan True jika berhasil dicatat, False jika masih dalam cooldown.
        """
        now_ts = time.time()
        last_ts = self.last_logged_time.get(event_type, 0.0)

        if (now_ts - last_ts) < self.cooldown_seconds:
            return False

        self.last_logged_time[event_type] = now_ts
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(self.log_file, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp_str,
                mode,
                event_type,
                f"{ear:.4f}",
                f"{mar:.4f}",
                f"{confidence:.4f}"
            ])

        self.total_logged += 1
        print(
            f"[LOG #{self.total_logged} | {timestamp_str}] "
            f"{event_type} | Mode: {mode} | EAR: {ear:.3f} | MAR: {mar:.3f}"
        )
        return True
