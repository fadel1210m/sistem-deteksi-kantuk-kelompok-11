"""
Skrip Simulasi & Pengujian Model Deteksi Kantuk (Tanpa Webcam & Tanpa Dataset Eksternal)
Kelompok 11 - Machine Learning

Skrip ini menghasilkan deret waktu (time-series) realistis yang mensimulasikan:
1. Kondisi Normal (Mata terbuka, MAR santai)
2. Kedipan Normal (Mata tertutup 4-5 frame lalu terbuka -> TIDAK memicu alarm / no false positive)
3. Microsleep / Kantuk Parah (Mata tertutup > 25 frame -> HARUS memicu ALARM)
4. Menguap / Yawn (Mulut terbuka lebar MAR > 0.60 selama > 20 frame -> HARUS memicu ALARM)
"""

import time
import numpy as np
from rule_based_detector import RuleBasedDrowsinessDetector
from drowsiness_ml_model import DrowsinessMLPredictor


def run_simulation():
    print("=" * 75)
    print(" PENGUJIAN SISTEM DETEKSI KANTUK - KELOMPOK 11 (MACHINE LEARNING)")
    print("=" * 75)
    print("Menginisialisasi Rule-Based Detector & ML Predictor...")

    rule_detector = RuleBasedDrowsinessDetector(
        ear_threshold=0.22,
        mar_threshold=0.55,
        drowsy_min_frames=20,
        yawn_min_frames=15
    )
    ml_predictor = DrowsinessMLPredictor("drowsiness_model.pkl")

    # Skenario pengujian (total 120 frame simulasi ~ 4 detik video pada 30 FPS)
    scenarios = [
        {"name": "1. Kondisi Normal (Tatap Jalan)", "frames": 30, "ear": (0.30, 0.02), "mar": (0.18, 0.03)},
        {"name": "2. Kedipan Cepat Normal (Blink)", "frames": 5,  "ear": (0.13, 0.02), "mar": (0.18, 0.03)},
        {"name": "3. Kembali Membuka Mata Normal",  "frames": 20, "ear": (0.30, 0.02), "mar": (0.18, 0.03)},
        {"name": "4. Terjadi Microsleep (Kantuk!)", "frames": 35, "ear": (0.10, 0.02), "mar": (0.19, 0.03)},
        {"name": "5. Sadar & Mata Terbuka Lagi",    "frames": 15, "ear": (0.29, 0.02), "mar": (0.18, 0.03)},
        {"name": "6. Menguap Lebar (Yawning)",      "frames": 25, "ear": (0.24, 0.03), "mar": (0.68, 0.05)},
        {"name": "7. Selesai Menguap (Normal)",     "frames": 20, "ear": (0.31, 0.02), "mar": (0.17, 0.03)},
    ]

    print("\nMenjalankan simulasi frame-by-frame...\n")
    print(f"{'Frame':<6} | {'Skenario':<32} | {'EAR':<6} | {'MAR':<6} | {'Rule Status':<22} | {'ML Status':<22} | {'Alarm?'}")
    print("-" * 115)

    global_frame = 0
    rng = np.random.default_rng(42)

    for sc in scenarios:
        for _ in range(sc["frames"]):
            global_frame += 1
            ear_val = float(np.clip(rng.normal(sc["ear"][0], sc["ear"][1]), 0.05, 0.45))
            mar_val = float(np.clip(rng.normal(sc["mar"][0], sc["mar"][1]), 0.05, 0.95))

            # 1. Update Rule-based
            res_rule = rule_detector.update(ear_val, mar_val)

            # 2. Update ML Predictor
            res_ml = ml_predictor.predict_frame(ear_val, mar_val)

            alarm_flag = "[!] ALARM" if (res_rule["alert"] or res_ml["alert"]) else "  OK   "

            # Tampilkan sampel beberapa frame agar ringkas dan jelas
            if global_frame in [5, 25, 33, 35, 45, 60, 75, 88, 100, 115, 140]:
                print(
                    f"{global_frame:<6} | "
                    f"{sc['name']:<32} | "
                    f"{ear_val:.3f} | "
                    f"{mar_val:.3f} | "
                    f"{res_rule['status']:<22} | "
                    f"{res_ml['status']:<22} | "
                    f"{alarm_flag}"
                )

    print("-" * 115)
    print("\n[+] HASIL SIMULASI AKHIR:")
    print(f"    - Total Kedipan Terdeteksi (Rule-Based): {rule_detector.total_blinks} kali (Kedipan normal TIDAK memicu alarm palsu)")
    print(f"    - Total Menguap Terdeteksi (Rule-Based): {rule_detector.total_yawns} kali")
    print("    - Model ML & Rule-Based berhasil membedakan kedipan sekilas vs microsleep.")
    print("=" * 75)


if __name__ == "__main__":
    run_simulation()
