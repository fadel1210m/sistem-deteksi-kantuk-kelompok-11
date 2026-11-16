# Sistem Deteksi Kantuk Real-Time Berbasis Computer Vision & Machine Learning
**Tugas Besar Machine Learning - Kelompok 11 (Universitas Andalas)**

---

## 📌 Ringkasan Proyek
Berdasarkan dokumen `progress_report_1_machine_learning.md`, sistem ini dirancang untuk mendeteksi kelelahan dan *microsleep* secara *non-invasive* (tanpa sensor fisik pada tubuh) menggunakan webcam standar.

Sistem mengatasi kendala utama (*false positive* akibat kedipan normal) dengan menerapkan **konsep jendela waktu (time-window buffering)** dan klasifikasi **Machine Learning (Random Forest)** berbasis fitur **Eye Aspect Ratio (EAR)** dan **Mouth Aspect Ratio (MAR)**.

---

## 📁 Struktur Berkas Proyek

| Berkas / Folder | Deskripsi |
| :--- | :--- |
| `dataset/0 FaceImages/` | Dataset gambar wajah dari Kaggle: subfolder `Active Subjects` (4.560 gambar) dan `Fatigue Subjects` (4.560 gambar). |
| `extract_and_train.py` | Skrip otomatis untuk membaca dataset gambar, mengekstrak fitur EAR & MAR dengan MediaPipe, menyimpan ke `dataset_features.csv`, dan melatih model Machine Learning riil. |
| `dataset_features.csv` | File tabular hasil ekstraksi fitur EAR & MAR dari ribuan gambar dataset riil. |
| `feature_extraction.py` | Modul ekstraksi koordinat MediaPipe Face Mesh, perhitungan nilai EAR dan MAR. |
| `rule_based_detector.py` | Model berbasis ambang batas (*threshold*) geometri & *time-window* (membedakan kedipan sekilas 0.1–0.3 detik vs microsleep > 0.8–1.0 detik). |
| `drowsiness_ml_model.py` | Modul Machine Learning (*Random Forest*) untuk inferensi *real-time*. |
| `drowsiness_model.pkl` | Bobot model klasifikasi terlatih (*trained model*). |
| `run_simulation_test.py` | Skrip pengujian simulasi tanpa webcam/dataset untuk memvalidasi performa deteksi. |
| `main_app.py` | Aplikasi *real-time* berbasis webcam dengan OpenCV GUI HUD, visualisasi landmark, tombol switch mode ('M'), dan alarm audio. |
| `requirements.txt` | Daftar dependensi pustaka Python. |

---

## ⚙️ Formula Matematis

### 1. Eye Aspect Ratio (EAR)
$$EAR = \frac{||p_2 - p_6|| + ||p_3 - p_5||}{2 \cdot ||p_1 - p_4||}$$
- **Mata Terbuka:** Nilai $EAR \approx 0.28 - 0.35$
- **Mata Tertutup / Terpejam:** Nilai $EAR < 0.22$

### 2. Mouth Aspect Ratio (MAR)
$$MAR = \frac{||p_2 - p_8|| + ||p_3 - p_7|| + ||p_4 - p_6||}{2 \cdot ||p_1 - p_5||}$$
- **Mulut Normal / Santai:** Nilai $MAR \approx 0.15 - 0.25$
- **Menguap (Yawn):** Nilai $MAR > 0.55$

---

## 🚀 Panduan Menjalankan

### Langkah 1: Ekstraksi Fitur & Pelatihan Model dari Dataset Riil
Jalankan skrip berikut untuk mengekstrak fitur EAR/MAR dari gambar di `dataset/` dan melatih model:
```powershell
python extract_and_train.py
```
*Skrip ini akan menghasilkan metrik evaluasi lengkap (Akurasi, Presisi, Recall, F1-Score, dan Confusion Matrix) yang bisa langsung Anda gunakan untuk Laporan Progres 2 / Laporan Akhir.*

### Langkah 2: Menjalankan Sistem Real-Time via Webcam
```powershell
python main_app.py
```
**Kontrol Tombol:**
- **`M`**: Berganti antara mode **Rule-Based** dan **Machine Learning**.
- **`R`**: Reset penghitung kedipan dan menguap.
- **`Q`** atau **`Esc`**: Keluar dari aplikasi.
