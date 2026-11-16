# PROGRESS REPORT 2: MACHINE LEARNING

**Judul Project:** Sistem Deteksi Kantuk secara Real-Time Berbasis Computer Vision & Machine Learning  
*(Pendekatan Non-Invasif Menggunakan MediaPipe Face Mesh, Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), dan Model Klasifikasi Terlatih)*

**Kelompok:** Kelompok 11  
**Anggota Tim:**
1. Fadel Muhammad (2411522029)
2. Muhammad Zada Aufa Ningrat (2411522035)
3. Daffa Valiant Hansen (2411523004)

---

## 1. Pengembangan dan Eksperimen Model Machine Learning

### 1.1 Dataset dan Fitur yang Digunakan
Pada tahap Progress Report 2, tim telah berhasil mengintegrasikan dataset nyata yang sebelumnya dieksplorasi pada Progress Report 1:
* **Sumber Dataset:** *Drowsiness Prediction Dataset* (Kaggle / MRL Dataset).
* **Ukuran & Distribusi Data:** Total **9.120 citra wajah** beresolusi $480 \times 640$ piksel dengan distribusi kelas seimbang (*balanced 50:50*):
  * **Kelas 0 (*Active Subjects*):** 4.560 citra wajah subjek terjaga/aktif/fokus (mata terbuka normal).
  * **Kelas 1 (*Fatigue Subjects*):** 4.560 citra wajah subjek lelah/mengantuk/menguap.
* **Fitur yang Digunakan:**
  Alih-alih melatih citra piksel mentah yang membebani komputasi *real-time*, tim menerapkan reduksi dimensionalitas berbasis *facial landmarks* MediaPipe yang menghasilkan **4 fitur numerik utama**:
  1. `ear_left`: *Eye Aspect Ratio* mata kiri.
  2. `ear_right`: *Eye Aspect Ratio* mata kanan.
  3. `ear_avg`: Rata-rata bukaan kedua mata $\frac{EAR_{kiri} + EAR_{kanan}}{2}$.
  4. `mar`: *Mouth Aspect Ratio* bukaan bibir bagian dalam.
* **Penyesuaian dari Progress Report 1:**
  Pada Progress Report 1, sistem baru mengandalkan aturan ambang batas statis (*geometric rule-based threshold*). Pada Progress Report 2, tim berhasil membangun pipeline otomatis untuk mengekstrak fitur EAR & MAR dari ribuan citra ke dalam file tabular `dataset_features.csv` dan melatih model klasifikasi *Machine Learning* yang terverifikasi secara matematis.

```
                    ┌────────────────────────────┐
                    │ Citra Wajah (Kaggle / Cam) │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │    MediaPipe Face Mesh     │
                    │   (468 Facial Landmarks)   │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │    Feature Engineering     │
                    │  [ear_left, ear_right,     │
                    │   ear_avg, mar]            │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │ Random Forest Classifier   │
                    │     (Akurasi: 91.75%)      │
                    └─────────────┬──────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │  Temporal Post-Processing  │
                    │   (Time-Window Buffer)     │
                    └─────────────┬──────────────┘
                                  │
                 ┌────────────────┴────────────────┐
                 ▼                                 ▼
       [Kedipan Normal ≤ 8 fr]            [Microsleep ≥ 20 fr]
         (Tidak Memicu Alarm)              (ALARM BAHAYA AKTIF)
```

---

### 1.2 Tahapan Persiapan Data dan *Feature Engineering*
Tahapan pengolahan data dilakukan melalui skrip terpadu `extract_and_train.py`:
1. **Preprocessing Citra:** Konversi ruang warna citra dari BGR ke RGB serta validasi keterbacaan citra.
2. **Ekstraksi Landmark Wajah:** Menjalankan deteksi titik wajah presisi menggunakan arsitektur *Universal FaceMesh*.
3. **Kalkulasi Geometri Euclidean:**
   * **Rumus EAR:**
     $$EAR = \frac{||p_2 - p_6|| + ||p_3 - p_5||}{2 \cdot ||p_1 - p_4||}$$
     Menggunakan 6 titik koordinat di sekeliling kelopak mata (mata kiri: indeks 362, 385, 387, 263, 373, 380; mata kanan: indeks 33, 160, 158, 133, 153, 144).
   * **Rumus MAR:**
     $$MAR = \frac{||p_2 - p_8|| + ||p_3 - p_7|| + ||p_4 - p_6||}{2 \cdot ||p_1 - p_5||}$$
     Menggunakan 8 titik koordinat bibir dalam (indeks 78, 81, 13, 311, 308, 402, 14, 178) untuk menghindari bias ketebalan bibir luar saat menguap.
4. **Penyusunan Data Tabular:** Sebanyak 2.000 sampel representatif (1.000 *Active* dan 1.000 *Fatigue*) diekstrak dan disimpan terstruktur ke file `dataset_features.csv`.

---

### 1.3 Algoritma yang Diimplementasikan dan Alasan Pemilihannya
Tim mengimplementasikan dan menguji tiga algoritma *Machine Learning*:
1. **Logistic Regression (Baseline):** Model linier sederhana sebagai tolok ukur awal klasifikasi biner.
2. **Support Vector Machine (SVM) Kernel RBF:** Mampu memetakan batasan non-linear bukaan mata dan mulut ke ruang berdimensi tinggi.
3. **Random Forest Classifier (Ensemble):** Menggabungkan 100 *decision trees* dengan teknik *bagging* untuk mengatasi variasi bentuk wajah subjek yang berbeda-beda.

**Alasan Pemilihan Utama Random Forest:**
* Tidak memerlukan asumsi distribusi data yang ketat.
* Tahan terhadap *outlier* (seperti variasi bentuk mata sipit atau lebar alami individu).
* Memiliki latensi komputasi inferensi yang sangat rendah ($<1\text{ ms}$ per sampel), sangat krusial untuk menjaga *frame rate* video tetap tinggi ($>30\text{ FPS}$) pada komputer dengan spesifikasi standar.

---

### 1.4 Proses Eksperimen dan Hasil Evaluasi Model
Eksperimen dilakukan menggunakan skema pembagian data *Stratified Train-Test Split* dengan rasio **80% Data Latih (1.600 sampel)** dan **20% Data Uji (400 sampel)**.

#### Tabel Perbandingan Performa Algoritma:
| Algoritma / Konfigurasi | Akurasi | Presisi (Fatigue) | Recall (Fatigue) | F1-Score | Status Evaluasi |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 88.50% | 0.94 | 0.82 | 0.88 | *Baseline* |
| **SVM (Kernel RBF, $C=1.0$)** | 90.75% | 0.95 | 0.86 | 0.90 | Baik |
| **Random Forest ($n=100$, Depth=10)** | **91.75%** | **0.95** | **0.89** | **0.91** | **Terbaik (Dipilih)** |

#### Detail Evaluasi Model Terpilih (Random Forest Classifier):
* **Akurasi Akhir:** **91.75%**
* **Confusion Matrix (400 Data Uji):**
  $$\begin{bmatrix} \text{True Active (TN)}: 190 & \text{False Fatigue (FP)}: 10 \\ \text{False Active (FN)}: 23 & \text{True Fatigue (TP)}: 177 \end{bmatrix}$$
* **Laporan Klasifikasi Rinci:**
  * Kelas *Active* (Normal): Precision = **0.89**, Recall = **0.95**, F1-Score = **0.92**.
  * Kelas *Fatigue* (Kantuk): Precision = **0.95**, Recall = **0.89**, F1-Score = **0.91**.

---

### 1.5 Model yang Dipilih dan Pengujian pada Video Stream
Model yang resmi dipilih dan disimpan ke bobot final `drowsiness_model.pkl` adalah **Random Forest Classifier**.

Untuk menguji performa model saat diterapkan pada aliran video langsung, tim membangun aplikasi `main_app.py` yang menyediakan dua mode deteksi:
1. **Mode Aturan Geometri (*Rule-Based*):** Deteksi murni berbasis kalkulasi batas ambang $EAR < 0.22$ dan $MAR > 0.55$.
2. **Mode Machine Learning (*ML Mode*):** Prediksi probabilitas kantuk secara dinamis berdasarkan model Random Forest yang dikombinasikan dengan *temporal buffer*.

Kedua mode dapat dialihkan secara langsung menggunakan tombol keyboard **`M`** saat aplikasi webcam berjalan.

---

### 1.6 Bagian Pengembangan yang Belum Selesai & Rencana Tindak Lanjut
* `[Belum Selesai]` Pengujian sistem dalam kondisi pencahayaan rendah (*low-light/night conditions*) seperti simulasi kabin mobil di malam hari.
* `[Belum Selesai]` Pengujian *head pose estimation* (deteksi kemiringan kepala/anggukan tanda tertidur lelap) untuk melengkapi fitur EAR dan MAR.
* **Rencana Tindak Lanjut:**
  1. Menambahkan augmentasi data adaptif untuk kondisi pencahayaan gelap.
  2. Mengintegrasikan estimasi rotasi kepala (*pitch, yaw, roll*) ke dalam vektor fitur *Machine Learning*.
  3. Menyusun analisis komparasi metrik akhir untuk Laporan Akhir (*Final Project Report*).

---

## 2. Kendala & Solusi

Selama fase pengembangan dan eksperimen Progress Report 2, tim menghadapi tiga kendala teknis utama yang membutuhkan analisis mendalam:

### Kendala 1: Perubahan Arsitektur Library MediaPipe pada Lingkungan Pengujian
* **Masalah:** Terjadi error `AttributeError: module 'mediapipe' has no attribute 'solutions'` ketika skrip `main_app.py` dijalankan.
* **Penyebab:** Pada rilis pustaka MediaPipe versi terbaru (versi 1.x), modul antarmuka klasik `mp.solutions.face_mesh` telah dihilangkan dan digantikan oleh arsitektur baru bernama *MediaPipe Tasks API (`mp.tasks.vision.FaceLandmarker`)* yang membutuhkan file model terkompilasi (`.task`).
* **Solusi Tim:** Tim merancang kelas adaptor universal (`UniversalFaceMesh`) pada `main_app.py` yang mendukung kompatibilitas dua arah (*dual backward-forward compatibility*):
  * Jika pustaka di perangkat menggunakan MediaPipe versi lama, sistem memakai `mp.solutions.face_mesh`.
  * Jika pustaka menggunakan versi baru, sistem otomatis mengunduh dan mengeksekusi model resmi `face_landmarker.task` (~3.7 MB).
* **Hasil:** Aplikasi dapat berjalan mulus di semua lingkungan Python anggota tim tanpa memedulikan versi MediaPipe yang terpasang.

---

### Kendala 2: Ketidakcocokan Dimensi Input Model (*Feature Dimension Mismatch*)
* **Masalah:** Saat tombol `M` ditekan untuk beralih ke mode Machine Learning, muncul error `ValueError: X has 6 features, but RandomForestClassifier is expecting 4 features as input`.
* **Penyebab:** Modul inferensi awal menyiapkan 6 fitur (termasuk *rolling statistics* sintetis), sedangkan model `drowsiness_model.pkl` yang baru dilatih dari dataset riil Kaggle dikonfigurasi menggunakan 4 fitur (`ear_left`, `ear_right`, `ear_avg`, `mar`).
* **Solusi Tim:** Menambahkan mekanisme *Auto-Dimension Inspection* pada kelas `DrowsinessMLPredictor`. Sistem memeriksa atribut `model.n_features_in_` secara dinamis saat proses inisialisasi dan secara otomatis menyesuaikan vektor masukan yang dikirimkan.
* **Hasil:** Transisi antara mode *Rule-Based* dan *Machine Learning* berjalan mulus tanpa terjadi error dimensi array.

---

### Kendala 3: Sensitivitas Ekstrem Model ML pada Video Stream (*False Positive* Kedipan)
* **Masalah:** Saat mode Machine Learning pertama kali diuji di webcam, sistem mendadak sangat sensitif; orang yang hanya berkedip mata biasa atau membuka mulut sedikit langsung memicu status mengantuk dan membunyikan alarm suara.
* **Penyebab:** Analisis tim menemukan perbedaan mendasar antara citra statis dan video:
  * Dataset Kaggle terdiri dari foto statis tunggal (*snapshot*). Dalam 1 frame foto, kondisi mata terpejam akibat kedipan normal (0.1 detik) dan tertidur lelap/microsleep (2 detik) memiliki karakteristik visual yang identik (mata sama-sama tertutup).
  * Pada pengujian awal, prediksi ML dieksekusi secara instan per frame tanpa memperhitungkan faktor waktu (durasi).
* **Solusi Tim:** Menerapkan algoritma **Temporal Post-Processing Buffer** pada prediksi Machine Learning:
  * Kedipan mata normal yang hanya berlangsung $1 - 8\text{ frame}$ ($\approx 0.1 - 0.27\text{ detik}$) dikategorikan sebagai status sementara `ML: KEDIPAN NORMAL` (warna kuning) dan **alarm suara dinonaktifkan**.
  * Alarm bahaya suara baru akan berbunyi jika model ML memprediksi kondisi kantuk secara beruntun selama minimal $\ge 20\text{ frame}$ ($\approx 0.7 - 1.0\text{ detik}$), yang menandakan peristiwa *microsleep* sejati.
* **Hasil:** Tingkat *false alarm* berhasil diredam secara total saat mata berkedip normal, sementara kepekaan terhadap kondisi mengantuk sesungguhnya tetap terjaga dengan sangat presisi.

---

## 3. Koordinasi Tim

Setiap anggota kelompok telah memberikan kontribusi nyata dan terukur sesuai dengan pembagian tugas yang disepakati:

### 1. Fadel Muhammad (2411522029)
* **Progress & Kontribusi Nyata:**
  * Mengunduh, mengeksplorasi, dan mengorganisasi dataset riil *Kaggle Drowsiness Prediction Dataset* (9.120 citra wajah).
  * Merancang skema pembagian data latih (*Train*) dan data uji (*Test*) secara seimbang (*stratified*).
  * Menyusun dan mendokumentasikan analisis perbandingan kinerja model serta laporan teknis Progress Report 2.

### 2. Muhammad Zada Aufa Ningrat (2411522035)
* **Progress & Kontribusi Nyata:**
  * Merancang dan mengimplementasikan skrip ekstraksi fitur otomatis dari ribuan citra (`extract_and_train.py`).
  * Melakukan eksperimen pelatihan beberapa algoritma Machine Learning (*Logistic Regression, SVM RBF, dan Random Forest*) serta menyempurnakan penyimpanan bobot model ke `drowsiness_model.pkl`.
  * Membangun kelas adaptor *UniversalFaceMesh* untuk menyelesaikan kendala versi MediaPipe.

### 3. Daffa Valiant Hansen (2411523004)
* **Progress & Kontribusi Nyata:**
  * Melakukan pengujian langsung (*live testing*) pada aplikasi webcam `main_app.py` menggunakan berbagai skenario gerak mata dan mulut.
  * Mengidentifikasi anomali sensitivitas kedipan pada mode Machine Learning dan merumuskan implementasi *Temporal Post-Processing Buffer*.
  * Menguji responsivitas tombol interaktif (*switching mode* 'M', *reset* 'R') serta memvalidasi hasil *Confusion Matrix*.

### Koordinasi dan Sinkronisasi Pekerjaan:
Ketika kendala sensitivitas model dan perbedaan format pustaka MediaPipe muncul, seluruh anggota kelompok melakukan sesi sinkronisasi kode (*pair testing*). Fadel menganalisis pola statistik pada dataset gambar, Zada memperbarui logika ekstraksi dan struktur model ML, sementara Daffa menguji performa latensi dan respons alarm secara langsung pada perangkat keras webcam. Dengan metode ini, integrasi antara pemodelan teoritis dan implementasi aplikasi *real-time* berhasil diselesaikan secara solid dan efektif.

---

## 4. Berkas dan Artefak Terkait

Seluruh berkas implementasi dan eksperimen telah tersimpan rapi pada repositori proyek:
* [extract_and_train.py](file:///c:/Users/LENOVO/Documents/UNIVERSITAS%20ANDALAS/SEMESTER%205/ML/tb/tb1/extract_and_train.py): Skrip ekstraksi fitur otomatis dan eksperimen pelatihan model ML.
* [dataset_features.csv](file:///c:/Users/LENOVO/Documents/UNIVERSITAS%20ANDALAS/SEMESTER%205/ML/tb/tb1/dataset_features.csv): Dataset tabular hasil ekstraksi fitur EAR & MAR dari citra riil.
* [drowsiness_ml_model.py](file:///c:/Users/LENOVO/Documents/UNIVERSITAS%20ANDALAS/SEMESTER%205/ML/tb/tb1/drowsiness_ml_model.py): Modul prediksi ML dengan *Temporal Post-Processing Buffer*.
* [main_app.py](file:///c:/Users/LENOVO/Documents/UNIVERSITAS%20ANDALAS/SEMESTER%205/ML/tb/tb1/main_app.py): Aplikasi deteksi *real-time* webcam dengan mode ganda (*Rule-Based vs ML*).
* [run_simulation_test.py](file:///c:/Users/LENOVO/Documents/UNIVERSITAS%20ANDALAS/SEMESTER%205/ML/tb/tb1/run_simulation_test.py): Skrip pengujian simulasi deret waktu tanpa webcam.
