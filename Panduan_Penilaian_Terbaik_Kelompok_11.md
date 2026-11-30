# Panduan Strategis Meraih Nilai Terbaik (Skor *Excellent* / 4 Poin)
**Penilaian Individu & Presentasi Kelompok — Tugas Besar Machine Learning & Sistem Informasi**  
**Kelompok 11:** Fadel Muhammad (2411522029), Muhammad Zada Aufa Ningrat (2411522035), Daffa Valiant Hansen (2411523004)

---

## Bagian 1: Panduan Penilaian Individu (Target: 4 Poin / *Excellent*)

Penilaian individu menguji **kontribusi nyata** dan **penguasaan teknis** setiap mahasiswa terhadap proyek. Berikut adalah panduan lengkap untuk memenuhi seluruh 5 kriteria rubrik penilaian individu:

### 1. Keterlibatan Pengembangan Model (Bobot 25%)
* **Target *Excellent* (4 Poin):** Terlibat aktif dan signifikan dalam beberapa tahapan pengembangan model (*preprocessing*, pemilihan algoritma, *training*, atau optimasi).
* **Bukti Nyata yang Harus Ditunjukkan Saat Ditanya Dosen:**
  * **Preprocessing & Ekstraksi Fitur (`extract_and_train.py` & `feature_extraction.py`):** Menjelaskan bagaimana 9.120 citra wajah dari Kaggle (*4.560 Active, 4.560 Fatigue*) diubah dari ruang warna BGR ke RGB, dideteksi 468 titik wajahnya dengan MediaPipe, lalu dihitung menjadi 4 fitur numerik (`ear_left`, `ear_right`, `ear_avg`, `mar`).
  * **Pemilihan & Training Model (`extract_and_train.py`):** Menunjukkan bahwa tim tidak asal memilih model, melainkan membandingkan 3 algoritma: **Logistic Regression (88,50%)**, **SVM RBF (90,75%)**, dan **Random Forest (91,75%)** dengan pembagian *Stratified Train-Test Split* 80:20.
  * **Optimasi & Post-Processing (`drowsiness_ml_model.py`):** Menjelaskan penambahan **Temporal Post-Processing Buffer** ($\ge 20\text{ frame}$ untuk *microsleep*, $1 - 8\text{ frame}$ untuk kedipan normal) agar model tidak memicu alarm palsu saat pengguna berkedip.

### 2. Penguasaan Teknis (Bobot 20%)
* **Target *Excellent* (4 Poin):** Memahami alur, kode, algoritma, parameter, dan keputusan teknis serta mampu menjelaskannya.
* **Poin Teknis yang Wajib Dikuasai Semua Anggota:**
  * **Rumus EAR (*Eye Aspect Ratio*):**
    $$EAR = \frac{||p_2 - p_6|| + ||p_3 - p_5||}{2 \cdot ||p_1 - p_4||}$$
    *(Nilai normal mata terbuka $\approx 0,28 - 0,35$; mata tertutup $< 0,22$).*
  * **Rumus MAR (*Mouth Aspect Ratio*):**
    $$MAR = \frac{||p_2 - p_8|| + ||p_3 - p_7|| + ||p_4 - p_6||}{2 \cdot ||p_1 - p_5||}$$
    *(Menggunakan 8 titik bibir dalam; nilai normal $\approx 0,05 - 0,20$; menguap $> 0,55$).*
  * **Parameter Random Forest:** `n_estimators=100` (100 pohon keputusan), `max_depth=10` (mencegah *overfitting*), dan `class_weight="balanced"`.
  * **Alasan Menggunakan Fitur Geometri (EAR/MAR) dibanding CNN Piksel Mentah:** Komputasi jauh lebih ringan dan cepat ($< 1\text{ ms}$ per *frame*) sehingga mampu berjalan *real-time* $> 30\text{ FPS}$ di laptop standar tanpa GPU.

### 3. Kontribusi Perancangan Solusi (Bobot 20%)
* **Target *Excellent* (4 Poin):** Aktif mengidentifikasi masalah, menganalisis kebutuhan pengguna, dan memberikan ide serta keputusan penting dalam perancangan solusi.
* **Narasi yang Harus Disampaikan:**
  * **Masalah Nyata:** Risiko kecelakaan kerja dan *microsleep* ($1 - 10\text{ detik}$) pada pengemudi logistik, pekerja *shift* malam, dan pekerja kantoran.
  * **Kebutuhan Pengguna:** Sistem pemantauan K3 yang **non-invasif** (tanpa sensor menempel di tubuh), cukup memakai webcam standar, dan **tidak mengganggu** dengan alarm palsu saat berkedip normal.
  * **Keputusan Penting:** Menggabungkan deteksi *Computer Vision* dengan aturan *time-window* dan hierarki bahaya (`MICROSLEEP + MENGUAP` $>$ `MICROSLEEP` $>$ `MENGUAP` $>$ `KEDIPAN`).

### 4. Keterlibatan Integrasi Sistem (Bobot 20%)
* **Target *Excellent* (4 Poin):** Berperan aktif dalam merancang dan mengimplementasikan integrasi model dengan sistem informasi.
* **Bukti Implementasi yang Harus Dijelaskan (`web_app.py`, `database.py`, `templates/index.html`, `event_logger.py`):**
  * Model ML (`drowsiness_model.pkl`) diintegrasikan ke backend **Flask** (`CameraAIMonitor` di `web_app.py`) yang melayani *video streaming* (`/video_feed`) dan REST API (`/api/live_status`, `/api/workers`, `/api/logs`, `/api/export_csv`).
  * Data insiden kantuk disimpan otomatis ke **Database Relasional SQLite** (`safety_monitoring.db`) dengan 2 tabel berelasi: `workers` dan `drowsiness_logs` (dengan *Foreign Key* `worker_id` dan *cooldown* 3 detik).
  * Supervisor K3 dapat memantau pekerja aktif, menandai insiden (`SUDAH_DIINGATKAN`), mengelola data pekerja (CRUD), dan mengekspor laporan CSV.

### 5. Analisis dan Pertanggungjawaban (Bobot 15%)
* **Target *Excellent* (4 Poin):** Mampu menganalisis hasil, mengidentifikasi kelemahan, mengusulkan perbaikan, dan mempertanggungjawabkan keputusan teknis.
* **Analisis Kelemahan & Saran Perbaikan yang Jujur dan Kritis:**
  * **Kelemahan 1 (Dataset Biner Statis):** Dataset Kaggle hanya punya 2 kelas (`Active` vs `Fatigue`) tanpa memisahkan label *Yawn* dan *Closed Eyes*, serta berupa foto tunggal (tidak ada informasi durasi waktu). **Solusi tim:** Menambahkan *Temporal Post-Processing Buffer* dan validasi `ear < 0.24` saat menguap.
  * **Kelemahan 2 (Pencahayaan & Kacamata):** Akurasi landmark bisa menurun di ruang sangat gelap atau kacamata berpantulan cahaya kuat. **Usulan perbaikan:** Penambahan kamera inframerah (*night vision*) atau augmentasi kecerahan adaptif serta fitur *head pose estimation* (deteksi kepala tertunduk).

### Pembagian Fokus Penjelasan Masing-Masing Anggota
* **Fadel Muhammad (2411522029):** Fokus menjelaskan kurasi dataset Kaggle (9.120 gambar), pembagian data *stratified* 80:20, analisis statistik EAR/MAR, serta perancangan tabel relasional SQLite & fitur laporan K3.
* **Muhammad Zada Aufa Ningrat (2411522035):** Fokus menjelaskan pipeline ekstraksi fitur (`extract_and_train.py`), eksperimen 3 algoritma ML (LogReg, SVM, Random Forest), serta *UniversalFaceMesh* & backend Flask (`web_app.py`).
* **Daffa Valiant Hansen (2411523004):** Fokus menjelaskan pengujian *live* webcam, temuan *false positive* kedipan & sensitivitas menguap, implementasi *Temporal Buffer*, *Event Logger*, serta alur tindak lanjut K3 di Dashboard Web.

---

## Bagian 2: Panduan Presentasi Kelompok (Target: 4 Poin / *Excellent*)

### 1. Manajemen Waktu & Sistematika (Bobot 15% + 15%)
Total waktu ideal presentasi + demo adalah **10–12 menit** (sebelum sesi tanya jawab). Gunakan pembagian waktu yang ketat agar tidak terburu-buru:

| Durasi | Bagian Materi | Poin Kunci yang Disampaikan |
| :--- | :--- | :--- |
| **1,5 Menit** | **1. Masalah & Tujuan** | Risiko *microsleep* pada pekerja *shift* malam/pengemudi; tujuan pemantauan K3 non-invasif. |
| **2 Menit** | **2. Metode & Pipeline ML** | MediaPipe 468 landmarks $\rightarrow$ Rumus EAR & MAR $\rightarrow$ Dataset Kaggle 9.120 citra $\rightarrow$ Random Forest. |
| **2 Menit** | **3. Hasil Evaluasi & Kendala** | Tabel perbandingan 3 model (RF terbaik 91,75%, Presisi 95%), *Confusion Matrix*, serta solusi *Temporal Buffer*. |
| **4,5 Menit** | **4. Live Demo Sistem Informasi** | Demo langsung `web_app.py` di browser (`http://127.0.0.1:5000`) dari deteksi kamera hingga masuk ke database & ekspor CSV. |
| **1 Menit** | **5. Manfaat & Penutup** | Dampak sistem bagi keselamatan kerja K3 dan rencana pengembangan lanjutan. |

### 2. Skenario *Live Demo* yang Memukau (Bobot Media & Demonstrasi 20%)
Jangan hanya menampilkan kode! Lakukan urutan demo berikut di **`http://127.0.0.1:5000`** (`python web_app.py`):
1. **Tunjukkan Tab *Live Monitoring*:** Pilih salah satu pekerja di dropdown (misal `DRV-001 - Fadel Muhammad`), tunjukkan mode aktif `MACHINE_LEARNING`.
2. **Uji Kedipan Normal:** Berkedip cepat 2–3 kali. Tunjukkan ke dosen bahwa angka `Total Kedipan` bertambah, **tetapi alarm tidak berbunyi** (membuktikan solusi *false positive* berhasil).
3. **Uji Menguap Saja (Mata Terbuka):** Buka mulut lebar ($MAR > 0,55$) sambil mata tetap terbuka. Tunjukkan status menjadi kuning (`PERINGATAN: MENGUAP`) dan `Total Menguap` bertambah.
4. **Uji *Microsleep*:** Pejamkan mata $> 1$ detik hingga *Drowsy Meter* penuh 100%. Tunjukkan layar berubah merah (`BAHAYA: MICROSLEEP`) dan alarm berbunyi.
5. **Tunjukkan Integrasi Sistem Informasi (Tab *Riwayat Insiden*):** Buka tab *Riwayat Insiden*, tunjukkan bahwa kejadian menguap & *microsleep* tadi **otomatis tercatat di database SQLite** dengan *timestamp*, nilai EAR/MAR, dan nama pekerjanya.
6. **Klik *"Tandai Diingatkan"* & *"Export Laporan (.CSV)"*:** Tunjukkan alur kerja nyata Supervisor K3.
7. **Tunjukkan Tab *Data Pekerja*:** Tunjukkan fitur tambah/hapus data pekerja (CRUD).

### 3. Bank Soal & Jawaban Kritis Tanya Jawab Dosen (Bobot 25%)

1. **Mengapa memilih Random Forest, bukan Deep Learning (CNN) langsung dari gambar?**
   > *Jawaban:* CNN langsung pada citra membutuhkan komputasi berat (GPU) dan rentan terhadap perubahan latar belakang/pencahayaan. Dengan mengekstrak 4 fitur geometri (EAR & MAR) via MediaPipe, Random Forest mencapai akurasi **91,75%** dengan waktu inferensi $< 1\text{ ms}$ per *frame*, sehingga berjalan lancar $> 30\text{ FPS}$ di laptop standar.

2. **Bagaimana sistem membedakan kedipan mata normal (0,2 detik) dengan *microsleep* (> 1 detik)?**
   > *Jawaban:* Kami menerapkan **Temporal Post-Processing Buffer**. Jika model memprediksi mata tertutup hanya selama $1 - 8\text{ frame}$, sistem mencatatnya sebagai kedipan normal tanpa alarm. Alarm *microsleep* hanya aktif jika mata tertutup berturut-turut $\ge 20\text{ frame}$ ($\approx 0,7 - 1,0\text{ detik}$).

3. **Mengapa akurasi di data uji 91,75% (tidak 100%)? Apa penyebab *False Negative* (23 sampel)?**
   > *Jawaban:* Pada beberapa foto di dataset Kaggle, terdapat subjek dengan mata sipit alami atau pencahayaan redup sehingga nilai EAR berada di area perbatasan (*borderline*) antara *Active* dan *Fatigue*. Selain itu, dataset hanya memiliki 2 kelas biner tanpa memisahkan label menguap dan tidur.

4. **Apa nilai tambah integrasi Sistem Informasi (SI-K3) yang kalian buat?**
   > *Jawaban:* Model AI saja hanya memberi peringatan sesaat. Dengan integrasi Flask + SQLite, setiap insiden kantuk tercatat ke dalam database relasional berdasarkan identitas pekerja dan *shift*-nya, sehingga Supervisor K3 dapat memantau pekerja berisiko tinggi, menindaklanjuti peringatan, dan mengunduh laporan CSV untuk evaluasi manajemen.

5. **Apa yang terjadi jika ada pengguna berkacamata atau kondisi ruangan gelap?**
   > *Jawaban:* MediaPipe masih cukup baik mendeteksi landmark pada kacamata bening, namun pantulan cahaya kuat atau ruangan sangat gelap dapat menurunkan presisi koordinat kelopak mata. Untuk pengembangan lanjutan, sistem dapat dipadukan dengan kamera inframerah (*IR*) dan *head pose estimation*.
