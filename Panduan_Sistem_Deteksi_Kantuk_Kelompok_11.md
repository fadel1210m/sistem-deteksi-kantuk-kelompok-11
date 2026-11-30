# Panduan Menjalankan Sistem & Penjelasan Arsitektur
**Sistem Deteksi Kantuk Real-Time & Pemantauan Keselamatan Kerja (SI-K3)**  
**Kelompok 11 — Machine Learning / Sistem Informasi (Universitas Andalas)**

---

## 1. Penjelasan Keseluruhan Sistem

Sistem ini dirancang untuk mendeteksi kelelahan (*fatigue*), menguap (*yawn*), dan *microsleep* secara **non-invasif** (hanya menggunakan webcam standar tanpa sensor fisik di tubuh).

### Alur Kerja End-to-End (Pipeline)
```text
[Webcam] ──▶ [MediaPipe Face Mesh (468 Titik Wajah)]
                   │
                   ▼
          [Ekstraksi Fitur Geometri]
          • EAR (Eye Aspect Ratio)
          • MAR (Mouth Aspect Ratio)
                   │
       ┌───────────┴───────────┐
       ▼                       ▼
 [Mode Rule-Based]       [Mode Machine Learning]
 Ambang batas EAR/MAR    Random Forest (Akurasi 91,75%)
 + Time-Window           + Temporal Post-Processing Buffer
       │                       │
       └───────────┬───────────┘
                   ▼
       [Output & Keselamatan Kerja]
       • Alarm Suara (Beep) & Peringatan Layar
       • Event Logger (drowsiness_events.csv)
       • Database Relasional (safety_monitoring.db) ──▶ [Web Dashboard K3]
```

### Komponen Utama & Perannya
1. **`feature_extraction.py`:** Menghitung rasio bukaan mata (**EAR**) dari 6 titik kelopak mata dan bukaan bibir dalam (**MAR**) dari 8 titik mulut.
2. **`rule_based_detector.py`:** Model berbasis aturan ambang batas ($EAR < 0.22$, $MAR > 0.55$) yang dilengkapi penghitung durasi frame (*time-window*) untuk membedakan kedipan biasa vs *microsleep*.
3. **`drowsiness_ml_model.py`:** Model **Random Forest Classifier** (`drowsiness_model.pkl`) yang dilatih dari dataset Kaggle (*9.120 citra wajah*). Dilengkapi **Temporal Post-Processing Buffer** agar:
   * Kedipan normal ($1 - 8\text{ frame}$) tidak memicu alarm palsu.
   * Menguap dengan mata terbuka hanya berstatus `MENGUAP` (oranye).
   * Mata terpejam lama ($\ge 20\text{ frame}$) memicu status bahaya tertinggi: `MICROSLEEP` atau `MICROSLEEP + MENGUAP` (merah).
4. **`event_logger.py`:** Mencatat setiap kejadian bahaya ke file `drowsiness_events.csv` dengan *cooldown* 3 detik agar data tidak duplikat.
5. **`database.py`:** Mengelola database SQLite (`safety_monitoring.db`) berisi tabel `workers` (data pekerja/pengemudi) dan `drowsiness_logs` (riwayat insiden beserta status tindak lanjut K3).

---

## 2. Panduan Menjalankan Aplikasi Desktop / Kamera Langsung (`main_app.py`)

Mode ini cocok untuk pengujian cepat di perangkat lokal (*standalone*) tanpa membuka browser.

### Cara Menjalankan
1. Buka terminal/PowerShell di folder proyek `tb1`.
2. Jalankan perintah:
   ```powershell
   python main_app.py
   ```
3. Jendela kamera OpenCV akan terbuka dengan tampilan **HUD (*Head-Up Display*)** yang menampilkan:
   * Kontur garis mata & mulut secara *real-time*.
   * Nilai **FPS**, **EAR**, dan **MAR**.
   * Jumlah **Kedipan** dan **Menguap**.
   * **Drowsy Meter** (*progress bar* persentase durasi mata tertutup).
   * Status deteksi berwarna (Hijau = Normal, Kuning/Oranye = Kedipan/Menguap, Merah = Bahaya *Microsleep*).

### Kontrol Keyboard (`main_app.py`)
* **`M`**: Menukar mode deteksi secara langsung antara **Rule-Based** dan **Machine Learning**.
* **`R`**: Mereset jumlah kedipan, menguap, dan penghitung frame kembali ke `0`.
* **`Q`** atau **`Esc`**: Menutup aplikasi.

*Setiap kejadian bahaya di mode ini otomatis tercatat ke `drowsiness_events.csv`.*

---

## 3. Panduan Menjalankan Integrasi Sistem Informasi (`web_app.py`)

Mode ini merupakan **Sistem Informasi Pemantauan Keselamatan Kerja (SI-K3)** berbasis Web (Flask + SQLite) untuk Supervisor/Admin K3.

> ⚠️ **Penting:** Pastikan aplikasi `main_app.py` **sudah ditutup** terlebih dahulu sebelum menjalankan `web_app.py`, karena webcam hanya bisa diakses oleh satu program dalam satu waktu.

### Cara Menjalankan
1. Di terminal/PowerShell, jalankan server web:
   ```powershell
   python web_app.py
   ```
2. Tunggu hingga muncul pesan:
   `Buka browser Anda ke: http://127.0.0.1:5000`
3. Buka browser (Chrome/Edge) dan kunjungi: **`http://127.0.0.1:5000`**

### Penjelasan Fitur pada Web Dashboard (`templates/index.html`)
1. **Kartu Ringkasan KPI (Bagian Atas):**
   * Memantau status pekerja secara *real-time*, total insiden *microsleep*, total menguap, serta jumlah insiden yang **Perlu Tindak Lanjut K3**.
2. **Tab *Live Monitoring*:**
   * Menampilkan *video streaming* webcam langsung di browser.
   * **Dropdown Pekerja Aktif:** Memilih pekerja/pengemudi yang sedang bertugas di depan kamera (otomatis terhubung ke log database).
   * **Tombol Kontrol AI:** Mengganti mode (`MACHINE_LEARNING` $\leftrightarrow$ `RULE_BASED`) dan mereset *counter* langsung dari web.
   * **Metrik Langsung:** Memantau EAR, MAR, Total Kedipan, Total Menguap, dan *Drowsy Meter*.
3. **Tab *Riwayat Insiden*:**
   * Menampilkan seluruh riwayat kejadian kantuk yang tersimpan di database SQLite (`safety_monitoring.db`).
   * **Tombol *"Tandai Diingatkan"*:** Digunakan oleh supervisor K3 setelah menghubungi/memperingatkan pekerja yang mengantuk.
   * **Tombol *"Export Laporan (.CSV)"*:** Mengunduh seluruh rekapitulasi insiden menjadi file CSV untuk laporan manajerial.
4. **Tab *Data Pekerja*:**
   * Fitur manajemen data (CRUD) untuk menambah dan menghapus data pekerja/pengemudi beserta divisi/armada dan jadwal *shift*-nya.

*Untuk menghentikan server web, kembali ke terminal lalu tekan **`Ctrl + C`**.*

---

## 4. Skrip Pendukung Lainnya (Opsional)

* **Melatih Ulang Model dari Dataset Gambar:**
  ```powershell
  python extract_and_train.py
  ```
* **Uji Simulasi Logika Tanpa Webcam:**
  ```powershell
  python run_simulation_test.py
  ```
