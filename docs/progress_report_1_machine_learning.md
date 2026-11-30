# PROGRESS REPORT 1: MACHINE LEARNING

**Judul Project:** Sistem Deteksi Kantuk secara Real-Time Berbasis Computer Vision  
*(Pendekatan Non-Invasif Menggunakan MediaPipe Face Mesh, Eye Aspect Ratio (EAR), dan Mouth Aspect Ratio (MAR))*

**Kelompok:** Kelompok 11  
**Anggota Tim:**
1. Fadel Muhammad (2411522029)
2. Muhammad Zada Aufa Ningrat (2411522035)
3. Daffa Valiant Hansen (2411523004)

---

## 1. Progress Project Machine Learning

* **Masalah Nyata yang Ingin Diselesaikan:**  
  Tingkat kelelahan dan *microsleep* (tertidur singkat tanpa disadari selama 1-10 detik) yang dialami oleh pengemudi kendaraan, pekerja shift malam, atau pekerja kantoran menjadi penyebab utama kecelakaan kerja dan penurunan produktivitas.
* **Tujuan Penerapan Sistem & Manfaat:**  
  Agar sistem dapat melakukan pemantauan keselamatan kerja secara *real-time* yang bersifat non-invasif (tanpa sensor fisik yang melekat di tubuh) guna mendeteksi gejala kantuk secara dini dan memberikan peringatan instan sebelum terjadi insiden yang tidak diinginkan.
* **Target Pengguna & Kebutuhan Utama:**
  * **Target Pengguna:** Perusahaan logistik/transportasi, pengelola fasilitas industri dengan pekerja shift, atau individu yang bekerja di depan komputer dalam durasi lama.
  * **Kebutuhan Utama:** Sistem yang dapat berjalan menggunakan perangkat keras standar (kamera laptop/webcam atau HP), responsif secara *real-time*, dan memiliki tingkat akurasi yang baik dalam membedakan kedipan normal dengan kantuk.
* **Status Pekerjaan Proyek:**
  * `[Selesai]` Perancangan konsep sistem, studi literatur metode *facial landmarks*, pembangunan *prototype* awal berbasis *webcam* menggunakan Python dan OpenCV, serta implementasi rumus dasar EAR & MAR.
  * `[Sedang Berjalan]` Eksplorasi dataset lanjutan (seperti Drowsiness Prediction Dataset / MRL Dataset dari Kaggle) serta penyesuaian parameter *time-window* untuk mengurangi *false positive*.
  * `[Belum Dikerjakan]` Integrasi penuh dataset gambar statis untuk pelatihan model tingkat lanjut serta pengujian performa metrik akhir (*Accuracy, Precision, Recall*).

---

## 2. Persiapan Data & Pengembangan Model

* **Sumber Dataset & Karakteristik Data:**
  * Menggunakan referensi dataset dari Kaggle ([Drowsiness Prediction Dataset / MRL Dataset](https://www.kaggle.com/datasets/rakibuleceruet/drowsiness-prediction-dataset?select=0+FaceImages)).
  * Karakteristik data yang dibutuhkan meliputi pola kedipan mata dan pola gerakan mulut saat menguap.
* **Kondisi Data & Tahapan Preprocessing:**
  * Kondisi dataset saat ini sudah baik dari segi karakteristik gambar yang diinginkan maupun kualitas dari setiap gambar itu sendiri.
  * *Preprocessing* pada *live stream* melibatkan konversi *frame* video ke format citra digital yang kompatibel dengan pustaka pemrosesan agar ekstraksi titik koordinat berjalan optimal dan cepat.
* **Algoritma & Metode yang Dipilih:**
  * **MediaPipe Face Mesh:** Digunakan untuk mendeteksi 468 titik koordinat wajah secara presisi (*facial landmarks*).
  * **Eye Aspect Ratio (EAR) & Mouth Aspect Ratio (MAR):** Pendekatan matematis untuk menghitung rasio bukaan mata dan mulut. Jika nilai EAR berada di bawah ambang batas (*threshold*) dalam durasi tertentu atau jika frekuensi menguap (MAR) meningkat, sistem akan mengidentifikasinya sebagai indikasi kantuk.
* **Tahapan Eksperimen & Hasil Awal:**
  * Tim telah berhasil membangun purwarupa (*prototype*) awal yang mengintegrasikan pengambilan video *real-time* dari *webcam* menggunakan Python, OpenCV, dan MediaPipe Face Mesh.
  * Pengujian awal menunjukkan sistem mampu melacak posisi wajah dan mendeteksi kondisi mata terbuka/tertutup secara langsung (*live demo* dapat dilihat pada dokumentasi video kelompok).

---

## 3. Kendala & Solusi

* **Kendala Utama:** Sensitivitas Ambang Batas (*Threshold*) terhadap Kedipan Normal.
  * **Penyebab:** Pada tahap awal uji coba, kedipan mata normal yang cepat terkadang terbaca sebagai indikasi awal kantuk (*false positive*), sehingga sistem terlalu sensitif memicu peringatan.
  * **Solusi yang Diterapkan:** Tim menambahkan parameter durasi waktu (*time-window*) pada logika kode, di mana sistem baru akan memicu status kantuk jika mata tertutup melebihi ambang batas waktu tertentu (bukan sekadar kedipan sesaat).
  * **Hasil & Tindak Lanjut:** Setelah solusi diterapkan, tingkat kesalahan deteksi akibat kedipan normal berhasil diredam secara signifikan, membuat sistem lebih stabil dan akurat saat diuji coba secara *real-time*.

---

## 4. Koordinasi Tim

Setiap anggota kelompok telah memberikan kontribusi nyata dengan pembagian tugas yang terstruktur sebagai berikut:

* **Fadel Muhammad (2411522029)**
  * **Kontribusi:** Bertanggung jawab pada eksplorasi dan pengumpulan dataset lanjutan, perumusan strategi *preprocessing* data gambar, serta penyusunan dokumentasi teknis penelitian.
* **Muhammad Zada Aufa Ningrat (2411522035)**
  * **Kontribusi:** Bertanggung jawab pada perancangan logika utama sistem Computer Vision, implementasi perhitungan Eye Aspect Ratio (EAR) dan Mouth Aspect Ratio (MAR) menggunakan Python, serta integrasi pemrosesan *frame* video *real-time*.
* **Daffa Valiant Hansen (2411523004)**
  * **Kontribusi:** Bertanggung jawab pada pengujian sistem (*live testing* dengan *webcam*), evaluasi performa *prototype* awal, pencatatan kendala teknis, serta penyusunan laporan progres kelompok.
* **Koordinasi & Keterkaitan Tugas:**  
  Ketika menemui kendala terkait integrasi kode dan penyesuaian parameter *threshold*, tim melakukan diskusi secara berkala melalui grup komunikasi daring serta sesi *coding* bersama untuk menguji langsung performa model pada perangkat masing-masing, sehingga seluruh anggota memahami alur kerja proyek secara menyeluruh.

---

## Lampiran Dokumentasi Kerja

* **Link Video Demo / Progress:**  
  [https://www.youtube.com/watch?v=QfL65zmwolk&feature=youtu.be](https://www.youtube.com/watch?v=QfL65zmwolk&feature=youtu.be)