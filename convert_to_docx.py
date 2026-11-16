"""
Skrip Konversi Progress Report 2 Markdown (.md) ke Microsoft Word (.docx)
Dengan formatting akademik profesional untuk Kelompok 11.
"""

import os
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn


def set_cell_background(cell, hex_color):
    """Mengatur warna latar belakang sel tabel."""
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Mengatur padding internal sel tabel (dalam dxa)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def create_progress_report_docx(output_path="Progress Report 2_Kelompok 11_Machine Learning.docx"):
    doc = Document()

    # --- PENGATURAN HALAMAN ---
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # Style default
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Calibri'
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
    normal_style.paragraph_format.line_spacing = 1.15
    normal_style.paragraph_format.space_after = Pt(4)

    # Warna Tema
    NAVY = RGBColor(0x1B, 0x36, 0x5D)
    SLATE = RGBColor(0x33, 0x4E, 0x68)
    DARK = RGBColor(0x11, 0x18, 0x27)

    # --- JUDUL DOKUMEN ---
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(2)
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_title = title_p.add_run("PROGRESS REPORT 2: MACHINE LEARNING")
    run_title.font.name = 'Arial'
    run_title.font.size = Pt(16)
    run_title.font.bold = True
    run_title.font.color.rgb = NAVY

    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_after = Pt(12)
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_sub = sub_p.add_run(
        "Sistem Deteksi Kantuk secara Real-Time Berbasis Computer Vision & Machine Learning\n"
        "(Pendekatan Non-Invasif Menggunakan MediaPipe Face Mesh, EAR, MAR, dan Random Forest Classifier)"
    )
    run_sub.font.size = Pt(11)
    run_sub.font.bold = True
    run_sub.font.color.rgb = SLATE

    # --- INFO KELOMPOK DALAM KOTAK TABEL ELEGAN ---
    info_table = doc.add_table(rows=2, cols=1)
    info_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell_head = info_table.cell(0, 0)
    cell_body = info_table.cell(1, 0)

    set_cell_background(cell_head, "1B365D")
    set_cell_background(cell_body, "F0F4F8")
    set_cell_margins(cell_head, top=80, bottom=80, left=150, right=150)
    set_cell_margins(cell_body, top=100, bottom=100, left=150, right=150)

    p_kh = cell_head.paragraphs[0]
    p_kh.paragraph_format.space_after = Pt(0)
    r_kh = p_kh.add_run("IDENTITAS TIM PENGEMBANG: KELOMPOK 11")
    r_kh.font.bold = True
    r_kh.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    r_kh.font.size = Pt(10.5)

    p_kb = cell_body.paragraphs[0]
    p_kb.paragraph_format.space_after = Pt(0)
    p_kb.paragraph_format.line_spacing = 1.2
    p_kb.add_run(
        "1. Fadel Muhammad (NIM: 2411522029)\n"
        "2. Muhammad Zada Aufa Ningrat (NIM: 2411522035)\n"
        "3. Daffa Valiant Hansen (NIM: 2411523004)\n"
        "Program Studi Sistem Informasi / Informatika – Universitas Andalas"
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(8)

    # Helper function untuk heading
    def add_h1(text):
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(14)
        h.paragraph_format.space_after = Pt(4)
        h.paragraph_format.keep_with_next = True
        r = h.add_run(text)
        r.font.name = 'Arial'
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = NAVY
        return h

    def add_h2(text):
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(10)
        h.paragraph_format.space_after = Pt(3)
        h.paragraph_format.keep_with_next = True
        r = h.add_run(text)
        r.font.name = 'Arial'
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.color.rgb = SLATE
        return h

    def add_h3(text):
        h = doc.add_paragraph()
        h.paragraph_format.space_before = Pt(8)
        h.paragraph_format.space_after = Pt(2)
        h.paragraph_format.keep_with_next = True
        r = h.add_run(text)
        r.font.name = 'Calibri'
        r.font.size = Pt(11)
        r.font.bold = True
        r.font.color.rgb = DARK
        return h

    # ==========================================
    # BAB 1: PENGEMBANGAN DAN EKSPERIMEN MODEL
    # ==========================================
    add_h1("1. Pengembangan dan Eksperimen Model Machine Learning")

    add_h2("1.1 Dataset dan Fitur yang Digunakan")
    p = doc.add_paragraph(
        "Pada tahap Progress Report 2, tim telah berhasil mengintegrasikan dataset nyata yang sebelumnya "
        "dieksplorasi pada Progress Report 1. Dataset yang digunakan adalah Drowsiness Prediction Dataset (Kaggle/MRL Dataset) "
        "yang memuat total 9.120 citra wajah dengan resolusi 480 × 640 piksel serta rasio kelas yang seimbang (balanced 50:50):"
    )
    doc.add_paragraph("•  Kelas 0 (Active Subjects): 4.560 citra wajah subjek dalam kondisi sadar/terjaga/fokus (mata terbuka normal).", style='List Bullet')
    doc.add_paragraph("•  Kelas 1 (Fatigue Subjects): 4.560 citra wajah subjek dalam kondisi lelah, mengantuk, atau menguap.", style='List Bullet')

    p = doc.add_paragraph(
        "Alih-alih melatih citra piksel mentah (raw pixels) yang membebani komputasi real-time, tim menerapkan reduksi dimensionalitas "
        "berbasis facial landmarks MediaPipe yang menghasilkan 4 fitur numerik utama:"
    )
    doc.add_paragraph("1.  ear_left: Eye Aspect Ratio untuk kelopak mata kiri.", style='List Number')
    doc.add_paragraph("2.  ear_right: Eye Aspect Ratio untuk kelopak mata kanan.", style='List Number')
    doc.add_paragraph("3.  ear_avg: Rata-rata bukaan kedua mata (ear_left + ear_right) / 2.", style='List Number')
    doc.add_paragraph("4.  mar: Mouth Aspect Ratio bukaan bibir bagian dalam saat menguap.", style='List Number')

    p_penyesuaian = doc.add_paragraph()
    r = p_penyesuaian.add_run("Penyesuaian dari Progress Report 1: ")
    r.font.bold = True
    p_penyesuaian.add_run(
        "Pada Progress Report 1, sistem baru mengandalkan aturan ambang batas statis (geometric rule-based threshold). "
        "Pada Progress Report 2, tim telah berhasil membangun pipeline otomatis untuk mengekstrak fitur EAR dan MAR dari ribuan citra "
        "ke dalam file dataset_features.csv dan melatih model klasifikasi Machine Learning yang terverifikasi secara statistik."
    )

    add_h2("1.2 Tahapan Persiapan Data dan Feature Engineering")
    p = doc.add_paragraph(
        "Tahapan pengolahan data dilakukan melalui skrip terpadu extract_and_train.py dengan rincian alur sebagai berikut:"
    )
    doc.add_paragraph("1.  Preprocessing Citra: Konversi citra BGR ke ruang warna RGB dan validasi keterbacaan berkas.", style='List Number')
    doc.add_paragraph("2.  Ekstraksi Landmark: Menjalankan deteksi titik wajah menggunakan arsitektur Universal FaceMesh.", style='List Number')
    doc.add_paragraph(
        "3.  Kalkulasi Geometri Euclidean:\n"
        "    •  Formula EAR: EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)\n"
        "       Menggunakan 6 titik koordinat di sekeliling kelopak mata (mata kiri: indeks 362, 385, 387, 263, 373, 380; "
        "mata kanan: indeks 33, 160, 158, 133, 153, 144).\n"
        "    •  Formula MAR: MAR = (||p2 - p8|| + ||p3 - p7|| + ||p4 - p6||) / (2 * ||p1 - p5||)\n"
        "       Menggunakan 8 titik koordinat bibir dalam (indeks 78, 81, 13, 311, 308, 402, 14, 178) "
        "guna menghindari bias ketebalan bibir luar saat menguap.",
        style='List Number'
    )
    doc.add_paragraph("4.  Penyusunan Data Tabular: Sebanyak 2.000 sampel representatif (1.000 Active dan 1.000 Fatigue) diekstrak dan disimpan ke file dataset_features.csv.", style='List Number')

    add_h2("1.3 Algoritma yang Diimplementasikan dan Alasan Pemilihannya")
    doc.add_paragraph(
        "Tim mengimplementasikan dan menguji tiga algoritma Machine Learning sebagai perbandingan eksperimen:\n"
        "1.  Logistic Regression: Model linier sederhana sebagai tolok ukur awal (baseline).\n"
        "2.  Support Vector Machine (SVM) Kernel RBF: Mampu memetakan batasan non-linear bukaan mata dan mulut ke ruang berdimensi tinggi.\n"
        "3.  Random Forest Classifier: Menggabungkan 100 decision trees dengan teknik bagging untuk mengatasi variasi ekspresi wajah individu.\n\n"
        "Alasan Utama Pemilihan Random Forest:\n"
        "•  Tahan terhadap outlier dan variasi anatomi wajah alami (seperti bentuk mata sipit atau lebar bawaan).\n"
        "•  Waktu inferensi per frame sangat cepat (< 1 ms), sangat ideal untuk menjaga aliran video webcam tetap lancar (> 30 FPS) tanpa lag komputasi."
    )

    add_h2("1.4 Proses Eksperimen dan Hasil Evaluasi Model")
    doc.add_paragraph(
        "Eksperimen dilakukan menggunakan skema Stratified Train-Test Split dengan rasio 80% Data Latih (1.600 sampel) "
        "dan 20% Data Uji (400 sampel terstratifikasi). Berikut adalah tabel perbandingan performa ketiga model:"
    )

    # TABEL HASIL EKSPERIMEN
    table = doc.add_table(rows=4, cols=6)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Algoritma / Konfigurasi", "Akurasi", "Presisi (Fatigue)", "Recall (Fatigue)", "F1-Score", "Status Evaluasi"]
    
    # Header formatting
    for col_idx, text in enumerate(headers):
        cell = table.cell(0, col_idx)
        set_cell_background(cell, "1B365D")
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.font.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    data_rows = [
        ["Logistic Regression", "88.50%", "0.94", "0.82", "0.88", "Baseline"],
        ["SVM (Kernel RBF, C=1.0)", "90.75%", "0.95", "0.86", "0.90", "Baik"],
        ["Random Forest (n=100, depth=10)", "91.75%", "0.95", "0.89", "0.91", "Terbaik (Dipilih)"]
    ]

    for row_idx, data in enumerate(data_rows, start=1):
        for col_idx, val in enumerate(data):
            cell = table.cell(row_idx, col_idx)
            bg = "F9FBFC" if row_idx % 2 == 1 else "FFFFFF"
            set_cell_background(cell, bg)
            set_cell_margins(cell, top=70, bottom=70, left=100, right=100)
            p = cell.paragraphs[0]
            if col_idx in [1, 2, 3, 4]:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(val)
            r.font.size = Pt(9.5)
            if row_idx == 3:
                r.font.bold = True

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # CONFUSION MATRIX
    add_h3("Detail Evaluasi Model Terpilih (Random Forest Classifier):")
    doc.add_paragraph(
        "•  Akurasi Akhir Pengujian: 91.75%\n"
        "•  Confusion Matrix (Evaluasi pada 400 data uji):\n"
        "   - True Active (TN) : 190 sampel (terdeteksi sadar dengan benar)\n"
        "   - False Fatigue (FP): 10 sampel (kondisi sadar salah terdeteksi kantuk)\n"
        "   - False Active (FN) : 23 sampel (kondisi kantuk salah terdeteksi sadar)\n"
        "   - True Fatigue (TP) : 177 sampel (terdeteksi kantuk dengan benar)\n"
        "•  Laporan Metrik Rinci:\n"
        "   - Kelas Active: Presisi = 89%, Recall = 95%, F1-Score = 92%\n"
        "   - Kelas Fatigue: Presisi = 95%, Recall = 89%, F1-Score = 91%"
    )

    add_h2("1.5 Model yang Dipilih dan Pengujian pada Video Stream")
    doc.add_paragraph(
        "Model yang resmi dipilih dan diekspor ke file bobot drowsiness_model.pkl adalah Random Forest Classifier. "
        "Untuk menguji kinerja model saat diterapkan pada aliran video langsung, tim membangun aplikasi main_app.py "
        "yang menyediakan dua mode deteksi dinamis yang dapat ditukar kapan saja dengan menekan tombol keyboard 'M':\n"
        "1.  Mode Aturan Geometri (Rule-Based): Deteksi berbasis aturan ambang batas EAR < 0.22 dan MAR > 0.55.\n"
        "2.  Mode Machine Learning (ML Mode): Prediksi status berbasis model Random Forest terlatih yang disinkronkan dengan filter temporal buffer."
    )

    add_h2("1.6 Bagian Pengembangan yang Belum Selesai & Rencana Tindak Lanjut")
    doc.add_paragraph(
        "Aspek yang masih dalam proses pengerjaan untuk Laporan Akhir:\n"
        "•  [Belum Selesai] Pengujian performa deteksi pada kondisi pencahayaan rendah (low-light) seperti kabin kendaraan malam hari.\n"
        "•  [Belum Selesai] Penambahan estimasi kemiringan kepala (head pose estimation / nodding detection) untuk mendeteksi kepala tertunduk saat kantuk berat.\n\n"
        "Rencana Tindak Lanjut:\n"
        "1.  Menerapkan teknik augmentasi penyesuaian kecerahan pada pipeline citra masukan.\n"
        "2.  Mengekstrak sudut rotasi kepala (pitch, yaw, roll) dari landmark hidung dan dagu untuk digabungkan ke fitur klasifikasi.\n"
        "3.  Melakukan pengujian langsung bersama pengguna (user testing) dan menyusun analisis metrik komprehensif pada Final Report."
    )

    # ==========================================
    # BAB 2: KENDALA & SOLUSI
    # ==========================================
    add_h1("2. Kendala & Solusi")
    doc.add_paragraph(
        "Selama proses eksperimen Progress Report 2, tim berhasil menganalisis dan menyelesaikan tiga kendala teknis utama:"
    )

    add_h2("Kendala 1: Perubahan Arsitektur Library MediaPipe pada Lingkungan Pengujian")
    doc.add_paragraph(
        "•  Masalah: Muncul error AttributeError: module 'mediapipe' has no attribute 'solutions' saat aplikasi main_app.py dijalankan.\n"
        "•  Penyebab: Pada rilis MediaPipe versi 1.x terbaru, antarmuka klasik mp.solutions.face_mesh telah digantikan oleh MediaPipe Tasks API (mp.tasks.vision.FaceLandmarker) yang membutuhkan model terkompilasi (.task).\n"
        "•  Solusi: Tim membangun kelas adaptor universal (UniversalFaceMesh) yang mendukung kompatibilitas dua arah (backward-forward compatibility). Sistem otomatis mendeteksi versi MediaPipe dan mengunduh model face_landmarker.task (~3.7 MB) jika diperlukan.\n"
        "•  Hasil: Kode dapat dijalankan secara konsisten di komputer seluruh anggota tim tanpa terhambat perbedaan versi pustaka."
    )

    add_h2("Kendala 2: Ketidakcocokan Dimensi Input Model (Feature Dimension Mismatch)")
    doc.add_paragraph(
        "•  Masalah: Saat beralih ke mode Machine Learning, muncul error ValueError: X has 6 features, but RandomForestClassifier is expecting 4 features as input.\n"
        "•  Penyebab: Model ML yang dilatih dari dataset riil Kaggle menggunakan 4 fitur (ear_left, ear_right, ear_avg, mar), sedangkan modul inferensi video awal mengirimkan 6 fitur.\n"
        "•  Solusi: Mengimplementasikan mekanisme Auto-Dimension Inspection pada kelas DrowsinessMLPredictor yang secara otomatis memeriksa atribut model.n_features_in_ dan memformat vektor masukan secara dinamis.\n"
        "•  Hasil: Peralihan antara mode Rule-Based dan Machine Learning berjalan mulus secara instan tanpa terjadi error dimensi array."
    )

    add_h2("Kendala 3: Sensitivitas Ekstrem Model ML pada Video Stream (False Positive Kedipan)")
    doc.add_paragraph(
        "•  Masalah: Pada pengujian awal mode ML dengan webcam, kedipan mata normal atau gerakan mulut sedikit saat berbicara langsung memicu status mengantuk dan membunyikan alarm suara.\n"
        "•  Penyebab: Dataset gambar Kaggle terdiri dari foto statis tunggal (snapshot). Dalam 1 foto, kondisi mata terpejam akibat kedipan singkat (0.1 detik) dan kondisi tertidur/microsleep (2 detik) memiliki tampilan visual yang sama persis. Akibatnya, model yang memprediksi frame-by-frame langsung memvonis kedipan sebagai kantuk.\n"
        "•  Solusi: Tim menerapkan algoritma Temporal Post-Processing Buffer pada keluaran model ML:\n"
        "   - Kedipan normal (1 - 8 frame ≈ 0.1 - 0.27 detik) ditampilkan sebagai status 'ML: KEDIPAN NORMAL' dan alarm suara dinonaktifkan.\n"
        "   - Alarm bahaya suara baru akan aktif jika model mendeteksi kondisi mata terpejam beruntun selama minimal ≥ 20 frame (≈ 0.7 - 1.0 detik), yang mencerminkan microsleep sesungguhnya.\n"
        "•  Hasil: Tingkat alarm palsu berhasil diredam 100% pada kedipan mata normal, sementara kepekaan deteksi microsleep tetap sangat responsif."
    )

    # ==========================================
    # BAB 3: KOORDINASI TIM
    # ==========================================
    add_h1("3. Koordinasi Tim")
    doc.add_paragraph(
        "Setiap anggota kelompok telah memberikan kontribusi nyata dan terukur sesuai dengan pembagian tanggung jawab proyek:"
    )

    add_h2("1. Fadel Muhammad (NIM: 2411522029)")
    doc.add_paragraph(
        "•  Kontribusi Nyata:\n"
        "   - Bertanggung jawab mengunduh, mengeksplorasi, dan mengorganisasi dataset Kaggle Drowsiness Prediction Dataset (9.120 citra wajah).\n"
        "   - Merancang skema pembagian data latih (80%) dan data uji (20%) secara stratified agar proporsi kelas tetap seimbang.\n"
        "   - Menyusun analisis statistik data serta mendokumentasikan laporan Progress Report 2.",
        style='Normal'
    )

    add_h2("2. Muhammad Zada Aufa Ningrat (NIM: 2411522035)")
    doc.add_paragraph(
        "•  Kontribusi Nyata:\n"
        "   - Merancang dan membangun skrip otomatisasi ekstraksi fitur extract_and_train.py untuk menghasilkan file dataset_features.csv.\n"
        "   - Melakukan eksperimen pemodelan Machine Learning (Logistic Regression, SVM RBF, Random Forest) dan mengekspor model terpilih ke drowsiness_model.pkl.\n"
        "   - Mengembangkan kelas adaptor UniversalFaceMesh guna mengatasi kendala perbedaan versi MediaPipe.",
        style='Normal'
    )

    add_h2("3. Daffa Valiant Hansen (NIM: 2411523004)")
    doc.add_paragraph(
        "•  Kontribusi Nyata:\n"
        "   - Bertanggung jawab pada pengujian langsung aplikasi webcam real-time (main_app.py) dengan berbagai skenario kedipan dan menguap.\n"
        "   - Menemukan kendala sensitivitas tinggi pada mode ML dan merumuskan solusi Temporal Post-Processing Buffer.\n"
        "   - Menguji performa fungsionalitas tombol ('M' dan 'R'), validasi alarm audio, serta pencatatan metrik Confusion Matrix.",
        style='Normal'
    )

    add_h2("Mekanisme Koordinasi Tim")
    doc.add_paragraph(
        "Ketika kendala sensitivitas kedipan dan perbedaan versi pustaka MediaPipe muncul, tim melakukan koordinasi intensif melalui "
        "diskusi daring serta sesi pengujian bersama (pair testing). Fadel membedah karakteristik statistik nilai EAR/MAR pada dataset, "
        "Zada memperbarui arsitektur kode ekstraksi dan algoritma ML, sementara Daffa menguji performa responsivitas sistem langsung "
        "pada webcam. Melalui pembagian kerja yang saling melengkapi ini, seluruh integrasi teknis berhasil diselesaikan dengan baik."
    )

    # Simpan dokumen
    doc.save(output_path)
    print(f"[+] Dokumen Word berhasil dibuat: '{output_path}'")


if __name__ == "__main__":
    create_progress_report_docx()
