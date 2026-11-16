"""
Modul Ekstraksi Fitur (EAR & MAR) menggunakan MediaPipe Face Mesh Landmark
Kelompok 11 - Machine Learning
"""

import numpy as np

# Indeks Landmark MediaPipe Face Mesh (Total 468 titik)
# Format Mata Kiri (perspektif subjek):
# [outer_corner, top1, top2, inner_corner, bottom2, bottom1]
LEFT_EYE_LANDMARKS = [362, 385, 387, 263, 373, 380]

# Format Mata Kanan (perspektif subjek):
# [outer_corner, top1, top2, inner_corner, bottom2, bottom1]
RIGHT_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]

# Format Mulut (Bibir dalam untuk mendeteksi bukaan menguap secara presisi):
# Horizontal: 78 (sudut kiri), 308 (sudut kanan)
# Vertikal: 81-178, 13-14 (tengah), 311-402
MOUTH_LANDMARKS = [78, 81, 13, 311, 308, 402, 14, 178]


def euclidean_dist(pt1, pt2):
    """Menghitung jarak Euclidean antara dua titik (x, y)."""
    return np.linalg.norm(np.array(pt1) - np.array(pt2))


def calculate_ear(eye_points):
    """
    Menghitung Eye Aspect Ratio (EAR) berdasarkan paper Soukupová & Čech (2016).
    Formula:
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    
    Argumen:
        eye_points: list/array 6 titik koordinat (x, y) sesuai urutan:
                    [p1(outer), p2(top1), p3(top2), p4(inner), p5(bottom2), p6(bottom1)]
    Output:
        float: Nilai EAR (umumnya ~0.25 - 0.35 saat mata terbuka, < 0.20 saat tertutup)
    """
    if len(eye_points) < 6:
        return 0.0

    p1, p2, p3, p4, p5, p6 = eye_points

    # Jarak vertikal
    vertical_1 = euclidean_dist(p2, p6)
    vertical_2 = euclidean_dist(p3, p5)

    # Jarak horizontal
    horizontal = euclidean_dist(p1, p4)

    if horizontal == 0:
        return 0.0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return float(ear)


def calculate_mar(mouth_points):
    """
    Menghitung Mouth Aspect Ratio (MAR) untuk mendeteksi bukaan mulut saat menguap.
    Formula:
        MAR = (||p2 - p8|| + ||p3 - p7|| + ||p4 - p6||) / (2 * ||p1 - p5||)
        
    Argumen:
        mouth_points: 8 koordinat bibir dalam:
                      [p1(kiri), p2, p3(tengah_atas), p4, p5(kanan), p6, p7(tengah_bawah), p8]
    Output:
        float: Nilai MAR (umumnya < 0.3 saat normal/berbicara pelan, > 0.55 - 0.6 saat menguap)
    """
    if len(mouth_points) < 8:
        return 0.0

    p1, p2, p3, p4, p5, p6, p7, p8 = mouth_points

    v1 = euclidean_dist(p2, p8)
    v2 = euclidean_dist(p3, p7)
    v3 = euclidean_dist(p4, p6)
    horizontal = euclidean_dist(p1, p5)

    if horizontal == 0:
        return 0.0

    mar = (v1 + v2 + v3) / (2.0 * horizontal)
    return float(mar)


def extract_features_from_landmarks(landmarks, frame_w, frame_h):
    """
    Mengekstrak nilai EAR kiri, EAR kanan, rata-rata EAR, dan MAR dari kumpulan landmark MediaPipe.
    
    Argumen:
        landmarks: Objek landmark dari MediaPipe Face Mesh.
        frame_w: Lebar frame (resolusi kamera).
        frame_h: Tinggi frame (resolusi kamera).
    Output:
        dict: Berisi 'ear_left', 'ear_right', 'ear_avg', 'mar'
    """
    # Ekstraksi koordinat pixel mata kiri
    left_eye_pts = [
        (landmarks[idx].x * frame_w, landmarks[idx].y * frame_h)
        for idx in LEFT_EYE_LANDMARKS
    ]
    # Ekstraksi koordinat pixel mata kanan
    right_eye_pts = [
        (landmarks[idx].x * frame_w, landmarks[idx].y * frame_h)
        for idx in RIGHT_EYE_LANDMARKS
    ]
    # Ekstraksi koordinat pixel mulut
    mouth_pts = [
        (landmarks[idx].x * frame_w, landmarks[idx].y * frame_h)
        for idx in MOUTH_LANDMARKS
    ]

    ear_left = calculate_ear(left_eye_pts)
    ear_right = calculate_ear(right_eye_pts)
    ear_avg = (ear_left + ear_right) / 2.0
    mar = calculate_mar(mouth_pts)

    return {
        "ear_left": ear_left,
        "ear_right": ear_right,
        "ear_avg": ear_avg,
        "mar": mar,
        "left_eye_pts": left_eye_pts,
        "right_eye_pts": right_eye_pts,
        "mouth_pts": mouth_pts
    }
