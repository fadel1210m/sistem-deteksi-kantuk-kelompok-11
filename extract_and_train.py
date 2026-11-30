"""
Ekstraksi Fitur & Pelatihan Model ML dari Dataset Nyata (Kaggle Drowsiness Dataset)
Kelompok 11 - Machine Learning (Universitas Andalas)

Alur Kerja:
1. Membaca gambar dari 'dataset/0 FaceImages/Active Subjects' (Label 0: Normal)
2. Membaca gambar dari 'dataset/0 FaceImages/Fatigue Subjects' (Label 1: Fatigue/Kantuk)
3. Mengekstrak koordinat landmark wajah via MediaPipe (UniversalFaceMesh)
4. Menghitung nilai EAR (kiri, kanan, rata-rata) dan MAR
5. Menyimpan kumpulan fitur ke 'dataset_features.csv'
6. Melatih model Machine Learning (Random Forest) pada data riil
7. Menghasilkan metrik evaluasi lengkap (Akurasi, Presisi, Recall, F1-Score)
8. Menyimpan model terlatih ke 'drowsiness_model.pkl'
"""

import os
import sys

# Matikan log verbose TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from main_app import UniversalFaceMesh
from feature_extraction import extract_features_from_landmarks


def extract_features_from_dataset(
    dataset_dir: str = r".\dataset\0 FaceImages",
    output_csv: str = "dataset_features.csv",
    sample_limit_per_class: int = 1500  # Menggunakan sampel representatif agar cepat dan akurat
):
    """
    Mengekstrak fitur EAR & MAR dari gambar di folder dataset dan menyimpannya ke CSV.
    """
    print("=" * 65)
    print(" 1. EKSTRAKSI FITUR DARI DATASET GAMBAR")
    print("=" * 65)

    active_dir = os.path.join(dataset_dir, "Active Subjects")
    fatigue_dir = os.path.join(dataset_dir, "Fatigue Subjects")

    if not os.path.exists(active_dir) or not os.path.exists(fatigue_dir):
        print(f"[ERROR] Folder dataset tidak ditemukan di: {dataset_dir}")
        return None

    classes = [
        {"dir": active_dir, "label": 0, "name": "Active / Normal"},
        {"dir": fatigue_dir, "label": 1, "name": "Fatigue / Kantuk"}
    ]

    ufm = UniversalFaceMesh()
    records = []

    for cls in classes:
        all_files = [f for f in os.listdir(cls["dir"]) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if sample_limit_per_class is not None and sample_limit_per_class < len(all_files):
            selected_files = all_files[:sample_limit_per_class]
        else:
            selected_files = all_files

        print(f"\n[-] Memproses {len(selected_files)} gambar untuk kategori: {cls['name']}...")
        success_count = 0

        for fname in tqdm(selected_files, desc=cls["name"]):
            img_path = os.path.join(cls["dir"], fname)
            img = cv2.imread(img_path)
            if img is None:
                continue

            h, w, _ = img.shape
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            landmarks = ufm.process(rgb)

            if landmarks is not None:
                feats = extract_features_from_landmarks(landmarks, w, h)
                records.append({
                    "filename": fname,
                    "ear_left": feats["ear_left"],
                    "ear_right": feats["ear_right"],
                    "ear_avg": feats["ear_avg"],
                    "mar": feats["mar"],
                    "label": cls["label"],
                    "class_name": cls["name"]
                })
                success_count += 1

        print(f"[+] Berhasil mengekstrak {success_count}/{len(selected_files)} wajah terdeteksi.")

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    print(f"\n[+] Seluruh fitur berhasil disimpan ke: '{output_csv}' (Total: {len(df)} sampel)")
    return df


def train_model_from_csv(csv_path: str = "dataset_features.csv", model_output: str = "drowsiness_model.pkl"):
    """
    Melatih model Machine Learning menggunakan fitur yang telah diekstrak ke file CSV.
    """
    print("\n" + "=" * 65)
    print(" 2. PELATIHAN MODEL MACHINE LEARNING DARI DATA RIIL")
    print("=" * 65)

    if not os.path.exists(csv_path):
        print(f"[ERROR] File '{csv_path}' belum ada. Jalankan ekstraksi fitur terlebih dahulu.")
        return

    df = pd.read_csv(csv_path)
    print(f"[-] Distribusi data:\n{df['class_name'].value_counts()}\n")

    # Fitur yang digunakan untuk pelatihan
    feature_cols = ["ear_left", "ear_right", "ear_avg", "mar"]
    X = df[feature_cols].values
    y = df["label"].values

    # Pembagian Train (80%) dan Test (20%) secara stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"[-] Data Latih (Train) : {X_train.shape[0]} sampel")
    print(f"[-] Data Uji (Test)    : {X_test.shape[0]} sampel")
    print("\n[-] Menjalankan eksperimen komparasi 3 algoritma...\n")

    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "SVM (Kernel RBF)": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
        "Random Forest (n=100, d=10)": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight="balanced"
        )
    }

    best_model = None
    best_name = ""
    best_acc = -1.0
    best_pred = None

    print(f"{'Algoritma':<28} | {'Akurasi':<8} | {'Presisi':<8} | {'Recall':<8} | {'F1-Score':<8}")
    print("-" * 72)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"{name:<28} | {acc*100:>6.2f}%  | {prec:>8.2f} | {rec:>8.2f} | {f1:>8.2f}")

        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_name = name
            best_pred = y_pred

    print("-" * 72)
    print(f"\n[+] MODEL TERBAIK: {best_name} (Akurasi: {best_acc * 100:.2f}%)")

    cm = confusion_matrix(y_test, best_pred)
    print("\n[+] Confusion Matrix (Model Terbaik):")
    print(f"    [[TN: {cm[0][0]:<4}  FP: {cm[0][1]:<4}]")
    print(f"     [FN: {cm[1][0]:<4}  TP: {cm[1][1]:<4}]]")

    print("\n[+] Laporan Klasifikasi (Model Terbaik):")
    print(classification_report(y_test, best_pred, target_names=["Active (Normal)", "Fatigue (Kantuk)"]))

    # Simpan model terbaik
    joblib.dump(best_model, model_output)
    print(f"[+] Model final ({best_name}) berhasil disimpan ke '{model_output}'!")


if __name__ == "__main__":
    # Batas sampel per kelas bisa disesuaikan:
    # 1000-1500 sampel per kelas (~2000-3000 gambar) sangat cukup untuk menghasilkan
    # model yang sangat akurat dan proses ekstraksinya hanya butuh beberapa menit.
    csv_file = "dataset_features.csv"

    if not os.path.exists(csv_file):
        df_feats = extract_features_from_dataset(sample_limit_per_class=1000)
    else:
        print(f"[*] File '{csv_file}' sudah ada. Langsung melatih model...")

    train_model_from_csv(csv_file)
