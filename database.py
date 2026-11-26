"""
Modul Database Relasional (SQLite) untuk Sistem Informasi Pemantauan Kantuk (K3)
Kelompok 11 - Universitas Andalas
"""

import sqlite3
from datetime import datetime

DB_PATH = "safety_monitoring.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Inisialisasi tabel workers dan drowsiness_logs serta data awal jika kosong."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS workers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            worker_code TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            division TEXT NOT NULL,
            shift TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS drowsiness_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            worker_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            mode TEXT NOT NULL,
            event_type TEXT NOT NULL,
            ear REAL NOT NULL,
            mar REAL NOT NULL,
            confidence REAL NOT NULL,
            status_tindak_lanjut TEXT NOT NULL DEFAULT 'BELUM_DITINDAK',
            FOREIGN KEY (worker_id) REFERENCES workers(id) ON DELETE CASCADE
        )
    """)

    # Seed data pekerja awal jika tabel masih kosong
    cur.execute("SELECT COUNT(*) FROM workers")
    if cur.fetchone()[0] == 0:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sample_workers = [
            ("DRV-001", "Fadel Muhammad", "Logistik Malam - Armada A", "Shift Malam (22:00 - 06:00)", now_str),
            ("DRV-002", "Muhammad Zada Aufa", "Logistik Malam - Armada B", "Shift Malam (22:00 - 06:00)", now_str),
            ("OPR-003", "Daffa Valiant Hansen", "Operator Ruang Kontrol", "Shift Sore (14:00 - 22:00)", now_str),
        ]
        cur.executemany(
            "INSERT INTO workers (worker_code, name, division, shift, created_at) VALUES (?, ?, ?, ?, ?)",
            sample_workers
        )

    conn.commit()
    conn.close()


# --- CRUD PEKERJA ---
def get_workers():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM workers ORDER BY id ASC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_worker_by_id(worker_id: int):
    conn = get_connection()
    row = conn.execute("SELECT * FROM workers WHERE id = ?", (worker_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def add_worker(worker_code: str, name: str, division: str, shift: str):
    conn = get_connection()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO workers (worker_code, name, division, shift, created_at) VALUES (?, ?, ?, ?, ?)",
            (worker_code.strip(), name.strip(), division.strip(), shift.strip(), now_str)
        )
        conn.commit()
        new_id = cur.lastrowid
        conn.close()
        return {"success": True, "id": new_id}
    except sqlite3.IntegrityError:
        conn.close()
        return {"success": False, "error": "Kode pekerja sudah terdaftar."}


def delete_worker(worker_id: int):
    conn = get_connection()
    conn.execute("DELETE FROM workers WHERE id = ?", (worker_id,))
    conn.commit()
    conn.close()


# --- LOG KEJADIAN KANTUK ---
def insert_log(worker_id: int, mode: str, event_type: str, ear: float, mar: float, confidence: float):
    conn = get_connection()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        """
        INSERT INTO drowsiness_logs (worker_id, timestamp, mode, event_type, ear, mar, confidence, status_tindak_lanjut)
        VALUES (?, ?, ?, ?, ?, ?, ?, 'BELUM_DITINDAK')
        """,
        (worker_id, now_str, mode, event_type, round(ear, 4), round(mar, 4), round(confidence, 4))
    )
    conn.commit()
    conn.close()


def get_logs(limit: int = 100):
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT l.*, w.worker_code, w.name AS worker_name, w.division, w.shift
        FROM drowsiness_logs l
        JOIN workers w ON l.worker_id = w.id
        ORDER BY l.id DESC
        LIMIT ?
        """,
        (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def mark_log_handled(log_id: int):
    conn = get_connection()
    conn.execute(
        "UPDATE drowsiness_logs SET status_tindak_lanjut = 'SUDAH_DIINGATKAN' WHERE id = ?",
        (log_id,)
    )
    conn.commit()
    conn.close()


def get_dashboard_stats():
    conn = get_connection()
    total_workers = conn.execute("SELECT COUNT(*) FROM workers").fetchone()[0]
    total_microsleep = conn.execute(
        "SELECT COUNT(*) FROM drowsiness_logs WHERE event_type LIKE '%MICROSLEEP%'"
    ).fetchone()[0]
    total_yawn = conn.execute(
        "SELECT COUNT(*) FROM drowsiness_logs WHERE event_type = 'MENGUAP'"
    ).fetchone()[0]
    pending_actions = conn.execute(
        "SELECT COUNT(*) FROM drowsiness_logs WHERE status_tindak_lanjut = 'BELUM_DITINDAK'"
    ).fetchone()[0]
    conn.close()
    return {
        "total_workers": total_workers,
        "total_microsleep": total_microsleep,
        "total_yawn": total_yawn,
        "pending_actions": pending_actions
    }
