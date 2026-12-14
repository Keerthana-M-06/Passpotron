
import os
import sqlite3
import json
from datetime import datetime


PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATABASE_DIR = os.path.join(PROJECT_DIR, "database")

DATABASE_PATH = os.path.join(
    DATABASE_DIR,
    "screening_history.db"
)


def get_connection():
    os.makedirs(DATABASE_DIR, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_history_database():
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS screening_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                attempt_id TEXT UNIQUE NOT NULL,
                screened_at TEXT NOT NULL,
                passenger_name TEXT,
                passport_number TEXT,
                date_of_birth TEXT,
                final_status TEXT NOT NULL,
                reason TEXT,
                alert_source TEXT,
                matched_record TEXT,
                face_similarity REAL
            )
        """)

        connection.commit()

    finally:
        connection.close()


def save_screening_event(
    attempt_id,
    mrz_data,
    final_status,
    reason,
    passport_watchlist_result=None,
    face_watchlist_result=None,
    face_similarity=None
):
    """
    Saves one completed screening attempt.

    attempt_id is unique, so Streamlit reruns cannot create
    duplicate history entries for the same attempt.
    """

    initialize_history_database()

    mrz_data = mrz_data or {}
    passport_watchlist_result = passport_watchlist_result or {}
    face_watchlist_result = face_watchlist_result or {}

    passport_found = (
        passport_watchlist_result.get("found") is True
    )

    face_found = (
        face_watchlist_result.get("status") == "POSSIBLE_MATCH"
    )

    if passport_found and face_found:
        alert_source = "PASSPORT DETAILS + FACE"

    elif passport_found:
        alert_source = "PASSPORT DETAILS"

    elif face_found:
        alert_source = "FACE"

    else:
        alert_source = None

    matched_record = {
        "passport_match": (
            passport_watchlist_result.get("matched_record")
            if passport_found else None
        ),
        "face_match": {
            "matched_code": face_watchlist_result.get("matched_code"),
            "matched_name": face_watchlist_result.get("matched_name"),
            "similarity": face_watchlist_result.get("similarity")
        } if face_found else None
    }

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT OR IGNORE INTO screening_history (
                attempt_id,
                screened_at,
                passenger_name,
                passport_number,
                date_of_birth,
                final_status,
                reason,
                alert_source,
                matched_record,
                face_similarity
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            attempt_id,
            datetime.now().astimezone().isoformat(timespec="seconds"),
            mrz_data.get("name"),
            mrz_data.get("passport_number"),
            mrz_data.get("date_of_birth"),
            final_status,
            reason,
            alert_source,
            json.dumps(matched_record, default=str),
            face_similarity
        ))

        connection.commit()

        # True means a new history entry was inserted.
        return cursor.rowcount == 1

    finally:
        connection.close()


def get_dashboard_counts():
    initialize_history_database()

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN final_status = 'VERIFIED'
                    THEN 1 ELSE 0 END) AS verified,
                SUM(CASE WHEN final_status = 'WATCHLIST ALERT'
                    THEN 1 ELSE 0 END) AS alerts,
                SUM(CASE WHEN final_status = 'MANUAL REVIEW'
                    THEN 1 ELSE 0 END) AS manual_review,
                SUM(CASE WHEN final_status = 'VERIFICATION FAILED'
                    THEN 1 ELSE 0 END) AS failed
            FROM screening_history
        """)

        row = cursor.fetchone()

        return {
            "total": row["total"] or 0,
            "verified": row["verified"] or 0,
            "alerts": row["alerts"] or 0,
            "manual_review": row["manual_review"] or 0,
            "failed": row["failed"] or 0
        }

    finally:
        connection.close()


def get_screening_history(limit=200):
    initialize_history_database()

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT *
            FROM screening_history
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))

        return [dict(row) for row in cursor.fetchall()]

    finally:
        connection.close()


def get_watchlist_alerts(limit=200):
    initialize_history_database()

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT *
            FROM screening_history
            WHERE final_status = 'WATCHLIST ALERT'
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))

        return [dict(row) for row in cursor.fetchall()]

    finally:
        connection.close()
