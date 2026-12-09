
import os
import sqlite3

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATABASE_DIR = os.path.join(PROJECT_DIR, "database")
DATABASE_PATH = os.path.join(DATABASE_DIR, "watchlist.db")


def get_connection():

    os.makedirs(DATABASE_DIR, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database():

    connection = get_connection()

    try:
        cursor = connection.cursor()

        # Existing passport-details table.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS watchlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                passport_number TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                date_of_birth TEXT NOT NULL,
                reason TEXT NOT NULL,
                record_status TEXT DEFAULT 'ACTIVE'
            )
        """)

        # New table for FaceNet embeddings.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS watchlist_face_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                watchlist_id INTEGER NOT NULL,
                reference_code TEXT NOT NULL,
                embedding BLOB NOT NULL,
                record_status TEXT DEFAULT 'ACTIVE',

                FOREIGN KEY (watchlist_id)
                REFERENCES watchlist(id),

                UNIQUE(watchlist_id, reference_code)
            )
        """)

        connection.commit()

        print("Watchlist database initialized successfully.")

    finally:
        connection.close()


def add_watchlist_record(
    passport_number,
    full_name,
    date_of_birth,
    reason
):

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT OR IGNORE INTO watchlist (
                passport_number,
                full_name,
                date_of_birth,
                reason
            )
            VALUES (?, ?, ?, ?)
        """, (
            passport_number.strip().upper(),
            full_name.strip().upper(),
            date_of_birth.strip(),
            reason.strip()
        ))

        connection.commit()

    finally:
        connection.close()


def get_all_records():

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                passport_number,
                full_name,
                date_of_birth,
                reason,
                record_status
            FROM watchlist
        """)

        return cursor.fetchall()

    finally:
        connection.close()


def get_watchlist_record_by_passport_number(passport_number):

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT id, passport_number, full_name
            FROM watchlist
            WHERE passport_number = ?
              AND record_status = 'ACTIVE'
        """, (passport_number.strip().upper(),))

        return cursor.fetchone()

    finally:
        connection.close()


def save_face_embedding(
    watchlist_id,
    reference_code,
    embedding_bytes
):

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT OR REPLACE INTO watchlist_face_embeddings (
                watchlist_id,
                reference_code,
                embedding,
                record_status
            )
            VALUES (?, ?, ?, 'ACTIVE')
        """, (
            watchlist_id,
            reference_code,
            sqlite3.Binary(embedding_bytes)
        ))

        connection.commit()

    finally:
        connection.close()


def get_active_face_embeddings():

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                f.reference_code,
                w.passport_number,
                w.full_name,
                f.embedding

            FROM watchlist_face_embeddings f

            JOIN watchlist w
                ON f.watchlist_id = w.id

            WHERE f.record_status = 'ACTIVE'
              AND w.record_status = 'ACTIVE'
        """)

        return cursor.fetchall()

    finally:
        connection.close()
