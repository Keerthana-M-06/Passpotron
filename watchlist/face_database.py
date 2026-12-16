import os
import sqlite3
from datetime import datetime

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATABASE_DIR = os.path.join(PROJECT_DIR, "database")
DATABASE_PATH = os.path.join(DATABASE_DIR, "face_watchlist.db")


def get_connection():
    os.makedirs(DATABASE_DIR, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_face_database():
    """Create the table and safely migrate existing rows without losing embeddings."""
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS face_watchlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_code TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                record_type TEXT DEFAULT 'DEMO_WATCHLIST',
                created_at TEXT,
                record_status TEXT DEFAULT 'ACTIVE'
            )
        """)
        cursor.execute("PRAGMA table_info(face_watchlist)")
        columns = {row["name"] for row in cursor.fetchall()}
        if "record_status" not in columns:
            cursor.execute("""
                ALTER TABLE face_watchlist
                ADD COLUMN record_status TEXT DEFAULT 'ACTIVE'
            """)
        cursor.execute("""
            UPDATE face_watchlist
            SET record_status = 'ACTIVE'
            WHERE record_status IS NULL OR TRIM(record_status) = ''
        """)
        connection.commit()
        print("Face watchlist database initialized.")
    finally:
        connection.close()




def save_face_embedding(
    person_code,
    display_name,
    embedding,
    record_status="ACTIVE"
):
    """Save a demo face record without overwriting existing records."""

    record_status = str(record_status).strip().upper()

    if record_status not in ("ACTIVE", "INACTIVE"):
        raise ValueError("Invalid record status.")

    initialize_face_database()
    connection = get_connection()

    try:
        cursor = connection.cursor()

        try:
            cursor.execute("""
                INSERT INTO face_watchlist (
                    person_code,
                    display_name,
                    embedding,
                    record_type,
                    created_at,
                    record_status
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                person_code,
                display_name,
                sqlite3.Binary(embedding.tobytes()),
                "DEMO_WATCHLIST",
                datetime.now().isoformat(),
                record_status
            ))

            connection.commit()
            return cursor.lastrowid

        except sqlite3.IntegrityError as error:
            raise ValueError(
                "This person code already exists. "
                "Existing records will not be overwritten."
            ) from error

    finally:
        connection.close()



def add_face_embedding(person_code, display_name, embedding):
    """Strict admin enrollment; raises ValueError for a duplicate person_code."""
    initialize_face_database()
    connection = get_connection()
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("""
                INSERT INTO face_watchlist (
                    person_code, display_name, embedding, record_type,
                    created_at, record_status
                ) VALUES (?, ?, ?, ?, ?, 'ACTIVE')
            """, (
                person_code, display_name,
                sqlite3.Binary(embedding.tobytes()),
                "ADMIN_ENROLLMENT", datetime.now().isoformat()
            ))
            connection.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError as error:
            raise ValueError(
                "This person code already exists in the face watchlist."
            ) from error
    finally:
        connection.close()


def get_all_face_records():
    """Backward-compatible: returns all records as 3-item tuples."""
    initialize_face_database()
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT person_code, display_name, embedding
            FROM face_watchlist ORDER BY id
        """)
        return [
            (row["person_code"], row["display_name"], row["embedding"])
            for row in cursor.fetchall()
        ]
    finally:
        connection.close()


def get_active_face_records():
    """Returns only ACTIVE records, using the existing matcher tuple format."""
    initialize_face_database()
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT person_code, display_name, embedding
            FROM face_watchlist
            WHERE record_status = 'ACTIVE'
            ORDER BY id
        """)
        return [
            (row["person_code"], row["display_name"], row["embedding"])
            for row in cursor.fetchall()
        ]
    finally:
        connection.close()


def get_face_records_for_admin():
    """Returns all records and statuses for the Admin Dashboard."""
    initialize_face_database()
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT id, person_code, display_name, record_type,
                   created_at, record_status
            FROM face_watchlist ORDER BY id
        """)
        return [dict(row) for row in cursor.fetchall()]
    finally:
        connection.close()


def update_face_record_status(person_code, new_status):
    """Set a face record to ACTIVE or INACTIVE."""
    new_status = str(new_status).upper().strip()
    if new_status not in ("ACTIVE", "INACTIVE"):
        raise ValueError("Status must be ACTIVE or INACTIVE.")
    initialize_face_database()
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute("""
            UPDATE face_watchlist SET record_status = ?
            WHERE person_code = ?
        """, (new_status, person_code))
        connection.commit()
        return cursor.rowcount > 0
    finally:
        connection.close()


def delete_face_record(person_code):
    """Permanently delete a face record and its embedding."""
    initialize_face_database()
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            "DELETE FROM face_watchlist WHERE person_code = ?",
            (person_code,)
        )
        connection.commit()
        return cursor.rowcount > 0
    finally:
        connection.close()


def get_face_record_by_code(person_code):
    initialize_face_database()
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT id, person_code, display_name, record_type,
                   created_at, record_status
            FROM face_watchlist WHERE person_code = ?
        """, (person_code,))
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        connection.close()
