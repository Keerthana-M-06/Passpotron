
import os
import sqlite3
from datetime import datetime

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATABASE_DIR = os.path.join(PROJECT_DIR, "database")

DATABASE_PATH = os.path.join(
    DATABASE_DIR,
    "face_watchlist.db"
)


def get_connection():

    os.makedirs(DATABASE_DIR, exist_ok=True)

    return sqlite3.connect(DATABASE_PATH)


def initialize_face_database():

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
                created_at TEXT
            )
        """)

        connection.commit()

        print("Face watchlist database initialized.")

    finally:
        connection.close()


def save_face_embedding(
    person_code,
    display_name,
    embedding
):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        embedding_bytes = embedding.tobytes()

        cursor.execute("""
            INSERT OR REPLACE INTO face_watchlist (
                person_code,
                display_name,
                embedding,
                record_type,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            person_code,
            display_name,
            sqlite3.Binary(embedding_bytes),
            "DEMO_WATCHLIST",
            datetime.now().isoformat()
        ))

        connection.commit()

    finally:
        connection.close()


def get_all_face_records():

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                person_code,
                display_name,
                embedding
            FROM face_watchlist
        """)

        return cursor.fetchall()

    finally:
        connection.close()

def add_face_embedding(person_code, display_name, embedding):
    """
    Adds a new face-watchlist record without overwriting
    an existing person_code.
    """

    connection = get_connection()

    try:
        cursor = connection.cursor()

        embedding_bytes = embedding.tobytes()

        cursor.execute("""
            INSERT INTO face_watchlist (
                person_code,
                display_name,
                embedding,
                record_type,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            person_code,
            display_name,
            sqlite3.Binary(embedding_bytes),
            "ADMIN_ENROLLMENT",
            datetime.now().isoformat()
        ))

        connection.commit()

    except sqlite3.IntegrityError:
        raise ValueError(
            "This person code already exists in the face watchlist."
        )

    finally:
        connection.close()

