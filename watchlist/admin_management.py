
import os
import sqlite3
import hashlib
import json
from datetime import datetime


PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATABASE_DIR = os.path.join(PROJECT_DIR, "database")

PASSPORT_DATABASE = os.path.join(
    DATABASE_DIR, "watchlist.db"
)

FACE_DATABASE = os.path.join(
    DATABASE_DIR, "face_watchlist.db"
)


def get_connection():
    os.makedirs(DATABASE_DIR, exist_ok=True)

    connection = sqlite3.connect(PASSPORT_DATABASE)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    connection.execute(
        "ATTACH DATABASE ? AS face_db",
        (FACE_DATABASE,)
    )

    return connection


def initialize_management_database():
    from watchlist.database import initialize_database
    from watchlist.face_database import initialize_face_database

    initialize_database()
    initialize_face_database()

    connection = get_connection()

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS watchlist_admin_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT NOT NULL,
                record_type TEXT NOT NULL,
                record_identifier TEXT NOT NULL,
                details TEXT,
                performed_by TEXT DEFAULT 'ADMIN',
                performed_at TEXT NOT NULL
            )
        """)

        connection.commit()

    finally:
        connection.close()


def _audit(
    connection,
    action,
    record_type,
    identifier,
    details=None
):
    connection.execute("""
        INSERT INTO watchlist_admin_audit (
            action,
            record_type,
            record_identifier,
            details,
            performed_by,
            performed_at
        )
        VALUES (?, ?, ?, ?, 'ADMIN', ?)
    """, (
        action,
        record_type,
        str(identifier),
        json.dumps(details or {}, default=str),
        datetime.now().astimezone().isoformat(timespec="seconds")
    ))


def _person_code(passport_number):
    normalized = str(passport_number).strip().upper()

    digest = hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()[:12].upper()

    return "ADM_" + digest


def _find_linked_passport(connection, person_code):
    """
    Find the passport record associated with an admin-enrolled
    face record using the existing ADM_ + SHA256 convention.
    """

    cursor = connection.execute("""
        SELECT id, passport_number, full_name, date_of_birth,
               reason, record_status
        FROM watchlist
    """)

    for row in cursor.fetchall():
        if _person_code(row["passport_number"]) == person_code:
            return row

    return None


def get_passport_records_for_admin():
    initialize_management_database()

    connection = get_connection()

    try:
        cursor = connection.execute("""
            SELECT id, passport_number, full_name,
                   date_of_birth, reason, record_status
            FROM watchlist
            ORDER BY id DESC
        """)

        return [dict(row) for row in cursor.fetchall()]

    finally:
        connection.close()


def get_face_records_for_admin():
    initialize_management_database()

    connection = get_connection()

    try:
        cursor = connection.execute("""
            SELECT id, person_code, display_name,
                   record_type, created_at, record_status
            FROM face_db.face_watchlist
            ORDER BY id DESC
        """)

        return [dict(row) for row in cursor.fetchall()]

    finally:
        connection.close()


def get_passport_record_details(record_id):
    initialize_management_database()

    connection = get_connection()

    try:
        cursor = connection.execute("""
            SELECT id, passport_number, full_name,
                   date_of_birth, reason, record_status
            FROM watchlist
            WHERE id = ?
        """, (int(record_id),))

        row = cursor.fetchone()
        return dict(row) if row else None

    finally:
        connection.close()


def get_face_record_details(person_code):
    initialize_management_database()

    connection = get_connection()

    try:
        cursor = connection.execute("""
            SELECT id, person_code, display_name,
                   record_type, created_at, record_status
            FROM face_db.face_watchlist
            WHERE person_code = ?
        """, (person_code,))

        row = cursor.fetchone()
        return dict(row) if row else None

    finally:
        connection.close()



def update_passport_status(record_id, new_status):
    new_status = str(new_status).strip().upper()

    if new_status not in ("ACTIVE", "INACTIVE"):
        raise ValueError("Invalid passport record status.")

    initialize_management_database()
    connection = get_connection()

    try:
        connection.execute("BEGIN IMMEDIATE")

        cursor = connection.execute("""
            SELECT id, passport_number, full_name, record_status
            FROM watchlist
            WHERE id = ?
        """, (int(record_id),))

        record = cursor.fetchone()

        if record is None:
            raise ValueError("Passport record was not found.")

        person_code = _person_code(record["passport_number"])

        connection.execute("""
            UPDATE watchlist
            SET record_status = ?
            WHERE id = ?
        """, (new_status, int(record_id)))

        # Synchronize any face record with the matching ADM_ code.
        face_cursor = connection.execute("""
            UPDATE face_db.face_watchlist
            SET record_status = ?
            WHERE person_code = ?
        """, (new_status, person_code))

        linked_face_updated = face_cursor.rowcount > 0

        _audit(
            connection,
            "PASSPORT_" + new_status,
            "PASSPORT",
            record["passport_number"],
            {
                "record_id": int(record_id),
                "full_name": record["full_name"],
                "linked_face_updated": linked_face_updated
            }
        )

        connection.commit()
        return True

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()




def delete_passport_record(record_id):
    initialize_management_database()
    connection = get_connection()

    try:
        connection.execute("BEGIN IMMEDIATE")

        cursor = connection.execute("""
            SELECT id, passport_number, full_name,
                   date_of_birth, reason
            FROM watchlist
            WHERE id = ?
        """, (int(record_id),))

        record = cursor.fetchone()

        if record is None:
            raise ValueError("Passport record was not found.")

        person_code = _person_code(record["passport_number"])

        # Delete the corresponding face record regardless of record_type.
        face_cursor = connection.execute("""
            DELETE FROM face_db.face_watchlist
            WHERE person_code = ?
        """, (person_code,))

        linked_face_deleted = face_cursor.rowcount > 0

        connection.execute("""
            DELETE FROM watchlist_face_embeddings
            WHERE watchlist_id = ?
        """, (int(record_id),))

        _audit(
            connection,
            "PASSPORT_DELETED",
            "PASSPORT",
            record["passport_number"],
            {
                "record_id": int(record_id),
                "full_name": record["full_name"],
                "date_of_birth": record["date_of_birth"],
                "reason": record["reason"],
                "linked_face_deleted": linked_face_deleted
            }
        )

        connection.execute("""
            DELETE FROM watchlist
            WHERE id = ?
        """, (int(record_id),))

        connection.commit()
        return True

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()



def update_face_status(person_code, new_status):
    new_status = str(new_status).strip().upper()

    if new_status not in ("ACTIVE", "INACTIVE"):
        raise ValueError("Invalid face record status.")

    initialize_management_database()
    connection = get_connection()

    try:
        connection.execute("BEGIN IMMEDIATE")

        cursor = connection.execute("""
            SELECT id, person_code, display_name,
                   record_type, record_status
            FROM face_db.face_watchlist
            WHERE person_code = ?
        """, (person_code,))

        face_record = cursor.fetchone()

        if face_record is None:
            raise ValueError("Face record was not found.")

        connection.execute("""
            UPDATE face_db.face_watchlist
            SET record_status = ?
            WHERE person_code = ?
        """, (new_status, person_code))

        # Find and update the linked passport, regardless of record_type.
        passport = _find_linked_passport(connection, person_code)

        linked_passport_updated = False

        if passport:
            connection.execute("""
                UPDATE watchlist
                SET record_status = ?
                WHERE id = ?
            """, (new_status, passport["id"]))

            linked_passport_updated = True

        _audit(
            connection,
            "FACE_" + new_status,
            "FACE",
            person_code,
            {
                "display_name": face_record["display_name"],
                "record_type": face_record["record_type"],
                "linked_passport_updated": linked_passport_updated
            }
        )

        connection.commit()
        return True

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()




def delete_face_record(person_code):
    initialize_management_database()
    connection = get_connection()

    try:
        connection.execute("BEGIN IMMEDIATE")

        cursor = connection.execute("""
            SELECT id, person_code, display_name,
                   record_type, record_status
            FROM face_db.face_watchlist
            WHERE person_code = ?
        """, (person_code,))

        face_record = cursor.fetchone()

        if face_record is None:
            raise ValueError("Face record was not found.")

        # Find the linked passport regardless of record_type.
        passport = _find_linked_passport(connection, person_code)

        linked_passport_deleted = False

        if passport:
            connection.execute("""
                DELETE FROM watchlist_face_embeddings
                WHERE watchlist_id = ?
            """, (passport["id"],))

            connection.execute("""
                DELETE FROM watchlist
                WHERE id = ?
            """, (passport["id"],))

            linked_passport_deleted = True

        _audit(
            connection,
            "FACE_DELETED",
            "FACE",
            person_code,
            {
                "display_name": face_record["display_name"],
                "record_type": face_record["record_type"],
                "linked_passport_deleted": linked_passport_deleted
            }
        )

        connection.execute("""
            DELETE FROM face_db.face_watchlist
            WHERE person_code = ?
        """, (person_code,))

        connection.commit()
        return True

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()



def get_admin_audit_history(limit=300):
    initialize_management_database()
    connection = get_connection()

    try:
        cursor = connection.execute("""
            SELECT id, action, record_type, record_identifier,
                   details, performed_by, performed_at
            FROM watchlist_admin_audit
            ORDER BY id DESC
            LIMIT ?
        """, (int(limit),))

        return [dict(row) for row in cursor.fetchall()]

    finally:
        connection.close()
