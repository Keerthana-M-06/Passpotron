import os
import sqlite3

from watchlist.database import initialize_database


PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATABASE_PATH = os.path.join(
    PROJECT_DIR,
    "database",
    "watchlist.db"
)


def add_passport_to_watchlist(
    passport_number,
    full_name,
    date_of_birth,
    reason
):
    """
    Strictly inserts a new passport watchlist record.
    Existing records are never overwritten.

    Returns:
        ID of the newly inserted record.
    """

    initialize_database()

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO watchlist (
                passport_number,
                full_name,
                date_of_birth,
                reason,
                record_status
            )
            VALUES (?, ?, ?, ?, 'ACTIVE')
        """, (
            passport_number,
            full_name,
            date_of_birth,
            reason
        ))

        connection.commit()

        return cursor.lastrowid

    except sqlite3.IntegrityError:
        connection.rollback()

        raise ValueError(
            "This passport number already exists in the watchlist."
        )

    finally:
        connection.close()


def remove_passport_from_watchlist(record_id):
    """
    Removes only the exact passport record inserted
    by the current enrollment operation.
    """

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        cursor = connection.cursor()

        cursor.execute("""
            DELETE FROM watchlist
            WHERE id = ?
        """, (record_id,))

        connection.commit()

    finally:
        connection.close()