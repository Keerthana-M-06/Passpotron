
import os
import sqlite3
import hashlib

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

FACE_DB = os.path.join(
    PROJECT_DIR, "database", "face_watchlist.db"
)

PASSPORT_DB = os.path.join(
    PROJECT_DIR, "database", "watchlist.db"
)


def generate_person_code(passport_number):
    normalized = str(passport_number).strip().upper()
    digest = hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()[:12].upper()

    return "ADM_" + digest


mappings = [
    {
        "old_code": "TEST_SUBJECT_01",
        "passport_number": "X1231234",
        "name": "M KEERTHANA"
    },
    {
        "old_code": "TEST_SUBJECT_02",
        "passport_number": "X1234567",
        "name": "JASTI YASHAS CHANDRIKA"
    }
]

connection = sqlite3.connect(FACE_DB)

try:
    connection.execute("ATTACH DATABASE ? AS passport_db", (PASSPORT_DB,))
    connection.execute("BEGIN IMMEDIATE")

    # Validate all mappings before modifying anything.
    validated = []

    for item in mappings:
        passport = connection.execute("""
            SELECT id, passport_number, full_name, record_status
            FROM passport_db.watchlist
            WHERE UPPER(TRIM(passport_number)) = ?
        """, (item["passport_number"].upper(),)).fetchone()

        if passport is None:
            raise ValueError(
                f"Passport not found: {item['passport_number']}"
            )

        face = connection.execute("""
            SELECT id, person_code, display_name,
                   record_type, record_status
            FROM face_watchlist
            WHERE person_code = ?
        """, (item["old_code"],)).fetchone()

        if face is None:
            raise ValueError(
                f"Demo face record not found: {item['old_code']}"
            )

        if face[2].strip().upper() != item["name"].upper():
            raise ValueError(
                f"Name mismatch for {item['old_code']}"
            )

        if passport[2].strip().upper() != item["name"].upper():
            raise ValueError(
                f"Passport name mismatch for {item['old_code']}"
            )

        new_code = generate_person_code(item["passport_number"])

        existing = connection.execute("""
            SELECT person_code
            FROM face_watchlist
            WHERE person_code = ?
        """, (new_code,)).fetchone()

        if existing:
            raise ValueError(
                f"Target person code already exists: {new_code}"
            )

        if face[4] != passport[3]:
            raise ValueError(
                f"Status mismatch for {item['old_code']}: "
                f"face={face[5]}, passport={passport[3]}. "
                "Resolve this before migration."
            )

        validated.append((item["old_code"], new_code))

    # Update both codes only after all validations pass.
    for old_code, new_code in validated:
        connection.execute("""
            UPDATE face_watchlist
            SET person_code = ?
            WHERE person_code = ?
        """, (new_code, old_code))

        print(f"Migrated: {old_code} -> {new_code}")

    connection.commit()
    print("\nMIGRATION_SUCCESS")

except Exception as error:
    connection.rollback()
    print("MIGRATION_FAILED:", error)
    raise

finally:
    connection.close()
