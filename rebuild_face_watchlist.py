
import os
import sys
import sqlite3
import shutil
from datetime import datetime

import cv2
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

FACE_RECOGNITION_DIR = os.path.join(
    PROJECT_DIR, "face_recognition"
)

sys.path.insert(0, FACE_RECOGNITION_DIR)

from face_matching import generate_face_embedding

from passport_verification.passport_face import (
    detect_passport_face
)

from watchlist.face_database import (
    initialize_face_database,
    DATABASE_PATH
)


# Only these two people belong in the final demo watchlist.
ENROLLMENT_RECORDS = [
    {
        "code": "TEST_SUBJECT_01",
        "name": "M KEERTHANA",
        "image": os.path.join(
            PROJECT_DIR,
            "watchlist_faces",
            "TEST_SUBJECT_01.jpg"
        )
    },
    {
        "code": "TEST_SUBJECT_02",
        "name": "JASTI YASHAS CHANDRIKA",
        "image": os.path.join(
            PROJECT_DIR,
            "watchlist_faces",
            "TEST_SUBJECT_02.jpg"
        )
    }
]


def generate_enrollment_embeddings():

    prepared_records = []

    for person in ENROLLMENT_RECORDS:

        print("\nProcessing:", person["code"])

        image_path = person["image"]

        if not os.path.isfile(image_path):
            raise FileNotFoundError(
                "Image not found: " + image_path
            )

        result = detect_passport_face(image_path)

        if not result["success"]:
            raise ValueError(
                person["code"] + ": " + result["message"]
            )

        if result["face_count"] != 1:
            raise ValueError(
                person["code"] +
                ": Exactly one face is required."
            )

        face_bgr = result["face_image"]

        if face_bgr is None or face_bgr.size == 0:
            raise ValueError(
                "Empty face crop for " + person["code"]
            )

        # Save a copy of the extracted face for inspection.
        crop_directory = os.path.join(
            PROJECT_DIR,
            "database",
            "enrollment_face_crops"
        )

        os.makedirs(crop_directory, exist_ok=True)

        crop_path = os.path.join(
            crop_directory,
            person["code"] + ".jpg"
        )

        if not cv2.imwrite(crop_path, face_bgr):
            raise ValueError(
                "Could not save face crop: " + crop_path
            )

        # FaceNet expects RGB input.
        face_rgb = cv2.cvtColor(
            face_bgr,
            cv2.COLOR_BGR2RGB
        )

        embedding = generate_face_embedding(face_rgb)

        embedding = np.asarray(
            embedding,
            dtype=np.float32
        )

        if embedding.shape != (512,):
            raise ValueError(
                "Unexpected embedding shape for " +
                person["code"] +
                ": " + str(embedding.shape)
            )

        if not np.all(np.isfinite(embedding)):
            raise ValueError(
                "Invalid embedding values for " +
                person["code"]
            )

        prepared_records.append({
            "code": person["code"],
            "name": person["name"],
            "embedding": embedding
        })

        print("Face extracted successfully.")
        print("Embedding generated:", embedding.shape)
        print("Crop saved:", crop_path)

    return prepared_records


def backup_database():

    if not os.path.isfile(DATABASE_PATH):
        raise FileNotFoundError(
            "Existing face-watchlist database not found."
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup_path = DATABASE_PATH + "." + timestamp + ".bak"

    shutil.copy2(
        DATABASE_PATH,
        backup_path
    )

    print("\nDatabase backup created:")
    print(backup_path)


def replace_watchlist(prepared_records):

    # Do not modify the database until both embeddings
    # have been generated and validated successfully.
    backup_database()

    connection = sqlite3.connect(DATABASE_PATH)

    try:

        with connection:

            # The final demo watchlist contains exactly two records.
            connection.execute(
                "DELETE FROM face_watchlist"
            )

            for person in prepared_records:

                connection.execute("""
                    INSERT INTO face_watchlist (
                        person_code,
                        display_name,
                        embedding,
                        record_type,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    person["code"],
                    person["name"],
                    sqlite3.Binary(
                        person["embedding"].tobytes()
                    ),
                    "DEMO_WATCHLIST",
                    datetime.now().isoformat()
                ))

        print("\nFace watchlist updated successfully.")

    finally:
        connection.close()


def main():

    initialize_face_database()

    # Generate both embeddings before touching existing records.
    prepared_records = generate_enrollment_embeddings()

    if len(prepared_records) != 2:
        raise ValueError(
            "Both enrollment records must be prepared."
        )

    replace_watchlist(prepared_records)

    # Verify the saved records.
    connection = sqlite3.connect(DATABASE_PATH)

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT person_code, display_name
            FROM face_watchlist
            ORDER BY person_code
        """)

        print("\nFinal face-watchlist records:")

        for record in cursor.fetchall():
            print(record)

    finally:
        connection.close()


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print("\nENROLLMENT FAILED:", error)
        print("Existing database records were not replaced")
        print("if face extraction or embedding generation failed.")
        sys.exit(1)
