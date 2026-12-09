
import os
import sys
import argparse
import cv2
import numpy as np

# Make the project root available for imports.
PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_DIR)

from face_matching import (
    generate_face_embedding,
    calculate_cosine_similarity
)

from watchlist.face_database import (
    initialize_face_database,
    save_face_embedding,
    get_all_face_records
)


# Preliminary demonstration threshold.
FACE_WATCHLIST_THRESHOLD = 0.60


def load_face_image(image_path):

    if not os.path.isfile(image_path):
        raise FileNotFoundError(
            "Image not found: " + image_path
        )

    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        raise ValueError(
            "Could not read image: " + image_path
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    return image_rgb


def enroll_person(person_code, display_name, image_path):

    initialize_face_database()

    # Load the volunteer's reference face.
    face_image = load_face_image(image_path)

    # Generate the FaceNet embedding.
    embedding = generate_face_embedding(face_image)

    # Save the embedding to SQLite.
    save_face_embedding(
        person_code,
        display_name,
        embedding
    )

    print("ENROLLMENT_SUCCESS")
    print("PERSON_CODE:", person_code)
    print("DISPLAY_NAME:", display_name)
    print("EMBEDDING_SIZE:", embedding.shape)


def check_watchlist(live_image_path):

    initialize_face_database()

    # Load the captured live face.
    live_face = load_face_image(live_image_path)

    # Generate its embedding.
    live_embedding = generate_face_embedding(live_face)

    # Retrieve all enrolled reference embeddings.
    records = get_all_face_records()

    if not records:

        print("WATCHLIST_RESULT:NO_RECORDS")
        return

    best_match = None
    highest_similarity = -1.0

    for record in records:

        person_code = record[0]
        display_name = record[1]
        embedding_bytes = record[2]

        stored_embedding = np.frombuffer(
            embedding_bytes,
            dtype=np.float32
        )

        similarity = calculate_cosine_similarity(
            live_embedding,
            stored_embedding
        )

        print(
            "CHECKED:",
            person_code,
            "{:.4f}".format(similarity)
        )

        if similarity > highest_similarity:

            highest_similarity = similarity

            best_match = {
                "person_code": person_code,
                "display_name": display_name,
                "similarity": similarity
            }

    if highest_similarity >= FACE_WATCHLIST_THRESHOLD:

        print("WATCHLIST_RESULT:POSSIBLE_MATCH")
        print("MATCHED_CODE:", best_match["person_code"])
        print("MATCHED_NAME:", best_match["display_name"])
        print(
            "MATCH_SIMILARITY:{:.6f}".format(
                highest_similarity
            )
        )

    else:

        print("WATCHLIST_RESULT:NO_MATCH")
        print(
            "HIGHEST_SIMILARITY:{:.6f}".format(
                highest_similarity
            )
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    subparsers = parser.add_subparsers(
        dest="operation",
        required=True
    )

    # Enrollment command.
    enroll_parser = subparsers.add_parser("enroll")

    enroll_parser.add_argument("--code", required=True)
    enroll_parser.add_argument("--name", required=True)
    enroll_parser.add_argument("--image", required=True)

    # Watchlist check command.
    check_parser = subparsers.add_parser("check")

    check_parser.add_argument("--image", required=True)

    args = parser.parse_args()

    try:

        if args.operation == "enroll":

            enroll_person(
                args.code,
                args.name,
                args.image
            )

        elif args.operation == "check":

            check_watchlist(args.image)

    except Exception as error:

        print("ERROR:", str(error), flush=True)
        sys.exit(1)
