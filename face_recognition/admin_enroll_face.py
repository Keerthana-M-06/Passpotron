
import os
import sys
import argparse
import cv2


PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


from face_recognition.face_matching import generate_face_embedding

from watchlist.face_database import (
    initialize_face_database,
    add_face_embedding
)


def enroll_admin_face(person_code, display_name, image_path):

    if not os.path.isfile(image_path):
        raise FileNotFoundError("Face image was not found.")

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Could not read the face image.")

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    initialize_face_database()

    embedding = generate_face_embedding(image_rgb)

    if embedding is None:
        raise RuntimeError("FaceNet could not generate an embedding.")

    add_face_embedding(
        person_code=person_code,
        display_name=display_name,
        embedding=embedding
    )

    print("ENROLLMENT_SUCCESS")
    print("PERSON_CODE:" + person_code)
    print("DISPLAY_NAME:" + display_name)
    print("EMBEDDING_SIZE:" + str(len(embedding)))


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Admin face-watchlist enrollment"
    )

    parser.add_argument("--code", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--image", required=True)

    args = parser.parse_args()

    try:

        enroll_admin_face(
            person_code=args.code,
            display_name=args.name,
            image_path=args.image
        )

    except Exception as error:

        print("ENROLLMENT_FAILED")
        print(str(error))
        sys.exit(1)
