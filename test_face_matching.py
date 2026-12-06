
import cv2

from passport_verification.passport_face import detect_passport_face
from face_recognition.face_matching import compare_faces


def main():

    passport_path = input(
        "Enter passport image path: "
    ).strip()

    live_path = input(
        "Enter a separate clear single-person face image path: "
    ).strip()

    # ---------------------------------
    # Extract passport face
    # ---------------------------------

    passport_result = detect_passport_face(passport_path)

    if not passport_result["success"]:
        print("Passport face extraction failed.")
        print(passport_result["message"])
        return

    passport_face = cv2.cvtColor(
        passport_result["face_image"],
        cv2.COLOR_BGR2RGB
    )

    # ---------------------------------
    # Extract test live face
    # ---------------------------------

    live_result = detect_passport_face(live_path)

    if not live_result["success"]:
        print("Second image face extraction failed.")
        print(live_result["message"])
        return

    live_face = cv2.cvtColor(
        live_result["face_image"],
        cv2.COLOR_BGR2RGB
    )

    # ---------------------------------
    # FaceNet comparison
    # ---------------------------------

    print("\nGenerating FaceNet embeddings...")

    result = compare_faces(
        passport_face,
        live_face
    )

    print("\n========== FACENET FACE MATCHING ==========")

    print(
        "Passport embedding shape:",
        result["passport_embedding"].shape
    )

    print(
        "Live embedding shape:",
        result["live_embedding"].shape
    )

    print(
        "Cosine similarity:",
        round(result["similarity"], 4)
    )

    print("\nFaceNet comparison completed successfully.")


if __name__ == "__main__":
    main()
