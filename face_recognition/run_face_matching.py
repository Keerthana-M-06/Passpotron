
import sys
import os
import cv2

from face_matching import compare_faces


def main():

    if len(sys.argv) != 3:
        print("ERROR: Expected passport and live face image paths.")
        sys.exit(1)

    passport_path = sys.argv[1]
    live_path = sys.argv[2]

    try:
        # Check that both image files exist.
        if not os.path.isfile(passport_path):
            raise FileNotFoundError("Passport face image not found.")

        if not os.path.isfile(live_path):
            raise FileNotFoundError("Live face image not found.")

        # Read both images in OpenCV BGR format.
        passport_bgr = cv2.imread(passport_path)
        live_bgr = cv2.imread(live_path)

        if passport_bgr is None:
            raise ValueError("Could not read passport face image.")

        if live_bgr is None:
            raise ValueError("Could not read live face image.")

        # Convert BGR images to RGB for FaceNet.
        passport_rgb = cv2.cvtColor(
            passport_bgr,
            cv2.COLOR_BGR2RGB
        )

        live_rgb = cv2.cvtColor(
            live_bgr,
            cv2.COLOR_BGR2RGB
        )

        # Compare the two faces using the existing FaceNet module.
        result = compare_faces(
            passport_rgb,
            live_rgb
        )

        print(
            "FACE_SIMILARITY:{:.6f}".format(
                result["similarity"]
            ),
            flush=True
        )

    except Exception as error:
        print("ERROR:", str(error), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
