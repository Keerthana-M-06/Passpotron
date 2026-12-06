
import cv2
from passport_verification.passport_face import detect_passport_face


def main():
    image_path = input("Enter the full path of your passport image: ").strip()

    result = detect_passport_face(image_path)

    print("\n========== PASSPORT FACE DETECTION ==========")
    print("Message:", result["message"])
    print("Number of faces detected:", result["face_count"])

    if result["success"]:
        face_image = result["face_image"]

        print("Face extraction: SUCCESS")

        # Display the extracted face
        cv2.imshow("Extracted Passport Face", face_image)
        print("\nPress any key on the image window to close it.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    else:
        print("Face extraction: NOT SUCCESSFUL")


if __name__ == "__main__":
    main()
