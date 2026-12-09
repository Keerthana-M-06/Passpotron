
import cv2
from passport_verification.passport_face import detect_passport_face

image_path = r"C:\bmsce_5th_sem\Passpotron\watchlist_faces\TEST_SUBJECT_01.jpg"
output_path = "database/TEST_SUBJECT_01_face.jpg"

result = detect_passport_face(image_path)

if not result["success"]:
    print("Face extraction failed:", result["message"])
    raise SystemExit(1)

if result["face_count"] != 1:
    print("Expected exactly one face.")
    raise SystemExit(1)

face_image = result["face_image"]

cv2.imwrite(output_path, face_image)

print("Face extracted successfully.")
print("Saved to:", output_path)
print("Crop dimensions:", face_image.shape)
