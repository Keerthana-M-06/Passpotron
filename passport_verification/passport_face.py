
import cv2
from pathlib import Path


# Load OpenCV's pre-trained Haar Cascade face detector
CASCADE_PATH = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(CASCADE_PATH)


def detect_passport_face(image_path):
    """
    Detect and extract the face photograph from a passport image.

    Returns:
        success: whether exactly one face was detected
        face_count: number of detected faces
        face_image: cropped face image, if exactly one was detected
        message: result description
    """

    image_path = Path(image_path)

    # Check whether the image exists
    if not image_path.exists():
        return {
            "success": False,
            "face_count": 0,
            "face_image": None,
            "message": "Passport image not found."
        }

    # Read the passport image
    image = cv2.imread(str(image_path))

    if image is None:
        return {
            "success": False,
            "face_count": 0,
            "face_image": None,
            "message": "Could not read the passport image."
        }

    # Convert image to grayscale for face detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    face_count = len(faces)

    # We expect exactly one passport photograph face
    if face_count == 0:
        return {
            "success": False,
            "face_count": 0,
            "face_image": None,
            "message": "No face detected in the passport image."
        }

    if face_count > 1:
        return {
            "success": False,
            "face_count": face_count,
            "face_image": None,
            "message": "Multiple faces detected. Manual review required."
        }

    # Get the face coordinates
    x, y, w, h = faces[0]

    # Add padding around the detected face
    padding_x = int(w * 0.20)
    padding_y = int(h * 0.20)

    x1 = max(0, x - padding_x)
    y1 = max(0, y - padding_y)
    x2 = min(image.shape[1], x + w + padding_x)
    y2 = min(image.shape[0], y + h + padding_y)

    # Extract the face from the original colour image
    face_image = image[y1:y2, x1:x2]

    return {
        "success": True,
        "face_count": 1,
        "face_image": face_image,
        "message": "Passport face detected successfully."
    }
