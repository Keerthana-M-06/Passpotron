
import cv2
import numpy as np
from keras_facenet import FaceNet


# Load the pretrained FaceNet model only once
embedder = FaceNet()


def generate_face_embedding(face_image):
    """
    Generate a FaceNet embedding from an RGB face image.

    Input:
        face_image: RGB face image as a NumPy array.

    Output:
        512-dimensional face embedding.
    """

    if face_image is None:
        raise ValueError("Face image is empty.")

    if not isinstance(face_image, np.ndarray):
        raise TypeError("Face image must be a NumPy array.")

    if face_image.ndim != 3 or face_image.shape[2] != 3:
        raise ValueError("Expected an RGB image with 3 channels.")

    # Resize face to FaceNet's expected input size
    face_image = cv2.resize(
        face_image,
        (160, 160),
        interpolation=cv2.INTER_AREA
    )

    # FaceNet wrapper accepts a list of pre-cropped RGB faces
    embeddings = embedder.embeddings([face_image])

    embedding = np.asarray(embeddings[0], dtype=np.float32)

    if not np.all(np.isfinite(embedding)):
        raise ValueError("FaceNet generated an invalid embedding.")

    return embedding


def calculate_cosine_similarity(embedding1, embedding2):
    """
    Calculate cosine similarity between two face embeddings.
    """

    embedding1 = np.asarray(embedding1, dtype=np.float32)
    embedding2 = np.asarray(embedding2, dtype=np.float32)

    if embedding1.shape != embedding2.shape:
        raise ValueError("Face embeddings have different dimensions.")

    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)

    if norm1 == 0 or norm2 == 0:
        raise ValueError("Cannot compare zero-valued embeddings.")

    similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)

    return float(similarity)


def compare_faces(passport_face, live_face):
    """
    Generate embeddings and compare passport and live faces.

    Both input images must be RGB face crops.
    """

    passport_embedding = generate_face_embedding(passport_face)
    live_embedding = generate_face_embedding(live_face)

    similarity = calculate_cosine_similarity(
        passport_embedding,
        live_embedding
    )

    return {
        "success": True,
        "passport_embedding": passport_embedding,
        "live_embedding": live_embedding,
        "similarity": similarity
    }
