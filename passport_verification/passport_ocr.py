
from paddleocr import PaddleOCR
from pathlib import Path

# Initialize OCR once and reuse it
ocr_engine = PaddleOCR(
    use_angle_cls=True,
    lang="en",
    show_log=False
)


def extract_passport_text(image_path):
    """
    Extract text from a passport image using PaddleOCR.

    Args:
        image_path: Path to a JPG or PNG passport image.

    Returns:
        Dictionary containing extracted text and confidence scores.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Passport image not found: {image_path}"
        )

    if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        raise ValueError(
            "Please provide a JPG, JPEG, or PNG image."
        )

    result = ocr_engine.ocr(str(image_path), cls=True)

    extracted_lines = []
    full_text = []

    if result and result[0]:
        for line in result[0]:
            if line:
                text = line[1][0]
                confidence = float(line[1][1])

                extracted_lines.append({
                    "text": text,
                    "confidence": confidence
                })

                full_text.append(text)

    return {
        "success": len(extracted_lines) > 0,
        "text_lines": extracted_lines,
        "full_text": "\n".join(full_text)
    }
