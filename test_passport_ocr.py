
from passport_verification.passport_ocr import extract_passport_text

image_path = input("Enter the full path of your passport image: ").strip().strip('"')

try:
    result = extract_passport_text(image_path)

    print("\n========== PASSPORT OCR RESULT ==========")

    if result["success"]:
        print("\nExtracted Text:")

        for line in result["text_lines"]:
            print(
                f'{line["text"]} '
                f'(Confidence: {line["confidence"]:.2f})'
            )

        print("\nComplete Text:")
        print(result["full_text"])

    else:
        print("No text could be detected in the image.")

except Exception as e:
    print("OCR Error:", e)
