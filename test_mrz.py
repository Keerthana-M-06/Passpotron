
from passport_verification.passport_ocr import extract_passport_text
from passport_verification.mrz_extraction import (
    extract_mrz_lines,
    parse_demo_mrz
)

image_path = input("Enter passport image path: ").strip().strip('"')

try:
    ocr_result = extract_passport_text(image_path)

    mrz_lines = extract_mrz_lines(ocr_result["full_text"])

    print("\n========== MRZ EXTRACTION ==========")

    if not mrz_lines:
        print("Could not identify two MRZ-like lines.")
    else:
        print("\nDetected MRZ lines:")
        for line in mrz_lines:
            print(line)

        result = parse_demo_mrz(
        mrz_lines,
        ocr_result["text_lines"]
        )

        print("\nExtracted details:")
        for key, value in result.items():
            print(f"{key}: {value}")

except Exception as e:
    print("Error:", e)
