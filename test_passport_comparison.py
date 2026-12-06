
from passport_verification.passport_ocr import extract_passport_text

from passport_verification.mrz_extraction import (
    extract_mrz_lines,
    parse_demo_mrz
)

from passport_verification.passport_comparison import (
    compare_passport_data
)


image_path = input("Enter passport image path: ").strip().strip('"')

# Step 1: OCR
ocr_result = extract_passport_text(image_path)

if not ocr_result["success"]:
    print("OCR failed.")
    raise SystemExit

# Step 2: MRZ extraction
mrz_lines = extract_mrz_lines(ocr_result["full_text"])

if not mrz_lines:
    print("MRZ extraction failed.")
    raise SystemExit

mrz_result = parse_demo_mrz(
    mrz_lines,
    ocr_result["text_lines"]
)

if not mrz_result["success"]:
    print("MRZ parsing failed.")
    raise SystemExit

# Step 3: Compare visual passport and MRZ
result = compare_passport_data(
    ocr_result["text_lines"],
    mrz_result
)

# Step 4: Display results
print("\n========== VISUAL PASSPORT DATA ==========")

for key, value in result["visual_data"].items():
    print(f"{key}: {value}")

print("\n========== FIELD COMPARISON ==========")

for field, matched in result["checks"].items():
    status = "MATCH" if matched else "MISMATCH"
    print(f"{field}: {status}")

print("\nMatched fields:",
      result["matched_fields"],
      "/",
      result["total_fields"])

print("All fields matched:", result["all_matched"])
