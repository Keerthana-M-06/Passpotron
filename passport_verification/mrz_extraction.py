
import re




def extract_mrz_lines(ocr_text):
    """
    Identify MRZ-like lines from OCR output.
    Supports the project's shorter demo passport.
    """

    lines = ocr_text.upper().splitlines()

    first_line = None
    second_line = None

    for line in lines:
        cleaned = re.sub(r"[^A-Z0-9<]", "", line)

        # Identify the first passport/name line
        if cleaned.startswith("P") and "<" in cleaned:
            first_line = cleaned

        # Identify the second data line
        elif (
            len(cleaned) >= 25
            and "<" in cleaned
            and any(char.isdigit() for char in cleaned)
        ):
            second_line = cleaned

    if first_line and second_line:
        return [first_line, second_line]

    return []




def calculate_check_digit(data):
    """
    Calculate an ICAO MRZ check digit.
    """

    weights = [7, 3, 1]
    total = 0

    for i, char in enumerate(data):
        if char.isdigit():
            value = int(char)
        elif "A" <= char <= "Z":
            value = ord(char) - ord("A") + 10
        else:
            value = 0

        total += value * weights[i % 3]

    return str(total % 10)



def parse_demo_mrz(mrz_lines, ocr_lines=None):
    """
    Extract passport details from the project's
    non-standard Indian demo MRZ.

    Uses visual OCR labels to obtain surname and given names
    when the MRZ separator is missing.
    """

    if len(mrz_lines) != 2:
        return {
            "success": False,
            "error": "Two MRZ-like lines required"
        }

    line1, line2 = mrz_lines

    if not line1.startswith("P"):
        return {
            "success": False,
            "error": "Passport line not recognized"
        }

    # --------------------------------
    # 1. Extract name from MRZ
    # --------------------------------

    name_part = line1[5:]

    name_parts = name_part.split("<<", 1)

    surname = name_parts[0].replace("<", " ").strip()

    given_names = ""

    if len(name_parts) > 1:
        given_names = name_parts[1].replace("<", " ").strip()

    # --------------------------------
    # 2. Improve name using visual OCR
    # --------------------------------

    if ocr_lines:

        lines = [item["text"].strip() for item in ocr_lines]

        for i, line in enumerate(lines):

            label = re.sub(
                r"[^A-Z]",
                "",
                line.upper()
            )

            # Extract surname
            if "SURNAME" in label:

                for j in range(i + 1, min(i + 4, len(lines))):
                    value = lines[j].strip()

                    if value and re.fullmatch(r"[A-Za-z]+", value):
                        surname = value
                        break

            # Extract given names
            if "GIVENNAMES" in label:

                for j in range(i + 1, min(i + 4, len(lines))):
                    value = lines[j].strip()

                    if value and re.fullmatch(r"[A-Za-z ]+", value):
                        given_names = value
                        break

    # Clean name fields
    surname = " ".join(surname.split())
    given_names = " ".join(given_names.split())

    # Combine surname and given names
    name = f"{surname} {given_names}".strip()

    # --------------------------------
    # 3. Extract remaining MRZ fields
    # --------------------------------

    passport_number = line2[:9].replace("<", "")

    nationality = line2[10:13] if len(line2) >= 13 else ""

    dob = line2[13:19] if len(line2) >= 19 else ""

    sex = line2[20] if len(line2) >= 21 else ""

    expiry = line2[21:27] if len(line2) >= 27 else ""

    return {
        "success": True,
        "format": "NON_STANDARD_DEMO",
        "surname": surname,
        "given_names": given_names,
        "name": name,
        "passport_number": passport_number,
        "nationality": nationality,
        "date_of_birth": dob,
        "sex": sex,
        "expiry_date": expiry,
        "officially_validated": False
    }





def validate_check_digits(mrz_lines):
    """
    Validate the standard TD3 MRZ check digits.
    """

    if len(mrz_lines) != 2:
        return {
            "valid": False,
            "error": "Two MRZ lines are required."
        }

    line1, line2 = mrz_lines

    if len(line1) != 44 or len(line2) != 44:
        return {
            "valid": False,
            "error": "Both MRZ lines must contain 44 characters."
        }

    checks = {
        "passport_number": (
            line2[9],
            calculate_check_digit(line2[0:9])
        ),
        "date_of_birth": (
            line2[19],
            calculate_check_digit(line2[13:19])
        ),
        "expiry_date": (
            line2[27],
            calculate_check_digit(line2[21:27])
        ),
        "optional_data": (
            line2[42],
            calculate_check_digit(line2[28:42])
        ),
        "composite": (
            line2[43],
            calculate_check_digit(
                line2[0:10] +
                line2[13:20] +
                line2[21:43]
            )
        )
    }

    results = {}

    for field, (actual, expected) in checks.items():
        results[field] = {
            "actual": actual,
            "expected": expected,
            "valid": actual == expected
        }

    return {
        "valid": all(item["valid"] for item in results.values()),
        "checks": results
    }


def validate_mrz(ocr_text):
    """
    Complete MRZ extraction and validation pipeline.
    """

    mrz_lines = extract_mrz_lines(ocr_text)

    if not mrz_lines:
        return {
            "success": False,
            "valid": False,
            "error": (
                "Could not identify two complete 44-character "
                "TD3 MRZ lines from OCR output."
            )
        }

    parsed_data = parse_mrz(mrz_lines)

    if not parsed_data["valid_format"]:
        return {
            "success": False,
            "valid": False,
            "error": parsed_data["error"]
        }

    digit_results = validate_check_digits(mrz_lines)

    return {
        "success": True,
        "valid": digit_results["valid"],
        "mrz_lines": mrz_lines,
        "passport_data": parsed_data,
        "check_digits": digit_results
    }
