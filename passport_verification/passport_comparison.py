
import re


def normalize(value):
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())
def normalize_nationality(value):
    value = normalize(value)

    nationality_map = {
        "INDIAN": "IND",
        "IND": "IND"
    }

    return nationality_map.get(value, value)


def find_visual_fields(ocr_lines):
    """
    Extract passport details from the visual section
    using PaddleOCR's detected text lines.
    """

    lines = [line["text"].strip() for line in ocr_lines]

    fields = {}

    def find_label_index(condition):
        for i, line in enumerate(lines):
            cleaned = normalize(line)
            if condition(cleaned):
                return i
        return -1

    def find_next_value(index, validator, limit=5):
        if index == -1:
            return ""

        for i in range(index + 1, min(index + 1 + limit, len(lines))):
            value = lines[i].strip()

            if validator(value):
                return value

        return ""

    # Surname
    idx = find_label_index(lambda x: "SURNAME" in x)
    fields["surname"] = find_next_value(
        idx, lambda x: bool(re.fullmatch(r"[A-Za-z]+", x))
    )

    # Given names
    idx = find_label_index(lambda x: "GIVENNAMES" in x)
    fields["given_names"] = find_next_value(
        idx, lambda x: bool(re.fullmatch(r"[A-Za-z ]+", x))
    )

    # Passport number
    idx = find_label_index(lambda x: "PASSPORTNO" in x)
    fields["passport_number"] = find_next_value(
        idx,
        lambda x: (
            len(normalize(x)) >= 7
            and any(c.isdigit() for c in x)
        )
    )

    # Nationality
    idx = find_label_index(lambda x: "NATIONALITY" in x)
    fields["nationality"] = find_next_value(
        idx, lambda x: normalize(x) in ["INDIAN", "IND"]
    )

    # Date of birth
    idx = find_label_index(lambda x: "DATEOFBIRTH" in x)
    fields["date_of_birth"] = find_next_value(
        idx,
        lambda x: bool(re.fullmatch(r"\d{2}/\d{2}/\d{4}", x))
    )

    # Sex
    idx = find_label_index(lambda x: "SEX" in x)
    fields["sex"] = find_next_value(
        idx, lambda x: normalize(x) in ["M", "F"]
    )

    # Date of expiry: choose the last date after its label
    idx = find_label_index(
        lambda x: "DATE" in x and "EXPIRY" in x
    )

    expiry_dates = []

    if idx != -1:
        for line in lines[idx + 1:idx + 6]:
            if re.fullmatch(r"\d{2}/\d{2}/\d{4}", line):
                expiry_dates.append(line)

    fields["expiry_date"] = (
        expiry_dates[-1] if expiry_dates else ""
    )

    fields["name"] = (
        fields["surname"] + " " + fields["given_names"]
    ).strip()

    return fields


def convert_mrz_date(value):
    """
    Convert YYMMDD into YYYYMMDD for comparison.
    Demo century rule: 00-49 = 2000-2049.
    """

    if len(value) != 6 or not value.isdigit():
        return ""

    year = int(value[:2])
    month = value[2:4]
    day = value[4:6]

    year = 2000 + year if year <= 49 else 1900 + year

    return f"{year:04d}{month}{day}"


def convert_visual_date(value):
    """
    Convert DD/MM/YYYY into YYYYMMDD.
    """

    if not re.fullmatch(r"\d{2}/\d{2}/\d{4}", value):
        return ""

    day, month, year = value.split("/")

    return year + month + day


def compare_passport_data(ocr_lines, mrz_data):

    visual = find_visual_fields(ocr_lines)

    mrz_name = mrz_data.get("name", "")

    # Compare normalized values
    checks = {
        "name": (
            normalize(visual["name"]) ==
            normalize(mrz_name)
        ),

        "passport_number": (
            normalize(visual["passport_number"]) ==
            normalize(mrz_data.get("passport_number", ""))
        ),

        "nationality": (
            normalize_nationality(visual["nationality"]) ==
            normalize_nationality(mrz_data.get("nationality", ""))
        ),

        "date_of_birth": (
            convert_visual_date(visual["date_of_birth"]) ==
            convert_mrz_date(mrz_data.get("date_of_birth", ""))
        ),

        "sex": (
            normalize(visual["sex"]) ==
            normalize(mrz_data.get("sex", ""))
        ),

        "expiry_date": (
            convert_visual_date(visual["expiry_date"]) ==
            convert_mrz_date(mrz_data.get("expiry_date", ""))
        )
    }

    return {
        "visual_data": visual,
        "mrz_data": mrz_data,
        "checks": checks,
        "matched_fields": sum(checks.values()),
        "total_fields": len(checks),
        "all_matched": all(checks.values())
    }
