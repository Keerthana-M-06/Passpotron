
from watchlist.database import (
    initialize_database,
    add_watchlist_record,
    get_all_records
)


def normalize(value):

    if value is None:
        return ""

    return "".join(
        character.upper()
        for character in str(value)
        if character.isalnum()
    )


def seed_demo_records():

    initialize_database()

    # Fictional records for project demonstration only.
    demo_records = [

        (
            "X1231234",
            "M KEERTHANA",
            "2006-03-14",
            "record A"
        ),

        (
            "X1234567",
            "JASTI YASHAS CHANDRIKA",
            "2006-03-14",
            "record B"
        ),

        (
            "ABC123445",
            "RAHUL VERMA",
            "1992-02-15",
            "Fictional demo record C"
        )

    ]

    for record in demo_records:

        add_watchlist_record(*record)

    print("Fictional watchlist records added.")


def check_watchlist(
    passport_number,
    full_name,
    date_of_birth
):

    records = get_all_records()

    passport_number = normalize(passport_number)
    full_name = normalize(full_name)
    date_of_birth = normalize(date_of_birth)

    # First check: exact passport number.
    for record in records:

        stored_passport = normalize(record[0])

        if (
            passport_number
            and passport_number == stored_passport
            and record[4] == "ACTIVE"
        ):

            return {
                "found": True,
                "match_type": "PASSPORT_NUMBER",
                "matched_record": {
                    "passport_number": record[0],
                    "full_name": record[1],
                    "date_of_birth": record[2],
                    "reason": record[3]
                },
                "message": "Passport number matches a watchlist entry."
            }

    # Second check: name and date of birth together.
    for record in records:

        stored_name = normalize(record[1])
        stored_dob = normalize(record[2])

        if (
            full_name
            and date_of_birth
            and full_name == stored_name
            and date_of_birth == stored_dob
            and record[4] == "ACTIVE"
        ):

            return {
                "found": True,
                "match_type": "NAME_AND_DOB",
                "matched_record": {
                    "passport_number": record[0],
                    "full_name": record[1],
                    "date_of_birth": record[2],
                    "reason": record[3]
                },
                "message": "Name and date of birth match a watchlist entry."
            }

    return {
        "found": False,
        "match_type": None,
        "matched_record": None,
        "message": "No matching watchlist entry found."
    }


if __name__ == "__main__":

    seed_demo_records()

    print("\nCurrent demonstration records:")

    for record in get_all_records():
        print(record)
