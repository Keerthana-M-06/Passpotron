
import os
import sys
import json
import hmac
import re
import cv2
import hashlib
import tempfile
import subprocess
import streamlit as st


# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Passpotron Admin Dashboard",
    page_icon="🛂",
    layout="wide"
)


# -----------------------------------------
# PROJECT PATH
# -----------------------------------------

PROJECT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


# -----------------------------------------
# ADMIN AUTHENTICATION
# -----------------------------------------

if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False

if "admin_login_error" not in st.session_state:
    st.session_state.admin_login_error = False


def authenticate_admin(password):

    admin_config = st.secrets.get("admin", {})
    configured_password = admin_config.get("password", "")

    if not configured_password:
        return False

    return hmac.compare_digest(
        str(password),
        str(configured_password)
    )


# -----------------------------------------
# PAGE HEADER
# -----------------------------------------

st.title("🛂 Passpotron Admin Dashboard")

st.caption(
    "Passport Verification and Border Security System"
)

st.divider()


# -----------------------------------------
# CHECK PASSWORD CONFIGURATION
# -----------------------------------------

admin_config = st.secrets.get("admin", {})
configured_password = admin_config.get("password", "")

if not configured_password:

    st.error(
        "Admin password is not configured. "
        "Please configure .streamlit/secrets.toml."
    )

    st.stop()


# -----------------------------------------
# LOGIN
# -----------------------------------------

if not st.session_state.admin_authenticated:

    st.subheader("Admin Login")

    st.write(
        "Authenticate to access passenger history, "
        "watchlist alerts and administration features."
    )

    with st.form("admin_login_form"):

        password = st.text_input(
            "Admin Password",
            type="password",
            placeholder="Enter admin password"
        )

        login_button = st.form_submit_button(
            "Login",
            use_container_width=True
        )

        if login_button:

            if authenticate_admin(password):

                st.session_state.admin_authenticated = True
                st.session_state.admin_login_error = False

                st.rerun()

            else:

                st.session_state.admin_login_error = True

    if st.session_state.admin_login_error:
        st.error("Incorrect password. Please try again.")

    st.stop()


# -----------------------------------------
# AUTHENTICATED DASHBOARD
# -----------------------------------------

col1, col2 = st.columns([5, 1])

with col1:
    st.success("Admin authenticated successfully.")

with col2:

    if st.button("Logout", use_container_width=True):

        st.session_state.admin_authenticated = False
        st.session_state.admin_login_error = False

        st.rerun()


# -----------------------------------------
# LOAD SCREENING HISTORY
# -----------------------------------------

try:

    from watchlist.screening_history import (
        initialize_history_database,
        get_dashboard_counts,
        get_screening_history,
        get_watchlist_alerts
    )

    initialize_history_database()

    counts = get_dashboard_counts()
    history = get_screening_history()
    alerts = get_watchlist_alerts()

except Exception as error:

    st.error("Could not load screening history.")
    st.exception(error)

    st.stop()


# -----------------------------------------
# DASHBOARD OVERVIEW
# -----------------------------------------

st.divider()

st.header("Dashboard Overview")

metric1, metric2, metric3 = st.columns(3)

with metric1:

    st.metric(
        "Total Passengers",
        counts["total"]
    )

with metric2:

    st.metric(
        "Verified Passengers",
        counts["verified"]
    )

with metric3:

    st.metric(
        "Watchlist Alerts",
        counts["alerts"]
    )


metric4, metric5 = st.columns(2)

with metric4:

    st.metric(
        "Manual Reviews",
        counts["manual_review"]
    )

with metric5:

    st.metric(
        "Verification Failed",
        counts["failed"]
    )


# -----------------------------------------
# HELPER: FORMAT MRZ DATE OF BIRTH
# -----------------------------------------

def format_mrz_dob(dob):

    """
    Converts MRZ YYMMDD into DD/MM/YYYY.

    Python's two-digit year convention is used:
    00-68 -> 2000-2068
    69-99 -> 1969-1999
    """

    from datetime import datetime

    dob = re.sub(r"[^0-9]", "", str(dob))

    if len(dob) != 6:
        raise ValueError(
            "Invalid MRZ date of birth. Expected YYMMDD."
        )

    try:

        parsed_date = datetime.strptime(
            dob,
            "%y%m%d"
        )

        return parsed_date.strftime("%Y-%m-%d")

    except ValueError:

        raise ValueError(
            "Could not interpret the MRZ date of birth."
        )


# -----------------------------------------
# HELPER: ENROLL FACE USING FACENET
# -----------------------------------------

def enroll_face_with_facenet(
    person_code,
    display_name,
    face_image_path
):

    facenet_python = os.path.join(
        PROJECT_DIR,
        "facenet_venv",
        "Scripts",
        "python.exe"
    )

    enrollment_script = os.path.join(
        PROJECT_DIR,
        "face_recognition",
        "admin_enroll_face.py"
    )

    if not os.path.isfile(facenet_python):

        raise FileNotFoundError(
            "FaceNet Python environment was not found: "
            + facenet_python
        )

    if not os.path.isfile(enrollment_script):

        raise FileNotFoundError(
            "Admin FaceNet enrollment script was not found: "
            + enrollment_script
        )

    command = [
        facenet_python,
        enrollment_script,
        "--code",
        person_code,
        "--name",
        display_name,
        "--image",
        face_image_path
    ]

    result = subprocess.run(
        command,
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        timeout=180
    )

    if result.returncode != 0:

        error_message = (
            result.stderr.strip()
            or result.stdout.strip()
            or "FaceNet enrollment failed."
        )

        raise RuntimeError(error_message)

    if "ENROLLMENT_SUCCESS" not in result.stdout:

        raise RuntimeError(
            "FaceNet did not confirm successful enrollment. "
            + result.stdout
        )

    return result.stdout


# -----------------------------------------
# HELPER: PROCESS ADMIN ENROLLMENT
# -----------------------------------------

def process_watchlist_enrollment(
    uploaded_file,
    reason
):

    passport_temp_path = None
    face_temp_path = None
    inserted_record_id = None

    try:

        # ---------------------------------
        # 1. SAVE UPLOADED PASSPORT IMAGE
        # ---------------------------------

        suffix = os.path.splitext(
            uploaded_file.name
        )[1].lower()

        if suffix not in [".jpg", ".jpeg", ".png"]:

            raise ValueError(
                "Only JPG, JPEG and PNG images are supported."
            )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(uploaded_file.getbuffer())

            passport_temp_path = temp_file.name
           
        # ---------------------------------
        # 2. OCR EXTRACTION
        # ---------------------------------

        from passport_verification.passport_ocr import (
            extract_passport_text
        )

        ocr_result = extract_passport_text(
            passport_temp_path
        )

        if not ocr_result.get("success"):

            raise ValueError(
                "OCR could not extract readable passport text."
            )

        # ---------------------------------
        # 3. MRZ EXTRACTION AND PARSING
        # ---------------------------------

        from passport_verification.mrz_extraction import (
            extract_mrz_lines,
            parse_demo_mrz
        )

        mrz_lines = extract_mrz_lines(
            ocr_result["full_text"]
        )

        if len(mrz_lines) != 2:

            raise ValueError(
                "Could not identify two MRZ lines. "
                "Please upload a clearer passport image."
            )

        mrz_data = parse_demo_mrz(
            mrz_lines,
            ocr_result["text_lines"]
        )

        if not mrz_data.get("success"):

            raise ValueError(
                mrz_data.get(
                    "error",
                    "MRZ parsing failed."
                )
            )

        passport_number = str(
            mrz_data.get("passport_number", "")
        ).strip().upper()

        full_name = str(
            mrz_data.get("name", "")
        ).strip().upper()

        raw_dob = mrz_data.get("date_of_birth", "")

        if not passport_number:

            raise ValueError(
                "Passport number could not be extracted."
            )

        if not full_name:

            raise ValueError(
                "Passenger name could not be extracted."
            )

        if not raw_dob:

            raise ValueError(
                "Date of birth could not be extracted."
            )

        date_of_birth = format_mrz_dob(raw_dob)

        # ---------------------------------
        # 4. DISPLAY EXTRACTED INFORMATION
        # ---------------------------------

        st.subheader("Extracted Passport Information")

        st.write("**Passport Number:**", passport_number)
        st.write("**Full Name:**", full_name)
        st.write("**Date of Birth:**", date_of_birth)
        st.write(
            "**Nationality:**",
            mrz_data.get("nationality", "")
        )

        # ---------------------------------
        # 5. EXTRACT PASSPORT FACE
        # ---------------------------------

        from passport_verification.passport_face import (
            detect_passport_face
        )

        face_result = detect_passport_face(
            passport_temp_path
        )

        if not face_result.get("success"):

            raise ValueError(
                face_result.get(
                    "message",
                    "Passport face extraction failed."
                )
            )

        if face_result.get("face_count") != 1:

            raise ValueError(
                "Exactly one face must be detected."
            )

        face_image = face_result.get("face_image")

        if face_image is None or face_image.size == 0:

            raise ValueError(
                "The extracted passport face is empty."
            )
        # ---------------------------------
# DISPLAY AND SAVE CROPPED FACE
# ---------------------------------

        os.makedirs(
            os.path.join(PROJECT_DIR, "database"),
            exist_ok=True
        )

        debug_face_path = os.path.join(
            PROJECT_DIR,
            "database",
            "enrolled_face_preview.jpg"
        )

        cv2.imwrite(
            debug_face_path,
            face_image
        )

        st.image(
            cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB),
            caption="Extracted Passport Face",
            width=250
        )

        # ---------------------------------
        # 6. SAVE EXTRACTED FACE TEMPORARILY
        # ---------------------------------

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".jpg"
        ) as temp_file:

            face_temp_path = temp_file.name

        if not cv2.imwrite(
            face_temp_path,
            face_image
        ):

            raise RuntimeError(
                "Could not save the extracted passport face."
            )

        # ---------------------------------
        # 7. GENERATE UNIQUE PERSON CODE
        # ---------------------------------

        passport_hash = hashlib.sha256(
            passport_number.encode("utf-8")
        ).hexdigest()[:12].upper()

        person_code = "ADM_" + passport_hash

        # ---------------------------------
        # 8. INSERT PASSPORT DETAILS
        # ---------------------------------

        from watchlist.admin_enrollment import (
            add_passport_to_watchlist,
            remove_passport_from_watchlist
        )

        inserted_record_id = add_passport_to_watchlist(
            passport_number=passport_number,
            full_name=full_name,
            date_of_birth=date_of_birth,
            reason=reason.strip()
        )

        # ---------------------------------
        # 9. GENERATE AND SAVE FACENET EMBEDDING
        # ---------------------------------

        try:

            enrollment_output = enroll_face_with_facenet(
                person_code=person_code,
                display_name=full_name,
                face_image_path=face_temp_path
            )

        except Exception:

            # Roll back only the passport row inserted
            # by this enrollment operation.

            remove_passport_from_watchlist(
                inserted_record_id
            )

            inserted_record_id = None

            raise

        # ---------------------------------
        # 10. ENROLLMENT SUCCESS
        # ---------------------------------

        st.success(
            "Passenger successfully added to the watchlist."
        )

        st.write("**Person Code:**", person_code)

        st.write("**Passport Number:**", passport_number)

        st.write("**FaceNet Enrollment:** Successful")

        st.write("**FaceNet Output:**")

        st.code(enrollment_output)

        return True

    finally:

        # ---------------------------------
        # CLEAN TEMPORARY FILES
        # ---------------------------------

        for file_path in [
            passport_temp_path,
            face_temp_path
        ]:

            if file_path and os.path.exists(file_path):

                try:
                    os.remove(file_path)

                except OSError:
                    pass


# -----------------------------------------
# DASHBOARD TABS
# -----------------------------------------

st.divider()

overview_tab, alerts_tab, history_tab, enrollment_tab = st.tabs([
    "Overview",
    "Watchlist Alerts",
    "Passenger History",
    "Add to Watchlist"
])


# -----------------------------------------
# OVERVIEW TAB
# -----------------------------------------

with overview_tab:

    st.subheader("Recent Screening Activity")

    if not history:

        st.info(
            "No passenger screening records are available yet."
        )

    else:

        recent_records = []

        for record in history[:10]:

            recent_records.append({

                "Date and Time": record["screened_at"],

                "Passenger Name": (
                    record["passenger_name"] or "Unknown"
                ),

                "Passport Number": (
                    record["passport_number"] or "Unavailable"
                ),

                "Final Status": record["final_status"]

            })

        st.dataframe(
            recent_records,
            use_container_width=True,
            hide_index=True
        )


# -----------------------------------------
# WATCHLIST ALERTS TAB
# -----------------------------------------

with alerts_tab:

    st.subheader("Watchlist Alert History")

    st.write(
        "Passengers whose passport details or face "
        "matched an existing watchlist record."
    )

    if not alerts:

        st.success("No watchlist alerts recorded.")

    else:

        st.error(
            "{} watchlist alert(s) found.".format(
                len(alerts)
            )
        )

        for index, alert in enumerate(alerts):

            passenger_name = (
                alert["passenger_name"] or "Unknown Passenger"
            )

            with st.expander(
                "{} - {}".format(
                    passenger_name,
                    alert["screened_at"]
                ),
                expanded=(index == 0)
            ):

                st.write(
                    "**Passport Number:**",
                    alert["passport_number"] or "Unavailable"
                )

                st.write(
                    "**Date of Birth:**",
                    alert["date_of_birth"] or "Unavailable"
                )

                st.write(
                    "**Alert Source:**",
                    alert["alert_source"] or "Unknown"
                )

                st.write(
                    "**Final Status:**",
                    alert["final_status"]
                )

                st.write(
                    "**Reason:**",
                    alert["reason"] or "Not available"
                )

                if alert["matched_record"]:

                    try:

                        matched_data = json.loads(
                            alert["matched_record"]
                        )

                        st.write(
                            "**Matched Watchlist Information:**"
                        )

                        st.json(matched_data)

                    except (ValueError, TypeError):

                        st.write(
                            alert["matched_record"]
                        )

                if alert["face_similarity"] is not None:

                    st.write(
                        "**Passport-to-live similarity:**",
                        "{:.4f}".format(
                            alert["face_similarity"]
                        )
                    )


# -----------------------------------------
# PASSENGER HISTORY TAB
# -----------------------------------------

with history_tab:

    st.subheader("Passenger Verification History")

    if not history:

        st.info(
            "No passenger history is available yet."
        )

    else:

        history_records = []

        for record in history:

            history_records.append({

                "Date and Time": record["screened_at"],

                "Passenger Name": (
                    record["passenger_name"] or "Unknown"
                ),

                "Passport Number": (
                    record["passport_number"] or "Unavailable"
                ),

                "Date of Birth": (
                    record["date_of_birth"] or "Unavailable"
                ),

                "Final Status": record["final_status"],

                "Reason": record["reason"] or ""

            })

        st.dataframe(
            history_records,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "The latest 200 screening records are displayed."
        )


# -----------------------------------------
# ADD TO WATCHLIST TAB
# -----------------------------------------

with enrollment_tab:

    st.subheader("Add Passenger to Watchlist")

    st.write(
        "Upload a passport image to extract its details "
        "and enroll its face using the pretrained FaceNet model."
    )

    st.warning(
        "Only authorized administrators should add records. "
        "Use approved records and images for enrollment."
    )

    with st.form("add_watchlist_form"):

        uploaded_passport = st.file_uploader(
            "Upload Passport Image",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear passport image containing readable MRZ lines."
        )

        reason = st.text_area(
            "Reason for Watchlist Entry",
            placeholder="Enter the reason for adding this passenger.",
            max_chars=500
        )

        enroll_button = st.form_submit_button(
            "Extract Details and Add to Watchlist",
            use_container_width=True
        )

    if enroll_button:

        if uploaded_passport is None:

            st.error(
                "Please upload a passport image."
            )

        elif not reason.strip():

            st.error(
                "Please enter a reason for the watchlist entry."
            )

        else:

            try:

                with st.spinner(
                    "Processing passport and generating FaceNet embedding..."
                ):

                    process_watchlist_enrollment(
                        uploaded_file=uploaded_passport,
                        reason=reason
                    )

            except ValueError as error:

                st.error(str(error))

            except subprocess.TimeoutExpired:

                st.error(
                    "FaceNet enrollment timed out. "
                    "No successful enrollment was confirmed."
                )

            except Exception as error:

                st.error(
                    "Watchlist enrollment failed."
                )

                st.exception(error)


# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.caption(
    "Passpotron Admin Panel | Screening history and "
    "watchlist records are stored locally in SQLite."
)
