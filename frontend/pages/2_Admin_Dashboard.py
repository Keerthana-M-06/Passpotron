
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

# Each metric has a View Records button. The selected filter is kept
# in session_state so the matching passenger details remain visible
# after Streamlit reruns the page.

if "dashboard_record_filter" not in st.session_state:
    st.session_state.dashboard_record_filter = None


def metric_with_view_button(column, label, value, status_filter):
    with column:
        st.metric(label, value)
        if st.button(
            "View records",
            key="view_metric_" + status_filter,
            use_container_width=True
        ):
            st.session_state.dashboard_record_filter = status_filter


metric1, metric2, metric3 = st.columns(3)

metric_with_view_button(
    metric1, "Total Passengers", counts["total"], "ALL"
)

metric_with_view_button(
    metric2, "Verified Passengers", counts["verified"], "VERIFIED"
)

metric_with_view_button(
    metric3, "Watchlist Alerts", counts["alerts"], "WATCHLIST ALERT"
)


metric4, metric5 = st.columns(2)

metric_with_view_button(
    metric4, "Manual Reviews", counts["manual_review"], "MANUAL REVIEW"
)

metric_with_view_button(
    metric5, "Verification Failed", counts["failed"], "VERIFICATION FAILED"
)


# -----------------------------------------
# CLICKED METRIC: PASSENGER DETAILS
# -----------------------------------------

selected_filter = st.session_state.dashboard_record_filter

if selected_filter:

    st.divider()

    filter_titles = {
        "ALL": "All Passenger Screening Records",
        "VERIFIED": "Verified Passengers",
        "WATCHLIST ALERT": "Watchlist Alert Records",
        "MANUAL REVIEW": "Passengers Requiring Manual Review",
        "VERIFICATION FAILED": "Failed Verification Records"
    }

    title = filter_titles.get(selected_filter, "Passenger Records")

    st.subheader(title)

    filtered_records = [
        record for record in history
        if (
            selected_filter == "ALL"
            or str(record.get("final_status", "")).upper() == selected_filter
        )
    ]

    if not filtered_records:
        st.info("No records are available for this category.")
    else:
        st.caption(
            "{} record(s) found. Expand a passenger to inspect the "
            "screening information and reason for the result.".format(
                len(filtered_records)
            )
        )

        for index, record in enumerate(filtered_records):

            passenger_name = (
                record.get("passenger_name") or "Unknown Passenger"
            )
            passport_number = (
                record.get("passport_number") or "Unavailable"
            )
            final_status = record.get("final_status") or "Unknown"

            with st.expander(
                "{} | {} | {}".format(
                    passenger_name,
                    passport_number,
                    final_status
                ),
                expanded=(index == 0)
            ):

                detail_col1, detail_col2 = st.columns(2)

                with detail_col1:
                    st.write("**Passenger Name:**", passenger_name)
                    st.write("**Passport Number:**", passport_number)
                    st.write(
                        "**Date of Birth:**",
                        record.get("date_of_birth") or "Unavailable"
                    )
                    st.write(
                        "**Screened At:**",
                        record.get("screened_at") or "Unavailable"
                    )

                with detail_col2:
                    st.write("**Final Status:**", final_status)
                    st.write(
                        "**Alert Source:**",
                        record.get("alert_source") or "Not applicable"
                    )
                    st.write(
                        "**Face Similarity:**",
                        (
                            "{:.4f}".format(record["face_similarity"])
                            if record.get("face_similarity") is not None
                            else "Not available"
                        )
                    )

                st.write("**System Decision / Reason:**")
                st.info(record.get("reason") or "No reason was recorded.")

                matched_record = record.get("matched_record")

                if matched_record:
                    st.write("**Matched Watchlist Information:**")
                    try:
                        matched_data = (
                            json.loads(matched_record)
                            if isinstance(matched_record, str)
                            else matched_record
                        )
                        st.json(matched_data)
                    except (ValueError, TypeError):
                        st.write(matched_record)

    if st.button("Clear selected records", key="clear_dashboard_filter"):
        st.session_state.dashboard_record_filter = None
        st.rerun()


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

overview_tab, alerts_tab, history_tab, enrollment_tab, management_tab = st.tabs([
    "Overview",
    "Watchlist Alerts",
    "Passenger History",
    "Add to Watchlist",
    "Watchlist Management"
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
# WATCHLIST MANAGEMENT TAB
# -----------------------------------------

with management_tab:

    from watchlist.admin_management import (
        initialize_management_database,
        get_passport_records_for_admin,
        get_face_records_for_admin,
        get_passport_record_details,
        get_face_record_details,
        update_passport_status,
        delete_passport_record,
        update_face_status,
        delete_face_record,
        get_admin_audit_history
    )

    st.subheader("Watchlist Management")

    st.write(
        "View, deactivate, reactivate and permanently delete "
        "passport and face watchlist records."
    )

    try:

        initialize_management_database()

        # ---------------------------------
        # MANAGEMENT SUBTABS
        # ---------------------------------

        passport_management_tab, face_management_tab, audit_tab = st.tabs([
            "Passport Records",
            "Face Records",
            "Admin Audit History"
        ])

        # =================================
        # PASSPORT RECORD MANAGEMENT
        # =================================

        with passport_management_tab:

            st.markdown("### Passport Watchlist Records")

            passport_records = get_passport_records_for_admin()

            if not passport_records:

                st.info("No passport watchlist records found.")

            else:

                active_count = sum(
                    1 for record in passport_records
                    if str(record["record_status"]).upper() == "ACTIVE"
                )

                inactive_count = len(passport_records) - active_count

                count_col1, count_col2, count_col3 = st.columns(3)

                count_col1.metric(
                    "Total Passport Records",
                    len(passport_records)
                )

                count_col2.metric(
                    "Active",
                    active_count
                )

                count_col3.metric(
                    "Inactive",
                    inactive_count
                )

                passport_filter = st.selectbox(
                    "Filter passport records",
                    ["ALL", "ACTIVE", "INACTIVE"],
                    key="passport_management_filter"
                )

                filtered_passports = [
                    record for record in passport_records
                    if (
                        passport_filter == "ALL"
                        or str(record["record_status"]).upper()
                        == passport_filter
                    )
                ]

                st.caption(
                    "{} passport record(s) displayed.".format(
                        len(filtered_passports)
                    )
                )

                for record in filtered_passports:

                    record_id = record["id"]
                    status = str(
                        record["record_status"] or "ACTIVE"
                    ).upper()

                    with st.expander(
                        "{} | {} | {}".format(
                            record["full_name"],
                            record["passport_number"],
                            status
                        )
                    ):

                        detail_col1, detail_col2 = st.columns(2)

                        with detail_col1:

                            st.write("**Record ID:**", record_id)
                            st.write(
                                "**Full Name:**",
                                record["full_name"]
                            )
                            st.write(
                                "**Passport Number:**",
                                record["passport_number"]
                            )

                        with detail_col2:

                            st.write(
                                "**Date of Birth:**",
                                record["date_of_birth"]
                            )
                            st.write(
                                "**Reason:**",
                                record["reason"]
                            )

                            if status == "ACTIVE":
                                st.success("ACTIVE")
                            else:
                                st.warning("INACTIVE")

                        st.divider()

                        # View complete database record.
                        if st.button(
                            "Refresh Record Details",
                            key="passport_details_" + str(record_id)
                        ):

                            details = get_passport_record_details(
                                record_id
                            )

                            if details:
                                st.json(details)
                            else:
                                st.error("Record no longer exists.")

                        action_col1, action_col2 = st.columns(2)

                        # -------------------------
                        # DEACTIVATE / REACTIVATE
                        # -------------------------

                        with action_col1:

                            if status == "ACTIVE":

                                if st.button(
                                    "Deactivate Record",
                                    key="passport_deactivate_" + str(record_id),
                                    use_container_width=True
                                ):

                                    try:

                                        update_passport_status(
                                            record_id,
                                            "INACTIVE"
                                        )

                                        st.success(
                                            "Passport record deactivated. "
                                            "Its linked admin-enrolled face "
                                            "record was also deactivated, "
                                            "if present."
                                        )

                                        st.rerun()

                                    except Exception as error:
                                        st.error(str(error))

                            else:

                                if st.button(
                                    "Reactivate Record",
                                    key="passport_reactivate_" + str(record_id),
                                    use_container_width=True
                                ):

                                    try:

                                        update_passport_status(
                                            record_id,
                                            "ACTIVE"
                                        )

                                        st.success(
                                            "Passport record reactivated. "
                                            "Its linked admin-enrolled face "
                                            "record was also reactivated, "
                                            "if present."
                                        )

                                        st.rerun()

                                    except Exception as error:
                                        st.error(str(error))

                        # -------------------------
                        # PERMANENT DELETE
                        # -------------------------

                        
# -------------------------
# PASSWORD-PROTECTED DELETE
# -------------------------

                        with action_col2:

                            confirm_delete = st.checkbox(
                            "I confirm permanent deletion",
                            key="passport_confirm_delete_" + str(record_id)
                            )

                            delete_password = st.text_input(
                            "Enter admin password",
                            type="password",
                            key="passport_delete_password_" + str(record_id)
                            )

                            if st.button(
                                "Delete Permanently",
                                key="passport_delete_" + str(record_id),
                                disabled=not confirm_delete,
                                type="primary",
                                use_container_width=True
                            ):

                                if not authenticate_admin(delete_password):

                                    st.error("Incorrect admin password. Record was not deleted.")

                                else:

                                    try:

                                        delete_passport_record(record_id)

                                        st.success(
                                            "Passport record permanently deleted. "
                                            "Any linked admin-enrolled face record was also deleted. "
                                            "Audit history retained."
                                        )

                                        st.rerun()

                                    except Exception as error:

                                        st.error("Deletion failed.")
                                        st.exception(error)


        # =================================
        # FACE RECORD MANAGEMENT
        # =================================

        with face_management_tab:

            st.markdown("### Face Watchlist Records")

            face_records = get_face_records_for_admin()

            if not face_records:

                st.info("No face watchlist records found.")

            else:

                active_face_count = sum(
                    1 for record in face_records
                    if str(record["record_status"]).upper() == "ACTIVE"
                )

                inactive_face_count = (
                    len(face_records) - active_face_count
                )

                face_count_col1, face_count_col2, face_count_col3 = (
                    st.columns(3)
                )

                face_count_col1.metric(
                    "Total Face Records",
                    len(face_records)
                )

                face_count_col2.metric(
                    "Active",
                    active_face_count
                )

                face_count_col3.metric(
                    "Inactive",
                    inactive_face_count
                )

                face_filter = st.selectbox(
                    "Filter face records",
                    [
                        "ALL",
                        "ACTIVE",
                        "INACTIVE",
                        "DEMO_WATCHLIST",
                        "ADMIN_ENROLLMENT"
                    ],
                    key="face_management_filter"
                )

                filtered_faces = []

                for record in face_records:

                    status = str(
                        record["record_status"] or "ACTIVE"
                    ).upper()

                    record_type = str(
                        record["record_type"] or ""
                    ).upper()

                    if face_filter == "ALL":
                        filtered_faces.append(record)

                    elif face_filter in ("ACTIVE", "INACTIVE"):
                        if status == face_filter:
                            filtered_faces.append(record)

                    elif record_type == face_filter:
                        filtered_faces.append(record)

                st.caption(
                    "{} face record(s) displayed.".format(
                        len(filtered_faces)
                    )
                )

                for record in filtered_faces:

                    person_code = record["person_code"]

                    status = str(
                        record["record_status"] or "ACTIVE"
                    ).upper()

                    record_type = record["record_type"]

                    with st.expander(
                        "{} | {} | {}".format(
                            record["display_name"],
                            person_code,
                            status
                        )
                    ):

                        face_col1, face_col2 = st.columns(2)

                        with face_col1:

                            st.write(
                                "**Record ID:**",
                                record["id"]
                            )

                            st.write(
                                "**Person Code:**",
                                person_code
                            )

                            st.write(
                                "**Display Name:**",
                                record["display_name"]
                            )

                        with face_col2:

                            st.write(
                                "**Record Type:**",
                                record_type
                            )

                            st.write(
                                "**Created At:**",
                                record["created_at"] or "Unavailable"
                            )

                            if status == "ACTIVE":
                                st.success("ACTIVE")
                            else:
                                st.warning("INACTIVE")

                        if record_type == "ADMIN_ENROLLMENT":

                            st.caption(
                                "This is an admin-enrolled face record. "
                                "If its associated passport record exists, "
                                "management actions will also update that "
                                "passport record."
                            )

                        else:

                            st.caption(
                                "This is a demo face record. It is managed "
                                "independently of passport records."
                            )

                        if st.button(
                            "Refresh Face Details",
                            key="face_details_" + person_code
                        ):

                            details = get_face_record_details(
                                person_code
                            )

                            if details:
                                st.json(details)
                            else:
                                st.error("Face record no longer exists.")

                        face_action_col1, face_action_col2 = st.columns(2)

                        # -------------------------
                        # DEACTIVATE / REACTIVATE
                        # -------------------------

                        with face_action_col1:

                            if status == "ACTIVE":

                                if st.button(
                                    "Deactivate Face",
                                    key="face_deactivate_" + person_code,
                                    use_container_width=True
                                ):

                                    try:

                                        update_face_status(
                                            person_code,
                                            "INACTIVE"
                                        )

                                        st.success(
                                            "Face record deactivated. "
                                            "Its linked admin-enrolled passport "
                                            "record was also deactivated, "
                                            "if present."
                                        )

                                        st.rerun()

                                    except Exception as error:
                                        st.error(str(error))

                            else:

                                if st.button(
                                    "Reactivate Face",
                                    key="face_reactivate_" + person_code,
                                    use_container_width=True
                                ):

                                    try:

                                        update_face_status(
                                            person_code,
                                            "ACTIVE"
                                        )

                                        st.success(
                                            "Face record reactivated. "
                                            "Its linked admin-enrolled passport "
                                            "record was also reactivated, "
                                            "if present."
                                        )

                                        st.rerun()

                                    except Exception as error:
                                        st.error(str(error))

                        # -------------------------
                        # PERMANENT DELETE
                        # -------------------------

                        
# -------------------------
# PASSWORD-PROTECTED DELETE
# -------------------------

                        with face_action_col2:

                            confirm_face_delete = st.checkbox(
                                "I confirm permanent deletion",
                                key="face_confirm_delete_" + person_code
                            )

                            face_delete_password = st.text_input(
                                "Enter admin password",
                                type="password",
                                key="face_delete_password_" + person_code
                            )

                            if st.button(
                                "Delete Permanently",
                                key="face_delete_" + person_code,
                                disabled=not confirm_face_delete,
                                type="primary",
                                use_container_width=True
                            ):

                                if not authenticate_admin(face_delete_password):

                                    st.error("Incorrect admin password. Record was not deleted.")

                                else:

                                    try:

                                        delete_face_record(person_code)

                                        st.success(
                                            "Face record permanently deleted. "
                                            "Its linked admin-enrolled passport record "
                                            "was also deleted, if present. Audit history retained."
                                        )

                                        st.rerun()

                                    except Exception as error:

                                        st.error("Deletion failed.")
                                        st.exception(error)


        # =================================
        # ADMIN AUDIT HISTORY
        # =================================

        with audit_tab:

            st.markdown("### Administrative Action History")

            st.write(
                "This history records passport and face record "
                "deactivation, reactivation and permanent deletion."
            )

            audit_records = get_admin_audit_history(limit=300)

            if not audit_records:

                st.info("No administrative actions have been recorded yet.")

            else:

                audit_display = []

                for audit in audit_records:

                    try:

                        details = json.loads(
                            audit["details"] or "{}"
                        )

                    except (ValueError, TypeError):

                        details = audit["details"]

                    audit_display.append({

                        "Date and Time": audit["performed_at"],

                        "Action": audit["action"],

                        "Record Type": audit["record_type"],

                        "Record Identifier": audit["record_identifier"],

                        "Performed By": audit["performed_by"],

                        "Details": json.dumps(
                            details,
                            ensure_ascii=False
                        )

                    })

                st.dataframe(
                    audit_display,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "The latest 300 administrative actions are displayed. "
                    "Audit entries are retained independently of deleted "
                    "watchlist records."
                )

                with st.expander("Inspect individual audit entries"):

                    for audit in audit_records:

                        with st.container():

                            st.write(
                                "**{} | {} | {}**".format(
                                    audit["performed_at"],
                                    audit["action"],
                                    audit["record_identifier"]
                                )
                            )

                            try:
                                st.json(
                                    json.loads(audit["details"] or "{}")
                                )
                            except (ValueError, TypeError):
                                st.write(audit["details"])

                            st.divider()

    except Exception as error:

        st.error("Could not load Watchlist Management.")

        st.exception(error)

# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.caption(
    "Passpotron Admin Panel | Screening history and "
    "watchlist records are stored locally in SQLite."
)
