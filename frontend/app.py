
import os
import sys
import cv2
import hashlib
import tempfile
import subprocess
import streamlit as st
import uuid


class VerificationHalt(Exception):
    """Stop the current document-verification attempt without stopping the page."""



# --------------------------------------------------
# 1. PROJECT PATH
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


# --------------------------------------------------
# 2A. WATCHLIST HELPER FUNCTIONS
# --------------------------------------------------

def run_face_watchlist_check(live_face_path, facenet_python):
    """
    Runs the face-watchlist CLI using the FaceNet virtual environment.
    The live image must still exist when this function is called.
    """

    watchlist_script = os.path.join(
        PROJECT_DIR,
        "face_recognition",
        "watchlist_face_tool.py"
    )

    if not os.path.isfile(watchlist_script):
        raise FileNotFoundError(
            "Face watchlist script was not found: " + watchlist_script
        )

    if not os.path.isfile(live_face_path):
        raise FileNotFoundError(
            "Captured live face image was not found."
        )

    process = subprocess.run(
        [
            facenet_python,
            watchlist_script,
            "check",
            "--image",
            live_face_path
        ],
        cwd=os.path.join(PROJECT_DIR, "face_recognition"),
        capture_output=True,
        text=True
    )

    output = process.stdout or ""
    error_output = process.stderr or ""

    if process.returncode != 0:
        raise RuntimeError(
            "Face watchlist process failed.\n"
            + output + "\n" + error_output
        )

    result_status = None
    result = {
        "status": None,
        "matched_code": None,
        "matched_name": None,
        "similarity": None,
        "output": output
    }

    for line in output.splitlines():
        line = line.strip()

        if line.startswith("WATCHLIST_RESULT:"):
            result_status = line.split(":", 1)[1].strip()

        elif line.startswith("MATCHED_CODE:"):
            result["matched_code"] = line.split(":", 1)[1].strip()

        elif line.startswith("MATCHED_NAME:"):
            result["matched_name"] = line.split(":", 1)[1].strip()

        elif line.startswith("MATCH_SIMILARITY:"):
            try:
                result["similarity"] = float(
                    line.split(":", 1)[1].strip()
                )
            except ValueError:
                result["similarity"] = None

        elif line.startswith("HIGHEST_SIMILARITY:"):
            try:
                result["similarity"] = float(
                    line.split(":", 1)[1].strip()
                )
            except ValueError:
                result["similarity"] = None

    if result_status not in ("POSSIBLE_MATCH", "NO_MATCH", "NO_RECORDS"):
        raise RuntimeError(
            "Could not understand the face-watchlist output.\n"
            + output + "\n" + error_output
        )

    result["status"] = result_status
    return result


def run_passport_watchlist_check(mrz_data):
    """
    Checks passport number, full name and date of birth
    against the passport-details watchlist database.
    """

    required_fields = [
        mrz_data.get("passport_number"),
        mrz_data.get("name"),
        mrz_data.get("date_of_birth")
    ]

    if not all(required_fields):
        raise ValueError(
            "Passport number, name or date of birth is missing from MRZ data."
        )

    from watchlist.database import initialize_database
    from watchlist.watchlist_check import check_watchlist

    initialize_database()

    return check_watchlist(
        passport_number=mrz_data.get("passport_number"),
        full_name=mrz_data.get("name"),
        date_of_birth=mrz_data.get("date_of_birth")
    )


# --------------------------------------------------
# 2. STREAMLIT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Passpotron",
    page_icon="🛂",
    layout="wide"
   
)
st.markdown(
    """
    <style>
    .block-container {
        max-width: 850px;
        margin-left: auto;
        margin-right: auto;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🛂 Passpotron")
st.subheader("AI-Based Passport Verification System")

st.write(
    "Upload your passport, verify its document details, "
    "extract the passport photograph, and complete liveness verification."
)


# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

default_values = {
    "passport_signature": None,
    "passport_file": None,
    "document_result": None,
    "document_status": "NOT_STARTED",
    "passport_face": None,
    "passport_face_status": "NOT_STARTED",
    "liveness_result": None,
    "live_face_path": None,
    "liveness_started": False,
    "face_match_status": None,
    "face_similarity": None,
    "passport_watchlist_result": None,
    "face_watchlist_result": None,
    "final_status": None,
    "final_reason": None
}

for key, value in default_values.items():
    if key not in st.session_state:
        st.session_state[key] = value

# A new uploader key is created for every passenger. This is important because
# Streamlit file_uploader values cannot safely be cleared by assigning None
# after the widget has been created.
if "passenger_session_id" not in st.session_state:
    st.session_state.passenger_session_id = 0
if "screening_attempt_id" not in st.session_state:
    st.session_state.screening_attempt_id = uuid.uuid4().hex


def reset_passenger_session():
    """
    Clear all state belonging to the current passenger and prepare a fresh
    passport uploader for the next passenger.
    """
    next_session_id = st.session_state.passenger_session_id + 1

    # Remove a leftover live-face image if one still exists.
    old_live_face_path = st.session_state.get("live_face_path")
    if old_live_face_path and os.path.isfile(old_live_face_path):
        try:
            os.remove(old_live_face_path)
        except OSError as cleanup_error:
            st.warning(
                "Could not remove the previous temporary live-face image: "
                + str(cleanup_error)
            )

    # Reset all passenger-specific verification data.
    for key, value in default_values.items():
        st.session_state[key] = value

    # Changing this ID gives the next passenger a brand-new empty uploader.
    st.session_state.passenger_session_id = next_session_id
    st.session_state.screening_attempt_id = uuid.uuid4().hex

# --------------------------------------------------
# 4. PASSPORT UPLOAD
# --------------------------------------------------

st.header("Step 1: Upload Passport")

uploaded_file = st.file_uploader(
    "Upload your passport image",
    type=["jpg", "jpeg", "png"],
    key="passport_uploader_{}".format(
        st.session_state.passenger_session_id
    )
)

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    # Identify the uploaded file using its content
    current_signature = hashlib.sha256(file_bytes).hexdigest()

    # Reset previous results if a different passport is uploaded
    if current_signature != st.session_state.passport_signature:
        st.session_state.screening_attempt_id = uuid.uuid4().hex
        st.session_state.passport_signature = current_signature
        st.session_state.passport_file = file_bytes

        st.session_state.document_result = None
        st.session_state.document_status = "NOT_STARTED"

        st.session_state.passport_face = None
        st.session_state.passport_face_status = "NOT_STARTED"

        st.session_state.liveness_result = None
        st.session_state.liveness_started = False
        st.session_state.live_face_path = None

        st.session_state.face_match_status = None
        st.session_state.face_similarity = None
        st.session_state.passport_watchlist_result = None
        st.session_state.face_watchlist_result = None
        st.session_state.final_status = None
        st.session_state.final_reason = None

    st.success("Passport image uploaded successfully!")

    st.image(
        file_bytes,
        caption="Uploaded Passport",
        width=500
    )

else:

    if st.session_state.passport_signature is not None:

        st.session_state.passport_signature = None
        st.session_state.passport_file = None

        st.session_state.document_result = None
        st.session_state.document_status = "NOT_STARTED"

        st.session_state.passport_face = None
        st.session_state.passport_face_status = "NOT_STARTED"

        st.session_state.liveness_result = None
        st.session_state.liveness_started = False
        st.session_state.live_face_path = None

        st.session_state.face_match_status = None
        st.session_state.face_similarity = None
        st.session_state.passport_watchlist_result = None
        st.session_state.face_watchlist_result = None
        st.session_state.final_status = None
        st.session_state.final_reason = None


# --------------------------------------------------
# 5. PASSPORT DOCUMENT VERIFICATION
# --------------------------------------------------

st.divider()
st.header("Step 2: Passport Document Verification")

if uploaded_file is not None:

    if st.button("Run Passport Document Verification"):

        try:

            from passport_verification.passport_ocr import (
                extract_passport_text
            )

            from passport_verification.mrz_extraction import (
                extract_mrz_lines,
                parse_demo_mrz
            )

            from passport_verification.passport_comparison import (
                compare_passport_data
            )

            # Create a temporary passport image
            suffix = os.path.splitext(uploaded_file.name)[1].lower()

            if suffix not in [".jpg", ".jpeg", ".png"]:
                suffix = ".jpg"

            temp_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(st.session_state.passport_file)
                    temp_path = temp_file.name

                # ----------------------------------
                # A. OCR EXTRACTION
                # ----------------------------------

                st.info("Running passport OCR...")

                ocr_result = extract_passport_text(temp_path)

                if not ocr_result["success"]:

                    st.session_state.document_status = "OCR_FAILED"
                    st.session_state.document_result = {
                        "ocr": ocr_result
                    }

                    st.error(
                        "OCR could not extract readable passport text. "
                        "Please upload a clearer image."
                    )

                    raise VerificationHalt()

                # ----------------------------------
                # B. MRZ EXTRACTION
                # ----------------------------------

                st.info("Extracting MRZ information...")

                mrz_lines = extract_mrz_lines(
                    ocr_result["full_text"]
                )

                if not mrz_lines:

                    st.session_state.document_status = "MRZ_FAILED"

                    st.session_state.document_result = {
                        "ocr": ocr_result,
                        "mrz_lines": []
                    }

                    st.error(
                        "MRZ information could not be detected. "
                        "Please upload a clearer passport image."
                    )

                    raise VerificationHalt()

                # ----------------------------------
                # C. MRZ PARSING
                # ----------------------------------

                mrz_result = parse_demo_mrz(
                    mrz_lines,
                    ocr_result["text_lines"]
                )

                if not mrz_result["success"]:

                    st.session_state.document_status = "MRZ_FAILED"

                    st.session_state.document_result = {
                        "ocr": ocr_result,
                        "mrz_lines": mrz_lines,
                        "mrz": mrz_result
                    }

                    st.error(
                        "MRZ information could not be parsed successfully."
                    )

                    raise VerificationHalt()

                # ----------------------------------
                # D. VISUAL AND MRZ COMPARISON
                # ----------------------------------

                st.info(
                    "Comparing visual passport details with MRZ details..."
                )

                comparison_result = compare_passport_data(
                    ocr_result["text_lines"],
                    mrz_result
                )

                st.session_state.document_result = {
                    "ocr": ocr_result,
                    "mrz_lines": mrz_lines,
                    "mrz": mrz_result,
                    "comparison": comparison_result
                }

                if comparison_result["all_matched"]:

                    st.session_state.document_status = "PASSED"

                else:

                    st.session_state.document_status = "MANUAL_REVIEW"

                # ----------------------------------
                # E. PASSPORT FACE DETECTION
                # ----------------------------------

                st.info(
                    "Detecting and extracting passport photograph..."
                )

                from passport_verification.passport_face import (
                    detect_passport_face
                )

                face_result = detect_passport_face(temp_path)

                st.session_state.passport_face = None

                if face_result["success"]:

                    # Convert BGR image to RGB for Streamlit
                    face_rgb = cv2.cvtColor(
                        face_result["face_image"],
                        cv2.COLOR_BGR2RGB
                    )

                    st.session_state.passport_face = face_rgb
                    st.session_state.passport_face_status = "SUCCESS"

                else:

                    st.session_state.passport_face_status = "FAILED"

                    st.warning(face_result["message"])

            finally:

                # Remove temporary passport image
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        except VerificationHalt:
            # OCR/MRZ failure was already recorded and displayed above.
            # Continue rendering the remaining page, including Next Person.
            pass

        except Exception as error:

            st.session_state.document_status = "ERROR"
            st.session_state.passport_face = None
            st.session_state.passport_face_status = "NOT_STARTED"

            st.error(
                "An error occurred during document verification:"
            )

            st.exception(error)


# --------------------------------------------------
# 6. DISPLAY OCR RESULTS
# --------------------------------------------------

document_result = st.session_state.document_result

if document_result is not None:

    st.divider()
    st.subheader("Passport OCR Results")

    ocr_result = document_result.get("ocr")

    if ocr_result:

        if ocr_result.get("text_lines"):

            with st.expander("View extracted OCR text"):

                for line in ocr_result["text_lines"]:

                    st.write(
                        f"**{line['text']}** "
                        f"(Confidence: {line['confidence']:.2f})"
                    )


    # ----------------------------------------------
    # DISPLAY MRZ
    # ----------------------------------------------

    mrz_lines = document_result.get("mrz_lines")

    if mrz_lines:

        st.subheader("Extracted MRZ Information")

        for line in mrz_lines:
            st.code(line)

    mrz_data = document_result.get("mrz")

    if mrz_data and mrz_data.get("success"):

        st.write("**MRZ Format:**", mrz_data.get("format"))

        st.write("**Name:**", mrz_data.get("name"))
        st.write("**Passport Number:**", mrz_data.get("passport_number"))
        st.write("**Nationality:**", mrz_data.get("nationality"))
        st.write("**Date of Birth:**", mrz_data.get("date_of_birth"))
        st.write("**Sex:**", mrz_data.get("sex"))
        st.write("**Expiry Date:**", mrz_data.get("expiry_date"))

        if not mrz_data.get("officially_validated", False):

            st.caption(
                "This is a non-standard demo MRZ parse, "
                "not an official ICAO validation."
            )


    # ----------------------------------------------
    # DISPLAY COMPARISON
    # ----------------------------------------------

    comparison = document_result.get("comparison")

    if comparison:

        st.divider()
        st.subheader("Passport Detail Comparison")

        st.write(
            f"Matched fields: "
            f"{comparison['matched_fields']} / "
            f"{comparison['total_fields']}"
        )

        for field, result in comparison["checks"].items():

            if result:
                st.success(f"{field}: MATCH")

            else:
                st.error(f"{field}: MISMATCH")

                st.write(
                    "Visual value:",
                    comparison["visual_data"].get(field)
                )

                st.write(
                    "MRZ value:",
                    comparison["mrz_data"].get(field)
                )


# --------------------------------------------------
# 7. DOCUMENT VERIFICATION STATUS
# --------------------------------------------------

st.divider()
st.header("Document Verification Result")

document_status = st.session_state.document_status

if document_status == "PASSED":

    st.success(
        "All passport visual details match the extracted MRZ details."
    )

elif document_status == "MANUAL_REVIEW":

    st.warning(
        "One or more passport fields do not match. "
        "Please upload a clearer image of the same passport "
        "and run document verification again."
    )

elif document_status == "OCR_FAILED":

    st.error("OCR failed. A clearer passport image is required.")

elif document_status == "MRZ_FAILED":

    st.error("MRZ extraction or parsing failed.")

elif document_status == "ERROR":

    st.error("Document verification encountered an error.")

else:

    st.info("Passport document verification has not been completed.")


# --------------------------------------------------
# 8. DISPLAY PASSPORT FACE
# --------------------------------------------------

st.divider()
st.header("Step 3: Passport Photograph Extraction")

if st.session_state.passport_face_status == "SUCCESS":

    st.success("Passport face detected and extracted successfully!")

    st.image(
        st.session_state.passport_face,
        caption="Extracted Passport Photograph",
        width=300
    )

elif st.session_state.passport_face_status == "FAILED":

    st.error(
        "Passport face extraction was unsuccessful. "
        "Please check the passport image."
    )

else:

    st.info(
        "Passport photograph will appear here after "
        "successful document processing."
    )


# --------------------------------------------------
# 9. LIVENESS VERIFICATION
# --------------------------------------------------

st.divider()
st.header("Step 4: Live Webcam Liveness Verification")

can_start_liveness = (
    st.session_state.document_status == "PASSED"
    and st.session_state.passport_face_status == "SUCCESS"
    and st.session_state.liveness_result is None
    and not st.session_state.liveness_started
)

if st.session_state.document_status != "PASSED":

    st.warning(
        "Complete passport document verification successfully "
        "before proceeding to liveness verification."
    )

elif st.session_state.passport_face_status != "SUCCESS":

    st.warning(
        "Passport face extraction must succeed before "
        "liveness verification can begin."
    )

if st.button(
    "Start Liveness Verification",
    disabled=not can_start_liveness
):

    st.session_state.liveness_started = True

    st.info(
        "Starting webcam liveness verification. "
        "Please follow the instructions displayed in the webcam window."
    )

    liveness_python = os.path.join(
        PROJECT_DIR,
        "anti_spoofing",
        "Silent-Face-Anti-Spoofing",
        "venv",
        "Scripts",
        "python.exe"
    )

    liveness_script = os.path.join(
        PROJECT_DIR,
        "anti_spoofing",
        "combined_liveness.py"
    )

    try:

       # Create a temporary path for the live face image.
       live_face_temp = tempfile.NamedTemporaryFile(
           delete=False,
           suffix=".jpg"
       )

       live_face_path = live_face_temp.name
       live_face_temp.close()

       process = subprocess.run(
           [
               liveness_python,
               liveness_script,
               live_face_path
           ],
           cwd=PROJECT_DIR,
           capture_output=True,
           text=True
       )

       output = process.stdout or ""

       st.subheader("Liveness Program Output")

       if output.strip():
           st.text(output)

       if process.stderr.strip():
           with st.expander("View liveness error output"):
               st.text(process.stderr)

       final_result = None

       for line in output.splitlines():

           if "Final result:" in line:

               final_result = line.split(
                   "Final result:",
                   1
               )[1].strip()

       if final_result:

           st.session_state.liveness_result = final_result

       else:

           st.session_state.liveness_result = "ERROR"

           st.error(
               "Could not retrieve the final liveness result."
           )

       # Keep the image path available for the next integration step.
       st.session_state.live_face_path = live_face_path

       # ---------------------------------------------
       # FACENET FACE MATCHING
       # ---------------------------------------------

       if (
           st.session_state.liveness_result == "LIVE CANDIDATE"
           and os.path.isfile(live_face_path)
           and os.path.getsize(live_face_path) > 0
       ):

           st.subheader("Step 5: Passport-to-Live Face Matching")

           passport_face_temp_path = None

           try:
               passport_face_temp = tempfile.NamedTemporaryFile(
                   delete=False,
                   suffix=".jpg"
               )
               passport_face_temp_path = passport_face_temp.name
               passport_face_temp.close()

               passport_face_bgr = cv2.cvtColor(
                   st.session_state.passport_face,
                   cv2.COLOR_RGB2BGR
               )

               saved = cv2.imwrite(
                   passport_face_temp_path,
                   passport_face_bgr
               )

               if not saved:
                   raise RuntimeError(
                       "Could not save temporary passport face."
                   )

               facenet_python = os.path.join(
                   PROJECT_DIR,
                   "facenet_venv",
                   "Scripts",
                   "python.exe"
               )

               facenet_script = os.path.join(
                   PROJECT_DIR,
                   "face_recognition",
                   "run_face_matching.py"
               )

               if not os.path.isfile(facenet_python):
                   raise FileNotFoundError(
                       "FaceNet Python environment was not found: "
                       + facenet_python
                   )

               facenet_process = subprocess.run(
                   [
                       facenet_python,
                       facenet_script,
                       passport_face_temp_path,
                       live_face_path
                   ],
                   cwd=os.path.join(
                       PROJECT_DIR,
                       "face_recognition"
                   ),
                   capture_output=True,
                   text=True
               )

               facenet_output = facenet_process.stdout or ""

               if facenet_process.returncode != 0:
                   st.session_state.face_match_status = "ERROR"
                   st.error("FaceNet face matching failed.")

                   if facenet_process.stderr.strip():
                       with st.expander("View FaceNet error details"):
                           st.text(facenet_process.stderr)

               else:
                   similarity = None

                   for line in facenet_output.splitlines():
                       if line.startswith("FACE_SIMILARITY:"):
                           similarity = float(
                               line.split(":", 1)[1].strip()
                           )
                           break

                   if similarity is not None:
                       FACE_MATCH_THRESHOLD = 0.60
                       st.success("FaceNet comparison completed!")
                       st.metric(
                           "Cosine Similarity",
                           "{:.4f}".format(similarity)
                       )

                       st.session_state.face_similarity = similarity

                       if similarity >= FACE_MATCH_THRESHOLD:
                           st.session_state.face_match_status = "MATCH"
                           st.success(
                               "FACE MATCH: Passport face and live face match."
                           )

                           # STEP 6A: PASSPORT-DETAILS WATCHLIST
                           st.divider()
                           st.subheader(
                               "Step 6: Passport Details Watchlist Check"
                           )

                           mrz_data = (
                               st.session_state.document_result or {}
                           ).get("mrz", {})

                           try:
                               passport_watchlist_result = (
                                   run_passport_watchlist_check(mrz_data)
                               )
                               st.session_state.passport_watchlist_result = (
                                   passport_watchlist_result
                               )

                               if passport_watchlist_result.get("found") is True:
                                   st.warning(
                                       "Possible passport-details watchlist "
                                       "match found."
                                   )
                                   st.write(
                                       "**Match type:**",
                                       passport_watchlist_result.get("match_type")
                                   )
                                   st.write(
                                       "**Matched record:**",
                                       passport_watchlist_result.get(
                                           "matched_record"
                                       )
                                   )
                               elif passport_watchlist_result.get("found") is False:
                                   st.success(
                                       "No passport-details watchlist match found."
                                   )
                               else:
                                   st.warning(
                                       "Passport-details watchlist result "
                                       "needs manual review."
                                   )

                           except Exception as passport_watchlist_error:
                               st.session_state.passport_watchlist_result = {
                                   "found": None,
                                   "error": str(passport_watchlist_error)
                               }
                               st.error(
                                   "Passport-details watchlist check failed."
                               )
                               st.exception(passport_watchlist_error)

                           # STEP 6B: FACE WATCHLIST
                           st.divider()
                           st.subheader("Step 7: Face Watchlist Check")

                           try:
                               face_watchlist_result = (
                                   run_face_watchlist_check(
                                       live_face_path,
                                       facenet_python
                                   )
                               )
                               st.session_state.face_watchlist_result = (
                                   face_watchlist_result
                               )

                               face_status = face_watchlist_result.get("status")

                               if face_status == "POSSIBLE_MATCH":
                                   st.warning(
                                       "Possible face-watchlist match found."
                                   )
                                   st.write(
                                       "**Matched code:**",
                                       face_watchlist_result.get("matched_code")
                                   )
                                   st.write(
                                       "**Matched name:**",
                                       face_watchlist_result.get("matched_name")
                                   )
                                   if face_watchlist_result.get("similarity") is not None:
                                       st.write(
                                           "**Similarity:**",
                                           "{:.4f}".format(
                                               face_watchlist_result["similarity"]
                                           )
                                       )

                               elif face_status == "NO_MATCH":
                                   st.success("No face-watchlist match found.")
                                   if face_watchlist_result.get("similarity") is not None:
                                       st.write(
                                           "**Highest similarity:**",
                                           "{:.4f}".format(
                                               face_watchlist_result["similarity"]
                                           )
                                       )

                               elif face_status == "NO_RECORDS":
                                   st.warning(
                                       "The face watchlist database has no "
                                       "enrolled records. Manual review is required."
                                   )

                           except Exception as face_watchlist_error:
                               st.session_state.face_watchlist_result = {
                                   "status": "ERROR",
                                   "error": str(face_watchlist_error)
                               }
                               st.error("Face watchlist check failed.")
                               st.exception(face_watchlist_error)

                           # STEP 8: FINAL DECISION
                           from decision_engine.final_decision import (
                               make_final_decision
                           )

                           final_decision = make_final_decision(
                               document_status=st.session_state.document_status,
                               liveness_result=st.session_state.liveness_result,
                               face_match_status=st.session_state.face_match_status,
                               passport_watchlist_result=(
                                   st.session_state.passport_watchlist_result
                               ),
                               face_watchlist_result=(
                                   st.session_state.face_watchlist_result
                               )
                           )

                           st.session_state.final_status = (
                               final_decision["status"]
                           )
                           st.session_state.final_reason = (
                               final_decision["reason"]
                           )

                       else:
                           st.session_state.face_match_status = "MISMATCH"
                           st.error(
                               "FACE MISMATCH: Passport face and live face "
                               "do not match. Watchlist checks were skipped."
                           )

                   else:
                       st.session_state.face_match_status = "ERROR"
                       st.error(
                           "Could not retrieve the FaceNet similarity score."
                       )
                       if facenet_output.strip():
                           st.text(facenet_output)

           except Exception as error:
               if st.session_state.face_match_status is None:
                   st.session_state.face_match_status = "ERROR"
               st.error("Face matching could not be completed.")
               st.exception(error)

           finally:
               # Delete images only after both watchlist checks have finished.
               for temporary_path in [
                   passport_face_temp_path,
                   live_face_path
               ]:
                   if temporary_path and os.path.exists(temporary_path):
                       try:
                           os.remove(temporary_path)
                       except OSError as cleanup_error:
                           st.warning(
                               "Could not delete temporary file: "
                               + str(cleanup_error)
                           )

               st.session_state.live_face_path = None

       elif st.session_state.liveness_result == "LIVE CANDIDATE":
           st.error(
               "Liveness passed, but the captured live face image "
               "could not be found. Face matching and watchlist checks "
               "were skipped."
           )
           st.session_state.face_match_status = "ERROR"

           if os.path.exists(live_face_path):
               try:
                   os.remove(live_face_path)
               except OSError:
                   pass

           st.session_state.live_face_path = None

       else:
           st.info(
               "Face matching and watchlist checks are skipped because "
               "liveness did not return LIVE CANDIDATE."
           )

           if os.path.exists(live_face_path):
               try:
                   os.remove(live_face_path)
               except OSError:
                   pass

           st.session_state.live_face_path = None
    except Exception as error:

        st.session_state.liveness_result = "ERROR"

        st.error("Could not start the liveness program.")
        st.exception(error)


# --------------------------------------------------
# 10. DISPLAY LIVENESS RESULT
# --------------------------------------------------

liveness_result = st.session_state.liveness_result

if liveness_result:

    st.divider()
    st.subheader("Liveness Verification Result")

    if liveness_result == "LIVE CANDIDATE":

        st.success(
            "Live candidate detected. Liveness verification passed."
        )

    elif liveness_result == "SPOOF SUSPECTED":

        st.error(
            "Spoof suspected. Liveness verification failed."
        )

    elif liveness_result == "INCONCLUSIVE":

        st.warning(
            "Liveness result is inconclusive. "
            "Verification cannot proceed."
        )

    else:

        st.error(
            f"Liveness verification result: {liveness_result}"
        )



# --------------------------------------------------
# 11. FINAL VERIFICATION SUMMARY + HISTORY SAVING
# --------------------------------------------------

st.divider()
st.header("Verification Summary")

st.write(
    "**Document verification:**",
    st.session_state.document_status
)

st.write(
    "**Passport face extraction:**",
    st.session_state.passport_face_status
)

st.write(
    "**Liveness verification:**",
    st.session_state.liveness_result or "NOT_STARTED"
)

st.write(
    "**Passport-to-live face matching:**",
    st.session_state.face_match_status or "NOT_STARTED"
)

if st.session_state.face_similarity is not None:
    st.write(
        "**Passport-to-live similarity:**",
        "{:.4f}".format(st.session_state.face_similarity)
    )

if st.session_state.passport_watchlist_result is not None:
    passport_result = st.session_state.passport_watchlist_result

    if passport_result.get("found") is True:
        st.write("**Passport-details watchlist:** POSSIBLE MATCH")

    elif passport_result.get("found") is False:
        st.write("**Passport-details watchlist:** NO MATCH")

    else:
        st.write("**Passport-details watchlist:** MANUAL REVIEW")

if st.session_state.face_watchlist_result is not None:
    face_result = st.session_state.face_watchlist_result

    face_status = face_result.get("status", "ERROR")

    st.write(
        "**Face watchlist:**",
        face_status.replace("_", " ")
    )


# ----------------------------------------------
# CALCULATE FINAL DECISION
# ----------------------------------------------

from decision_engine.final_decision import make_final_decision

document_status = st.session_state.document_status
liveness_result = st.session_state.liveness_result
passport_face_status = st.session_state.passport_face_status

# Save a record when:
# 1. Document verification has failed or requires review.
# 2. Passport face extraction has failed.
# 3. Liveness verification has produced a result.

screening_completed = (
    document_status not in ("NOT_STARTED",)
    and (
        document_status != "PASSED"
        or passport_face_status == "FAILED"
        or liveness_result is not None
    )
)

if screening_completed:

    final_decision = make_final_decision(
        document_status=document_status,
        liveness_result=liveness_result,
        face_match_status=st.session_state.face_match_status,
        passport_watchlist_result=(
            st.session_state.passport_watchlist_result
        ),
        face_watchlist_result=(
            st.session_state.face_watchlist_result
        )
    )

    st.session_state.final_status = final_decision["status"]
    st.session_state.final_reason = final_decision["reason"]

    st.divider()
    st.subheader("Final Verification Decision")

    if final_decision["status"] == "VERIFIED":
        st.success(final_decision["status"])

    elif final_decision["status"] == "WATCHLIST ALERT":
        st.error(final_decision["status"])

    elif final_decision["status"] == "MANUAL REVIEW":
        st.warning(final_decision["status"])

    else:
        st.error(final_decision["status"])

    st.write(final_decision["reason"])

    # ------------------------------------------
    # SAVE SCREENING HISTORY
    # ------------------------------------------

    try:

        from watchlist.screening_history import (
            initialize_history_database,
            save_screening_event
        )

        initialize_history_database()

        document_result = st.session_state.document_result or {}

        mrz_data = document_result.get("mrz") or {}

        inserted = save_screening_event(
            attempt_id=st.session_state.screening_attempt_id,
            mrz_data=mrz_data,
            final_status=final_decision["status"],
            reason=final_decision["reason"],
            passport_watchlist_result=(
                st.session_state.passport_watchlist_result
            ),
            face_watchlist_result=(
                st.session_state.face_watchlist_result
            ),
            face_similarity=st.session_state.face_similarity
        )

        if inserted:
            st.success("Screening record saved to passenger history.")

    except Exception as history_error:

        st.error("Could not save the screening history.")
        st.exception(history_error)

else:

    st.info(
        "Complete document and liveness verification "
        "to obtain the final verification decision."
    )


# --------------------------------------------------
# 12. NEXT PERSON
# --------------------------------------------------

if uploaded_file is not None:
    st.divider()
    st.caption(
        "When this passenger's screening is complete, or if you want to "
        "abandon the current attempt, select Next Person to clear the "
        "current passenger and upload a new passport."
    )

    if st.button(
        "Next Person",
        key="next_person_{}".format(
            st.session_state.passenger_session_id
        ),
        type="primary"
    ):
        reset_passenger_session()
        st.rerun()
