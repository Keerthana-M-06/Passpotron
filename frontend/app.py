
import os
import sys
import cv2
import hashlib
import tempfile
import subprocess
import streamlit as st


# --------------------------------------------------
# 1. PROJECT PATH
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)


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
    "liveness_started": False
}

for key, value in default_values.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# 4. PASSPORT UPLOAD
# --------------------------------------------------

st.header("Step 1: Upload Passport")

uploaded_file = st.file_uploader(
    "Upload your passport image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    # Identify the uploaded file using its content
    current_signature = hashlib.sha256(file_bytes).hexdigest()

    # Reset previous results if a different passport is uploaded
    if current_signature != st.session_state.passport_signature:

        st.session_state.passport_signature = current_signature
        st.session_state.passport_file = file_bytes

        st.session_state.document_result = None
        st.session_state.document_status = "NOT_STARTED"

        st.session_state.passport_face = None
        st.session_state.passport_face_status = "NOT_STARTED"

        st.session_state.liveness_result = None
        st.session_state.liveness_started = False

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

                    st.stop()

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

                    st.stop()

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

                    st.stop()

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

       
       # ---------------------------------------------
       # FACENET FACE MATCHING
       # ---------------------------------------------

       if (
           st.session_state.liveness_result == "LIVE CANDIDATE"
           and os.path.isfile(live_face_path)
           and os.path.getsize(live_face_path) > 0
       ):

           st.subheader("Face Matching")

           passport_face_temp_path = None

           try:

               # Create a temporary file for the passport face.
               passport_face_temp = tempfile.NamedTemporaryFile(
                   delete=False,
                   suffix=".jpg"
               )

               passport_face_temp_path = passport_face_temp.name
               passport_face_temp.close()

               # Convert passport face from RGB to BGR.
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

               # FaceNet Python environment.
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

               # Execute FaceNet comparison.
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

               # Extract similarity score.
               if facenet_process.returncode != 0:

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

                   # Display the result only once.
                   if similarity is not None:

                       FACE_MATCH_THRESHOLD = 0.60

                       st.success(
                           "FaceNet comparison completed!"
                       )

                       st.metric(
                           "Cosine Similarity",
                           "{:.4f}".format(similarity)
                       )

                       if similarity >= FACE_MATCH_THRESHOLD:

                           st.success(
                               "FACE MATCH: Passport face and live face match."
                           )

                       else:

                           st.error(
                               "FACE MISMATCH: Passport face and live face do not match."
                           )

                   else:

                       st.error(
                           "Could not retrieve the FaceNet similarity score."
                       )

                       if facenet_output.strip():
                           st.text(facenet_output)

           except Exception as error:

               st.error("Face matching could not be completed.")
               st.exception(error)

           finally:

               # Delete temporary face images after comparison.
               for temporary_path in [
                   passport_face_temp_path,
                   live_face_path
               ]:

                   if temporary_path and os.path.exists(temporary_path):

                       try:
                           os.remove(temporary_path)

                       except OSError as cleanup_error:
                           st.warning(
                               f"Could not delete temporary file: {cleanup_error}"
                           )

               st.session_state.live_face_path = None

       elif st.session_state.liveness_result == "LIVE CANDIDATE":

           st.error(
               "Liveness passed, but the captured live face image "
               "could not be found."
           )

       else:

           st.info(
               "Face matching is skipped because liveness did not "
               "return LIVE CANDIDATE."
           )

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
# 11. CURRENT VERIFICATION SUMMARY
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
