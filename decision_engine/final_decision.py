
def make_final_decision(
    document_status,
    liveness_result,
    face_match_status,
    passport_watchlist_result=None,
    face_watchlist_result=None
):
    """
    Combines document, liveness, face matching and watchlist results.
    Returns the final verification status and a reason.
    """

    # 1. Document verification must pass.
    if document_status != "PASSED":
        if document_status == "MANUAL_REVIEW":
            return {
                "status": "MANUAL REVIEW",
                "reason": "Document verification requires manual review."
            }

        return {
            "status": "VERIFICATION FAILED",
            "reason": "Document verification did not pass."
        }

    # 2. Liveness must identify a live candidate.
    if liveness_result == "INCONCLUSIVE":
        return {
            "status": "MANUAL REVIEW",
            "reason": "Liveness result is inconclusive."
        }

    if liveness_result == "SPOOF SUSPECTED":
        return {
            "status": "VERIFICATION FAILED",
            "reason": "Possible spoof detected."
        }

    if liveness_result != "LIVE CANDIDATE":
        return {
            "status": "MANUAL REVIEW",
            "reason": "Liveness verification is incomplete."
        }

    # 3. Passport face and webcam face must match.
    if face_match_status == "MISMATCH":
        return {
            "status": "VERIFICATION FAILED",
            "reason": "Passport face and live face do not match."
        }

    if face_match_status != "MATCH":
        return {
            "status": "MANUAL REVIEW",
            "reason": "Face matching is incomplete."
        }

    # 4. Both watchlist checks must have results.
    if passport_watchlist_result is None or face_watchlist_result is None:
        return {
            "status": "MANUAL REVIEW",
            "reason": "One or both watchlist checks are incomplete."
        }

    # 5. A match in either watchlist triggers an alert.
    passport_found = passport_watchlist_result.get("found")

    face_status = face_watchlist_result.get("status")

    if passport_found is True or face_status == "POSSIBLE_MATCH":
        return {
            "status": "WATCHLIST ALERT",
            "reason": "A possible watchlist match was found."
        }

    # 6. Only two successful negative checks can verify the person.
    if passport_found is False and face_status == "NO_MATCH":
        return {
            "status": "VERIFIED",
            "reason": "Both watchlist checks completed with no match."
        }

    # NO_RECORDS, errors and unexpected results must not verify anyone.
    return {
        "status": "MANUAL REVIEW",
        "reason": "A watchlist check could not confirm a clear result."
    }
