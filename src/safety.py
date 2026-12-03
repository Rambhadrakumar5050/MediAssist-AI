# ============================================================
# Medical Chatbot Safety Module
# ============================================================

# Terms that may indicate a medical emergency.
# This is intentionally conservative.
EMERGENCY_TERMS = [
    "chest pain",
    "severe chest pain",
    "difficulty breathing",
    "can't breathe",
    "cannot breathe",
    "trouble breathing",
    "shortness of breath",
    "unconscious",
    "passed out",
    "stroke",
    "heart attack",
    "severe bleeding",
    "heavy bleeding",
    "suicide",
    "suicidal",
    "overdose",
    "seizure",
]


# ============================================================
# Emergency Detection
# ============================================================

def check_emergency(query):
    """
    Check whether the user's question contains
    a term associated with a possible emergency.

    Returns:
        True  -> possible emergency
        False -> no emergency term detected
    """

    if not isinstance(query, str):
        return False

    query = query.lower().strip()

    for term in EMERGENCY_TERMS:
        if term in query:
            return True

    return False


# ============================================================
# General Medical Disclaimer
# ============================================================

def safety_message():
    """
    Return the standard medical disclaimer.
    """

    return (
        "This information is for educational purposes only "
        "and is not a substitute for professional medical "
        "advice, diagnosis, or treatment."
    )


# ============================================================
# Emergency Message
# ============================================================

def emergency_message():
    """
    Return the message shown when a possible emergency
    is detected.
    """

    return (
        "This may describe a medical emergency. "
        "Please seek immediate medical attention or "
        "contact your local emergency service. "
        "Do not rely on this chatbot for emergency "
        "medical guidance."
    )