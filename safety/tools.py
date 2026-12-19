"""Local safety tool: no network or model calls."""
from langchain_core.tools import tool
from safety.red_flags import detect_red_flags

@tool
def screen_symptoms(symptoms: str) -> list[dict]:
    """Check synthetic patient symptom text for emergency or urgent warning signs. Return rule matches; absence does not establish safety."""
    return detect_red_flags(symptoms)
