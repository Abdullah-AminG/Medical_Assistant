"""Conservative distinction between medical definitions and actual symptom reports."""
import re

_INFO_START = re.compile(r"^\s*(?:what\s+(?:is|are|was|does|do)\b|what'?s\b|who\s+(?:is|are)\b|define\b|definition\s+of\b|meaning\s+of\b|explain\b|tell\s+me\s+about\b|describe\b|how\s+(?:does|do)\b|why\s+(?:does|do|is|are)\b|(?:kya|kia)\s+(?:hota|hoti|hai|ha)\b|(?:.+\s)?(?:kya|kia)\s+(?:hota\s+)?(?:hai|ha|hota\s+hai)\s*[?؟]?\s*$)", re.I)
_PERSONAL = re.compile(r"\b(?:i|i'm|im|i've|ive|my|me|mine|mujhe|mujay|mjy|mera|meri|mere|patient|he|she|his|her|him|have|having|has|feel|feeling|suffering|since|started|am|is\s+having)\b|\u0645\u062c\u06be\u06d2|\u0645\u06cc\u0631\u0627|\u0645\u06cc\u0631\u06cc", re.I)


def is_informational_question(text):
    text = str(text or "").strip()
    if not text or len(text.split()) > 14:
        return False
    if not (_INFO_START.search(text) and (text.endswith(("?", "\u061f")) or len(text.split()) <= 8)):
        return False
    return not _PERSONAL.search(re.sub(r"\b(?:tell|show|give)\s+me\b", "", text, flags=re.I))
