"""Lightweight guard against REAL personal identifiers being sent to external services.

The project is for fictional cases only. This module cannot prove a case is fictional; it only
catches obvious identifiers (email, phone, national-ID-like numbers, "my name is ...") so the
text is not forwarded to the LLM / PubMed / LangSmith. It is a safety net, not a privacy guarantee.
"""
import re

_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    # 13-digit Pakistani CNIC (with or without dashes) and generic long digit runs / phone numbers
    "national_id": re.compile(r"\b\d{5}-?\d{7}-?\d\b"),
    "phone": re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)\d{3,4}[\s-]?\d{4}(?!\d)"),
    "name_statement": re.compile(r"\b(?:my\s+name\s+is|i\s+am\s+called|mera\s+naam|mera\s+nam|mera\s+name)\s+[A-Za-z\u0600-\u06ff]{2,}", re.I),
    "address": re.compile(r"\b(?:house|flat|street|st\.|road|block)\s*(?:no\.?|#)?\s*\d+\b", re.I),
}

TEXT = {
    "en": "Please do not share real names, phone numbers, emails, ID numbers or addresses. Describe a fictional patient instead, for example “a 45-year-old man with a headache”.",
    "roman": "Meherbani karke asli naam, phone number, email, ID number ya address share na karein. Iske bajaye fictional patient batayein, maslan “45 saal ka mard jisay sar dard hai”.",
    "ur": "براہِ کرم اصل نام، فون نمبر، ای میل، شناختی نمبر یا پتہ شیئر نہ کریں۔ اس کے بجائے فرضی مریض بتائیں، مثلاً “۴۵ سالہ مرد جسے سر درد ہے”۔",
}


def find_identifiers(text):
    """Return the sorted list of identifier KINDS found (never the values themselves)."""
    text = str(text or "")
    found = {kind for kind, pattern in _PATTERNS.items() if pattern.search(text)}
    # Plain ages / durations such as "25" or "2 days" must never look like a phone number.
    return sorted(found)


def privacy_message(lang):
    return TEXT.get(lang, TEXT["en"])


def scrub_query(query, limit=160):
    """Remove anything identifier-like from a model-generated search query before it leaves the machine."""
    text = str(query or "")
    for pattern in _PATTERNS.values():
        text = pattern.sub(" ", text)
    text = re.sub(r"[^\w\s()\"'-]", " ", text)
    return " ".join(text.split())[:limit]
