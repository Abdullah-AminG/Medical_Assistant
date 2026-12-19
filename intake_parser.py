"""Deterministic reading of free-text intake answers (English and Roman Urdu).

The model is not relied on for this: whatever the patient says is parsed here, so an answered
question is never asked again.
"""
import re

_NUM = r"\d{1,3}|aik|ek|do|teen|tin|char|chaar|paanch|panch|one|two|three|four|five|six|seven|kuch|kai|a few|few|a couple of"
_UNIT = r"ghant[ae]y?|ghanton|hours?|hrs?|din|dino|dinon|days?|haft[aey]h?|hafton|weeks?|mahin[aey]|mahino|months?|saal|years?"
_DURATION = [
    rf"\b(?:{_NUM})\s*(?:{_UNIT})\b(?!\s*(?:ka\b|ki\b|kay\b|ke\b|old\b))",
    r"\b(?:since |from )?(?:yesterday|last night|this (?:morning|afternoon|evening|week)|today)\b",
    r"\b(?:(?:aaj|aj|kal)\s+)?(?:subah|subha|dopahar|shaam|sham|raat)\s+(?:se|sa)\b",
    r"\b(?:aaj|aj|kal|parson|bachpan)\s+(?:se|sa)\b",
    r"\b(?:hafte|haftay|mahine) bhar\b",
    r"\bkabhi[\s-]+kabhi\b",
]
_NEGATED = re.compile(r"\b(?:no|not|without|denies|nahi|nahin|nhi|ni)\b", re.I)
_LOCATIONS = (
    ("abdominal", r"\b(?:pait|paet|stomach|abdomen|abdominal|belly|tummy)\b|\bpet\s+(?:mein|me|ma|ka|dard)\b"),
    ("chest", r"\b(?:chest|seen[aey]y?)\b"),
    ("head", r"\b(?:sar|head)\b|\bsir\s+(?:mein|me|ma|dard)\b"),
    ("lower back", r"\b(?:kamar|back pain|lower back)\b"),
    ("leg", r"\b(?:taang\w*|tang\w* (?:mein|me|ma)|pindli\w*|legs?|calf|calves)\b"),
    ("throat", r"\b(?:gala|galay|gale|throat)\b"),
    ("joint", r"\b(?:jor|joron|joints?)\b"),
)
_SYMPTOMS = (
    ("cramps", r"\b(?:cramps?|marore?r?|aenthan)\b"),
    ("pain", r"\b(?:pain|ache|aching|dard)\b"),
    ("headache", r"\b(?:headache|migraine)\b|\b(?:sar|sir)\s*(?:mein |me |ma )?dard\b"),
    ("fever", r"\b(?:fever|bukh?h?aar|bukhar)\b"),
    ("cough", r"\b(?:cough\w*|khansi)\b"),
    ("vomiting", r"\b(?:vomit\w*|ulti\w*)\b"),
    ("nausea", r"\b(?:nausea|nauseous|matli)\b"),
    ("dizziness", r"\b(?:dizz\w*|chakkar)\b"),
    ("diarrhoea", r"\b(?:diarr?h\w*|dast|loose motions?)\b"),
    ("weakness", r"\b(?:weakness|kamzori|fatigue|thakan)\b"),
    ("flu or cold", r"\b(?:flu|zukam|nazla)\b"),
    ("rash or itching", r"\b(?:rash|itch\w*|kharish)\b"),
    ("swelling", r"\b(?:swelling|soojan|sojan)\b"),
    ("burning", r"\b(?:burning|jalan)\b"),
    ("bloating", r"\b(?:bloating|gas)\b"),
    ("constipation", r"\b(?:constipation|qabz)\b"),
    ("upset stomach", r"\bpait kharab\b"),
    ("sore throat", r"\b(?:sore throat|gala kharab)\b"),
)
FRUSTRATION = re.compile(r"\b(?:baqwas|bakwas|bakwaas|pagal|faltu|useless|nonsense|stupid|kya yaar|phir se)\b", re.I)


def _clauses(text):
    return [c for c in re.split(r"[,.;!\n]|\b(?:aur|and|or|but|lekin|magar)\b", text) if c.strip()]


def duration_of(text):
    for pattern in _DURATION:
        m = re.search(pattern, text, re.I)
        if m:
            return re.sub(r'^(?:since|from) ', '', m[0].strip().lower())
    return None


def location_of(text):
    for clause in _clauses(text):
        if _NEGATED.search(clause):
            continue
        for name, pattern in _LOCATIONS:
            if re.search(pattern, clause, re.I):
                return name
    return None


def symptoms_of(text):
    """Symptoms the person says they have (negated clauses such as 'bukhar nahi' are ignored)."""
    found = []
    for clause in _clauses(text):
        if _NEGATED.search(clause):
            continue
        for name, pattern in _SYMPTOMS:
            if name not in found and re.search(pattern, clause, re.I):
                found.append(name)
    if not found:
        return None
    place = location_of(text)
    if "headache" in found and "pain" in found:
        found.remove("pain")
    if place:
        found = [f"{place} {s}" if s in ("pain", "cramps") else s for s in found]
    return ", ".join(found)


def needs_location(symptoms):
    return any(part.strip() in ("pain", "cramps") for part in str(symptoms or "").split(","))


def age_of(text, pending):
    patterns = [r"\b(\d{1,3})\s*(?:saal|sal)\s+(?:ka|ki|kay|ke)\b", r"\b(\d{1,3})[\s-]*(?:years?|yrs?)[\s-]*old\b",
                r"\b(?:meri |my )?(?:umar|umr|age)\s*(?:is|hai|ha|:|=)?\s*(\d{1,3})\b"]
    if pending == "age":
        patterns.append(r"^\s*(\d{1,3})\s*(?:saal|sal|years?|yrs?)?\s*(?:hai|ha)?[.!]?\s*$")
    for pattern in patterns:
        m = re.search(pattern, text, re.I)
        if m and 0 < int(m[1]) <= 120:
            return str(int(m[1]))
    return None


def sex_of(text, pending):
    m = re.search(r"\b(female|male|woman|girl|boy|mard|aurat|larka|larki|ladka|ladki)\b", text, re.I)
    if not m and pending == "sex":
        m = re.fullmatch(r"\s*(m|f|man|other)\s*[.!]?", text, re.I)
    if not m:
        return None
    word = m[1].lower()
    if word == "other":
        return "other"
    return "female" if word in ("female", "woman", "girl", "aurat", "larki", "ladki", "f") else "male"


def severity_of(text, pending):
    low = text.lower()
    m = re.search(r"\b(10|[1-9])\s*/\s*10\b", low) or re.search(r"\b10\s+(?:mein|me|ma)\s+se\s+(10|[1-9])\b", low)
    if not m and pending == "severity":
        m = re.fullmatch(r"\s*(10|[1-9])\s*", low)
    if m:
        score = int(m[1])
        return "mild" if score <= 3 else "moderate" if score <= 6 else "severe"
    if re.search(r"\b(?:zyada|ziada|ziyada)\s+(?:nahi|nahin|nhi)\b|\bnot (?:very )?severe\b", low):
        return "mild"
    if re.search(r"\b(?:moderate|darmiyan\w*|normal sa)\b", low):
        return "moderate"
    if re.search(r"\b(?:severe|shadeed|shadid|tez)\b|(?<!se )\b(?:zyada|ziada|ziyada)\b", low):
        return "severe"
    if re.search(r"\b(?:mild|halk[aei]\w*|thora|thoda|slight)\b", low) or (pending == "severity" and re.search(r"\bkam\b", low)) or low.strip() == "kam":
        return "mild"
    return None


_NONE_WORDS = {"no", "none", "nope", "nil", "nahi", "nhi", "nahin", "ni", "koi nahi", "koi nhi", "kuch nahi", "kuch nhi",
               "no no", "nahi hai", "nhi ha", "nahi ha", "nhi hai", "n/a"}


def history_and_medicines(text, pending):
    out = {}
    if re.search(r"\b(?:bimari|beemari)\s+(?:nahi|nahin|nhi|ni)\b|\bno\s+(?:(?:known|previous|past|other)\s+)*(?:medical )?(?:history|conditions?|illness)\b", text, re.I):
        out["history"] = "none"
    if re.search(r"\b(?:dawai|dwai|dawa|medicine)\s+(?:\w+\s+)?(?:nahi|nahin|nhi|ni)\b|\bno\s+(?:medicines?|medications?)\b", text, re.I):
        out["medications"] = "none"
    if pending in ("history", "medications") and pending not in out:
        if text.strip().lower().rstrip(".!") in _NONE_WORDS:
            out[pending] = "none"
    return out


def read_answer(text, pending):
    """Every patient fact that can be read from this message."""
    facts = dict(history_and_medicines(text, pending))
    for key, value in (("symptoms", symptoms_of(text)), ("age", age_of(text, pending)), ("sex", sex_of(text, pending)),
                       ("duration", duration_of(text)), ("severity", severity_of(text, pending))):
        if value:
            facts[key] = value
    # "22 saal" given as the age must not also be stored as the duration.
    if pending == "age" and facts.get("age") and re.fullmatch(rf"{facts['age']}\s*(?:saal|years?)", facts.get("duration", "")):
        del facts["duration"]
    return facts
