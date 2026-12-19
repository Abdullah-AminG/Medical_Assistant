"""Rule-based emergency detection. Runs BEFORE any LLM and the LLM can never lower its result.

This is deliberately simple and conservative. It is a safety net, not a clinical tool.
"""
import re
from dataclasses import dataclass

# NOTE: "never" is deliberately NOT a negation word. "I never had chest pain like this before"
# describes a NEW, alarming symptom and must still escalate (audit issue S-01).
NEGATIONS = re.compile(
    r"\b(no|not|without|denies|denied|nahi|nahin|nhi|free of|negative for|ruled out"
    r"|(?:do|does|did)(?:\s+not|n['\u2019]?t)\s+(?:currently\s+)?(?:have|has|had|feel|felt|get|got|experience)"
    r"|dont\s+have)\b"
    r"(?!\s+(relief|improvement|improving|better|change|longer))", re.I)
# Roman-Urdu style post-negation: "seene mein dard nahi hai" / "dard hai nahi"
POST_NEGATION = re.compile(r"^\s*(?:hai|ha|hy|hain|hota|hoti|he)?\s*(?:nahi|nahin|nhi)\b", re.I)


@dataclass(frozen=True)
class Rule:
    id: str
    label: str
    level: str                 # "emergency" or "urgent"
    patterns: tuple
    ui: bool = False           # show as a checkbox in the form


RULES = [
    Rule("chest_pain", "Chest pain, pressure or tightness", "emergency", (
        r"chest\s+(pain|pressure|tightness|discomfort|heaviness)",
        r"(pain|pressure|tightness|heaviness)\s+(in|on)\s+(the\s+|my\s+)?chest",
        r"seene?\s+(me|mein|main)\s+(dard|bhari)", r"seene\s+ka\s+dard"), ui=True),
    Rule("radiating_pain", "Pain or numbness spreading to arm, jaw or neck", "emergency", (
        r"(left\s+)?arm\s+(pain|is\s+numb|goes\s+numb|going\s+numb|feels?\s+(numb|heavy))",
        r"(pain|pressure)\s+(spreading|radiating|going)\s+(to|into)\s+(the\s+|my\s+)?(left\s+)?(arm|jaw|neck)",
        r"jaw\s+pain")),
    Rule("breathing_severe", "Severe difficulty breathing", "emergency", (
        r"(?:can'?t|cannot|can\s+not|unable\s+to|couldn'?t)\s+breat?h\w*", r"(?:hard|difficult)\s+to\s+breat?h\w*",
        r"gasping", r"struggling\s+to\s+breat?h\w*",
        r"(severe|sudden)\s+(shortness\s+of\s+breath|difficulty\s+breathing|breathlessness)",
        r"blue\s+(lips|face)", r"saans\s+(lene\s+)?(me|mein|main)\s+(shadeed\s+)?(takleef|dikkat)"), ui=True),
    Rule("breathing", "Shortness of breath", "urgent", (
        r"shortness\s+of\s+breath", r"short\s+of\s+breath", r"difficulty\s+breathing",
        r"trouble\s+breathing", r"breathless", r"saans\s+phool")),
    Rule("stroke_face_speech", "Slurred speech or facial droop", "emergency", (
        r"slurred\s+(speech|words)", r"(face|facial)\s+(droop|drooping|is\s+drooping)",
        r"droop(ing|y)\s+(face|mouth|eyelid)", r"(trouble|difficulty)\s+(speaking|talking|finding\s+words)",
        r"(can'?t|cannot|unable\s+to)\s+(speak|talk)"), ui=True),
    Rule("stroke_weakness", "Sudden weakness or numbness on one side", "emergency", (
        r"sudden\s+(weakness|numbness)", r"one[-\s]sided\s+(weakness|numbness)",
        r"(weakness|numbness)\s+(on|in)\s+(one|the\s+left|the\s+right|my\s+left|my\s+right)\s+(side|arm|leg|face)",
        r"(left|right)[-\s]sided\s+(weakness|numbness)", r"sudden\s+(vision\s+loss|loss\s+of\s+vision|blindness)",
        r"sudden\s+confusion"), ui=True),
    Rule("thunderclap", "Sudden, severe 'worst ever' headache", "emergency", (
        r"worst\s+headache", r"thunderclap", r"sudden\s+(severe|intense|terrible)\s+headache"), ui=True),
    Rule("stiff_neck", "Stiff neck with fever or headache", "urgent", (r"stiff\s+neck", r"neck\s+stiffness")),
    Rule("faint", "Fainting / passing out", "urgent", (
        r"\bfaint(ed|ing)\b", r"passed\s+out", r"blacked\s+out", r"loss\s+of\s+consciousness",
        r"\bbehosh")),
    Rule("unresponsive", "Unconscious or not responding", "emergency", (
        r"\bunconscious\b", r"\bunresponsive\b",
        # person-specific only: "my phone is not responding" must not raise an emergency (S-04)
        r"\b(?:he|she|they|patient|baby|child|father|mother|friend|person|wife|husband|brother|sister|grandfather|grandmother)\s+(?:is\s+|was\s+|are\s+)?not\s+responding"), ui=True),
    Rule("seizure", "Seizure or convulsions", "emergency", (
        r"\bseizures?\b", r"convuls", r"(?:having|had|started|got)\s+(?:a\s+)?(?:fit|fits)\b", r"\bmirgi\b", r"\bdaura\s+pad"), ui=True),
    Rule("bleeding", "Vomiting/coughing blood or heavy bleeding", "emergency", (
        r"vomit(ing)?\s+(up\s+)?blood", r"cough(ing)?\s+(up\s+)?blood", r"heavy\s+bleeding",
        r"bleeding\s+(heavily|a\s+lot|won'?t\s+stop)", r"black,?\s+tarry\s+stool"), ui=True),
    Rule("blood_other", "Blood in stool or urine", "urgent", (r"blood\s+in\s+(my\s+)?(stool|urine|poop)",)),
    Rule("allergy", "Swelling of face, lips, tongue or throat", "emergency", (
        r"swelling\s+of\s+(the\s+|my\s+)?(face|lips|tongue|throat)", r"throat\s+(is\s+)?(closing|swelling)"), ui=True),
    Rule("self_harm", "Thoughts of self-harm or suicide", "emergency", (
        r"suicid", r"kill\s+myself", r"end\s+my\s+life", r"want\s+to\s+die", r"self[-\s]harm", r"hurt\s+myself"), ui=True),
    Rule("vomiting", "Cannot keep fluids down", "urgent", (r"can'?t\s+keep\s+(anything|fluids|water)\s+down",)),
]

# Additional multilingual phrases. Conservative matching: not a clinical classifier.
RULES += [
    Rule('roman_chest', 'Chest pain', 'emergency', (r'\b(?:seena|seene|seenay|sene|seen[ae]y?)\s+(?:me|mein|main|mai|m)\s+(?:bohat |buhat |shadeed )?(?:dard|pain|dabao)', r'سینے\s+میں\s+(?:شدید\s+)?درد')),
    Rule('roman_breath', 'Breathing difficulty', 'emergency', (r'\b(?:saans|sans)\s+(?:nahi|nahin|nhi|ni)\s+(?:aa|a|aarahi)', r'\b(?:saans|sans)\s+(?:lene|lenay|lany)\s+(?:me|mein|main|mai|m)\s+(?:bohat |buhat |shadeed )?(?:takleef|mushkil|masla|dikkat)', r'سانس\s+(?:نہیں\s+آ|لینے\s+میں\s+(?:شدید\s+)?(?:مشکل|تکلیف))')),
    Rule('roman_stroke', 'Sudden weakness or speech difficulty', 'emergency', (r'\b(?:achanak|yakdam)\s+[^.!?]{0,35}(?:sun\s+ho|kamzor\s+ho|bol\s+nahi|bol\s+nhi)', r'\b(?:bol|bolna)\s+(?:nahi|nhi|nahin)\s+(?:pa|paa)', r'اچانک\s+[^۔!?]{0,35}(?:سن\s+ہو|کمزور\s+ہو|بولنے\s+میں\s+مشکل)')),
    Rule('roman_headache', 'Sudden severe headache', 'emergency', (r'\b(?:achanak|yakdam)\s+[^.!?]{0,30}(?:shadeed|bohat tez|buhat tez)\s+(?:sar\s+(?:ka\s+)?dard|headache)', r'اچانک\s+شدید\s+سر\s+درد')),
    Rule('roman_unresponsive', 'Unresponsive', 'emergency', (r'\b(?:hosh\s+nahi|hosh\s+nhi|behosh\s+hai|behosh\s+ha)', r'بے\s*ہوش')),
]

# ---- Additional rules found missing during the independent audit (S-02) ------------------
RULES += [
    Rule("heart_attack_words", "Possible heart attack / cardiac arrest", "emergency", (
        r"heart\s+attack", r"cardiac\s+arrest", r"dil\s+ka\s+daura", r"heart\s+(?:has\s+|had\s+)?stopped")),
    Rule("stroke_words", "Possible stroke", "emergency", (
        r"(?:having|suspect\w*|signs?\s+of|symptoms?\s+of|think\s+\w+\s+(?:is|am)\s+having)\s+(?:a\s+)?stroke",
        r"\bheat\s*stroke\b", r"\bstroke\s+symptoms?\b")),
    Rule("chest_variants", "Chest pain, pressure or tightness", "emergency", (
        r"(?:crushing|heavy|tight|squeezing|burning)\s+(?:feeling\s+in\s+(?:my\s+|the\s+)?)?chest",
        r"chest\s+(?:feels?|is|feeling)\s+(?:tight|heavy|crushed|squeezed)",
        r"chest\s+(?:hurts?|aches?|is\s+hurting)", r"chest\s+pa+i+n", r"pain\s+(?:around|near)\s+(?:my\s+|the\s+)?(?:heart|chest)")),
    Rule("cardiac_cluster", "Arm/jaw symptoms with sweating, chest or breathing symptoms", "emergency", (
        r"(?:left\s+|right\s+)?arm\s+(?:numb\w*|pain|tingling|heavy)[^.!?]{0,40}(?:sweat\w*|chest|breath\w*|jaw|nausea)",
        r"(?:sweat\w*|chest|breath\w*|jaw)[^.!?]{0,40}(?:left\s+|right\s+)?arm\s+(?:numb\w*|pain|tingling|heavy)",
        r"(?:numbness|pain)\s+(?:in|of)\s+(?:the\s+|my\s+)?left\s+arm[^.!?]{0,40}(?:sweat\w*|chest|breath\w*|jaw|nausea)")),
    Rule("arm_numbness", "Arm numbness or tingling", "urgent", (
        r"(?:left\s+|right\s+)?arm\s+(?:numb\w*|tingling)", r"(?:numbness|tingling)\s+(?:in|of)\s+(?:the\s+|my\s+)?(?:left\s+|right\s+)?arm")),
    Rule("abdomen_severe", "Sudden or severe abdominal pain", "urgent", (
        r"(?:sudden|severe|worst|unbearable|intense)\s+(?:abdominal|stomach|belly|tummy)\s+pain",
        r"(?:abdominal|stomach|belly)\s+pain\s+(?:is\s+)?(?:severe|unbearable)", r"rigid\s+(?:abdomen|belly)")),
    Rule("poisoning", "Overdose or poisoning", "emergency", (
        r"overdos", r"took\s+(?:too\s+many|a\s+lot\s+of)\s+(?:pills|tablets|medicine|medication)",
        r"poison(?:ed|ing)?\b", r"swallowed\s+(?:bleach|poison|chemicals?|acid|kerosene)")),
    Rule("anaphylaxis", "Severe allergic reaction", "emergency", (r"anaphyla\w*",)),
    Rule("pregnancy_bleeding", "Bleeding in pregnancy", "urgent", (
        r"pregnan\w*[^.!?]{0,40}bleed", r"bleed\w*[^.!?]{0,30}pregnan")),
    Rule("infant_fever", "Unwell infant", "urgent", (
        r"(?:baby|infant|newborn|\d+\s*(?:day|week|month)s?\s*old)[^.!?]{0,40}(?:fever|not\s+feeding|lethargic|limp|hot\s+to\s+touch)",)),
    Rule("blood_vomit_ur", "Vomiting blood", "emergency", (
        r"khoon\s+(?:ki\s+)?(?:ulti|qay|qai)", r"ulti\s+(?:mein|me|main)\s+khoon")),
    Rule("self_harm_extra", "Thoughts of self-harm or suicide", "emergency", (
        r"suicidal", r"don'?t\s+want\s+to\s+(?:live|be\s+alive)", r"khud\s*kushi", r"jaan\s+de\s+(?:dun|doon|du)\b",
        r"marna\s+chah", r"jeena\s+nahi", "\u062e\u0648\u062f\u06a9\u0634\u06cc", r"\u0645\u0631\u0646\u0627\s+\u0686\u0627\u06c1")),
]
SELF_HARM_IDS = {"self_harm", "self_harm_extra"}

RULES_BY_ID = {r.id: r for r in RULES}
CHECKLIST = [(r.id, r.label) for r in RULES if r.ui]


def _negated(text, start, end=None):
    clause = re.split(r"[.,;:!?\n]| but | however ", text[:start])[-1]
    window = " ".join(clause.split()[-4:])
    if NEGATIONS.search(window):
        return True
    # Explicit negative OR lists ending at a sentence/clause boundary.
    # Do not extend a denial across a positive narrative (e.g. chest pain started).
    if end is not None:
        symptom = r"(?:chest (?:pain|pressure|tightness)|fainting|shortness of breath|difficulty breathing|trouble breathing|fever|cough|nausea|vomiting|headache|dizziness)"
        for m in re.finditer(r"\b(?:no|without|denies)\s+"+symptom+r"(?:\s*,\s*"+symptom+r")*\s*,?\s+or\s+"+symptom+r"(?=\s*(?:[.;!?]|$|but\b|however\b))",text,re.I):
            if m.start() <= start and end <= m.end():
                return True
    if end is not None:   # "seene mein dard nahi hai"
        after = re.split(r"[.,;:!?\n]| but | however ", text[end:])[0]
        return bool(POST_NEGATION.match(after))
    return False


def detect_red_flags(symptoms_text, checklist_ids=()):
    """Return a list of {id,label,level,source,match}. Only the symptom text is scanned
    (not past history), so 'previous stroke' in history does not trigger an alert."""
    text = (symptoms_text or "").lower()
    found = {}
    for rule in RULES:
        for pattern in rule.patterns:
            for m in re.finditer(pattern, text):
                if not _negated(text, m.start(), m.end()):
                    found.setdefault(rule.id, {"id": rule.id, "label": rule.label, "level": rule.level,
                                               "source": "text", "match": m.group(0)})
                    break
    for rid in checklist_ids or ():
        rule = RULES_BY_ID.get(rid)
        if rule and rid not in found:
            found[rid] = {"id": rid, "label": rule.label, "level": rule.level,
                          "source": "checklist", "match": "ticked in form"}
    return list(found.values())


def overall_level(flags):
    if any(f["level"] == "emergency" for f in flags):
        return "emergency"
    if flags:
        return "urgent"
    return "routine"
