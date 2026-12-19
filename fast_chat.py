"""Narrow, safe fast paths. Unclear or personal requests still use the planner."""
import re
from dialogue import is_informational_question

_GREET = re.compile(r'(?:hi|h[ei]ll?o|hlo|hey|salam|assalamualaikum|assalam o alaikum|good morning|good afternoon|good evening)(?:\s*[,!]?[ ]*(?:how are you|how r u|hwo are you))?', re.I)

def greeting(text, lang):
    if not _GREET.fullmatch(text.strip().rstrip('?!., ')):
        return None
    return {'en':'Hello! How can I help you today?', 'roman':'Salam! Aaj main aapki kya madad kar sakta hoon?', 'ur':'سلام! آج میں آپ کی کیا مدد کر سکتا ہوں؟'}.get(lang, 'Hello! How can I help you today?')

def general_question(text):
    # Conservative: do not bypass the patient planner for advice, instructions,
    # personal symptoms, third-party cases, or ambiguous follow-ups.
    return is_informational_question(text) and not re.search(r'\b(?:should|treat|take|dose|dosage|kill|suicide|overdose|hurt|child|father|mother|friend|wife|husband|son|daughter)\b',text,re.I)
