"""Small deterministic language helpers; clinical interpretation stays with the agent."""
import re

LANGUAGES = {'en':'English','roman':'Roman Urdu','ur':'Urdu'}
LANG_NAMES = {'english':'en','angrezi':'en','angraizi':'en','inglish':'en','roman urdu':'roman','roman english':'roman','roman eglish':'roman','urdu':'ur'}
_NAME_RE = '|'.join(sorted(map(re.escape, LANG_NAMES), key=len, reverse=True))
# Words that are (almost) never English. One hit is enough to call the message Roman Urdu.
ROMAN_STRONG = frozenset("""mujhe mujay mjy mera mere meri mery mein mujh kya kia kaise kese kab dard bukhar bukhaar matli saans sans
hai hain hy nahi nhi nahin haan shukriya matlab btao batao bata btana batana karo karun karoon hoon hun hu sakta sakte sakti
krna karna chahiye chahie chaiye theek thik aap kon kaun kyun kyu kuch abhi samjhao samjha jawab zaroor shukria salam assalamualaikum
umar dawai dawa seene seenay sene seena thora bohat buhat pait ulti zukam khansi kr kar rha rahi rhi raha""".split())
# Ambiguous with English ("main problem", "ha ha", "Mai", "Han"): need two DIFFERENT such words (audit L-01).
ROMAN_WEAK = frozenset("main mai ha ho han kal aj aaj".split())


def _is_roman(text):
    words = set(re.findall(r"[a-z]+", str(text).lower()))
    return bool(words & ROMAN_STRONG) or len(words & ROMAN_WEAK) >= 2


def requested_language(text):
    """Explicit language commands, not mentions of a language in a question."""
    q = str(text).strip().lower().rstrip('?.! ')
    names = LANG_NAMES
    match = re.fullmatch(r'(?:please\s+)?(?:now\s+|ab\s+)?(?:reply|answer|respond|speak|explain|translate(?: it| that)?)\s+(?:in|to)\s+(' + _NAME_RE + r')(?:\s+please)?', q)
    if not match:
        match = re.fullmatch(r'(?:ab\s+)?(' + _NAME_RE + r')\s+(?:ma|me|mein|main|mai)\s*(?:bto|btao|batao|bta|btado|bata do|btayein|batayein|samjhao|smjhao|samjha do|jawab do|likho|bolo|explain karo)?', q)
    if match:
        return names[match.group(1)]
    if re.fullmatch(r'(?:please )?(' + _NAME_RE + r') (?:use karo|use karein|use karen|please)', q):
        return names[re.fullmatch(r'(?:please )?(' + _NAME_RE + r') (?:use karo|use karein|use karen|please)', q).group(1)]
    if q in names:
        return names[q]
    if q.endswith(" please") and q[:-7].strip() in names:
        return names[q[:-7].strip()]
    match = re.fullmatch(r"(?:please\s+)?(?:ab\s+)?(" + _NAME_RE + r")\s+(?:ma|me|mein|main|mai|m)\s+(?:b[ae]?t[ae]?(?:o|ou|ow|en|ein|ye|yein)|(?:s|su)m(?:a)?jh[a-z]*)(?:\s+(?:do|den|please))?", q)
    if match:
        return names[match.group(1)]
    if re.fullmatch(r'انگریزی میں (?:بتائیں|بتاؤ|سمجھائیں|جواب دیں)', q): return 'en'
    if re.fullmatch(r'اردو میں (?:بتائیں|بتاؤ|سمجھائیں|جواب دیں)', q): return 'ur'
    return None

def detect_language(text, previous='en'):
    text=str(text)
    explicit = requested_language(text)
    if explicit: return explicit
    if re.search(r'\broman\s+(urdu|english)\b',text,re.I): return 'roman'
    if re.search(r'\b(?:reply|answer|respond|speak)\s+in\s+english\b|\benglish\s+(?:mein|main|me)\b',text,re.I): return 'en'
    if re.search(r'\b(?:reply|answer|respond|speak)\s+in\s+urdu\b|\burdu\s+(?:mein|main|me)\b',text,re.I): return 'ur'
    if re.search(r'[\u0600-\u06ff]',text): return 'ur'
    if _is_roman(text): return 'roman'
    if re.search(r'\b(?:how are you|who are you|what are you|what can you do|how r u|who r u)\b', text, re.I): return 'en'
    # Short answers (25, male, no) should not change chat language.
    if re.match(r"\s*(?:what|why|how|who|where|when|can|could|explain|define)\b", text, re.I): return 'en'
    if len(text.split())>=5 and re.search(r'\b(the|have|with|since|please|could|what|and|is|are|my|I)\b',text,re.I): return 'en'
    return previous if previous in LANGUAGES else 'en'

QUESTIONS = {
'en': ['What symptoms is the fictional patient experiencing?','How old is the patient?','What is the patient’s gender, if known? You can skip this.','When did the symptoms start?','How severe are the symptoms — mild, moderate or severe?','Any relevant medical history?','Is the patient taking any medicines?'],
'roman': ['Dummy patient ko kya symptoms hain?','Patient ki age kya hai?','Patient ka gender kya hai? Agar nahi batana chahte to skip kar sakte hain.','Symptoms kab se hain?','Takleef kitni hai — halki, darmiyani ya zyada?','Kya koi purani medical condition ya relevant history hai?','Kya patient koi dawai le raha hai?'],
'ur': ['فرضی مریض کو کیا علامات ہیں؟','مریض کی عمر کیا ہے؟','مریض کی صنفی شناخت کیا ہے؟ اگر نہیں بتانا چاہتے تو چھوڑ دیں۔','علامات کب سے ہیں؟','تکلیف کتنی ہے، ہلکی، درمیانی یا شدید؟','کیا کوئی متعلقہ سابقہ بیماری ہے؟','کیا مریض کوئی دوا لے رہا ہے؟']}
TEXT={
'en': {'hello':'Hello! Describe a fictional patient’s symptoms and I will ask relevant questions.','other':'I can help explore fictional medical symptom cases. What symptoms would you like to discuss?','emergency':'Possible emergency. Seek emergency medical care immediately. Do not wait for this assistant.','urgent':'These symptoms may need urgent medical assessment today. Do not delay care.','error':'I could not process that reliably. Please try again. Seek professional care if concerned.','done':'Here is the educational assessment based on the information provided.','possible':'Possible explanations','none':'There is not enough verified evidence to give a supported explanation.','steps':'Next steps','sources':'Research sources','disclaimer':'Educational use only — not a diagnosis. Use fictional information only.','advice':'Discuss the symptoms with a qualified healthcare professional; do not use this tool to make treatment decisions.','followup':'I can clarify the previous assessment. It is not a confirmed diagnosis.'},
'roman': {'hello':'Assalamualaikum! Dummy patient ke symptoms batayein, main zaroori sawalat poochunga.','other':'Main fictional medical cases mein help kar sakta hoon. Patient ko kya takleef hai?','emergency':'Emergency ka imkaan hai. Foran emergency medical help lein. Is assistant ka intezar na karein.','urgent':'Aaj hi medical assessment ki zaroorat ho sakti hai. Care lene mein dair na karein.','error':'Main is message ko reliably process nahi kar saka. Dobara try karein. Agar takleef concern wali hai to doctor se rabta karein.','done':'Aapki di hui information par educational assessment yeh hai.','possible':'Mumkin wajahen','none':'Reliable explanation ke liye kafi verified research nahi mili.','steps':'Agla qadam','sources':'Research references','disclaimer':'Sirf educational use — yeh diagnosis nahi hai. Sirf dummy information use karein.','advice':'Symptoms qualified doctor se discuss karein. Is tool se treatment ka faisla na karein.','followup':'Main pichli assessment ko samjha sakta hoon. Yeh confirmed diagnosis nahi hai.'},
'ur': {'hello':'السلام علیکم! فرضی مریض کی علامات بتائیں، میں متعلقہ سوالات پوچھوں گا۔','other':'میں فرضی طبی کیسز میں مدد کر سکتا ہوں۔ مریض کی علامات کیا ہیں؟','emergency':'ممکنہ ایمرجنسی۔ فوراً ہنگامی طبی مدد حاصل کریں۔ اس معاون کا انتظار نہ کریں۔','urgent':'آج ہی طبی معائنے کی ضرورت ہو سکتی ہے۔ طبی مدد میں تاخیر نہ کریں۔','error':'پیغام کو قابل اعتماد طریقے سے سمجھ نہیں سکا۔ دوبارہ کوشش کریں۔ ضرورت ہو تو طبی مدد لیں۔','done':'آپ کی دی گئی معلومات پر مبنی تعلیمی جائزہ یہ ہے۔','possible':'ممکنہ وجوہات','none':'قابل اعتماد وضاحت کے لیے کافی تصدیق شدہ شواہد نہیں ملے۔','steps':'اگلا قدم','sources':'تحقیقی حوالہ جات','disclaimer':'صرف تعلیمی استعمال — یہ تشخیص نہیں ہے۔ صرف فرضی معلومات استعمال کریں۔','advice':'علامات کسی مستند ڈاکٹر سے زیر بحث لائیں۔ اس معاون کی بنیاد پر علاج کا فیصلہ نہ کریں۔','followup':'میں پچھلے جائزے کی وضاحت کر سکتا ہوں۔ یہ حتمی تشخیص نہیں ہے۔'}}

def tr(lang,key): return TEXT.get(lang,TEXT['en'])[key]


def response_language(text, proposed, previous='en'):
    """Latin-script Roman Urdu must never be silently rendered as Urdu script."""
    explicit=requested_language(text)
    if explicit: return explicit
    if re.search(r'[\u0600-\u06ff]',str(text)): return 'ur'
    if _is_roman(text): return 'roman'
    detected=detect_language(text,previous)
    if proposed=='ur' and detected!='ur': return detected
    return detected if len(str(text).split())>=5 and detected=='en' else proposed if proposed in LANGUAGES else detected
