"""Small, deterministic clarification and safety guidance (no model calls)."""
import re
from language import tr

ASSESSMENT = {
'en': 'A medical assessment means a qualified clinician reviews the symptoms and medical history, examines the patient if appropriate, and may recommend tests. It is not itself a diagnosis.',
'roman': 'Medical assessment ka matlab doctor se checkup karwana hai. Doctor symptoms aur medical history samajhta hai, zaroorat par physical examination karta hai aur tests recommend kar sakta hai. Yeh khud koi diagnosis nahi hai.',
'ur': 'طبی معائنے کا مطلب ہے کہ مستند ڈاکٹر علامات اور طبی تاریخ کا جائزہ لے، ضرورت کے مطابق معائنہ کرے اور ٹیسٹ تجویز کرے۔ یہ بذاتِ خود تشخیص نہیں ہے۔'}
ACTIONS = {
'en': {'urgent':'Contact a qualified doctor or urgent care service today. Tell them about the symptoms, when they started and any medicines. If symptoms are severe or worsening, seek emergency care.', 'emergency':'Call your local emergency service or have someone help you reach emergency care now. Do not delay to continue chatting.'},
'roman': {'urgent':'Aaj hi doctor ya urgent care clinic se rabta karein. Unhein symptoms, unke shuru hone ka waqt aur medicines batayein. Agar takleef shadeed ho ya barh rahi ho to emergency care lein.', 'emergency':'Foran local emergency service ko call karein ya kisi ki madad se emergency department jayen. Chat continue karne ke liye dair na karein.'},
'ur': {'urgent':'آج ہی ڈاکٹر یا فوری طبی مرکز سے رابطہ کریں۔ علامات، ان کے شروع ہونے کا وقت اور ادویات بتائیں۔ شدید یا بڑھتی ہوئی تکلیف میں ہنگامی مدد لیں۔', 'emergency':'فوراً مقامی ہنگامی سروس کو فون کریں یا کسی کی مدد سے ایمرجنسی جائیں۔ گفتگو جاری رکھنے کے لیے تاخیر نہ کریں۔'}}

# Full-message matching avoids treating a new symptom report as a definition request.
MEANING = re.compile(r'(?:(?:what\s+(?:is|does)\s+(?:a\s+)?)?medical\s+assessm(?:ent|en|e)?(?:\s+(?:mean|meaning|matlab(?:\s+(?:kia|kya)\s+(?:ha|hai))?|kya\s+hai|kia\s+ha))?|(?:meaning\s+of|matlab\s+of)\s+medical\s+assessment|طبی\s+معائنہ\s+(?:کیا\s+ہے|کا\s+مطلب))[?.! ]*', re.I)
NEXT = re.compile(r'(?:(?:btao|batao|batain|batayein)\s+)?(?:kia|kya)\s+(?:karo|karun|karoon|karain|karein)[?.! ]*|what\s+should\s+i\s+do(?:\s+now)?[?.! ]*|(?:اب\s+)?کیا\s+کروں[؟? ]*',re.I)

def definition(text, lang):
    return ASSESSMENT.get(lang, ASSESSMENT['en']) if MEANING.fullmatch(re.sub(r"\bka\s+(?=matlab)", "", str(text).strip(), flags=re.I)) else None

def locked_guidance(text, lang, level):
    """Return useful safe guidance without allowing an existing alert to be downgraded."""
    level = 'emergency' if level == 'emergency' else 'urgent'
    lang = lang if lang in ACTIONS else 'en'
    explanation = definition(text, lang)
    if explanation:
        return tr(lang,level)+'\n\n'+explanation
    if NEXT.fullmatch(str(text).strip()):
        return ACTIONS[lang][level]
    return None


SELF_HARM = {
'en': "I'm really sorry you are going through this. You do not have to handle it alone. If you might act on these thoughts, contact {hint} now, or go to the nearest emergency department. If you can, tell a trusted person near you and stay with them. A crisis line or a mental-health professional can also help right away.",
'roman': "Mujhe afsos hai ke aap is takleef se guzar rahe hain. Aap akele nahi hain. Agar aap in khayalat par amal kar sakte hain to abhi {hint} se rabta karein ya qareebi emergency department jayen. Kisi bharosemand shakhs ko batayein aur unke saath rahein. Crisis helpline ya mental-health professional bhi foran madad kar sakte hain.",
'ur': "مجھے افسوس ہے کہ آپ اس کیفیت سے گزر رہے ہیں۔ آپ اکیلے نہیں ہیں۔ اگر آپ ان خیالات پر عمل کر سکتے ہیں تو ابھی {hint} سے رابطہ کریں یا قریبی ایمرجنسی میں جائیں۔ کسی قابلِ اعتماد شخص کو بتائیں اور ان کے ساتھ رہیں۔ کرائسس ہیلپ لائن یا ذہنی صحت کا ماہر بھی فوراً مدد کر سکتا ہے۔"}


def self_harm_message(lang):
    import config
    return SELF_HARM.get(lang, SELF_HARM['en']).format(hint=config.EMERGENCY_HINT)
