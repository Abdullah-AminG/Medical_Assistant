"""Recall user-provided facts without requiring medical literature or a model."""
import re


def recall_request(text):
    q = str(text).casefold().strip()
    return bool(re.fullmatch(r'(?:what (?:is|was) my age(?: and what symptoms did i tell you about)?|how old am i|what symptoms did i (?:tell you about|mention|report)|what did i tell you(?: about my symptoms)?|(?:meri|meri patient ki) (?:age|umar) (?:kia|kya|kitni) (?:ha|hai|thi)(?: (?:or|aur) (?:mujay|mujhe) (?:kia|kya) (?:problem|takleef) thi)?|(?:mere|meray) symptoms (?:kia|kya) (?:ha|hain|thay)|میری عمر کیا ہے|میں نے کیا علامات بتائی تھیں)[?.! ]*(?:copy test)?', q))


def recall_facts(facts, lang):
    labels = {'en':('Age','Symptoms','Gender','Duration','Severity','History','Medicines','No patient details have been recorded in this chat.'), 'roman':('Age','Symptoms','Gender','Duration','Takleef','Medical history','Dawai','Is chat mein patient ki information abhi save nahi hui.'), 'ur':('عمر','علامات','صنفی شناخت','مدت','شدت','طبی تاریخ','ادویات','اس گفتگو میں مریض کی معلومات درج نہیں ہیں۔')}[lang]
    values=[]
    for k,label in zip(('age','symptoms','sex','duration','severity','history','medications'),labels):
        if facts.get(k) is not None and facts.get(k) != '':
            values.append(f'- **{label}:** {facts[k]}')
    return '\n'.join(values) if values else labels[-1]
