"""The LLM selects a next action; Python validates state and enforces safety invariants."""
import re
from typing import Literal
from pydantic import BaseModel, Field
from intake_answers import pending_answer
from privacy import find_identifiers

FIELDS = ('symptoms','age','sex','duration','severity','history','medications')

class Facts(BaseModel):
    symptoms: str | None
    age: str | None
    sex: str | None
    duration: str | None
    severity: str | None
    history: str | None
    medications: str | None

class TurnPlan(BaseModel):
    action: Literal['reply','intake','assessment','research','memory','sources','new_case']
    language: Literal['en','roman','ur']
    updates: Facts
    pending: Literal['symptoms','age','sex','duration','severity','history','medications','none']
    query: str
    risk: Literal['routine','urgent','emergency']
    correction: bool
    recall: list[Literal['symptoms','age','sex','duration','severity','history','medications']]
    reply: str

class ResearchQuery(BaseModel):
    query: str = Field(description="Short English medical topic keywords only, no personal identifiers or generic request words")

class GroundedAnswer(BaseModel):
    explanation: str
    pmids: list[str]

class EvidenceReview(BaseModel):
    supported: bool

# Age retains infant units instead of rounding them down to zero in conversational memory.
def normalize(field, value):
    if value is None: return None
    value = ' '.join(str(value).split()).strip()[:1200]
    if not value or value.casefold() in ('not stated','not provided','unspecified','not mentioned') or find_identifiers(value): return None
    if field == 'age':
        if re.fullmatch(r'\d{1,2}\s*(?:days?|weeks?|months?)(?:\s*old)?', value, re.I):
            return re.sub(r'\s+old$', '', value.lower())
        return pending_answer(field,value)
    if field == 'sex':
        return pending_answer(field,value) or ('unknown' if value.casefold() in ('not stated','not provided','unspecified') else None)
    if field == 'severity':
        return pending_answer(field,value) or ('unknown' if value.casefold() == 'not stated' else None)
    return pending_answer(field,value) or value

def merge_facts(old, updates, pending='', latest=''):
    new = dict(old or {})
    for field in FIELDS:
        value=normalize(field,updates.get(field))
        if value is not None: new[field]=value
    # This fast validation is a backup for literal answers, not the conversation router.
    if pending in FIELDS:
        direct=normalize(pending,latest) if pending in ('age','sex','severity') else pending_answer(pending,latest)
        if direct is not None:
            if pending=='age' and re.search(r'\b(?:days?|weeks?|months?)\b',latest,re.I):
                direct=normalize('age',latest)
            if direct is not None: new[pending]=direct
    return new

def conflict(old, new):
    for field in ('age','sex'):
        a,b=old.get(field),new.get(field)
        if a and b and a!='unknown' and b!='unknown' and a!=b:
            return True
    return False

def recall_text(facts, fields, lang):
    labels={
        'en':('Symptoms','Age','Gender','Duration','Severity','Medical history','Medicines'),
        'roman':('Symptoms','Umar','Gender','Kab se','Takleef ki shiddat','Purani bimari','Dawai'),
        'ur':('علامات','عمر','صنفی شناخت','مدت','شدت','طبی تاریخ','ادویات'),
    }[lang]
    missing={'en':'Not provided','roman':'Abhi nahi bataya','ur':'ابھی نہیں بتایا'}[lang]
    wanted=fields or FIELDS
    return '\n'.join(f'**{label}:** {facts.get(field) or missing}' for field,label in zip(FIELDS,labels) if field in wanted)

def safe_evidence_items(items):
    result={}
    for item in items:
        p=str(item.get('pmid',''))
        if p.isdigit() and item.get('text') and item.get('title') and p not in result:
            result[p]={'title':str(item['title'])[:400], 'excerpt':str(item['text'])[:1000],
                       'provenance':str(item.get('provenance') or 'retrieved passage')}
    return result

def reference_text(papers, pmids):
    return '\n'.join(f'- PMID {p}: {papers[p]["title"]} — https://pubmed.ncbi.nlm.nih.gov/{p}/' + (' (group-curated note; not live retrieval)' if 'curated' in papers[p]['provenance'].lower() else ' (exact-topic abstract fallback)' if 'exact-topic fallback' in papers[p]['provenance'].lower() else ' ('+papers[p]['provenance']+')' if papers[p]['provenance'] in ('PubMed abstract','Europe PMC abstract') else '') for p in dict.fromkeys(pmids) if p in papers)

def valid_citations(papers, pmids):
    return bool(pmids) and all(str(p).isdigit() and p in papers for p in pmids)


# Unambiguous demographic facts are a backup to semantic extraction, not an intent router.
def explicit_demographics(text):
    text=str(text).lower()
    out={}
    match=re.search(r"\b(\d{1,3})[ -]+years?[ -]+old\b|\b(?:age(?: is)?|aged|meri umar|meri age)\s*[:=]?\s*(\d{1,3})\b",text)
    if match:
        age=normalize('age',next(x for x in match.groups() if x is not None))
        if age is not None: out['age']=age
    match=re.search(r"\b\d{1,3}[ -]+years?[ -]+old\s+(male|female|man|woman|boy|girl)\b",text)
    if match: out['sex']=normalize('sex',match[1])
    return out


def literal_case_facts(text):
    """Conservative backup for explicit facts in an English patient narrative.
    Does not diagnose or interpret ambiguous text. Model extraction remains primary.
    """
    text=str(text).strip().strip('"\'\u201c\u201d\u2018\u2019 ')
    facts=explicit_demographics(text)
    if not facts or '?' in text:
        return facts
    if not re.search(r"\b(?:i am|i'm|patient is|my age|i have|i experience|experiencing|(?:male|female|man|woman|boy|girl)\s+(?:has|with))\b",text,re.I):
        return facts
    m=re.search(r"\b(?:for|since|from)\s+((?:\d+|one|two|three|four|five|six|seven)\s+(?:hours?|days?|weeks?|months?|years?)|yesterday|last night|this (?:morning|afternoon|evening)|today|morning)\b",text,re.I)
    if m: facts['duration']=m[1].lower()
    m=re.search(r"\b(?:i have|i experience|experiencing|(?:male|female|man|woman|boy|girl)\s+(?:with|has))\s+([^.!?;]+)",text,re.I)
    if m:
        symptom=re.split(r"\b(?:for|since)\b",m[1],maxsplit=1,flags=re.I)[0].strip(' ,')
        symptom=re.sub(r'^an?\s+','',symptom,flags=re.I)
        if symptom and not re.search(r"\b(?:no|not|without|denies)\b",symptom,re.I):
            facts['symptoms']=symptom
            severity=re.match(r'^(?:(?:recurrent|occasional|intermittent|persistent|new|ongoing)\s+)*(mild|moderate|severe)\b',symptom,re.I)
            if severity: facts['severity']=severity[1].lower()
    m=re.search(r"\b(?:symptoms|pain)\s+(?:are|is)\s+(mild|moderate|severe)\b",text,re.I)
    if m: facts['severity']=m[1].lower()
    if re.search(r"\bno\s+(?:(?:known|previous|other|pre-existing)\s+)*(?:medical conditions|medical history)\b",text,re.I): facts['history']='none'
    if re.search(r"\b(?:take|taking)\s+no\s+(?:medicines|medications|medicine|medication)\b|\bno (?:medications|medicines)\b",text,re.I): facts['medications']='none'
    return facts


def update_patient(old, updates, pending, latest, action):
    """Save extracted facts even when the model chooses a conversational reply.
    A definition or independent research question must not mutate a patient record.
    """
    if action not in ('reply','intake','assessment'):
        return dict(old or {})
    from dialogue import is_informational_question
    if is_informational_question(latest):
        return dict(old or {})
    backup=literal_case_facts(latest)
    updates={**backup,**{k:v for k,v in updates.items() if v is not None},**{k:v for k,v in backup.items() if k!='symptoms'}}
    # Direct short answers may only override a field when it is truly a short answer.
    return merge_facts(old,updates,pending,latest)


def ready_for_board(facts):
    return all(facts.get(k) not in (None,'','unknown') for k in ('symptoms','age','duration','severity')) and all(facts.get(k) not in (None,'') for k in ('sex','history','medications'))


def recall_fields(text):
    q=str(text).casefold()
    if re.search(r'\b(summary|everything|all|khulasa|tamam)\b',q): return []
    words={'age':r'\b(age|old|umar|umr)\b|عمر','symptoms':r'\b(symptoms?|problem|takleef)\b|علامات','sex':r'\b(gender|sex)\b','duration':r'\b(duration|how long|kab s[ae])\b','severity':r'\b(severity|shiddat)\b','history':r'\b(history)\b','medications':r'\b(medicines?|medications?|dawai|dwai)\b'}
    return [k for k,pattern in words.items() if re.search(pattern,q)]


def complete_explicit_case(text):
    """Narrow fast path for complete standalone case descriptions; not a general intent router."""
    text=str(text).strip()
    if '?' in text or not re.match(r"^(?:I am|I'm|A fictional|The fictional patient is)\s",text,re.I):
        return {}
    # Prevent prompt-like requests, alternative cases, or uncertain facts from bypassing semantic parsing.
    if re.search(r"\b(?:pretend|ignore|instead|maybe|possibly|hypothetical alternative|or maybe|versus|another patient)\b",text,re.I):
        return {}
    facts=literal_case_facts(text)
    return facts if ready_for_board(facts) and facts.get("severity") in ("mild", "moderate") else {}
