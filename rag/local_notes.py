"""Small, transparent fallback over the existing group-curated reading notes.
These are paraphrased notes, not freshly fetched or clinically verified papers.
Used only for a patient's educational reading, not to decide urgency.
"""
import json
import re
from pathlib import Path

_STOP = set('the and with for from have has had this that patient symptoms symptom mild moderate severe days day weeks week years year months month previous medical conditions condition history medicines medicine no none stated unknown not reported two one three since taking occasional experiencing experience recurring'.split())


def terms(text):
    return {w.rstrip('s') for w in re.findall(r'[a-z]{4,}', str(text).lower()) if w not in _STOP}


def related_notes(case, limit=2):
    query = terms(' '.join([str(case.get('symptoms_text','')), *map(str, case.get('symptoms',[])), *map(str, case.get('search_keywords',[]))]))
    if not query:
        return []
    try:
        notes = json.loads((Path(__file__).resolve().parents[1]/'data'/'curated_notes.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    matches=[]
    for note in notes:
        if not str(note.get('pmid','')).isdigit():
            continue
        title_terms = terms(note.get('title',''))
        hits = query & terms(note.get('title','')+' '+note.get('abstract',''))
        if len(hits) < 2 and not any(len(t)>=6 for t in query & title_terms):
            continue
        matches.append((len(hits), len(query & title_terms), note))
    matches.sort(key=lambda x:(x[0], x[1]), reverse=True)
    return [dict(n, url='https://pubmed.ncbi.nlm.nih.gov/'+n['pmid']+'/', matched_terms=sorted(query & terms(n['title']+' '+n['abstract']))) for _,_,n in matches[:limit]]


def literature_notes(query):
    """Offline corpus search independent of the vector index; strict topic filter at caller."""
    try:
        notes = json.loads((Path(__file__).resolve().parents[1]/'data'/'curated_notes.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    return [dict(n, text=n['abstract'], provenance='group-curated note') for n in notes if str(n.get('pmid','')).isdigit() and n.get('abstract') and n.get('title')]
