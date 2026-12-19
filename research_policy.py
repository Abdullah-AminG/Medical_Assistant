"""Small routing and output checks; medical interpretation remains with the LLM."""
import re

_LITERATURE = re.compile(r'\b(?:research|pubmed|europe\s*pmc|stud(?:y|ies)|literature|citations?|references?|pmids?|doi|published\s+(?:papers?|evidence)|scientific\s+evidence|papers?)\b|\b(?:tehqeeq|tahqeeq|hawal[ae])\b|تحقیق|حوالے', re.I)


def research_requested(text):
    """Explicit evidence requests must not silently become unsupported plain chat."""
    text=str(text or '').strip()
    if re.fullmatch(r'(?:what (?:is|are)|define)\s+(?:research|pubmed|europe\s*pmc|citations?|references?|pmids?|doi)\s*[?!.]?',text,re.I):
        return False
    return bool(_LITERATURE.search(text))


def grounded_text(text):
    """References are rendered by the application from retrieved metadata, not model prose."""
    text = str(text or '').strip()
    return bool(text) and not re.search(r'https?://|\b(?:PMID|DOI)\s*[:#]?\s*\d|\b10\.\d{4,9}/|\[\d+(?:\s*[,–-]\s*\d+)*\]', text, re.I)


def clean_reference(ref):
    p = str(ref.get('pmid', ''))
    title = ' '.join(str(ref.get('title') or '').split()).strip('-* ')
    if not p.isdigit() or not title:
        return None
    return {'pmid': p, 'title': title, 'url': f'https://pubmed.ncbi.nlm.nih.gov/{p}/', 'provenance': str(ref.get('provenance') or 'retrieved passage')}


def evidence_reading(papers, limit=4):
    """Only metadata from actual retrieval, not a generated research conclusion."""
    return [r for p, item in papers.items() if (r := clean_reference({'pmid':p, **item}))][:limit]
