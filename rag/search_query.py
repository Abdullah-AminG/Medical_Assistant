"""Conservative lexical fallback, independent of the LLM; no personal demographics."""
import re
from privacy import scrub_query, find_identifiers

STOP=set('explain what does do is are the a an of about relation relationship between and or using published medical research studies study literature evidence provide give me please references reference citation citations pubmed paper papers copy message test tell scientific say on in for with effect effects link association how can you findings review systematic'.split())

def fallback_query(text):
    if find_identifiers(text) or re.search(r'\b(?:i have|my symptoms|my age|years?[- ]old|my name|i take)\b',text,re.I):
        return ''
    words=re.findall(r'[a-z][a-z-]+',scrub_query(text,limit=500).lower())
    return ' '.join(w for w in words if w not in STOP)[:160]


def external_query(query):
    """Use both concepts in an explicit A-and-B question, not just the first term."""
    q=fallback_query(query) or scrub_query(query)
    # Recognize a common abbreviation without inventing citations.
    if re.search(r'\bvestibular migraine\b',q,re.I) and re.search(r'persistent postural[- ]perceptual dizziness|\bpppd\b',q,re.I):
        return '"vestibular migraine" AND ("persistent postural perceptual dizziness" OR "persistent postural-perceptual dizziness" OR PPPD)'
    return q
