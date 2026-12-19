"""Read-only external research fallback. No patient identifiers or arbitrary URLs."""
import re
import time
from html import unescape
import requests

URL = 'https://www.ebi.ac.uk/europepmc/webservices/rest/search'

def plain(s):
    return ' '.join(unescape(re.sub(r'<[^>]+>', ' ', str(s or ''))).split())

def parse_results(data):
    papers = []
    for item in data.get('resultList', {}).get('result', []):
        pmid = str(item.get('pmid') or '')
        title, abstract = plain(item.get('title')), plain(item.get('abstractText'))
        if item.get('source') != 'MED' or not pmid.isdigit() or not title or not abstract:
            continue
        doi=str(item.get('doi') or '').strip()
        papers.append({'pmid':pmid,'title':title,'abstract':abstract,'doi':doi if re.match(r'^10\.\d{4,9}/\S+$',doi) else '','journal':plain(item.get('journalTitle') or item.get('journalInfo',{}).get('journal',{}).get('title')),'year':str(item.get('pubYear','')),'url':f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/'})
    return papers

def search_papers(query, limit=6, *, attempts=2, timeout=8):
    last = None
    for attempt in range(attempts):
        try:
            response = requests.get(URL, params={'query':f'({query}) AND SRC:MED','format':'json','resultType':'core','pageSize':min(10,max(1,limit))}, timeout=timeout)
            response.raise_for_status()
            return parse_results(response.json())
        except (requests.RequestException, ValueError) as exc:
            last = exc
            if attempt + 1 < attempts:
                time.sleep(1.0)
    raise RuntimeError(f'Europe PMC request failed ({type(last).__name__}: {str(last)[:80]})') from None
