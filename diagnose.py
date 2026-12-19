"""Live diagnostic: finds out WHY the medical board returns a partial assessment.
Run:  .venv/bin/python diagnose.py      (keys are never printed)"""
import time, traceback
import config
from langchain_core.messages import HumanMessage, SystemMessage

def step(name, fn):
    t = time.time()
    try:
        out = fn()
        print(f"[PASS] {name} ({time.time()-t:.1f}s) {out or ''}")
        return True
    except Exception as exc:
        status = getattr(exc, 'status_code', None) or getattr(getattr(exc, '__cause__', None), 'status_code', None)
        cause = exc.__cause__ or exc
        print(f"[FAIL] {name} ({time.time()-t:.1f}s) {type(exc).__name__} HTTP={status}: {str(cause)[:300]}")
        return False

print('Provider:', config.LLM_PROVIDER, '| model:', config.GROQ_MODEL, '| GROQ key set:', bool(config.GROQ_API_KEY))

def plain():
    from llm import get_llm
    r = get_llm().invoke([HumanMessage(content='Reply with the single word: ok')])
    return 'reply=' + str(r.content)[:30]

def structured():
    from llm import structured_call
    from state import SpecialistOpinion
    r = structured_call(SpecialistOpinion, [SystemMessage(content='You are a General Physician in a fictional educational board. At most two common possibilities, cautious, no PMIDs.'),
        HumanMessage(content='Age: 22; Sex: male. Symptoms: stomach cramps. Duration: since this morning; Severity: mild. History: none. Medications: none. Evidence: none.')])
    return f'{len(r.conditions)} condition(s)'

def pubmed():
    import requests
    r = requests.get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi', params={'db': 'pubmed', 'term': 'abdominal cramps', 'retmax': 1, 'retmode': 'json'}, timeout=15)
    r.raise_for_status(); return 'HTTP ' + str(r.status_code)

def europepmc():
    import requests
    r = requests.get('https://www.ebi.ac.uk/europepmc/webservices/rest/search', params={'query': 'abdominal cramps', 'format': 'json', 'pageSize': 1}, timeout=15)
    r.raise_for_status(); return 'HTTP ' + str(r.status_code)

def mcp():
    from agents.research import retrieve_shared
    r = retrieve_shared('abdominal cramps', True, 3)
    return f"{len(r.get('items', []))} items; warnings={r.get('warnings')}"

def board():
    from board import assess
    f = {'symptoms': 'stomach cramps', 'age': '22', 'sex': 'male', 'duration': 'since this morning', 'severity': 'mild', 'history': 'none', 'medications': 'none'}
    rep = assess(f, 'abdominal cramps', 'en')['report']
    return f"board_complete={rep.get('board_complete')} critiques={rep.get('critique_count')} supervisor_llm={rep.get('supervisor_llm_used')} review={rep.get('review_status')} warnings={rep.get('warnings')}"


def research_like_mcp():
    """Runs PubMed + Europe PMC exactly as the MCP server does (same stripped environment) and shows the REAL error."""
    import subprocess, sys, json
    from tools.mcp_client import _server_env
    code = ("import json\nfrom rag.pubmed import search_papers, fetch_papers\nfrom rag.europe_pmc import search_papers as ep\nout={}\n"
            "try: out['pubmed']=len(fetch_papers(search_papers('abdominal cramps',3,attempts=1,timeout=12),attempts=1,timeout=12))\n"
            "except Exception as e: out['pubmed']='FAIL '+str(e)[:200]\n"
            "try: out['europepmc']=len(ep('abdominal cramps',attempts=1,timeout=12))\n"
            "except Exception as e: out['europepmc']='FAIL '+str(e)[:200]\nprint(json.dumps(out))")
    env = _server_env(); env['PUBMED_API_KEY'] = config.PUBMED_API_KEY or ''; env['PUBMED_EMAIL'] = config.PUBMED_EMAIL or ''
    r = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=90, cwd=str(config.ROOT))
    return (r.stdout.strip() or r.stderr.strip()[-300:])


def schemas():
    """Each board schema separately, so the one that causes OutputParserException is visible."""
    from llm import structured_call
    from state import CompactCritique, SupervisorSummary, SpecialistOpinion
    from rag.reflection import Review
    import logging
    results = []
    for name, schema, text in [
        ('SpecialistOpinion', SpecialistOpinion, 'Fictional case: 22 y/o male, mild stomach cramps since this morning. Give at most two common possibilities, no PMIDs.'),
        ('CompactCritique', CompactCritique, 'Fictional case: mild stomach cramps. Own finding index 0: gastroenteritis. Critique in under 35 words; keep_indices [0].'),
        ('SupervisorSummary', SupervisorSummary, 'Fictional case: mild stomach cramps in a 22 y/o male. Summarise: up to 3 common possibilities, agreement, disagreement, uncertainty, urgency, rationale, two next steps.'),
        ('Review', Review, 'No candidates supported. Return an empty findings list.'),
    ]:
        try:
            structured_call(schema, [HumanMessage(content=text)]); results.append(name + ' OK')
        except Exception as exc:
            results.append(name + ' FAIL(' + type(exc.__cause__ or exc).__name__ + ': ' + str(exc.__cause__ or exc)[:160].replace(chr(10), ' ') + ')')
    return ' | '.join(results)

ok = step('1 Groq plain call', plain)
if ok:
    step('2 Groq structured output (what specialists use)', structured)
    step('2b Each board schema', schemas)
step('3 PubMed reachable', pubmed)
step('4 Europe PMC reachable', europepmc)
step('4b PubMed + Europe PMC inside MCP-style environment', research_like_mcp)
step('5 MCP research server + retrieval', mcp)
if ok:
    step('6 Full medical board run', board)
print('\nTip: wait ~1 minute after using the app before running this, otherwise the shared Groq token limit can make steps fail.')
print('\nSend this whole output back (no keys are included).')
