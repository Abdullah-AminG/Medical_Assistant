"""Local-first corrective retrieval + bounded reflection, no paid search service."""
from rag.retrieval import retrieve_evidence
import re
import logging
import math
import unicodedata

import config
from rag.search_query import external_query

_STOP = frozenset("and or not the with from that this have has for are was were into over under after before about between during research studies study evidence published relationship association provide references review systematic effect effects role link related explain what does using medical scientific copy test pubmed literature papers paper references citation citations pmid".split())


def query_terms(query):
    """Content words of a keyword query (AND/OR operators and short or stop words removed)."""
    return [w for w in re.findall(r"[a-z][a-z-]{3,}", str(query).lower().replace("-", " ")) if w not in _STOP]


def normalize_topic(text):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", str(text)).lower()).split())

def joint_topic(query, item):
    q=normalize_topic(query)
    if "vestibular migraine" in q and ("persistent postural perceptual dizziness" in q or "pppd" in q):
        text=normalize_topic(str(item.get("title", ""))+" "+str(item.get("text", "")))
        return "vestibular migraine" in text and ("persistent postural perceptual dizziness" in text or bool(re.search(r"\bpppd\b",text)))
    return None

def lexical_support(query, item):
    """Cheap, deterministic relevance grade (CRAG-style): a passage must really mention the topic.

    Embedding distance alone accepts the nearest unrelated papers for a fake or very rare condition
    (audit R-03). Require that at least min(2, n) distinct query terms (5-letter stems) occur in the
    title/text of the retrieved passage.
    """
    joint=joint_topic(query,item)
    if joint is not None: return joint
    terms = {t[:5] for t in query_terms(query)}
    if not terms:
        return True
    haystack = (str(item.get("title", "")) + " " + str(item.get("text", ""))).lower()
    hits = sum(1 for t in terms if t in haystack)
    return hits >= max(min(2, len(terms)), math.ceil(len(terms) * 0.65))


def exact_topic_support(query,item):
    """Fallback only for retrieved records matching every significant query stem.
    No invented similarity score: fallback entries sort after vector hits.
    """
    joint=joint_topic(query,item)
    if joint is not None: return joint
    terms={w[:5] for w in query_terms(query.replace('-',' '))}
    haystack=(str(item.get('title',''))+' '+str(item.get('text',''))).lower()
    return bool(terms) and all(t in haystack for t in terms)


def lexical_records(query,records,source):
    out={}
    for item in records:
        p=str(item.get('pmid',''))
        if not p.isdigit() or not item.get('title') or not item.get('text') or not exact_topic_support(query,item): continue
        # 1.0 is an ordering sentinel, NOT a measured cosine distance.
        candidate={**item,'pmid':p,'url':f'https://pubmed.ncbi.nlm.nih.gov/{p}/','distance':1.0,'retrieval_mode':'exact-topic fallback','provenance':(item.get('provenance') or source)+'; exact-topic fallback (not vector-ranked)'}
        if p not in out or len(candidate['text'])>len(out[p]['text']): out[p]=candidate
    return list(out.values())


def external_index(query, store=None):
    from rag.europe_pmc import search_papers
    from rag import chunking, embeddings, vector_store
    papers = [dict(p,provenance='Europe PMC abstract') for p in search_papers(query)]
    try:
        store = store if store is not None else vector_store.get_store()
        chunks = chunking.chunk_papers([p for p in papers if not store.has_paper(p['pmid'])])
        if chunks:
            store.add_chunks(chunks, embeddings.create_embeddings([c['text'] for c in chunks]))
    except Exception as exc:
        logging.warning('Europe PMC indexing failed; abstracts retained: %s',type(exc).__name__)
    return [dict(p,text=p["abstract"]) for p in papers]


def search(query, online=True, top_k=4, store=None, prefer_live=False):
    query=' '.join(query.split())[:160]
    # Preserve all significant concepts in a compact query for external search.
    keywords = ' '.join(dict.fromkeys(query_terms(query))) or query
    attempts=[]; accepted={}; warnings=[]
    def collect(q, live, source):
        try:
            result=retrieve_evidence(q,online=live,top_k=top_k, **({"store": store} if store is not None else {}))
        except Exception as exc:
            logging.warning('Retrieval %s failed: %s',source,type(exc).__name__)
            attempts.append({'query':q,'retrieved':0,'accepted':0,'source':source})
            warnings.append(f'{source} retrieval unavailable ({type(exc).__name__}).')
            return
        near=[x for x in result.items if x['distance']<=config.CRAG_MAX_DISTANCE]
        good=[x for x in near if lexical_support(q,x)]
        attempts.append({'query':q,'retrieved':len(result.items),'accepted':len(good),'source':source,'rejected_off_topic':len(near)-len(good)})
        if result.warning: warnings.append(result.warning)
        for x in good:
            if x['pmid'] not in accepted or x['distance']<accepted[x['pmid']]['distance']:
                accepted[x['pmid']]=x
    collect(query,False,'local')
    if online and (prefer_live or len(accepted)<2):
        # Fetch real full abstracts once; do not repeatedly broaden to unrelated single concepts.
        live_query=external_query(keywords)
        try:
            from rag.pubmed import search_papers, fetch_papers
            records=[dict(p,text=p['abstract'],provenance='PubMed abstract') for p in fetch_papers(search_papers(live_query, min(top_k+5,10),attempts=2,timeout=12),attempts=2,timeout=12)]
            extra=lexical_records(query,records,'PubMed abstract')
            for x in extra: accepted[x['pmid']]=x
            attempts.append({'query':live_query,'retrieved':len(records),'accepted':len(extra),'source':'pubmed_full_abstract'})
        except Exception as exc:
            warnings.append(f'PubMed abstract fallback unavailable ({type(exc).__name__}).')
        if len(accepted)<2 or (prefer_live and not any('abstract' in x.get('provenance','').lower() and 'curated' not in x.get('provenance','').lower() for x in accepted.values())):
            try:
                from rag.europe_pmc import search_papers
                records=[dict(p,text=p['abstract'],provenance='Europe PMC abstract') for p in search_papers(live_query,attempts=2,timeout=12)]
                extra=lexical_records(query,records,'Europe PMC abstract')
                for x in extra: accepted[x['pmid']]=x
                attempts.append({'query':live_query,'retrieved':len(records),'accepted':len(extra),'source':'europe_pmc_exact_topic'})
            except Exception as exc:
                warnings.append(f'External research unavailable ({type(exc).__name__}).')
    # Search the shipped corpus even if the vector index is missing or out of date.
    # Only add exact-topic notes, clearly labelled; do not call this live retrieval.
    if len(accepted)<2:
        from rag.local_notes import literature_notes
        notes=lexical_records(query,literature_notes(query),'group-curated note')
        for x in notes: accepted.setdefault(x['pmid'],x)
        attempts.append({'query':query,'retrieved':len(notes),'accepted':len(notes),'source':'offline_curated_corpus'})
    items=sorted(accepted.values(),key=lambda x:('curated' in x.get('provenance','').lower() if prefer_live else False,x['distance']))[:top_k]
    logging.info('Research retrieval: %s; accepted %d; warnings %s', [(a['source'],a['retrieved'],a['accepted']) for a in attempts], len(items), warnings)
    if not items: warnings.append('No sufficiently relevant evidence retrieved; abstain from evidence claims.')
    return {'items':items,'attempts':attempts,'warnings':warnings}


def supplement_stored(result, query, top_k):
    """Recover labelled, exact-topic notes even if the live MCP result is empty or stale."""
    from rag.local_notes import literature_notes
    from activity import emit
    items=list(result.get('items', []))
    known={str(x.get('pmid')) for x in items}
    added=0
    for item in lexical_records(query,literature_notes(query),'group-curated note'):
        if len(items)>=top_k: break
        if item['pmid'] not in known:
            items.append(item); known.add(item['pmid']); added+=1
    if added: emit(f'Stored corpus supplement: {added} labelled notes')
    return {**result,'items':items}
