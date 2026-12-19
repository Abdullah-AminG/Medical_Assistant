"""Public retrieval interface: PubMed -> chunks -> embeddings -> ChromaDB -> top-k evidence."""
import re
import threading
from dataclasses import dataclass, field

import config
from rag import chunking, embeddings, pubmed, vector_store

_index_lock = threading.RLock()


@dataclass
class RetrievalResult:
    items: list = field(default_factory=list)   # dicts: id,pmid,title,url,journal,year,text,distance
    warning: str | None = None
    new_papers: int = 0


def normalize(query):
    return " ".join(query.lower().split())


def query_variants(query):
    """Full query first, then progressively broader ones when PubMed returns nothing."""
    q = query.strip()
    yield q
    terms = [t.strip() for t in re.split(r"\s+AND\s+", q, flags=re.I) if t.strip()]
    if len(terms) > 2:
        yield " AND ".join(terms[:2])
    if len(terms) > 1:
        yield terms[0]
    if len(terms) == 1:
        words = terms[0].split()
        for n in range(len(words) - 1, 1, -1):
            yield " ".join(words[:n])


def ensure_indexed(query, store, limit):
    """Fetch + chunk + embed + store papers for this query (once). Returns (new_papers, warning)."""
    key = normalize(query)
    if store.query_cached(key):
        return 0, None
    try:
        pmids = []
        for variant in query_variants(query):
            pmids = pubmed.search_papers(variant, limit)
            if pmids:
                break
        known = store.existing_papers(pmids)
        fresh = [p for p in pmids if p not in known]
        papers = [dict(p,provenance='PubMed abstract') for p in pubmed.fetch_papers(fresh)]
        chunks = chunking.chunk_papers(papers)
        if chunks:
            store.add_chunks(chunks, embeddings.create_embeddings([c["text"] for c in chunks]))
        if pmids and len(store.existing_papers(pmids)) == len(pmids):
            store.mark_query(key, pmids)
        elif pmids and chunks:
            # Abstract-free records are common. Cache only when usable data was added.
            store.mark_query(key, pmids)
        return len(papers), None
    except Exception as exc:
        return 0, f"Live PubMed search unavailable ({type(exc).__name__}); using the local index only."


def retrieve_evidence(query, limit=None, top_k=None, online=True, store=None):
    """Return the best evidence chunks (one per paper) for a short keyword query.
    Never fabricates: if nothing relevant exists the item list is empty."""
    query = " ".join((query or "").split())[:200]
    if not query:
        raise ValueError("A non-empty keyword query is required")
    limit = limit or config.PUBMED_RETMAX
    top_k = top_k or config.TOP_K
    store = store or vector_store.get_store()
    warning, new = None, 0
    if online:
        with _index_lock:
            new, warning = ensure_indexed(query, store, limit)
    if store.count() == 0:
        return RetrievalResult([], warning or "Local evidence index is empty.", new)
    vector = embeddings.create_embeddings([re.sub(r"\s+(AND|OR)\s+", " ", query, flags=re.I)])[0]
    items, seen = [], set()
    for hit in store.search(vector, top_k * 4):
        if hit["distance"] > config.MAX_DISTANCE or hit["pmid"] in seen:
            continue
        seen.add(hit["pmid"])
        items.append(hit)
        if len(items) == top_k:
            break
    return RetrievalResult(items, warning, new)
