"""Persistent ChromaDB store (cosine distance). Survives restarts, so demos work offline."""
import json
import threading
import time
from functools import lru_cache
from pathlib import Path

import config

META_KEYS = ("pmid", "title", "url", "journal", "year", "doi", "provenance")


class VectorStore:
    def __init__(self, path, name="pubmed"):
        import chromadb
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.col = self.client.get_or_create_collection(
            name, metadata={"hnsw:space": "cosine"}, embedding_function=None)
        self._cache_file = self.path / "query_cache.json"
        self._cache_lock = threading.Lock()

    # -- documents ------------------------------------------------------------
    def count(self):
        return self.col.count()

    def has_paper(self, pmid):
        return bool(self.col.get(ids=[f"{pmid}_1"], include=[])["ids"])

    def existing_papers(self, pmids):
        """One batched lookup instead of one Chroma call per paper."""
        pmids = [str(p) for p in pmids]
        if not pmids:
            return set()
        found = set(self.col.get(ids=[f"{p}_1" for p in pmids], include=[])["ids"])
        return {p for p in pmids if f"{p}_1" in found}

    def add_chunks(self, chunks, vectors):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        self.col.upsert(  # upsert => same paper twice never duplicates
            ids=[c["id"] for c in chunks], embeddings=vectors,
            documents=[c["text"] for c in chunks],
            metadatas=[{k: str(c.get(k, "")) for k in META_KEYS} for c in chunks])

    def search(self, vector, n=8):
        total = self.count()
        if total == 0:
            return []
        res = self.col.query(query_embeddings=[vector], n_results=min(n, total),
                             include=["documents", "metadatas", "distances"])
        return [dict(meta, id=i, text=doc, distance=float(dist))
                for i, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                              res["metadatas"][0], res["distances"][0])]

    # -- query cache (skip PubMed for queries we already indexed) -----------------
    def _read_cache(self):
        try:
            return json.loads(self._cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def query_cached(self, key):
        with self._cache_lock:
            return key in self._read_cache()

    def query_passages(self, key):
        """Already fetched passages for this exact search, no network or new embedding."""
        with self._cache_lock:
            pmids=self._read_cache().get(key,{}).get('pmids',[])
        if not pmids: return []
        res=self.col.get(where={'pmid':{'$in':list(map(str,pmids))}},include=['documents','metadatas'])
        return [dict(meta,id=i,text=doc) for i,doc,meta in zip(res['ids'],res['documents'],res['metadatas'])]

    def mark_query(self, key, pmids):
        with self._cache_lock:
            cache = self._read_cache()
            cache[key] = {"pmids": pmids, "time": time.time()}
            tmp = self._cache_file.with_suffix(".tmp")      # atomic replace: a crash cannot truncate the cache
            tmp.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            tmp.replace(self._cache_file)


@lru_cache(maxsize=1)
def get_store():
    return VectorStore(config.CHROMA_DIR)


@lru_cache(maxsize=1)
def get_fallback_store():
    """Separate in-process index; never open the MCP worker's persistent Chroma path."""
    path = config.CHROMA_DIR.resolve()
    return VectorStore(path.with_name(path.name + '_direct_fallback'))
