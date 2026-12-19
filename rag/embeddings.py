"""Local, free sentence-transformer embeddings (CPU). Model downloads once, then works offline."""
import threading
from functools import lru_cache

import config

_load_lock = threading.Lock()


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(config.EMBEDDING_MODEL, device="cpu", local_files_only=True)
    except (OSError, ValueError):
        return SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")


def get_model():
    with _load_lock:  # three specialists may ask at the same time
        return _model()


def create_embeddings(texts):
    if not texts:
        return []
    return get_model().encode(list(texts), normalize_embeddings=True).tolist()
