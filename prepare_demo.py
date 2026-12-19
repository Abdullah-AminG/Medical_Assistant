"""Index the included source-linked notes before the demo. Requires cached MiniLM or its first download."""
import json
from pathlib import Path
from rag import chunking, embeddings, vector_store

def main():
    papers=json.loads((Path(__file__).parent / 'data/curated_notes.json').read_text())
    store=vector_store.get_store()
    missing=[p for p in papers if not store.has_paper(p['pmid'])]
    chunks=chunking.chunk_papers(missing)
    if chunks:
        store.add_chunks(chunks, embeddings.create_embeddings([c['text'] for c in chunks]))
    print(f'Curated notes: {len(papers)} available; {len(missing)} added. Index: {store.count()} chunks.')
    print('This verifies local indexing only, not a live PubMed request or clinical accuracy.')

if __name__=='__main__':
    main()
