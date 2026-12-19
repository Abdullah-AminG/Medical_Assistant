"""Clean abstracts and split them into small overlapping word chunks."""


def clean_text(text):
    return " ".join(text.split())


def chunk_text(text, chunk_size=100, overlap=20):
    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be smaller than a positive chunk size.")
    words = clean_text(text).split()
    chunks, start = [], 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap
    return chunks


def chunk_papers(papers):
    """Each chunk keeps the paper's PMID/title/url so every passage can be cited."""
    chunks = []
    for paper in papers:
        for i, text in enumerate(chunk_text(paper["title"] + ". " + paper["abstract"]), start=1):
            chunks.append({"id": f"{paper['pmid']}_{i}", "text": text, "pmid": paper["pmid"],
                           "title": paper["title"], "url": paper["url"],
                           "journal": paper.get("journal", ""), "year": paper.get("year", ""), "doi": paper.get("doi", ""), "provenance": paper.get("provenance") or ("group-curated note" if "curated educational note" in paper["abstract"].lower() else "")})
    return chunks
