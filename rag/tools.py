"""LangChain tool handed to the specialist agents. Returns PMID-tagged passages (content)
and the raw evidence dicts (artifact) so the app can build a real References list."""
from langchain_core.tools import tool

from rag import retrieval


def format_evidence(items):
    if not items:
        return "No relevant papers found."
    blocks = []
    for it in items:
        head = f"[PMID {it['pmid']}] {it['title']}"
        tail = ", ".join(x for x in (it.get("journal"), it.get("year")) if x)
        blocks.append(f"{head} ({tail})\n{it['text']}" if tail else f"{head}\n{it['text']}")
    return "\n\n".join(blocks)


def make_pubmed_tool(online=True, top_k=None):
    @tool("pubmed_search", response_format="content_and_artifact")
    def pubmed_search(query: str):
        """Search PubMed research abstracts for evidence about symptoms or conditions.
        Pass 2-4 short medical keywords joined by AND (for example: chest pain AND troponin).
        Never include patient names, ages or other personal details."""
        try:
            result = retrieval.retrieve_evidence(query, top_k=top_k, online=online)
        except Exception as exc:
            return f"Evidence search failed ({type(exc).__name__}). Do not invent references.", []
        text = format_evidence(result.items)
        if result.warning:
            text += f"\n(Note: {result.warning})"
        return text, result.items

    return pubmed_search


pubmed_search = make_pubmed_tool()
