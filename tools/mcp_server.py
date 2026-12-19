"""Local MCP stdio server. No public listening socket."""
from mcp.server.fastmcp import FastMCP
from rag.self_rag import search
from safety.red_flags import detect_red_flags as screen_flags
mcp=FastMCP('Medical evidence tools')
@mcp.tool()
def retrieve_medical_evidence(query: str, online: bool=True, top_k: int=4, prefer_live: bool=False) -> dict:
    """Search local evidence, then PubMed and Europe PMC if insufficient; return relevant passages, attempts and warnings. Use non-identifying English medical keywords only."""
    return search(query,online,max(1,min(top_k,5)),prefer_live=prefer_live)
@mcp.tool()
def search_local_evidence(query: str, top_k: int=4) -> dict:
    """Search indexed medical abstracts or curated reference notes; no external search. Return relevant passages and retrieval metadata."""
    return search(query, False, max(1, min(top_k, 5)))

@mcp.tool()
def check_red_flags(symptoms: str) -> list[dict]:
    """Screen synthetic symptoms for rule-based red flags."""
    return screen_flags(symptoms)
if __name__=='__main__': mcp.run(transport='stdio')
