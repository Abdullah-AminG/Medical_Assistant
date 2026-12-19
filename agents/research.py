"""Shared research through persistent MCP, with bounded direct fallback."""
import logging
from tools.mcp_client import call

from rag.self_rag import supplement_stored

def retrieve_shared(query, online=True, top_k=4, prefer_live=False):
    from activity import emit
    from privacy import scrub_query
    query = scrub_query(query)
    if not query:
        return {"items": [], "warnings": ["No safe research keywords."], "attempts": []}
    try:
        if prefer_live and online:
            emit("Calling MCP: retrieve_medical_evidence (explicit literature search)")
            result=call("retrieve_medical_evidence", {"query":query,"online":True,"top_k":top_k,"prefer_live":True})
            if not isinstance(result,dict) or not all(k in result for k in ("items","warnings","attempts")):
                raise ValueError("Unexpected MCP payload")
            for attempt in result["attempts"]:
                emit(f"{attempt.get('source', 'research')}: {attempt.get('accepted', 0)} relevant passages accepted")
            return supplement_stored(result,query,top_k)
        emit("Calling MCP: search_local_evidence")
        local = call("search_local_evidence", {"query": query, "top_k": top_k})
        if not isinstance(local, dict) or not all(k in local for k in ("items", "warnings", "attempts")):
            raise ValueError("Unexpected local MCP payload")
        emit(f"Local search returned {len(local['items'])} relevant passages")
        if not online or len(local["items"]) >= 2:
            return local
        emit("Calling MCP: retrieve_medical_evidence (online fallback)")
        result = call("retrieve_medical_evidence", {"query": query, "online": True, "top_k": top_k})
        if not isinstance(result, dict) or not all(k in result for k in ("items", "warnings", "attempts")):
            raise ValueError("Unexpected MCP payload")
        for attempt in result["attempts"]:
            emit(f"{attempt.get('source', 'research')}: {attempt.get('accepted', 0)} relevant passages accepted")
        for warning in result["warnings"]:
            if "unavailable" in warning.lower():
                emit("A research source was unavailable")
        emit(f"Corrective search returned {len(result['items'])} relevant passages")
        return result
    except Exception as exc:
        logging.warning("MCP retrieval failed: %s",type(exc).__name__)
        from rag.self_rag import search
        from activity import emit
        emit("MCP unavailable; attempting direct research fallback")
        # A timed-out MCP call may already have spent the network/embedding budget.
        # Do not repeat the same expensive retrieval in a second process.
        if isinstance(exc, TimeoutError):
            result=supplement_stored({'items':[], 'attempts':[], 'warnings':['MCP timed out; labelled stored reading only.']},query,top_k)
            emit(f"Stored fallback returned {len(result['items'])} relevant passages")
            return result
        from rag.vector_store import get_fallback_store
        # After a timeout, do not start the same potentially slow network requests again.
        try:
            result = search(query, online and not isinstance(exc, TimeoutError), top_k, store=get_fallback_store(), prefer_live=prefer_live)
        except Exception:
            from rag.self_rag import lexical_records
            from rag.local_notes import literature_notes
            result={"items":lexical_records(query,literature_notes(query),"group-curated note")[:top_k],"attempts":[],"warnings":["Vector fallback unavailable; stored notes only."]}
        emit(f"Direct fallback returned {len(result['items'])} relevant passages")
        result["warnings"].append("MCP failed; direct research fallback used.")
        return result

