"""Helpers shared by the agents: prompt blocks and citation sanitising."""
import config
from rag.tools import format_evidence
from state import SpecialistOpinion


def settings_of(state):
    s = state.get("settings") or {}
    return {"online": s.get("online", True),
            "max_rounds": int(s.get("max_rounds", config.MAX_DEBATE_ROUNDS)),
            "use_tools": s.get("use_tools", config.USE_TOOL_CALLING),
            "top_k": int(s.get("top_k", config.TOP_K))}


def case_block(case, flags):
    lines = [
        f"Age: {case.age if case.age is not None else 'not stated'}; Sex: {case.sex}",
        f"Symptoms: {', '.join(case.symptoms) or case.symptoms_text}",
        f"Duration: {case.duration}; Severity: {case.severity}",
        f"Medical history: {case.history}",
        f"Medications: {case.medications}",
    ]
    if flags:
        lines.append("Automatic red-flag screen: " + "; ".join(f"{f['label']} ({f['level']})" for f in flags))
    else:
        lines.append("Automatic red-flag screen: none detected")
    return "\n".join(lines)


def evidence_block(chunks):
    return format_evidence(chunks)


def to_evidence_dict(chunks):
    out = {}
    for c in chunks:
        cur = out.get(c["pmid"])
        if cur is None or c["distance"] < cur["distance"]:
            out[c["pmid"]] = {"pmid": c["pmid"], "title": c["title"], "url": "https://pubmed.ncbi.nlm.nih.gov/" + str(c["pmid"]) + "/",
                              "journal": c.get("journal", ""), "year": c.get("year", ""), "doi": c.get("doi", ""),
                              "snippet": c["text"], "distance": c["distance"], "provenance": c.get("provenance") or ("group-curated note" if "curated educational note" in c["text"].lower() else "")}
    return out


def sanitize_opinion(opinion: SpecialistOpinion, allowed_pmids):
    """Clamp values and drop any cited PMID that was not actually retrieved.
    This is what stops the LLM from inventing references."""
    allowed = {str(p) for p in allowed_pmids}
    removed = 0
    conditions = []
    for cond in opinion.conditions[:4]:
        kept = []
        for p in cond.evidence_pmids:
            p = "".join(ch for ch in str(p) if ch.isdigit())
            if p in allowed and p not in kept:
                kept.append(p)
            else:
                removed += 1
        conditions.append({"name": cond.name.strip(), "likelihood": cond.likelihood,
                           "reasoning": cond.reasoning.strip(), "evidence_pmids": kept})
    return {"conditions": conditions, "urgency": opinion.urgency,
            "confidence": max(0.0, min(1.0, float(opinion.confidence))),
            "uncertainty": opinion.uncertainty.strip()}, removed


def opinion_brief(op):
    conds = "; ".join(f"{i}: {c['name']}: {c['reasoning'][:160]} (PMIDs: {','.join(c.get('evidence_pmids',[])) or 'none'})" for i,c in enumerate(op["conditions"])) or "none"
    return (f"Possible conditions: {conds}\nUrgency: {op['urgency']}; confidence: {op['confidence']:.2f}\n"
            f"Uncertainty: {op['uncertainty'][:160]}")


def evidence_digest(evidence, limit=3, excerpt_chars=400):
    items = sorted(evidence.values(), key=lambda e: e.get("distance", 9))[:min(limit, 3)]
    return "\n".join(f"[PMID {e['pmid']}] {e['title']} ({e.get('provenance') or 'retrieved passage'}) - {e['snippet'][:excerpt_chars]}..." for e in items) \
        or "No evidence was retrieved."
