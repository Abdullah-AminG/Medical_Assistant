"""Builds the final triage report. Safety rule: the final urgency is the HIGHEST of the
supervisor's, every specialist's and the rule-based red-flag screen - the LLM can never lower it."""
import config
from safety.red_flags import overall_level
from state import DISCLAIMER, SPECIALTY_LABELS, max_urgency

LIKELIHOOD_SCORE = {"low": 1, "moderate": 2, "high": 3}
URGENCY_TEXT = {
    "routine": "Routine - book a normal appointment if symptoms persist or worry you.",
    "soon": "Soon - arrange to see a doctor in the next few days.",
    "urgent": "Urgent - get medical assessment today (urgent care / same-day doctor).",
    "emergency": "EMERGENCY - seek emergency medical care immediately.",
}


def _clean_pmids(pmids, evidence):
    out = []
    for p in pmids or []:
        p = "".join(ch for ch in str(p) if ch.isdigit())
        if p in evidence and p not in out:
            out.append(p)
    return out


def fallback_ranked(opinions):
    """Used when the supervisor LLM fails: merge specialist conditions by name."""
    merged = {}
    for spec, op in opinions.items():
        for c in op["conditions"]:
            key = c["name"].strip().lower()
            m = merged.setdefault(key, {"name": c["name"], "score": 0.0, "likelihood": c["likelihood"],
                                        "rationale": c["reasoning"], "supported_by": [], "evidence_pmids": []})
            m["score"] += LIKELIHOOD_SCORE[c["likelihood"]] * max(op["confidence"], 0.1)
            if LIKELIHOOD_SCORE[c["likelihood"]] > LIKELIHOOD_SCORE[m["likelihood"]]:
                m["likelihood"] = c["likelihood"]
            m["supported_by"].append(spec)
            m["evidence_pmids"] += [p for p in c["evidence_pmids"] if p not in m["evidence_pmids"]]
    ranked = sorted(merged.values(), key=lambda m: m["score"], reverse=True)[:5]
    for m in ranked:
        m.pop("score")
    return ranked


def build_report(state, summary=None):
    evidence = state.get("evidence", {})
    opinions = state.get("opinions", {})
    flags = state.get("red_flags", [])

    flag_level = overall_level(flags) if flags else None
    urgency = max_urgency(summary.urgency if summary else "soon" if not opinions else None,
                          flag_level, *[o["urgency"] for o in opinions.values()])

    if summary:
        ranked = [r.model_dump() for r in summary.ranked_conditions[:5]]
        agreement, disagreement = summary.agreement, summary.disagreement
        uncertainty, rationale, steps = summary.uncertainty, summary.urgency_rationale, list(summary.next_steps)
    else:
        ranked = fallback_ranked(opinions)
        agreement = "Supervisor summary unavailable; showing a rule-based merge of the specialist findings."
        disagreement = "See the individual specialist opinions."
        uncertainty = "; ".join(o["uncertainty"] for o in opinions.values() if o["uncertainty"]) or "Not available."
        rationale = "Highest urgency among specialists and the automatic red-flag screen."
        steps = ["Discuss these symptoms with a qualified doctor.",
                 "Note when symptoms started, what makes them better or worse, and any medicines you take."]
    for r in ranked:
        r["evidence_pmids"] = _clean_pmids(r.get("evidence_pmids"), evidence)

    if (len(opinions) < 3 or summary is None) and urgency != "emergency":
        urgency = max_urgency(urgency, "soon")
        uncertainty += " Incomplete specialist board; do not treat this as reassurance."
    if urgency in ("emergency", "urgent"):
        steps.insert(0, f"Do not wait for this tool: contact {config.EMERGENCY_HINT} or go to the nearest "
                        f"emergency department." if urgency == "emergency" else
                     "Get a medical assessment today; go to urgent care or an emergency department if it worsens.")

    cited = []
    for r in ranked:
        cited += [p for p in r["evidence_pmids"] if p not in cited]
    for op in opinions.values():
        for c in op["conditions"]:
            cited += [p for p in c["evidence_pmids"] if p not in cited and p in evidence]
    references = [{"pmid": p, "doi": evidence[p].get("doi", ""), **{k: evidence[p][k] for k in ("title", "url", "journal", "year")}} for p in cited]
    other = [{"pmid": p, "doi": e.get("doi", ""), **{k: e[k] for k in ("title", "url", "journal", "year")}}
             for p, e in evidence.items() if p not in cited]

    return {"urgency": urgency, "urgency_text": URGENCY_TEXT[urgency], "emergency": urgency == "emergency",
            "urgency_rationale": rationale, "red_flags": flags, "ranked_conditions": ranked,
            "agreement": agreement, "disagreement": disagreement, "uncertainty": uncertainty,
            "next_steps": steps, "opinions": opinions, "critiques": state.get("critiques", []),
            "consensus": bool(state.get("consensus")), "rounds": state.get("round", 0),
            "references": references, "other_evidence": other,
            "warnings": list(dict.fromkeys(state.get("warnings", []))), "case": state.get("case", {}),
            "disclaimer": DISCLAIMER, "supervisor_llm_used": summary is not None,
            "agent_runs": dict(state.get("agent_runs", {}))}


def report_to_markdown(r):
    L = ["# Triage Report (educational prototype)", "", f"**Urgency: {r['urgency'].upper()}** - {r['urgency_text']}", ""]
    if r["red_flags"]:
        L += ["## Red flags detected"] + [f"- {f['label']} ({f['level']})" for f in r["red_flags"]] + [""]
    L += ["## Possible conditions (not a diagnosis)"]
    for i, c in enumerate(r["ranked_conditions"], 1):
        cites = ", ".join(f"PMID {p}" for p in c["evidence_pmids"]) or "no supporting evidence found"
        L.append(f"{i}. **{c['name']}** - likelihood {c['likelihood']}. {c['rationale']} [{cites}]")
    L += ["", f"## Agreement\n{r['agreement']}", f"\n## Disagreement\n{r['disagreement']}",
          f"\n## Uncertainty\n{r['uncertainty']}", "\n## Suggested next steps"]
    L += [f"- {s}" for s in r["next_steps"]]
    L += ["", "## Specialist opinions"]
    for spec, op in r["opinions"].items():
        L.append(f"### {SPECIALTY_LABELS[spec]} (urgency {op['urgency']}, confidence {op['confidence']:.2f})")
        L += [f"- {c['name']} ({c['likelihood']}): {c['reasoning']}" for c in op["conditions"]]
    L += ["", "## References (PubMed)"]
    L += [f"- PMID {x['pmid']}: {x['title']} ({x['journal']} {x['year']}) {x['url']}" for x in r["references"]] \
        or ["- No supporting papers were cited."]
    if r["warnings"]:
        L += ["", "## System notes"] + [f"- {w}" for w in r["warnings"]]
    L += ["", "---", r["disclaimer"]]
    return "\n".join(L)
