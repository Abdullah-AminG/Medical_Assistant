"""Debate / critique rounds + consensus check."""
from langchain_core.messages import HumanMessage, SystemMessage

from agents.common import case_block, evidence_digest, opinion_brief, settings_of
from llm import LLMError, structured_call
from state import SPECIALTY_LABELS, PatientCase, CompactCritique
from review_policy import apply_compact_critique

SYSTEM = """You are the {label} specialist in a triage board debate (EDUCATIONAL prototype).
Read the other specialists' assessments, critique anything you think is wrong, missing or over-confident,
and then select which of your own findings to retain. Retract unsupported findings. Do not add new hypotheses in this compact critique.
Prioritize common and relevant explanations. Challenge speculative rare causes, unwarranted likelihood statements and overinterpretation of a paper mentioning one symptom. Do not force a condition when evidence is insufficient. Cite only PMIDs listed in the shared evidence; never invent references. Do not recommend medications or doses.
Keep critique under 35 words. Return indices of retained own findings, and urgency. Set agrees_with_group=true only if no important disagreement remains."""


def debate_gate(state):
    return {"round": state.get("round", 0) + 1}


def make_debate_node(specialty):
    label = SPECIALTY_LABELS[specialty]

    def node(state):
        opinions = state.get("initial_opinions", state.get("opinions", {}))
        own = opinions.get(specialty)
        if own is None:                      # this specialist failed earlier: nothing to revise
            return {}
        others = "\n\n".join(f"--- {SPECIALTY_LABELS[k]} ---\n{opinion_brief(v)}"
                             for k, v in opinions.items() if k != specialty) or "No other opinions available."
        cited={p for op in opinions.values() for c in op.get("conditions",[]) for p in c.get("evidence_pmids",[])}
        cited_evidence={p:e for p,e in state.get("evidence",{}).items() if p in cited}
        prompt = (f"{case_block(PatientCase(**state['case']), state.get('red_flags', []))}\n\n"
                  f"YOUR PREVIOUS ASSESSMENT (zero-based indices in listed order):\n{opinion_brief(own)}\n\nOTHER SPECIALISTS:\n{others}\n\n"
                  f"SHARED EVIDENCE:\n{evidence_digest(cited_evidence,excerpt_chars=250)}")
        rnd = state.get("round", 1)
        try:
            resp = structured_call(CompactCritique, [SystemMessage(content=SYSTEM.format(label=label)),
                                                    HumanMessage(content=prompt)])
        except LLMError as exc:
            return {"agreements": {specialty: False},
                    "warnings": [f"{label} debate round {rnd} failed: {exc}"]}
        clean = apply_compact_critique(own,resp.keep_indices,resp.urgency)
        clean["specialty"] = specialty
        warnings = []
        return {"opinions": {specialty: clean}, "agreements": {specialty: bool(resp.agrees_with_group)},
                "critiques": [{"round": rnd, "specialty": specialty,
                               "agrees": bool(resp.agrees_with_group), "critique": resp.critique.strip()}],
                "warnings": warnings}

    node.__name__ = f"debate_{specialty}"
    return node


def consensus_node(state):
    present = list(state.get("opinions", {}))
    agreements = state.get("agreements", {})
    return {"consensus": len(present) == 3 and all(agreements.get(s) is True for s in present)}


def route_after_consensus(state):
    if state.get("consensus") or state.get("round", 0) >= settings_of(state)["max_rounds"]:
        return "supervisor"
    return "debate_gate"
