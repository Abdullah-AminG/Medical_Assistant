"""Supervisor: reads all specialist findings + debate and writes the consensus summary."""
from langchain_core.messages import HumanMessage, SystemMessage

import report
from language import LANGUAGES
from agents.common import case_block, evidence_digest, opinion_brief
from llm import LLMError, structured_call
from state import SPECIALTY_LABELS, PatientCase, SupervisorSummary

SYSTEM = """You are the supervising physician of a triage board in an EDUCATIONAL decision-support prototype.
Combine the specialists' findings into ONE report:
- ranked_conditions: up to 3 POSSIBLE conditions (never a confirmed diagnosis), common and clinically relevant considerations first, not a probability ranking. Do not promote rare causes or specific structural diagnoses without distinctive case evidence. A symptom association is not a patient diagnosis.
- agreement / disagreement / uncertainty: state clearly what the specialists agree on, where they still
  differ, and what is unknown. Do not hide disagreement.
- urgency: routine | soon | urgent | emergency. If any specialist or the red-flag screen indicates danger,
  do not lower it.
- next_steps: 2 practical, non-prescriptive steps (see a doctor, what to monitor). No medication recommendations or doses.
- Cite only PMIDs that appear in the shared evidence list; leave evidence_pmids empty otherwise."""


def supervisor_node(state):
    opinions = state.get("opinions", {})
    warnings, summary = [], None
    if opinions:
        debate = "\n".join(f"Round {c['round']} {SPECIALTY_LABELS[c['specialty']]} "
                           f"({'agrees' if c['agrees'] else 'disagrees'}): {c['critique'][:180]}"
                           for c in state.get("critiques", [])) or "No debate recorded."
        specialists = "\n\n".join(f"--- {SPECIALTY_LABELS[k]} ---\n{opinion_brief(v)}" for k, v in opinions.items())
        prompt = (f"{case_block(PatientCase(**state['case']), state.get('red_flags', []))}\n\n"
                  f"SPECIALIST FINDINGS:\n{specialists}\n\nDEBATE:\n{debate}\n\n"
                  f"Consensus reached: {state.get('consensus')}\n\nSHARED EVIDENCE:\n"
                  f"{evidence_digest(state.get('evidence', {}), 3, excerpt_chars=250)}")
        try:
            summary = structured_call(SupervisorSummary, [SystemMessage(content=SYSTEM + "\nWrite explanation text in " + LANGUAGES.get(state.get("settings", {}).get("language"), "English") + ". Keep schema enums, PMID values and medical condition names unchanged."),
                                                          HumanMessage(content=prompt)])
        except LLMError as exc:
            warnings.append(f"Supervisor LLM failed, used rule-based merge instead: {exc}")
    else:
        warnings.append("No specialist could produce an assessment. Please seek professional advice.")
    final_state = {**state, "warnings": state.get("warnings", []) + warnings}
    return {"report": report.build_report(final_state, summary), "warnings": warnings}
