# Evidence and assessment repair

Base: medical_assistant_new_fixed.zip. Existing folder name, dependencies, .env configuration and stored data paths are unchanged. No new paid service. This is still a university educational prototype, not clinical software.

Changes:
- Explicit literature requests that the LLM misroutes as a direct reply are routed through research; the missing-query case gets a bounded keyword extraction step. If planning fails, the app does not replace evidence with unsupported general prose.
- Research generation is constrained to supplied excerpts; the second review receives only cited excerpts and the actual question. Reference links come from retrieved metadata. If grounding fails, retrieved titles may be shown as unverified reading, not research conclusions. Citation existence alone does not verify a clinical claim.
- CRAG has a full PubMed abstract fallback when vector search accepts nothing; Europe PMC searches the actual topic and preserves abstracts if indexing fails. Metadata differentiates live abstracts, cached passages and group-curated notes. External source availability, full topic match and MCP timeout behavior remain live-test dependencies.
- Specialist and supervisor prompts prioritize common/relevant symptom associations, require distinguishing evidence for unusual or specific diagnoses, and retain cautious urgency. Self-RAG reviews individually cited hypotheses, may rewrite supported associations cautiously, and preserves actual source IDs and specialist attribution. It can still abstain. It is not a clinical classifier and cannot guarantee correct differential reasoning.
- UI separates actual specialist/critique/supervisor status from evidence-review status; uses plain title text and stable PMID links; removes malformed source entries and shows provenance. Existing conversations may retain old report text; use a new chat for testing.
- Existing 10-case LangSmith evaluation retained, now exposes saved facts and actual board activity fields to the judge. No scores fabricated. Run with configured free APIs after manual testing.

Verification: 59 dependency-light tests passed, including five new evidence policy tests. Three new framework-backed regression cases are included but were not executed here (missing framework dependencies). Syntax and ZIP integrity checked. Live model, research and evaluation require the user's environment. See VERIFICATION.txt.

Update from ~/projects with the old app stopped: `unzip -o ~/Downloads/medical_assistant_evidence_fixed.zip`. Back up source and runtime first. Run `.venv/bin/python preflight.py` from medical_assistant_new, then launch Streamlit. Use new chats for headache, palpitations and literature tests. An empty or unverified evidence result must not be reported as a diagnosis or successful research synthesis.
