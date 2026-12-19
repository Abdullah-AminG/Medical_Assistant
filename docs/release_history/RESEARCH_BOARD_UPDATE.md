# Research and board reliability update

Based on the previous `medical_assistant_final_release.zip` source. No dependency or API-key changes. Preserve the existing `.env`, `.venv`, runtime data and Chroma index when extracting this archive into `~/projects`.

## Changes

- Explicit literature requests call the existing corrective retrieval MCP tool directly, with an online-search preference. This avoids a duplicate initial local MCP request. Full abstracts from PubMed and Europe PMC are filtered against the actual topic; direct live requests have one attempt and a 6-second per-request timeout. These are network timeouts, not hard end-to-end deadlines.
- Normalize punctuation in joint-topic matching. For the known vestibular migraine/PPPD topic, include hyphenated and unhyphenated spellings and the PPPD abbreviation. Two genuine sources were verified independently against their PubMed abstract records and their paraphrased educational notes are included: PMID 38307659 and PMID 34264920. These are labelled stored notes, never presented as live retrieval. The offline corpus fallback searches all bundled notes even when an existing vector index is stale or unavailable.
- If synthesis or independent evidence review fails, display retrieved metadata and clearly labelled stored notes or retrieved excerpts, not a fabricated research conclusion.
- Each of the three specialists still has a separate model call and a separate critique call. The critique output is now compact: a critique, agreement flag, indices of retained hypotheses, and urgency. It can retract findings or increase urgency; it cannot add a new hypothesis during critique. This is a deliberate trade-off to reduce duplicated model output, not removal of the critique round. Existing hypotheses are never automatically approved.
- Shorter critique and supervisor evidence excerpts; review sends only a bounded set of cited candidates and the relevant case fields. Separate supervisor and evidence-review stages remain. Failures remain visible; a failed review does not approve a patient-specific explanation.
- The previous fast greeting, conversation, memory, emergency, rate-limit cooldown and LangSmith workflow are retained.

## Verification and limitations

78 dependency-light offline tests passed, including 6 newly added research/retraction tests. All 63 Python source files parsed with Python 3.12 grammar. Full framework integration tests and live Groq/PubMed/Europe PMC/Streamlit/LangSmith execution were not run in this build environment (LangGraph and LangChain Core unavailable). Verified paper metadata above came from independent PubMed web lookup, not the application's live HTTP client. The previous LangSmith score does not establish this release's performance. No guarantee of complete clinical assessment, zero errors, or response time under external API quotas.

Run `.venv/bin/python preflight.py` after installing this update. Then test one fictional case and the research question in separate chats, and expand activity. Do not repeatedly run full evaluation during rate-limit errors. Preserve fictional-data-only use and the medical safety warnings.
