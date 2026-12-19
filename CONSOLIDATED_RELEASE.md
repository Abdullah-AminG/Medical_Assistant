# Consolidated semester release

This source tree is the consolidated release. It can be installed from scratch using README.md; existing installations can replace source files without replacing their environment or runtime state. The earlier evidence-fixed version (user-observed 68 passing tests and 9/10 LangSmith score) was compared against the latest board/research update. Eighteen `medical_assistant*.zip` archives available in the workspace passed ZIP integrity checks. Detailed source comparison used the evidence-fixed and latest board/research trees; the other archives were not independently live-tested.

## Changes in this release

- Preserve the latest chat, language, memory, separate-chat, safety, research and evaluation implementations. No new dependencies or API providers.
- A narrow fast path recognizes complete, explicitly stated mild/moderate fictional case records in first-person or explicitly fictional narratives. It validates facts and screens red flags before selecting the board without an unnecessary planner request. Ambiguous, severe, incomplete, corrective and active-alert cases retain existing routing.
- Retain three independent specialist calls and three separate critique calls. All critiques now see the same snapshot of the initial specialist opinions, even though the requests are executed sequentially. The supervisor and Self-RAG review remain separate stages. Incomplete boards are explicitly marked partial; disagreement is not counted as failure or falsely called consensus.
- Keep low reasoning effort, shared 429 cooldown, bounded requests and the 75-second soft model-call budget. Shorten repeated evidence excerpts, do not retry the identical invalid structured result before the existing validated fallback, and cap Groq request timeout at 25 seconds. Log measured token totals and elapsed time for each turn, when the provider supplies usage. These are actual reported counts, not a guaranteed token budget; missing usage and failed requests may not be counted.
- Explicit literature retrieval through MCP supplements empty or incomplete results with matching labelled stored notes. Canonical PubMed URLs come from PMIDs. On MCP timeout, use the stored corpus rather than starting another expensive vector/network lookup. MCP startup wait reduced. No fabricated live search or evidence approval.
- Automatically back up earlier LangSmith CSV scores before replacing them with a new evaluation. Existing historical scores are not new evaluation results.

## Existing installation

Stop Streamlit, back up source, extract this ZIP into `~/projects`, and run `cd ~/projects/medical_assistant_new && .venv/bin/python preflight.py`. The ZIP omits `.env`, `.venv`, runtime, caches and vector databases. Start with `LANGSMITH_TRACING=false .venv/bin/python -m streamlit run app.py`. Use a new chat for each fictional case. See README for the actual LangSmith evaluation command; enable tracing for the final recorded demonstration.

## Verification and limitations

See `VERIFICATION.txt`. Local dependency-light checks passed; real framework integration, user-account Groq execution, network retrieval, timing and new LangSmith evaluation are not verified in this environment. The user previously demonstrated HTTP 429 errors; the software cannot override Groq's organization quota. The provider may reject even a short call depending on the quota window. The soft budget does not interrupt already-running requests or bound all network/embedding work. This project is a fictional educational prototype, not clinically validated or suitable for real patient decisions. A genuine demo and fresh evaluation must use actual outputs, not invented success counts.
