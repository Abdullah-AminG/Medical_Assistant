# Final targeted reliability update

Based on the latest `medical_assistant_free_tier_optimized.zip`, not a new project.

## Changes
- Exact social greetings use a local, multilingual response with no API call. Safety screening and active-alert notices still run first. Other conversational requests are not mapped to canned medical answers.
- Clear, non-personal informational questions use a single plain model request with a shorter system prompt and compact context. Ambiguous and patient-related requests retain the structured LangGraph planner.
- Explicit independent literature requests with safe extracted search terms go directly to the MCP/RAG research route. No preliminary planner call is required. Evidence-based synthesis and review remain separate; unverifiable claims are not promoted to verified answers.
- Planner and specialist instructions are shorter. All three independent specialist agents and individual critiques remain, plus supervisor, separate Self-RAG review, MCP, checkpointer and LangSmith evaluation.
- HTTP 429 cooldown remains shared; the chat displays the remaining cooldown rather than hiding the rate-limit condition. Logs identify the quota category when the provider explicitly supplies it. Raw error payloads and keys are not logged by this new diagnostic.
- Supervisor and evidence-review activity report actual completion or fallback status. Incomplete critique/review cannot make an assessment more reassuring; routine urgency is raised to at least soon on these incomplete paths.
- Regression tests cover greeting routing, one-call general definitions, cooldown information and safety-sensitive routing.

## Installation (existing folder)
Stop Streamlit first. Back up your source separately; preserve `.env`, `.venv`, `runtime/` and ChromaDB.
Extract the final ZIP into the parent `~/projects` directory. It contains the top-level `medical_assistant_new` folder. No new dependencies were added.

```bash
cd ~/projects
unzip -o ~/Downloads/medical_assistant_final_release.zip
cd medical_assistant_new
.venv/bin/python preflight.py
LANGSMITH_TRACING=false .venv/bin/python -m streamlit run app.py
```

For first testing use a new chat with `Hello, how are you?`. Activity should show `Local greeting: no model request required`. Then ask `What is tuberculosis?` in a new chat. The target is one direct LLM invocation, not a patient planner. Only after these tests, run a fictional patient assessment and a literature question. If an API rate limit is reported, honor the provider cooldown; do not repeatedly restart to bypass it. Existing `.env` values `LLM_MAX_CONCURRENCY=1`, `LLM_TIMEOUT=30`, `MCP_TIMEOUT=40` are appropriate. No new model or paid API is required.

## Limits
Groq free-tier service availability and quotas are external. This package cannot guarantee zero errors, full specialist participation, clinical correctness, or a response-time ceiling. A successful greeting alone is not a successful LLM connectivity test. Full LangGraph integration and live Groq, PubMed, Europe PMC and LangSmith evaluation require the user's installed environment and valid API credentials. The previous live 9/10 LangSmith score is not a score for this release. Use fictional information only.
