# LLM-first state repair

Base: medical_assistant_new.zip. Same medical_assistant_new/ directory; overwrite source only. No new dependencies, real credentials, database, or environment in this ZIP. Back up the folder before overlaying. Start a new conversation for each independent fictional case after updating; old chat checkpoints may already contain incorrect facts and are not automatically repaired.

Changes:
- Persist validated patient facts for conversational reply as well as intake and assessment routes. Explicit unambiguous demographic and patient narrative facts are a conservative backup, not the main LLM intent router.
- A newly completed record selects the existing medical board even if the planner selected reply/intake. A clear request to assess also uses the existing board. Conflicting age/gender cannot silently overwrite a case; active alerts cannot be cleared by a correction. Each fictional patient should use a separate thread.
- Known age/symptom recall uses stored state and requested fields; no literature retrieval. Pending short answers survive planner failure, but incomplete model responses cannot be treated as a completed assessment.
- Roman Urdu language selection and explicit switch instructions improved; inconsistent script triggers one rephrasing attempt on the normal reply path.
- Explicit negative symptom OR lists handled conservatively. Existing emergency guardrails retained. Personal replies while an alert is active are restricted to safety guidance; independent research/cases may require New chat.
- If vector retrieval rejects all candidates, exact-topic fallback can inspect cached PubMed passages and Europe PMC abstracts. All significant query stems must match and existing LLM evidence review is still required. The distance field of these fallback entries is an ordering sentinel, not a measured cosine distance. No arbitrary new references added. Activity records actual retrieval counts and warnings.

Verification in build environment: 54 dependency-light offline tests passed, 54 Python files parsed with Python 3.12 syntax. Real framework-backed integration tests (including new board-routing regression), live Groq, live PubMed/Europe PMC, MiniLM/Chroma, browser, and LangSmith are NOT verified here because framework packages and live credentials are unavailable. This is an educational prototype; safety rules are not clinically validated. Do not claim 100% error-free operation.

Run on Ubuntu: `.venv/bin/python preflight.py` then `.venv/bin/python -m streamlit run app.py`. Existing LangSmith evaluation remains unchanged.
