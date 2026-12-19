# Requirements mapping

This is a separate standalone source folder with reusable audited research, privacy and safety modules, a new LLM-first conversation engine, and a simplified specialist board. It addresses both the original project requirements and the later submission guidelines. Implementation is not proof of live operation.

| Original requirement | New implementation |
|---|---|
| FR1 user enters symptoms, age, gender, duration, history, medicines | Conversational input, rather than a mandatory form, per the later chat UI preference. Complete cases can be supplied in one message. |
| FR2 structured case | `turn_policy.Facts`, `TurnPlan`, and `state.PatientCase` |
| FR3 emergency screening | Local safety tool first, additional model risk check; no downgrade of active warning |
| FR4 supervisor coordinates cardiology, neurology, GP | `board.py` LangGraph invokes three independent roles sequentially; supervisor combines outputs |
| FR5 independent explanations, reasoning, confidence | Separate structured `SpecialistOpinion` calls; raw hypotheses/confidence are internal, only evidence-reviewed findings are shown; no clinical-probability claim |
| FR6 PubMed RAG | Chroma, local MiniLM, persistent MCP, PubMed and Europe PMC fallback |
| FR7 critique/debate | One bounded critique round, each available specialist sees the other opinions |
| FR8 consensus | Supervisor summary and actual recorded agreement status; no fake consensus if incomplete |
| FR9 final triage report | Case facts, urgency, evidence-reviewed possibilities/reasons, safe next steps, references and uncertainty |
| FR10 disclaimer | One concise disclaimer on each report and constant UI footer; emergency guidance immediate |
| FR11 evidence absent | Honest evidence limitation, optional labelled related reading, no fabricated references |

## Submission guidelines

- Mandatory `init_chat_model` provider initialization, 3 custom tools with descriptions and errors, LangGraph agent loop, short-term checkpointer/thread ID, system prompt, Streamlit UI, LangSmith tracing and 10-question LLM-as-judge evaluation.
- Advanced concepts: RAG over group-curated notes, MCP, custom conditional LangGraph edges. SQLite persistence and a bounded context are also present. Optional Deep Agents removed to reduce complexity.
- Visible agent/tool activity is derived from execution events. The application includes sample data, requirements.txt, README, and `.env.example` without secrets.
- The user must execute LangSmith evaluation, capture a sample trace, prepare the eleven-section report, slides and real demo recording. Keep the repository private and share the video with instructor/TAs. No fabricated scores or demo steps.
- Target response time 30–90 seconds is a goal, not measured or guaranteed. The full board has multiple model calls; API quotas, embedding startup and external research can take longer. Safety rules and identifier filtering are incomplete and do not establish safety or anonymity; fictional information only.
