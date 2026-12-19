# Multi-Agent Medical Diagnosis & Triage Board

**PUCIT — Agentic AI semester project | Consolidated team edition**

An educational medical-information assistant for fictional patient cases. It combines natural conversation, structured patient memory, medical literature retrieval and independent specialist agents. It is not a clinically validated diagnostic or treatment system.

## 1. What you need

- Ubuntu/Linux with Python **3.12**, terminal, `unzip`, and internet access. Windows users can use Ubuntu through WSL2; native Windows setup has not been verified.
- Python virtual environment support (`python3.12 -m venv`), or `uv` with access to Python 3.12.
- A free Groq API key: https://console.groq.com/keys
- A LangSmith key for tracing and the required evaluation: https://smith.langchain.com/ (optional for ordinary chat).
- Sufficient disk space for Python libraries, CPU PyTorch and the first MiniLM embedding-model download.
- PubMed and Europe PMC use public endpoints. A PubMed email is recommended; an NCBI API key is optional.

No previous project folder, API key from another student, virtual environment or database is required. The package includes the complete source, dependency list, sample cases and source-linked notes. External libraries and model weights are downloaded during setup; they are not bundled.

## 2. Fresh installation (Ubuntu/Linux)

Download the team ZIP, then run these commands from a terminal. Adjust the Downloads path if you saved it elsewhere.

```bash
mkdir -p ~/projects
cd ~/projects
unzip ~/Downloads/medical_assistant_group_ready.zip
cd medical_assistant_new
python3.12 --version
```

If the destination folder already exists, do not merge blindly. Extract into an empty directory or back up the existing folder first. If Python 3.12 or its `venv` module is missing, install them using your OS's supported Python installation method, or install `uv` and use its Python 3.12 support. Do not use the system Python environment for project dependencies.

### Configure your own keys

```bash
cp -n .env.example .env
chmod 600 .env
nano .env
```

Fill in `GROQ_API_KEY` and, if you will run tracing/evaluation, `LANGSMITH_API_KEY`. Keep the other defaults for initial testing. Save with Ctrl+O, Enter, Ctrl+X. The `.env.example` contains empty placeholders only. Never send `.env` to the group or commit it to Git.

```ini
LLM_PROVIDER=groq
GROQ_API_KEY=YOUR_OWN_GROQ_KEY
GROQ_MODEL=openai/gpt-oss-120b
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=YOUR_OWN_LANGSMITH_KEY
LANGSMITH_PROJECT=medical-assistant-team
```

Replace placeholder values with real keys; leave the LangSmith value empty if unused. Do not replace the remaining settings already in `.env`.

### Install, check and prepare

```bash
bash setup.sh
.venv/bin/python preflight.py
.venv/bin/python prepare_demo.py
```

`setup.sh` creates `.venv`, installs CPU PyTorch and the dependencies from `requirements.txt`, and checks dependency consistency. `preflight.py` imports required modules and runs the complete local test suite. `prepare_demo.py` indexes the bundled reference notes in a local Chroma database; first-time model download needs internet. Successful indexing alone is not proof of live PubMed retrieval.

### Start the application

```bash
LANGSMITH_TRACING=false .venv/bin/python -m streamlit run app.py
```

Open http://localhost:8501. Tick the fictional-data confirmation and use **New chat** for each separate patient. Stop the application using Ctrl+C. The server binds to localhost by default.

## 3. Project features and architecture

```text
Streamlit UI -> Privacy and local emergency checks
             -> Conversation routing and per-thread memory
                |-> Greeting / ordinary chat / translation
                |-> Patient facts / follow-up questions
                |-> Literature request -> MCP + RAG / CRAG
                |-> Complete fictional case -> Shared evidence
                    -> Cardiology / Neurology / General Physician
                    -> Independent critique round
                    -> Supervisor consensus -> Self-RAG review
             -> Final response and actual execution activity
```

The default LLM is Groq `openai/gpt-oss-120b`, initialized through LangChain `init_chat_model()`. LangGraph orchestrates conversation and the medical board. Each specialist has an independent initial model call and an independent critique call; critiques see the same initial opinion snapshot. The supervisor and evidence review report limitations rather than claiming missing agents succeeded. SQLite persists separate conversation threads. Explicit literature requests use retrieved references or a clearly labelled stored-note fallback; no fabricated evidence should be presented as verified.

### Custom tools

| Tool | Implementation |
|---|---|
| `screen_symptoms` | Local LangChain red-flag tool |
| `search_local_evidence` | MCP search over MiniLM/Chroma passages |
| `retrieve_medical_evidence` | MCP corrective retrieval with PubMed and Europe PMC |
| `check_red_flags` | MCP-exposed safety screen |

## 4. Source layout

```text
medical_assistant_new/
  app.py                  Streamlit UI
  conversation.py         Conversation graph and routing
  turn_policy.py          Validated patient facts and turn policy
  board.py                Specialist workflow
  state.py                Structured schemas
  llm.py                  Provider and bounded retry handling
  config.py               Environment configuration
  checkpoint.py           Persistent thread state
  agents/                 Specialists, critiques, supervisor, research
  rag/                    Embeddings, Chroma, PubMed, CRAG and Self-RAG
  tools/                  MCP server/client
  safety/                 Red-flag rules and local tool
  data/                   Curated notes, sample cases, evaluation dataset
  evaluation/             Actual LangSmith evaluation runner
  tests/                  Unit and framework regression tests
  docs/                   Requirements, testing, viva and release notes
  .streamlit/             Local server configuration
  .env.example            Empty API key template
  .gitignore              Excludes secrets and generated files
  requirements.txt        Python dependencies
  setup.sh                Fresh Ubuntu/Linux installation
  preflight.py            Import checks and full test suite
  prepare_demo.py         Build local reference index
  VERIFICATION.txt        Actual verification status
  README.md               This guide
```

Runtime directories (`runtime/`, `chroma_db/`, etc.) and `.venv` are created on the student's own machine; do not share them.

## 5. Testing and LangSmith evaluation

Follow [docs/TESTING.md](docs/TESTING.md) for manual scenarios and expected results. First confirm preflight and the browser's live workflow. To run the required 10-case LLM-as-judge evaluation, stop Streamlit and ensure a LangSmith key is configured:

```bash
LANGSMITH_TRACING=true \
LANGSMITH_PROJECT=medical-assistant-team \
ALLOW_LANGSMITH_EVAL=true \
.venv/bin/python -m evaluation.langsmith_eval
```

The script creates a dataset and experiment and saves actual scores to `runtime/langsmith_scores.csv`. Earlier CSVs are backed up automatically. `UNVERIFIED` is not a pass. The output prints the experiment URL. To capture live traces for a demo, restart with `LANGSMITH_TRACING=true` and the same `LANGSMITH_PROJECT`.

Current source passed 83 dependency-light tests in the packaging environment; full framework integration and live external calls were not run there because framework dependencies were unavailable. Earlier user-observed results (68/68 preflight, 9/10 LangSmith) belong to an older build, not this team release. See [VERIFICATION.txt](VERIFICATION.txt). Free-tier quotas may delay or prevent full board execution; a previous user encountered HTTP 429. Neither automated tests nor an LLM judge constitute clinical validation.

## 6. Troubleshooting

| Problem | Action |
|---|---|
| `GROQ_API_KEY` missing or HTTP 401 | Check your own `.env`; never print or share the key. |
| Missing import | Run `bash setup.sh` from the project root, then `preflight.py`. |
| MiniLM unavailable | Check internet and local disk space, then rerun `prepare_demo.py`. |
| HTTP 429 / cooldown | Check https://console.groq.com/settings/limits and provider logs. Do not repeatedly retry or run simultaneous evaluations. Resume after the provider's stated reset/cooldown. |
| Slow/partial board | Inspect the actual specialist and activity panels and terminal warnings. A partial board is not successful completion of every agent. |
| Research unavailable | Check the network and tool activity; stored reading is labelled and may not answer every question. Never invent citations. |
| Port 8501 busy | Stop the existing instance or add `--server.port 8502` to the run command. |

## 7. Team handoff and submission

- Use this single source package; avoid merging unrelated previous versions.
- See [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) for the feature mapping, [docs/VIVA.md](docs/VIVA.md) for the viva guide and [CONSOLIDATED_RELEASE.md](CONSOLIDATED_RELEASE.md) for changes.
- Complete a live test on the target machine, capture actual agent/tool activity and real LangSmith results, and prepare the required report, slides and genuine demo video separately. These submission artifacts are not claimed to be included.
- Keep the repository private according to course guidance. Share only source and synthetic test information, never keys, chat databases or real patient data.

---
## Fix log (latest)
- Fixed: assistant repeating "Could you clarify what you would like to know?" when the model returned an empty reply. It now asks the next missing intake question (age -> gender -> duration -> severity -> history -> medicines).
- Fixed: durations like "since this morning", "aaj subah se" were not recognised and caused the same question to repeat.
- setup.sh now falls back to `python3` if `python3.12` is not installed.
- New regression tests: tests/test_empty_planner_reply.py (102 tests total).

## Troubleshooting
- `GROQ_API_KEY is not set`: the file must be named exactly `.env` (not `env`) and sit next to app.py.
- Groq rate-limit message: wait ~1 minute and retry (free tier).
- First `prepare_demo.py` run downloads the MiniLM embedding model; internet is needed once.
- Fixed: if the AI planner fails (rate limit / schema error), symptom messages such as "yaar mujhe cramps ho rahe hain" now still move to the intake questions instead of getting stuck.

## Diagnosing a "partial assessment"
Run `.venv/bin/python diagnose.py` — it tests Groq, structured output, PubMed, Europe PMC, MCP and a full board run, and prints which step fails.

## Latest fixes (network + stability)
- MCP research server now receives proxy / TLS-certificate settings (previously stripped, which made PubMed / Europe PMC fail only inside MCP).
- PubMed retries without the API key if the key is rejected; longer timeouts (12s); clearer error messages.
- Model output budget raised (max_tokens 1200) to reduce OutputParserException failures.
- Groq free-tier pacing: short (<=20s) tokens-per-minute cooldowns are now waited out and retried instead of failing the remaining board stages; per-turn time budget raised to 150s.

## Rate limits (Groq free tier)
The app now waits out short provider rate limits (up to ~25 s) instead of skipping board stages. Do not run `diagnose.py` and the app at the same time: they share one Groq token budget.
If board stages still fail, try a different free model in `.env`, e.g. `GROQ_MODEL=llama-3.3-70b-versatile`, then run `diagnose.py` again.

## Structured-output recovery
Some model answers wrap the real fields in a JSON-Schema shell (`{"description":..,"properties":{..}}`). `llm.recover_structured` unwraps these locally (no extra model call). The JSON-mode fallback prompt no longer dumps the full schema, which caused the model to echo it.
