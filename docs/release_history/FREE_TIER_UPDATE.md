# Free-tier optimization
Based on medical_assistant_reliability_update.zip. Replace in the same folder. No secrets, database, virtual environment or runtime files in this archive.

- Retains independent specialists and independent critique calls, supervisor and separate evidence reviewer. No fake completion.
- GPT-OSS: low reasoning effort, max_tokens=768, per-request timeout capped at 30 seconds. At most two attempts per helper invocation; no timeout retry. Native schema and validated JSON fallback retained.
- HTTP 429: respect retry-after or reset hint; retry only short delays (up to 3s), otherwise cooldown shared by process. Subsequent requests fail fast during cooldown. No fixed TPM guarantee.
- Logs available provider token usage without prompts or API keys. Shorter context, fewer evidence excerpts, concise outputs. Full history stays in checkpoint, but older context is bounded. Lower output cap may truncate complex responses.
- Soft 75s model-call budget per send_message invocation; prevents starting further model requests after expiry where context is propagated. Not a hard end-to-end deadline; network/MCP startup or in-flight requests can extend total runtime.
- Explicit research planner failure can use conservative direct keyword fallback. Joint VM/PPPD query keeps both concepts and accepts full name or acronym; other topics use existing lexical rules. Online fallback fetches full abstracts without repeated vector re-indexing. Local RAG remains. Online full abstracts are not added to the persistent vector index by this path. Sources remain unverified unless evidence review passes.
- Incomplete supervisor report uses at least soon urgency. Emergency screening preserved.

## Verification
68 offline tests passed in this environment. Full integration suite requires LangGraph and other dependencies not installed here; run preflight on user's machine. No live API tests or benchmark performed. Real rate limit and complete specialist execution remain to be verified. Existing 90% LangSmith result is from earlier version, not this build.
