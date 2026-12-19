"""Central configuration. All values come from environment variables / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
if os.getenv("MCP_RESEARCH_ONLY") != "1":
    load_dotenv(ROOT / ".env")


def _int(name, default):
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name, default):
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _bool(name, default):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


# ---- LLM (free tiers only) -------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()  # groq | ollama | gemini
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.0)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

LLM_TIMEOUT = _int("LLM_TIMEOUT", 30)
# Free-tier TPM limits: never let more than N model calls run at once (audit P-02).
LLM_MAX_CONCURRENCY = max(1, _int("LLM_MAX_CONCURRENCY", 1))
USE_DEEP_AGENTS = _bool("USE_DEEP_AGENTS", False)
BOARD_DEBATE = _bool("BOARD_DEBATE", False)

# ---- PubMed / RAG ------------------------------------------------------------
PUBMED_EMAIL = os.getenv("PUBMED_EMAIL") or os.getenv("NCBI_EMAIL", "")
PUBMED_API_KEY = os.getenv("PUBMED_API_KEY") or os.getenv("NCBI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHROMA_DIR = ROOT / "chroma_db"
PUBMED_RETMAX = _int("PUBMED_RETMAX", 6)      # papers fetched per query
TOP_K = _int("TOP_K", 4)                      # evidence chunks returned to an agent
MAX_DISTANCE = _float("MAX_DISTANCE", 0.85)   # cosine distance; larger = less similar
CRAG_MAX_DISTANCE = _float("CRAG_MAX_DISTANCE", 0.65)  # stricter bound used when grading evidence
MCP_TIMEOUT = min(120, max(15, _int("MCP_TIMEOUT", 40)))         # seconds for one MCP tool call

# ---- Workflow ----------------------------------------------------------------
MAX_DEBATE_ROUNDS = _int("MAX_DEBATE_ROUNDS", 2)
USE_TOOL_CALLING = _bool("USE_TOOL_CALLING", True)
MAX_TOOL_CALLS = _int("MAX_TOOL_CALLS", 2)

EMERGENCY_HINT = os.getenv(
    "EMERGENCY_HINT",
    "your local emergency number (for example 1122 in Pakistan, 911 in the US, 112 in the EU)",
)


def llm_config_problem():
    """Return a human-readable problem string, or None if the LLM looks configured."""
    if LLM_PROVIDER == "groq" and not GROQ_API_KEY:
        return "GROQ_API_KEY is not set. Copy .env.example to .env and add your free Groq key."
    if LLM_PROVIDER == "gemini" and not GOOGLE_API_KEY:
        return "GOOGLE_API_KEY is not set for the Gemini provider."
    if LLM_PROVIDER not in ("groq", "ollama", "gemini"):
        return f"Unknown LLM_PROVIDER '{LLM_PROVIDER}'. Use groq, ollama or gemini."
    return None
