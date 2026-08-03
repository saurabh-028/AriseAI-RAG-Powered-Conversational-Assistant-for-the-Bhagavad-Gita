"""Central configuration: provider switch and secrets resolution.

Secrets are resolved st.secrets -> environment variable, in that order, so
the same codebase deploys unmodified to Streamlit Community Cloud (secrets
entered via its dashboard, exposed through st.secrets) and to Hugging Face
Spaces / local dev (repository secrets or a .env file, exposed as env vars).
"""
import os

from dotenv import load_dotenv

load_dotenv()

try:
    import streamlit as st

    _HAS_STREAMLIT = True
except ImportError:
    _HAS_STREAMLIT = False


def get_secret(name: str, default: str | None = None) -> str | None:
    if _HAS_STREAMLIT:
        try:
            if name in st.secrets:
                return st.secrets[name]
        except Exception:
            pass
    return os.getenv(name, default)


# "gemini" (default, hosted) or "ollama" (local/offline fallback)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
GOOGLE_API_KEY = get_secret("GOOGLE_API_KEY")

# Kept local/free -- no reason to pay for embedding calls over a 701-row corpus.
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384

DATA_PATH = os.getenv("DATA_PATH", "data/gita_clean.csv")
INDEX_PATH = os.getenv("INDEX_PATH", "data/faiss_gita_index")

RETRIEVAL_K = 4
MAX_RETRIEVAL_RETRIES = 2
# FAISS L2 distance (lower = more similar). Calibrated against this corpus: genuine
# Gita-topic questions score ~0.6-1.3 here even when oddly phrased; gibberish/off-corpus
# queries tend to score 1.4+. Only questions that clear triage's in-scope check reach this
# gate, so it's a secondary safety net for in-scope-but-obscure questions the corpus covers
# poorly, not the primary off-topic filter.
RETRIEVAL_SCORE_THRESHOLD = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", "1.35"))
SESSION_QUERY_CAP = int(os.getenv("SESSION_QUERY_CAP", "30"))


def get_llm():
    """Instantiate the configured chat model (Gemini by default, Ollama as a local/offline fallback)."""
    if LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=OLLAMA_MODEL, temperature=0.2)

    from langchain_google_genai import ChatGoogleGenerativeAI

    if not GOOGLE_API_KEY:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to .streamlit/secrets.toml (Streamlit Cloud), "
            "a repository secret / .env file (Hugging Face Spaces / local dev), or set "
            "LLM_PROVIDER=ollama to use a local model instead."
        )
    return ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=GOOGLE_API_KEY, temperature=0.2)
