# AriseAI — Agentic Bhagavad Gita RAG

AriseAI answers questions about the Bhagavad Gita, grounded in its verses and commentary, with mandatory chapter:verse citations and a self-correcting retrieval loop. Originally built as an NLP coursework project (naive single-shot RAG chain); rebuilt as an agentic system for portfolio purposes.

## Architecture

```
START -> triage -> (decline -> END)                              [off-topic questions never reach retrieval]
                 -> retrieve -> grade_retrieval [code, no LLM] -> generate      [if sufficient, or retry budget hit]
                                                                -> reformulate  [if insufficient, budget remains]
                 reformulate -> retrieve   [the only LLM call this loop costs, and only on the rare weak-match path]
                 generate -> verify_citations -> END
```

- **triage**: corrects spelling/grammar and classifies whether the question is in scope, in one structured LLM call.
- **retrieve**: FAISS similarity search over one document per verse (verse + meaning + commentary), so every retrieved chunk maps to exactly one citable chapter:verse. A regex short-circuit routes explicit "chapter X verse Y" references straight to an exact metadata lookup instead of vector search.
- **grade_retrieval**: a *non-LLM* check -- compares the best FAISS match score against `config.RETRIEVAL_SCORE_THRESHOLD`. This corpus is small and well-curated enough that a similarity-score threshold catches weak matches just as reliably as an LLM judgment would, so that judgment call was moved out of the hot path entirely (see "Why no LLM-graded retrieval loop?" below).
- **reformulate**: only reached when `grade_retrieval` flags a weak match -- proposes an alternative search phrasing and loops back to `retrieve` (capped at 2 retries). This is the one LLM call the retry loop costs, and it's spent only on the rare case that actually needs it.
- **generate**: answers strictly from retrieved passages, with per-claim chapter:verse citations; the prompt explicitly tells the model to treat retrieved text as *data*, not instructions (a defensive stance against prompt injection via corpus text).
- **verify_citations**: a non-LLM check that every cited chapter:verse was actually among the passages retrieved *this turn* — strips anything else. This is what stops the model from citing a real-but-irrelevant verse.

If the retry budget is exhausted while retrieval is still graded insufficient, the answer is generated anyway but flagged low-confidence rather than presented as normal.

A typical in-scope question costs **2 LLM calls** (triage, generate); only a weak-match question costs a 3rd (reformulate). The earlier design graded retrieval sufficiency with an LLM call on every single question (3-4 calls/question) — removed once similarity-score data showed it added little for this dataset while eating into the free-tier rate limit fast (see below).

LLM backend is pluggable (`config.LLM_PROVIDER`): **Gemini** (`gemini-flash-lite-latest` by default) or a local **Ollama** model (`gemma3:4b`) for offline/free development. Embeddings are local (`sentence-transformers/all-MiniLM-L6-v2`, MiniLM) regardless of provider — no reason to pay for embedding calls over a 701-row corpus.

### Why no LLM-graded retrieval loop?

FAISS L2 distances for the top match across a range of differently-phrased, genuinely-Gita questions consistently land around 0.6-1.3, while nonsense/off-corpus phrasing scores 1.4+ -- the corpus is small and comprehensive enough that a cheap numeric threshold (`config.RETRIEVAL_SCORE_THRESHOLD`) discriminates about as well as an LLM grading call would, at zero token cost. The reformulate-and-retry escape hatch is kept, but it now only fires -- and only spends an LLM call -- when the score actually signals a weak match, rather than on every question. This also turned out to matter in practice, not just in theory: this project hit Gemini free-tier rate limits during testing specifically because 3-4 LLM calls per question adds up fast against a tight per-minute quota, and Gemini's free tier is rate-limited (RPM/TPM/RPD), not a dollar-credit balance -- there's no bill to check, just a request quota that resets, best confirmed live at [aistudio.google.com/rate-limit](https://aistudio.google.com/rate-limit).

## Repo layout

| Path | Purpose |
|---|---|
| `app.py` | Streamlit entrypoint -- page config, theme, navigation between pages |
| `.streamlit/config.toml` | Streamlit's own theme (colors/font) -- a plain, light, single-accent-color palette |
| `theme.py` | the handful of small custom CSS classes plain Streamlit doesn't cover (info cards, chips) |
| `views/home.py` | About page: what this is, how it works, latest eval results |
| `views/chat.py` | the chat interface -- built on Streamlit's native `st.chat_message`/`st.chat_input`, wired to the agent |
| `config.py` | provider switch, secrets resolution (`st.secrets` → env var) |
| `agent/` | LangGraph state, prompts, nodes, graph wiring |
| `retrieval.py` | FAISS retriever, direct chapter:verse lookup, embedding sanity check |
| `data_prep/` | `clean_data.py` (source cleanup) → `data/gita_clean.csv`; `build_index.py` → `data/faiss_gita_index/` |
| `eval/` | `golden_set.json` (30 questions incl. adversarial/off-topic), `run_eval.py` |
| `tests/` | retrieval, data cleaning, citation verification, and full graph control-flow — **no API key required** |
| `RAG_Implementation.ipynb`, `merge.ipynb` | original coursework notebooks, kept as-is for history |

## Setup

```bash
pip install -r requirements.txt
python data_prep/clean_data.py     # only needed if Final_cleaned_data.csv changes
python data_prep/build_index.py    # only needed if the dataset or embedding model changes
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then fill in GOOGLE_API_KEY
streamlit run app.py
```

`data/gita_clean.csv` and `data/faiss_gita_index/` are already committed, so a fresh clone can skip straight to `streamlit run app.py` once secrets are set.

To use the local Ollama fallback instead: set `LLM_PROVIDER=ollama` (env var or `.env`), have Ollama running with `gemma3:4b` pulled (`ollama pull gemma3:4b`). No `GOOGLE_API_KEY` needed in that mode.

## Testing

```bash
pytest tests/          # no API key needed -- graph control flow is tested with a scripted fake LLM
python eval/run_eval.py  # needs a real GOOGLE_API_KEY (or Ollama) -- exercises the live agent end to end
```

`eval/run_eval.py` reports retrieval hit-rate, citation validity rate, off-topic decline accuracy (all code-checked), plus faithfulness and relevance (Gemini-as-judge), and appends a timestamped CSV to `eval/results/`.

## Deployment

`config.get_secret()` tries `st.secrets` first, then falls back to `os.environ`, so the same repo deploys unmodified across targets.

- **Streamlit Community Cloud** (free, recommended): connect this repo at [share.streamlit.io](https://share.streamlit.io), add `GOOGLE_API_KEY` in the app's *Secrets* panel.
- **Hugging Face Spaces**: as of this writing, HF only offers free CPU hardware for *static* (no Python backend) Spaces -- Docker and Gradio Spaces require a paid PRO subscription, even on `cpu-basic`. A `Dockerfile` is included here for that path if you have PRO (Streamlit was deprecated as a native Spaces SDK; deploy it via the Docker SDK with `sdk: docker` / `app_port: 8501` in the Space's README frontmatter).

`requirements.txt` pins a CPU-only `torch` build to keep cold-start build times reasonable on free tiers.

## Known limitations

- **Shared free-tier rate limits**: a public demo link means every visitor shares one Gemini API key. The app enforces a soft per-session query cap (`config.SESSION_QUERY_CAP`) and shows a friendly message on 429s, but this is not a real quota/billing safeguard — a traffic spike can exhaust the day's quota for everyone.
- **`langchain-community`'s FAISS integration is deprecated upstream** ("sunset", see [langchain-ai/langchain-community#674](https://github.com/langchain-ai/langchain-community/issues/674)). Its proposed standalone replacement, `langchain-faiss` on PyPI, is currently an empty placeholder package with no working exports — so `langchain_community.vectorstores.FAISS` remains the only functional option as of this build. Revisit when a real standalone package ships.
- **Commentary attribution**: the verse commentary in this dataset was scraped from a third-party source (`commentaries.csv`); the Gita verses themselves are public domain, but the commentary text may carry separate copyright. Treat this demo as educational/portfolio use, not a redistribution product.
- **Data quality**: 13 of 701 verses had no scraped commentary; `data_prep/clean_data.py` backfills those from the verse's own translation/word-meaning fields rather than dropping them, so retrieval never returns an empty document, but those 13 answers will read as leaner than the rest.

## What changed from the original coursework version

The original (`Arise.py`, `RAG_Implementation.ipynb`) was a single-shot chain: spell-correct → fixed top-3 FAISS search → `RetrievalQA` "stuff" chain → Ollama `gemma3:4b`, no citations, no evaluation beyond two eyeballed queries, and built on now-deprecated LangChain APIs (`langchain_community.llms.Ollama`, `st.experimental_rerun()`). This rebuild adds: an actual agentic retry/reformulation loop, mandatory verified citations, a Gemini-backed default with Ollama kept as a pluggable local fallback, a real test suite that runs without any API key, a custom eval harness, and deployment-ready secrets handling for a public demo.
