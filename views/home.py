import csv
import glob

import streamlit as st

st.title("AriseAI")
st.caption("An agentic RAG assistant for the Bhagavad Gita")

st.markdown(
    """
    <div class='arise-card'>
    <h3>What this is</h3>
    <p>AriseAI answers real questions -- about pressure, failure, doing the right thing, staying
    motivated -- using what the Bhagavad Gita actually says, explained in plain modern language
    instead of traditional spiritual phrasing. Every answer is backed by specific chapter:verse
    citations pulled from the actual text, not the model's general knowledge. It started as a
    single-shot RAG chain built for an NLP coursework project, and has since been rebuilt as a
    small agent with a self-checking retrieval loop.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class='arise-card'>
    <h3>How it works</h3>
    <ol>
    <li><b>Triage</b> -- corrects typos and checks the question is actually about the Gita before doing anything else.</li>
    <li><b>Retrieve</b> -- searches a FAISS index built one verse at a time, so every result maps to an exact citation.</li>
    <li><b>Grade</b> -- a cheap similarity-score check (no LLM call) on whether what was retrieved is actually good enough; if not, an LLM rewrites the query and tries again (up to twice).</li>
    <li><b>Generate</b> -- answers using only the retrieved passages, citing chapter:verse for every claim.</li>
    <li><b>Verify</b> -- throws out any citation that wasn't actually among the passages retrieved that turn.</li>
    </ol>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class='arise-card'>
    <h3>Built with</h3>
    <span class='stat-chip'>LangGraph</span>
    <span class='stat-chip'>Google Gemini</span>
    <span class='stat-chip'>FAISS</span>
    <span class='stat-chip'>MiniLM embeddings</span>
    <span class='stat-chip'>Streamlit</span>
    </div>
    """,
    unsafe_allow_html=True,
)


def _load_latest_eval():
    files = sorted(glob.glob("eval/results/*.csv"))
    if not files:
        return None
    with open(files[-1], encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _pct(rows, key, true_value="True"):
    scored = [r[key] for r in rows if r[key] not in ("", "None")]
    if not scored:
        return None
    return 100 * sum(v == true_value for v in scored) / len(scored)


rows = _load_latest_eval()
if rows:
    hit_rate = _pct(rows, "retrieval_hit")
    decline_acc = _pct(rows, "decline_correct")
    faithful_rate = _pct(rows, "faithful")
    relevance_vals = [float(r["relevance"]) for r in rows if r["relevance"] not in ("", "None")]
    avg_relevance = sum(relevance_vals) / len(relevance_vals) if relevance_vals else None

    st.markdown("<div class='arise-card'><h3>Latest eval results</h3>", unsafe_allow_html=True)
    cols = st.columns(4)
    cols[0].metric("Retrieval hit-rate", f"{hit_rate:.0f}%" if hit_rate is not None else "n/a")
    cols[1].metric("Faithfulness", f"{faithful_rate:.0f}%" if faithful_rate is not None else "n/a")
    cols[2].metric("Avg relevance (1-5)", f"{avg_relevance:.1f}" if avg_relevance is not None else "n/a")
    cols[3].metric("Off-topic decline accuracy", f"{decline_acc:.0f}%" if decline_acc is not None else "n/a")
    st.markdown(f"<p style='color:#6b7280;font-size:0.85rem;'>From {len(rows)}-question golden set, most recent run.</p></div>", unsafe_allow_html=True)
else:
    st.markdown(
        """
        <div class='arise-card'>
        <h3>Evaluation</h3>
        <p>Run <code>python eval/run_eval.py</code> to generate reliability metrics (retrieval
        hit-rate, citation validity, faithfulness, off-topic decline accuracy) against a
        30-question golden set -- results will show up here once generated.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class='arise-card'>
    <h3>Limitations</h3>
    <ul>
    <li>This demo runs on a single shared free-tier Gemini key -- a per-session question cap
    limits abuse, but it isn't a real billing safeguard.</li>
    <li>Verse commentary was scraped from a third-party source; treat this as an
    educational/portfolio project, not a redistribution product.</li>
    </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.button("Start chatting →"):
    st.switch_page("views/chat.py")
