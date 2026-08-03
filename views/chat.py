import html
import logging

import streamlit as st

import config
from agent.graph import build_graph
from retrieval import GitaRetriever
from theme import render_header

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


@st.cache_resource
def load_agent():
    retriever = GitaRetriever()
    llm = config.get_llm()
    return build_graph(llm, retriever)


render_header("Ask about dharma, karma, moksha, or anything the Gita addresses")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "query_count" not in st.session_state:
    st.session_state.query_count = 0

try:
    agent = load_agent()
except RuntimeError as e:
    st.error(str(e))
    st.stop()
except Exception:
    log.exception("Failed to load the retriever/index")
    st.error(
        "Couldn't load the Gita index. If you just cloned this repo, run "
        "`python data_prep/clean_data.py && python data_prep/build_index.py` first."
    )
    st.stop()

if st.session_state.query_count >= config.SESSION_QUERY_CAP:
    st.warning(
        f"You've reached this session's limit of {config.SESSION_QUERY_CAP} questions "
        "(a shared free-tier demo key, not a personal billing safeguard). Refresh the page "
        "to start a new session."
    )

user_input = st.text_input(
    "Your question",
    placeholder="Ask AriseAI your question... (typos will be corrected)",
    key="user_query",
    label_visibility="collapsed",
)

ask_disabled = st.session_state.query_count >= config.SESSION_QUERY_CAP
if st.button("Ask", disabled=ask_disabled) and user_input.strip():
    with st.spinner("Consulting the text..."):
        try:
            result = agent.invoke({"query": user_input, "retry_count": 0})
            st.session_state.query_count += 1
            st.session_state.chat_history.append(("You", user_input, [], "normal"))
            st.session_state.chat_history.append(
                (
                    "AriseAI",
                    result.get("answer", "Something went wrong producing an answer."),
                    result.get("verified_citations", []),
                    result.get("confidence", "normal"),
                )
            )
        except Exception as e:
            log.exception("Agent invocation failed")
            message = str(e)
            if "429" in message or "quota" in message.lower() or "rate" in message.lower():
                friendly = (
                    "This demo is running on a shared free-tier API key and just hit its rate "
                    "limit. Please wait a bit and try again."
                )
            else:
                friendly = "Something went wrong answering that. Please try again."
            st.session_state.chat_history.append(("You", user_input, [], "normal"))
            st.session_state.chat_history.append(("AriseAI", friendly, [], "normal"))

if st.session_state.chat_history:
    for speaker, message, citations, confidence in st.session_state.chat_history:
        safe_message = html.escape(message).replace("\n", "<br>")
        if speaker == "You":
            st.markdown(
                f"<div class='chat-bubble-user'><span class='speaker-label'>You</span><br>{safe_message}</div>",
                unsafe_allow_html=True,
            )
        else:
            css_class = "chat-bubble-bot low-confidence" if confidence == "low" else "chat-bubble-bot"
            pills = "".join(
                f"<span class='citation-pill'>Gita {c['chapter']}:{c['verse']}</span>" for c in citations
            )
            st.markdown(
                f"<div class='{css_class}'><span class='speaker-label'>AriseAI</span><br>{safe_message}"
                f"<div>{pills}</div></div>",
                unsafe_allow_html=True,
            )

    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        if st.button("Clear chat"):
            st.session_state.chat_history = []
            st.rerun()
else:
    st.markdown(
        "<div class='arise-card'><p>Ask a question to begin -- every grounded answer shows "
        "its chapter:verse citations below it.</p></div>",
        unsafe_allow_html=True,
    )
