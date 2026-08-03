import logging

import streamlit as st

import config
from agent.graph import build_graph
from retrieval import GitaRetriever

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


@st.cache_resource
def load_agent():
    retriever = GitaRetriever()
    llm = config.get_llm()
    return build_graph(llm, retriever)


st.set_page_config(page_title="AriseAI - Bhagavad Gita Oracle", page_icon="⚡", layout="wide")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Exo+2:wght@300;400;600&display=swap');

    .main {
        background: linear-gradient(-45deg, #0a0a0a, #1a1a2e, #16213e, #0f0f23, #1e1e3e);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
        color: #ffffff;
        font-family: 'Exo 2', sans-serif;
    }
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .block-container { padding-top: 1rem; max-width: 95%; }

    .main-title {
        font-family: 'Orbitron', monospace;
        font-size: 4rem;
        font-weight: 900;
        text-align: center;
        background: linear-gradient(45deg, #00d4ff, #7c3aed, #ff6b6b, #4ecdc4);
        background-size: 300% 300%;
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: titleGlow 3s ease-in-out infinite alternate, gradientShift 8s ease infinite;
        text-shadow: 0 0 30px rgba(124, 58, 237, 0.5);
        margin-bottom: 0.5rem;
    }
    @keyframes titleGlow {
        0% { filter: brightness(1) drop-shadow(0 0 10px rgba(124, 58, 237, 0.3)); }
        100% { filter: brightness(1.3) drop-shadow(0 0 25px rgba(0, 212, 255, 0.6)); }
    }
    .subtitle {
        font-family: 'Exo 2', sans-serif;
        font-size: 1.3rem;
        text-align: center;
        color: #a0a0ff;
        margin-bottom: 2rem;
        text-shadow: 0 0 10px rgba(160, 160, 255, 0.5);
    }
    .stTextInput > div > div > input {
        background: linear-gradient(135deg, rgba(26, 26, 46, 0.9), rgba(22, 33, 62, 0.8));
        color: #ffffff;
        border: 2px solid transparent;
        border-radius: 15px;
        padding: 15px 20px;
        font-size: 1.1rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #00d4ff, #7c3aed);
        color: white;
        border: none;
        border-radius: 15px;
        padding: 12px 30px;
        font-weight: 600;
        font-family: 'Orbitron', monospace;
    }
    .chat-bubble-user {
        background: linear-gradient(135deg, #7c3aed, #a855f7);
        color: white;
        padding: 15px 20px;
        border-radius: 20px 20px 5px 20px;
        margin: 10px 0;
        max-width: 75%;
        margin-left: auto;
        margin-right: 0;
    }
    .chat-bubble-bot {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.2), rgba(26, 26, 46, 0.8));
        color: #ffffff;
        padding: 15px 20px;
        border-radius: 20px 20px 20px 5px;
        margin: 10px 0;
        max-width: 75%;
        margin-left: 0;
        margin-right: auto;
        border-left: 4px solid #00d4ff;
    }
    .chat-bubble-bot.low-confidence { border-left: 4px solid #f59e0b; }
    .citation-pill {
        display: inline-block;
        background: rgba(124, 58, 237, 0.25);
        border: 1px solid #7c3aed;
        border-radius: 10px;
        padding: 2px 10px;
        margin: 4px 4px 0 0;
        font-size: 0.85rem;
    }
    .speaker-label { font-weight: 600; font-family: 'Orbitron', monospace; font-size: 0.9rem; }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-title'>⚡ AriseAI ⚡</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='subtitle'>Ancient Wisdom • Modern Intelligence • Agentic Retrieval</p>",
    unsafe_allow_html=True,
)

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

col1, col2, col3 = st.columns([1, 3, 1])

with col2:
    if st.session_state.query_count >= config.SESSION_QUERY_CAP:
        st.warning(
            f"You've reached this session's limit of {config.SESSION_QUERY_CAP} questions "
            "(this is a shared free-tier demo key, not a billing safeguard for you personally). "
            "Refresh the page to start a new session."
        )

    user_input = st.text_input(
        "",
        placeholder="Ask AriseAI your question... (typos will be corrected)",
        key="user_query",
    )

    ask_disabled = st.session_state.query_count >= config.SESSION_QUERY_CAP
    if st.button("⚡ ARISE ⚡", disabled=ask_disabled) and user_input.strip():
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
        st.markdown("<div class='chat-container'>", unsafe_allow_html=True)
        for speaker, message, citations, confidence in st.session_state.chat_history:
            if speaker == "You":
                st.markdown(
                    f"<div class='chat-bubble-user'><span class='speaker-label'>You:</span><br>{message}</div>",
                    unsafe_allow_html=True,
                )
            else:
                css_class = "chat-bubble-bot low-confidence" if confidence == "low" else "chat-bubble-bot"
                pills = "".join(f"<span class='citation-pill'>Gita {c['chapter']}:{c['verse']}</span>" for c in citations)
                st.markdown(
                    f"<div class='{css_class}'><span class='speaker-label'>AriseAI:</span><br>{message}"
                    f"<div>{pills}</div></div>",
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            "<div style='text-align: center; margin: 3rem 0; color: #a0a0ff;'>"
            "<h3 style='color: #00d4ff;'>Welcome, Seeker of Wisdom</h3>"
            "<p>Ask about dharma, karma, moksha, or life's deeper mysteries — "
            "every grounded answer is cited by chapter and verse.</p></div>",
            unsafe_allow_html=True,
        )

    if st.session_state.chat_history:
        col_clear1, col_clear2, col_clear3 = st.columns([2, 1, 2])
        with col_clear2:
            if st.button("Clear Chat", help="Clear conversation history"):
                st.session_state.chat_history = []
                st.rerun()
