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


st.title("AriseAI")
st.caption(
    "Ask a real question -- about pressure, failure, doing the right thing, whatever -- and get an "
    "answer from the Gita in plain language, cited by chapter and verse."
)

if "messages" not in st.session_state:
    st.session_state.messages = []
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


def _render_extras(citations: list, confidence: str) -> None:
    if citations:
        st.caption(" ".join(f"`Gita {c['chapter']}:{c['verse']}`" for c in citations))
    if confidence == "low":
        st.caption(":orange[Best-effort answer -- retrieval wasn't strongly confident here.]")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        _render_extras(msg.get("citations", []), msg.get("confidence", "normal"))

cap_hit = st.session_state.query_count >= config.SESSION_QUERY_CAP
if cap_hit:
    st.info(
        f"You've reached this session's limit of {config.SESSION_QUERY_CAP} questions "
        "(a shared free-tier demo key, not a personal quota). Refresh the page to start a new session."
    )

prompt = st.chat_input("Ask AriseAI a question...", disabled=cap_hit)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Consulting the text..."):
            try:
                result = agent.invoke({"query": prompt, "retry_count": 0})
                answer = result.get("answer", "Something went wrong producing an answer.")
                citations = result.get("verified_citations", [])
                confidence = result.get("confidence", "normal")
                st.session_state.query_count += 1
            except Exception as e:
                log.exception("Agent invocation failed")
                message = str(e)
                if "429" in message or "quota" in message.lower() or "rate" in message.lower():
                    answer = (
                        "This demo is running on a shared free-tier API key and just hit its "
                        "rate limit. Please wait a bit and try again."
                    )
                else:
                    answer = "Something went wrong answering that. Please try again."
                citations, confidence = [], "normal"

            st.write(answer)
            _render_extras(citations, confidence)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "citations": citations, "confidence": confidence}
    )

if st.session_state.messages and st.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()
