"""Shared styling for AriseAI.

Colors, fonts, and widget chrome come from .streamlit/config.toml (Streamlit's
own theme system) -- this module only adds the handful of small custom
classes that plain Streamlit doesn't cover: info cards on the About page and
tech-stack chips. The chat interface itself uses Streamlit's built-in
st.chat_message/st.chat_input, so it needs no custom CSS at all.
"""
import streamlit as st

CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.block-container { max-width: 760px; padding-top: 2.5rem; }

.arise-card {
    background: #F5F5F7;
    border-radius: 10px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 1rem;
}
.arise-card h3 { margin-top: 0; font-size: 1.05rem; }
.arise-card li { margin-bottom: 0.35rem; }
.arise-card p:last-child, .arise-card ul:last-child, .arise-card ol:last-child { margin-bottom: 0; }

.stat-chip {
    display: inline-block;
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 8px;
    padding: 6px 14px;
    margin: 3px 6px 3px 0;
    font-size: 0.85rem;
}
</style>
"""


def inject_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
