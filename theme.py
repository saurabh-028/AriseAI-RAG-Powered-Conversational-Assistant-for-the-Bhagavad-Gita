"""Shared styling for AriseAI.

Kept deliberately calm: solid colors and simple contrast rather than
animated gradients, glow, or clipped-text titles -- those looked "cool"
but made things unreadable in practice (gradient-clipped text can render
invisible depending on the browser, and constant animation fights with
reading chat text).
"""
import streamlit as st

BG = "#0f1220"
BG_PANEL = "#181c30"
ACCENT = "#7c5cff"
ACCENT_2 = "#38bdf8"
TEXT = "#eef0fa"
TEXT_MUTED = "#9ca0c0"
BORDER = "#2a2f4a"
WARN = "#f59e0b"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=Inter:wght@400;500;600&display=swap');

.stApp {{
    background: {BG};
    color: {TEXT};
}}
html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
.block-container {{ padding-top: 2rem; max-width: 900px; }}

.arise-title {{
    font-family: 'Orbitron', sans-serif;
    font-size: 2.4rem;
    font-weight: 900;
    color: {ACCENT_2};
    text-align: center;
    margin-bottom: 0.2rem;
    letter-spacing: 1px;
}}
.arise-subtitle {{
    text-align: center;
    color: {TEXT_MUTED};
    font-size: 1.05rem;
    margin-bottom: 2rem;
}}

.arise-card {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    color: {TEXT};
}}
.arise-card h3 {{ color: {ACCENT_2}; margin-top: 0; }}
.arise-card li {{ margin-bottom: 0.4rem; }}

.stTextInput > div > div > input {{
    background: {BG_PANEL};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 1rem;
}}
.stTextInput > div > div > input:focus {{ border-color: {ACCENT_2}; }}

.stButton > button {{
    background: {ACCENT};
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 24px;
    font-weight: 600;
    transition: background 0.15s ease;
}}
.stButton > button:hover {{ background: {ACCENT_2}; color: {BG}; }}
.stButton > button:disabled {{ background: {BORDER}; color: {TEXT_MUTED}; }}

.chat-bubble-user {{
    background: {ACCENT};
    color: white;
    padding: 12px 18px;
    border-radius: 14px 14px 4px 14px;
    margin: 8px 0;
    max-width: 80%;
    margin-left: auto;
}}
.chat-bubble-bot {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-left: 3px solid {ACCENT_2};
    color: {TEXT};
    padding: 12px 18px;
    border-radius: 14px 14px 14px 4px;
    margin: 8px 0;
    max-width: 80%;
}}
.chat-bubble-bot.low-confidence {{ border-left-color: {WARN}; }}
.speaker-label {{ font-weight: 600; color: {TEXT_MUTED}; font-size: 0.85rem; }}

.citation-pill {{
    display: inline-block;
    background: rgba(124, 92, 255, 0.15);
    border: 1px solid {ACCENT};
    color: {TEXT};
    border-radius: 8px;
    padding: 2px 10px;
    margin: 6px 6px 0 0;
    font-size: 0.8rem;
}}
.stat-chip {{
    display: inline-block;
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 8px 16px;
    margin: 4px 8px 4px 0;
    font-size: 0.9rem;
}}
</style>
"""


def inject_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def render_header(subtitle: str) -> None:
    st.markdown("<div class='arise-title'>AriseAI</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='arise-subtitle'>{subtitle}</div>", unsafe_allow_html=True)
