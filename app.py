import streamlit as st

from theme import inject_theme

st.set_page_config(page_title="AriseAI - Bhagavad Gita Oracle", page_icon="📜", layout="centered")
inject_theme()

home_page = st.Page("views/home.py", title="About", icon="📖", default=True)
chat_page = st.Page("views/chat.py", title="Chat", icon="💬")

pg = st.navigation([home_page, chat_page])
pg.run()
