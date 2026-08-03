import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# -------------------------
# CONFIG
# -------------------------
INDEX_PATH = "faiss_gita_index"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "gemma3:4b"

# -------------------------
# LOAD COMPONENTS
# -------------------------
@st.cache_resource
def load_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
    return FAISS.load_local(INDEX_PATH, embedding_model, allow_dangerous_deserialization=True)

@st.cache_resource
def load_llm():
    return Ollama(model=OLLAMA_MODEL)

vectorstore = load_vectorstore()
llm = load_llm()

retriever = vectorstore.as_retriever(search_type="similarity", k=3)

# -------------------------
# SPELLING + QUERY REWRITE
# -------------------------
def rewrite_query(query):
    correction_prompt = f"""
    Correct any spelling or grammar mistakes and rewrite this question clearly:
    "{query}"
    Only return the corrected question.
    """
    return llm.invoke(correction_prompt).strip()

# -------------------------
# CUSTOM PROMPT
# -------------------------
prompt_template = """
You are AriseAI, a wise assistant who answers based on Bhagavad Gita verses.
Rules:
1. Answer in **simple, general English**.
2. Keep it short and clear.
3. Format into short paragraphs or bullet points if needed.
4. If the answer is unclear from context, say so politely.

Context:
{context}

Question:
{question}

Answer:
"""
QA_PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": QA_PROMPT}
)

# -------------------------
# STREAMLIT UI
# -------------------------
st.set_page_config(page_title="AriseAI - Bhagavad Gita Oracle", page_icon="⚡", layout="wide")

# Solo Leveling Inspired CSS with Epic Theme
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Exo+2:wght@300;400;600&display=swap');
    
    /* Main background with animated gradient */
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
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .block-container {
        padding-top: 1rem;
        max-width: 95%;
    }
    
    /* Title styling */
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
        position: relative;
    }
    
    .main-title::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(45deg, transparent, rgba(124, 58, 237, 0.1), transparent);
        animation: titleScan 2s linear infinite;
        pointer-events: none;
    }
    
    @keyframes titleScan {
        0% { transform: translateX(-100%); }
        100% { transform: translateX(100%); }
    }
    
    @keyframes titleGlow {
        0% { 
            filter: brightness(1) drop-shadow(0 0 10px rgba(124, 58, 237, 0.3));
        }
        100% { 
            filter: brightness(1.3) drop-shadow(0 0 25px rgba(0, 212, 255, 0.6));
        }
    }
    
    .subtitle {
        font-family: 'Exo 2', sans-serif;
        font-size: 1.3rem;
        text-align: center;
        color: #a0a0ff;
        margin-bottom: 2rem;
        animation: subtitlePulse 2s ease-in-out infinite alternate;
        text-shadow: 0 0 10px rgba(160, 160, 255, 0.5);
    }
    
    @keyframes subtitlePulse {
        0% { opacity: 0.7; }
        100% { opacity: 1; }
    }
    
    /* Input styling */
    .stTextInput > div > div > input {
        background: linear-gradient(135deg, rgba(26, 26, 46, 0.9), rgba(22, 33, 62, 0.8));
        color: #ffffff;
        border: 2px solid transparent;
        border-radius: 15px;
        padding: 15px 20px;
        font-size: 1.1rem;
        font-family: 'Exo 2', sans-serif;
        backdrop-filter: blur(10px);
        box-shadow: 
            inset 0 0 20px rgba(124, 58, 237, 0.1),
            0 0 20px rgba(0, 212, 255, 0.2);
        transition: all 0.3s ease;
        position: relative;
    }
    
    .stTextInput > div > div > input:focus {
        border: 2px solid #00d4ff;
        box-shadow: 
            inset 0 0 20px rgba(0, 212, 255, 0.2),
            0 0 30px rgba(0, 212, 255, 0.4),
            0 0 50px rgba(124, 58, 237, 0.3);
        transform: translateY(-2px);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #00d4ff, #7c3aed);
        background-size: 200% 200%;
        color: white;
        border: none;
        border-radius: 15px;
        padding: 12px 30px;
        font-weight: 600;
        font-size: 1.1rem;
        font-family: 'Orbitron', monospace;
        transition: all 0.4s ease;
        box-shadow: 
            0 0 20px rgba(124, 58, 237, 0.4),
            inset 0 0 20px rgba(255, 255, 255, 0.1);
        position: relative;
        overflow: hidden;
        animation: buttonPulse 2s ease-in-out infinite alternate;
    }
    
    @keyframes buttonPulse {
        0% { background-position: 0% 50%; }
        100% { background-position: 100% 50%; }
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.05);
        box-shadow: 
            0 10px 30px rgba(0, 212, 255, 0.6),
            0 0 50px rgba(124, 58, 237, 0.8);
        animation: none;
        background-position: 100% 50%;
    }
    
    .stButton > button:active {
        transform: translateY(-1px) scale(1.02);
    }
    
    /* Chat container */
    .chat-container {
        max-height: 600px;
        overflow-y: auto;
        padding: 20px;
        border-radius: 20px;
        background: rgba(10, 10, 10, 0.3);
        backdrop-filter: blur(15px);
        border: 1px solid rgba(124, 58, 237, 0.2);
        box-shadow: inset 0 0 50px rgba(0, 0, 0, 0.5);
        margin-top: 2rem;
    }
    
    /* User message bubble */
    .chat-bubble-user {
        background: linear-gradient(135deg, #7c3aed, #a855f7);
        color: white;
        padding: 15px 20px;
        border-radius: 20px 20px 5px 20px;
        margin: 10px 0;
        max-width: 75%;
        margin-left: auto;
        margin-right: 0;
        box-shadow: 
            0 5px 15px rgba(124, 58, 237, 0.4),
            inset 0 0 20px rgba(255, 255, 255, 0.1);
        font-family: 'Exo 2', sans-serif;
        font-weight: 400;
        position: relative;
        animation: messageSlideIn 0.5s ease-out;
    }
    
    /* AriseAI message bubble */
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
        box-shadow: 
            0 5px 15px rgba(0, 212, 255, 0.3),
            inset 0 0 20px rgba(0, 212, 255, 0.05);
        font-family: 'Exo 2', sans-serif;
        font-weight: 300;
        position: relative;
        animation: messageSlideIn 0.5s ease-out;
        backdrop-filter: blur(10px);
    }
    
    @keyframes messageSlideIn {
        0% { 
            opacity: 0; 
            transform: translateY(20px); 
        }
        100% { 
            opacity: 1; 
            transform: translateY(0); 
        }
    }
    
    /* Speaker labels */
    .speaker-label {
        font-weight: 600;
        font-family: 'Orbitron', monospace;
        font-size: 0.9rem;
        text-shadow: 0 0 5px currentColor;
    }
    
    /* Scrollbar styling */
    .chat-container::-webkit-scrollbar {
        width: 8px;
    }
    
    .chat-container::-webkit-scrollbar-track {
        background: rgba(26, 26, 46, 0.5);
        border-radius: 10px;
    }
    
    .chat-container::-webkit-scrollbar-thumb {
        background: linear-gradient(45deg, #7c3aed, #00d4ff);
        border-radius: 10px;
    }
    
    /* Loading effect */
    .loading {
        display: inline-block;
        position: relative;
    }
    
    .loading::after {
        content: '⚡';
        animation: loadingSpin 1s linear infinite;
    }
    
    @keyframes loadingSpin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    /* Floating particles effect */
    .particles {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        z-index: -1;
    }
    
    .particle {
        position: absolute;
        width: 2px;
        height: 2px;
        background: #00d4ff;
        border-radius: 50%;
        animation: float 6s infinite linear;
        box-shadow: 0 0 10px #00d4ff;
    }
    
    @keyframes float {
        0% {
            opacity: 0;
            transform: translateY(100vh) translateX(0);
        }
        10% {
            opacity: 1;
        }
        90% {
            opacity: 1;
        }
        100% {
            opacity: 0;
            transform: translateY(-10vh) translateX(50px);
        }
    }
    
    /* Power indicator */
    .power-indicator {
        position: fixed;
        top: 20px;
        right: 20px;
        background: linear-gradient(45deg, #7c3aed, #00d4ff);
        border-radius: 50%;
        width: 15px;
        height: 15px;
        box-shadow: 0 0 20px #00d4ff;
        animation: powerPulse 1.5s ease-in-out infinite alternate;
        z-index: 1000;
    }
    
    @keyframes powerPulse {
        0% { 
            transform: scale(0.8);
            box-shadow: 0 0 20px #00d4ff;
        }
        100% { 
            transform: scale(1.2);
            box-shadow: 0 0 40px #00d4ff, 0 0 60px #7c3aed;
        }
    }
    </style>
""", unsafe_allow_html=True)

# Add floating particles effect
st.markdown("""
    <div class="particles">
        <div class="particle" style="left: 10%; animation-delay: 0s;"></div>
        <div class="particle" style="left: 20%; animation-delay: 1s;"></div>
        <div class="particle" style="left: 30%; animation-delay: 2s;"></div>
        <div class="particle" style="left: 40%; animation-delay: 3s;"></div>
        <div class="particle" style="left: 50%; animation-delay: 4s;"></div>
        <div class="particle" style="left: 60%; animation-delay: 5s;"></div>
        <div class="particle" style="left: 70%; animation-delay: 0.5s;"></div>
        <div class="particle" style="left: 80%; animation-delay: 1.5s;"></div>
        <div class="particle" style="left: 90%; animation-delay: 2.5s;"></div>
    </div>
    <div class="power-indicator"></div>
""", unsafe_allow_html=True)

# Main UI
st.markdown("<h1 class='main-title'>⚡ AriseAI ⚡</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>🏺 Ancient Wisdom • Modern Intelligence • Infinite Power 🏺</p>", unsafe_allow_html=True)

# Create columns for better layout
col1, col2, col3 = st.columns([1, 3, 1])

with col2:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_input = st.text_input("", placeholder="🌟 Ask AriseAI your question... (typos will be corrected)", key="user_query")

    if st.button("⚡ ARISE ⚡") and user_input.strip():
        with st.spinner("🔮 Consulting ancient wisdom..."):
            corrected = rewrite_query(user_input)
            answer = qa_chain.run(corrected)
            st.session_state.chat_history.append(("You", user_input))
            st.session_state.chat_history.append(("AriseAI", answer))

    # Chat display
    if st.session_state.chat_history:
        st.markdown("<div class='chat-container'>", unsafe_allow_html=True)
        for speaker, message in st.session_state.chat_history:
            if speaker == "You":
                st.markdown(f"""
                    <div class='chat-bubble-user'>
                        <span class='speaker-label'>🧙‍♂️ You:</span><br>
                        {message}
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class='chat-bubble-bot'>
                        <span class='speaker-label'>⚡ AriseAI:</span><br>
                        {message}
                    </div>
                """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        # Welcome message when no chat history
        st.markdown("""
            <div style='text-align: center; margin: 3rem 0; color: #a0a0ff; font-family: "Exo 2", sans-serif;'>
                <h3 style='color: #00d4ff; text-shadow: 0 0 10px #00d4ff;'>🌟 Welcome, Seeker of Wisdom 🌟</h3>
                <p style='font-size: 1.1rem; line-height: 1.6;'>
                    I am AriseAI, your guide through the eternal teachings of the Bhagavad Gita.<br>
                    Ask me anything about dharma, karma, moksha, or life's deeper mysteries.<br>
                    <em style='color: #7c3aed;'>The power to transform lies within your questions...</em>
                </p>
                <div style='margin: 2rem 0; font-size: 2rem;'>
                    🏺 ⚔️ 🕉️ ⚔️ 🏺
                </div>
            </div>
        """, unsafe_allow_html=True)

# Add a clear chat button
if st.session_state.chat_history:
    col_clear1, col_clear2, col_clear3 = st.columns([2, 1, 2])
    with col_clear2:
        if st.button("🗑️ Clear Chat", help="Clear conversation history"):
            st.session_state.chat_history = []
            st.experimental_rerun()