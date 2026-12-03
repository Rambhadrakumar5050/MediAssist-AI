# ============================================================
# MediAssist AI
# AI-Powered Medical Information Chatbot
# Hybrid RAG + Knowledge Graph + Ollama
# ============================================================

import os
import sys
import html

import streamlit as st


# ============================================================
# Project Path
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.dirname(__file__)
)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


# ============================================================
# Project Imports
# ============================================================

from src.hybrid_retriever import HybridMedicalRetriever
from src.cloud_generator import CloudGenerator
from src.cloud_query_rewriter import CloudQueryRewriter
from src.cloud_research import ResearchGuardrails, RetrievalAdapter
from dotenv import load_dotenv
import threading
load_dotenv()

from src.safe_pipeline import run_query



# ============================================================
# Streamlit Configuration
# ============================================================

st.set_page_config(
    page_title="MediAssist AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# Custom CSS
# ============================================================

st.markdown(
    """
    <style>

    /* ======================================================
       Main Application
       ====================================================== */

    .stApp {
        background-color: #0f172a;
        color: #e2e8f0;
    }

    .main {
        background-color: #0f172a;
    }


    /* ======================================================
       Main Title
       ====================================================== */

    .main-title {
        font-size: 42px;
        font-weight: 700;
        color: #a78bfa;
        margin-bottom: 5px;
    }


    /* ======================================================
       Subtitle
       ====================================================== */

    .subtitle {
        font-size: 18px;
        color: #94a3b8;
        margin-bottom: 25px;
    }


    /* ======================================================
       User Message
       ====================================================== */

    .user-message {
        background-color: #1e293b;
        padding: 15px;
        border-radius: 12px;
        margin: 10px 0;
        border-left: 4px solid #60a5fa;
    }


    /* ======================================================
       Assistant Message
       ====================================================== */

    .assistant-message {
        background-color: #172033;
        padding: 15px;
        border-radius: 12px;
        margin: 10px 0;
        border-left: 4px solid #a78bfa;
    }


    /* ======================================================
       Source Box
       ====================================================== */

    .source-box {
        background-color: #111827;
        padding: 12px;
        border-radius: 10px;
        margin-top: 10px;
    }


    /* ======================================================
       Disclaimer
       ====================================================== */

    .disclaimer {
        background-color: #1e293b;
        padding: 12px;
        border-radius: 10px;
        color: #94a3b8;
        font-size: 13px;
        margin-top: 20px;
    }


    /* ======================================================
       Emergency Message
       ====================================================== */

    .emergency {
        background-color: #450a0a;
        border: 1px solid #ef4444;
        padding: 15px;
        border-radius: 10px;
        color: #fecaca;
        margin: 15px 0;
    }


    /* ======================================================
       Sidebar
       ====================================================== */

    section[data-testid="stSidebar"] {
        background-color: #111827;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Load Models
# ============================================================

@st.cache_resource
def load_models():

    # --------------------------------------------------------
    # Hybrid Medical Retriever
    # --------------------------------------------------------

    retriever = HybridMedicalRetriever()

    # --------------------------------------------------------
    # Medical Generator
    # --------------------------------------------------------

    generator = CloudGenerator(os.environ["GROQ_API_KEY"], os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"))

    # --------------------------------------------------------
    # Conversation Query Rewriter
    # --------------------------------------------------------

    query_rewriter = CloudQueryRewriter(generator.api_key, generator.model)

    return (
        retriever,
        generator,
        query_rewriter,
        threading.Lock(),
    )


# ============================================================
# Load Application Models
# ============================================================

with st.spinner(
    "Loading MediAssist AI models..."
):

    (
        retriever,
        generator,
        query_rewriter,
        lock,
    ) = load_models()


# ============================================================
# Initialize Conversation Memory
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <h2 style="color:#a78bfa;">
        🩺 MediAssist AI
        </h2>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <p style="color:#94a3b8;">
        AI-powered medical information assistant
        using Hybrid RAG, FAISS, Knowledge Graph
        and Groq.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.divider()


    # ========================================================
    # System Information
    # ========================================================

    st.markdown(
        "### System"
    )

    st.success(
        "🟢 RAG system online"
    )

    st.info(
        "🧠 Model: Hosted Groq LLM"
    )

    st.info(
        "📚 Knowledge base: MedQuAD"
    )

    st.info(
        "🔗 Hybrid retrieval: FAISS + Knowledge Graph"
    )

    st.divider()


    # ========================================================
    # Conversation Information
    # ========================================================

    st.markdown(
        "### Conversation"
    )

    st.info(
        "🧠 Context-aware questions enabled"
    )

    st.divider()


    # ========================================================
    # Retrieval Settings
    # ========================================================

    st.markdown(
        "### Retrieval"
    )

    mode = st.radio("Retrieval architecture", ["Hybrid RAG", "FAISS + reranker", "Knowledge Graph"])

    top_k = st.slider(
        "Number of sources",
        min_value=1,
        max_value=5,
        value=3,
    )

    threshold = st.slider(
        "Similarity threshold",
        min_value=0.30,
        max_value=0.80,
        value=0.50,
        step=0.05,
    )

    st.divider()


    # ========================================================
    # Clear Chat
    # ========================================================

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()


# ============================================================
# Main Header
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🩺 MediAssist AI'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered medical information assistant '
    'using Hybrid Retrieval-Augmented Generation'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# Display Previous Conversation
# ============================================================

for message in st.session_state.messages:

    role = message["role"]

    content = message["content"]


    # --------------------------------------------------------
    # User Message
    # --------------------------------------------------------

    if role == "user":

        safe_content = html.escape(
            str(content)
        ).replace(
            "\n",
            "<br>"
        )

        st.markdown(
            f"""
            <div class="user-message">

                <b>👤 You</b>

                <br><br>

                {safe_content}

            </div>
            """,
            unsafe_allow_html=True,
        )


    # --------------------------------------------------------
    # Assistant Message
    # --------------------------------------------------------

    else:

        st.markdown(
            f"""
            <div class="assistant-message">

                <b>🤖 MediAssist AI</b>

                <br><br>

            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            content
        )


        # ----------------------------------------------------
        # Display Sources
        # ----------------------------------------------------

        if message.get(
            "sources"
        ):

            st.markdown(
                "### 📚 Sources"
            )

            for source in message[
                "sources"
            ]:

                source_name = source.get(
                    "source",
                    "Unknown source",
                )

                source_url = source.get(
                    "url",
                    "",
                )

                if source_url:

                    st.markdown(
                        f"- **{source_name}**  \n"
                        f"  [{source_url}]"
                        f"({source_url})"
                    )

                else:

                    st.markdown(
                        f"- **{source_name}**"
                    )


# ============================================================
# Chat Input
# ============================================================

st.warning("Research prototype, not clinically validated. Use fictional or general educational questions only. Do not enter personal health information. Educational queries may be sent to Groq. For urgent symptoms contact local emergency services.")
if os.getenv("RESEARCH_CHAT_ENABLED", "false").lower() == "true":
    query = st.chat_input("Ask a general educational medical question...", max_chars=300)
else:
    choice = st.selectbox("Educational question", ["What is diabetes?", "What is asthma?", "What are its symptoms?", "What causes asthma?", "What is pneumonia?"])
    query = choice if st.button("Ask") else None


# ============================================================
# Process New Question
# ============================================================

if query:
    previous = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)
    with st.chat_message("assistant"):
        with st.spinner("Checking safety and searching medical evidence..."):
            result = run_query(query, previous, RetrievalAdapter(retriever, mode, lock), generator,
                               query_rewriter, ResearchGuardrails(), top_k, threshold)
        if result["category"] == "emergency":
            st.error(result["answer"])
        elif result["category"] != "answered":
            st.warning(result["answer"])
        else:
            st.markdown(result["answer"])
        if result.get("rewritten_query") and result["rewritten_query"] != query:
            st.caption("Interpreted as: " + result["rewritten_query"])
        if result["sources"]:
            st.markdown("### Retrieved sources (not independently verified)")
            for source in result["sources"]:
                st.write(source.get("source", "Unknown source"), source.get("url", ""))
        st.session_state.messages.append({"role": "assistant", "content": result["answer"],
                                          "sources": result["sources"], "category": result["category"]})


# ============================================================
# Medical Disclaimer
# ============================================================

st.markdown(
    """
    <div class="disclaimer">

    <b>Medical Disclaimer:</b>
    <br>

    This information is for educational purposes only
    and is not a substitute for professional medical
    advice, diagnosis, or treatment.

    <br><br>

    For emergencies, contact appropriate emergency
    medical services.

    </div>
    """,
    unsafe_allow_html=True,
)