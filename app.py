"""
app.py
Streamlit frontend: upload a PDF, build a FAISS index, ask questions
against an agentic RAG (LangGraph) pipeline.
"""

import streamlit as st

from utils import load_pdf, split_documents, save_uploaded_file
from rag import get_embeddings, get_llm, build_vectorstore, AgenticRAGPipeline

st.set_page_config(page_title="AI Document Q&A", page_icon="📄", layout="centered")
st.title("📄 AI Document Q&A")
st.caption("Upload a PDF, then ask questions about it. Agentic RAG, powered by Groq + FAISS.")

# ---- session state ----
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


@st.cache_resource(show_spinner=False)
def _load_models():
    return get_embeddings(), get_llm()


def build_pipeline(file_path: str) -> AgenticRAGPipeline:
    embeddings, llm = _load_models()
    pages = load_pdf(file_path)
    chunks = split_documents(pages)
    vectorstore = build_vectorstore(chunks, embeddings)
    return AgenticRAGPipeline(vectorstore, llm)


# ---- sidebar: upload ----
with st.sidebar:
    st.header("Upload a document")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_file is not None:
        if st.session_state.doc_name != uploaded_file.name:
            with st.spinner("Indexing document..."):
                file_path = save_uploaded_file(uploaded_file)
                try:
                    st.session_state.pipeline = build_pipeline(file_path)
                    st.session_state.doc_name = uploaded_file.name
                    st.session_state.chat_history = []
                    st.success(f"Indexed: {uploaded_file.name}")
                except Exception as e:
                    st.error(f"Failed to index document: {e}")

    if st.session_state.doc_name:
        st.info(f"Active document: **{st.session_state.doc_name}**")

# ---- main: chat ----
if st.session_state.pipeline is None:
    st.warning("Upload a PDF from the sidebar to get started.")
else:
    question = st.chat_input("Ask a question about the document...")

    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            if turn["sources"]:
                st.caption("Sources: " + ", ".join(turn["sources"]))

    if question:
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = st.session_state.pipeline.ask(question)
                except Exception as e:
                    result = {"answer": f"Error: {e}", "sources": []}

            st.markdown(result["answer"])
            if result["sources"]:
                st.caption("Sources: " + ", ".join(result["sources"]))

        st.session_state.chat_history.append({
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
        })
