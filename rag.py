"""
rag.py
Agentic RAG core: embeddings, FAISS vector store, and a small
LangGraph workflow (decide -> retrieve -> generate).
"""

import os
from typing import List, TypedDict

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

load_dotenv()

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "llama-3.1-8b-instant"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise EnvironmentError(
        "GROQ_API_KEY not found. Add it to your .env file."
    )

SKIP_RETRIEVAL_PHRASES = [
    "hi", "hello", "hey", "thanks", "thank you", "bye", "goodbye",
    "who are you", "what are you", "what can you do", "what is your name",
    "how are you", "good morning", "good evening",
]


class AgentState(TypedDict):
    question: str
    documents: List[Document]
    answer: str
    needs_retrieval: bool
    sources: List[str]


def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the sentence-transformer embedding model."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def get_llm() -> ChatGroq:
    """Load the Groq-hosted LLM."""
    return ChatGroq(model_name=LLM_MODEL_NAME, groq_api_key=GROQ_API_KEY, max_tokens=800)


def build_vectorstore(chunks: List[Document], embeddings: HuggingFaceEmbeddings) -> FAISS:
    """
    Build an in-memory FAISS vector store from document chunks.

    Args:
        chunks: Chunked Document objects.
        embeddings: Embedding model.

    Returns:
        A FAISS vector store instance.
    """
    if not chunks:
        raise ValueError("No chunks provided to build_vectorstore.")
    return FAISS.from_documents(chunks, embeddings)


class AgenticRAGPipeline:
    """
    Wraps a FAISS retriever + LLM into a small LangGraph agentic workflow.

    Graph:
        decide -> (retrieve -> generate) | (generate)
    """

    def __init__(self, vectorstore: FAISS, llm: ChatGroq, top_k: int = 6):
        self.retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
        self.llm = llm
        self.app = self._build_graph()

    # ---- graph nodes ----

    def _decide_retrieval(self, state: AgentState) -> AgentState:
        """
        Decide whether this question needs document retrieval at all.

        Skips retrieval for: greetings, small talk, and meta questions
        about the assistant itself (e.g. "hi", "who are you"). Anything
        else is treated as a document question and retrieved.
        """
        question = state["question"].strip().lower().rstrip("?!. ")

        is_skip_phrase = any(
            question == phrase or question.startswith(phrase + " ")
            for phrase in SKIP_RETRIEVAL_PHRASES
        )
        is_too_short_for_a_real_question = len(question.split()) <= 2 and not any(
            q in question for q in ["what", "how", "why", "who", "when", "where"]
        )

        needs_retrieval = not (is_skip_phrase or is_too_short_for_a_real_question)
        return {**state, "needs_retrieval": needs_retrieval}

    def _retrieve_documents(self, state: AgentState) -> AgentState:
        docs = self.retriever.invoke(state["question"])
        return {**state, "documents": docs}

    def _generate_answer(self, state: AgentState) -> AgentState:
        documents = state.get("documents", [])

        if documents:
            context = "\n\n".join(doc.page_content for doc in documents)
            prompt = f"""You are a helpful assistant answering questions about a document.
Use ONLY the context below to answer. If the answer isn't in the context, say you don't know.

Give a complete, well-explained answer (2-5 sentences for most questions, more if the topic needs it).
Don't just give a one-line definition — explain it the way you would to someone studying the topic,
including relevant details, examples, or reasoning found in the context.

Context:
{context}

Question:
{state['question']}

Answer:"""
            sources = sorted({
                f"page {doc.metadata.get('page', '?')}" for doc in documents
            })
        else:
            prompt = (
                "You are a helpful assistant for a document Q&A tool. "
                "The user's message doesn't need document lookup. "
                f"Respond naturally:\n\n{state['question']}"
            )
            sources = []

        response = self.llm.invoke(prompt)
        return {**state, "answer": response.content, "sources": sources}

    def _should_retrieve(self, state: AgentState) -> str:
        return "retrieve" if state["needs_retrieval"] else "generate"

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("decide", self._decide_retrieval)
        workflow.add_node("retrieve", self._retrieve_documents)
        workflow.add_node("generate", self._generate_answer)

        workflow.set_entry_point("decide")
        workflow.add_conditional_edges(
            "decide",
            self._should_retrieve,
            {"retrieve": "retrieve", "generate": "generate"},
        )
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def ask(self, question: str) -> dict:
        """
        Run the agentic RAG graph for a single question.

        Returns:
            dict with keys: question, answer, sources
        """
        initial_state: AgentState = {
            "question": question,
            "documents": [],
            "answer": "",
            "needs_retrieval": False,
            "sources": [],
        }
        result = self.app.invoke(initial_state)
        return {
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
        }