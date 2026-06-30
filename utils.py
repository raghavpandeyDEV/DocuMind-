"""
utils.py
PDF loading + chunking helpers.
"""

import os
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(file_path: str) -> List[Document]:
    """
    Load a single PDF file from disk into LangChain Document objects.

    Args:
        file_path: Path to the PDF file.

    Returns:
        List of Document objects (one per page).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    loader = PyMuPDFLoader(file_path)
    return loader.load()


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """
    Split documents into smaller chunks for RAG retrieval.

    Args:
        documents: List of LangChain Document objects.
        chunk_size: Max characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of chunked Document objects.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def save_uploaded_file(uploaded_file, save_dir: str = "uploaded_docs") -> str:
    """
    Persist a Streamlit UploadedFile object to disk.

    Args:
        uploaded_file: Streamlit UploadedFile from st.file_uploader.
        save_dir: Directory to save into.

    Returns:
        Path to the saved file.
    """
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, uploaded_file.name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return file_path
