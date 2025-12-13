import os
import tempfile
from typing import Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from src.backend.config import EMBED_MODEL, THREAD_RETRIEVERS, THREAD_METADATA


def ingest_pdf_for_thread(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Ingest a PDF → split → embed locally → store FAISS retriever in memory.
    No Gemini embeddings are used.
    """
    if not file_bytes:
        raise ValueError("Empty PDF")

    # Save PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        # ---- 1. Load PDF ----
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        # ---- 2. Chunk ----
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=200,
        )
        chunks = splitter.split_documents(docs)

        texts = [c.page_content for c in chunks]
        metadatas = [c.metadata for c in chunks]

        # ---- 3. Local Embeddings (SentenceTransformer) ----
        vectors = EMBED_MODEL.encode(texts).tolist()

        # ---- 4. Build FAISS Index ----
        vector_store = FAISS.from_embeddings(
            embeddings=vectors,
            metadatas=metadatas,
            embedding=EMBED_MODEL,   # used for query embeddings
        )

        retriever = vector_store.as_retriever(search_kwargs={"k": 4})

        # Save retriever + metadata
        THREAD_RETRIEVERS[thread_id] = retriever
        THREAD_METADATA[thread_id] = {
            "filename": filename or os.path.basename(tmp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        return THREAD_METADATA[thread_id]

    finally:
        try:
            os.remove(tmp_path)
        except:
            pass
