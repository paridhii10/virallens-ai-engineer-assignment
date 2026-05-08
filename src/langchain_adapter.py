from __future__ import annotations

from typing import Any

from src.dependency_bootstrap import ensure_user_site_packages
from src.models import DocumentChunk


def chunks_to_langchain_documents(chunks: list[DocumentChunk]) -> list[Any]:
    """Convert internal chunks to LangChain Document objects.

    This adapter keeps the core pipeline dependency-light for local smoke tests,
    while still providing the LangChain document boundary expected in the
    assignment's production environment.
    """
    ensure_user_site_packages()
    try:
        from langchain_core.documents import Document
    except ImportError as exc:
        raise RuntimeError(
            "LangChain is not installed. Install requirements.txt to use this adapter."
        ) from exc

    documents = []
    for chunk in chunks:
        documents.append(
            Document(
                page_content=chunk.text,
                metadata={
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                },
            )
        )
    return documents


def describe_langchain_retriever() -> dict[str, str]:
    return {
        "document_boundary": "src.langchain_adapter.chunks_to_langchain_documents",
        "retriever": "src.retrieval.HybridRetriever",
        "reason": (
            "The custom retriever keeps legal phrase matching and page metadata "
            "visible while still exposing chunks as LangChain Documents."
        ),
    }
