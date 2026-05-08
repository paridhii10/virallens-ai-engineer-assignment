from __future__ import annotations

from pathlib import Path

from src.agents import (
    CitationVerifierAgent,
    FinalResponseAgent,
    LegalAnalystAgent,
    QueryPlannerAgent,
    RagState,
    RetrieverAgent,
)
from src.config import get_env, load_dotenv
from src.llm import GeminiClient, GroqClient, LLMClient
from src.models import DocumentChunk
from src.pdf_processing import build_chunks, load_chunks, save_chunks
from src.retrieval import HybridRetriever


def build_or_load_chunks(data_dir: Path, output_dir: Path) -> list[DocumentChunk]:
    chunk_path = output_dir / "chunks.jsonl"
    if chunk_path.exists():
        return load_chunks(chunk_path)

    chunks = build_chunks(data_dir)
    save_chunks(chunks, chunk_path)
    return chunks


def build_llm(use_llm: bool = True) -> tuple[LLMClient | None, str]:
    load_dotenv()
    llm: LLMClient | None = None
    provider = get_env("LLM_PROVIDER", "gemini").lower()
    if use_llm:
        if provider == "groq":
            api_key = get_env("GROQ_API_KEY")
            if api_key and "PASTE_" not in api_key and "your_" not in api_key:
                llm = GroqClient(
                    api_key=api_key,
                    model=get_env("GROQ_MODEL", "llama-3.1-8b-instant"),
                )
        else:
            api_key = get_env("GEMINI_API_KEY")
            if api_key and "PASTE_" not in api_key and "your_" not in api_key:
                llm = GeminiClient(
                    api_key=api_key,
                    model=get_env("GEMINI_MODEL", "gemini-2.0-flash"),
                    fallback_model=get_env("GEMINI_FALLBACK_MODEL", ""),
                )
    return llm, provider if use_llm else "offline"


def run_sample_rag(chunks: list[DocumentChunk], question: str, use_llm: bool = True) -> dict:
    llm, provider = build_llm(use_llm=use_llm)
    retriever = HybridRetriever(chunks)
    state = RagState(question=question)

    for agent in [
        QueryPlannerAgent(),
        RetrieverAgent(retriever),
        LegalAnalystAgent(llm=llm),
        CitationVerifierAgent(),
        FinalResponseAgent(),
    ]:
        state = agent.run(state)

    return state_to_result(state=state, provider=provider)


def state_to_result(state: RagState, provider: str) -> dict:
    return {
        "question": state.question,
        "route": state.route,
        "verified": state.verified,
        "llm_provider": provider,
        "llm_used": state.llm_used,
        "llm_error": state.llm_error,
        "answer": state.final_answer,
        "retrieved": [
            {
                "chunk_id": result.chunk.chunk_id,
                "source": result.chunk.source,
                "page_start": result.chunk.page_start,
                "page_end": result.chunk.page_end,
                "score": result.score,
            }
            for result in (state.retrieved or [])
        ],
    }
