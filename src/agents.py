from __future__ import annotations

from dataclasses import dataclass

from src.llm import LLMClient
from src.models import DocumentChunk
from src.retrieval import HybridRetriever, RetrievalResult


@dataclass
class RagState:
    question: str
    route: str = "general"
    retrieved: list[RetrievalResult] | None = None
    draft_answer: str = ""
    verified: bool = False
    final_answer: str = ""
    llm_used: bool = False
    llm_error: str = ""


class QueryPlannerAgent:
    def run(self, state: RagState) -> RagState:
        question = state.question.lower()
        if any(term in question for term in ["facebook", "meta", "risk factor", "item 105"]):
            state.route = "risk_disclosure"
        elif any(term in question for term in ["macquarie", "moab", "item 303", "omission"]):
            state.route = "omissions"
        elif any(term in question for term in ["upright", "fund", "fiduciary", "concentration"]):
            state.route = "fund_misconduct"
        else:
            state.route = "general"
        return state


class RetrieverAgent:
    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever

    def run(self, state: RagState) -> RagState:
        route_terms = {
            "risk_disclosure": "Item 105 risk factors materialized risk misleading half-truth",
            "omissions": "Rule 10b-5 omissions Item 303 pure omission half-truth",
            "fund_misconduct": "SEC complaint mutual fund concentration fiduciary public filings",
            "general": "",
        }
        query = f"{state.question} {route_terms[state.route]}".strip()
        state.retrieved = self.retriever.search(query, top_k=7)
        return state


class LegalAnalystAgent:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm

    def run(self, state: RagState) -> RagState:
        results = state.retrieved or []
        if not results:
            state.draft_answer = "I could not find enough document support to answer the question."
            return state

        if self.llm is not None:
            prompt = _build_legal_prompt(state.question, results)
            try:
                llm_answer = self.llm.generate(prompt)
                if llm_answer:
                    state.draft_answer = llm_answer
                    state.llm_used = True
                    return state
            except RuntimeError as exc:
                state.llm_error = str(exc)

        themes = _extract_key_themes([result.chunk for result in results])
        citations = _format_citations(results)
        state.draft_answer = (
            "The documents frame securities-disclosure liability around whether a statement "
            "is misleading in context. A pure silence or missing disclosure is treated differently "
            "from a half-truth: liability is stronger when an issuer has made an affirmative "
            "statement that becomes misleading because important qualifying information was left "
            "out. The Facebook materials focus on risk-factor statements and whether describing "
            "a risk as hypothetical can mislead investors when the risk has already materialized. "
            "The SEC complaint materials extend the corpus into investment-company misconduct, "
            "including concentration-policy violations, fiduciary duties, and allegedly misleading "
            "public filings.\n\n"
            f"Retrieved themes: {themes}\n\n"
            f"Supporting citations: {citations}"
        )
        return state


class CitationVerifierAgent:
    def run(self, state: RagState) -> RagState:
        results = state.retrieved or []
        state.verified = bool(results) and all(result.chunk.source for result in results[:3])
        return state


class FinalResponseAgent:
    def run(self, state: RagState) -> RagState:
        if state.verified:
            state.final_answer = state.draft_answer
        else:
            state.final_answer = (
                f"{state.draft_answer}\n\n"
                "Verification note: citations were incomplete, so treat this as a draft."
            )
        return state


def _extract_key_themes(chunks: list[DocumentChunk]) -> str:
    keywords = [
        "Rule 10b-5",
        "Item 303",
        "Item 105",
        "risk",
        "omission",
        "misleading",
        "fiduciary",
        "concentration",
        "summary judgment",
    ]
    found = []
    joined = "\n".join(chunk.text for chunk in chunks).lower()
    for keyword in keywords:
        if keyword.lower() in joined:
            found.append(keyword)
    return ", ".join(found) if found else "general securities-law disclosure issues"


def _format_citations(results: list[RetrievalResult]) -> str:
    citations = []
    for result in results[:5]:
        chunk = result.chunk
        if chunk.page_start == chunk.page_end:
            page_label = f"p. {chunk.page_start}"
        else:
            page_label = f"pp. {chunk.page_start}-{chunk.page_end}"
        citations.append(f"{chunk.source} {page_label}")
    return "; ".join(citations)


def _build_legal_prompt(question: str, results: list[RetrievalResult]) -> str:
    context_blocks = []
    for index, result in enumerate(results[:4], start=1):
        chunk = result.chunk
        if chunk.page_start == chunk.page_end:
            page_label = f"p. {chunk.page_start}"
        else:
            page_label = f"pp. {chunk.page_start}-{chunk.page_end}"
        text = chunk.text[:1200]
        context_blocks.append(
            f"[{index}] Source: {chunk.source}, {page_label}, score={result.score:.3f}\n{text}"
        )

    context = "\n\n".join(context_blocks)
    return f"""You are a legal research assistant for a securities-law RAG system.

Answer the user's question using only the provided context. Be concise but specific.
Include citations in this format: (filename, p. N) or (filename, pp. N-M).
If the context does not support a claim, say that the provided documents do not establish it.

Question:
{question}

Context:
{context}

Answer:
"""
