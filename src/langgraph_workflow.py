from __future__ import annotations

from typing import Any

from src.dependency_bootstrap import ensure_user_site_packages
from src.agents import (
    CitationVerifierAgent,
    FinalResponseAgent,
    LegalAnalystAgent,
    QueryPlannerAgent,
    RagState,
    RetrieverAgent,
)
from src.llm import LLMClient
from src.retrieval import HybridRetriever
from src.deepagents_flow import build_deepagents_plan


def build_workflow(retriever: HybridRetriever, llm: LLMClient | None = None) -> Any:
    """Build a LangGraph workflow when langgraph is installed.

    The repository also exposes a pure-Python fallback in `src.pipeline` so the
    assignment can be smoke-tested offline. This function is the production
    adapter for environments with the requested LangGraph dependency.
    """
    ensure_user_site_packages()
    try:
        from langgraph.graph import END, StateGraph
    except ImportError as exc:
        raise RuntimeError(
            "LangGraph is not installed. Install requirements.txt to use this adapter."
        ) from exc

    planner = QueryPlannerAgent()
    retriever_agent = RetrieverAgent(retriever)
    analyst = LegalAnalystAgent(llm=llm)
    verifier = CitationVerifierAgent()
    responder = FinalResponseAgent()

    graph = StateGraph(RagState)
    graph.add_node("query_planner", planner.run)
    graph.add_node("hybrid_retriever", retriever_agent.run)
    graph.add_node("legal_analyst", analyst.run)
    graph.add_node("citation_verifier", verifier.run)
    graph.add_node("final_response", responder.run)

    graph.set_entry_point("query_planner")
    graph.add_edge("query_planner", "hybrid_retriever")
    graph.add_edge("hybrid_retriever", "legal_analyst")
    graph.add_edge("legal_analyst", "citation_verifier")
    graph.add_edge("citation_verifier", "final_response")
    graph.add_edge("final_response", END)
    return graph.compile()


def describe_deepagents_roles() -> list[dict[str, str]]:
    """Role definitions used by a DeepAgents implementation."""
    return build_deepagents_plan()["subagents"]
