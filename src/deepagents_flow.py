from __future__ import annotations

from typing import Any

from src.dependency_bootstrap import ensure_user_site_packages


DEEPAGENTS_INSTRUCTIONS = """You are coordinating a legal-document RAG workflow.

Roles:
- Query planner: classify the legal research question.
- Hybrid retriever: find page-grounded chunks from the PDF corpus.
- Legal analyst: synthesize only from retrieved evidence.
- Citation verifier: reject unsupported claims.
- Final responder: produce the concise answer with citations.

Rules:
- Do not answer from outside knowledge.
- Preserve file and page citations.
- If evidence is insufficient, say so.
"""


def build_deepagents_plan() -> dict[str, Any]:
    """Return the DeepAgents role plan used by the workflow."""
    return {
        "coordinator": "legal_rag_coordinator",
        "instructions": DEEPAGENTS_INSTRUCTIONS,
        "subagents": [
            {
                "name": "query_planner",
                "description": "Routes by issue type: omissions, risk disclosures, fund misconduct, or general securities law.",
            },
            {
                "name": "hybrid_retriever",
                "description": "Uses lexical and domain-weighted similarity over page-aware chunks.",
            },
            {
                "name": "legal_analyst",
                "description": "Creates the grounded answer using only retrieved chunks.",
            },
            {
                "name": "citation_verifier",
                "description": "Checks that claims have source/page support.",
            },
        ],
    }


def create_deep_agent_if_available(model: Any, tools: list[Any]) -> Any:
    """Create a DeepAgents coordinator when the package is installed.

    The exact model/tool instances are injected by the runtime. The repository's
    default CLI path remains dependency-light, but Docker/venv installs can use
    this production adapter.
    """
    ensure_user_site_packages()
    try:
        from deepagents import create_deep_agent
    except ImportError as exc:
        raise RuntimeError(
            "DeepAgents is not installed. Install requirements.txt to use this adapter."
        ) from exc

    plan = build_deepagents_plan()
    return create_deep_agent(
        model=model,
        tools=tools,
        instructions=plan["instructions"],
        subagents=plan["subagents"],
    )
