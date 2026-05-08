from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.agents import RagState
from src.langgraph_workflow import build_workflow
from src.pipeline import build_llm, build_or_load_chunks, run_sample_rag, state_to_result
from src.retrieval import HybridRetriever


DEFAULT_QUESTION = (
    "Across the provided documents, when can an omission or risk disclosure "
    "be misleading under Rule 10b-5?"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Virallens legal RAG sample.")
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory containing assignment PDFs. Defaults to ./data.",
    )
    parser.add_argument("--output-dir", default="outputs", help="Directory for generated artifacts.")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="Question to ask the RAG workflow.")
    parser.add_argument("--offline", action="store_true", help="Disable Gemini and use local fallback.")
    parser.add_argument(
        "--workflow",
        choices=["fallback", "langgraph"],
        default="fallback",
        help="Workflow runner to use. LangGraph requires dependencies from requirements.txt.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Could not find data directory: {data_dir}. "
            "Place the assignment PDFs in ./data or pass --data-dir."
        )

    chunks = build_or_load_chunks(data_dir=data_dir, output_dir=output_dir)
    if args.workflow == "langgraph":
        llm, provider = build_llm(use_llm=not args.offline)
        try:
            graph = build_workflow(retriever=HybridRetriever(chunks), llm=llm)
        except RuntimeError as exc:
            raise SystemExit(f"[Workflow] {exc}") from exc
        final_state = graph.invoke(RagState(question=args.question))
        if isinstance(final_state, dict):
            final_state = RagState(**final_state)
        result = state_to_result(state=final_state, provider=provider)
    else:
        result = run_sample_rag(chunks=chunks, question=args.question, use_llm=not args.offline)

    answer_path = output_dir / "rag_answer.json"
    answer_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if result["llm_used"]:
        print(f"[LLM] {result['llm_provider']} answer synthesis used.")
    elif result["llm_error"]:
        print(
            f"[LLM] {result['llm_provider']} unavailable, used offline fallback. "
            f"Reason: {result['llm_error']}"
        )
    else:
        print("[LLM] Offline fallback used.")

    print(result["answer"])
    print(f"\nSaved answer to {answer_path}")


if __name__ == "__main__":
    main()
