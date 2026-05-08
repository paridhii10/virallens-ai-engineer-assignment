# AI Engineer Assignment - Virallens

This repository contains my solution for both assignment questions over the provided securities-law PDF corpus.

The corpus contains Supreme Court opinions/briefs, SEC litigation material, and district-court securities-law orders involving Rule 10b-5, Item 303, Item 105, risk disclosures, omissions, fiduciary duties, and investment-company misconduct.

## Deliverables

- Runnable Python repo with a sample `main.py`.
- Dockerfile.
- Multi-agent RAG workflow with LangChain/LangGraph/DeepAgents adapters.
- Chunking, retrieval, citation verification, and LLM answer synthesis.
- Custom domain embedder experiment with clustering metrics and visual outputs.
- Raw dump of referred resources in `outputs/resources_raw_dump.md`.

## Design Decisions

I used a hybrid retrieval approach because this corpus is legal/regulatory text. Exact phrases such as `Rule 10b-5`, `Item 303`, `Item 105`, `risk factor`, and `material omission` matter a lot, so relying only on dense semantic search would be risky. The retriever therefore combines term-based matching with domain-weighted legal phrase matching and keeps page metadata attached to every chunk.

The implementation has two execution paths. The default path in `src/pipeline.py` is dependency-light and easy to smoke test. The assignment-specific adapters for LangChain, LangGraph, and DeepAgents are included separately so the same design can run in a fuller agent stack without making basic local execution fragile.

## Q1: Multi-Agent RAG

### Agent Roles

- Query planner: classifies the question into omissions, risk disclosures, fund misconduct, or general securities-law research.
- Hybrid retriever: retrieves page-aware chunks with lexical and domain-weighted similarity.
- Legal analyst: synthesizes an answer from retrieved evidence only.
- Citation verifier: checks that answers preserve document/page support.
- Final responder: returns the final answer and citations.

### LangGraph Flow

```text
question
  -> query_planner
  -> hybrid_retriever
  -> legal_analyst
  -> citation_verifier
  -> final_response
```

The runnable fallback lives in `src/pipeline.py`. The LangGraph production adapter lives in `src/langgraph_workflow.py`.

### DeepAgents Flow

`src/deepagents_flow.py` defines the DeepAgents coordinator plan and subagent roles. The plan mirrors the same stages used by the runnable RAG workflow: planning, retrieval, legal analysis, and citation checking.

### LangChain Boundary

`src/langchain_adapter.py` converts internal page-aware chunks into LangChain `Document` objects. I kept this as an adapter instead of forcing all code through LangChain because the custom page metadata and hybrid retrieval logic are easier to inspect and test directly.

### Chunking Methodology

PDF text is extracted page by page. The chunker keeps page metadata, groups paragraphs into about 850-word chunks, and carries about 120 words of overlap. This is useful for legal documents because issue statements, holdings, and reasoning often span adjacent paragraphs.

### LLM Provider

The default provider is Groq:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

Gemini is also supported:

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_key_here
GEMINI_MODEL=gemini-2.0-flash
GEMINI_FALLBACK_MODEL=gemini-2.0-flash-lite
```

Rate limiting and transient API failures are handled with retry/backoff. If an API call fails, the app falls back to a deterministic local answer so the repo remains runnable.

## Q2: Custom Embedder Experiment

The experiment is in `src/experiments/embedding_experiment.py`. It is intentionally lightweight because the assignment notes that the approach is what matters and long embedding lengths are not required.

It compares:

- Baseline embedder: hashed unigram vectors.
- Domain embedder: TF-IDF-style legal vectors using unigrams, bigrams, trigrams, and boosted securities-law phrases.

Generated outputs:

- `outputs/embedding_metrics.json`: silhouette score, Davies-Bouldin score, and cluster sizes.
- `outputs/cluster_projection.svg`: 2D visual cluster projection.
- `outputs/cluster_assignments.json`: chunk-to-cluster map.
- `outputs/neighbor_checks.json`: nearest-neighbor similarity checks.
- `outputs/embedding_summary.md`: short findings/challenges/model behavior summary.
- `outputs/resources_raw_dump.md`: raw resource/concept dump.

## Quick Start

Create `.env` from `.env.example` and add your API key. Then:

```powershell
python main.py
```

Run without any API call:

```powershell
python main.py --offline
```

Run a custom question:

```powershell
python main.py --question "What is the difference between a pure omission and a half-truth?"
```

Run through the LangGraph workflow after installing dependencies:

```powershell
python main.py --workflow langgraph
```

Run the embedder experiment:

```powershell
python -m src.experiments.embedding_experiment
```

If the PDFs are not inside this repository's `data/` folder, pass the original path:

```powershell
python main.py --data-dir "C:\Users\HP\Downloads\AIEngineerAssignment-Virallens\AIEngineerAssignment-Virallens\data"
```

## Docker

```powershell
docker build -t virallens-ai-assignment .
docker run --env-file .env virallens-ai-assignment
```

Offline Docker run:

```powershell
docker run virallens-ai-assignment python main.py --offline
```

LangGraph Docker run:

```powershell
docker run --env-file .env virallens-ai-assignment python main.py --workflow langgraph
```

## Project Structure

```text
data/                         Provided PDFs
main.py                       Sample entry point
src/pdf_processing.py         PDF extraction and chunking
src/retrieval.py              Hybrid retriever
src/agents.py                 Agent roles
src/pipeline.py               Runnable orchestration fallback
src/langchain_adapter.py      LangChain Document adapter
src/langgraph_workflow.py     LangGraph workflow adapter
src/deepagents_flow.py        DeepAgents coordinator plan
src/llm.py                    Groq/Gemini clients with retry handling
src/experiments/              Q2 embedding and clustering experiment
outputs/                      Generated run artifacts
```

## Current Findings

On the provided five-document corpus, the baseline hashed representation currently has stronger separation metrics than the lightweight domain vector. The domain vector is still useful for interpretability because it boosts legal phrases such as Rule 10b-5, Item 303, Item 105, risk factors, material facts, fiduciary duties, and public filings.

The main limitation is corpus size. A production-grade domain embedder would be trained on a larger set of SEC complaints, securities briefs, judicial opinions, and labeled legal issue pairs.

## Limitations

- The custom embedder is a compact domain-weighted vectorizer, not a fine-tuned transformer. This was a deliberate choice for a small sample corpus and a reproducible assignment setup.
- The RAG workflow uses retrieved context and page citations, but it is not a substitute for legal advice.
- The DeepAgents integration is represented as a coordinator plan and creation adapter. The main runnable agent orchestration is exposed through the fallback path and the LangGraph path.
