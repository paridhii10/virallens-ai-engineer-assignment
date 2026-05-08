# Submission Checklist

## Final Commands To Verify

```powershell
python main.py
python main.py --workflow langgraph
python -m src.experiments.embedding_experiment
docker build -t virallens-ai-assignment .
docker run virallens-ai-assignment python main.py --offline
docker run --env-file .env virallens-ai-assignment
docker run --env-file .env virallens-ai-assignment python main.py --workflow langgraph
```

## Include

- `README.md`
- `Dockerfile`
- `.dockerignore`
- `.env.example`
- `requirements.txt`
- `main.py`
- `src/`
- `data/`
- `outputs/`
- `SUBMISSION_CHECKLIST.md`

## Do Not Include

- `.env`
- `.venv/`
- `__pycache__/`
- `.git/`

## Assignment Coverage

- Q1 multi-agent RAG workflow: covered in `main.py`, `src/pipeline.py`, `src/agents.py`, `src/retrieval.py`, `src/langgraph_workflow.py`, `src/langchain_adapter.py`, and `src/deepagents_flow.py`.
- Q2 custom embedder and clustering: covered in `src/experiments/embedding_experiment.py`.
- Metrics/visualizations: saved under `outputs/`.
- Raw resource dump: `outputs/resources_raw_dump.md`.
- Docker deliverable: `Dockerfile`.
