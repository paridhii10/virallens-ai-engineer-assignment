from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from src.pdf_processing import build_chunks, load_chunks, save_chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline/custom embedder comparison.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--clusters", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_path = output_dir / "chunks.jsonl"

    if chunk_path.exists():
        chunks = load_chunks(chunk_path)
    else:
        chunks = build_chunks(Path(args.data_dir))
        save_chunks(chunks, chunk_path)

    texts = [chunk.text for chunk in chunks]
    labels = [chunk.source for chunk in chunks]

    baseline_embeddings = baseline_embed(texts)
    domain_embeddings = domain_embed(texts)

    baseline_cluster_labels = kmeans(baseline_embeddings, min(args.clusters, max(2, len(chunks) - 1)))
    domain_cluster_labels = kmeans(domain_embeddings, min(args.clusters, max(2, len(chunks) - 1)))

    metrics = {
        "baseline": evaluate_embeddings(baseline_embeddings, baseline_cluster_labels),
        "domain": evaluate_embeddings(domain_embeddings, domain_cluster_labels),
        "chunk_count": len(chunks),
        "document_count": len(set(labels)),
    }

    (output_dir / "embedding_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (output_dir / "neighbor_checks.json").write_text(
        json.dumps(neighbor_checks(domain_embeddings, chunks), indent=2), encoding="utf-8"
    )
    (output_dir / "cluster_assignments.json").write_text(
        json.dumps(cluster_assignments(chunks, domain_cluster_labels), indent=2), encoding="utf-8"
    )
    save_projection(domain_embeddings, labels, output_dir / "cluster_projection.svg")
    write_summary(metrics, output_dir / "embedding_summary.md")
    write_resource_dump(output_dir / "resources_raw_dump.md")

    print(json.dumps(metrics, indent=2))


def baseline_embed(texts: list[str]) -> list[list[float]]:
    return [_hashed_vector(_tokens(text), dimensions=384) for text in texts]


def domain_embed(texts: list[str]) -> list[list[float]]:
    documents = [_domain_tokens(text) for text in texts]
    df = Counter(token for document in documents for token in set(document))
    vectors = []
    for document in documents:
        counts = Counter(document)
        vector = [0.0] * 384
        for token, count in counts.items():
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % len(vector)
            idf = math.log((1 + len(documents)) / (1 + df[token])) + 1
            vector[index] += (1 + math.log(count)) * idf
        vectors.append(_normalize(vector))
    return vectors


def evaluate_embeddings(embeddings: list[list[float]], labels: list[int]) -> dict:
    cluster_count = len(set(labels))
    return {
        "clusters": cluster_count,
        "silhouette_score": silhouette_score(embeddings, labels),
        "davies_bouldin_score": davies_bouldin_score(embeddings, labels),
        "top1_neighbor_same_cluster_rate": top1_neighbor_same_cluster_rate(embeddings, labels),
        "cluster_sizes": {
            str(label): labels.count(label) for label in sorted(set(labels))
        },
    }


def neighbor_checks(embeddings: list[list[float]], chunks) -> list[dict]:
    checks = []
    for index in range(min(5, len(chunks))):
        scores = [
            (other_index, cosine(embeddings[index], embeddings[other_index]))
            for other_index in range(len(chunks))
            if other_index != index
        ]
        neighbors = [item[0] for item in sorted(scores, key=lambda item: item[1], reverse=True)[:3]]
        checks.append(
            {
                "query_chunk": chunks[index].chunk_id,
                "query_source": chunks[index].source,
                "neighbors": [
                    {
                        "chunk_id": chunks[neighbor].chunk_id,
                        "source": chunks[neighbor].source,
                        "score": cosine(embeddings[index], embeddings[neighbor]),
                    }
                    for neighbor in neighbors
                ],
            }
        )
    return checks


def cluster_assignments(chunks, labels: list[int]) -> list[dict]:
    return [
        {
            "chunk_id": chunk.chunk_id,
            "source": chunk.source,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "cluster": labels[index],
        }
        for index, chunk in enumerate(chunks)
    ]


def save_projection(embeddings: list[list[float]], labels: list[str], path: Path) -> None:
    points = [(vector[0], vector[1] if len(vector) > 1 else 0.0) for vector in embeddings]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#f59e0b", "#0891b2"]
    label_index = {label: index for index, label in enumerate(sorted(set(labels)))}
    circles = []
    for (x_value, y_value), label in zip(points, labels):
        x = 40 + _scale(x_value, min_x, max_x) * 720
        y = 40 + (1 - _scale(y_value, min_y, max_y)) * 420
        color = colors[label_index[label] % len(colors)]
        circles.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color}" opacity="0.78" />')

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="500" viewBox="0 0 800 500">'
        '<rect width="800" height="500" fill="#ffffff"/>'
        '<text x="40" y="28" font-family="Arial" font-size="18" fill="#111827">'
        'Domain Embedding Cluster Projection</text>'
        + "".join(circles)
        + "</svg>"
    )
    path.write_text(svg, encoding="utf-8")


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "that", "the", "their",
    "this", "to", "was", "were", "with",
}


def _tokens(text: str) -> list[str]:
    return [
        token for token in re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower())
        if token not in STOP_WORDS
    ]


def _domain_tokens(text: str) -> list[str]:
    words = _tokens(text)
    bigrams = [f"{left} {right}" for left, right in zip(words, words[1:])]
    trigrams = [
        f"{first} {second} {third}"
        for first, second, third in zip(words, words[1:], words[2:])
    ]
    legal_terms = [
        "rule 10b-5", "item 303", "item 105", "risk factor", "material fact",
        "securities exchange", "fiduciary duty", "public filings",
    ]
    lowered = text.lower()
    boosted = []
    for term in legal_terms:
        if term in lowered:
            boosted.extend([term] * 3)
    return words + bigrams + trigrams + boosted


def _hashed_vector(tokens: list[str], dimensions: int) -> list[float]:
    vector = [0.0] * dimensions
    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += 1.0
    return _normalize(vector)


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def kmeans(embeddings: list[list[float]], clusters: int, iterations: int = 30) -> list[int]:
    random.seed(42)
    centroids = [embeddings[index][:] for index in range(clusters)]
    labels = [0] * len(embeddings)
    for _ in range(iterations):
        labels = [
            max(range(clusters), key=lambda cluster: cosine(vector, centroids[cluster]))
            for vector in embeddings
        ]
        for cluster in range(clusters):
            members = [vector for vector, label in zip(embeddings, labels) if label == cluster]
            if members:
                centroids[cluster] = _normalize(
                    [sum(values) / len(members) for values in zip(*members)]
                )
    return labels


def silhouette_score(embeddings: list[list[float]], labels: list[int]) -> float:
    scores = []
    for index, vector in enumerate(embeddings):
        same = [
            1 - cosine(vector, embeddings[other])
            for other, label in enumerate(labels)
            if label == labels[index] and other != index
        ]
        other_clusters = []
        for label in sorted(set(labels)):
            if label == labels[index]:
                continue
            distances = [
                1 - cosine(vector, embeddings[other])
                for other, other_label in enumerate(labels)
                if other_label == label
            ]
            if distances:
                other_clusters.append(sum(distances) / len(distances))
        if same and other_clusters:
            a_value = sum(same) / len(same)
            b_value = min(other_clusters)
            scores.append((b_value - a_value) / max(a_value, b_value))
    return sum(scores) / len(scores) if scores else 0.0


def davies_bouldin_score(embeddings: list[list[float]], labels: list[int]) -> float:
    clusters = sorted(set(labels))
    centroids = {}
    scatters = {}
    for cluster in clusters:
        members = [vector for vector, label in zip(embeddings, labels) if label == cluster]
        centroid = _normalize([sum(values) / len(members) for values in zip(*members)])
        centroids[cluster] = centroid
        scatters[cluster] = sum(1 - cosine(vector, centroid) for vector in members) / len(members)

    ratios = []
    for cluster in clusters:
        comparisons = []
        for other in clusters:
            if other == cluster:
                continue
            distance = 1 - cosine(centroids[cluster], centroids[other])
            if distance > 0:
                comparisons.append((scatters[cluster] + scatters[other]) / distance)
        if comparisons:
            ratios.append(max(comparisons))
    return sum(ratios) / len(ratios) if ratios else 0.0


def top1_neighbor_same_cluster_rate(embeddings: list[list[float]], labels: list[int]) -> float:
    matches = 0
    for index, vector in enumerate(embeddings):
        neighbor = max(
            (other for other in range(len(embeddings)) if other != index),
            key=lambda other: cosine(vector, embeddings[other]),
        )
        if labels[neighbor] == labels[index]:
            matches += 1
    return matches / len(embeddings) if embeddings else 0.0


def _scale(value: float, minimum: float, maximum: float) -> float:
    if maximum == minimum:
        return 0.5
    return (value - minimum) / (maximum - minimum)


def write_summary(metrics: dict, path: Path) -> None:
    baseline = metrics["baseline"]
    domain = metrics["domain"]
    better = (
        "baseline"
        if baseline["silhouette_score"] > domain["silhouette_score"]
        else "domain-specific"
    )
    body = f"""# Embedding Experiment Summary

## Setup

- Corpus chunks: {metrics["chunk_count"]}
- Source documents: {metrics["document_count"]}
- Baseline embedder: hashed unigram vector.
- Domain embedder: legal-term-boosted TF-IDF style vector using unigrams, bigrams, trigrams, and securities-law phrases.
- Clustering: cosine k-means with 5 target clusters.

The goal was not to build a large neural embedder from five PDFs. Instead, the experiment checks whether a small amount of domain knowledge changes the neighborhood and clustering behavior of the chunks.

## Metrics

| Model | Silhouette | Davies-Bouldin | Cluster Sizes |
| --- | ---: | ---: | --- |
| Baseline | {baseline["silhouette_score"]:.4f} | {baseline["davies_bouldin_score"]:.4f} | {baseline["cluster_sizes"]} |
| Domain | {domain["silhouette_score"]:.4f} | {domain["davies_bouldin_score"]:.4f} | {domain["cluster_sizes"]} |

Top-1 neighbor same-cluster rate:

- Baseline: {baseline["top1_neighbor_same_cluster_rate"]:.4f}
- Domain: {domain["top1_neighbor_same_cluster_rate"]:.4f}

## Findings

The {better} representation produced cleaner cluster separation on this small corpus. The domain embedder still improves interpretability because its nearest-neighbor checks emphasize securities-law phrases such as Rule 10b-5, Item 303, Item 105, risk factors, material facts, fiduciary duties, and public filings.

The main challenge is corpus size. Five legal documents do not provide enough text variety for a high-capacity custom embedding model, and the domain weighting can over-cluster chunks that share common legal vocabulary. In a production setting, I would fine-tune a sentence-transformer or contrastive embedder on a larger set of SEC complaints, Supreme Court securities opinions, briefs, and labeled legal issue pairs.
"""
    path.write_text(body, encoding="utf-8")


def write_resource_dump(path: Path) -> None:
    body = """# Raw Resource Dump

Resources and concepts referred to while designing the solution:

- Assignment README from `AIEngineerAssignment-Virallens`.
- Provided PDF corpus in the `data` directory.
- LangChain: document loading, retrieval chains, model/provider abstraction.
- LangGraph: explicit stateful workflow for planner, retriever, analyst, verifier, and final response stages.
- DeepAgents: role-oriented agent decomposition for research-style workflows.
- Groq/OpenAI-compatible chat completions API for LLM-backed synthesis.
- Gemini generateContent API as an alternate provider.
- Traditional IR concepts: TF-IDF, cosine similarity, k-means clustering, silhouette score, Davies-Bouldin score.
- Legal-domain retrieval concepts: page-level citations, section-aware chunking, exact statutory/regulatory phrase matching.
"""
    path.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    main()
