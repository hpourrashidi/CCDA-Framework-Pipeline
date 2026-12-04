#!/usr/bin/env python3
"""
CCDA Pipeline Demonstration: Operationalizing Computational Critical Discourse Analysis
This script demonstrates the end-to-end computational pipeline using a synthetic benchmark corpus.
It covers:
  Layer 1: Text processing & synthetic chronological corpus
  Layer 2: Topic evolution, semantic co-occurrence network, and change-point detection
  Layer 3: Automated generation of critical inquiries for human-in-the-loop analysis
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from typing import Iterable

 
# 1. Synthetic Chronological Benchmark Corpus

PHASES = {
    "T0": [
        ("2020-01-05", "Iran diplomacy talks agreement sanctions peace"),
        ("2020-01-12", "Iran negotiations diplomacy regional agreement"),
        ("2020-01-19", "leaders discuss peace talks and security"),
        ("2020-01-26", "Iran policy focuses on diplomacy and cooperation"),
    ],
    "T1": [
        ("2020-02-02", "Israel Iran tensions security conflict military"),
        ("2020-02-09", "war threat Iran Israel security forces"),
        ("2020-02-16", "military escalation conflict and regional threat"),
        ("2020-02-23", "Israel conflict dominates security debate"),
    ],
    "T2": [
        ("2020-03-01", "victory resistance Iran war national strength"),
        ("2020-03-08", "victory and security after conflict"),
        ("2020-03-15", "Iran leaders claim victory and resilience"),
        ("2020-03-22", "peace proposal follows war and victory"),
    ],
}

TOPIC_TERMS = {
    "conflict": {"war", "conflict", "military", "tensions", "threat", "security"}
}
SEED_WORDS = ["Iran", "Israel", "war", "victory", "peace", "security"]
TOKEN_RE = re.compile(r"[A-Za-z]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphabetic tokens from a document."""
    return [t.lower() for t in TOKEN_RE.findall(text)]



# 2. Topic Modeling & Probability Extraction

def extract_prob(topic_output, topic_id: int) -> float:
    """Extract and normalize topic probability from (topic_id, score) pairs."""
    scores = dict(topic_output)
    if topic_id not in scores:
        raise ValueError(f"Unknown topic id: {topic_id}")
    total = sum(max(0.0, float(v)) for v in scores.values())
    return max(0.0, float(scores[topic_id])) / total if total else 0.0


def get_topic_evolution(documents_by_phase: dict[str, list[tuple[str, str]]], topic_id: int = 0) -> list[float]:
    """Calculate topic trajectory over chronological phases."""
    if topic_id != 0:
        raise ValueError("Demo dataset contains only topic_id=0 (conflict).")
    result = []
    terms = TOPIC_TERMS["conflict"]
    for docs in documents_by_phase.values():
        tokens = [token for _, text in docs for token in tokenize(text)]
        matches = sum(token in terms for token in tokens)
        result.append(extract_prob([(0, matches), (1, max(0, len(tokens) - matches))], 0))
    return result



# 3. Semantic Network & Topology Metrics

def build_semantic_network(documents: Iterable[str], seed_words: list[str], similarity_threshold: float = 0.12):
    """Build a weighted semantic graph using co-occurrence cosine similarity."""
    docs = [set(tokenize(text)) for text in documents]
    all_terms = sorted(set().union(*docs)) if docs else []
    vectors = {w.lower(): [sum(w.lower() in d and term in d for d in docs) for term in all_terms] for w in seed_words}
    
    graph = {w: {} for w in vectors}
    for a, b in combinations(vectors, 2):
        va, vb = vectors[a], vectors[b]
        denom = math.sqrt(sum(x * x for x in va) * sum(x * x for x in vb))
        score = sum(x * y for x, y in zip(va, vb)) / denom if denom else 0.0
        if score >= similarity_threshold and score > 0:
            graph[a][b] = score
            graph[b][a] = score
    return graph


def calculate_network_metrics(graph: dict[str, dict[str, float]]) -> dict:
    """Compute network density, degree centrality, betweenness, and clustering."""
    nodes = list(graph)
    n = len(nodes)
    edges = sum(len(v) for v in graph.values()) // 2
    degree = {u: len(graph[u]) / (n - 1) if n > 1 else 0.0 for u in nodes}

    # Brandes betweenness centrality
    bet = dict.fromkeys(nodes, 0.0)
    for source in nodes:
        stack, pred = [], {v: [] for v in nodes}
        sigma, dist = dict.fromkeys(nodes, 0), dict.fromkeys(nodes, -1)
        sigma[source], dist[source] = 1, 0
        queue = [source]
        while queue:
            v = queue.pop(0)
            stack.append(v)
            for w in graph[v]:
                if dist[w] < 0:
                    queue.append(w)
                    dist[w] = dist[v] + 1
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)
        delta = dict.fromkeys(nodes, 0.0)
        while stack:
            w = stack.pop()
            for v in pred[w]:
                delta[v] += sigma[v] / sigma[w] * (1 + delta[w])
            if w != source:
                bet[w] += delta[w]

    scale = 2 / ((n - 1) * (n - 2)) if n > 2 else 0.0
    bet = {k: v * scale for k, v in bet.items()}

    # Clustering coefficient
    triangles = 0
    triples = 0
    for u in nodes:
        neighbors = list(graph[u])
        k = len(neighbors)
        triples += k * (k - 1) / 2
        triangles += sum(1 for a, b in combinations(neighbors, 2) if b in graph[a])

    return {
        "density": 2 * edges / (n * (n - 1)) if n > 1 else 0.0,
        "degree_centrality": degree,
        "betweenness_centrality": bet,
        "clustering_coefficient": triangles / triples if triples else 0.0,
    }



# 4. Change-Point Detection (Discourse Shifts)

def detect_discourse_shifts(values: list[float], penalty: float = 0.08) -> list[int]:
    """Detect points where adjacent topic trajectories shift significantly."""
    if len(values) < 2:
        return [len(values)] if values else []
    boundaries = [i for i in range(1, len(values)) if abs(values[i] - values[i - 1]) >= penalty]
    return boundaries + [len(values)]



# 5. Layer 3: Critical Contextual Prompts

def generate_critical_prompts(change_points: list[int], context_data: dict) -> list[dict]:
    """Generate human-in-the-loop qualitative analysis prompts around rupture points."""
    prompts = []
    for cp in change_points:
        if cp >= len(context_data["dates"]):
            continue
        prompts.append({
            "date": context_data["dates"][cp],
            "contextual_window": context_data["texts"][max(0, cp - 1):cp + 2],
            "critical_inquiry": (
                f"What sociopolitical, institutional, or ideological factors explain "
                f"the discursive shift around {context_data['dates'][cp]}?"
            ),
        })
    return prompts



# Main Execution Pipeline

def main() -> None:
    print("=" * 60)
    print("CCDA Computational Pipeline Demonstration")
    print("=" * 60)

    phases = list(PHASES.items())
    topic_evolution = get_topic_evolution(dict(phases))
    print("\n[Layer 2] Topic Probability Evolution ('conflict'):")
    for (name, _), val in zip(phases, topic_evolution):
        print(f"  - Phase {name}: {val:.3f}")

    print("\n[Layer 2] Semantic Network Topological Metrics:")
    for name, docs in phases:
        graph = build_semantic_network((text for _, text in docs), SEED_WORDS)
        metrics = calculate_network_metrics(graph)
        active_nodes = sum(bool(v) for v in graph.values())
        total_edges = sum(map(len, graph.values())) // 2
        print(f"  - Phase {name} -> Nodes: {active_nodes}, Edges: {total_edges}, "
              f"Density: {metrics['density']:.3f}, Clustering: {metrics['clustering_coefficient']:.3f}")

    flat_docs = [(date, text) for _, docs in phases for date, text in docs]
    context_data = {"dates": [d for d, _ in flat_docs], "texts": [t for _, t in flat_docs]}
    phase_boundaries = [sum(len(docs) for _, docs in phases[:i]) for i in range(1, len(phases))]

    prompts = generate_critical_prompts(phase_boundaries, context_data)
    print("\n[Layer 3] Human-in-the-Loop Critical Inquiries Generated:")
    for item in prompts:
        print(f"  - [{item['date']}] {item['critical_inquiry']}")

    print("\n" + "=" * 60)
    print("Execution completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
