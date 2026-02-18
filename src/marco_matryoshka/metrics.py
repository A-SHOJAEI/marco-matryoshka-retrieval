from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

import numpy as np


def load_qrels(path: str) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = defaultdict(set)
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            row = raw.rstrip("\n").split("\t")
            if len(row) < 4:
                continue
            qid, _, pid, rel = row[0], row[1], row[2], int(row[3])
            if rel > 0:
                qrels[qid].add(pid)
    return qrels


def reciprocal_rank_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    for idx, pid in enumerate(ranked[:k], start=1):
        if pid in relevant:
            return 1.0 / float(idx)
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for idx, pid in enumerate(ranked[:k], start=1):
        if pid in relevant:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 1) for i in range(2, ideal_hits + 2))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = len(set(ranked[:k]) & relevant)
    return hits / float(len(relevant))


def aggregate_metrics(
    rankings: dict[str, list[str]],
    qrels: dict[str, set[str]],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    per_query: dict[str, dict[str, float]] = {}
    for qid, ranked in rankings.items():
        relevant = qrels.get(qid, set())
        per_query[qid] = {
            "mrr@10": reciprocal_rank_at_k(ranked, relevant, k=10),
            "ndcg@10": ndcg_at_k(ranked, relevant, k=10),
            "recall@100": recall_at_k(ranked, relevant, k=100),
            "recall@1000": recall_at_k(ranked, relevant, k=1000),
        }

    if not per_query:
        raise ValueError("No rankings were provided for metric aggregation")

    keys = ["mrr@10", "ndcg@10", "recall@100", "recall@1000"]
    aggregated = {
        key: float(np.mean([per_query[qid][key] for qid in per_query])) for key in keys
    }
    return aggregated, per_query


def paired_bootstrap_pvalue(
    baseline_scores: list[float],
    candidate_scores: list[float],
    n_samples: int,
    seed: int,
) -> float:
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError("Baseline and candidate score arrays must have equal length")
    if not baseline_scores:
        return 1.0

    rng = np.random.default_rng(seed)
    baseline_arr = np.asarray(baseline_scores, dtype=np.float64)
    candidate_arr = np.asarray(candidate_scores, dtype=np.float64)
    n = len(baseline_arr)

    observed = candidate_arr.mean() - baseline_arr.mean()
    if observed <= 0:
        return 1.0

    not_better = 0
    for _ in range(n_samples):
        sample_idx = rng.integers(0, n, size=n)
        delta = candidate_arr[sample_idx].mean() - baseline_arr[sample_idx].mean()
        if delta <= 0:
            not_better += 1
    return (not_better + 1) / float(n_samples + 1)
