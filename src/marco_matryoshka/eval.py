from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from rank_bm25 import BM25Okapi

from .config import ProjectConfig
from .io_utils import ensure_dir, read_jsonl, write_json
from .metrics import aggregate_metrics, load_qrels, paired_bootstrap_pvalue
from .models import BiEncoder
from .report import write_report

try:
    import faiss
except Exception:  # pragma: no cover - optional dependency in smoke mode
    faiss = None


def _load_corpus_and_queries(cfg: ProjectConfig) -> tuple[list[str], list[str], list[str], list[str]]:
    processed_dir = Path(cfg.paths["data_dir"]) / "processed"
    corpus_rows = read_jsonl(processed_dir / "corpus.jsonl")
    query_rows = read_jsonl(processed_dir / "dev_queries.jsonl")

    corpus_pids = [row["pid"] for row in corpus_rows]
    corpus_texts = [row["text"] for row in corpus_rows]
    query_ids = [row["qid"] for row in query_rows]
    query_texts = [row["text"] for row in query_rows]
    return corpus_pids, corpus_texts, query_ids, query_texts


def _encode_texts(model: BiEncoder, texts: list[str], batch_size: int, device: torch.device) -> np.ndarray:
    embeddings: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            emb = model.encode(batch).to(device)
            embeddings.append(emb.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(embeddings, axis=0)


def _make_retriever(
    corpus_emb: np.ndarray,
    use_faiss: bool,
) -> Callable[[np.ndarray, int], np.ndarray]:
    dim = corpus_emb.shape[1]

    if use_faiss and faiss is not None:
        index = faiss.IndexFlatIP(dim)
        index.add(corpus_emb)

        def _search(query: np.ndarray, k: int) -> np.ndarray:
            _scores, idx = index.search(query.reshape(1, -1), k)
            return idx[0]

        return _search

    def _search_numpy(query: np.ndarray, k: int) -> np.ndarray:
        scores = np.dot(corpus_emb, query)
        k = min(k, len(scores))
        best = np.argpartition(scores, -k)[-k:]
        best = best[np.argsort(scores[best])[::-1]]
        return best

    return _search_numpy


def _evaluate_with_dense_embeddings(
    query_emb: np.ndarray,
    corpus_emb: np.ndarray,
    query_ids: list[str],
    corpus_pids: list[str],
    qrels: dict[str, set[str]],
    use_faiss: bool,
    topk: int,
    target_recall: float,
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, list[str]], list[float]]:
    search = _make_retriever(corpus_emb=corpus_emb, use_faiss=use_faiss)

    rankings: dict[str, list[str]] = {}
    latencies_ms: list[float] = []

    for qid, qvec in zip(query_ids, query_emb):
        start = time.perf_counter()
        idxs = search(qvec, k=topk)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)
        rankings[qid] = [corpus_pids[i] for i in idxs]

    metrics, per_query = aggregate_metrics(rankings=rankings, qrels=qrels)
    total_sec = max(sum(latencies_ms) / 1000.0, 1e-9)
    metrics["p95_latency_ms"] = float(np.percentile(latencies_ms, 95))
    metrics["qps"] = float(len(query_ids) / total_sec)
    metrics["index_memory_gb"] = float(corpus_emb.nbytes / 1e9)
    metrics["qps_at_target_recall"] = (
        metrics["qps"] if metrics["recall@1000"] >= target_recall else 0.0
    )

    return metrics, per_query, rankings, latencies_ms


def _evaluate_bm25(
    corpus_texts: list[str],
    corpus_pids: list[str],
    query_ids: list[str],
    query_texts: list[str],
    qrels: dict[str, set[str]],
    topk: int,
    target_recall: float,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    tokenized_corpus = [text.lower().split() for text in corpus_texts]
    bm25 = BM25Okapi(tokenized_corpus)

    rankings: dict[str, list[str]] = {}
    latencies_ms: list[float] = []
    for qid, query in zip(query_ids, query_texts):
        start = time.perf_counter()
        scores = bm25.get_scores(query.lower().split())
        k = min(topk, len(scores))
        idx = np.argpartition(scores, -k)[-k:]
        idx = idx[np.argsort(scores[idx])[::-1]]
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        rankings[qid] = [corpus_pids[i] for i in idx]

    metrics, per_query = aggregate_metrics(rankings, qrels)
    total_sec = max(sum(latencies_ms) / 1000.0, 1e-9)
    metrics["p95_latency_ms"] = float(np.percentile(latencies_ms, 95))
    metrics["qps"] = float(len(query_ids) / total_sec)
    metrics["index_memory_gb"] = 0.0
    metrics["qps_at_target_recall"] = (
        metrics["qps"] if metrics["recall@1000"] >= target_recall else 0.0
    )
    return metrics, per_query


def _load_model_from_checkpoint(path: Path, device: torch.device) -> tuple[BiEncoder, int]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = BiEncoder(
        encoder_cfg=payload["encoder_cfg"],
        embedding_dim=int(payload["embedding_dim"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, int(payload["embedding_dim"])


def run_evaluation(cfg: ProjectConfig) -> None:
    artifacts_dir = ensure_dir(Path(cfg.paths["artifacts_dir"]))
    qrels = load_qrels(str(Path(cfg.paths["data_dir"]) / "processed" / "qrels.dev.tsv"))

    corpus_pids, corpus_texts, query_ids, query_texts = _load_corpus_and_queries(cfg)
    topk = int(cfg.evaluation["topk"])
    target_recall = float(cfg.evaluation.get("target_recall", 0.95))
    use_faiss = bool(cfg.evaluation.get("use_faiss", False))
    batch_size = int(cfg.evaluation["batch_size"])

    results: dict[str, dict] = {}
    per_query_store: dict[str, dict[str, dict[str, float]]] = {}

    if "baseline_bm25" in cfg.experiments["eval_set"]:
        bm25_metrics, bm25_per_query = _evaluate_bm25(
            corpus_texts=corpus_texts,
            corpus_pids=corpus_pids,
            query_ids=query_ids,
            query_texts=query_texts,
            qrels=qrels,
            topk=topk,
            target_recall=target_recall,
        )
        results["baseline_bm25"] = {
            "primary": bm25_metrics,
            "by_dim": {"lexical": bm25_metrics},
            "chosen_dim": "lexical",
        }
        per_query_store["baseline_bm25"] = {"lexical": bm25_per_query}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dims_to_eval = sorted({int(x) for x in cfg.evaluation["embedding_dims"]}, reverse=True)

    for exp_name in cfg.experiments["train_set"]:
        if exp_name not in cfg.experiments["eval_set"]:
            continue
        checkpoint_path = artifacts_dir / "checkpoints" / f"{exp_name}.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing checkpoint for {exp_name}: {checkpoint_path}. Run training first."
            )

        model, model_dim = _load_model_from_checkpoint(checkpoint_path, device=device)
        corpus_emb_full = _encode_texts(model, corpus_texts, batch_size=batch_size, device=device)
        query_emb_full = _encode_texts(model, query_texts, batch_size=batch_size, device=device)

        by_dim: dict[str, dict[str, float]] = {}
        by_dim_per_query: dict[str, dict[str, dict[str, float]]] = {}
        best_dim = None
        best_mrr = -1.0

        for dim in dims_to_eval:
            if dim > model_dim:
                continue
            corpus_emb = corpus_emb_full[:, :dim].copy(order="C")
            query_emb = query_emb_full[:, :dim].copy(order="C")

            metrics, per_query, _rankings, _latencies = _evaluate_with_dense_embeddings(
                query_emb=query_emb,
                corpus_emb=corpus_emb,
                query_ids=query_ids,
                corpus_pids=corpus_pids,
                qrels=qrels,
                use_faiss=use_faiss,
                topk=topk,
                target_recall=target_recall,
            )
            by_dim[str(dim)] = metrics
            by_dim_per_query[str(dim)] = per_query

            if metrics["mrr@10"] > best_mrr:
                best_mrr = metrics["mrr@10"]
                best_dim = str(dim)

        if best_dim is None:
            raise ValueError(f"No valid dimensions available for experiment {exp_name}")

        results[exp_name] = {
            "primary": by_dim[best_dim],
            "by_dim": by_dim,
            "chosen_dim": best_dim,
        }
        per_query_store[exp_name] = by_dim_per_query

    significance: dict[str, dict[str, float]] = {}
    bootstrap_samples = int(cfg.evaluation["bootstrap_samples"])
    bootstrap_seed = int(cfg.evaluation["bootstrap_seed"])

    baselines = [
        name for name in cfg.experiments["baseline_names"] if name in per_query_store
    ]
    for exp_name in results:
        if exp_name in baselines:
            continue

        candidate_dim = results[exp_name]["chosen_dim"]
        candidate_query_metrics = per_query_store[exp_name][candidate_dim]
        for baseline_name in baselines:
            baseline_dim = results[baseline_name]["chosen_dim"]
            baseline_query_metrics = per_query_store[baseline_name][baseline_dim]
            common_qids = sorted(set(candidate_query_metrics) & set(baseline_query_metrics))
            if not common_qids:
                continue
            candidate_mrr = [candidate_query_metrics[qid]["mrr@10"] for qid in common_qids]
            baseline_mrr = [baseline_query_metrics[qid]["mrr@10"] for qid in common_qids]
            p_value = paired_bootstrap_pvalue(
                baseline_scores=baseline_mrr,
                candidate_scores=candidate_mrr,
                n_samples=bootstrap_samples,
                seed=bootstrap_seed,
            )
            key = f"{exp_name} vs {baseline_name}"
            significance[key] = {"p_value": p_value, "n_queries": float(len(common_qids))}

    results_payload = {
        "metadata": {
            "config_path": str(cfg.path),
            "data_mode": cfg.data["mode"],
            "seed": int(cfg.training["seed"]),
            "train_set": cfg.experiments["train_set"],
            "eval_set": cfg.experiments["eval_set"],
        },
        "experiments": results,
        "significance": significance,
    }

    results_path = artifacts_dir / "results.json"
    write_json(results_path, results_payload)
    write_report(results_path=results_path, report_path=artifacts_dir / "report.md")
