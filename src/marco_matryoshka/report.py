from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .io_utils import read_json


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def write_report(results_path: Path, report_path: Path) -> None:
    payload = read_json(results_path)
    experiments: dict = payload["experiments"]

    lines: list[str] = []
    lines.append("# Latency-Constrained Matryoshka Dense Retrieval Report")
    lines.append("")
    lines.append(f"Generated at: {datetime.now(timezone.utc).isoformat()}")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- Config: `{payload['metadata']['config_path']}`")
    lines.append(f"- Data mode: `{payload['metadata']['data_mode']}`")
    lines.append(f"- Seed: `{payload['metadata']['seed']}`")
    lines.append("")
    lines.append("## Aggregate Metrics")
    lines.append("")
    lines.append(
        "| Experiment | MRR@10 | nDCG@10 | Recall@100 | Recall@1000 | P95 Latency (ms) | QPS | QPS@TargetRecall | Index GB |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    for name, block in experiments.items():
        primary = block["primary"]
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    _fmt(primary["mrr@10"]),
                    _fmt(primary["ndcg@10"]),
                    _fmt(primary["recall@100"]),
                    _fmt(primary["recall@1000"]),
                    _fmt(primary["p95_latency_ms"]),
                    _fmt(primary["qps"]),
                    _fmt(primary["qps_at_target_recall"]),
                    _fmt(primary["index_memory_gb"]),
                ]
            )
            + " |"
        )

    lines.append("")
    lines.append("## Matryoshka Dimension Curves")
    lines.append("")
    for name, block in experiments.items():
        if len(block["by_dim"]) <= 1:
            continue
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| Dim | MRR@10 | Recall@1000 | P95 Latency (ms) | Index GB |")
        lines.append("|---:|---:|---:|---:|---:|")
        for dim, metrics in block["by_dim"].items():
            lines.append(
                f"| {dim} | {_fmt(metrics['mrr@10'])} | {_fmt(metrics['recall@1000'])} | "
                f"{_fmt(metrics['p95_latency_ms'])} | {_fmt(metrics['index_memory_gb'])} |"
            )
        lines.append("")

    significance = payload.get("significance", {})
    lines.append("## Significance")
    lines.append("")
    if not significance:
        lines.append("No significance comparisons available.")
    else:
        lines.append("| Comparison | p-value (MRR@10 paired bootstrap) |")
        lines.append("|---|---:|")
        for comparison, block in significance.items():
            lines.append(f"| {comparison} | {_fmt(block['p_value'])} |")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
