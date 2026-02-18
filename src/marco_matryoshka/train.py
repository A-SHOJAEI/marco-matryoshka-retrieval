from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .config import ProjectConfig
from .io_utils import ensure_dir, read_jsonl, write_json
from .models import (
    BiEncoder,
    ExperimentFlags,
    compute_contrastive_logits,
    compute_distillation_loss,
)
from .repro import set_reproducibility


@dataclass
class TripleExample:
    query: str
    positive: str
    negative: str
    teacher_logits: list[float]


class TripleDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> TripleExample:
        row = self.rows[idx]
        return TripleExample(
            query=row["query"],
            positive=row["positive"],
            negative=row["negative"],
            teacher_logits=[float(row["teacher_logits"][0]), float(row["teacher_logits"][1])],
        )


def _collate(batch: list[TripleExample]) -> dict[str, list]:
    return {
        "query": [item.query for item in batch],
        "positive": [item.positive for item in batch],
        "negative": [item.negative for item in batch],
        "teacher_logits": [item.teacher_logits for item in batch],
    }


def _load_training_rows(cfg: ProjectConfig) -> list[dict]:
    processed_dir = Path(cfg.paths["data_dir"]) / "processed"
    rows = read_jsonl(processed_dir / "train_triples.jsonl")
    if not rows:
        raise ValueError("No training triples found. Run data preparation first.")
    max_rows = int(cfg.training.get("max_train_rows", 0))
    if max_rows > 0:
        rows = rows[:max_rows]
    return rows


def _load_corpus_texts(cfg: ProjectConfig) -> list[str]:
    processed_dir = Path(cfg.paths["data_dir"]) / "processed"
    rows = read_jsonl(processed_dir / "corpus.jsonl")
    return [row["text"] for row in rows]


def _materialize_experiment_rows(
    rows: list[dict],
    negatives_mode: str,
    corpus_texts: list[str],
    seed: int,
) -> list[dict]:
    if negatives_mode != "random":
        return rows

    rng = torch.Generator().manual_seed(seed)
    randomized = copy.deepcopy(rows)
    corpus_len = len(corpus_texts)
    if corpus_len == 0:
        raise ValueError("Random negatives requested but corpus is empty")

    for idx, row in enumerate(randomized):
        rand_idx = int(torch.randint(0, corpus_len, size=(1,), generator=rng).item())
        row["negative"] = corpus_texts[rand_idx]
        row["negative_source"] = "random"
        row["negative_index"] = rand_idx
        row["row_index"] = idx
    return randomized


def _experiment_flags(cfg: ProjectConfig, name: str) -> ExperimentFlags:
    definition = cfg.experiments["definitions"][name]
    return ExperimentFlags(
        use_matryoshka=bool(definition["use_matryoshka"]),
        use_distillation=bool(definition["use_distillation"]),
        negatives=str(definition["negatives"]),
    )


def _matryoshka_dims(cfg: ProjectConfig, embedding_dim: int, use_matryoshka: bool) -> list[int]:
    if not use_matryoshka:
        return [embedding_dim]
    dims = [int(dim) for dim in cfg.training["matryoshka_dims"] if int(dim) <= embedding_dim]
    if not dims:
        return [embedding_dim]
    return sorted(set(dims), reverse=True)


def train_experiment(cfg: ProjectConfig, experiment_name: str, seed: int) -> dict:
    flags = _experiment_flags(cfg, experiment_name)
    definition = cfg.experiments["definitions"][experiment_name]

    embedding_dim = int(definition["embedding_dim"])
    set_reproducibility(seed=seed, deterministic=bool(cfg.training["deterministic"]))

    rows = _load_training_rows(cfg)
    corpus_texts = _load_corpus_texts(cfg)
    rows = _materialize_experiment_rows(
        rows=rows,
        negatives_mode=flags.negatives,
        corpus_texts=corpus_texts,
        seed=seed,
    )

    dataset = TripleDataset(rows)
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.training["batch_size"]),
        shuffle=True,
        num_workers=int(cfg.training["num_workers"]),
        collate_fn=_collate,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiEncoder(
        encoder_cfg=cfg.training["encoder"],
        embedding_dim=embedding_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.training["lr"]),
        weight_decay=float(cfg.training["weight_decay"]),
    )

    max_steps = int(cfg.training["max_steps"])
    epochs = int(cfg.training["epochs"])
    temperature = float(cfg.training["temperature"])
    distill_weight = float(cfg.training["distill_weight"])
    distill_temperature = float(cfg.training["distill_temperature"])
    dims = _matryoshka_dims(cfg, embedding_dim=embedding_dim, use_matryoshka=flags.use_matryoshka)

    losses: list[float] = []
    steps = 0
    start = time.time()

    model.train()
    for _epoch in range(epochs):
        for batch in tqdm(loader, desc=f"train:{experiment_name}", leave=False):
            query_emb = model.encode(batch["query"])
            pos_emb = model.encode(batch["positive"])
            neg_emb = model.encode(batch["negative"])

            contrastive_loss, student_logits = compute_contrastive_logits(
                query_emb=query_emb,
                pos_emb=pos_emb,
                neg_emb=neg_emb,
                temperature=temperature,
                dims=dims,
            )

            total_loss = contrastive_loss
            if flags.use_distillation:
                teacher_logits = torch.tensor(
                    batch["teacher_logits"],
                    dtype=torch.float32,
                    device=device,
                )
                distill_loss = compute_distillation_loss(
                    student_logits=student_logits,
                    teacher_logits=teacher_logits,
                    temperature=distill_temperature,
                )
                total_loss = total_loss + distill_weight * distill_loss

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            losses.append(float(total_loss.detach().cpu().item()))
            steps += 1
            if max_steps > 0 and steps >= max_steps:
                break
        if max_steps > 0 and steps >= max_steps:
            break

    duration = time.time() - start

    artifacts_dir = ensure_dir(Path(cfg.paths["artifacts_dir"]))
    ckpt_dir = ensure_dir(artifacts_dir / "checkpoints")
    checkpoint_path = ckpt_dir / f"{experiment_name}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "encoder_cfg": cfg.training["encoder"],
            "embedding_dim": embedding_dim,
            "experiment": experiment_name,
            "flags": {
                "use_matryoshka": flags.use_matryoshka,
                "use_distillation": flags.use_distillation,
                "negatives": flags.negatives,
            },
            "dims": dims,
            "seed": seed,
        },
        checkpoint_path,
    )

    result = {
        "experiment": experiment_name,
        "checkpoint": str(checkpoint_path),
        "steps": steps,
        "duration_sec": duration,
        "mean_loss": float(sum(losses) / len(losses)),
        "final_loss": float(losses[-1]),
        "embedding_dim": embedding_dim,
        "dims": dims,
        "seed": seed,
    }
    return result


def run_training(cfg: ProjectConfig) -> None:
    base_seed = int(cfg.training["seed"])
    train_set = list(cfg.experiments["train_set"])

    artifacts_dir = ensure_dir(Path(cfg.paths["artifacts_dir"]))
    history: list[dict] = []

    for idx, experiment_name in enumerate(train_set):
        exp_seed = base_seed + idx
        history.append(train_experiment(cfg=cfg, experiment_name=experiment_name, seed=exp_seed))

    write_json(
        artifacts_dir / "train_manifest.json",
        {
            "experiments": history,
            "base_seed": base_seed,
            "deterministic": bool(cfg.training["deterministic"]),
        },
    )
