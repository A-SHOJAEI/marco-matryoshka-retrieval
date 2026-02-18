from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import AutoModel, AutoTokenizer
except Exception:  # pragma: no cover - optional dependency for smoke runs
    AutoModel = None
    AutoTokenizer = None


class HashTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.EmbeddingBag(vocab_size, embedding_dim, mode="mean")

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return text.lower().strip().split()

    def forward(self, texts: list[str]) -> torch.Tensor:
        token_ids: list[int] = []
        offsets: list[int] = []
        cursor = 0
        for text in texts:
            offsets.append(cursor)
            tokens = self._tokenize(text)
            if not tokens:
                tokens = ["<empty>"]
            hashed = [abs(hash(token)) % self.vocab_size for token in tokens]
            token_ids.extend(hashed)
            cursor += len(hashed)

        ids = torch.tensor(token_ids, dtype=torch.long, device=self.embedding.weight.device)
        offs = torch.tensor(offsets, dtype=torch.long, device=self.embedding.weight.device)
        return self.embedding(ids, offs)


class TransformerTextEncoder(nn.Module):
    def __init__(self, model_name: str, max_length: int = 128):
        if AutoModel is None or AutoTokenizer is None:
            raise ImportError(
                "transformers is required for encoder.type=transformer; install from requirements.txt"
            )
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.embedding_dim = int(self.model.config.hidden_size)
        self.max_length = max_length

    def forward(self, texts: list[str]) -> torch.Tensor:
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(self.model.device) for k, v in batch.items()}
        output = self.model(**batch)
        # Mean-pool masked token embeddings.
        token_emb = output.last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        masked = token_emb * mask
        denom = mask.sum(dim=1).clamp(min=1)
        return masked.sum(dim=1) / denom


class BiEncoder(nn.Module):
    def __init__(self, encoder_cfg: dict, embedding_dim: int):
        super().__init__()
        encoder_type = encoder_cfg["type"]
        if encoder_type == "hash":
            self.encoder = HashTextEncoder(
                vocab_size=int(encoder_cfg["vocab_size"]),
                embedding_dim=embedding_dim,
            )
            base_dim = embedding_dim
        elif encoder_type == "transformer":
            self.encoder = TransformerTextEncoder(
                model_name=encoder_cfg["model_name"],
                max_length=int(encoder_cfg["max_length"]),
            )
            base_dim = self.encoder.embedding_dim
        else:
            raise ValueError(f"Unsupported encoder type: {encoder_type}")

        self.projection = (
            nn.Linear(base_dim, embedding_dim) if base_dim != embedding_dim else nn.Identity()
        )
        self.embedding_dim = embedding_dim

    def encode(self, texts: list[str]) -> torch.Tensor:
        out = self.encoder(texts)
        out = self.projection(out)
        return F.normalize(out, p=2, dim=1)


@dataclass(frozen=True)
class ExperimentFlags:
    use_matryoshka: bool
    use_distillation: bool
    negatives: str


def compute_contrastive_logits(
    query_emb: torch.Tensor,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    temperature: float,
    dims: Iterable[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    losses = []
    final_logits = None
    labels = torch.zeros(query_emb.size(0), dtype=torch.long, device=query_emb.device)

    for dim in dims:
        q = query_emb[:, :dim]
        p = pos_emb[:, :dim]
        n = neg_emb[:, :dim]
        logits = torch.stack(
            [
                (q * p).sum(dim=1),
                (q * n).sum(dim=1),
            ],
            dim=1,
        )
        logits = logits / temperature
        losses.append(F.cross_entropy(logits, labels))
        final_logits = logits

    if final_logits is None:
        raise ValueError("No dimensions provided for contrastive loss")
    return torch.stack(losses).mean(), final_logits


def compute_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=1)
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
