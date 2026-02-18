from __future__ import annotations

import hashlib
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests
import torch
from tqdm import tqdm

from .config import ProjectConfig
from .io_utils import ensure_dir, write_json, write_jsonl


@dataclass
class DownloadRecord:
    name: str
    url: str
    path: str
    sha256: str
    verified: bool
    checksum_source: str


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def fetch_remote_sha256(url: str, timeout_sec: int = 10) -> str | None:
    sidecar_url = f"{url}.sha256"
    try:
        response = requests.get(sidecar_url, timeout=timeout_sec)
        if response.status_code != 200:
            return None
        # Common format: "<hash>  <filename>"
        token = response.text.strip().split()[0]
        return token if len(token) == 64 else None
    except requests.RequestException:
        return None


def stream_download(url: str, out_path: Path, chunk_size: int = 1024 * 1024) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", "0"))
        hasher = hashlib.sha256()
        with out_path.open("wb") as handle, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=f"download:{out_path.name}",
            disable=total == 0,
        ) as bar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                handle.write(chunk)
                hasher.update(chunk)
                bar.update(len(chunk))
    return hasher.hexdigest()


def safe_extract_tar(archive_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = output_dir / member.name
            if not str(member_path.resolve()).startswith(str(output_dir.resolve())):
                raise ValueError(f"Refusing to extract unsafe member: {member.name}")
        tar.extractall(path=output_dir)


def _iter_tsv(path: Path, expected_cols: int | None = None) -> Iterable[list[str]]:
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            row = raw.rstrip("\n").split("\t")
            if expected_cols is not None and len(row) < expected_cols:
                continue
            yield row


def _find_one(base: Path, pattern: str) -> Path:
    matches = sorted(base.rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"Could not find {pattern} under {base}")
    return matches[0]


def _find_one_any(bases: list[Path], pattern: str) -> Path:
    for base in bases:
        matches = sorted(base.rglob(pattern))
        if matches:
            return matches[0]
    base_list = ", ".join(str(base) for base in bases)
    raise FileNotFoundError(f"Could not find {pattern} under any of: {base_list}")


def _sample_reservoir(lines: Iterable[str], sample_size: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    sample: list[str] = []
    for idx, line in enumerate(lines):
        if idx < sample_size:
            sample.append(line)
        else:
            j = rng.randint(0, idx)
            if j < sample_size:
                sample[j] = line
    return sample


def download_official_files(cfg: ProjectConfig) -> list[DownloadRecord]:
    data_cfg = cfg.data
    raw_dir = ensure_dir(Path(cfg.paths["data_dir"]) / "raw")
    extract_dir = ensure_dir(raw_dir / "extracted")

    records: list[DownloadRecord] = []
    for item in data_cfg["downloads"]:
        name = item["name"]
        url = item["url"]
        filename = item.get("filename") or url.rsplit("/", maxsplit=1)[-1]
        target = raw_dir / filename

        expected = item.get("sha256")
        checksum_source = "config" if expected else "none"

        if target.exists():
            computed = sha256_file(target)
        else:
            computed = stream_download(url, target)

        if not expected:
            remote_checksum = fetch_remote_sha256(url)
            if remote_checksum:
                expected = remote_checksum
                checksum_source = "remote"

        verified = True
        if expected:
            verified = computed.lower() == expected.lower()
            if not verified:
                raise ValueError(
                    f"Checksum mismatch for {name}: expected {expected}, got {computed}"
                )

        if item.get("extract", False) and target.suffixes[-2:] == [".tar", ".gz"]:
            safe_extract_tar(target, extract_dir / name)

        records.append(
            DownloadRecord(
                name=name,
                url=url,
                path=str(target),
                sha256=computed,
                verified=verified,
                checksum_source=checksum_source,
            )
        )

    write_json(
        raw_dir / "download_manifest.json",
        {
            "records": [record.__dict__ for record in records],
            "note": "checksum_source='none' means no authoritative checksum was published",
        },
    )
    return records


def prepare_smoke_data(cfg: ProjectConfig) -> None:
    smoke_cfg = cfg.data["smoke"]
    rng = random.Random(smoke_cfg["seed"])
    processed_dir = ensure_dir(Path(cfg.paths["data_dir"]) / "processed")

    topics = [
        ("neural ranking", "Matryoshka representations improve retrieval latency trade-offs."),
        ("lexical retrieval", "BM25 is a robust sparse baseline for passage ranking."),
        ("distillation", "Cross-encoder teachers transfer soft relevance signals."),
        ("hard negatives", "Mined negatives accelerate dense retriever training."),
        ("faiss indexing", "FAISS IVF-PQ reduces memory and query latency."),
    ]

    corpus_rows: list[dict] = []
    for idx in range(smoke_cfg["corpus_size"]):
        topic, statement = topics[idx % len(topics)]
        text = f"Doc {idx} about {topic}. {statement}"
        corpus_rows.append({"pid": f"D{idx}", "text": text})

    qrels_rows: list[str] = []
    query_rows: list[dict] = []
    triple_rows: list[dict] = []
    for qidx in range(smoke_cfg["query_count"]):
        positive_idx = qidx % len(corpus_rows)
        negative_idx = (positive_idx + rng.randint(1, len(corpus_rows) - 1)) % len(corpus_rows)
        qid = f"Q{qidx}"
        query_text = (
            f"What is known about {topics[positive_idx % len(topics)][0]} in retrieval systems?"
        )

        pos_text = corpus_rows[positive_idx]["text"]
        neg_text = corpus_rows[negative_idx]["text"]

        # Synthetic teacher logits keep distillation deterministic in smoke mode.
        overlap_pos = len(set(query_text.lower().split()) & set(pos_text.lower().split()))
        overlap_neg = len(set(query_text.lower().split()) & set(neg_text.lower().split()))
        triple_rows.append(
            {
                "qid": qid,
                "query": query_text,
                "positive": pos_text,
                "negative": neg_text,
                "teacher_logits": [float(overlap_pos), float(overlap_neg)],
            }
        )

        query_rows.append({"qid": qid, "text": query_text})
        qrels_rows.append(f"{qid}\t0\t{corpus_rows[positive_idx]['pid']}\t1")

    write_jsonl(processed_dir / "corpus.jsonl", corpus_rows)
    write_jsonl(processed_dir / "dev_queries.jsonl", query_rows)
    write_jsonl(processed_dir / "train_triples.jsonl", triple_rows)
    (processed_dir / "qrels.dev.tsv").write_text("\n".join(qrels_rows) + "\n", encoding="utf-8")

    write_json(
        processed_dir / "data_manifest.json",
        {
            "mode": "smoke",
            "corpus_size": len(corpus_rows),
            "query_count": len(query_rows),
            "train_triples": len(triple_rows),
        },
    )


def _parse_msmarco_triples(triples_path: Path, sample_size: int, seed: int) -> list[dict]:
    with triples_path.open("r", encoding="utf-8") as handle:
        sampled = _sample_reservoir(handle, sample_size=sample_size, seed=seed)

    triples: list[dict] = []
    for idx, line in enumerate(sampled):
        row = line.rstrip("\n").split("\t")
        if len(row) < 3:
            continue
        query, positive, negative = row[0], row[1], row[2]
        triples.append(
            {
                "qid": f"train_{idx}",
                "query": query,
                "positive": positive,
                "negative": negative,
                "teacher_logits": [1.0, 0.0],
            }
        )
    return triples


def _attach_teacher_logits(triples: list[dict], teacher_cfg: dict | None) -> list[dict]:
    if not teacher_cfg or not bool(teacher_cfg.get("enabled", False)):
        return triples

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except Exception as exc:  # pragma: no cover - depends on optional runtime setup
        raise ImportError(
            "Teacher distillation is enabled but transformers is not available."
        ) from exc

    model_name = teacher_cfg["model_name"]
    batch_size = int(teacher_cfg.get("batch_size", 16))
    max_length = int(teacher_cfg.get("max_length", 256))
    max_rows = int(teacher_cfg.get("max_rows", 0))
    rows_to_score = len(triples) if max_rows <= 0 else min(max_rows, len(triples))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()

    for start in tqdm(
        range(0, rows_to_score, batch_size),
        desc="teacher-inference",
        leave=False,
    ):
        batch = triples[start : start + batch_size]
        query_texts = [row["query"] for row in batch]
        pair_a = query_texts + query_texts
        pair_b = [row["positive"] for row in batch] + [row["negative"] for row in batch]

        with torch.no_grad():
            tokens = tokenizer(
                pair_a,
                pair_b,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            tokens = {k: v.to(device) for k, v in tokens.items()}
            logits = model(**tokens).logits

            if logits.ndim == 2 and logits.shape[1] > 1:
                scores = logits[:, -1]
            else:
                scores = logits.squeeze(-1)

            half = len(batch)
            pos_scores = scores[:half].detach().cpu().tolist()
            neg_scores = scores[half:].detach().cpu().tolist()

        for idx, row in enumerate(batch):
            row["teacher_logits"] = [float(pos_scores[idx]), float(neg_scores[idx])]
            row["teacher_model"] = model_name

    return triples


def _parse_dev_queries(top1000_path: Path) -> list[dict]:
    seen: set[str] = set()
    queries: list[dict] = []
    for row in _iter_tsv(top1000_path, expected_cols=3):
        qid, _pid, query = row[0], row[1], row[2]
        if qid in seen:
            continue
        seen.add(qid)
        queries.append({"qid": qid, "text": query})
    return queries


def _parse_qrels(qrels_path: Path) -> list[str]:
    rows: list[str] = []
    for row in _iter_tsv(qrels_path, expected_cols=4):
        rows.append("\t".join([row[0], row[1], row[2], row[3]]))
    return rows


def _parse_corpus(collection_path: Path, max_docs: int | None) -> list[dict]:
    corpus: list[dict] = []
    for idx, row in enumerate(_iter_tsv(collection_path, expected_cols=2)):
        corpus.append({"pid": row[0], "text": row[1]})
        if max_docs and idx + 1 >= max_docs:
            break
    return corpus


def prepare_msmarco_data(cfg: ProjectConfig) -> None:
    data_cfg = cfg.data
    sample_size = int(data_cfg["train_sample_size"])
    seed = int(data_cfg["seed"])

    processed_dir = ensure_dir(Path(cfg.paths["data_dir"]) / "processed")
    extracted_root = Path(cfg.paths["data_dir"]) / "raw" / "extracted"
    raw_root = Path(cfg.paths["data_dir"]) / "raw"

    collection_path = _find_one(extracted_root, "collection.tsv")
    triples_path = _find_one(extracted_root, "triples.train.small.tsv")
    top1000_path = _find_one(extracted_root, "top1000.dev.tsv")
    qrels_path = _find_one_any([extracted_root, raw_root], "qrels.dev.tsv")

    corpus = _parse_corpus(collection_path, max_docs=data_cfg.get("max_corpus_docs"))
    triples = _parse_msmarco_triples(triples_path, sample_size=sample_size, seed=seed)
    triples = _attach_teacher_logits(triples, data_cfg.get("teacher"))
    queries = _parse_dev_queries(top1000_path)
    qrels = _parse_qrels(qrels_path)

    write_jsonl(processed_dir / "corpus.jsonl", corpus)
    write_jsonl(processed_dir / "train_triples.jsonl", triples)
    write_jsonl(processed_dir / "dev_queries.jsonl", queries)
    (processed_dir / "qrels.dev.tsv").write_text("\n".join(qrels) + "\n", encoding="utf-8")

    write_json(
        processed_dir / "data_manifest.json",
        {
            "mode": "msmarco",
            "collection_docs": len(corpus),
            "train_triples": len(triples),
            "dev_queries": len(queries),
            "qrels_rows": len(qrels),
            "sample_size": sample_size,
            "sample_seed": seed,
        },
    )


def run_data_pipeline(cfg: ProjectConfig) -> None:
    mode = cfg.data["mode"]
    if mode == "smoke":
        prepare_smoke_data(cfg)
        return
    if mode == "msmarco":
        download_official_files(cfg)
        prepare_msmarco_data(cfg)
        return
    raise ValueError(f"Unsupported data mode: {mode}")
