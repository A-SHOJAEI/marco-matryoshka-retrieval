# Matryoshka Dense Retrieval on MS MARCO

End-to-end research pipeline for dense passage retrieval using Matryoshka representation learning on the MS MARCO passage ranking benchmark.

## Problem Statement

Given a fixed retrieval budget, can a Matryoshka-trained bi-encoder improve the quality/latency trade-off versus BM25 and a vanilla bi-encoder on MS MARCO passage ranking?

Matryoshka representations encode information at multiple nested dimensionalities (e.g. 768, 512, 256, 128) in a single embedding vector, allowing practitioners to truncate embeddings at inference time to trade retrieval quality for lower latency and memory.

## Methodology

- **Encoder**: Bi-encoder built on `sentence-transformers/all-mpnet-base-v2` with mean pooling and L2 normalization.
- **Matryoshka training**: Contrastive loss is averaged across nested prefix dimensions [768, 512, 256, 128], following [Kusupati et al., 2022](https://arxiv.org/abs/2205.13147).
- **Distillation**: Optional KL-divergence distillation from a cross-encoder teacher (`cross-encoder/ms-marco-MiniLM-L-6-v2`) on query-passage relevance logits.
- **Baselines**: BM25 (lexical), vanilla bi-encoder (no Matryoshka, no distillation).
- **Ablations**: Matryoshka-only, distillation-only, random negatives.
- **Evaluation**: MRR@10, nDCG@10, Recall@100, Recall@1000, P95 latency, QPS, index memory. Statistical significance via paired bootstrap on per-query MRR@10.

## Dataset

The pipeline downloads and processes official MS MARCO passage ranking files:

- `collectionandqueries.tar.gz` (8.8M passages)
- `triples.train.small.tar.gz` (training triples with hard negatives)
- `top1000.dev.tar.gz` (dev queries with BM25 top-1000 candidates)
- `qrels.dev.tsv` (relevance judgments)

All downloads are SHA-256 verified. See `configs/full.yaml` for exact URLs and parameters.

## Project Structure

```
configs/
  full.yaml          # Full MS MARCO training config
  smoke.yaml         # Quick smoke test with synthetic data
src/marco_matryoshka/
  cli.py             # Command-line entry point
  config.py          # YAML config loader
  data.py            # Data download, parsing, preprocessing
  models.py          # BiEncoder, TransformerTextEncoder, Matryoshka loss
  train.py           # Training loop with contrastive + distillation loss
  eval.py            # Retrieval evaluation (BM25 + dense)
  metrics.py         # MRR, nDCG, Recall, paired bootstrap
  report.py          # Markdown report generation
  io_utils.py        # JSON/JSONL I/O helpers
  repro.py           # Reproducibility (seed, deterministic CUDA)
```

## Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the full MS MARCO pipeline

```bash
# Prepare data (downloads ~3 GB of MS MARCO files)
PYTHONPATH=src python -m marco_matryoshka.cli data --config configs/full.yaml

# Train all experiments
PYTHONPATH=src python -m marco_matryoshka.cli train --config configs/full.yaml

# Evaluate and generate report
PYTHONPATH=src python -m marco_matryoshka.cli eval --config configs/full.yaml
PYTHONPATH=src python -m marco_matryoshka.cli report --config configs/full.yaml
```

Or use the Makefile:

```bash
make all CONFIG=configs/full.yaml
```

### Smoke test (synthetic data, no downloads)

To verify the pipeline runs end-to-end without downloading MS MARCO:

```bash
make all CONFIG=configs/smoke.yaml
```

The smoke test uses a synthetic 128-passage corpus with a hash-based encoder. It is only for testing pipeline mechanics and does not produce meaningful retrieval results.

## Experiments

| Name | Matryoshka | Distillation | Negatives |
|---|---|---|---|
| `baseline_vanilla_biencoder` | No | No | Hard |
| `full_matryoshka_distilled` | Yes | Yes | Hard |
| `ablation_no_matryoshka` | No | Yes | Hard |
| `ablation_no_distillation` | Yes | No | Hard |
| `ablation_random_negatives` | Yes | Yes | Random |

## Artifacts

After running the pipeline, the following artifacts are produced:

- `artifacts/results.json` -- per-experiment metrics at each embedding dimension
- `artifacts/report.md` -- formatted report with aggregate tables and significance tests
- `artifacts/train_manifest.json` -- training metadata (steps, loss, seeds)
- `artifacts/checkpoints/*.pt` -- model checkpoints

## Configuration

See `configs/full.yaml` for all configurable parameters including:

- Encoder model and max sequence length
- Matryoshka dimensions
- Training hyperparameters (learning rate, batch size, epochs)
- Distillation teacher model and weight
- Evaluation settings (top-k, FAISS toggle, bootstrap samples)

## References

- Kusupati, A., et al. "Matryoshka Representation Learning." NeurIPS 2022.
- Nguyen, T., et al. "MS MARCO: A Human Generated MAchine Reading COmprehension Dataset." 2016.
- Hofstatter, S., et al. "Efficiently Teaching an Effective Dense Retriever with Balanced Topic Aware Sampling." SIGIR 2021.
