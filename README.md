# Chemiker

**Generative-AI library for molecular design.** `v0.1.0-alpha`

Chemiker learns a general "language of chemistry", then steers generation toward
desired properties/constraints and a target chemical region, with pluggable QSAR
oracles for real endpoints.

## Three-stage pipeline

1. **Generic chemical language model** — pretrain an autoregressive SMILES transformer
   on a broad, *unfiltered* corpus (PubChem / ZINC).
2. **Constraints & objectives via RL** — REINVENT-style multi-objective fine-tuning
   (non-toxicity, drug-likeness, property targets), with optional QSAR oracles.
3. **RAG homing** — re-target generation toward a small reference dataset *without*
   redoing Stage 2 (constraints inherited via prior anchoring).

See **[docs/PLAN_3STAGE.md](docs/PLAN_3STAGE.md)** (architecture) and
**[docs/ROADMAP.md](docs/ROADMAP.md)** (status) for detail.

## Install

```bash
pip install -e ".[selfies,viz,dev]"     # core + extras
# optional: ".[databases]" (PubChem/ChEMBL), ".[rag]" (faiss), ".[jaqpot]" (QSAR oracle)
```
Requires Python ≥3.10 and RDKit. Developed on Python 3.14 (Apple MPS).

## Quick start

```bash
# Stage 1: pretrain a generic base (streaming, indexed sampling)
python scripts/train_pubchem_streaming.py --file <corpus>.smi --no-validate --keep-charges \
    --sample-mode indexed --device mps --output checkpoints/base_generic.pt

# Stage 2: RL toward non-toxic, drug-like molecules
python scripts/finetune_rl.py --base checkpoints/base_generic.pt \
    --objectives config/objectives_nontoxic.yaml --device mps --output checkpoints/rl_nontoxic.pt

# Stage 3: home onto a reference set (inherits Stage-2 constraints)
python scripts/finetune_rl.py --base checkpoints/rl_nontoxic.pt \
    --objectives config/objectives_rag.yaml --reference <reference>.smi \
    --device mps --output checkpoints/rl_rag.pt

# Generate from any checkpoint
python scripts/generate.py --checkpoint checkpoints/rl_rag.pt --num-samples 50
```

## Status

All three stages work end-to-end; 67 tests pass. Alpha — APIs may change. Data and
model checkpoints are **not** included in this repository.

## License

MIT.
