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

See the **[end-to-end walkthrough](docs/WALKTHROUGH.md)** (download → index → all three
stages → harvest, with real numbers), **[docs/PLAN_3STAGE.md](docs/PLAN_3STAGE.md)**
(architecture) and **[docs/ROADMAP.md](docs/ROADMAP.md)** (status).

## Install

```bash
pip install -e ".[selfies,viz,dev]"     # core + extras
# optional: ".[databases]" (PubChem/ChEMBL), ".[rag]" (faiss), ".[jaqpot]" (QSAR oracle)
```
Requires Python ≥3.10 and RDKit. Developed on Python 3.14 (Apple MPS).

## Quick start

```bash
# (optional) build a byte-offset index for fast uniform sampling of a huge corpus
python scripts/build_smiles_index.py <corpus>.smi --smiles-col 0 --id-col 1

# MULTI-FILE: build one corpus (+index +ECFP cache +metadata) from many ZINC
# tranche files (.txt or .txt.gz -- both matched, read transparently), gzipping
# each source after reading to reclaim disk (--gzip-after MODIFIES the inputs):
python scripts/build_smiles_index.py data/zinc/files.docking.org/2D \
    --glob '**/*.txt' --has-header \
    --meta-cols inchikey mwt logp reactive purchasable tranche_name features \
    --fingerprints --gzip-after --out data/zinc/zinc_all.smi
# Outputs (all row-aligned): consolidated zinc_all.smi + zinc_all.idx.npy offset
# index + zinc_all.fp.npy packed-ECFP cache + zinc_all.meta.* typed metadata.

# Stage 1: pretrain a generic base (streaming, indexed sampling, UNFILTERED)
python scripts/train_pubchem_streaming.py --file <corpus>.smi --no-validate --keep-charges \
    --sample-mode indexed --device mps --output checkpoints/base_generic.pt
# Multi-GPU + faster/larger pretraining (NVIDIA): replicate across all visible GPUs,
# fan out data prep over CPU workers, and early-stop on a k-round val-loss lookback:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train_pubchem_streaming.py --file <corpus>.smi \
#       --no-validate --keep-charges --sample-mode indexed --device cuda \
#       --data-parallel --num-workers 32 --batch-size 2048 \
#       --chunk-size 500000 --epochs-per-round 3 --patience 3 --min-delta 1e-3 --max-rounds 40 \
#       --output checkpoints/base_generic.pt
# (--data-parallel: --batch-size is the EFFECTIVE batch, split across GPUs. The log reports
#  per-round + cumulative UNIQUE sampled compounds; RL stages report unique GENERATED molecules.)

# Stage 2: RL toward non-toxic molecules (optional Jaqpot QSAR oracle)
python scripts/finetune_rl.py --base checkpoints/base_generic.pt \
    --objectives config/objectives_nontoxic.yaml --device mps --output checkpoints/rl_nontoxic.pt

# Stage 3: home onto a reference set (inherits Stage-2 constraints)
python scripts/finetune_rl.py --base checkpoints/rl_nontoxic.pt \
    --objectives config/objectives_solubility_nontoxic.yaml --reference data/RAG/solubility/sol_high.smi \
    --device mps --output checkpoints/rl_soluble_nontoxic.pt

# Mass-generate and keep the top-K by the full reward
python scripts/generate_topk.py --checkpoint checkpoints/rl_soluble_nontoxic.pt \
    --objectives config/objectives_solubility_nontoxic.yaml --reference data/RAG/solubility/sol_high.smi \
    --max-generate 20000 --keep-generate 300 --device mps --out checkpoints/top300.smi

# Generate from any checkpoint
python scripts/generate.py --checkpoint checkpoints/rl_soluble_nontoxic.pt --num-samples 50
```

The Stage-3 similarity fingerprint is **user-definable** (defaults to ECFP4 + Tanimoto):
set `--fp-type {morgan,maccs,rdkit,atom_pair,topological_torsion} --fp-radius --fp-bits
--fp-features --fp-metric`, or a `rag_fingerprint:` block in the objectives YAML.

## Real-world examples

Three worked examples (download → binarise a property into a HIGH reference → home onto it),
all in the **[walkthrough](docs/WALKTHROUGH.md)**:
- **Aqueous solubility** (AqSolDB, ~10k *general non-drug* chemicals) —
  `scripts/build_solubility_reference.py` (one-file download from Harvard Dataverse).
- **Molecular photoswitches** (red-shifted azobenzenes, materials chemistry) —
  `scripts/build_photoswitch_reference.py` (one-file download from GitHub).
- **Bee-safe agrochemicals** (ApisTox ecotoxicity, ~1k pesticides) —
  `scripts/build_apistox_reference.py`; also demonstrates the **scaffold** objective.

**Scaffold matching** — besides per-molecule similarity (`source: rag`), a `source: scaffold`
objective rewards generated molecules whose Bemis–Murcko scaffold matches the auto-extracted
common scaffolds of the reference (`scaffold_mode: exact | generic | similarity`).

## Status

All three stages work end-to-end; **68 tests pass**. Alpha — APIs may change. Data and
model checkpoints are **not** included in this repository.

## License

MIT.
