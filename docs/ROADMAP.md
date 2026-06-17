# Chemiker roadmap & status

The project's original aim (from the legacy `ChemRaggerConst` README) is a
**RAG-integrated molecular generation system with property constraints**:
transformer-based generation over SMILES/SELFIES, conditioned on molecules retrieved
from chemical databases ("documents"), with a tunable retrieval influence (`alpha`) and
sampling-time property guidance.

The root `chemiker/` package is a clean rewrite of the legacy prototype into an
installable library. This file tracks progress against the original 5-task plan.

For the full hands-on run (download → index → all three stages → harvest, with real
numbers), see **[docs/WALKTHROUGH.md](WALKTHROUGH.md)**.

## Status against the original plan

| Task | Description | Status |
|------|-------------|--------|
| **1. Foundational layer** | config, molecule utils, representations (SMILES/SELFIES/fingerprints), data loaders, preprocessing, datasets, splitting | ✅ **Done** (rebuilt & extended; bulk downloaders for DrugBank/ChEMBL/ZINC/MOSES; byte-offset index for uniform sampling at 100M+ scale) |
| **2. Embedding & RAG system** | molecule embeddings, vector store, retrieval, RAG document prep | ✅ **Done** — `FingerprintEmbedder` (Morgan/ECFP·FCFP / MACCS / RDKit / atom-pair / torsion, **user-selectable**) + `MoleculeStore` (Tanimoto/cosine/euclidean); used as the Stage-3 RAG reward objective |
| **3. Generation model** | transformer + training pipeline (done); **RAG-conditioned generation + tunable `alpha`** | ✅ transformer/trainer/streaming done; RAG steering delivered via the Stage-3 reward objective. Logit-mixing `alpha` at sampling time still pending |
| **4. Guidance & constraints** | property predictors, multi-objective, uncertainty | ✅ **Done** via **Stage-2 RL** — `RDKitOracle` + optional `JaqpotOracle` (offline ONNX, disk-cached), hard constraint gate × weighted desirabilities, soft applicability-domain |
| **5. Evaluation & deployment** | validity/uniqueness/novelty/diversity metrics (done); property-prediction accuracy, interface | ◑ core metrics + before/after RL evaluation done; standalone QSAR-accuracy report & UI pending |

Beyond the original plan, VAE and diffusion models exist as **scaffolds** (architecture
defined, not training-ready). 68 tests pass.

## Task 2 — Embedding & RAG system (current iteration)

Goal: turn molecules into vectors, index them, and retrieve nearest neighbours as RAG
context. Dependency-light first pass uses **fingerprint embeddings + Tanimoto** (no new
heavy deps); the abstraction leaves room for learned/GNN embeddings later.

New modules:
- `chemiker/embeddings/` — `BaseEmbedder` + `EmbedderRegistry`; `FingerprintEmbedder`
  (Morgan ECFP/FCFP, MACCS, RDKit, atom-pair, topological-torsion → bit-vector;
  **user-selectable** via `EmbeddingConfig` / `--fp-*` flags). `# GNN-INTEGRATION POINT`
  marker for the future `GNNEmbedder` (see `docs/FUTURE_GRAPH_GNN.md`).
- `chemiker/rag/` — `MoleculeStore` (numpy-backed vector index, optional FAISS backend,
  save/load) and `Retriever` (`retrieve()` + `format_context()` for RAG prompting).
- `config.py`: `EmbeddingConfig`, `RAGConfig` (incl. `alpha` for Task 3); wired into
  `ChemikerConfig` and `config/default_config.yaml`.
- `pyproject.toml`: optional `rag` extra (`faiss-cpu`).
- `scripts/demo_rag.py` + `tests/test_rag.py`.

## Task 3 — RAG-conditioned generation (next)

Integration points already identified:
- `chemiker/models/transformer.py` `generate()` — inject retrieved context. A
  `# RAG-INTEGRATION POINT` marker notes where retrieval would steer sampling.
- Approach: cross-attention over retrieved-molecule embeddings, or logit blending
  `logits = (1 - alpha) * lm_logits + alpha * retrieval_bias` (the tunable-`alpha` knob,
  `RAGConfig.alpha`).
- Add `RAGConditionedGenerator` (wraps a `BaseGenerator` + `Retriever`).

## Task 4 — Guidance & constraints (later)

- `chemiker/guidance/` — property predictors (QSAR heads / RDKit descriptors),
  sampling-time guidance (FreeGress-style), multi-objective scalarization, uncertainty.

## Task 5 — Evaluation & deployment (later)

- Extend `chemiker/evaluation/` with property-prediction accuracy & scaffold novelty.
- Optional CLI / web interface.

## Training on real data (PubChem)

A real generative model has been trained end-to-end on the local bulk dump
(`data/downloads/chembl/Compound_000000001_000500000.sdf.gz` — actually PubChem;
see memory). Tooling:
- `chemiker/data/loaders.py::SDFDataLoader` now streams `.sdf.gz` with a `limit`
  and SD-tag mapping (PubChem tags).
- `scripts/ingest_pubchem.py` — SDF → RAG `MoleculeStore`.
- `scripts/train_pubchem.py` — SDF → preprocess/tokenise → split → train
  `TransformerGenerator` → generate → evaluate.

Data sources (all PubChem; see memory):
- `data/downloads/pubchem/pubchem_2026-05-18.smi` — 7.2 GB `SMILES<TAB>CID`, full set.
  Loaded via `SmilesFileLoader` with `sample='random'` (byte-offset seeking; never reads
  the whole file). **Preferred** — a random sample spans all of chemical space.
- `data/downloads/{pubchem,chembl}/Compound_*.sdf.gz` — 500k-compound SDF chunks.

Streaming/resampled training (`scripts/train_pubchem_streaming.py`) draws a fresh random
chunk every round so the model sees far more than fits in memory; model + optimizer state
carry across rounds (`Trainer.train(reset_optimizer=False)`), checkpointing each round.
Reuse any checkpoint with `scripts/generate.py`.

The streaming script auto-continues: rounds run in blocks of `--rounds`; a new block
starts if best val_loss improved by > `--epsilon` over the block, up to `--max-rounds`.
Progress is logged per round/epoch via loguru. `--val-seed` decouples the validation
sample from the training-chunk seed so val_loss stays comparable when resuming.

Reference runs (Apple MPS):
- **Streaming MEDIUM (384/6, 10.8M): 14 rounds x 3 epochs x 250k = 10.5M draws** (indexed
  uniform sampling, ctx 122): val_loss **0.734→0.632**, validity 98.7%, uniqueness 100%,
  novelty 100%, diversity 0.875, mean MW 405. Checkpoint `checkpoints/base_pubchem_long.pt`.
  **Current base** (feeds the v2 Stage-2/3 runs in the walkthrough).
- **Streaming MEDIUM (384/6, 10.7M): 16 rounds x 5 epochs x 150k = 2.4M draws** (~9 h,
  two 8-round blocks): val_loss 0.719→0.637; **validity 99.7%, uniqueness 100%,
  novelty 100%, diversity 0.87**, mean MW 362. Checkpoint
  `checkpoints/pubchem_streaming_medium.pt`. **Best so far.**
- Streaming small (3.2M): 8 x 60k (~45 min): val 0.700, validity 98.3%, MW 344.
- 30k single random sample, 20 epochs (~11 min): validity 94%, MW 323.
- 10k from first-500k SDF (~3 min): validity 83.5%, MW 180 (biased to small early CIDs).

PERF: bulk loading was bottlenecked by tautomer canonicalization in the standardizer
(single-threaded, ~12 min per 60k chunk). Fixed by making the standardizer configurable
(`BaseDataLoader(standardizer_kwargs=...)`); training scripts pass
`canonicalize_tautomer=False` → ~4x faster loads, GPU no longer starved.

## Bug fixes made along the way

- `chemiker/utils/molecule.py`: `Lipinski.FractionCsp3` → `FractionCSP3` (wrong
  case; broke all property calculation under rdkit 2026.3.3).
- `chemiker/data/dataset.py::collate_fn`: dynamic padding trimmed `input_ids` to
  the batch's real max length but `attention_mask`/`labels` to the full padded
  length, causing a shape mismatch in attention. Now all three share one length.

## Known gaps / cleanup

- Top-level `README.md` ✅ added; `rdkit` declared in `pyproject.toml` ✅.
- `tests/` now has **68** passing tests. More coverage welcome (training loop, loaders).
- SMILES tokenizer uses a fixed vocabulary (52 tokens), not corpus-fit; fine for
  organic chemistry but rare elements (organometallics/inorganics) map to `<UNK>` — a
  corpus-fit vocabulary is the main Stage-1 v2 improvement.
- RAG steering is via the Stage-3 reward objective; sampling-time logit-mixing
  (`RAGConfig.alpha`) at `transformer.generate()` is still pending.
