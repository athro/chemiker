# Chemiker end-to-end walkthrough

A complete, reproducible run of the three-stage pipeline — from downloading a corpus
and building a fast sampling index, through Stage-1 pretraining, Stage-2 RL constraints,
and Stage-3 RAG homing — followed by harvesting candidates and a second real-world
example on **general (non-drug) chemistry**.

All commands assume the `chemiker` env (Python 3.14, Apple MPS); swap `--device mps`
for `cuda`/`cpu` as appropriate. Numbers quoted are from the reference overnight run
(`base_pubchem_long.pt` → `rl_nontoxic_v2.pt` → `rl_bee_safe_v2.pt`).

```
download corpus ─▶ build index ─▶ Stage 1 (LM) ─▶ Stage 2 (RL) ─▶ Stage 3 (RAG) ─▶ harvest
```

---

## 0. Setup

```bash
pip install -e ".[selfies,viz,dev]"          # core + extras
# optional: ".[databases]"  ".[rag]" (faiss)  ".[jaqpot]" (QSAR oracle)
python -m pytest -q                           # 68 passing
```

Jaqpot (Stage-2 QSAR oracle) is **optional**. Credentials live OUTSIDE the repo at
`~/.jaqpot.org/` (`client_key.txt` + `client_secret.txt`); check with
`python scripts/check_jaqpot.py`. Without it, use RDKit-only objectives.

---

## 1. Get a corpus

The base model learns from a broad, **unfiltered** SMILES corpus. Two options:

**A — PubChem (what the reference run used).** A `SMILES<TAB>CID` dump
(`data/downloads/pubchem/pubchem_2026-05-18.smi`, 7.2 GB, ~121M molecules), obtained
from the PubChem FTP full SDF export and flattened to SMILES.

**B — ZINC20/22 (built-in downloader).** Crawls the tranche index, RDKit-cleans, dedups:

```bash
python scripts/download_zinc.py --source zinc20 --crawl \
    --reactivity A --purchasability AB --sample-files 200 --limit 2000000 \
    --out data/downloads/zinc20/zinc20_subset.smi
# ZINC22 (huge): pass a CartBlanche22 tranche manifest instead of --crawl:
#   python scripts/download_zinc.py --source zinc22 --manifest zinc22_urls.txt --out ...
```

Any `.smi` / `.sdf(.gz)` / `.csv` works via `get_loader_for_file`.

---

## 2. Build the fast sampling index

For exactly-uniform O(1) sampling from a huge file (≈13× faster than random byte-seek,
no whole-file read), build a byte-offset index once. Scales to billions of lines.

```bash
python scripts/build_smiles_index.py data/downloads/pubchem/pubchem_2026-05-18.smi \
    --smiles-col 0 --id-col 1
# -> pubchem_2026-05-18.smi.idx.npy   (for 121M lines: ~922 MB, int64 offsets)
```

`SmilesFileLoader(..., sample='indexed')` then draws uniform random molecules instantly.

---

## 3. Stage 1 — generic chemical language model

Pretrain a GPT-style SMILES decoder by streaming fresh random chunks each round; the
model + optimizer state carry across rounds, checkpointing every round.

```bash
python scripts/train_pubchem_streaming.py \
    --file data/downloads/pubchem/pubchem_2026-05-18.smi \
    --sample-mode indexed \
    --no-validate --keep-charges \         # UNFILTERED: no drug-like bias
    --max-token-len 122 \
    --chunk-size 250000 --epochs-per-round 3 --rounds 14 \
    --hidden-dim 384 --num-layers 6 --num-heads 8 \
    --device mps --output checkpoints/base_pubchem_long.pt
```

**Multi-GPU / faster pretraining (NVIDIA).** On a multi-GPU box, replicate the step across
all visible GPUs and fan the per-round data prep (standardise + tokenise) out over CPU workers.
Data prep also skips the Morgan-fingerprint + scaffold work that is unused for LM training, so a
round is ~10× cheaper on the CPU side. An early-stop **patience** (k-round val-loss lookback)
replaces the block/epsilon loop, and the log prints **unique-example** counts per stage:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train_pubchem_streaming.py \
    --file <corpus>.smi --sample-mode indexed --no-validate --keep-charges \
    --max-token-len 150 --chunk-size 500000 --epochs-per-round 3 \
    --data-parallel --num-workers 32 --batch-size 2048 \      # batch is EFFECTIVE (split across GPUs)
    --patience 3 --min-delta 1e-3 --max-rounds 40 \           # stop after 3 rounds w/o val-loss gain
    --hidden-dim 384 --num-layers 6 --num-heads 8 \
    --device cuda --output checkpoints/base_pubchem_long.pt
# Stage-1 log: per-round + cumulative UNIQUE *sampled* compounds (by CID) + a final UNIQUE SUMMARY.
# RL stages (finetune_rl.py) log per-step + total UNIQUE *generated* molecules (canonical SMILES).
```

**Architecture** (see `docs/PLAN_3STAGE.md` and the presentation for a diagram): learned
absolute positional embeddings; 6 pre-norm causal-attention decoder blocks; d_model 384,
8 heads (d_k 48), FFN 1536, context 122, vocab 52, weight-tied LM head, ~10.8M params;
next-token cross-entropy.

**Reference result (14 rounds):** val loss **0.734 → 0.632** (smooth, monotonic);
generation **validity 98.7%, uniqueness 100%, novelty 100%, diversity 0.875, mean MW 405**.
→ `checkpoints/base_pubchem_long.pt` (+ `.best.pt`, `.vocab.json`).

Sanity-check any checkpoint:

```bash
python scripts/generate.py --checkpoint checkpoints/base_pubchem_long.pt --num-samples 20 --device mps
```

---

## 4. Stage 2 — constraints & objectives via RL

REINVENT-style policy gradient: reward = **hard constraint gate × weighted objective
desirabilities** (sources: `rdkit`, `jaqpot`, `rag`), with the frozen Stage-1 prior as
anchor to prevent collapse. Objectives are declared in YAML
(`config/objectives_nontoxic.yaml`: minimise predicted skin sensitisation [Jaqpot 2082]
+ carcinogenicity [Jaqpot 2081], DoA-soft; keep QED/SA sensible).

First cache the Jaqpot models so the run is fully offline (rate-limit-proof):

```bash
python scripts/cache_jaqpot_models.py 2082 2081      # -> data/cache/jaqpot/<id>.pkl
```

```bash
python scripts/finetune_rl.py \
    --base checkpoints/base_pubchem_long.pt \
    --objectives config/objectives_nontoxic.yaml \
    --jaqpot-mode offline --device mps --eval-samples 300 \
    --output checkpoints/rl_nontoxic_v2.pt
```

**Reference result (150 steps):**

| metric | before → after |
|---|---|
| mean reward | 0.505 → **0.624** |
| constraints OK | 0.853 → **0.960** |
| P(skin reaction) | 0.399 → **0.351** ↓ |
| P(carcinogenicity) | 0.428 → **0.379** ↓ |
| QED | 0.598 → 0.676 ↑ · SA 2.93 → 2.40 ↓ |

→ `checkpoints/rl_nontoxic_v2.pt`. (Drop the two `jaqpot` objectives for an
RDKit-only, dependency-free run.)

---

## 5. Stage 3 — RAG homing (re-target without redoing Stage 2)

Add a **RAG objective**: top-k Tanimoto similarity to a small reference set. Run **from
the Stage-2 checkpoint** so the RL prior anchors to the constrained model and the
Stage-2 objectives are *inherited* (reduced weight) — constraints are preserved while we
home onto new chemistry. See the examples below; the mechanism is dataset-agnostic
(swap the `--reference` set to re-target).

---

## 6. Real-world example #1 — bee-safe agrochemicals (ecotoxicity)

An **ecotoxicity** example on agrochemicals (pesticides/insecticides/herbicides/fungicides),
using **ApisTox** (Adamczyk, Poziemski & Siedlecki, *Sci. Data* 2024): 1,035 agrochemicals
with a binary honey-bee (*Apis mellifera*) toxicity label (739 non-toxic / 296 toxic),
openly downloadable (CC-BY-NC-4.0). Ecotox-aware framing: home toward **bee-safe** chemistry,
using **both** RAG similarity and the scaffold objective.

```bash
mkdir -p data/RAG/apistox
curl -sL -A chemiker/1.0 \
  "https://raw.githubusercontent.com/j-adamczyk/ApisTox_dataset/master/outputs/dataset_final.csv" \
  -o data/RAG/apistox/apistox.csv
python scripts/build_apistox_reference.py        # -> bee_safe.smi (739), bee_toxic.smi (296)
# (add --insecticides-only for the "anti-insect" subset)

python scripts/finetune_rl.py \
    --base checkpoints/base_pubchem_long.pt \
    --objectives config/objectives_apistox.yaml \
    --reference data/RAG/apistox/bee_safe.smi \
    --device mps --output checkpoints/rl_bee_safe_v2.pt
```

**Reference result (100 steps, RAG + scaffold + SA, from the generic base):**

| metric | before → after |
|---|---|
| mean reward | 0.266 → **0.565** |
| bee-safe **scaffold** match | 0.321 → **0.747** (+0.427) |
| bee-safe similarity (RAG) | 0.209 → **0.255** |
| constraints OK | 0.883 → **1.000** |
| validity | 0.970 → **1.000** · SA 2.95 → 2.27 |

The scaffold term gave the largest signal (+0.427): scaffolds are easier to hit than
whole-molecule similarity, so they give the RL a stronger gradient toward the reference's
chemotypes. → `checkpoints/rl_bee_safe_v2.pt`.

### Scaffold mode (`source: scaffold`)

Beyond per-molecule similarity, chemiker can reward **shared scaffolds**: it auto-extracts
the common **Bemis–Murcko scaffolds** of the reference set and scores generated molecules by
whether their scaffold matches one of them. Three modes (objective field `scaffold_mode`):

- **`exact`** — the molecule's exact Murcko scaffold must be among the common ones (binary).
- **`generic`** — match the *generic* ring-skeleton scaffold (atoms→C, bonds→single); more
  permissive (groups e.g. all 6-6 fused bicyclics).
- **`similarity`** — soft score = max Tanimoto of the molecule's scaffold vs the common ones
  (best gradient for RL).

Knobs: `scaffold_top_k` (keep the N most frequent scaffolds) and `scaffold_min_count`
(a scaffold must recur ≥ this often to count). The scaffolds are extracted from whatever
`--reference` you pass — a HIGH set, a LOW set, or **both pooled** into one file:

```bash
cat data/RAG/apistox/bee_safe.smi data/RAG/apistox/bee_toxic.smi > data/RAG/apistox/bee_all.smi
# then --reference data/RAG/apistox/bee_all.smi with a source: scaffold objective
```

A `scaffold` objective combines freely with `rag`, `jaqpot`, and `rdkit` objectives — see
`config/objectives_apistox.yaml`, which uses both `scaffold` (similarity) and `rag`.

**No dataset needed:** you can also supply the target scaffolds **directly** and skip the
reference set entirely — inline in the YAML (`scaffold_smiles: [...]`) or via `--scaffolds
FILE` (one scaffold SMILES per line). See `config/objectives_scaffold_only.yaml`:

```bash
python scripts/finetune_rl.py --base checkpoints/base_pubchem_long.pt \
    --objectives config/objectives_scaffold_only.yaml \
    --device mps --output checkpoints/rl_scaffold.pt      # no --reference
```

Stage 2 + Stage 3 are also wired as a one-shot script:
`bash scripts/run_stage23.sh checkpoints/base_pubchem_long.pt`.

---

## 7. Mass-generate, then harvest the best

Sample many, score by the **full multi-objective reward**, keep the top-K:

```bash
python scripts/generate_topk.py \
    --checkpoint checkpoints/rl_bee_safe_v2.pt \
    --objectives config/objectives_apistox.yaml \
    --reference data/RAG/apistox/bee_safe.smi \
    --max-generate 20000 --keep-generate 300 \
    --device mps --out checkpoints/bee_safe_top300.smi
```

"Best" = the same reward the model was trained against (similarity + scaffold + SA), so the
harvest reflects exactly the objectives the policy optimised.

---

## 8. Selectable similarity fingerprints (Stage 3)

The RAG similarity fingerprint is user-definable; defaults reproduce **ECFP4 + Tanimoto**.
Set per-run via YAML (`rag_fingerprint:` block) or CLI flags on `finetune_rl.py` /
`generate_topk.py`:

```bash
--fp-type {morgan,maccs,rdkit,atom_pair,topological_torsion}
--fp-radius 3        # Morgan radius (ECFP4=2, ECFP6=3)
--fp-bits 4096
--fp-features        # Morgan -> FCFP (feature/pharmacophore-based)
--fp-chirality
--fp-metric {tanimoto,cosine,euclidean}
```

Changing the fingerprint changes the similarity landscape — rebuild the reference store
and re-run Stage 3 for apples-to-apples comparisons.

---

## 9. Real-world example #2 — aqueous solubility (general, non-drug chemicals)

A second example on **general chemistry** (pesticides, agrochemicals, industrial
compounds — not drugs), using **AqSolDB** (Sorkun, Khetan & Er, *Sci. Data* 2019):
9,982 compounds with curated experimental aqueous solubility (LogS), one openly
downloadable file from Harvard Dataverse.

```bash
# download AqSolDB (TAB-separated despite .csv)
mkdir -p data/RAG/solubility
curl -sL -A chemiker/1.0 \
  "https://dataverse.harvard.edu/api/access/datafile/3407241" \
  -o data/RAG/solubility/aqsoldb.csv

# binarise -> HIGH (LogS>=0, highly soluble) / LOW (LogS<=-4, poorly soluble)
python scripts/build_solubility_reference.py
#   -> data/RAG/solubility/sol_high.smi (1057), sol_low.smi (2879)

# home onto highly-soluble chemistry (from the generic base, or the non-toxic base)
python scripts/finetune_rl.py \
    --base checkpoints/base_pubchem_long.pt \
    --objectives config/objectives_solubility.yaml \
    --reference data/RAG/solubility/sol_high.smi \
    --device mps --output checkpoints/rl_soluble.pt
```

`config/objectives_solubility_nontoxic.yaml` is the non-toxic variant (run from
`rl_nontoxic_v2.pt`) — the same "inherit Stage-2 constraints while homing" story as
example #1, but on a non-drug property. No drug-likeness term: we care about general chemicals.

---

## 10. Real-world example #3 — molecular photoswitches (materials chemistry)

A third example on **materials / optoelectronic** (non-drug) chemistry, using **The
Photoswitch Dataset** (Griffiths, Thawani et al., *Chem. Sci.* 2022): 405 azobenzene-derived
molecular photoswitches with measured absorption wavelengths, one file on GitHub. We home
toward **red-shifted, visible-light-addressable** switches (a real materials goal —
short-wavelength light is damaging and poorly tissue-penetrating), splitting on the
E-isomer π→π* wavelength.

```bash
mkdir -p data/RAG/photoswitch
curl -sL -A chemiker/1.0 \
  "https://raw.githubusercontent.com/Ryan-Rhys/The-Photoswitch-Dataset/master/dataset/photoswitches.csv" \
  -o data/RAG/photoswitch/photoswitches.csv

# binarise -> HIGH (>=400 nm, visible-light) / LOW (<=340 nm, short-wavelength)
python scripts/build_photoswitch_reference.py
#   -> data/RAG/photoswitch/switch_high.smi (166), switch_low.smi (144)

# home the non-toxic model onto red-shifted photoswitches (inherits non-toxicity)
python scripts/finetune_rl.py \
    --base checkpoints/rl_nontoxic_v2.pt \
    --objectives config/objectives_photoswitch_nontoxic.yaml \
    --reference data/RAG/photoswitch/switch_high.smi \
    --jaqpot-mode offline --device mps --eval-samples 300 \
    --output checkpoints/rl_photoswitch_nontoxic_v2.pt
```

**Reference result (150 steps):**

| metric | before → after |
|---|---|
| mean reward | 0.350 → **0.384** |
| constraints OK | 0.983 → **0.990** |
| photoswitch similarity | 0.155 → **0.167** ↑ |
| P(skin reaction) | 0.360 → **0.306** ↓ |
| P(carcinogenicity) | 0.387 → **0.325** ↓ |

Same pattern as the bee-safe and solubility examples: similarity to the red-shifted reference
rose while both toxicity endpoints fell (Stage-2 constraints inherited). The similarity gain
is small because the reference is tiny (166 molecules) and azobenzene N=N motifs are rare in a
random PubChem base — more steps or a stronger RAG weight push it further.
→ `checkpoints/rl_photoswitch_nontoxic_v2.pt`. (`config/objectives_photoswitch.yaml` is the
plain variant — homing from the generic base, no toxicity terms.)

## 11. Other easily-downloadable, non-drug datasets

Same recipe (download → binarise a property into a HIGH reference → home): adapt
`build_solubility_reference.py` / `build_photoswitch_reference.py` / `build_apistox_reference.py`
(change column names / threshold).

| Dataset | Property | Size | Download | Notes |
|---|---|---|---|---|
| **AqSolDB** | aqueous solubility (LogS) | 9,982 | Harvard Dataverse `doi:10.7910/DVN/OVHAW8` | general chemicals; example #2 |
| **The Photoswitch Dataset** | π→π* / n→π* wavelength, thermal half-life | 405 | GitHub `Ryan-Rhys/The-Photoswitch-Dataset` | azobenzene photoswitches; example #3 |
| **ApisTox** | honey-bee toxicity (binary) | 1,035 | GitHub `j-adamczyk/ApisTox_dataset` · Zenodo `10.5281/zenodo.13350981` | agrochemical ecotoxicity; example #1 (CC-BY-NC) |
| **ESOL / FreeSolv / Lipophilicity** | solubility / hydration free energy / logD | 1.1k–4.2k | MoleculeNet (`deepchem`) | classic property benchmarks |
| **HOPV15** | organic-photovoltaic properties | ~350 | Harvard Clean Energy Project | materials / optoelectronics |

---

## Reproduce the whole thing

```bash
# Stage 1 (long) then auto-run Stages 2 & 3:
python scripts/train_pubchem_streaming.py --file <corpus>.smi --sample-mode indexed \
    --no-validate --keep-charges --max-token-len 122 --chunk-size 250000 \
    --epochs-per-round 3 --rounds 14 --device mps --output checkpoints/base_pubchem_long.pt
bash scripts/run_stage23.sh checkpoints/base_pubchem_long.pt
```
