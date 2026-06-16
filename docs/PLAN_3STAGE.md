# Three-stage generative design plan

The target architecture (per project owner). Each stage builds on the previous; the
pipeline is **dataset-agnostic** and driven by editable YAML config.

```
Stage 1                      Stage 2                         Stage 3
generic chemical    ──▶   push constraints/objectives   ──▶  RAG-inspired
language model            via RL multi-objective              steering on a
(broad, UNFILTERED)       fine-tuning (YAML-defined)          small dataset
```

The key correction vs. earlier work: **drug-likeness must NOT be baked into Stage-1
training data.** Constraints/objectives are imposed later (Stage 2), not by filtering the
pretraining corpus.

---

## Stage 1 — Generic chemical language model  *(DONE — base model trained)*

Result: medium 384/6 (10.7M), 16 rounds × 5 epochs × 150k, unfiltered
(`--no-validate --keep-charges`) → `checkpoints/base_generic.pt` (+ `.best.pt`),
best val_loss 0.631, validity 98.7%, novelty 100%, mean MW 405. Generates broad
chemistry (lipids, triglycerides, polyacids) excluded by the old drug-like filter.


Learn broad chemistry from a large corpus with **no property/drug-like filter**.

- Tooling: `scripts/train_pubchem_streaming.py` with `--no-validate` (skip drug-like
  filters) and `--keep-charges` (preserve zwitterions/charged species). Salts/counterions
  are still dropped via largest-fragment (use `--keep-salts` to retain everything).
- Dataset-agnostic: any `.smi`/`.sdf(.gz)`/`.csv` via `get_loader_for_file`; streaming
  random sampling scales to the full 7.2 GB dump.
- Current run: medium 384/6 (10.7M params), 150k chunks, auto-continue to 16 rounds,
  → `checkpoints/base_generic.pt`.

**Known limitation:** the SMILES tokenizer uses a fixed 52-token vocabulary tuned for
organic chemistry. Truly inclusive coverage (organometallics, inorganics, exotic
elements) needs a **corpus-fit vocabulary** — a worthwhile Stage-1 v2 improvement.

---

## Stage 2 — Constraints & objectives via RL multi-objective optimization  *(IMPLEMENTED)*

Built: `config/objectives.yaml` + `RLConfig`; `chemiker/oracles/` (`RDKitOracle`);
`chemiker/rl/reward.py` (constraint gate × weighted desirabilities);
`chemiker/rl/reinforce.py` (REINVENT-style); `scripts/finetune_rl.py`; `tests/test_rl.py`.
Demo (base_generic, 150 steps, QED↑ / logP→2.5 / SA↓): mean reward 0.52→0.75,
QED 0.62→0.80, logP 3.28→2.59, SA 2.94→2.44, constraints 82%→96%, validity ~98% (no
collapse) → `checkpoints/rl_qed_logp_sa.pt`. Details below.


Fine-tune the Stage-1 base so generation respects **hard constraints** and optimizes
**soft objectives**, both declared in YAML.

### Config schema (proposed)

```yaml
# config/objectives.yaml
constraints:               # HARD — violating molecules get a large negative / zero reward
  molecular_weight: {min: 100, max: 700}
  num_rings: {max: 6}
  elements_allowed: [C, H, N, O, S, F, Cl, Br]
  no_radicals: true

objectives:                # SOFT — optimized by the RL reward
  - {name: qed,  source: rdkit, goal: maximize, weight: 1.0}
  - {name: logp, source: rdkit, goal: target, target: 2.5, weight: 0.5}
  - {name: sa,   source: rdkit, goal: minimize, weight: 0.3}   # synthetic accessibility
  - {name: tox,  source: jaqpot, model_id: "<jaqpot-model>", goal: minimize, weight: 1.0}

optimization:
  algorithm: reinforce        # reinforce (REINVENT-style) | ppo
  scalarization: weighted_sum # weighted_sum | pareto
  baseline: moving_average    # variance reduction for REINFORCE
  batch_size: 128
  steps: 2000
  kl_penalty: 0.1             # stay close to the Stage-1 prior (anti mode-collapse)
```

Pydantic models (`ConstraintConfig`, `ObjectiveConfig`, `OptimizationConfig`) mirror this
and slot into the existing `ChemikerConfig`. The current `FilterConfig` ranges become the
`constraints` block — same numbers, but now applied as RL reward terms, not data filters.

### Reward / oracle abstraction

```
BaseOracle.score(smiles) -> float | dict        # cached + batched
  ├─ RDKitOracle      local, fast: MW, logP, TPSA, QED, SA, ring/atom counts   (default)
  ├─ JaqpotOracle     remote QSAR via jaqpotpy (model_id) — NTUA Jaqpot platform
  └─ QSARToolboxOracle  OECD QSAR Toolbox WebAPI via Jaqpot's QSAR Toolbox SDK
```

Reward = (hard constraint gate) × (weighted/Pareto combination of objective scores).
Remote oracles (Jaqpot / OECD Toolbox) are network calls → **cache by canonical SMILES
and batch**; keep cheap RDKit terms local.

### RL mechanics (fits the existing code)

- `GenerationOutput` already returns per-token **`log_probs`** → directly usable for
  policy gradient.
- REINVENT-style REINFORCE: sample a batch → score with the reward → loss
  `-(reward - baseline) * sum(log_probs)`, plus a KL term to the frozen Stage-1 prior to
  prevent collapse. `Trainer.fine_tune()` is the integration hook.
- Start with `algorithm: reinforce`; PPO optional later.

### QSAR oracle sources (researched — Sarimveis / NTUA)

The owner pointed to Harry Sarimveis (NTUA) and a Python wrapper around the OECD Toolbox.
Findings:
- **Jaqpot** — in-silico modelling platform from NTUA's *Unit of Process Control &
  Informatics* (Sarimveis' group). REST/microservice API; Python client **`jaqpotpy`**
  (`pip install jaqpotpy`, API-key auth, deploys/serves sklearn-type models; beta).
  Docs: jaqpotpy.readthedocs.io · GitHub `ntua-unit-of-control-and-informatics/jaqpotpy`.
- **QSAR Toolbox Python SDK** (Jaqpot) — wraps the **OECD QSAR Toolbox WebAPI**
  (chemical identity, calculated parameters, profilers/endpoints).
  Page: jaqpot.org/docs/jaqpot-api/SDKs/qsartoolbox-python-sdk.
- **OECD QSAR Toolbox WebAPI** directly: qsartoolbox.org/developers/webapi (the Toolbox
  app runs on Windows; the WebAPI exposes its endpoints).
- Non-NTUA alternative: `pyqsartoolbox` (USEtox, Windows-only local wrapper).

Plan: implement `JaqpotOracle`/`QSARToolboxOracle` against these REST APIs as optional
objective sources; `RDKitOracle` is the dependency-free default for initial RL runs.

**Implemented now (credential plumbing, Jaqpot fully optional):**
- `JaqpotConfig` in `config.py` + a `jaqpot:` block in `config/default_config.yaml`
  (`enabled` default false; `credentials_dir`/`client_key_file`/`client_secret_file`,
  `base_url`). Credentials live OUTSIDE the repo (here: `~/.jaqpot.org/` holding
  `client_key.txt` + `client_secret.txt`).
- `chemiker/oracles/jaqpot.py`: `resolve_credentials`, `credentials_present`,
  `jaqpotpy_installed`, `jaqpot_available` (enabled AND creds AND jaqpotpy),
  `require_credentials` (clear error), `status` (no secrets ever logged).
- `scripts/check_jaqpot.py` — verifies the key exists / reports availability.
- Optional dep extra: `pip install chemiker[jaqpot]` (jaqpotpy). `jaqpot_available()` is
  the gate any Stage-2 oracle must pass before making remote calls.

---

## Stage 3 — RAG-inspired steering on a small dataset

Use a small reference set to bias generation toward a target region (the original
ChemRagger idea). Infrastructure already exists: `chemiker/rag/` (`MoleculeStore`,
`Retriever`) and `chemiker/embeddings/`. Combine with the Stage-2 model; the
`# RAG-INTEGRATION POINT` marker in `transformer.generate()` and `RAGConfig.alpha` are the
hooks. (See `docs/ROADMAP.md`.)

---

## Mapping to the original roadmap

| Original task | This plan |
|---|---|
| Task 3 generation model | **Stage 1** (generic LM, unfiltered) |
| Task 4 guidance/constraints | **Stage 2** (RL multi-objective + YAML; QSAR oracles) |
| Task 2 embedding & RAG | **Stage 3** (RAG steering) |
