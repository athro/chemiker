#!/usr/bin/env bash
# Re-run the two subsequent stages on a given Stage-1 base checkpoint:
#   Stage 2  : RL toward non-toxicity (skin + carcinogenicity, DoA-gated)
#   Stage 3  : RAG homing toward highly water-soluble chemistry (inherits Stage-2 constraints)
#
# Jaqpot tox models (2082, 2081) are disk-cached -> fully offline, no API/rate limit.
#
# Usage:  bash scripts/run_stage23.sh [BASE_CHECKPOINT]
set -euo pipefail

BASE="${1:-checkpoints/base_pubchem_long.pt}"
CHEMENV=/Users/karwath/.pyenv/versions/3.14.4/envs/chemiker
PY="$CHEMENV/bin/python"
cd "$(dirname "$0")/.."
mkdir -p logs

if [ ! -f "$BASE" ]; then
  echo "ERROR: base checkpoint not found: $BASE" >&2
  exit 1
fi

echo "=== $(date) Stage 2: non-toxic from $BASE ==="
"$PY" scripts/finetune_rl.py \
  --base "$BASE" \
  --objectives config/objectives_nontoxic.yaml \
  --device mps --eval-samples 300 \
  --output checkpoints/rl_nontoxic_v2.pt 2>&1 | tee logs/stage2_$(date +%H%M).log

echo "=== $(date) Stage 3: non-toxic, highly-soluble homing ==="
"$PY" scripts/finetune_rl.py \
  --base checkpoints/rl_nontoxic_v2.pt \
  --objectives config/objectives_solubility_nontoxic.yaml \
  --reference data/RAG/solubility/sol_high.smi \
  --device mps --eval-samples 300 \
  --output checkpoints/rl_soluble_nontoxic_v2.pt 2>&1 | tee logs/stage3_$(date +%H%M).log

echo "=== $(date) DONE. Harvest with: ==="
echo "  $PY scripts/generate_topk.py --checkpoint checkpoints/rl_soluble_nontoxic_v2.pt \\"
echo "     --objectives config/objectives_solubility_nontoxic.yaml --reference data/RAG/solubility/sol_high.smi \\"
echo "     --max-generate 20000 --keep-generate 300 --device mps --out checkpoints/soluble_v2_top300.smi"
