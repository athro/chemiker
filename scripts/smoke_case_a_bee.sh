#!/usr/bin/env bash
# Case-A ALL-SOFT matching smoke (safety-homing DEMONSTRATION) — cheap, non-committal.
#
# 5-step RL from the frozen PubChem Stage-1 base with config/objectives_case_a_bee_soft.yaml on
# ONE GPU into a FRESH temp dir, then asserts (scripts/smoke_case_b_check.py, generic): base+vocab
# load, bee-RAG store builds, reward builds, validity > 0.9 over 50, no NaN, 8 active objectives
# (no report-only), ckpt written. Mirrors launch_case_a_bee.sh's invocation. Runs on titan.
set -Eeuo pipefail

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_case_a_bee_soft.yaml
REF=/data/chemiker/data/RAG/apistox/contact_safe.smi
GPU=0
SEED=20260905

cd "$REPO"
SMOKEDIR=$(mktemp -d /data/chemiker/data/case_a_bee/smoke_XXXXXXXX)
OUT=$SMOKEDIR/rl_bee_smoke.pt
MANIFEST=$SMOKEDIR/smoke_manifest.json

echo "Case-A all-soft smoke -> $SMOKEDIR (5 steps, eval 50, GPU $GPU)" >&2
env CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/finetune_rl.py \
  --base "$BASE" --vocab "$VOCAB" --objectives "$OBJ" --reference "$REF" \
  --jaqpot-mode offline --device cuda --seed "$SEED" \
  --steps 5 --eval-samples 50 --checkpoint-every 5 \
  --output "$OUT" 2>&1 | tee "$SMOKEDIR/smoke.log"

"$PY" scripts/smoke_case_b_check.py "$OUT" "$OBJ" "$MANIFEST" \
  --min-validity 0.9 --rag-term bee --no-report-only
echo "smoke manifest -> $MANIFEST" >&2
