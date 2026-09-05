#!/usr/bin/env bash
# Case-B ALL-SOFT matching smoke (wispa-Pi 2026-09-05 P1c) — cheap, non-committal.
#
# 5-step RL from the frozen PubChem Stage-1 base with config/objectives_case_b_uv_soft.yaml on
# ONE GPU, into a FRESH temp dir, then asserts (scripts/smoke_case_b_check.py): base+vocab load,
# UV-RAG store builds, reward builds, validity > 0.9 over 50 samples, no NaN, the report-only
# largest_conjugated_system diagnostic is present-but-not-scored, and a checkpoint is written.
# Mirrors launch_case_b_uv.sh's invocation (same config/base/vocab/reference); it does NOT
# publish and does NOT fire the full run. Runs on titan (base lives there). Emits a smoke manifest.
set -Eeuo pipefail

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_case_b_uv_soft.yaml
REF=/data/chemiker/data/RAG/uv/uv_high.smi
GPU=0
SEED=20260905

cd "$REPO"
SMOKEDIR=$(mktemp -d /data/chemiker/data/case_b_uv/smoke_XXXXXXXX)
OUT=$SMOKEDIR/rl_uv_smoke.pt
MANIFEST=$SMOKEDIR/smoke_manifest.json

echo "Case-B all-soft smoke -> $SMOKEDIR (5 steps, eval 50, GPU $GPU)" >&2
env CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/finetune_rl.py \
  --base "$BASE" --vocab "$VOCAB" --objectives "$OBJ" --reference "$REF" \
  --jaqpot-mode offline --device cuda --seed "$SEED" \
  --steps 5 --eval-samples 50 --checkpoint-every 5 \
  --output "$OUT" 2>&1 | tee "$SMOKEDIR/smoke.log"

"$PY" scripts/smoke_case_b_check.py "$OUT" "$OBJ" "$MANIFEST" \
  --min-validity 0.9 --rag-term uv --report-only largest_conjugated_system
echo "smoke manifest -> $MANIFEST" >&2
