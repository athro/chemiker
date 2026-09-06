#!/usr/bin/env bash
# ── ABLATION SMOKE (BUILD-ONLY, PREPARE-NOT-RUN) — Pi Gate-1 21:59. Config-matching smoke for one
# new factorial cell config; same fail-closed contract as the reviewed scaffold/no-scaffold smokes.
# Also needs a mkdir for its fresh cell namespace. Do NOT run without Pi smoke-authorization.
#
# Case-B ALL-SOFT matching smoke (wispa-Pi 2026-09-05 blocker 5) — cheap, non-committal, fail-closed.
#
# 5-step RL from the frozen PubChem Stage-1 base with config/objectives_case_b_uv_soft.yaml on ONE GPU
# into a FRESH temp dir under a HARD wall timeout, then asserts (scripts/smoke_case_b_check.py) the SAME
# active/report-only list, fixed-denominator policy and endpoint contract (finite des_/raw_/abstain_/ad_
# + coverage>=0.95) + uniqueness>=0.20 as the full launcher. Pins/checks the reviewed commit + config +
# reference. Does NOT publish or fire the full run. Runs on titan. Emits a smoke manifest.
set -Eeuo pipefail

# reviewed-identity via out-of-band annotated tag (overseer ruling). The smoke runs at Pi
# smoke-authorization (before the full-run tag exists), so it uses its OWN tag; the overseer
# creates `case_b_smoke_authorized` only after Pi authorizes the smoke.
TAG=case_b_saonly_smoke_authorized

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_case_b_uv_saonly_soft.yaml
REF=/data/chemiker/data/RAG/uv/uv_high.smi
GPU=0
SEED=20260905
SMOKE_WALL=1800                      # hard outer wall timeout (blocker 5)
OBJ_SHA=19a4e7557036bb401159f4277f9e95ca7f4a60c605dbb8a3a0ca2d71595473ba
REF_SHA=e813670b1e1ffe1228e926700f887d150c5def614043a4e4a660ecb22e3be591

cd "$REPO"
git rev-parse -q --verify "refs/tags/$TAG^{commit}" >/dev/null 2>&1 || { echo "REFUSE: tag '$TAG' not found (overseer creates it after Pi smoke-authorization)." >&2; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "REFUSE: dirty tree." >&2; exit 1; }
[ "$(git rev-parse HEAD)" = "$(git rev-parse "$TAG^{commit}")" ] || { echo "REFUSE: HEAD != tag $TAG." >&2; exit 1; }
[ "$(sha256sum "$OBJ" | cut -d' ' -f1)" = "$OBJ_SHA" ] || { echo "REFUSE: objectives sha mismatch." >&2; exit 1; }
[ "$(sha256sum "$REF" | cut -d' ' -f1)" = "$REF_SHA" ] || { echo "REFUSE: uv reference sha mismatch." >&2; exit 1; }

mkdir -p /data/chemiker/data/case_b_saonly
SMOKEDIR=$(mktemp -d /data/chemiker/data/case_b_saonly/smoke_XXXXXXXX)
OUT=$SMOKEDIR/rl_uv_saonly_smoke.pt
MANIFEST=$SMOKEDIR/smoke_manifest.json

echo "Case-B all-soft smoke -> $SMOKEDIR (5 steps, eval 50, GPU $GPU, wall ${SMOKE_WALL}s)" >&2
timeout "$SMOKE_WALL" env CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/finetune_rl.py \
  --base "$BASE" --vocab "$VOCAB" --objectives "$OBJ" --reference "$REF" \
  --jaqpot-mode offline --device cuda --seed "$SEED" \
  --steps 5 --eval-samples 50 --checkpoint-every 5 \
  --output "$OUT" 2>&1 | tee "$SMOKEDIR/smoke.log"

"$PY" scripts/smoke_case_b_check.py "$OUT" "$OBJ" "$MANIFEST" \
  --min-validity 0.90 --rag-term uv --report-only largest_conjugated_system \
  --require-endpoint skin --require-endpoint carcinogenicity --min-coverage 0.95 --min-unique 0.20
echo "smoke manifest -> $MANIFEST" >&2
