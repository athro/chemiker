#!/usr/bin/env bash
# Case-A ALL-SOFT matching smoke (safety-homing DEMONSTRATION) — cheap, non-committal, fail-closed.
#
# 5-step RL from the frozen PubChem Stage-1 base with config/objectives_case_a_bee_soft.yaml on ONE GPU
# into a FRESH temp dir under a HARD wall timeout, homing on the STRICT contact-band-0 TRAIN reference
# (contact_strict_train.smi). Asserts the same active list, endpoint contract (finite des_/raw_/abstain_/
# ad_ + coverage>=0.95) + uniqueness>=0.20 as the full launcher; 8 active, NO report-only. Pins/checks
# the reviewed commit + config + reference. Runs on titan.
set -Eeuo pipefail

# reviewed-identity via out-of-band annotated tag (overseer ruling); smoke-authorization tag.
TAG=case_a_smoke_authorized

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_case_a_bee_soft.yaml
REF=/data/chemiker/data/RAG/apistox/contact_strict_train.smi
GPU=2
SEED=20260905
SMOKE_WALL=1800
OBJ_SHA=5c49018d42725d2fcc50868058d29272d2c5de054655ab96c342796d2e04ac31
REF_SHA=c46d81f849312163b85263824c681bd9efb48cee955868b9df97d7beacb37712

cd "$REPO"
git rev-parse -q --verify "refs/tags/$TAG^{commit}" >/dev/null 2>&1 || { echo "REFUSE: tag '$TAG' not found (overseer creates it after Pi smoke-authorization)." >&2; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "REFUSE: dirty tree." >&2; exit 1; }
[ "$(git rev-parse HEAD)" = "$(git rev-parse "$TAG^{commit}")" ] || { echo "REFUSE: HEAD != tag $TAG." >&2; exit 1; }
[ "$(sha256sum "$OBJ" | cut -d' ' -f1)" = "$OBJ_SHA" ] || { echo "REFUSE: objectives sha mismatch." >&2; exit 1; }
[ "$(sha256sum "$REF" | cut -d' ' -f1)" = "$REF_SHA" ] || { echo "REFUSE: bee reference sha mismatch." >&2; exit 1; }

SMOKEDIR=$(mktemp -d /data/chemiker/data/case_a_bee/smoke_XXXXXXXX)
OUT=$SMOKEDIR/rl_bee_smoke.pt
MANIFEST=$SMOKEDIR/smoke_manifest.json

echo "Case-A all-soft smoke -> $SMOKEDIR (5 steps, eval 50, GPU $GPU, wall ${SMOKE_WALL}s)" >&2
timeout "$SMOKE_WALL" env CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/finetune_rl.py \
  --base "$BASE" --vocab "$VOCAB" --objectives "$OBJ" --reference "$REF" \
  --jaqpot-mode offline --device cuda --seed "$SEED" \
  --steps 5 --eval-samples 50 --checkpoint-every 5 \
  --output "$OUT" 2>&1 | tee "$SMOKEDIR/smoke.log"

"$PY" scripts/smoke_case_b_check.py "$OUT" "$OBJ" "$MANIFEST" \
  --min-validity 0.90 --rag-term bee --no-report-only --smoke-label case_a_bee_all_soft \
  --require-endpoint skin --require-endpoint carcinogenicity --min-coverage 0.95 --min-unique 0.20
echo "smoke manifest -> $MANIFEST" >&2
