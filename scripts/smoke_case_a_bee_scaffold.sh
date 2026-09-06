#!/usr/bin/env bash
# Case-A SCAFFOLD ALL-SOFT matching smoke (safety-homing DEMONSTRATION) — cheap, non-committal, fail-closed.
#
# 5-step RL from the frozen PubChem Stage-1 base with objectives_case_a_bee_scaffold_soft.yaml (BRICS
# scaffold + raised sa) on ONE GPU into a FRESH temp dir under a HARD wall timeout, homing on the STRICT
# contact-band-0 TRAIN reference. Asserts the endpoint contract + 9 active objectives, NO report-only.
set -Eeuo pipefail

TAG=case_a_scaffold_smoke_authorized

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_case_a_bee_scaffold_soft.yaml
REF=/data/chemiker/data/RAG/apistox/contact_strict_train.smi
SCAFFOLDS=/data/chemiker/data/RAG/apistox/contact_strict_brics_scaffolds.smi
GPU=2
SEED=20260905
SMOKE_WALL=1800
OBJ_SHA=de5c0d3200ffeda293ab566bfae2a8254ea18106393aa6004a8c25f8be3e8d6e
REF_SHA=c46d81f849312163b85263824c681bd9efb48cee955868b9df97d7beacb37712
SCAFFOLD_SHA=ce57204453f51107cd52fde7f8754a7a1deb7ed14a6db3c534a4b0c9b9ed5d1b

cd "$REPO"
git rev-parse -q --verify "refs/tags/$TAG^{commit}" >/dev/null 2>&1 || { echo "REFUSE: tag '$TAG' not found (overseer creates it after Pi smoke-authorization)." >&2; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "REFUSE: dirty tree." >&2; exit 1; }
[ "$(git rev-parse HEAD)" = "$(git rev-parse "$TAG^{commit}")" ] || { echo "REFUSE: HEAD != tag $TAG." >&2; exit 1; }
[ "$(sha256sum "$OBJ" | cut -d' ' -f1)" = "$OBJ_SHA" ] || { echo "REFUSE: objectives sha mismatch." >&2; exit 1; }
[ "$(sha256sum "$REF" | cut -d' ' -f1)" = "$REF_SHA" ] || { echo "REFUSE: bee reference sha mismatch." >&2; exit 1; }
[ "$(sha256sum "$SCAFFOLDS" | cut -d' ' -f1)" = "$SCAFFOLD_SHA" ] || { echo "REFUSE: scaffold sha mismatch." >&2; exit 1; }

mkdir -p /data/chemiker/data/case_a_scaffold
SMOKEDIR=$(mktemp -d /data/chemiker/data/case_a_scaffold/smoke_XXXXXXXX)
OUT=$SMOKEDIR/rl_bee_scaffold_smoke.pt
MANIFEST=$SMOKEDIR/smoke_manifest.json

echo "Case-A scaffold smoke -> $SMOKEDIR (5 steps, eval 50, GPU $GPU, wall ${SMOKE_WALL}s)" >&2
timeout "$SMOKE_WALL" env CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/finetune_rl.py \
  --base "$BASE" --vocab "$VOCAB" --objectives "$OBJ" --reference "$REF" --scaffolds "$SCAFFOLDS" \
  --jaqpot-mode offline --device cuda --seed "$SEED" \
  --steps 5 --eval-samples 50 --checkpoint-every 5 \
  --output "$OUT" 2>&1 | tee "$SMOKEDIR/smoke.log"

"$PY" scripts/smoke_case_b_check.py "$OUT" "$OBJ" "$MANIFEST" \
  --min-validity 0.90 --rag-term bee --no-report-only --expect-active 9 \
  --smoke-label case_a_bee_scaffold_all_soft \
  --scaffold-term bee_scaffold --scaffolds "$SCAFFOLDS" \
  --require-endpoint skin --require-endpoint carcinogenicity --min-coverage 0.95 --min-unique 0.20
echo "smoke manifest -> $MANIFEST" >&2
