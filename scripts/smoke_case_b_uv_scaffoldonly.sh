#!/usr/bin/env bash
# ── ABLATION SMOKE (BUILD-ONLY, PREPARE-NOT-RUN) — Pi Gate-1 21:59. Config-matching smoke for one
# new factorial cell config; same fail-closed contract as the reviewed scaffold/no-scaffold smokes.
# Also needs a mkdir for its fresh cell namespace. Do NOT run without Pi smoke-authorization.
#
# Case-B SCAFFOLD ALL-SOFT matching smoke — cheap, non-committal, fail-closed.
#
# 5-step RL from the frozen PubChem Stage-1 base with objectives_case_b_uv_scaffold_soft.yaml (BRICS
# scaffold + raised sa) on ONE GPU into a FRESH temp dir under a HARD wall timeout, then asserts the
# same active/report-only list + endpoint contract as the full scaffold launcher (9 active objectives).
# Pins/checks the reviewed commit + config + reference + BRICS scaffold source. Runs on titan.
set -Eeuo pipefail

TAG=case_b_scaffoldonly_smoke_authorized

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_case_b_uv_scaffoldonly_soft.yaml
REF=/data/chemiker/data/RAG/uv/uv_high.smi
SCAFFOLDS=/data/chemiker/data/RAG/uv/uv_brics_scaffolds.smi
GPU=0
SEED=20260905
SMOKE_WALL=1800
OBJ_SHA=2a26be5f729e9c13abd506b94f7eb6093422fa49348be7d4cebd4c904ea92ea9
REF_SHA=e813670b1e1ffe1228e926700f887d150c5def614043a4e4a660ecb22e3be591
SCAFFOLD_SHA=3119ac5027f34972c89c98d6b0d815fc8a24d18ae7c25b39cae81f66c75a3189

cd "$REPO"
git rev-parse -q --verify "refs/tags/$TAG^{commit}" >/dev/null 2>&1 || { echo "REFUSE: tag '$TAG' not found (overseer creates it after Pi smoke-authorization)." >&2; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "REFUSE: dirty tree." >&2; exit 1; }
[ "$(git rev-parse HEAD)" = "$(git rev-parse "$TAG^{commit}")" ] || { echo "REFUSE: HEAD != tag $TAG." >&2; exit 1; }
[ "$(sha256sum "$OBJ" | cut -d' ' -f1)" = "$OBJ_SHA" ] || { echo "REFUSE: objectives sha mismatch." >&2; exit 1; }
[ "$(sha256sum "$REF" | cut -d' ' -f1)" = "$REF_SHA" ] || { echo "REFUSE: uv reference sha mismatch." >&2; exit 1; }
[ "$(sha256sum "$SCAFFOLDS" | cut -d' ' -f1)" = "$SCAFFOLD_SHA" ] || { echo "REFUSE: scaffold sha mismatch." >&2; exit 1; }

mkdir -p /data/chemiker/data/case_b_scaffoldonly
SMOKEDIR=$(mktemp -d /data/chemiker/data/case_b_scaffoldonly/smoke_XXXXXXXX)
OUT=$SMOKEDIR/rl_uv_scaffoldonly_smoke.pt
MANIFEST=$SMOKEDIR/smoke_manifest.json

echo "Case-B scaffold smoke -> $SMOKEDIR (5 steps, eval 50, GPU $GPU, wall ${SMOKE_WALL}s)" >&2
timeout "$SMOKE_WALL" env CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/finetune_rl.py \
  --base "$BASE" --vocab "$VOCAB" --objectives "$OBJ" --reference "$REF" --scaffolds "$SCAFFOLDS" \
  --jaqpot-mode offline --device cuda --seed "$SEED" \
  --steps 5 --eval-samples 50 --checkpoint-every 5 \
  --output "$OUT" 2>&1 | tee "$SMOKEDIR/smoke.log"

"$PY" scripts/smoke_case_b_check.py "$OUT" "$OBJ" "$MANIFEST" \
  --min-validity 0.90 --rag-term uv --report-only largest_conjugated_system --expect-active 9 \
  --smoke-label case_b_uv_scaffoldonly_all_soft \
  --scaffold-term uv_scaffold --scaffolds "$SCAFFOLDS" \
  --require-endpoint skin --require-endpoint carcinogenicity --min-coverage 0.95 --min-unique 0.20
echo "smoke manifest -> $MANIFEST" >&2
