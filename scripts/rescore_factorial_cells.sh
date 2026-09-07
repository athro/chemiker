#!/usr/bin/env bash
# READ-ONLY re-score / re-emit for the factorial blockers (human ruling A2 + B1', Pi build-gate).
#
# Runs the PATCHED held-out evaluator over ALREADY-PUBLISHED + COMPLETE models — NO training, NO
# retrain, NO republish of any model. Produces the four MISSING crosslinkable cell reports:
#   A2  y00 STANDALONE panel-scored, both cases (rl_uv_nontoxic / rl_bee_safe_demo) WITH --scaffolds
#       + the mandatory comparator, so each y00 gets scaffold_mean, all three samples + a comparator block.
#   B   re-emit the held-out report for case_b_seed2_y10 / y11 over their published models (the reports
#       that died on the RDKit bad-bond-stereo invariant — now defended in the evaluator).
# Serialized (one GPU at a time; the crash was NOT OOM but serialize for clean provenance). Fresh
# namespace checkpoints/factorial_rescore/<cell>/ — never overwrites an existing COMPLETE/PUBLISHED
# model or report. The eval commit (this HEAD) is recorded distinctly from the unchanged training
# commit 6b9aa2b. Committing this file does NOT run it; overseer runs on titan after Pi passes the
# eval-patch build-gate.
set -Eeuo pipefail
set -o noclobber

TAG=factorial_rescore_authorized

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
CKPTS=$REPO/checkpoints
OUTROOT=$CKPTS/factorial_rescore
GPU=0
SEED_UNUSED=0                       # eval uses its OWN frozen generation seed (20260906); no training
EVAL_WALL=3600

# --- data / panels / references (Case B = UV, Case A = contact-strict bee) ---
UV_HELDOUT=$REPO/data/RAG/UV_filters/stda_pilot_frozen_v1.smi
UV_REF=/data/chemiker/data/RAG/uv/uv_high.smi
UV_PANEL=/data/chemiker/data/RAG/uv/uv_brics_scaffolds.smi
A_HELDOUT=/data/chemiker/data/RAG/apistox/contact_strict_heldout.smi
A_REF=/data/chemiker/data/RAG/apistox/contact_strict_train.smi
A_PANEL=/data/chemiker/data/RAG/apistox/contact_strict_brics_scaffolds.smi
A_MODERATE=/data/chemiker/data/RAG/apistox/contact_contrast_bands.smi
A_ORAL=/data/chemiker/data/RAG/apistox/oral_strict.smi

# --- models under re-score (already PUBLISHED; read-only) ---
B_Y00=$CKPTS/case_b_uv/rl_uv_nontoxic.pt
A_Y00=$CKPTS/case_a_bee/rl_bee_safe_demo.pt
B_S2_Y10=$CKPTS/case_b_seed2_y10/rl_uv_seed2_y10.pt
B_S2_Y11=$CKPTS/case_b_seed2_y11/rl_uv_seed2_y11.pt

# --- trusted sha256 (abort on mismatch) ---
BASE_SHA=c961964e490c06b52b431d668921677d3bd88185e4769addbcef36b7d8888902
VOCAB_SHA=46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96
UV_HELDOUT_SHA=e5a61900aeb7a6905cc1b9c2fa03d05c2480353666d5bb5b903807889c9e93dd
UV_REF_SHA=e813670b1e1ffe1228e926700f887d150c5def614043a4e4a660ecb22e3be591
UV_PANEL_SHA=3119ac5027f34972c89c98d6b0d815fc8a24d18ae7c25b39cae81f66c75a3189
A_HELDOUT_SHA=2c9fa7c94522ffa11bd1059ab5c24d58ce576a7584f2d14e5f28234bb023d6cd
A_REF_SHA=c46d81f849312163b85263824c681bd9efb48cee955868b9df97d7beacb37712
A_PANEL_SHA=ce57204453f51107cd52fde7f8754a7a1deb7ed14a6db3c534a4b0c9b9ed5d1b
A_MODERATE_SHA=7e6418d59d27afe723b39415c237e8eec5987c633c01684941af4f642b2ccadc
A_ORAL_SHA=2970c57348196e1f1c8883b33379f172175a62977cbe52e77e89f94c6c553f69
B_Y00_SHA=7abf30be30fa604ea8219b986a97f3af3b9a75ee9032d3c595a55952d82049b3
A_Y00_SHA=50378a6bd189abd203c84bf2caa1114fb18276acd6a0a99dec13bbc08ca2fc9b
B_S2_Y10_SHA=9e66b861ebd7e5c5920c2a74f092142d9f1746cf89f79fbf103dce5008a48b29
B_S2_Y11_SHA=4bf3415a84d7586b1fb7d6dc451f3db6f535c7987827d2e46884bcec8e4dcce1
EVAL_SHA=73fb0af9b335ef24024013d7f5ee640dfb5a7a58c37ff13c99490257c604d479
SCAFFOLD_GAMING_SHA=9e06725bc38e619a29012f0456ce7e1feb9499e3fa128e6b12c39cf911121fdf

cd "$REPO"

_check_sha () {  # <path> <expected> <label>
  local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  if [ "$got" != "$2" ]; then echo "REFUSE: $3 sha256 $got != expected $2" >&2; exit 1; fi
  echo "verified $3 $got" >&2
}

# reviewed-identity gate: authorization tag must exist AND HEAD == its commit (clean tree).
git rev-parse -q --verify "refs/tags/$TAG^{commit}" >/dev/null 2>&1 || {
  echo "REFUSE: authorization tag '$TAG' not found (overseer creates it after Pi eval-patch gate)." >&2; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "REFUSE: tracked tree dirty." >&2; exit 1; }
EVAL_COMMIT=$(git rev-parse HEAD)
[ "$EVAL_COMMIT" = "$(git rev-parse "$TAG^{commit}")" ] || { echo "REFUSE: HEAD != tag $TAG." >&2; exit 1; }

# pin the evaluator + shared scoring util + base + all data/panels/references + the 4 target models.
_check_sha scripts/case_b_heldout_eval.py "$EVAL_SHA"          code:case_b_heldout_eval.py
_check_sha chemiker/rl/scaffold_gaming.py "$SCAFFOLD_GAMING_SHA" code:scaffold_gaming.py
_check_sha "$BASE"  "$BASE_SHA"  base-checkpoint
_check_sha "$VOCAB" "$VOCAB_SHA" base-vocab
_check_sha "$UV_HELDOUT" "$UV_HELDOUT_SHA" uv-heldout
_check_sha "$UV_REF" "$UV_REF_SHA" uv-reference
_check_sha "$UV_PANEL" "$UV_PANEL_SHA" uv-brics-panel
_check_sha "$A_HELDOUT" "$A_HELDOUT_SHA" bee-heldout
_check_sha "$A_REF" "$A_REF_SHA" bee-reference
_check_sha "$A_PANEL" "$A_PANEL_SHA" bee-brics-panel
_check_sha "$A_MODERATE" "$A_MODERATE_SHA" bee-contrast-moderate
_check_sha "$A_ORAL" "$A_ORAL_SHA" bee-contrast-oral
_check_sha "$B_Y00" "$B_Y00_SHA" model:case_b_y00
_check_sha "$A_Y00" "$A_Y00_SHA" model:case_a_y00
_check_sha "$B_S2_Y10" "$B_S2_Y10_SHA" model:case_b_seed2_y10
_check_sha "$B_S2_Y11" "$B_S2_Y11_SHA" model:case_b_seed2_y11

mkdir -p "$OUTROOT"

# Pi 11:12 item 3 — preflight: ALL four output dirs ABSENT + every source model's vocab / COMPLETE
# (status+hash) / PUBLISHED (status+launch-manifest hash) verified BEFORE spending any N=2000 run.
"$PY" scripts/rescore_support.py preflight --ckpts "$CKPTS" --outroot "$OUTROOT"

# run ONE read-only eval into a FRESH cell dir (never overwrites an existing report). Serialized.
_rescore () {  # <cell> <final_model> <heldout> <ref> <panel> <comparator> [extra eval args...]
  local cell=$1 model=$2 heldout=$3 ref=$4 panel=$5 comparator=$6; shift 6
  local dir=$OUTROOT/$cell
  local out=$dir/$(basename "$model").heldout_eval.json
  mkdir -p "$dir"
  echo "== rescore $cell (eval_commit=$EVAL_COMMIT, GPU $GPU) -> $out" >&2
  local rc=0
  CUDA_VISIBLE_DEVICES="$GPU" timeout "$EVAL_WALL" "$PY" scripts/case_b_heldout_eval.py \
    --final "$model" --final-vocab "$model".vocab.json \
    --base "$BASE" --base-vocab "$VOCAB" --device cuda \
    --heldout "$heldout" --training-ref "$ref" --scaffolds "$panel" \
    --comparator "$comparator" --comparator-vocab "$comparator".vocab.json \
    --out "$out" --samples-dir "$dir" "$@" || rc=$?
  if [ "$rc" -ne 0 ]; then
    # item 2 — shell-level fallback: main()'s Python handler cannot run on timeout(124)/SIGKILL(137).
    # If no evaluator marker exists, write a fail-closed INCOMPLETE + quarantine the partial cell dir;
    # preserve the original exit status.
    "$PY" scripts/rescore_support.py quarantine --dir "$dir" --out "$out" --rc "$rc" \
      --reason "eval rc=$rc (timeout=124/SIGKILL=137 leave no evaluator marker)" \
      --quarantine-root "$OUTROOT/quarantine" || true
    echo "FATAL: rescore $cell failed rc=$rc (INCOMPLETE marker + quarantine written)" >&2
    exit "$rc"
  fi
  # item 4 — hash-link the artifacts (evaluator/helper hashes + report/sample hashes + eval commit).
  "$PY" scripts/rescore_support.py provenance --dir "$dir" --out "$out" \
    --eval-commit "$EVAL_COMMIT" --eval-sha "$EVAL_SHA" --sg-sha "$SCAFFOLD_GAMING_SHA"
  echo "== rescore $cell OK" >&2
}

# A2 — y00 standalone panel-scored, both cases (comparator == the y00 no-scaffold model itself).
_rescore case_b_y00      "$B_Y00"    "$UV_HELDOUT" "$UV_REF" "$UV_PANEL" "$B_Y00"
_rescore case_a_y00      "$A_Y00"    "$A_HELDOUT"  "$A_REF"  "$A_PANEL"  "$A_Y00" \
         --contrast "moderate=$A_MODERATE" --contrast "oral=$A_ORAL"
# B — re-emit the seed-2 y10 / y11 reports (comparator == the pinned no-scaffold Case-B model).
_rescore case_b_seed2_y10 "$B_S2_Y10" "$UV_HELDOUT" "$UV_REF" "$UV_PANEL" "$B_Y00"
_rescore case_b_seed2_y11 "$B_S2_Y11" "$UV_HELDOUT" "$UV_REF" "$UV_PANEL" "$B_Y00"

echo "ALL rescores complete under $OUTROOT (eval_commit=$EVAL_COMMIT; models untouched)." >&2
