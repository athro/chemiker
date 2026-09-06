#!/usr/bin/env bash
# ── ABLATION CELL y10 · seed 20260905 (s1) · scaffold ON (passes --scaffolds to training).
# Factorial scaffold×SA (Pi Gate-1 21:59, BUILD-ONLY). Derived from the reviewed d19750f contained launcher; only objective/namespace/seed/tag/training-scaffolds differ. Fresh publish
# namespace checkpoints/case_a_scaffoldonly/. One invocation, no retry/resume/override. Do NOT run without Pi smoke-auth.
#
# Gate-3 FRESH signed launcher — Case A (bee-safe agrochemicals), ALL-SOFT Stage-3 RAG homing.
#
# ⚠ CONTACT-ROUTE / ApisTox-band-0 strict bee-safe DEMONSTRATION ONLY — no bee-safety/efficacy claim
# (blueprint §8.4b, Pi ruling 4; efficacy/bee-LD50 heads are DESIGN-HELD Phase-1c). Structurally
# identical to launch_case_b_uv.sh (same containment + full SHA-pin + reviewed-identity gate),
# homing on the strict-contact TRAIN cohort. Committing this does NOT fire a run; the overseer runs
# it on titan only after Pi authorizes + the Case-A matching smoke is green.
set -Eeuo pipefail
set -o noclobber

# reviewed identity (blocker 3, overseer ruling): out-of-band annotated git TAG. The overseer creates
# tag `case_a_authorized` ONLY after Pi PASS; refuse unless it exists AND HEAD is exactly its commit
# on a clean tree. Editing this launcher forces dirty-tree / HEAD-off-tag -> REFUSE. No self-hash.
TAG=case_a_scaffoldonly_authorized

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_case_a_bee_scaffoldonly_soft.yaml
REF=/data/chemiker/data/RAG/apistox/contact_strict_train.smi   # strict contact band0 TRAIN split
SOURCE_CSV=data/RAG/apistox/apistox.csv                        # Case-A source (blocker 3)
SPLIT_PROV=data/RAG/apistox/case_a_split_provenance.json       # frozen split provenance (blocker 3)
HELDOUT=/data/chemiker/data/RAG/apistox/contact_strict_heldout.smi   # scaffold-held-out (report)
CONTRAST_MODERATE=/data/chemiker/data/RAG/apistox/contact_contrast_bands.smi  # contrast-only
CONTRAST_ORAL=/data/chemiker/data/RAG/apistox/oral_strict.smi                 # contrast-only
SCAFFOLDS=/data/chemiker/data/RAG/apistox/contact_strict_brics_scaffolds.smi  # FROZEN BRICS target T
MINING_MANIFEST=config/brics_scaffold_mining_manifest.json    # counts/SHA/params/stability (committed)
RUNDIR=/data/chemiker/data/case_a_scaffoldonly
ATTEMPTS=$RUNDIR/attempts
QUARANTINE=$RUNDIR/quarantine
PUBLISH_DIR=$REPO/checkpoints/case_a_scaffoldonly
PUBLISH_BASE=$PUBLISH_DIR/rl_bee_scaffoldonly_demo.pt
# PUBLISHED no-scaffold Stage-2 comparator (Pi Gate-3 item 1): MANDATORY + SHA-pinned; preflight
# below verifies model AND vocab BEFORE training. Absence OR mismatch = fatal (no fail-open).
COMPARATOR=$REPO/checkpoints/case_a_bee/rl_bee_safe_demo.pt
COMPARATOR_VOCAB=$COMPARATOR.vocab.json

GPU=2                     # Case A pinned GPU 2 (parallel with Case B on GPU 0) — D2
SEED=20260905
STEPS=300                 # batch 32 -> 300 steps = equal sample budget (D1)
EVAL_N=300
BATCH=32
SIGMA=80
LR=0.0001
CKPT_EVERY=25
MAX_WALL=14400
CONTAIN_TIMEOUT=16200
REPORT_TIMEOUT=3600       # hard outer cap on the post-completion held-out report (patch-v2 item 1)

MIN_VALIDITY=0.90
MIN_UNIQUE=0.20
MIN_COVERAGE=0.95

MAX_LOADAVG=24; MAX_GPU_TEMP=80; MAX_GPU_MEM_MIB=1000; MAX_GPU_UTIL=20; MIN_FREE_GB=50

BASE_SHA=c961964e490c06b52b431d668921677d3bd88185e4769addbcef36b7d8888902
VOCAB_SHA=46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96
REF_SHA=c46d81f849312163b85263824c681bd9efb48cee955868b9df97d7beacb37712
CSV_SHA=de4b160a23601a44ac5ec5b23aae95973acba060135630a6df8f73d128baea9e
PROV_SHA=3e3dd50cfbb59d44c56da5b652abaa982b3ba6550439f27ed8487dfff72be51d
OBJ_SHA=d60bb13087dedebac789a95ec5e140892e65d3b75d4081ee53411c33e0d7aebb
SCAFFOLD_SHA=ce57204453f51107cd52fde7f8754a7a1deb7ed14a6db3c534a4b0c9b9ed5d1b
MINING_MANIFEST_SHA=7dc0546445cb540a7f93a7f020d6a770cfc8443a5b3737c37a12d592cdd7b160
FINETUNE_SHA=ba5a7ef73bcf1b81ef92d2e47f3ff140dba6f3339f1562dc2e8e6852e1e9f652
REWARD_SHA=23cf06aa17763d90d46ded6289576d51bc964d8622222359ce3d1109bd33c887
REINFORCE_SHA=02b386ebf718d64d042c33aae48a06e4b22c27c17f152dbe01032d8cd18f8f19
CONFIG_PY_SHA=249d25c9347b08c923567a7ab306cf30277985608f7c1dc54378c258ba70f571
BUILDERS_SHA=afc389220925ad9ddf7db08e533480157ffaaa72aae060aa02d4be3038ddd62d
TOKENIZER_SHA=1d4f8689e20c7edef28c01cf516dd6ad61cc5f1ecb5c84d27e2551517e1884a2
CONTAIN_SHA=046062a2534b5a1d5ace951cb4f69db2bed1a822b51dee6f68d08d6557795196
EVAL_SHA=5d090894cf2d2bc0f9881ae545f59b6d16e2963cdb005fc2a270a9a49b607da4
COMPARATOR_SHA=50378a6bd189abd203c84bf2caa1114fb18276acd6a0a99dec13bbc08ca2fc9b
COMPARATOR_VOCAB_SHA=46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96
HELDOUT_SHA=2c9fa7c94522ffa11bd1059ab5c24d58ce576a7584f2d14e5f28234bb023d6cd
MODERATE_SHA=7e6418d59d27afe723b39415c237e8eec5987c633c01684941af4f642b2ccadc
ORAL_SHA=2970c57348196e1f1c8883b33379f172175a62977cbe52e77e89f94c6c553f69
JAQPOT_2081_SHA=060fc935fb44b408615ae82549a1348fbb59ee0531f680926fa2a810b85236dd
JAQPOT_2082_SHA=5b5e3c746a1b500cbad6e437d1b3080413ed7030e6d0468f57b73dbb04226629

cd "$REPO"

_check_sha () {
  local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  if [ "$got" != "$2" ]; then echo "REFUSE: $3 sha256 $got != expected $2" >&2; exit 1; fi
  echo "verified $3 $got" >&2
}

if ! git rev-parse -q --verify "refs/tags/$TAG^{commit}" >/dev/null 2>&1; then
  echo "REFUSE: authorization tag '$TAG' not found (overseer creates it only after Pi PASS)." >&2; exit 1
fi
TAG_COMMIT=$(git rev-parse "$TAG^{commit}")
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "REFUSE: tracked tree is dirty — commit before a signed launch." >&2; exit 1
fi
COMMIT=$(git rev-parse HEAD)
[ "$COMMIT" = "$TAG_COMMIT" ] || { echo "REFUSE: HEAD $COMMIT != tag $TAG ($TAG_COMMIT)" >&2; exit 1; }

_check_sha "$BASE"  "$BASE_SHA"  base-checkpoint
_check_sha "$VOCAB" "$VOCAB_SHA" base-vocab
_check_sha "$REF"   "$REF_SHA"   bee-strict-train-reference
_check_sha "$SOURCE_CSV" "$CSV_SHA" case-a-source-csv
_check_sha "$SPLIT_PROV" "$PROV_SHA" case-a-split-provenance
_check_sha "$OBJ"   "$OBJ_SHA"   objectives-config
_check_sha "$SCAFFOLDS" "$SCAFFOLD_SHA" brics-scaffold-fragments
_check_sha "$MINING_MANIFEST" "$MINING_MANIFEST_SHA" scaffold-mining-manifest
_check_sha scripts/finetune_rl.py         "$FINETUNE_SHA"  code:finetune_rl.py
_check_sha chemiker/rl/reward.py          "$REWARD_SHA"    code:reward.py
_check_sha chemiker/rl/reinforce.py       "$REINFORCE_SHA" code:reinforce.py
_check_sha chemiker/config.py             "$CONFIG_PY_SHA" code:config.py
_check_sha chemiker/rl/builders.py        "$BUILDERS_SHA"  code:builders.py
_check_sha chemiker/tokenizers/smiles.py  "$TOKENIZER_SHA" code:tokenizer
_check_sha chemiker/rl/launch_contain.py  "$CONTAIN_SHA"   code:launch_contain.py
_check_sha scripts/case_b_heldout_eval.py "$EVAL_SHA"      code:case_b_heldout_eval.py
# Pi Gate-3 item 1: MANDATORY no-scaffold Stage-2 comparator — model AND vocab pinned; fatal here.
_check_sha "$COMPARATOR"       "$COMPARATOR_SHA"       comparator:no-scaffold-model
_check_sha "$COMPARATOR_VOCAB" "$COMPARATOR_VOCAB_SHA" comparator:no-scaffold-vocab
_check_sha "$HELDOUT" "$HELDOUT_SHA" bee-scaffold-heldout
_check_sha "$CONTRAST_MODERATE" "$MODERATE_SHA" contrast:contact-moderate
_check_sha "$CONTRAST_ORAL" "$ORAL_SHA" contrast:oral-strict
_check_sha data/cache/jaqpot/2081.pkl     "$JAQPOT_2081_SHA" model:2081.pkl
_check_sha data/cache/jaqpot/2082.pkl     "$JAQPOT_2082_SHA" model:2082.pkl

mkdir -p "$RUNDIR" "$ATTEMPTS" "$QUARANTINE" "$PUBLISH_DIR"
for f in "$PUBLISH_BASE" "$PUBLISH_BASE".vocab.json "$PUBLISH_BASE".COMPLETE.json \
         "$PUBLISH_BASE".PUBLISHED.json "$PUBLISH_BASE".launch_manifest.json \
         "$PUBLISH_BASE".heldout_eval.json; do
  if [ -e "$f" ]; then echo "REFUSE: published output exists (fresh mode): $f" >&2; exit 1; fi
done

FREE_GB=$(df -BG "$RUNDIR" | awk 'NR==2{gsub(/G/,"",$4); print $4}')
[ "${FREE_GB:-0}" -lt "$MIN_FREE_GB" ] && { echo "REFUSE: free ${FREE_GB}G < ${MIN_FREE_GB}G" >&2; exit 1; }
LOAD1=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$LOAD1" -v m="$MAX_LOADAVG" 'BEGIN{exit !(l>m)}' && { echo "REFUSE: loadavg $LOAD1 > $MAX_LOADAVG" >&2; exit 1; }
read -r GMEM GUTIL GTEMP < <(nvidia-smi -i "$GPU" \
  --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits | tr ',' ' ')
[ "${GMEM:-99999}" -gt "$MAX_GPU_MEM_MIB" ] && { echo "REFUSE: GPU $GPU mem ${GMEM}MiB > ${MAX_GPU_MEM_MIB}" >&2; exit 1; }
[ "${GUTIL:-100}" -gt "$MAX_GPU_UTIL" ] && { echo "REFUSE: GPU $GPU util ${GUTIL}% > ${MAX_GPU_UTIL}%" >&2; exit 1; }
[ "${GTEMP:-999}" -gt "$MAX_GPU_TEMP" ] && { echo "REFUSE: GPU $GPU temp ${GTEMP}C > ${MAX_GPU_TEMP}C" >&2; exit 1; }

ATTEMPT=$(mktemp -d "$ATTEMPTS/attempt_XXXXXXXX")

cat > "$ATTEMPT"/launch_manifest.json <<JSON
{"case":"A","mode":"fresh","ablation_cell":"y10","ablation_seed_label":"s1","demonstration_only":true,"commit":"$COMMIT","authorized_tag":"$TAG","tag_commit":"$TAG_COMMIT",
 "gpu":$GPU,"gpu_schedule":"B=0,A=2 parallel","attempt_dir":"$ATTEMPT",
 "seed":$SEED,"steps":$STEPS,"eval_n":$EVAL_N,"batch":$BATCH,"sigma":$SIGMA,"lr":$LR,
 "checkpoint_every":$CKPT_EVERY,"max_wall":$MAX_WALL,"contain_timeout":$CONTAIN_TIMEOUT,
 "stop_criteria":{"min_validity":$MIN_VALIDITY,"min_unique":$MIN_UNIQUE,"min_coverage":$MIN_COVERAGE},
 "sha256":{"base":"$BASE_SHA","vocab":"$VOCAB_SHA","bee_reference":"$REF_SHA","source_csv":"$CSV_SHA",
   "split_provenance":"$PROV_SHA","evaluator":"$EVAL_SHA","heldout":"$HELDOUT_SHA",
   "contrast_moderate":"$MODERATE_SHA","contrast_oral":"$ORAL_SHA","scaffold":"$SCAFFOLD_SHA","mining_manifest":"$MINING_MANIFEST_SHA","objectives":"$OBJ_SHA",
   "finetune_rl":"$FINETUNE_SHA","reward":"$REWARD_SHA","reinforce":"$REINFORCE_SHA",
   "config_py":"$CONFIG_PY_SHA","builders":"$BUILDERS_SHA","tokenizer":"$TOKENIZER_SHA",
   "launch_contain":"$CONTAIN_SHA","comparator_model":"$COMPARATOR_SHA","comparator_vocab":"$COMPARATOR_VOCAB_SHA",
   "jaqpot_2081":"$JAQPOT_2081_SHA","jaqpot_2082":"$JAQPOT_2082_SHA"}}
JSON
cp "$ATTEMPT"/launch_manifest.json "$RUNDIR"/launch_manifest.json

echo "launch preflight OK (HEAD==tag $TAG $COMMIT; full pin set verified; GPU $GPU); attempt=$ATTEMPT" >&2

export CUDA_VISIBLE_DEVICES="$GPU"
"$PY" -m chemiker.rl.launch_contain \
  --attempt-dir "$ATTEMPT" --publish-base "$PUBLISH_BASE" --quarantine-root "$QUARANTINE" \
  --timeout-seconds "$CONTAIN_TIMEOUT" \
  --require-endpoint skin --require-endpoint carcinogenicity \
  --min-validity "$MIN_VALIDITY" --min-unique-frac "$MIN_UNIQUE" \
  --min-endpoint-coverage "$MIN_COVERAGE" \
  -- "$PY" scripts/finetune_rl.py \
     --base "$BASE" --vocab "$VOCAB" --objectives "$OBJ" --reference "$REF" \
     --scaffolds "$SCAFFOLDS" \
     --jaqpot-mode offline --device cuda --seed "$SEED" \
     --steps "$STEPS" --eval-samples "$EVAL_N" --batch-size "$BATCH" \
     --sigma "$SIGMA" --lr "$LR" \
     --checkpoint-every "$CKPT_EVERY" --max-wall-seconds "$MAX_WALL" \
     --output "$ATTEMPT/rl_bee_scaffoldonly_demo.pt"
RC=$?

# Case-A held-out FINAL-vs-BASE report vs the scaffold-held-out strict-contact set; moderate + oral
# cohorts are CONTRAST-ONLY (not efficacy/safety evidence). REPORTING ONLY; a failure does not un-publish.
if [ "$RC" -eq 0 ] && [ -e "$PUBLISH_BASE".PUBLISHED.json ]; then
  # same-seed comparator vs the PUBLISHED no-scaffold Case-A checkpoint (Pi Gate-3 item 1/2;
  # MANDATORY — SHA-verified in preflight) + BRICS-fragment score distributions.
  timeout "$REPORT_TIMEOUT" "$PY" scripts/case_b_heldout_eval.py \
    --final "$PUBLISH_BASE" --final-vocab "$PUBLISH_BASE".vocab.json \
    --base "$BASE" --base-vocab "$VOCAB" --device cuda \
    --heldout "$HELDOUT" --training-ref "$REF" --scaffolds "$SCAFFOLDS" \
    --comparator "$COMPARATOR" --comparator-vocab "$COMPARATOR_VOCAB" \
    --contrast "moderate=$CONTRAST_MODERATE" --contrast "oral=$CONTRAST_ORAL" \
    --out "$PUBLISH_BASE".heldout_eval.json --samples-dir "$PUBLISH_DIR"
  REPRC=$?
  if [ "$REPRC" -ne 0 ]; then
    echo "REPORT-INCOMPLETE: held-out eval rc=$REPRC (model IS published; report not persisted)" >&2
    printf '{"status":"REPORT_INCOMPLETE","report_rc":%s}\n' "$REPRC" \
      >| "$PUBLISH_BASE".heldout_eval.INCOMPLETE.json 2>/dev/null || true
    exit 70
  fi
fi
exit "$RC"
