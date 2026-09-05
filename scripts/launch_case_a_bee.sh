#!/usr/bin/env bash
# Gate-3 FRESH signed launcher — Case A (bee-safe agrochemicals), ALL-SOFT Stage-3 RAG homing.
#
# ⚠ SAFETY-HOMING DEMONSTRATION ONLY — no bee-safety/efficacy claim (blueprint §8.4b, Pi ruling 4;
# efficacy/bee-LD50 heads are DESIGN-HELD Phase-1c). Structurally identical to launch_case_b_uv.sh
# (same containment + full SHA-pin + one-GPU discipline), homing on the route-stratified bee-safe
# cohort instead of UV filters. Committing this does NOT fire a run; the overseer runs it on titan
# after the matching smoke is green and Pi re-gates. Reference contact_safe.smi is built by
# scripts/build_case_a_cohort.py (drops salts/inorganics/<3C; the raw ApisTox "safe" set is dirty).
set -Eeuo pipefail
set -o noclobber

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_case_a_bee_soft.yaml
REF=/data/chemiker/data/RAG/apistox/contact_safe.smi     # overseer stages this (SHA-pinned below)
RUNDIR=/data/chemiker/data/case_a_bee
ATTEMPTS=$RUNDIR/attempts
QUARANTINE=$RUNDIR/quarantine
PUBLISH_DIR=$REPO/checkpoints/case_a_bee
PUBLISH_BASE=$PUBLISH_DIR/rl_bee_safe_demo.pt

# --- PREDECLARED runtime params (signed; no env overrides) ---
GPU=0
SEED=20260905
STEPS=150
EVAL_N=300
BATCH=32                 # 64 OOMs a 24GB 3090 (99M + seq192 + REINFORCE); 32 fits (verified titan)
SIGMA=80
LR=0.0001
CKPT_EVERY=25
MAX_WALL=14400
CONTAIN_TIMEOUT=16200

# --- PREDECLARED endpoint stop criteria (publication gate) ---
MIN_VALIDITY=0.70
MIN_UNIQUE=0.20
MIN_COVERAGE=0.50

# --- resource gates ---
MAX_LOADAVG=24; MAX_GPU_TEMP=80; MAX_GPU_MEM_MIB=1000; MAX_GPU_UTIL=20; MIN_FREE_GB=50

# --- Trusted sha256 (abort on mismatch). base/vocab/pkls reuse the Stage-2 titan-verified values. ---
BASE_SHA=c961964e490c06b52b431d668921677d3bd88185e4769addbcef36b7d8888902
VOCAB_SHA=46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96
REF_SHA=e55ce416e418485295b61a7146a0ba035fceb8790f4a1ea27fca1826b98056cf
OBJ_SHA=6e0bc53d75cf1d3ddfea92247bd094c973cb45c84bd892f53bafdc61756e0d9b
FINETUNE_SHA=ba5a7ef73bcf1b81ef92d2e47f3ff140dba6f3339f1562dc2e8e6852e1e9f652
REWARD_SHA=54e2c1ac1d1d8a1dcf002aec78ee9e2cf16f74265d3bda03d0318192105200d1
REINFORCE_SHA=02b386ebf718d64d042c33aae48a06e4b22c27c17f152dbe01032d8cd18f8f19
CONFIG_PY_SHA=249d25c9347b08c923567a7ab306cf30277985608f7c1dc54378c258ba70f571
BUILDERS_SHA=afc389220925ad9ddf7db08e533480157ffaaa72aae060aa02d4be3038ddd62d
TOKENIZER_SHA=1d4f8689e20c7edef28c01cf516dd6ad61cc5f1ecb5c84d27e2551517e1884a2
CONTAIN_SHA=cdab9c33232dca01c09c1db7fbaf44e7c9bf33acc95e7c0d849ed526ef213709
JAQPOT_2081_SHA=060fc935fb44b408615ae82549a1348fbb59ee0531f680926fa2a810b85236dd
JAQPOT_2082_SHA=5b5e3c746a1b500cbad6e437d1b3080413ed7030e6d0468f57b73dbb04226629

cd "$REPO"

_check_sha () {  # <path> <expected> <label>
  local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  if [ "$got" != "$2" ]; then echo "REFUSE: $3 sha256 $got != expected $2" >&2; exit 1; fi
  echo "verified $3 $got" >&2
}

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "REFUSE: tracked tree is dirty — commit/stash before a signed launch." >&2; exit 1
fi
COMMIT=$(git rev-parse HEAD)

_check_sha "$BASE"  "$BASE_SHA"  base-checkpoint
_check_sha "$VOCAB" "$VOCAB_SHA" base-vocab
_check_sha "$REF"   "$REF_SHA"   bee-reference
_check_sha "$OBJ"   "$OBJ_SHA"   objectives-config
_check_sha scripts/finetune_rl.py         "$FINETUNE_SHA"  code:finetune_rl.py
_check_sha chemiker/rl/reward.py          "$REWARD_SHA"    code:reward.py
_check_sha chemiker/rl/reinforce.py       "$REINFORCE_SHA" code:reinforce.py
_check_sha chemiker/config.py             "$CONFIG_PY_SHA" code:config.py
_check_sha chemiker/rl/builders.py        "$BUILDERS_SHA"  code:builders.py
_check_sha chemiker/tokenizers/smiles.py  "$TOKENIZER_SHA" code:tokenizer
_check_sha chemiker/rl/launch_contain.py  "$CONTAIN_SHA"   code:launch_contain.py
_check_sha data/cache/jaqpot/2081.pkl     "$JAQPOT_2081_SHA" model:2081.pkl
_check_sha data/cache/jaqpot/2082.pkl     "$JAQPOT_2082_SHA" model:2082.pkl

mkdir -p "$RUNDIR" "$ATTEMPTS" "$QUARANTINE" "$PUBLISH_DIR"
for f in "$PUBLISH_BASE" "$PUBLISH_BASE".vocab.json "$PUBLISH_BASE".COMPLETE.json \
         "$PUBLISH_BASE".PUBLISHED.json; do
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

cat > "$RUNDIR"/launch_manifest.json <<JSON
{"case":"A","mode":"fresh","demonstration_only":true,"commit":"$COMMIT","gpu":$GPU,"attempt_dir":"$ATTEMPT",
 "seed":$SEED,"steps":$STEPS,"eval_n":$EVAL_N,"batch":$BATCH,"sigma":$SIGMA,"lr":$LR,
 "checkpoint_every":$CKPT_EVERY,"max_wall":$MAX_WALL,"contain_timeout":$CONTAIN_TIMEOUT,
 "stop_criteria":{"min_validity":$MIN_VALIDITY,"min_unique":$MIN_UNIQUE,"min_coverage":$MIN_COVERAGE},
 "free_gb":$FREE_GB,"loadavg":"$LOAD1","gpu_mem_mib":$GMEM,"gpu_util":$GUTIL,"gpu_temp":$GTEMP,
 "sha256":{"base":"$BASE_SHA","vocab":"$VOCAB_SHA","bee_reference":"$REF_SHA","objectives":"$OBJ_SHA",
   "finetune_rl":"$FINETUNE_SHA","reward":"$REWARD_SHA","reinforce":"$REINFORCE_SHA",
   "config_py":"$CONFIG_PY_SHA","builders":"$BUILDERS_SHA","tokenizer":"$TOKENIZER_SHA",
   "launch_contain":"$CONTAIN_SHA","jaqpot_2081":"$JAQPOT_2081_SHA","jaqpot_2082":"$JAQPOT_2082_SHA"}}
JSON

echo "launch preflight OK (clean tree @ $COMMIT; full pin set verified; free ${FREE_GB}G; GPU $GPU); attempt=$ATTEMPT" >&2

export CUDA_VISIBLE_DEVICES="$GPU"
exec "$PY" -m chemiker.rl.launch_contain \
  --attempt-dir "$ATTEMPT" --publish-base "$PUBLISH_BASE" --quarantine-root "$QUARANTINE" \
  --timeout-seconds "$CONTAIN_TIMEOUT" \
  --require-endpoint skin --require-endpoint carcinogenicity \
  --min-validity "$MIN_VALIDITY" --min-unique-frac "$MIN_UNIQUE" \
  --min-endpoint-coverage "$MIN_COVERAGE" \
  -- "$PY" scripts/finetune_rl.py \
     --base "$BASE" --vocab "$VOCAB" --objectives "$OBJ" --reference "$REF" \
     --jaqpot-mode offline --device cuda --seed "$SEED" \
     --steps "$STEPS" --eval-samples "$EVAL_N" --batch-size "$BATCH" \
     --sigma "$SIGMA" --lr "$LR" \
     --checkpoint-every "$CKPT_EVERY" --max-wall-seconds "$MAX_WALL" \
     --output "$ATTEMPT/rl_bee_safe_demo.pt"
