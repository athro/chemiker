#!/usr/bin/env bash
# Gate-3 FRESH signed launcher — Case B (sunscreen UV filters), ALL-SOFT Stage-3 RAG homing.
#
# Combined Stage-1 -> multi-objective RL from the frozen PubChem Stage-1 base (blueprint
# monday_runs_v2): UV-RAG homing + soft skin/carc + soft MW/ring/radical + qed/sa, with a
# report-only largest_conjugated_system diagnostic. NO full-run is fired by committing this
# file — the overseer runs it on titan after the matching smoke is green and Pi re-gates.
#
# wispa-Pi 2026-09-05 requirements baked in (no environment overrides — the signed command is
# fixed):
#   S2-7  FULL sha256 pin set: commit + finetune_rl.py + reward.py + reinforce.py + config.py +
#         builders.py + tokenizer + objective YAML + base + vocab + UV reference + cached
#         2081/2082 pkls. Abort on ANY mismatch, BEFORE creating a file.
#   S2    containment via chemiker.rl.launch_contain: ONE attempt in a unique no-clobber attempt
#         dir, NO resume/NO retry, OOM/nonzero/timeout -> quarantine, and an INDEPENDENT validated
#         publication (model+vocab reload, finite/schema/hash checks, endpoint coverage, COMPLETE
#         marker written LAST). Injected-failure tests: tests/test_case_b_containment.py.
#   R5    every ACTIVE objective asserts abstain_on_fail:false in the YAML (fail closed).
#   ONE physical GPU (finetune_rl has no 2-GPU path); GPU 0 predeclared.
set -Eeuo pipefail
set -o noclobber

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_case_b_uv_soft.yaml
REF=/data/chemiker/data/RAG/uv/uv_high.smi          # overseer stages this (SHA-pinned below)
RUNDIR=/data/chemiker/data/case_b_uv
ATTEMPTS=$RUNDIR/attempts
QUARANTINE=$RUNDIR/quarantine
PUBLISH_DIR=$REPO/checkpoints/case_b_uv
PUBLISH_BASE=$PUBLISH_DIR/rl_uv_nontoxic.pt

# --- PREDECLARED runtime params (signed; no env overrides) ---
GPU=0
SEED=20260905
STEPS=150
EVAL_N=300
BATCH=32                 # 64 OOMs a 24GB 3090 (99M + seq192 + REINFORCE); 32 fits (verified titan)
SIGMA=80
LR=0.0001
CKPT_EVERY=25
MAX_WALL=14400            # 4 h clean wall cap inside finetune (INCOMPLETE past it -> quarantine)
CONTAIN_TIMEOUT=16200     # +30 min hard backstop kill in the container

# --- PREDECLARED endpoint stop criteria (publication gate). Runtime collapse/regression/abstain-
#     spike triggers additionally armed via finetune's DEFAULT_STOP_CRITERIA. ---
MIN_VALIDITY=0.70         # final valid-SMILES fraction floor
MIN_UNIQUE=0.20           # final unique-fraction floor (fires if eval carries uniqueness)
MIN_COVERAGE=0.50         # each of skin(2082)/carc(2081) must fire on >=50% (abstain <=50%)

# --- resource gates ---
MAX_LOADAVG=24; MAX_GPU_TEMP=80; MAX_GPU_MEM_MIB=1000; MAX_GPU_UTIL=20; MIN_FREE_GB=50

# --- Trusted sha256 (abort on mismatch). titan-verified data/model hashes reuse the
#     Stage-2 launcher's independently-verified values (same frozen base + cached pkls). ---
BASE_SHA=c961964e490c06b52b431d668921677d3bd88185e4769addbcef36b7d8888902
VOCAB_SHA=46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96
REF_SHA=e813670b1e1ffe1228e926700f887d150c5def614043a4e4a660ecb22e3be591
OBJ_SHA=052c57c4dd3cd6f123310419a04853693a32941e4242e089e95a95becd401f41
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

# 1. clean tracked tree + record commit.
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "REFUSE: tracked tree is dirty — commit/stash before a signed launch." >&2; exit 1
fi
COMMIT=$(git rev-parse HEAD)

# 2. verify the FULL pin set (S2-7): data + code + tokenizer + config + models + reference.
_check_sha "$BASE"  "$BASE_SHA"  base-checkpoint
_check_sha "$VOCAB" "$VOCAB_SHA" base-vocab
_check_sha "$REF"   "$REF_SHA"   uv-reference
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

# 3. no-clobber on the PUBLISHED target set (a prior published run must not be overwritten).
mkdir -p "$RUNDIR" "$ATTEMPTS" "$QUARANTINE" "$PUBLISH_DIR"
for f in "$PUBLISH_BASE" "$PUBLISH_BASE".vocab.json "$PUBLISH_BASE".COMPLETE.json \
         "$PUBLISH_BASE".PUBLISHED.json; do
  if [ -e "$f" ]; then echo "REFUSE: published output exists (fresh mode): $f" >&2; exit 1; fi
done

# 4. resource gates.
FREE_GB=$(df -BG "$RUNDIR" | awk 'NR==2{gsub(/G/,"",$4); print $4}')
[ "${FREE_GB:-0}" -lt "$MIN_FREE_GB" ] && { echo "REFUSE: free ${FREE_GB}G < ${MIN_FREE_GB}G" >&2; exit 1; }
LOAD1=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$LOAD1" -v m="$MAX_LOADAVG" 'BEGIN{exit !(l>m)}' && { echo "REFUSE: loadavg $LOAD1 > $MAX_LOADAVG" >&2; exit 1; }
read -r GMEM GUTIL GTEMP < <(nvidia-smi -i "$GPU" \
  --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits | tr ',' ' ')
[ "${GMEM:-99999}" -gt "$MAX_GPU_MEM_MIB" ] && { echo "REFUSE: GPU $GPU mem ${GMEM}MiB > ${MAX_GPU_MEM_MIB}" >&2; exit 1; }
[ "${GUTIL:-100}" -gt "$MAX_GPU_UTIL" ] && { echo "REFUSE: GPU $GPU util ${GUTIL}% > ${MAX_GPU_UTIL}%" >&2; exit 1; }
[ "${GTEMP:-999}" -gt "$MAX_GPU_TEMP" ] && { echo "REFUSE: GPU $GPU temp ${GTEMP}C > ${MAX_GPU_TEMP}C" >&2; exit 1; }

# 5. fresh unique no-clobber attempt dir (containment isolates the whole run here).
ATTEMPT=$(mktemp -d "$ATTEMPTS/attempt_XXXXXXXX")

# 6. run manifest (provenance) — all hashes + commit + predeclared params.
cat > "$RUNDIR"/launch_manifest.json <<JSON
{"case":"B","mode":"fresh","commit":"$COMMIT","gpu":$GPU,"attempt_dir":"$ATTEMPT",
 "seed":$SEED,"steps":$STEPS,"eval_n":$EVAL_N,"batch":$BATCH,"sigma":$SIGMA,"lr":$LR,
 "checkpoint_every":$CKPT_EVERY,"max_wall":$MAX_WALL,"contain_timeout":$CONTAIN_TIMEOUT,
 "stop_criteria":{"min_validity":$MIN_VALIDITY,"min_unique":$MIN_UNIQUE,"min_coverage":$MIN_COVERAGE},
 "free_gb":$FREE_GB,"loadavg":"$LOAD1","gpu_mem_mib":$GMEM,"gpu_util":$GUTIL,"gpu_temp":$GTEMP,
 "sha256":{"base":"$BASE_SHA","vocab":"$VOCAB_SHA","uv_reference":"$REF_SHA","objectives":"$OBJ_SHA",
   "finetune_rl":"$FINETUNE_SHA","reward":"$REWARD_SHA","reinforce":"$REINFORCE_SHA",
   "config_py":"$CONFIG_PY_SHA","builders":"$BUILDERS_SHA","tokenizer":"$TOKENIZER_SHA",
   "launch_contain":"$CONTAIN_SHA","jaqpot_2081":"$JAQPOT_2081_SHA","jaqpot_2082":"$JAQPOT_2082_SHA"}}
JSON

echo "launch preflight OK (clean tree @ $COMMIT; full pin set verified; free ${FREE_GB}G; GPU $GPU mem ${GMEM} util ${GUTIL}% ${GTEMP}C); attempt=$ATTEMPT" >&2

# 7. hand off to the CONTAINED runner (single GPU; NO resume/retry). Publish only on validated
#    exit-0; OOM/nonzero/timeout/invalid-final -> quarantine. Endpoint stop criteria predeclared.
export CUDA_VISIBLE_DEVICES="$GPU"
exec "$PY" -m chemiker.rl.launch_contain \
  --attempt-dir "$ATTEMPT" --publish-base "$PUBLISH_BASE" --quarantine-root "$QUARANTINE" \
  --timeout-seconds "$CONTAIN_TIMEOUT" \
  --require-endpoint skin --require-endpoint carcinogenicity \
  --require-report-only largest_conjugated_system \
  --min-validity "$MIN_VALIDITY" --min-unique-frac "$MIN_UNIQUE" \
  --min-endpoint-coverage "$MIN_COVERAGE" \
  -- "$PY" scripts/finetune_rl.py \
     --base "$BASE" --vocab "$VOCAB" --objectives "$OBJ" --reference "$REF" \
     --jaqpot-mode offline --device cuda --seed "$SEED" \
     --steps "$STEPS" --eval-samples "$EVAL_N" --batch-size "$BATCH" \
     --sigma "$SIGMA" --lr "$LR" \
     --checkpoint-every "$CKPT_EVERY" --max-wall-seconds "$MAX_WALL" \
     --output "$ATTEMPT/rl_uv_nontoxic.pt"
