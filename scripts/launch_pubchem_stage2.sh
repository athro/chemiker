#!/usr/bin/env bash
# Gate-3 FRESH launcher — PubChem Stage-2 INTERIM skin/carc QSAR safety finetune (all-soft).
#
# Signed production launch. NO environment overrides (GPU/threshold/cadence/wall are HARDCODED so
# the signed command is fixed — Pi blocker D). Fail-fasts BEFORE creating any file:
#   1. pins interpreter + repo cwd; requires a CLEAN tracked tree; records the commit,
#   2. VERIFIES sha256 of the DATA (base ckpt, base vocab, objectives config), the CODE
#      (finetune_rl.py, reward.py, reinforce.py) AND the MODELS (cached Jaqpot 2081/2082 pkls —
#      those bytes define the objective) — abort on any mismatch,
#   3. no-clobber on EVERY output incl .ckpt.pt/.lock/.COMPLETE/log (never truncates; noclobber),
#   4. free-space + target-GPU free-memory/utilisation + load + GPU-temp gates,
# writes a run manifest (all hashes + commit) THEN execs finetune_rl. For RESUME use the SEPARATE
# scripts/resume_pubchem_stage2.sh (this fresh launcher refuses any pre-existing .ckpt.pt).
set -Eeuo pipefail
set -o noclobber

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
RUNDIR=/data/chemiker/data/pubchem_stage2
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_pubchem_safe_stage2_soft.yaml
OUT=$RUNDIR/pubchem_stage2_skincarc_interim.pt     # honest interim name (Pi Gate-1)
LOG=$RUNDIR/pubchem_stage2_skincarc_interim.train.log

# HARDCODED runtime params (no env overrides — signed).
GPU=0
MAX_LOADAVG=24
MAX_GPU_TEMP=80
MAX_GPU_MEM_MIB=1000        # target GPU must be essentially free
MAX_GPU_UTIL=20
MIN_FREE_GB=50
CKPT_EVERY=25
MAX_WALL=14400

# Trusted hashes (VERIFIED; abort on mismatch).
BASE_SHA=c961964e490c06b52b431d668921677d3bd88185e4769addbcef36b7d8888902
VOCAB_SHA=46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96
OBJ_SHA=fd75d2ad890220053cd76c3f98a405f75b06d67ddd7269de60c1cf97a28f89ae
FINETUNE_SHA=ba5a7ef73bcf1b81ef92d2e47f3ff140dba6f3339f1562dc2e8e6852e1e9f652
REWARD_SHA=b8b123eaf05fabc132d94f8212e7cf8e9cb9732d1699954937050a9ce22dd838
REINFORCE_SHA=02b386ebf718d64d042c33aae48a06e4b22c27c17f152dbe01032d8cd18f8f19
JAQPOT_2081_SHA=060fc935fb44b408615ae82549a1348fbb59ee0531f680926fa2a810b85236dd
JAQPOT_2082_SHA=5b5e3c746a1b500cbad6e437d1b3080413ed7030e6d0468f57b73dbb04226629

cd "$REPO"

_check_sha () {  # <path> <expected> <label>
  local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  if [ "$got" != "$2" ]; then echo "REFUSE: $3 sha256 $got != expected $2" >&2; exit 1; fi
  echo "verified $3 $got" >&2
}

# 1. clean tracked tree + record commit (provenance).
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "REFUSE: tracked tree is dirty — commit/stash before a signed launch." >&2; exit 1
fi
COMMIT=$(git rev-parse HEAD)

# 2. verify data + code + model hashes.
_check_sha "$BASE"  "$BASE_SHA"  base-checkpoint
_check_sha "$VOCAB" "$VOCAB_SHA" base-vocab
_check_sha "$OBJ"   "$OBJ_SHA"   objectives-config
_check_sha scripts/finetune_rl.py     "$FINETUNE_SHA"  code:finetune_rl.py
_check_sha chemiker/rl/reward.py      "$REWARD_SHA"    code:reward.py
_check_sha chemiker/rl/reinforce.py   "$REINFORCE_SHA" code:reinforce.py
_check_sha data/cache/jaqpot/2081.pkl "$JAQPOT_2081_SHA" model:2081.pkl
_check_sha data/cache/jaqpot/2082.pkl "$JAQPOT_2082_SHA" model:2082.pkl

# 3. no-clobber (fresh mode refuses ANY pre-existing output incl .ckpt.pt/.lock/.COMPLETE).
mkdir -p "$RUNDIR"
for f in "$OUT" "$OUT".vocab.json "$OUT".ckpt.pt "$OUT".ckpt.pt.prev "$OUT".lock \
         "$OUT".COMPLETE.json "$OUT".INCOMPLETE.json "$OUT".presentations.jsonl \
         "$OUT".endpoint_history.json "$LOG"; do
  if [ -e "$f" ]; then echo "REFUSE: output exists (fresh mode; use resume launcher): $f" >&2; exit 1; fi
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

# 5. run manifest (provenance) then hand off.
cat > "$RUNDIR"/launch_manifest.json <<JSON
{"mode":"fresh","commit":"$COMMIT","gpu":$GPU,"free_gb":$FREE_GB,"loadavg":"$LOAD1",
 "gpu_mem_mib":$GMEM,"gpu_util":$GUTIL,"gpu_temp":$GTEMP,
 "base_sha256":"$BASE_SHA","vocab_sha256":"$VOCAB_SHA","objectives_sha256":"$OBJ_SHA",
 "finetune_sha256":"$FINETUNE_SHA","reward_sha256":"$REWARD_SHA","reinforce_sha256":"$REINFORCE_SHA",
 "jaqpot_2081_sha256":"$JAQPOT_2081_SHA","jaqpot_2082_sha256":"$JAQPOT_2082_SHA"}
JSON

echo "launch preflight OK (clean tree @ $COMMIT; hashes verified; free ${FREE_GB}G; GPU $GPU mem ${GMEM} util ${GUTIL}% ${GTEMP}C); starting…" >&2
exec env CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/finetune_rl.py \
  --base "$BASE" --vocab "$VOCAB" --objectives "$OBJ" \
  --jaqpot-mode offline --device cuda --eval-samples 300 \
  --checkpoint-every "$CKPT_EVERY" --max-wall-seconds "$MAX_WALL" \
  --output "$OUT" \
  > "$LOG" 2>&1
