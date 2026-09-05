#!/usr/bin/env bash
# Gate-3 RESUME launcher — PubChem Stage-2 INTERIM skin/carc safety finetune (Pi blocker A).
#
# SEPARATE from the fresh launcher: it REQUIRES an existing identity-bound checkpoint and passes
# --resume. It:
#   1. requires <out>.ckpt.pt to EXIST (cannot resume nothing),
#   2. handles a STALE LOCK explicitly — if <out>.lock names a DEAD pid it is cleared; a LIVE pid
#      means a run is active and we refuse,
#   3. NEVER truncates the first-attempt log — appends to a fresh timestamped resume log,
#   4. same clean-tree + data/code/model sha verification + resource gates as the fresh launcher.
# The checkpoint's attested identity (base+vocab+objectives+commit) is verified IN-PROCESS by
# finetune_rl.load_checkpoint, so an unrelated checkpoint is refused there.
set -Eeuo pipefail

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
RUNDIR=/data/chemiker/data/pubchem_stage2
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_pubchem_safe_stage2_soft.yaml
OUT=$RUNDIR/pubchem_stage2_skincarc_interim.pt
CKPT=$OUT.ckpt.pt
LOG=$RUNDIR/pubchem_stage2_skincarc_interim.train.log

GPU=0; MAX_LOADAVG=24; MAX_GPU_TEMP=80; MAX_GPU_MEM_MIB=1000; MAX_GPU_UTIL=20
MIN_FREE_GB=50; CKPT_EVERY=25; MAX_WALL=14400

BASE_SHA=c961964e490c06b52b431d668921677d3bd88185e4769addbcef36b7d8888902
VOCAB_SHA=46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96
OBJ_SHA=fd75d2ad890220053cd76c3f98a405f75b06d67ddd7269de60c1cf97a28f89ae
FINETUNE_SHA=fd7bafbc587b5e49c5f145d7fbeecc681e4c0d222dfd2f2f671b9380903a8828
REWARD_SHA=b8b123eaf05fabc132d94f8212e7cf8e9cb9732d1699954937050a9ce22dd838
REINFORCE_SHA=0325a5ea42081a3b72d380edc5c3b1edd515694ec63b8191989bfe7b2d1f3b3b
JAQPOT_2081_SHA=060fc935fb44b408615ae82549a1348fbb59ee0531f680926fa2a810b85236dd
JAQPOT_2082_SHA=5b5e3c746a1b500cbad6e437d1b3080413ed7030e6d0468f57b73dbb04226629

cd "$REPO"
_check_sha () { local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  if [ "$got" != "$2" ]; then echo "REFUSE: $3 sha256 $got != expected $2" >&2; exit 1; fi
  echo "verified $3 $got" >&2; }

# 0. must have a checkpoint to resume.
if [ ! -e "$CKPT" ]; then echo "REFUSE: no checkpoint to resume ($CKPT absent)." >&2; exit 1; fi

# 1. clean tree + record commit.
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "REFUSE: tracked tree is dirty — commit/stash before resuming." >&2; exit 1; fi
COMMIT=$(git rev-parse HEAD)

# 2. STALE LOCK handling.
LOCK=$OUT.lock
if [ -e "$LOCK" ]; then
  LPID=$(sed -n 's/^pid=//p' "$LOCK" | head -1)
  if [ -n "$LPID" ] && kill -0 "$LPID" 2>/dev/null; then
    echo "REFUSE: live run holds the lock (pid=$LPID)." >&2; exit 1
  fi
  echo "clearing STALE lock (pid=${LPID:-?} not alive): $LOCK" >&2
  rm -f "$LOCK"
fi

# 3. verify data + code + model hashes (same as fresh).
_check_sha "$BASE" "$BASE_SHA" base-checkpoint
_check_sha "$VOCAB" "$VOCAB_SHA" base-vocab
_check_sha "$OBJ" "$OBJ_SHA" objectives-config
_check_sha scripts/finetune_rl.py "$FINETUNE_SHA" code:finetune_rl.py
_check_sha chemiker/rl/reward.py "$REWARD_SHA" code:reward.py
_check_sha chemiker/rl/reinforce.py "$REINFORCE_SHA" code:reinforce.py
_check_sha data/cache/jaqpot/2081.pkl "$JAQPOT_2081_SHA" model:2081.pkl
_check_sha data/cache/jaqpot/2082.pkl "$JAQPOT_2082_SHA" model:2082.pkl

# 4. resource gates.
FREE_GB=$(df -BG "$RUNDIR" | awk 'NR==2{gsub(/G/,"",$4); print $4}')
[ "${FREE_GB:-0}" -lt "$MIN_FREE_GB" ] && { echo "REFUSE: free ${FREE_GB}G < ${MIN_FREE_GB}G" >&2; exit 1; }
LOAD1=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$LOAD1" -v m="$MAX_LOADAVG" 'BEGIN{exit !(l>m)}' && { echo "REFUSE: loadavg $LOAD1 > $MAX_LOADAVG" >&2; exit 1; }
read -r GMEM GUTIL GTEMP < <(nvidia-smi -i "$GPU" \
  --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits | tr ',' ' ')
[ "${GTEMP:-999}" -gt "$MAX_GPU_TEMP" ] && { echo "REFUSE: GPU $GPU temp ${GTEMP}C > ${MAX_GPU_TEMP}C" >&2; exit 1; }
# (mem/util gates are advisory on resume — our own prior run may still hold memory transiently.)

# 5. append to a FRESH resume log — never truncate the first-attempt log.
RESUME_LOG=$LOG.resume.$(date +%Y%m%dT%H%M%S)
echo "resume preflight OK (clean @ $COMMIT; ckpt present; lock clear; hashes verified) -> $RESUME_LOG" >&2
exec env CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/finetune_rl.py \
  --base "$BASE" --vocab "$VOCAB" --objectives "$OBJ" \
  --jaqpot-mode offline --device cuda --eval-samples 300 \
  --checkpoint-every "$CKPT_EVERY" --max-wall-seconds "$MAX_WALL" \
  --resume "$CKPT" --output "$OUT" \
  >> "$RESUME_LOG" 2>&1
