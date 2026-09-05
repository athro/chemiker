#!/usr/bin/env bash
# Gate-3 no-clobber launcher — PubChem Stage-2 SAFETY finetune (all-soft, Phase-1a compliant).
#
# finetune_rl.py has no in-process preflight (unlike the streaming trainer), so ALL launch guards
# live here and run BEFORE any file is created:
#   1. pins the chemiker interpreter + repo cwd,
#   2. VERIFIES the frozen inputs by sha256 (base checkpoint, base vocab, objectives config) —
#      abort on any mismatch,
#   3. refuses if ANY output (incl the train log) already exists (never truncates; set -o noclobber),
#   4. refuses on a busy host (loadavg) or an already-hot target GPU,
# THEN execs finetune_rl with the ALL-SOFT config and the EXPLICIT --vocab (the .best.vocab.json
# default does not exist -> a silent 52-token fallback -> shape error).
#
# Overnight/detached use:  cd /home/karwath/dev_new/chemiker && nohup setsid bash scripts/launch_pubchem_stage2.sh &
set -Eeuo pipefail
set -o noclobber

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
S1=/data/chemiker/data/pubchem_stage1
RUNDIR=/data/chemiker/data/pubchem_stage2
BASE=$S1/pubchem_ar_stage1.best.pt
VOCAB=$S1/pubchem_ar_stage1.vocab.json
OBJ=config/objectives_pubchem_safe_stage2_soft.yaml
# Honest labelling (Pi Gate-1): this is an INTERIM skin/carcinogenicity QSAR safety stage, NOT
# the completed Case-A/Case-B v0.3 safety stage — the checkpoint name must not over-claim "safe".
OUT=$RUNDIR/pubchem_stage2_skincarc_interim.pt
LOG=$RUNDIR/pubchem_stage2_skincarc_interim.train.log

GPU=${GPU:-0}                       # RL trainer is single-GPU (agent + frozen prior)
MAX_LOADAVG=${MAX_LOADAVG:-24}
MAX_GPU_TEMP=${MAX_GPU_TEMP:-80}
CKPT_EVERY=${CKPT_EVERY:-25}        # RL checkpoint cadence (steps) — resumable
MAX_WALL=${MAX_WALL:-14400}         # wall-clock safety cap (s): checkpoint + stop, then --resume

# Trusted input hashes (VERIFIED here; abort on mismatch).
BASE_SHA=c961964e490c06b52b431d668921677d3bd88185e4769addbcef36b7d8888902
VOCAB_SHA=46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96
OBJ_SHA=fd75d2ad890220053cd76c3f98a405f75b06d67ddd7269de60c1cf97a28f89ae

cd "$REPO"

# 1. verify the frozen inputs by sha256.
_check_sha () {  # <path> <expected> <label>
  local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  if [ "$got" != "$2" ]; then echo "REFUSE: $3 sha256 $got != expected $2" >&2; exit 1; fi
  echo "verified $3 sha256 $got" >&2
}
_check_sha "$BASE"  "$BASE_SHA"  "base-checkpoint"
_check_sha "$VOCAB" "$VOCAB_SHA" "base-vocab"
_check_sha "$OBJ"   "$OBJ_SHA"   "objectives-config"

# 2. no-clobber: refuse if ANY output already exists; NEVER truncate. (Scope guard: only
#    pubchem_stage2/ is ever written — never stage1/, zinc/, diffusion/, or any rl_*.)
mkdir -p "$RUNDIR"
for f in "$OUT" "$OUT".vocab.json "$OUT".ckpt.pt "$OUT".lock "$LOG"; do
  if [ -e "$f" ]; then echo "REFUSE: output already exists (won't clobber): $f" >&2; exit 1; fi
done

# 3. load gate.
LOAD1=$(cut -d' ' -f1 /proc/loadavg)
if awk -v l="$LOAD1" -v m="$MAX_LOADAVG" 'BEGIN{exit !(l>m)}'; then
  echo "REFUSE: loadavg $LOAD1 > MAX_LOADAVG $MAX_LOADAVG" >&2; exit 1
fi

# 4. GPU temperature gate (target GPU only).
T=$(nvidia-smi -i "$GPU" --query-gpu=temperature.gpu --format=csv,noheader,nounits)
if [ "${T:-0}" -gt "$MAX_GPU_TEMP" ]; then
  echo "REFUSE: target GPU $GPU at ${T}C > ${MAX_GPU_TEMP}C" >&2; exit 1
fi

echo "launch preflight OK (inputs verified, outputs clear, load=$LOAD1, GPU $GPU ${T}C); starting…" >&2

# 5. hand off — ALL-SOFT config + EXPLICIT vocab. Reward hyperparams (sigma 80 / steps 150 /
#    batch 64 / lr 1e-4) come from the config. AMP is not used by the RL trainer.
exec env CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/finetune_rl.py \
  --base "$BASE" \
  --vocab "$VOCAB" \
  --objectives "$OBJ" \
  --jaqpot-mode offline \
  --device cuda \
  --eval-samples 300 \
  --checkpoint-every "$CKPT_EVERY" \
  --max-wall-seconds "$MAX_WALL" \
  --output "$OUT" \
  > "$LOG" 2>&1
