#!/usr/bin/env bash
# Gate-3 no-clobber launcher — PubChem Stage-1 pretraining run (blocker #3).
#
# This is the EXACT launch shell. It fail-fasts BEFORE creating any file:
#   1. pins the chemiker interpreter + repo cwd (no ambient python / cwd surprises),
#   2. refuses if ANY output — INCLUDING the train log — already exists (never truncates;
#      `set -o noclobber` makes the final `>` refuse to clobber as belt-and-suspenders),
#   3. refuses on a busy host (1-min loadavg) or already-hot target GPUs,
# THEN hands off to the Python in-process guards (atomic O_EXCL lock, corpus/index/vocab/
# script SHA verification, index freshness, --assert-params, --min-free-gb, --max-loadavg).
#
# Overnight/detached use:  nohup setsid bash scripts/launch_pubchem_stage1.sh &
set -Eeuo pipefail
set -o noclobber

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
RUNDIR=/data/chemiker/data/pubchem_stage1
CORPUS=/data/chemiker/data/pubchem/pubchem_2026-05-18.smi
VOCAB=$RUNDIR/stage1_smiles_vocab.json
OUT=$RUNDIR/pubchem_ar_stage1.pt
LOG=$RUNDIR/pubchem_ar_stage1.train.log

GPUS=${GPUS:-0,1,2}
MAX_LOADAVG=${MAX_LOADAVG:-24}      # 36-core host; refuse if 1-min load already this high
MAX_GPU_TEMP=${MAX_GPU_TEMP:-80}    # deg C; refuse if any target GPU is already hot
MIN_FREE_GB=${MIN_FREE_GB:-50}

# Trusted content hashes (VERIFIED in-process too; abort on any mismatch).
CORPUS_SHA=02c307bfa932e7d03ef4762620c32cd7fc3ed81086cf94adc26ec77a6679684e
INDEX_SHA=c1e19f2e182f9f38eb9c6e961220c9429509ddb2e0c248485a625f98a94ac143
VOCAB_SHA=46d7ab6044a5ef2ad5f467fafbac0dbf96ae88577cec2da24829ee54e6858b96
SCRIPT_SHA=a406bde7be5f64f447655cf48014ce8c0b0f7aac7414381d44a6de2b7e0bcd47

cd "$REPO"

# 1. no-clobber preflight — refuse if ANY output already exists; NEVER truncate.
for f in "$OUT" "$OUT".best.pt "$OUT".bundle.pt "$OUT".vocab.json "$OUT".lock \
         "$RUNDIR"/pubchem_ar_stage1.sampled.pkl \
         "$RUNDIR"/pubchem_ar_stage1.samples.txt "$LOG"; do
  if [ -e "$f" ]; then echo "REFUSE: output already exists (won't clobber): $f" >&2; exit 1; fi
done

# 2. load-average gate (fail-fast, not just a snapshot).
LOAD1=$(cut -d' ' -f1 /proc/loadavg)
if awk -v l="$LOAD1" -v m="$MAX_LOADAVG" 'BEGIN{exit !(l>m)}'; then
  echo "REFUSE: loadavg $LOAD1 > MAX_LOADAVG $MAX_LOADAVG" >&2; exit 1
fi

# 3. GPU temperature gate on the TARGET GPUs only.
while IFS= read -r t; do
  [ -z "$t" ] && continue
  if [ "$t" -gt "$MAX_GPU_TEMP" ]; then
    echo "REFUSE: a target GPU is at ${t}C > ${MAX_GPU_TEMP}C" >&2; exit 1
  fi
done < <(nvidia-smi -i "$GPUS" --query-gpu=temperature.gpu --format=csv,noheader,nounits)

echo "launch preflight OK (load=$LOAD1 <= $MAX_LOADAVG; target GPUs $GPUS <= ${MAX_GPU_TEMP}C);" \
     "handing off to the Python in-process lock + SHA/index/param guards…" >&2

# 4. hand off — exec so the PID the automation tracks IS the trainer. `> "$LOG"` cannot
#    clobber (noclobber + the check above). AMP-OOM = STOP (no silent fp32 fallback).
exec env CUDA_VISIBLE_DEVICES="$GPUS" "$PY" scripts/train_pubchem_streaming.py \
  --file "$CORPUS" \
  --vocab "$VOCAB" \
  --output "$OUT" \
  --device cuda --data-parallel --require-cuda-devices 3 --batch-size 384 --amp \
  --hidden-dim 768 --num-layers 14 --num-heads 12 --assert-params 99477504 \
  --sample-mode indexed --assert-index-fresh --num-workers 24 \
  --chunk-size 150000 --epochs-per-round 1 \
  --max-rounds 200 --max-updates 61760 --patience 3 --min-delta 1e-3 \
  --lr 3e-4 --lr-decay cosine --lr-decay-steps 60760 --lr-min-ratio 0.01 --warmup-steps 1000 \
  --val-holdout "$RUNDIR"/holdout_50k.smi --val-size 50000 --val-seed 0 \
  --record-sampled "$RUNDIR"/pubchem_ar_stage1.sampled.pkl \
  --exclude-inchikeys data/RAG/UV_filters/uv_filters.smi data/RAG/apistox/bee_safe.smi data/RAG/apistox/bee_toxic.smi \
  --samples-out "$RUNDIR"/pubchem_ar_stage1.samples.txt \
  --expect-corpus-sha256 "$CORPUS_SHA" \
  --expect-index-sha256 "$INDEX_SHA" \
  --expect-vocab-sha256 "$VOCAB_SHA" \
  --expect-script-sha256 "$SCRIPT_SHA" \
  --min-free-gb "$MIN_FREE_GB" --max-loadavg "$MAX_LOADAVG" \
  --seed 0 --max-token-len 190 --no-validate --keep-salts --keep-charges \
  > "$LOG" 2>&1
