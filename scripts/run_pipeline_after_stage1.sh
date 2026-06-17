#!/usr/bin/env bash
# Wait for the running Stage-1 (train_pubchem_streaming) to finish, then auto-run
# Stages 2 & 3 on the produced base checkpoint. Self-contained; survives logout.
set -uo pipefail
cd "$(dirname "$0")/.."
BASE="${1:-checkpoints/base_pubchem_long.pt}"
mkdir -p logs

echo "$(date '+%F %T') watcher: waiting for Stage-1 (train_pubchem_streaming) to finish..."
# brief grace so we don't race a not-yet-started process
sleep 30
while pgrep -f train_pubchem_streaming >/dev/null; do sleep 60; done
echo "$(date '+%F %T') watcher: Stage-1 process exited."

if [ ! -f "$BASE" ]; then
  echo "$(date '+%F %T') watcher: ERROR base checkpoint $BASE missing — not starting Stages 2&3." >&2
  exit 1
fi
sleep 10
echo "$(date '+%F %T') watcher: launching Stages 2 & 3 on $BASE"
bash scripts/run_stage23.sh "$BASE"
echo "$(date '+%F %T') watcher: pipeline complete."
