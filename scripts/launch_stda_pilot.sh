#!/usr/bin/env bash
# IMMUTABLE launcher — sTDA N=21 approved-filter cost/sensitivity pilot (CPU-only, Case-B tier).
#
# Signed, fixed command (Pi item 5): NO environment overrides — every parameter is HARDCODED.
# Verifies the frozen molecule list, the two binaries + their sTDA-xTB parameter files, and the
# pilot CODE by sha256 before running; writes to a FRESH directory only. This is a RUN and is gated
# by Pi Gate-3 — use `--dry-run` (or the DRYRUN=1 wrapper below) to emit a manifest WITHOUT any QM.
#
# Scope: the 21 CONNECTED EU-approved organic UV filters (frozen sha e5a61900…). This is a
# cost/method-SENSITIVITY pilot, NOT calibration breadth — the strong/weak N=80 set needs wispa's
# uv_high/uv_low, still unshipped.
set -Eeuo pipefail
set -o noclobber

REPO=/home/karwath/dev_new/chemiker
PY=/home/karwath/.pyenv/versions/chemiker/bin/python
TOOLS=/data/chemiker/tools
FROZEN=data/RAG/UV_filters/stda_pilot_frozen_v1.smi
OUTDIR=/data/chemiker/data/stda_pilot        # production dir (dry-run uses a separate one, below)

# HARDCODED pilot params (signed).
N_CONFORMERS=3; MAX_TAUTOMERS=4; SIGMA_EV=0.30; WORKERS=8; NICE=10
SPECIES_TIMEOUTS=240,30,30; HARD_FAIL_FRAC=0.20; GLOBAL_WALL=3600; MAX_LOADAVG=24
SENS_SIGMAS=0.20,0.30,0.40; MAX_TEMP_C=90; PAUSE_TEMP_C=85; PAUSE_SECONDS=30

# Trusted hashes (VERIFIED; abort on mismatch).
FROZEN_SHA=e5a61900aeb7a6905cc1b9c2fa03d05c2480353666d5bb5b903807889c9e93dd
XTB4STDA_SHA=7ece5b7b8959a8a4067709f6df23480eb302c48e57a20b1d77367c76336d302b
STDA_SHA=3875e203acafa7c2fdb23fb1f2a410a28afccba7f915839b4b2dda8c7fe5bb7e
PARAM1_SHA=51932398d21887a846b5e3d8c7b0039594db0f2ee0bf9846313a3440fe0856e3
PARAM2_SHA=070c732715329a961780e6e3f14bc316db8a25b9579bf2605d47efa8917b8323
XTB4STDARC_SHA=2807a07a2eb793bb782c8fd3bfcce36efba54b932bbcb1c2a781414f08c71019
XTB_SHA=debf27a9e0fa4bfb5ca75aafe4b90d8211f08ec2f4a482f375a4987212eaa12a
RUNNER_SHA=0a08b9f12aafeea8d1ca3a987c12af2d6adbcd8529b8d7cc1510323ff56800c2
WRAPPER_SHA=a5bdae0891196a4f7065b6d9f0c370e981fd18e7fadcc9b862609da42d8fdc4e

cd "$REPO"
_check () { local got; got=$(sha256sum "$1" | cut -d' ' -f1)
  if [ "$got" != "$2" ]; then echo "REFUSE: $3 sha256 $got != $2" >&2; exit 1; fi
  echo "verified $3 $got" >&2; }

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "REFUSE: tracked tree dirty — commit/stash first." >&2; exit 1; fi

_check "$FROZEN" "$FROZEN_SHA" frozen-list
_check "$TOOLS/stda/xtb4stda" "$XTB4STDA_SHA" bin:xtb4stda
_check "$TOOLS/stda/stda" "$STDA_SHA" bin:stda
_check "$TOOLS/stda/.param_stda1.xtb" "$PARAM1_SHA" param:stda1
_check "$TOOLS/stda/.param_stda2.xtb" "$PARAM2_SHA" param:stda2
_check "$TOOLS/stda/.xtb4stdarc" "$XTB4STDARC_SHA" param:xtb4stdarc
_check "$TOOLS/xtb/bin/xtb" "$XTB_SHA" bin:xtb
_check scripts/run_stda_pilot.py "$RUNNER_SHA" code:run_stda_pilot.py
_check chemiker/physics/stda_wrapper.py "$WRAPPER_SHA" code:stda_wrapper.py

DRY=""; TARGET_DIR="$OUTDIR"
if [ "${DRYRUN:-0}" = "1" ]; then DRY="--dry-run"; TARGET_DIR="${DRYRUN_DIR:-/data/chemiker/data/stda_pilot_dryrun}"; fi
echo "sTDA pilot preflight OK (frozen 21, binaries+params+code verified) -> $TARGET_DIR ${DRY:-(LIVE)}" >&2

exec "$PY" scripts/run_stda_pilot.py \
  --frozen-list "$FROZEN" --out-dir "$TARGET_DIR" \
  --n-conformers "$N_CONFORMERS" --max-tautomers "$MAX_TAUTOMERS" --sigma-ev "$SIGMA_EV" \
  --workers "$WORKERS" --nice "$NICE" --species-timeouts "$SPECIES_TIMEOUTS" \
  --hard-fail-frac "$HARD_FAIL_FRAC" --global-wall-seconds "$GLOBAL_WALL" \
  --max-loadavg "$MAX_LOADAVG" --max-temp-c "$MAX_TEMP_C" --pause-temp-c "$PAUSE_TEMP_C" \
  --pause-seconds "$PAUSE_SECONDS" --sensitivity-sigmas "$SENS_SIGMAS" $DRY
