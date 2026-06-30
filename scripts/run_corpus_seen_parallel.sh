#!/usr/bin/env bash
#
# Build a corpus SeenSet across many cores, then OR-merge the per-shard blooms.
#
# The corpus is ~100-125M molecules across ~284 .sdf.gz files; single-threaded
# is ~60h. This launcher splits the files into N_WORKERS size-balanced groups,
# runs one build_corpus_seen_set.py worker per group (each producing a Bloom
# filter sized for the FULL corpus, so all (m, k) match), then merges the shard
# .seen.pkl files exactly via the script's --merge mode.
#
# Usage:
#   scripts/run_corpus_seen_parallel.sh CORPUS_DIR OUT_PKL [N_WORKERS] [EXPECTED_N] [GLOB]
#
# Defaults:
#   N_WORKERS  = min(32, nproc-2)
#   EXPECTED_N = 130000000
#   GLOB       = '*.sdf.gz'
#
# Interpreter: set $PYTHON (default: python on PATH). All shards are sized for
# EXPECTED_N so their Bloom (m, k) match and OR-merge is exact.
#
set -euo pipefail

# --------------------------------------------------------------------------
# Args & defaults
# --------------------------------------------------------------------------
if [[ $# -lt 2 ]]; then
    echo "usage: $0 CORPUS_DIR OUT_PKL [N_WORKERS] [EXPECTED_N] [GLOB]" >&2
    exit 2
fi

CORPUS_DIR="$1"
OUT_PKL="$2"

# nproc is not on macOS; fall back to sysctl, then 4.
_nproc() {
    if command -v nproc >/dev/null 2>&1; then
        nproc
    elif command -v sysctl >/dev/null 2>&1; then
        sysctl -n hw.ncpu
    else
        echo 4
    fi
}
NCPU="$(_nproc)"
DEFAULT_WORKERS=$(( NCPU - 2 ))
(( DEFAULT_WORKERS < 1 )) && DEFAULT_WORKERS=1
(( DEFAULT_WORKERS > 32 )) && DEFAULT_WORKERS=32

N_WORKERS="${3:-$DEFAULT_WORKERS}"
EXPECTED_N="${4:-130000000}"
GLOB="${5:-*.sdf.gz}"

PYTHON="${PYTHON:-python}"

# Resolve script dir so we can call the builder by absolute path.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
BUILDER="${SCRIPT_DIR}/build_corpus_seen_set.py"

if [[ ! -d "$CORPUS_DIR" ]]; then
    echo "ERROR: CORPUS_DIR is not a directory: $CORPUS_DIR" >&2
    exit 2
fi
if [[ ! -f "$BUILDER" ]]; then
    echo "ERROR: builder not found: $BUILDER" >&2
    exit 2
fi
if (( N_WORKERS < 1 )); then
    echo "ERROR: N_WORKERS must be >= 1 (got $N_WORKERS)" >&2
    exit 2
fi

# --------------------------------------------------------------------------
# List input files (sorted by size desc for greedy balancing).
# Portable to bash 3.2 (no mapfile) and BSD find (no -printf): list "size\tpath"
# via a glob + wc, sort by size desc, then read paths into an array.
# --------------------------------------------------------------------------
FILES=()
while IFS= read -r line; do
    [[ -n "$line" ]] && FILES+=("$line")
done < <(
    shopt -s nullglob
    for f in "$CORPUS_DIR"/$GLOB; do
        [[ -f "$f" ]] || continue
        sz=$(wc -c < "$f")
        printf '%s\t%s\n' "$sz" "$f"
    done | sort -rn | cut -f2-
)

NFILES=${#FILES[@]}
if (( NFILES == 0 )); then
    echo "ERROR: no files match GLOB=$GLOB under $CORPUS_DIR" >&2
    exit 2
fi

# Never spawn more workers than files.
if (( N_WORKERS > NFILES )); then
    N_WORKERS=$NFILES
fi

# --------------------------------------------------------------------------
# Size-balanced greedy grouping: assign each file (largest first) to the
# currently-smallest group.
# --------------------------------------------------------------------------
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/corpus_seen.XXXXXX")"
OUT_DIR="$(cd "$(dirname "$OUT_PKL")" >/dev/null 2>&1 && pwd)/$(basename "$OUT_PKL")"
OUT_PKL="$OUT_DIR"   # normalize to absolute
mkdir -p "$(dirname "$OUT_PKL")"

# group size accumulators
declare -a GROUP_LOAD
for (( g = 0; g < N_WORKERS; g++ )); do
    GROUP_LOAD[$g]=0
    : > "${WORK_DIR}/group_${g}.txt"
done

_file_size() { wc -c < "$1"; }

for f in "${FILES[@]}"; do
    sz=$(_file_size "$f")
    # find smallest-load group
    min_g=0
    min_load=${GROUP_LOAD[0]}
    for (( g = 1; g < N_WORKERS; g++ )); do
        if (( GROUP_LOAD[g] < min_load )); then
            min_load=${GROUP_LOAD[g]}
            min_g=$g
        fi
    done
    printf '%s\n' "$f" >> "${WORK_DIR}/group_${min_g}.txt"
    GROUP_LOAD[$min_g]=$(( GROUP_LOAD[min_g] + sz ))
done

echo "[$(date '+%F %T')] corpus=$CORPUS_DIR files=$NFILES workers=$N_WORKERS expected_n=$EXPECTED_N"
echo "[$(date '+%F %T')] work_dir=$WORK_DIR out=$OUT_PKL python=$PYTHON"
for (( g = 0; g < N_WORKERS; g++ )); do
    cnt=$(wc -l < "${WORK_DIR}/group_${g}.txt")
    echo "  group_${g}: ${cnt} file(s), ~${GROUP_LOAD[$g]} bytes"
done

# --------------------------------------------------------------------------
# Launch workers in parallel.
# --------------------------------------------------------------------------
T_START=$(date +%s)
declare -a PIDS
declare -a SHARDS
for (( g = 0; g < N_WORKERS; g++ )); do
    shard="${WORK_DIR}/shard_${g}.seen.pkl"
    SHARDS[$g]="$shard"
    log="${WORK_DIR}/worker_${g}.log"
    nice -n 19 "$PYTHON" "$BUILDER" \
        --file-list "${WORK_DIR}/group_${g}.txt" \
        --out "$shard" \
        --backend bloom --key inchikey \
        --expected-n "$EXPECTED_N" \
        > "$log" 2>&1 &
    PIDS[$g]=$!
    echo "[$(date '+%F %T')] launched worker $g pid=${PIDS[$g]} -> $shard"
done

# --------------------------------------------------------------------------
# Wait & collect exit codes.
# --------------------------------------------------------------------------
FAILED=0
for (( g = 0; g < N_WORKERS; g++ )); do
    if wait "${PIDS[$g]}"; then
        rc=0
    else
        rc=$?
    fi
    echo "[$(date '+%F %T')] worker $g (pid=${PIDS[$g]}) exit=$rc"
    if (( rc != 0 )); then
        FAILED=1
        echo "  --- tail of worker_${g}.log ---" >&2
        tail -n 20 "${WORK_DIR}/worker_${g}.log" >&2 || true
    fi
done

if (( FAILED != 0 )); then
    echo "[$(date '+%F %T')] ERROR: one or more workers failed; shards kept in $WORK_DIR" >&2
    exit 1
fi

# --------------------------------------------------------------------------
# Merge shards.
# --------------------------------------------------------------------------
echo "[$(date '+%F %T')] merging ${N_WORKERS} shard(s) -> $OUT_PKL"
if "$PYTHON" "$BUILDER" --merge --out "$OUT_PKL" "${SHARDS[@]}"; then
    MERGE_RC=0
else
    MERGE_RC=$?
fi

if (( MERGE_RC != 0 )); then
    echo "[$(date '+%F %T')] ERROR: merge failed (rc=$MERGE_RC); shards kept in $WORK_DIR" >&2
    exit 1
fi

T_END=$(date +%s)
echo "[$(date '+%F %T')] SUCCESS: $OUT_PKL built from $NFILES file(s) in $(( T_END - T_START ))s"

# On success, remove the shard work dir (kept on any failure above).
rm -rf "$WORK_DIR"
echo "[$(date '+%F %T')] cleaned up $WORK_DIR"
exit 0
