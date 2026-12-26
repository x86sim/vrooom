#!/usr/bin/env bash

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Replay a .gfxr trace headlessly on Lavapipe vs. VROOOM, with optional VROOOM_KILL
# pipeline stage sweep ("infinitely fast hardware" profiling).
#
# Usage:
#   ./scripts/replay_trace.sh <trace.gfxr> [options]
#
# Options:
#   --driver vrooom|lavapipe|both   Driver(s) to replay (default: both)
#   --threads <N>                   Set VROOOM_THREADS / LP_NUM_THREADS
#   --preload                       Pass --preload-measurement-range (removes disk I/O)
#   --kill-sweep                    Run full VROOOM_KILL={draw,vs,setup,bin,hiz,fs,ds,tex,none} sweep
#   --kill-sweep-t1                 Also run VROOOM_KILL sweep at T=1 (pure CPU cost per stage)
#   --stats                         Enable VROOOM_STATS=1 on VROOOM runs
#   --debug-icd                     Use debug vrooom_icd.json instead of release
#   --gfxrecon-build <dir>          Override gfxreconstruct build directory
#   -h, --help                      Show this help message
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
GFXRECON_BUILD="${GFXRECON_BUILD:-$ROOT/../gfxreconstruct/build}"

TRACE=""
DRIVER="both"
THREADS=""
PRELOAD=0
KILL_SWEEP=0
KILL_SWEEP_T1=0
STATS=0
DEBUG_ICD=0

usage() {
    sed -n '17,32p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --driver)        DRIVER="$2"; shift 2 ;;
        --driver=*)      DRIVER="${1#*=}"; shift ;;
        --threads)       THREADS="$2"; shift 2 ;;
        --threads=*)     THREADS="${1#*=}"; shift ;;
        --preload)       PRELOAD=1; shift ;;
        --kill-sweep)    KILL_SWEEP=1; shift ;;
        --kill-sweep-t1) KILL_SWEEP=1; KILL_SWEEP_T1=1; shift ;;
        --stats)         STATS=1; shift ;;
        --debug-icd)     DEBUG_ICD=1; shift ;;
        --gfxrecon-build) GFXRECON_BUILD="$2"; shift 2 ;;
        -h|--help)       usage; exit 0 ;;
        -*)              die "Unknown option: $1" ;;
        *)               TRACE="$1"; shift ;;
    esac
done

[[ -n "$TRACE" ]] || die "Trace path (.gfxr) is required"
[[ -f "$TRACE" ]] || die "Trace file not found: $TRACE"

REPLAY="$GFXRECON_BUILD/tools/replay/gfxrecon-replay"
require_gfxrecon "$GFXRECON_BUILD" "$REPLAY" "$ROOT"
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" ]]; then
    require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
fi

if [[ "$DEBUG_ICD" -eq 1 ]]; then
    VROOOM_ICD="$ROOT/vrooom_icd.json"
else
    VROOOM_ICD="$ROOT/vrooom_icd_release.json"
fi

REPLAY_ARGS=(-m rebind --opcd --remove-unsupported --swapchain offscreen)
if [[ "$PRELOAD" -eq 1 ]]; then
    REPLAY_ARGS+=(--preload-measurement-range)
fi

TMPDIR_RUN="$(mktemp -d /tmp/vrooom_replay_XXXXXX)"
trap 'rm -rf "$TMPDIR_RUN"' EXIT
MEAS_FILE="$TMPDIR_RUN/measurements.json"

run_one() {
    local icd="$1"
    shift
    (
        cd "$TMPDIR_RUN"
        env VK_DRIVER_FILES="$icd" VK_ICD_FILENAMES="$icd" "$@" \
            "$REPLAY" "${REPLAY_ARGS[@]}" --measurement-file "$MEAS_FILE" "$TRACE" 2>&1
    )
}

echo "=== Trace: $TRACE ($(du -h "$TRACE" | cut -f1)) ==="
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" ]]; then
    lvp_env=()
    [[ -n "$THREADS" ]] && lvp_env+=("LP_NUM_THREADS=$THREADS")
    out="$(run_one "$LAVAPIPE_ICD" "${lvp_env[@]}")"
    printf "Lavapipe%-14s: %s\n" "${THREADS:+ (T=$THREADS)}" "$(echo "$out" | grep 'Measured FPS' || echo 'FAILED')"
fi

if [[ "$DRIVER" == "vrooom" || "$DRIVER" == "both" ]]; then
    if [[ "$KILL_SWEEP" -eq 1 ]]; then
        echo ""
        echo "--- VROOOM Pipeline Kill-Bit Sweep (${THREADS:+T=$THREADS, }default=T32) ---"
        for k in draw vs setup bin hiz fs ds tex none; do
            vrm_env=("VROOOM_KILL=$k")
            [[ -n "$THREADS" ]] && vrm_env+=("VROOOM_THREADS=$THREADS")
            out="$(run_one "$VROOOM_ICD" "${vrm_env[@]}")"
            printf "VROOOM_KILL=%-10s: %s\n" "$k" "$(echo "$out" | grep 'Measured FPS' || echo 'FAILED')"
        done
        if [[ "$KILL_SWEEP_T1" -eq 1 ]]; then
            echo ""
            echo "--- VROOOM Pipeline Kill-Bit Sweep (T=1 single-core CPU breakdown) ---"
            for k in draw vs setup bin hiz fs ds tex none; do
                out="$(run_one "$VROOOM_ICD" "VROOOM_THREADS=1" "VROOOM_KILL=$k")"
                printf "T=1 KILL=%-13s: %s\n" "$k" "$(echo "$out" | grep 'Measured FPS' || echo 'FAILED')"
            done
        fi
    else
        vrm_env=()
        [[ -n "$THREADS" ]] && vrm_env+=("VROOOM_THREADS=$THREADS")
        [[ "$STATS" -eq 1 ]] && vrm_env+=("VROOOM_STATS=1")
        out="$(run_one "$VROOOM_ICD" "${vrm_env[@]}")"
        printf "VROOOM%-16s: %s\n" "${THREADS:+ (T=$THREADS)}" "$(echo "$out" | grep 'Measured FPS' || echo 'FAILED')"
        if [[ "$STATS" -eq 1 ]]; then
            echo "$out" | grep '\[vrooom-stats' | tail -n 6
        fi
    fi
fi
