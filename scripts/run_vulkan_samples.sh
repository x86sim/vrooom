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

# Launch or benchmark Khronos Vulkan-Samples on VROOOM and/or ToT Mesa Lavapipe.
#
# Usage:
#   ./scripts/run_vulkan_samples.sh [options] [-- <extra vulkan_samples args...>]
#
# Options:
#   --driver vrooom|lavapipe|both   Vulkan ICD(s) to run (default: vrooom)
#   --sample <name>                 Sample ID to run (e.g. hello_triangle, msaa, instancing)
#   --list                          List available sample IDs (one per line) and exit
#   --list-full                     List available samples with descriptions and exit
#   --headless                      Run headless (uses --headless-surface via VK_EXT_headless_surface;
#                                   automatically falls back to a private Xvfb display for standalone
#                                   hello_triangle* samples that require VK_KHR_xcb_surface)
#   --headless-surface              Force vulkan_samples --headless-surface passthrough directly
#   --xvfb                          Force running under a private Xvfb display
#   --benchmark                     Pass --benchmark to vulkan_samples (logs average FPS on exit)
#   --stop-after-frame <N>          Pass --stop-after-frame <N> to vulkan_samples
#   --width <W>                     Window / surface width in pixels (default: 1280)
#   --height <H>                    Window / surface height in pixels (default: 720)
#   --threads <N>                   Set VROOOM_THREADS (VROOOM) and LP_NUM_THREADS (Lavapipe)
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --stats                         Enable VROOOM_STATS=1 telemetry on VROOOM runs
#   --debug-icd                     Use vrooom_icd.json (debug) instead of vrooom_icd_release.json
#   --vrooom-icd <path>             Override VROOOM ICD manifest path
#   --lavapipe-icd <path>           Override Lavapipe ICD manifest path
#   --bin <path>                    Override vulkan_samples binary path
#   --data-path <path>              Override Vulkan-Samples data directory (assets/shaders)
#   --timeout <sec>                 Optional max seconds per run (0 = no timeout)
#   --verbose                       Enable VK_LOADER_DEBUG=driver,warn,error
#   --dry-run                       Print env and command without executing
#   -h, --help                      Show this help message
#
# Examples:
#   ./scripts/run_vulkan_samples.sh --list
#   ./scripts/run_vulkan_samples.sh --sample hello_triangle --headless --benchmark --stop-after-frame 30
#   ./scripts/run_vulkan_samples.sh --driver both --sample msaa --headless --benchmark --stop-after-frame 30 --threads 32
#   ./scripts/run_vulkan_samples.sh --driver vrooom --sample instancing --wave-width 64 -- --hideui --vsync OFF
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

DRIVER="vrooom"
SAMPLE=""
LIST_MODE=""
HEADLESS_MODE=""
BENCHMARK=0
STOP_AFTER_FRAME=""
WIDTH=""
HEIGHT=""
THREADS=""
WAVE_WIDTH=""
STATS=0
DEBUG_ICD=0
VROOOM_ICD="${VROOOM_ICD:-}"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
BUILD_DIR="$ROOT/target/vulkan-samples-build"
VULKAN_SAMPLES_BIN="${VULKAN_SAMPLES_BIN:-$BUILD_DIR/app/bin/Release/x86_64/vulkan_samples}"
DATA_PATH="${VULKAN_SAMPLES_DATA:-$ROOT/third_party/Vulkan-Samples}"
TIMEOUT_SEC=0
VERBOSE=0
DRY_RUN=0

EXTRA_ARGS=()

usage() {
    sed -n '17,53p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

require_pos_int() {
    local flag="$1" val="$2"
    [[ "$val" =~ ^[1-9][0-9]*$ ]] || die "$flag requires a positive integer (got '$val')"
}

require_nonneg_int() {
    local flag="$1" val="$2"
    [[ "$val" =~ ^[0-9]+$ ]] || die "$flag requires a non-negative integer (got '$val')"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --driver)
            [[ $# -ge 2 ]] || die "--driver requires an argument"
            DRIVER="$2"; shift 2 ;;
        --driver=*)
            DRIVER="${1#*=}"; shift ;;
        --sample)
            [[ $# -ge 2 ]] || die "--sample requires an argument"
            SAMPLE="$2"; shift 2 ;;
        --sample=*)
            SAMPLE="${1#*=}"; shift ;;
        --list)
            LIST_MODE="oneline"; shift ;;
        --list-full)
            LIST_MODE="full"; shift ;;
        --headless)
            HEADLESS_MODE="auto"; shift ;;
        --headless-surface)
            HEADLESS_MODE="surface"; shift ;;
        --xvfb)
            HEADLESS_MODE="xvfb"; shift ;;
        --benchmark)
            BENCHMARK=1; shift ;;
        --stop-after-frame)
            [[ $# -ge 2 ]] || die "--stop-after-frame requires an argument"
            STOP_AFTER_FRAME="$2"; shift 2 ;;
        --stop-after-frame=*)
            STOP_AFTER_FRAME="${1#*=}"; shift ;;
        --width)
            [[ $# -ge 2 ]] || die "--width requires an argument"
            WIDTH="$2"; shift 2 ;;
        --width=*)
            WIDTH="${1#*=}"; shift ;;
        --height)
            [[ $# -ge 2 ]] || die "--height requires an argument"
            HEIGHT="$2"; shift 2 ;;
        --height=*)
            HEIGHT="${1#*=}"; shift ;;
        --threads)
            [[ $# -ge 2 ]] || die "--threads requires an argument"
            THREADS="$2"; shift 2 ;;
        --threads=*)
            THREADS="${1#*=}"; shift ;;
        --wave-width)
            [[ $# -ge 2 ]] || die "--wave-width requires an argument"
            WAVE_WIDTH="$2"; shift 2 ;;
        --wave-width=*)
            WAVE_WIDTH="${1#*=}"; shift ;;
        --stats)
            STATS=1; shift ;;
        --debug-icd)
            DEBUG_ICD=1; shift ;;
        --vrooom-icd)
            [[ $# -ge 2 ]] || die "--vrooom-icd requires an argument"
            VROOOM_ICD="$2"; shift 2 ;;
        --vrooom-icd=*)
            VROOOM_ICD="${1#*=}"; shift ;;
        --lavapipe-icd)
            [[ $# -ge 2 ]] || die "--lavapipe-icd requires an argument"
            LAVAPIPE_ICD="$2"; shift 2 ;;
        --lavapipe-icd=*)
            LAVAPIPE_ICD="${1#*=}"; shift ;;
        --bin)
            [[ $# -ge 2 ]] || die "--bin requires an argument"
            VULKAN_SAMPLES_BIN="$2"; shift 2 ;;
        --bin=*)
            VULKAN_SAMPLES_BIN="${1#*=}"; shift ;;
        --data-path)
            [[ $# -ge 2 ]] || die "--data-path requires an argument"
            DATA_PATH="$2"; shift 2 ;;
        --data-path=*)
            DATA_PATH="${1#*=}"; shift ;;
        --timeout)
            [[ $# -ge 2 ]] || die "--timeout requires an argument"
            TIMEOUT_SEC="$2"; shift 2 ;;
        --timeout=*)
            TIMEOUT_SEC="${1#*=}"; shift ;;
        --verbose)
            VERBOSE=1; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break ;;
        *)
            die "Unknown option: $1 (pass extra vulkan_samples args after '--', or use --help)" ;;
    esac
done

case "$DRIVER" in
    vrooom|lavapipe|both) ;;
    *) die "Invalid --driver '$DRIVER' (expected vrooom|lavapipe|both)" ;;
esac

if [[ -n "$WAVE_WIDTH" ]]; then
    case "$WAVE_WIDTH" in
        4|16|64) ;;
        *) die "Invalid --wave-width '$WAVE_WIDTH' (expected 4|16|64)" ;;
    esac
fi

[[ -n "$THREADS" ]] && require_pos_int "--threads" "$THREADS"
[[ -n "$STOP_AFTER_FRAME" ]] && require_pos_int "--stop-after-frame" "$STOP_AFTER_FRAME"
[[ -n "$WIDTH" ]] && require_pos_int "--width" "$WIDTH"
[[ -n "$HEIGHT" ]] && require_pos_int "--height" "$HEIGHT"
require_nonneg_int "--timeout" "$TIMEOUT_SEC"

[[ -x "$VULKAN_SAMPLES_BIN" ]] || die "vulkan_samples binary not found or not executable: $VULKAN_SAMPLES_BIN"

if [[ -n "$LIST_MODE" ]]; then
    if [[ "$LIST_MODE" == "full" ]]; then
        exec "$VULKAN_SAMPLES_BIN" samples
    else
        exec "$VULKAN_SAMPLES_BIN" samples-oneline
    fi
fi

if [[ -z "$SAMPLE" && ${#EXTRA_ARGS[@]} -eq 0 ]]; then
    usage >&2
    die "Specify --sample <name>, --list, or pass vulkan_samples args after '--'"
fi

if [[ -z "$VROOOM_ICD" ]]; then
    if [[ "$DEBUG_ICD" -eq 1 ]]; then
        VROOOM_ICD="$ROOT/vrooom_icd.json"
    else
        VROOOM_ICD="$ROOT/vrooom_icd_release.json"
    fi
fi

if [[ "$DRIVER" == "vrooom" || "$DRIVER" == "both" ]]; then
    [[ -f "$VROOOM_ICD" ]] || die "VROOOM ICD manifest not found: $VROOOM_ICD"
fi
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" ]]; then
    require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
fi

# Standalone hello_triangle* samples manually create VkInstance with VK_KHR_xcb_surface
# and do not request VK_EXT_headless_surface, so --headless uses Xvfb for them.
is_xcb_only_sample() {
    case "$1" in
        hello_triangle|hello_triangle_1_3|hpp_hello_triangle|hpp_hello_triangle_1_3)
            return 0 ;;
        *)
            return 1 ;;
    esac
}

USE_XVFB=0
USE_HEADLESS_SURFACE=0
case "$HEADLESS_MODE" in
    auto)
        if [[ -n "$SAMPLE" ]] && is_xcb_only_sample "$SAMPLE"; then
            USE_XVFB=1
        else
            USE_HEADLESS_SURFACE=1
        fi ;;
    surface)
        USE_HEADLESS_SURFACE=1 ;;
    xvfb)
        USE_XVFB=1 ;;
    "") ;;
esac

if [[ "$USE_XVFB" -eq 1 ]]; then
    command -v Xvfb >/dev/null 2>&1 || die "'Xvfb' not found in PATH (required for headless XCB execution)"
fi

WORKDIR="$(mktemp -d /tmp/vrooom_vksamples_XXXXXX)"
XVFB_PID=""
XVFB_DISPLAY=""

cleanup() {
    if [[ -n "$XVFB_PID" ]]; then
        kill -TERM "$XVFB_PID" 2>/dev/null || true
        wait "$XVFB_PID" 2>/dev/null || true
    fi
    rm -rf "$WORKDIR"
}
trap cleanup EXIT INT TERM

start_xvfb() {
    local w="${WIDTH:-1280}"
    local h="${HEIGHT:-720}"
    local disp_file="$WORKDIR/xvfb_display"
    : > "$disp_file"
    exec 3>"$disp_file"
    Xvfb -displayfd 3 -screen 0 "${w}x${h}x24" -nolisten tcp >/dev/null 2>&1 &
    XVFB_PID=$!
    exec 3>&-

    local waited=0
    while [[ ! -s "$disp_file" ]]; do
        if ! kill -0 "$XVFB_PID" 2>/dev/null; then
            die "Xvfb failed to start for ${w}x${h}x24"
        fi
        waited=$((waited + 1))
        if [[ $waited -ge 100 ]]; then
            die "Timed out waiting for Xvfb display readiness"
        fi
        sleep 0.05
    done
    local disp_num
    disp_num="$(tr -d '[:space:]' < "$disp_file")"
    XVFB_DISPLAY=":$disp_num"
}

if [[ "$USE_XVFB" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
    start_xvfb
fi

build_sample_args() {
    VS_ARGS=()
    if [[ -n "$SAMPLE" ]]; then
        VS_ARGS+=(sample "$SAMPLE")
    fi

    # Pass --data-path unless the caller is only asking for --help or already supplied it.
    local pass_data_path=1
    local arg
    for arg in "${EXTRA_ARGS[@]}"; do
        if [[ "$arg" == "-h" || "$arg" == "--help" || "$arg" == "--data-path" ]]; then
            pass_data_path=0
            break
        fi
    done

    if [[ -z "$SAMPLE" && ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        # When no --sample is given, EXTRA_ARGS must begin with a vulkan_samples subcommand or --help.
        VS_ARGS+=("${EXTRA_ARGS[@]}")
        if [[ "$pass_data_path" -eq 1 && -d "$DATA_PATH" ]]; then
            VS_ARGS+=(--data-path "$DATA_PATH")
        fi
    else
        if [[ "$pass_data_path" -eq 1 && -d "$DATA_PATH" ]]; then
            VS_ARGS+=(--data-path "$DATA_PATH")
        fi
    fi

    if [[ "$USE_HEADLESS_SURFACE" -eq 1 ]]; then
        VS_ARGS+=(--headless-surface)
    fi
    if [[ "$BENCHMARK" -eq 1 ]]; then
        VS_ARGS+=(--benchmark)
    fi
    if [[ -n "$STOP_AFTER_FRAME" ]]; then
        VS_ARGS+=(--stop-after-frame "$STOP_AFTER_FRAME")
    fi
    if [[ -n "$WIDTH" ]]; then
        VS_ARGS+=(--width "$WIDTH")
    fi
    if [[ -n "$HEIGHT" ]]; then
        VS_ARGS+=(--height "$HEIGHT")
    fi

    if [[ -n "$SAMPLE" && ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        VS_ARGS+=("${EXTRA_ARGS[@]}")
    fi
}

build_driver_env() {
    local drv="$1"
    local icd
    ENV_ARGS=()
    if [[ "$USE_XVFB" -eq 1 ]]; then
        ENV_ARGS+=(-u WAYLAND_DISPLAY "DISPLAY=${XVFB_DISPLAY:-:<xvfb>}")
    elif [[ "$USE_HEADLESS_SURFACE" -eq 1 ]]; then
        ENV_ARGS+=(-u WAYLAND_DISPLAY -u DISPLAY)
    fi

    if [[ "$drv" == "vrooom" ]]; then
        icd="$VROOOM_ICD"
        [[ -n "$THREADS" ]] && ENV_ARGS+=("VROOOM_THREADS=$THREADS")
        [[ -n "$WAVE_WIDTH" ]] && ENV_ARGS+=("VROOOM_WAVE_WIDTH=$WAVE_WIDTH")
        [[ "$STATS" -eq 1 ]] && ENV_ARGS+=("VROOOM_STATS=1")
    else
        icd="$LAVAPIPE_ICD"
        [[ -n "$THREADS" ]] && ENV_ARGS+=("LP_NUM_THREADS=$THREADS")
    fi

    local loader_debug
    if [[ "$VERBOSE" -eq 1 ]]; then
        loader_debug="${VK_LOADER_DEBUG:-driver,warn,error}"
    else
        loader_debug="${VK_LOADER_DEBUG:-warn,error}"
    fi
    ENV_ARGS+=(
        "VK_DRIVER_FILES=$icd"
        "VK_ICD_FILENAMES=$icd"
        "VK_LOADER_DEBUG=$loader_debug"
    )
    CURRENT_ICD="$icd"
}

# Run from target/vulkan-samples-build so runtime cache/ and imgui.ini stay out of git trees.
RUN_CWD="$BUILD_DIR"
[[ -d "$RUN_CWD" ]] || RUN_CWD="$WORKDIR"

LAST_BENCH_LINE=""

run_for_driver() {
    local drv="$1"
    LAST_BENCH_LINE=""

    build_driver_env "$drv"
    build_sample_args

    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "=== Driver: $drv ($CURRENT_ICD) ==="
        printf '(cd %q && env ' "$RUN_CWD"
        printf '%q ' "${ENV_ARGS[@]}" "$VULKAN_SAMPLES_BIN" "${VS_ARGS[@]}"
        echo ")"
        return 0
    fi

    local mode_desc="windowed"
    if [[ "$USE_HEADLESS_SURFACE" -eq 1 ]]; then
        mode_desc="headless-surface (VK_EXT_headless_surface)"
    elif [[ "$USE_XVFB" -eq 1 ]]; then
        mode_desc="headless Xvfb ($XVFB_DISPLAY)"
    fi

    echo "[run_vulkan_samples] Driver : $drv ($CURRENT_ICD)" >&2
    echo "[run_vulkan_samples] Binary : $VULKAN_SAMPLES_BIN" >&2
    echo "[run_vulkan_samples] Mode   : $mode_desc${SAMPLE:+, sample=$SAMPLE}" >&2
    if [[ -n "$THREADS" ]]; then
        if [[ "$drv" == "vrooom" ]]; then
            echo "[run_vulkan_samples] Threads: VROOOM_THREADS=$THREADS" >&2
        else
            echo "[run_vulkan_samples] Threads: LP_NUM_THREADS=$THREADS" >&2
        fi
    fi
    if [[ "$drv" == "vrooom" && -n "$WAVE_WIDTH" ]]; then
        echo "[run_vulkan_samples] Wave   : VROOOM_WAVE_WIDTH=$WAVE_WIDTH" >&2
    fi
    if [[ "$drv" == "vrooom" && "$STATS" -eq 1 ]]; then
        echo "[run_vulkan_samples] Stats  : VROOOM_STATS=1" >&2
    fi

    local cmd_prefix=()
    if [[ "$TIMEOUT_SEC" -gt 0 ]]; then
        cmd_prefix=(timeout "$TIMEOUT_SEC")
    fi

    local log_file="$WORKDIR/out_${drv}.log"
    local rc=0
    if [[ "$DRIVER" == "both" && "$BENCHMARK" -eq 1 ]]; then
        (cd "$RUN_CWD" && env "${ENV_ARGS[@]}" "${cmd_prefix[@]}" "$VULKAN_SAMPLES_BIN" "${VS_ARGS[@]}") 2>&1 | tee "$log_file" || rc=$?
        LAST_BENCH_LINE="$(grep -E 'Benchmark for .* completed in ' "$log_file" | tail -n 1 || true)"
    else
        (cd "$RUN_CWD" && env "${ENV_ARGS[@]}" "${cmd_prefix[@]}" "$VULKAN_SAMPLES_BIN" "${VS_ARGS[@]}") || rc=$?
    fi
    return "$rc"
}

if [[ "$DRIVER" != "both" ]]; then
    run_for_driver "$DRIVER"
    exit $?
fi

run_for_driver lavapipe
LVP_LINE="$LAST_BENCH_LINE"

echo ""
run_for_driver vrooom
VRM_LINE="$LAST_BENCH_LINE"

if [[ "$DRY_RUN" -eq 1 || "$BENCHMARK" -eq 0 ]]; then
    exit 0
fi

python3 - "${SAMPLE:-custom}" "${WIDTH:-1280}" "${HEIGHT:-720}" "$THREADS" "$WAVE_WIDTH" "$LVP_LINE" "$VRM_LINE" <<'PYEOF'
import re, sys

sample, w, h, threads, wave, lvp_line, vrm_line = sys.argv[1:8]
pat = re.compile(r"completed in ([\d.]+) seconds \(ran (\d+) frames, averaged ([\d.]+) fps\)")

def parse(s):
    m = pat.search(s)
    if not m:
        return None
    return float(m.group(1)), int(m.group(2)), float(m.group(3))

lvp = parse(lvp_line)
vrm = parse(vrm_line)

cfg = [f"{sample} @ {w}x{h}"]
if threads:
    cfg.append(f"threads={threads}")
if wave:
    cfg.append(f"VROOOM_WAVE_WIDTH={wave}")

print()
print("=" * 78)
print(f"Vulkan-Samples Benchmark Comparison ({' | '.join(cfg)})")
print("=" * 78)
print(f"Lavapipe : {lvp_line or 'FAILED'}")
print(f"VROOOM   : {vrm_line or 'FAILED'}")
if lvp and vrm and lvp[2] > 0:
    ratio = vrm[2] / lvp[2]
    print(f"Speedup  : {ratio:.2f}x (VROOOM / Lavapipe; >1.00x means VROOOM is faster)")
print("=" * 78)
PYEOF
