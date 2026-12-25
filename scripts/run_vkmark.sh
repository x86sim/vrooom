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

# Build and run vkmark (Vulkan benchmark suite) on VROOOM and/or Mesa Lavapipe,
# with side-by-side FPS comparison when --driver both is used.
#
# Usage:
#   ./scripts/run_vkmark.sh [options] [-- <extra vkmark args...>]
#
# Options:
#   --driver vrooom|lavapipe|swiftshader|both|all
#                                   Vulkan ICD(s) to run (default: both)
#   --threads <N>                   Set VROOOM_THREADS, LP_NUM_THREADS, SwiftShader ThreadCount
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --winsys <name>                 Window system: headless|xcb|wayland|kms|display (default: headless)
#   --size <WxH>                    Render resolution (default: 800x600)
#   --present-mode <mode>           Optional Vulkan present mode (e.g. fifo, immediate, mailbox)
#   --benchmark <spec>              Run specific benchmark (repeatable, e.g. 'cube:duration=2')
#   --build                         Configure (if needed) and build ../vkmark before running
#   --dir <path>                    Override vkmark repo directory (default: ../vkmark)
#   --bin <path>                    Override vkmark binary path (default: <dir>/build/src/vkmark)
#   --debug-icd                     Use vrooom_icd.json instead of vrooom_icd_release.json
#   --vrooom-icd <path>             Override VROOOM ICD manifest path
#   --lavapipe-icd <path>           Override Lavapipe ICD manifest path
#   --swiftshader-icd <path>        Override SwiftShader ICD manifest path
#   --stats                         Enable VROOOM_STATS=1 (VROOOM only)
#   --profile                       Enable VROOOM_PROFILE=1 (VROOOM only)
#   --perfetto <path>               Record Perfetto .pftrace to <path> (auto-builds --features perfetto)
#   --perfetto-level <frame|tile|all>
#                                   Perfetto trace detail level (default: tile)
#   --perfetto-max-mb <N>           Cap Perfetto trace file size in MiB (default: 256)
#   -h, --help                      Show this help message
#
# Examples:
#   ./scripts/run_vkmark.sh --build --driver both --threads 16
#   ./scripts/run_vkmark.sh --driver vrooom --benchmark "cube:duration=2"
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"

NPROC="$(nproc 2>/dev/null || echo 16)"
DEFAULT_THREADS=$(( NPROC < 16 ? NPROC : 16 ))

DRIVER="both"
THREADS="$DEFAULT_THREADS"
WAVE_WIDTH=""
WINSYS="headless"
SIZE="800x600"
PRESENT_MODE=""
BENCHMARKS=()
DO_BUILD=0
VKMARK_DIR="${VKMARK_DIR:-$ROOT/../vkmark}"
VKMARK_BIN="${VKMARK_BIN:-}"
DEBUG_ICD=0
VROOOM_ICD="${VROOOM_ICD:-}"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
SWIFTSHADER_ICD="${SWIFTSHADER_ICD:-$(default_swiftshader_icd "$ROOT")}"
STATS=0
PROFILE=0
PERFETTO_FILE=""
PERFETTO_LEVEL=""
PERFETTO_MAX_MB=""
EXTRA_ARGS=()

usage() {
    sed -n '17,49p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --driver)       DRIVER="$2"; shift 2 ;;
        --driver=*)     DRIVER="${1#*=}"; shift ;;
        --threads)      THREADS="$2"; shift 2 ;;
        --threads=*)    THREADS="${1#*=}"; shift ;;
        --wave-width)   WAVE_WIDTH="$2"; shift 2 ;;
        --wave-width=*) WAVE_WIDTH="${1#*=}"; shift ;;
        --winsys)       WINSYS="$2"; shift 2 ;;
        --winsys=*)     WINSYS="${1#*=}"; shift ;;
        --size)         SIZE="$2"; shift 2 ;;
        --size=*)       SIZE="${1#*=}"; shift ;;
        --present-mode) PRESENT_MODE="$2"; shift 2 ;;
        --present-mode=*) PRESENT_MODE="${1#*=}"; shift ;;
        --benchmark|-b) BENCHMARKS+=("$2"); shift 2 ;;
        --benchmark=*)  BENCHMARKS+=("${1#*=}"); shift ;;
        --build)        DO_BUILD=1; shift ;;
        --dir)          VKMARK_DIR="$2"; shift 2 ;;
        --dir=*)        VKMARK_DIR="${1#*=}"; shift ;;
        --bin)          VKMARK_BIN="$2"; shift 2 ;;
        --bin=*)        VKMARK_BIN="${1#*=}"; shift ;;
        --debug-icd)    DEBUG_ICD=1; shift ;;
        --vrooom-icd)   VROOOM_ICD="$2"; shift 2 ;;
        --vrooom-icd=*) VROOOM_ICD="${1#*=}"; shift ;;
        --lavapipe-icd) LAVAPIPE_ICD="$2"; shift 2 ;;
        --lavapipe-icd=*) LAVAPIPE_ICD="${1#*=}"; shift ;;
        --swiftshader-icd) SWIFTSHADER_ICD="$2"; shift 2 ;;
        --swiftshader-icd=*) SWIFTSHADER_ICD="${1#*=}"; shift ;;
        --stats)        STATS=1; shift ;;
        --profile)      PROFILE=1; shift ;;
        --perfetto)     PERFETTO_FILE="$2"; shift 2 ;;
        --perfetto=*)   PERFETTO_FILE="${1#*=}"; shift ;;
        --perfetto-level)   PERFETTO_LEVEL="$2"; shift 2 ;;
        --perfetto-level=*) PERFETTO_LEVEL="${1#*=}"; shift ;;
        --perfetto-max-mb)   PERFETTO_MAX_MB="$2"; shift 2 ;;
        --perfetto-max-mb=*) PERFETTO_MAX_MB="${1#*=}"; shift ;;
        -h|--help)      usage; exit 0 ;;
        --)             shift; EXTRA_ARGS+=("$@"); break ;;
        *)              die "Unknown argument: $1 (see --help)" ;;
    esac
done

case "$DRIVER" in
    vrooom|lavapipe|swiftshader|both|all) ;;
    *) die "--driver must be vrooom, lavapipe, swiftshader, both, or all" ;;
esac

if [[ -z "$VKMARK_BIN" ]]; then
    VKMARK_BIN="$VKMARK_DIR/build/src/vkmark"
fi

if [[ "$DO_BUILD" -eq 1 ]]; then
    if [[ ! -d "$VKMARK_DIR" ]]; then
        die "vkmark repo not found at $VKMARK_DIR (clone https://github.com/vkmark/vkmark.git first)"
    fi
    if [[ ! -f "$VKMARK_DIR/build/build.ninja" ]]; then
        meson setup "$VKMARK_DIR/build" "$VKMARK_DIR" --buildtype=release
    fi
    ninja -C "$VKMARK_DIR/build"
fi

require_vkmark "$VKMARK_DIR" "$VKMARK_BIN" "$ROOT"

ensure_vrooom_icd() {
    if [[ -n "$VROOOM_ICD" ]]; then
        [[ -f "$VROOOM_ICD" ]] || die "VROOOM ICD manifest not found: $VROOOM_ICD"
        return 0
    fi
    local feat_args=()
    [[ -n "$PERFETTO_FILE" ]] && feat_args+=(--features perfetto)
    if [[ "$DEBUG_ICD" -eq 1 ]]; then
        VROOOM_ICD="$ROOT/vrooom_icd.json"
        local lib="$ROOT/target/debug/libvulkan_vrooom.so"
        if [[ ! -f "$lib" || -n "$PERFETTO_FILE" ]]; then
            cargo build --manifest-path "$ROOT/Cargo.toml" -p vrooom-icd "${feat_args[@]}"
        fi
        sed -e "s|@LIBRARY_PATH@|$lib|g" -e "s|@API_VERSION@|1.4.369|g" \
            "$ROOT/vrooom_icd.json.in" > "$VROOOM_ICD"
    else
        VROOOM_ICD="$ROOT/vrooom_icd_release.json"
        local lib="$ROOT/target/release/libvulkan_vrooom.so"
        if [[ ! -f "$lib" || -n "$PERFETTO_FILE" ]]; then
            cargo build --manifest-path "$ROOT/Cargo.toml" --release -p vrooom-icd "${feat_args[@]}"
        fi
        sed -e "s|@LIBRARY_PATH@|$lib|g" -e "s|@API_VERSION@|1.4.369|g" \
            "$ROOT/vrooom_icd.json.in" > "$VROOOM_ICD"
    fi
}

if [[ "$DRIVER" == "vrooom" || "$DRIVER" == "both" || "$DRIVER" == "all" ]]; then
    ensure_vrooom_icd
fi
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" || "$DRIVER" == "all" ]]; then
    require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
fi
if [[ "$DRIVER" == "swiftshader" || "$DRIVER" == "all" ]]; then
    require_swiftshader_icd "$SWIFTSHADER_ICD" "$ROOT"
fi

VKMARK_ARGS=(
    --winsys-dir "$VKMARK_DIR/build/src"
    --data-dir "$VKMARK_DIR/data"
    --winsys "$WINSYS"
    --size "$SIZE"
)
if [[ -n "$PRESENT_MODE" ]]; then
    VKMARK_ARGS+=(--present-mode "$PRESENT_MODE")
fi
for b in "${BENCHMARKS[@]}"; do
    VKMARK_ARGS+=(-b "$b")
done
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    VKMARK_ARGS+=("${EXTRA_ARGS[@]}")
fi

TMPDIR_RUN="$(mktemp -d -t vrooom_vkmark_XXXXXX)"
trap 'rm -rf "$TMPDIR_RUN"' EXIT

run_one() {
    local drv="$1"
    local out_file="$2"
    local env_args=()
    if [[ "$drv" == "vrooom" ]]; then
        env_args+=("VK_ICD_FILENAMES=$VROOOM_ICD" "VK_DRIVER_FILES=$VROOOM_ICD")
        env_args+=("VROOOM_THREADS=$THREADS")
        [[ -n "$WAVE_WIDTH" ]] && env_args+=("VROOOM_WAVE_WIDTH=$WAVE_WIDTH")
        [[ "$STATS" -eq 1 ]] && env_args+=("VROOOM_STATS=1")
        [[ "$PROFILE" -eq 1 ]] && env_args+=("VROOOM_PROFILE=1")
        [[ -n "$PERFETTO_FILE" ]] && env_args+=("VROOOM_TRACE_FILE=$PERFETTO_FILE")
        [[ -n "$PERFETTO_LEVEL" ]] && env_args+=("VROOOM_TRACE_LEVEL=$PERFETTO_LEVEL")
        [[ -n "$PERFETTO_MAX_MB" ]] && env_args+=("VROOOM_TRACE_MAX_MB=$PERFETTO_MAX_MB")
    elif [[ "$drv" == "swiftshader" ]]; then
        env_args+=("VK_ICD_FILENAMES=$SWIFTSHADER_ICD" "VK_DRIVER_FILES=$SWIFTSHADER_ICD")
    else
        env_args+=("VK_ICD_FILENAMES=$LAVAPIPE_ICD" "VK_DRIVER_FILES=$LAVAPIPE_ICD")
        env_args+=("LP_NUM_THREADS=$THREADS")
    fi

    echo "=== Running vkmark on $drv (winsys=$WINSYS, size=$SIZE, threads=$THREADS) ==="
    if [[ "$drv" == "swiftshader" ]]; then
        local sw_dir="$TMPDIR_RUN/sw_run"
        mkdir -p "$sw_dir"
        write_swiftshader_ini "$sw_dir" "$THREADS"
        if [[ -n "$out_file" ]]; then
            (cd "$sw_dir" && env "${env_args[@]}" "$VKMARK_BIN" "${VKMARK_ARGS[@]}") | tee "$out_file"
        else
            (cd "$sw_dir" && env "${env_args[@]}" "$VKMARK_BIN" "${VKMARK_ARGS[@]}")
        fi
    else
        if [[ -n "$out_file" ]]; then
            env "${env_args[@]}" "$VKMARK_BIN" "${VKMARK_ARGS[@]}" | tee "$out_file"
        else
            env "${env_args[@]}" "$VKMARK_BIN" "${VKMARK_ARGS[@]}"
        fi
    fi
}

if [[ "$DRIVER" != "both" && "$DRIVER" != "all" ]]; then
    run_one "$DRIVER" ""
    exit 0
fi

VRM_LOG="$TMPDIR_RUN/vrooom.log"
LVP_LOG="$TMPDIR_RUN/lavapipe.log"
SWS_LOG=""

run_one "vrooom" "$VRM_LOG"
echo ""
run_one "lavapipe" "$LVP_LOG"
if [[ "$DRIVER" == "all" ]]; then
    SWS_LOG="$TMPDIR_RUN/swiftshader.log"
    echo ""
    run_one "swiftshader" "$SWS_LOG"
fi

python3 - "$VRM_LOG" "$LVP_LOG" "$SWS_LOG" "$SIZE" "$THREADS" <<'PY'
import re, sys

vrm_log, lvp_log, sws_log, size, threads = sys.argv[1:6]

def parse(path):
    if not path:
        return [], {}, None
    scenes = []
    scores = {}
    total = None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"^\s*(\[[^\]]+\]\s+.+?):\s+FPS:\s+(\d+)", line)
        if m:
            name = m.group(1).strip()
            fps = int(m.group(2))
            if name not in scores:
                scenes.append(name)
            scores[name] = fps
            continue
        m2 = re.search(r"vkmark Score:\s+(\d+)", line)
        if m2:
            total = int(m2.group(1))
    return scenes, scores, total

v_scenes, v_map, v_tot = parse(vrm_log)
l_scenes, l_map, l_tot = parse(lvp_log)
s_scenes, s_map, s_tot = parse(sws_log)
all_scenes = list(dict.fromkeys(v_scenes + l_scenes + s_scenes))

print("")
if sws_log:
    print("=" * 112)
    print(f"vkmark Comparison ({size}, threads={threads})")
    print("=" * 112)
    print(f"{'Scene':<42} | {'VROOOM':>9} | {'Lavapipe':>9} | {'SwiftShdr':>9} | {'V/L':>7} | {'V/S':>7}")
    print("-" * 112)
    for s in all_scenes:
        vf, lf, sf = v_map.get(s), l_map.get(s), s_map.get(s)
        vs = f"{vf:,}" if vf is not None else "N/A"
        ls = f"{lf:,}" if lf is not None else "N/A"
        ss = f"{sf:,}" if sf is not None else "N/A"
        rl = f"{vf / lf:.2f}x" if (vf is not None and lf) else "-"
        rs = f"{vf / sf:.2f}x" if (vf is not None and sf) else "-"
        print(f"{s:<42} | {vs:>9} | {ls:>9} | {ss:>9} | {rl:>7} | {rs:>7}")
    print("-" * 112)
    vs = f"{v_tot:,}" if v_tot is not None else "N/A"
    ls = f"{l_tot:,}" if l_tot is not None else "N/A"
    ss = f"{s_tot:,}" if s_tot is not None else "N/A"
    rl = f"{v_tot / l_tot:.2f}x" if (v_tot is not None and l_tot) else "-"
    rs = f"{v_tot / s_tot:.2f}x" if (v_tot is not None and s_tot) else "-"
    print(f"{'vkmark Score':<42} | {vs:>9} | {ls:>9} | {ss:>9} | {rl:>7} | {rs:>7}")
    print("=" * 112)
else:
    print("=" * 84)
    print(f"vkmark Comparison ({size}, threads={threads})")
    print("=" * 84)
    print(f"{'Scene':<42} | {'VROOOM FPS':>11} | {'Lavapipe FPS':>12} | {'V/L':>7}")
    print("-" * 84)
    for s in all_scenes:
        vf = v_map.get(s)
        lf = l_map.get(s)
        vs = f"{vf:,}" if vf is not None else "N/A"
        ls = f"{lf:,}" if lf is not None else "N/A"
        ratio = f"{vf / lf:.2f}x" if (vf is not None and lf) else "-"
        print(f"{s:<42} | {vs:>11} | {ls:>12} | {ratio:>7}")
    print("-" * 84)
    vs = f"{v_tot:,}" if v_tot is not None else "N/A"
    ls = f"{l_tot:,}" if l_tot is not None else "N/A"
    ratio = f"{v_tot / l_tot:.2f}x" if (v_tot is not None and l_tot) else "-"
    print(f"{'vkmark Score':<42} | {vs:>11} | {ls:>12} | {ratio:>7}")
    print("=" * 84)
PY
