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

# Build and run vkoverhead (CPU Vulkan driver overhead benchmark) on VROOOM,
# Mesa Lavapipe, and/or SwiftShader, with optional side-by-side comparison.
#
# Usage:
#   ./scripts/run_vkoverhead.sh [options] [-- <extra vkoverhead args...>]
#
# Options:
#   --driver vrooom|lavapipe|swiftshader|both|all
#                                   Vulkan ICD(s) to run (default: both)
#   --suite all|draw|submit|descriptor|misc|hic
#                                   Subset of vkoverhead tests (default: all)
#   --test <N>                      Run a single vkoverhead test ID
#   --start <N>                     Start running from vkoverhead test ID
#   --duration <secs>               Minimum seconds per test (default: 1)
#   --fixed <iters>                 Fixed iteration count per test
#   --threads <N>                   Set VROOOM_THREADS, LP_NUM_THREADS, SwiftShader ThreadCount
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --build                         Configure (if needed) and build ../vkoverhead before running
#   --dir <path>                    Override vkoverhead repo directory (default: ../vkoverhead)
#   --bin <path>                    Override vkoverhead binary path (default: <dir>/build/vkoverhead)
#   --debug-icd                     Use vrooom_icd.json instead of vrooom_icd_release.json
#   --vrooom-icd <path>             Override VROOOM ICD manifest path
#   --lavapipe-icd <path>           Override Lavapipe ICD manifest path
#   --swiftshader-icd <path>        Override SwiftShader ICD manifest path
#   --timeout <secs>                Optional per-driver timeout in seconds (0 = no timeout)
#   --csv                           Emit raw CSV (single driver) or CSV comparison (--driver both)
#   --list                          List vkoverhead test IDs and exit
#   -h, --help                      Show this help message
#
# Examples:
#   ./scripts/run_vkoverhead.sh --build --driver both --suite submit
#   ./scripts/run_vkoverhead.sh --driver vrooom --test 0
#   ./scripts/run_vkoverhead.sh --driver both --suite draw --duration 1
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"

DRIVER="both"
SUITE="all"
TEST_ID=""
START_ID=""
DURATION="1"
FIXED_ITERS=""
THREADS=""
WAVE_WIDTH=""
DO_BUILD=0
VKOVERHEAD_DIR="${VKOVERHEAD_DIR:-$ROOT/../vkoverhead}"
VKOVERHEAD_BIN="${VKOVERHEAD_BIN:-}"
DEBUG_ICD=0
VROOOM_ICD="${VROOOM_ICD:-}"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
SWIFTSHADER_ICD="${SWIFTSHADER_ICD:-$(default_swiftshader_icd "$ROOT")}"
TIMEOUT_SEC=0
CSV_MODE=0
LIST_ONLY=0
EXTRA_ARGS=()

usage() {
    sed -n '17,49p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

require_nonneg_int() {
    local flag="$1" val="$2"
    [[ "$val" =~ ^[0-9]+$ ]] || die "$flag requires a non-negative integer (got '$val')"
}

require_pos_int() {
    local flag="$1" val="$2"
    [[ "$val" =~ ^[1-9][0-9]*$ ]] || die "$flag requires a positive integer (got '$val')"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --driver)
            [[ $# -ge 2 ]] || die "--driver requires an argument"
            DRIVER="$2"; shift 2 ;;
        --driver=*)
            DRIVER="${1#*=}"; shift ;;
        --suite)
            [[ $# -ge 2 ]] || die "--suite requires an argument"
            SUITE="$2"; shift 2 ;;
        --suite=*)
            SUITE="${1#*=}"; shift ;;
        --test)
            [[ $# -ge 2 ]] || die "--test requires an argument"
            TEST_ID="$2"; shift 2 ;;
        --test=*)
            TEST_ID="${1#*=}"; shift ;;
        --start)
            [[ $# -ge 2 ]] || die "--start requires an argument"
            START_ID="$2"; shift 2 ;;
        --start=*)
            START_ID="${1#*=}"; shift ;;
        --duration)
            [[ $# -ge 2 ]] || die "--duration requires an argument"
            DURATION="$2"; shift 2 ;;
        --duration=*)
            DURATION="${1#*=}"; shift ;;
        --fixed)
            [[ $# -ge 2 ]] || die "--fixed requires an argument"
            FIXED_ITERS="$2"; shift 2 ;;
        --fixed=*)
            FIXED_ITERS="${1#*=}"; shift ;;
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
        --build)
            DO_BUILD=1; shift ;;
        --dir)
            [[ $# -ge 2 ]] || die "--dir requires an argument"
            VKOVERHEAD_DIR="$2"; shift 2 ;;
        --dir=*)
            VKOVERHEAD_DIR="${1#*=}"; shift ;;
        --bin)
            [[ $# -ge 2 ]] || die "--bin requires an argument"
            VKOVERHEAD_BIN="$2"; shift 2 ;;
        --bin=*)
            VKOVERHEAD_BIN="${1#*=}"; shift ;;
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
        --swiftshader-icd)
            [[ $# -ge 2 ]] || die "--swiftshader-icd requires an argument"
            SWIFTSHADER_ICD="$2"; shift 2 ;;
        --swiftshader-icd=*)
            SWIFTSHADER_ICD="${1#*=}"; shift ;;
        --timeout)
            [[ $# -ge 2 ]] || die "--timeout requires an argument"
            TIMEOUT_SEC="$2"; shift 2 ;;
        --timeout=*)
            TIMEOUT_SEC="${1#*=}"; shift ;;
        --csv)
            CSV_MODE=1; shift ;;
        --list)
            LIST_ONLY=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        --)
            shift; EXTRA_ARGS+=("$@"); break ;;
        *)
            die "Unknown argument: $1 (use --help)" ;;
    esac
done

case "$DRIVER" in
    vrooom|lavapipe|swiftshader|both|all) ;;
    *) die "Invalid --driver '$DRIVER' (expected vrooom|lavapipe|swiftshader|both|all)" ;;
esac

case "$SUITE" in
    all|draw|submit|descriptor|misc|hic) ;;
    *) die "Invalid --suite '$SUITE' (expected all|draw|submit|descriptor|misc|hic)" ;;
esac

[[ -z "$TEST_ID" ]] || require_nonneg_int "--test" "$TEST_ID"
[[ -z "$START_ID" ]] || require_nonneg_int "--start" "$START_ID"
[[ -z "$DURATION" ]] || require_pos_int "--duration" "$DURATION"
[[ -z "$FIXED_ITERS" ]] || require_pos_int "--fixed" "$FIXED_ITERS"
[[ -z "$THREADS" ]] || require_pos_int "--threads" "$THREADS"
require_nonneg_int "--timeout" "$TIMEOUT_SEC"

if [[ -n "$WAVE_WIDTH" ]]; then
    case "$WAVE_WIDTH" in
        4|16|64) ;;
        *) die "Invalid --wave-width '$WAVE_WIDTH' (expected 4|16|64)" ;;
    esac
fi

if [[ -z "$VKOVERHEAD_BIN" ]]; then
    VKOVERHEAD_BIN="$VKOVERHEAD_DIR/build/vkoverhead"
fi

build_vkoverhead() {
    if [[ ! -f "$VKOVERHEAD_DIR/meson.build" ]]; then
        require_vkoverhead "$VKOVERHEAD_DIR" "$VKOVERHEAD_BIN" "$ROOT"
    fi
    command -v meson >/dev/null 2>&1 || die "'meson' not found in PATH"
    command -v ninja >/dev/null 2>&1 || die "'ninja' not found in PATH"
    local build_dir="$VKOVERHEAD_DIR/build"
    if [[ ! -f "$build_dir/build.ninja" ]]; then
        echo "[build] Configuring vkoverhead in $build_dir ..." >&2
        meson setup "$build_dir" "$VKOVERHEAD_DIR" --buildtype=release
    fi
    echo "[build] Building vkoverhead in $build_dir ..." >&2
    ninja -C "$build_dir" vkoverhead
}

if [[ "$DO_BUILD" -eq 1 ]]; then
    build_vkoverhead
elif [[ ! -x "$VKOVERHEAD_BIN" && -f "$VKOVERHEAD_DIR/meson.build" ]]; then
    build_vkoverhead
fi

require_vkoverhead "$VKOVERHEAD_DIR" "$VKOVERHEAD_BIN" "$ROOT"

if [[ "$LIST_ONLY" -eq 1 ]]; then
    exec "$VKOVERHEAD_BIN" -list
fi

if [[ -z "$VROOOM_ICD" ]]; then
    if [[ "$DEBUG_ICD" -eq 1 ]]; then
        VROOOM_ICD="$ROOT/vrooom_icd.json"
        VROOOM_SO="$ROOT/target/debug/libvulkan_vrooom.so"
    else
        VROOOM_ICD="$ROOT/vrooom_icd_release.json"
        VROOOM_SO="$ROOT/target/release/libvulkan_vrooom.so"
    fi
    if [[ ! -f "$VROOOM_ICD" && -f "$VROOOM_SO" && -f "$ROOT/vrooom_icd.json.in" ]]; then
        sed -e "s|@LIBRARY_PATH@|$VROOOM_SO|g" \
            -e "s|@API_VERSION@|1.4.369|g" \
            "$ROOT/vrooom_icd.json.in" > "$VROOOM_ICD"
    fi
fi

if [[ "$DRIVER" == "vrooom" || "$DRIVER" == "both" || "$DRIVER" == "all" ]]; then
    [[ -f "$VROOOM_ICD" ]] || die "VROOOM ICD manifest not found: $VROOOM_ICD (run 'cargo build --workspace --release' first)"
fi
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" || "$DRIVER" == "all" ]]; then
    require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
fi
if [[ "$DRIVER" == "swiftshader" || "$DRIVER" == "all" ]]; then
    require_swiftshader_icd "$SWIFTSHADER_ICD" "$ROOT"
fi

VK_ARGS=(-nocolor -duration "$DURATION")
case "$SUITE" in
    all) ;;
    draw)       VK_ARGS+=(-draw-only) ;;
    submit)     VK_ARGS+=(-submit-only) ;;
    descriptor) VK_ARGS+=(-descriptor-only) ;;
    misc)       VK_ARGS+=(-misc-only) ;;
    hic)        VK_ARGS+=(-hic-only) ;;
esac
[[ -z "$TEST_ID" ]] || VK_ARGS+=(-test "$TEST_ID")
[[ -z "$START_ID" ]] || VK_ARGS+=(-start "$START_ID")
[[ -z "$FIXED_ITERS" ]] || VK_ARGS+=(-fixed "$FIXED_ITERS")
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    VK_ARGS+=("${EXTRA_ARGS[@]}")
fi

WORKDIR="$(mktemp -d /tmp/vrooom_vkoverhead_XXXXXX)"
trap 'rm -rf "$WORKDIR"' EXIT

run_driver() {
    local drv="$1"
    local extra_csv="$2"
    local -a env_args=()
    if [[ "$drv" == "vrooom" ]]; then
        env_args+=("VK_DRIVER_FILES=$VROOOM_ICD" "VK_ICD_FILENAMES=$VROOOM_ICD")
        [[ -z "$THREADS" ]] || env_args+=("VROOOM_THREADS=$THREADS")
        [[ -z "$WAVE_WIDTH" ]] || env_args+=("VROOOM_WAVE_WIDTH=$WAVE_WIDTH")
    elif [[ "$drv" == "swiftshader" ]]; then
        env_args+=("VK_DRIVER_FILES=$SWIFTSHADER_ICD" "VK_ICD_FILENAMES=$SWIFTSHADER_ICD")
    else
        env_args+=("VK_DRIVER_FILES=$LAVAPIPE_ICD" "VK_ICD_FILENAMES=$LAVAPIPE_ICD")
        [[ -z "$THREADS" ]] || env_args+=("LP_NUM_THREADS=$THREADS")
    fi
    local -a cmd=("$VKOVERHEAD_BIN" "${VK_ARGS[@]}")
    if [[ "$extra_csv" == "1" ]]; then
        cmd+=(-csv)
    fi
    if [[ "$drv" == "swiftshader" ]]; then
        local sw_dir="$WORKDIR/sw_run"
        mkdir -p "$sw_dir"
        write_swiftshader_ini "$sw_dir" "$THREADS"
        if [[ "$TIMEOUT_SEC" -gt 0 ]]; then
            (cd "$sw_dir" && timeout "$TIMEOUT_SEC" env "${env_args[@]}" "${cmd[@]}")
        else
            (cd "$sw_dir" && env "${env_args[@]}" "${cmd[@]}")
        fi
    else
        if [[ "$TIMEOUT_SEC" -gt 0 ]]; then
            timeout "$TIMEOUT_SEC" env "${env_args[@]}" "${cmd[@]}"
        else
            env "${env_args[@]}" "${cmd[@]}"
        fi
    fi
}

if [[ "$DRIVER" != "both" && "$DRIVER" != "all" ]]; then
    run_driver "$DRIVER" "$CSV_MODE"
    exit $?
fi

echo "=== Running vkoverhead on VROOOM (suite=$SUITE, duration=${DURATION}s) ===" >&2
v_rc=0
run_driver vrooom 1 >"$WORKDIR/vrooom.csv" || v_rc=$?
if [[ "$v_rc" -ne 0 ]]; then
    echo "WARNING: VROOOM vkoverhead exited with status $v_rc (partial results kept)" >&2
fi
echo "=== Running vkoverhead on Lavapipe (suite=$SUITE, duration=${DURATION}s) ===" >&2
l_rc=0
run_driver lavapipe 1 >"$WORKDIR/lavapipe.csv" || l_rc=$?
if [[ "$l_rc" -ne 0 ]]; then
    echo "WARNING: Lavapipe vkoverhead exited with status $l_rc (partial results kept)" >&2
fi
SWS_CSV=""
if [[ "$DRIVER" == "all" ]]; then
    echo "=== Running vkoverhead on SwiftShader (suite=$SUITE, duration=${DURATION}s) ===" >&2
    s_rc=0
    run_driver swiftshader 1 >"$WORKDIR/swiftshader.csv" || s_rc=$?
    if [[ "$s_rc" -ne 0 ]]; then
        echo "WARNING: SwiftShader vkoverhead exited with status $s_rc (partial results kept)" >&2
    fi
    SWS_CSV="$WORKDIR/swiftshader.csv"
fi

python3 - "$WORKDIR/vrooom.csv" "$WORKDIR/lavapipe.csv" "$SWS_CSV" "$CSV_MODE" <<'PYEOF'
import math
import re
import sys

vrooom_path, lvp_path, sws_path, csv_mode = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"

def parse_csv(path):
    if not path:
        return [], {}
    rows = {}
    order = []
    unit = "op/s"
    cat = "Tests"
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("|") or line.startswith("-"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            if parts[0] == "#":
                cat = parts[1]
                unit = parts[2].split()[0] if parts[2] else "op/s"
                continue
            if not re.match(r"^\d+$", parts[0]):
                continue
            tid = int(parts[0])
            name = parts[1]
            val_s = parts[2]
            try:
                val = float(val_s)
            except ValueError:
                val = None
            if tid not in rows:
                order.append(tid)
            rows[tid] = (name, val, val_s, unit, cat)
    return order, rows

v_order, v_rows = parse_csv(vrooom_path)
l_order, l_rows = parse_csv(lvp_path)
s_order, s_rows = parse_csv(sws_path)

all_ids = list(dict.fromkeys(v_order + l_order + s_order))

if sws_path:
    if csv_mode:
        print("#,test,unit,vrooom,lavapipe,swiftshader,ratio_v_over_l,ratio_v_over_s")
        for tid in all_ids:
            v, l, s = v_rows.get(tid), l_rows.get(tid), s_rows.get(tid)
            name = (v or l or s)[0]
            unit = (v or l or s)[3]
            vs = v[2] if v else "N/A"
            ls = l[2] if l else "N/A"
            ss = s[2] if s else "N/A"
            rl = f"{v[1] / l[1]:.2f}" if (v and l and v[1] is not None and l[1] is not None and l[1] > 0) else ""
            rs = f"{v[1] / s[1]:.2f}" if (v and s and v[1] is not None and s[1] is not None and s[1] > 0) else ""
            print(f"{tid},{name},{unit},{vs},{ls},{ss},{rl},{rs}")
        sys.exit(0)

    print()
    print(f"{'#':>4}  {'Test':<42} {'Unit':>6}  {'VROOOM':>11}  {'Lavapipe':>11}  {'SwiftShdr':>11}  {'V/L':>7}  {'V/S':>7}")
    print("-" * 114)
    rl_list, rs_list = [], []
    v_sup = l_sup = s_sup = 0
    for tid in all_ids:
        v, l, s = v_rows.get(tid), l_rows.get(tid), s_rows.get(tid)
        name = (v or l or s)[0]
        unit = (v or l or s)[3]
        vs = f"{v[1]:,.0f}" if (v and v[1] is not None) else (v[2] if v else "N/A")
        ls = f"{l[1]:,.0f}" if (l and l[1] is not None) else (l[2] if l else "N/A")
        ss = f"{s[1]:,.0f}" if (s and s[1] is not None) else (s[2] if s else "N/A")
        if v and v[1] is not None: v_sup += 1
        if l and l[1] is not None: l_sup += 1
        if s and s[1] is not None: s_sup += 1
        rl_s = "-"
        if v and l and v[1] is not None and l[1] is not None and l[1] > 0:
            r = v[1] / l[1]; rl_list.append(r); rl_s = f"{r:.2f}x"
        rs_s = "-"
        if v and s and v[1] is not None and s[1] is not None and s[1] > 0:
            r = v[1] / s[1]; rs_list.append(r); rs_s = f"{r:.2f}x"
        print(f"{tid:>4}  {name:<42} {unit:>6}  {vs:>11}  {ls:>11}  {ss:>11}  {rl_s:>7}  {rs_s:>7}")
    print("-" * 114)
    print(f"Supported: VROOOM {v_sup}/{len(all_ids)}, Lavapipe {l_sup}/{len(all_ids)}, SwiftShader {s_sup}/{len(all_ids)}")
    if rl_list:
        print(f"Geometric mean (VROOOM / Lavapipe)   : {math.exp(sum(math.log(r) for r in rl_list) / len(rl_list)):.2f}x ({len(rl_list)} tests)")
    if rs_list:
        print(f"Geometric mean (VROOOM / SwiftShader): {math.exp(sum(math.log(r) for r in rs_list) / len(rs_list)):.2f}x ({len(rs_list)} tests)")
    sys.exit(0)

if csv_mode:
    print("#,test,unit,vrooom,lavapipe,ratio_vrooom_over_lavapipe")
    for tid in all_ids:
        v = v_rows.get(tid)
        l = l_rows.get(tid)
        name = (v or l)[0]
        unit = (v or l)[3]
        vs = v[2] if v else "N/A"
        ls = l[2] if l else "N/A"
        if v and l and v[1] is not None and l[1] is not None and l[1] > 0:
            ratio = f"{v[1] / l[1]:.2f}"
        else:
            ratio = ""
        print(f"{tid},{name},{unit},{vs},{ls},{ratio}")
    sys.exit(0)

print()
print(f"{'#':>4}  {'Test':<46} {'Unit':>8}  {'VROOOM':>11}  {'Lavapipe':>11}  {'VROOOM/LVP':>10}")
print("-" * 98)

ratios = []
v_supported = 0
l_supported = 0
for tid in all_ids:
    v = v_rows.get(tid)
    l = l_rows.get(tid)
    name = (v or l)[0]
    unit = (v or l)[3]
    vs = f"{v[1]:,.0f}" if (v and v[1] is not None) else (v[2] if v else "N/A")
    ls = f"{l[1]:,.0f}" if (l and l[1] is not None) else (l[2] if l else "N/A")
    if v and v[1] is not None:
        v_supported += 1
    if l and l[1] is not None:
        l_supported += 1
    if v and l and v[1] is not None and l[1] is not None and l[1] > 0:
        r = v[1] / l[1]
        ratios.append(r)
        rs = f"{r:.2f}x"
    else:
        rs = "-"
    print(f"{tid:>4}  {name:<46} {unit:>8}  {vs:>11}  {ls:>11}  {rs:>10}")

print("-" * 98)
if ratios:
    geomean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    print(f"Comparable tests: {len(ratios)} (VROOOM supported: {v_supported}/{len(all_ids)}, Lavapipe supported: {l_supported}/{len(all_ids)})")
    print(f"Geometric mean (VROOOM / Lavapipe): {geomean:.2f}x")
else:
    print(f"VROOOM supported: {v_supported}/{len(all_ids)}, Lavapipe supported: {l_supported}/{len(all_ids)}")
PYEOF
