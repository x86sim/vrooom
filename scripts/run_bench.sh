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

# Vulkan 1.3 Microbenchmark Suite Runner: VROOOM vs. ToT Mesa Lavapipe / SwiftShader.
#
# Usage:
#   ./scripts/run_bench.sh [options]
#
# Options:
#   --driver vrooom|lavapipe|swiftshader|both|all
#                                   Driver(s) to benchmark (default: both)
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --threads <N>                   Set VROOOM_THREADS, LP_NUM_THREADS, SwiftShader ThreadCount
#   --filter <pat>                  Run only benchmarks matching substring <pat>
#   --iters <N>                     Timed iterations per benchmark (default: 5)
#   --warmup <N>                    Warmup iterations per benchmark (default: 1)
#   --size <W>                      Offscreen framebuffer size WxW (default: 1024)
#   --debug-icd                     Use vrooom_icd.json instead of vrooom_icd_release.json
#   --vrooom-icd <path>             Override VROOOM ICD manifest path
#   --lavapipe-icd <path>           Override Lavapipe ICD manifest path
#   --swiftshader-icd <path>        Override SwiftShader ICD manifest path
#   --json                          Emit JSON output
#   --list                          List available benchmarks and exit
#   -h, --help                      Show this help message
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

DRIVER="both"
WAVE_WIDTH=""
THREADS=""
FILTER=""
ITERS=5
WARMUP=1
SIZE=1024
DEBUG_ICD=0
VROOOM_ICD="${VROOOM_ICD:-}"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
SWIFTSHADER_ICD="${SWIFTSHADER_ICD:-$(default_swiftshader_icd "$ROOT")}"
JSON_MODE=0
LIST_ONLY=0

usage() {
    sed -n '17,37p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 2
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
        --wave-width)
            [[ $# -ge 2 ]] || die "--wave-width requires an argument"
            WAVE_WIDTH="$2"; shift 2 ;;
        --wave-width=*)
            WAVE_WIDTH="${1#*=}"; shift ;;
        --threads)
            [[ $# -ge 2 ]] || die "--threads requires an argument"
            THREADS="$2"; shift 2 ;;
        --threads=*)
            THREADS="${1#*=}"; shift ;;
        --filter)
            [[ $# -ge 2 ]] || die "--filter requires an argument"
            FILTER="$2"; shift 2 ;;
        --filter=*)
            FILTER="${1#*=}"; shift ;;
        --iters)
            [[ $# -ge 2 ]] || die "--iters requires an argument"
            ITERS="$2"; shift 2 ;;
        --iters=*)
            ITERS="${1#*=}"; shift ;;
        --warmup)
            [[ $# -ge 2 ]] || die "--warmup requires an argument"
            WARMUP="$2"; shift 2 ;;
        --warmup=*)
            WARMUP="${1#*=}"; shift ;;
        --size)
            [[ $# -ge 2 ]] || die "--size requires an argument"
            SIZE="$2"; shift 2 ;;
        --size=*)
            SIZE="${1#*=}"; shift ;;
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
        --json)
            JSON_MODE=1; shift ;;
        --list)
            LIST_ONLY=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            die "Unknown argument: $1 (use --help)" ;;
    esac
done

case "$DRIVER" in
    vrooom|lavapipe|swiftshader|both|all) ;;
    *) die "Invalid --driver '$DRIVER' (expected vrooom|lavapipe|swiftshader|both|all)" ;;
esac

if [[ -n "$WAVE_WIDTH" ]]; then
    case "$WAVE_WIDTH" in
        4|16|64) ;;
        *) die "Invalid --wave-width '$WAVE_WIDTH' (expected 4|16|64)" ;;
    esac
fi

[[ -n "$THREADS" ]] && require_pos_int "--threads" "$THREADS"
require_pos_int "--iters" "$ITERS"
[[ "$WARMUP" =~ ^[0-9]+$ ]] || die "--warmup requires a non-negative integer (got '$WARMUP')"
require_pos_int "--size" "$SIZE"

if [[ -z "$VROOOM_ICD" ]]; then
    if [[ "$DEBUG_ICD" -eq 1 ]]; then
        VROOOM_ICD="$ROOT/vrooom_icd.json"
    else
        VROOOM_ICD="$ROOT/vrooom_icd_release.json"
    fi
fi

command -v gcc >/dev/null 2>&1 || die "'gcc' not found in PATH"
command -v glslangValidator >/dev/null 2>&1 || die "'glslangValidator' not found in PATH"

SRC="$ROOT/tests/bench_suite.c"
[[ -f "$SRC" ]] || die "Benchmark source not found: $SRC"

BIN="/tmp/vrooom_bench_suite"
if [[ ! -x "$BIN" || "$SRC" -nt "$BIN" ]]; then
    TMP_BIN="/tmp/vrooom_bench_suite.$$"
    CC_INC=()
    if [[ -f "$ROOT/third_party/Vulkan-Headers/include/vulkan/vulkan.h" ]]; then
        CC_INC+=("-I$ROOT/third_party/Vulkan-Headers/include")
    fi
    if ! gcc -O2 -Wall -Wextra -Werror "${CC_INC[@]}" "$SRC" -lvulkan -lm -o "$TMP_BIN"; then
        if [[ ${#CC_INC[@]} -eq 0 ]]; then
            echo "HINT: If system Vulkan headers are older than 1.4, run:" >&2
            echo "      git submodule update --init --depth 1 third_party/Vulkan-Headers" >&2
        fi
        exit 1
    fi
    mv -f "$TMP_BIN" "$BIN"
fi

if [[ "$LIST_ONLY" -eq 1 ]]; then
    exec "$BIN" --list
fi

if [[ "$DRIVER" == "vrooom" || "$DRIVER" == "both" || "$DRIVER" == "all" ]]; then
    [[ -f "$VROOOM_ICD" ]] || die "VROOOM ICD manifest not found: $VROOOM_ICD"
fi
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" || "$DRIVER" == "all" ]]; then
    require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
fi
if [[ "$DRIVER" == "swiftshader" || "$DRIVER" == "all" ]]; then
    require_swiftshader_icd "$SWIFTSHADER_ICD" "$ROOT"
fi

WORKDIR="$(mktemp -d /tmp/vrooom_bench_XXXXXX)"
trap 'rm -rf "$WORKDIR"' EXIT
SPV_DIR="$WORKDIR/spv"
mkdir -p "$SPV_DIR"

COMMON_ARGS=(
    --iters "$ITERS"
    --warmup "$WARMUP"
    --size "$SIZE"
    --spv-dir "$SPV_DIR"
)
if [[ -n "$FILTER" ]]; then
    COMMON_ARGS+=(--filter "$FILTER")
fi

run_for_driver() {
    local drv="$1"
    shift
    local icd
    local env_args=()
    if [[ "$drv" == "vrooom" ]]; then
        icd="$VROOOM_ICD"
        [[ -n "$WAVE_WIDTH" ]] && env_args+=("VROOOM_WAVE_WIDTH=$WAVE_WIDTH")
        [[ -n "$THREADS" ]] && env_args+=("VROOOM_THREADS=$THREADS")
    elif [[ "$drv" == "swiftshader" ]]; then
        icd="$SWIFTSHADER_ICD"
    else
        icd="$LAVAPIPE_ICD"
        [[ -n "$THREADS" ]] && env_args+=("LP_NUM_THREADS=$THREADS")
    fi
    env_args+=(
        "VK_DRIVER_FILES=$icd"
        "VK_ICD_FILENAMES=$icd"
        "VK_LOADER_DEBUG=${VK_LOADER_DEBUG:-warn,error}"
    )
    if [[ "$drv" == "swiftshader" ]]; then
        local sw_dir="$WORKDIR/sw_run"
        mkdir -p "$sw_dir"
        write_swiftshader_ini "$sw_dir" "$THREADS"
        (cd "$sw_dir" && env "${env_args[@]}" "$BIN" "${COMMON_ARGS[@]}" "$@")
    else
        env "${env_args[@]}" "$BIN" "${COMMON_ARGS[@]}" "$@"
    fi
}

if [[ "$DRIVER" != "both" && "$DRIVER" != "all" ]]; then
    if [[ "$JSON_MODE" -eq 1 ]]; then
        run_for_driver "$DRIVER" --json
    else
        run_for_driver "$DRIVER"
    fi
    exit 0
fi

# --driver both|all: run comparison drivers and render side-by-side table.
echo "[run_bench] Running Lavapipe    (ICD: $LAVAPIPE_ICD${THREADS:+, LP_NUM_THREADS=$THREADS}) ..." >&2
run_for_driver lavapipe --json > "$WORKDIR/lavapipe.json"

SW_JSON=""
if [[ "$DRIVER" == "all" ]]; then
    echo "[run_bench] Running SwiftShader (ICD: $SWIFTSHADER_ICD${THREADS:+, ThreadCount=$THREADS}) ..." >&2
    run_for_driver swiftshader --json > "$WORKDIR/swiftshader.json"
    SW_JSON="$WORKDIR/swiftshader.json"
fi

echo "[run_bench] Running VROOOM      (ICD: $VROOOM_ICD${WAVE_WIDTH:+, wave=$WAVE_WIDTH}${THREADS:+, threads=$THREADS}) ..." >&2
run_for_driver vrooom --json > "$WORKDIR/vrooom.json"

if [[ "$JSON_MODE" -eq 1 ]]; then
    python3 - "$WORKDIR/lavapipe.json" "$WORKDIR/vrooom.json" "$SW_JSON" <<'PYEOF'
import json, sys
out = {"lavapipe": json.load(open(sys.argv[1])), "vrooom": json.load(open(sys.argv[2]))}
if sys.argv[3]:
    out["swiftshader"] = json.load(open(sys.argv[3]))
print(json.dumps(out, indent=2))
PYEOF
    exit 0
fi

if [[ -n "$SW_JSON" ]]; then
    python3 - "$WORKDIR/lavapipe.json" "$SW_JSON" "$WORKDIR/vrooom.json" "$WAVE_WIDTH" "$THREADS" <<'PYEOF'
import json, math, sys

lvp = json.load(open(sys.argv[1]))
sws = json.load(open(sys.argv[2]))
vrm = json.load(open(sys.argv[3]))
wave_width, threads = sys.argv[4:6]

lvp_map = {b["name"]: b for b in lvp["benchmarks"]}
sws_map = {b["name"]: b for b in sws["benchmarks"]}
vrm_map = {b["name"]: b for b in vrm["benchmarks"]}
names = [b["name"] for b in lvp["benchmarks"]]

cfg_parts = [f"{lvp['size']}x{lvp['size']} RGBA8+D32F", f"warmup={lvp['warmup']}", f"iters={lvp['iters']}"]
if wave_width:
    cfg_parts.append(f"VROOOM_WAVE_WIDTH={wave_width}")
if threads:
    cfg_parts.append(f"threads={threads}")

print("=" * 114)
print("VROOOM vs. Lavapipe vs. SwiftShader Microbenchmark Comparison")
print("=" * 114)
print(f"Lavapipe    : {lvp['device']}")
print(f"SwiftShader : {sws['device']}")
print(f"VROOOM      : {vrm['device']}")
print(f"Config      : {' | '.join(cfg_parts)}")
print()
hdr = (
    f"{'Benchmark':<30} | {'VRM ms':>8} | {'LVP ms':>8} | {'SWS ms':>8} | "
    f"{'L/V Spd':>8} | {'S/V Spd':>8} | {'Pixel (L/S)'}"
)
sep = (
    "-" * 31 + "+" + "-" * 10 + "+" + "-" * 10 + "+" + "-" * 10 + "+" +
    "-" * 10 + "+" + "-" * 10 + "+" + "-" * 17
)
print(hdr)
print(sep)

lv_by_fam, sv_by_fam = {}, {}
lv_all, sv_all = [], []
prev_fam = None

def pix_status(ref, v):
    if ref["checksum"] == v["checksum"]:
        return "EXACT"
    max_d = max(abs(a - b) for a, b in zip(ref["avg_rgba"], v["avg_rgba"]))
    if max_d <= 1.5 and ref["nonzero_pixels"] > 0 and v["nonzero_pixels"] > 0:
        return "~OK"
    return f"DIFF({max_d:.0f})"

for name in names:
    lb, sb, vb = lvp_map.get(name), sws_map.get(name), vrm_map.get(name)
    if not (lb and sb and vb):
        continue
    fam = lb["family"]
    if prev_fam is not None and fam != prev_fam:
        print(sep)
    prev_fam = fam
    lms, sms, vms = max(lb["median_ms"], 1e-6), max(sb["median_ms"], 1e-6), max(vb["median_ms"], 1e-6)
    lv_spd = lms / vms
    sv_spd = sms / vms
    lv_by_fam.setdefault(fam, []).append(lv_spd)
    sv_by_fam.setdefault(fam, []).append(sv_spd)
    lv_all.append(lv_spd)
    sv_all.append(sv_spd)
    pm = f"{pix_status(lb, vb)}/{pix_status(sb, vb)}"
    print(f"{name:<30} | {vb['median_ms']:8.3f} | {lb['median_ms']:8.3f} | {sb['median_ms']:8.3f} | {lv_spd:7.2f}x | {sv_spd:7.2f}x | {pm}")

def geomean(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else 0.0

print(sep)
for fam in lv_by_fam:
    print(f"{'GEOMEAN (' + fam + ')':<30} | {'':>8} | {'':>8} | {'':>8} | {geomean(lv_by_fam[fam]):7.2f}x | {geomean(sv_by_fam[fam]):7.2f}x |")
if len(lv_by_fam) > 1:
    print(f"{'GEOMEAN (overall)':<30} | {'':>8} | {'':>8} | {'':>8} | {geomean(lv_all):7.2f}x | {geomean(sv_all):7.2f}x |")
print()
print("Speedup = Ref_ms / VROOOM_ms (>1.00x means VROOOM is faster).")
PYEOF
    exit 0
fi

python3 - "$WORKDIR/lavapipe.json" "$WORKDIR/vrooom.json" "$WAVE_WIDTH" "$THREADS" <<'PYEOF'
import json, math, sys

lvp = json.load(open(sys.argv[1]))
vrm = json.load(open(sys.argv[2]))
wave_width, threads = sys.argv[3:5]

lvp_map = {b["name"]: b for b in lvp["benchmarks"]}
vrm_map = {b["name"]: b for b in vrm["benchmarks"]}
names = [b["name"] for b in lvp["benchmarks"]]

cfg_parts = [f"{lvp['size']}x{lvp['size']} RGBA8+D32F", f"warmup={lvp['warmup']}", f"iters={lvp['iters']}"]
if wave_width:
    cfg_parts.append(f"VROOOM_WAVE_WIDTH={wave_width}")
if threads:
    cfg_parts.append(f"threads={threads}")

print("=" * 124)
print("VROOOM vs. Lavapipe Microbenchmark Comparison")
print("=" * 124)
print(f"Lavapipe : {lvp['device']}")
print(f"VROOOM   : {vrm['device']}")
print(f"Config   : {' | '.join(cfg_parts)}")
print()
hdr = (
    f"{'Benchmark':<30} | {'LVP ms':>8} | {'VRM ms':>8} | {'L/V Spd':>8} | "
    f"{'LVP MPix/s':>10} | {'VRM MPix/s':>10} | {'LVP MTri/s':>10} | {'VRM MTri/s':>10} | {'Pixel Match'}"
)
sep = (
    "-" * 31 + "+" + "-" * 10 + "+" + "-" * 10 + "+" + "-" * 10 + "+" +
    "-" * 12 + "+" + "-" * 12 + "+" + "-" * 12 + "+" + "-" * 12 + "+" + "-" * 15
)
print(hdr)
print(sep)

ratios_by_family = {}
all_ratios = []
prev_fam = None
exact_matches = 0
near_matches = 0
mismatches = 0

for name in names:
    lb = lvp_map[name]
    vb = vrm_map.get(name)
    if vb is None:
        continue
    fam = lb["family"]
    if prev_fam is not None and fam != prev_fam:
        print(sep)
    prev_fam = fam

    lms = max(lb["median_ms"], 1e-6)
    vms = max(vb["median_ms"], 1e-6)
    spd = lms / vms  # >1.0x means VROOOM is faster than Lavapipe
    ratios_by_family.setdefault(fam, []).append(spd)
    all_ratios.append(spd)

    if lb["checksum"] == vb["checksum"]:
        match_str = f"EXACT ({lb['checksum']})"
        exact_matches += 1
    else:
        max_d = max(abs(a - b) for a, b in zip(lb["avg_rgba"], vb["avg_rgba"]))
        if max_d <= 1.5 and lb["nonzero_pixels"] > 0 and vb["nonzero_pixels"] > 0:
            match_str = f"~OK (d={max_d:.2f})"
            near_matches += 1
        else:
            match_str = f"DIFF (d={max_d:.1f})"
            mismatches += 1

    print(
        f"{name:<30} | {lb['median_ms']:8.3f} | {vb['median_ms']:8.3f} | {spd:7.2f}x | "
        f"{lb['mpix_s']:10.2f} | {vb['mpix_s']:10.2f} | {lb['mtris_s']:10.3f} | {vb['mtris_s']:10.3f} | {match_str}"
    )

def geomean(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else 0.0

print(sep)
for fam, vals in ratios_by_family.items():
    print(f"{'GEOMEAN (' + fam + ')':<30} | {'':>8} | {'':>8} | {geomean(vals):7.2f}x |")
if len(ratios_by_family) > 1:
    print(f"{'GEOMEAN (overall)':<30} | {'':>8} | {'':>8} | {geomean(all_ratios):7.2f}x |")

print()
print(f"Speedup = Lavapipe_ms / VROOOM_ms (>1.00x means VROOOM is faster).")
print(f"Pixel verification: {exact_matches} exact, {near_matches} near-match (<=1.5 LSB avg), {mismatches} diff.")
if "fill_depth_hiz_front2back_64" in lvp_map and "fill_depth_back2front_64" in lvp_map:
    lf, lb = lvp_map["fill_depth_hiz_front2back_64"], lvp_map["fill_depth_back2front_64"]
    vf, vb = vrm_map["fill_depth_hiz_front2back_64"], vrm_map["fill_depth_back2front_64"]
    print(
        f"Hi-Z front2back vs back2front: "
        f"Lavapipe {lb['median_ms']/max(lf['median_ms'],1e-6):.2f}x ({'OK' if lf['checksum']==lb['checksum'] else 'MISMATCH'}), "
        f"VROOOM {vb['median_ms']/max(vf['median_ms'],1e-6):.2f}x ({'OK' if vf['checksum']==vb['checksum'] else 'MISMATCH'})"
    )
PYEOF
