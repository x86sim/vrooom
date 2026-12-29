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

# Parallel Khronos Vulkan CTS (VK-GL-CTS / deqp-vk) mustpass runner for VROOOM
# and Mesa Lavapipe.
#
# Usage:
#   ./scripts/run_cts.sh [options]
#
# Options:
#   --driver vrooom|lavapipe|swiftshader
#                                   Vulkan ICD to test (default: vrooom)
#   --stride <N>                    Sample 1-in-N cases per mustpass file (default: 100; 1 = full run)
#   --category <name>               Restrict to mustpass category (repeatable, e.g. api, image, glsl)
#   --caselist <path>               Run an explicit caselist file instead of vk-default mustpass
#   --pattern <glob>                Filter sampled cases by substring/fnmatch pattern
#   --workers <N>                   Parallel deqp-vk processes (default: min(max(nproc/4, 4), 36))
#   --threads <N>                   VROOOM_THREADS / LP_NUM_THREADS per worker (default: 2)
#   --batch-size <N>                Test cases per deqp-vk batch (default: 150)
#   --timeout <secs>                Timeout per batch in seconds (default: 60)
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --build                         Fetch sources (if needed) and build ../VK-GL-CTS deqp-vk
#   --dir <path>                    Override VK-GL-CTS repo directory (default: ../VK-GL-CTS)
#   --bin <path>                    Override deqp-vk binary path
#   --debug-icd                     Use vrooom_icd.json instead of vrooom_icd_release.json
#   --vrooom-icd <path>             Override VROOOM ICD manifest path
#   --lavapipe-icd <path>           Override Lavapipe ICD manifest path
#   --swiftshader-icd <path>        Override SwiftShader ICD manifest path
#   --fail-log <path>               Write detailed failure list to <path>
#   -h, --help                      Show this help message
#
# Examples:
#   ./scripts/run_cts.sh --stride 100
#   ./scripts/run_cts.sh --category spirv-assembly --stride 10
#   ./scripts/run_cts.sh --build --stride 100 --fail-log /tmp/cts_fails.txt
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"

NPROC="$(nproc 2>/dev/null || echo 16)"
DEFAULT_WORKERS=$(( NPROC / 4 ))
(( DEFAULT_WORKERS < 4 )) && DEFAULT_WORKERS=4
(( DEFAULT_WORKERS > 36 )) && DEFAULT_WORKERS=36

DRIVER="vrooom"
STRIDE="100"
CATEGORIES=()
CASELIST=""
PATTERN=""
WORKERS="$DEFAULT_WORKERS"
THREADS="2"
BATCH_SIZE="150"
TIMEOUT_SEC="60"
WAVE_WIDTH=""
DO_BUILD=0
CTS_DIR="${VK_GL_CTS_DIR:-}"
DEQP_BIN="${DEQP_BIN:-}"
DEBUG_ICD=0
VROOOM_ICD="${VROOOM_ICD:-}"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
SWIFTSHADER_ICD="${SWIFTSHADER_ICD:-$(default_swiftshader_icd "$ROOT")}"
FAIL_LOG=""

usage() {
    sed -n '17,48p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --driver)       DRIVER="$2"; shift 2 ;;
        --driver=*)     DRIVER="${1#*=}"; shift ;;
        --stride)       STRIDE="$2"; shift 2 ;;
        --stride=*)     STRIDE="${1#*=}"; shift ;;
        --category|-c)  CATEGORIES+=("$2"); shift 2 ;;
        --category=*)   CATEGORIES+=("${1#*=}"); shift ;;
        --caselist)     CASELIST="$2"; shift 2 ;;
        --caselist=*)   CASELIST="${1#*=}"; shift ;;
        --pattern)      PATTERN="$2"; shift 2 ;;
        --pattern=*)    PATTERN="${1#*=}"; shift ;;
        --workers|-j)   WORKERS="$2"; shift 2 ;;
        --workers=*)    WORKERS="${1#*=}"; shift ;;
        --threads)      THREADS="$2"; shift 2 ;;
        --threads=*)    THREADS="${1#*=}"; shift ;;
        --batch-size)   BATCH_SIZE="$2"; shift 2 ;;
        --batch-size=*) BATCH_SIZE="${1#*=}"; shift ;;
        --timeout)      TIMEOUT_SEC="$2"; shift 2 ;;
        --timeout=*)    TIMEOUT_SEC="${1#*=}"; shift ;;
        --wave-width)   WAVE_WIDTH="$2"; shift 2 ;;
        --wave-width=*) WAVE_WIDTH="${1#*=}"; shift ;;
        --build)        DO_BUILD=1; shift ;;
        --dir)          CTS_DIR="$2"; shift 2 ;;
        --dir=*)        CTS_DIR="${1#*=}"; shift ;;
        --bin)          DEQP_BIN="$2"; shift 2 ;;
        --bin=*)        DEQP_BIN="${1#*=}"; shift ;;
        --debug-icd)    DEBUG_ICD=1; shift ;;
        --vrooom-icd)   VROOOM_ICD="$2"; shift 2 ;;
        --vrooom-icd=*) VROOOM_ICD="${1#*=}"; shift ;;
        --lavapipe-icd) LAVAPIPE_ICD="$2"; shift 2 ;;
        --lavapipe-icd=*) LAVAPIPE_ICD="${1#*=}"; shift ;;
        --swiftshader-icd) SWIFTSHADER_ICD="$2"; shift 2 ;;
        --swiftshader-icd=*) SWIFTSHADER_ICD="${1#*=}"; shift ;;
        --fail-log)     FAIL_LOG="$2"; shift 2 ;;
        --fail-log=*)   FAIL_LOG="${1#*=}"; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              die "Unknown argument: $1 (see --help)" ;;
    esac
done

case "$DRIVER" in
    vrooom|lavapipe|swiftshader) ;;
    *) die "--driver must be vrooom, lavapipe, or swiftshader" ;;
esac

if [[ -z "$CTS_DIR" ]]; then
    if [[ -d "$ROOT/../VK-GL-CTS" ]]; then
        CTS_DIR="$ROOT/../VK-GL-CTS"
    else
        CTS_DIR="$ROOT/third_party/VK-GL-CTS"
    fi
fi

if [[ "$DO_BUILD" -eq 1 ]]; then
    [[ -d "$CTS_DIR" ]] || die "VK-GL-CTS repo not found at $CTS_DIR"
    if [[ ! -d "$CTS_DIR/external/glslang/src" ]]; then
        (cd "$CTS_DIR" && python3 external/fetch_sources.py)
    fi
    local_ccache=()
    if command -v ccache >/dev/null 2>&1; then
        local_ccache=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
    fi
    cmake -G Ninja -S "$CTS_DIR" -B "$CTS_DIR/build" \
        -DCMAKE_BUILD_TYPE=Release -DDEQP_TARGET=default "${local_ccache[@]}"
    ninja -C "$CTS_DIR/build" -j"$(nproc)" deqp-vk
fi

if [[ -z "$DEQP_BIN" ]]; then
    if [[ -x "$CTS_DIR/build/external/vulkancts/modules/vulkan/deqp-vk" ]]; then
        DEQP_BIN="$CTS_DIR/build/external/vulkancts/modules/vulkan/deqp-vk"
    elif [[ -x "$ROOT/target/deqp-build/external/vulkancts/modules/vulkan/deqp-vk" ]]; then
        DEQP_BIN="$ROOT/target/deqp-build/external/vulkancts/modules/vulkan/deqp-vk"
    else
        DEQP_BIN="$CTS_DIR/build/external/vulkancts/modules/vulkan/deqp-vk"
    fi
fi

require_vk_gl_cts "$CTS_DIR" "$DEQP_BIN" "$ROOT"

ensure_vrooom_icd() {
    if [[ -n "$VROOOM_ICD" ]]; then
        [[ -f "$VROOOM_ICD" ]] || die "VROOOM ICD manifest not found: $VROOOM_ICD"
        return 0
    fi
    if [[ "$DEBUG_ICD" -eq 1 ]]; then
        VROOOM_ICD="$ROOT/vrooom_icd.json"
        local lib="$ROOT/target/debug/libvulkan_vrooom.so"
        [[ -f "$lib" ]] || cargo build --manifest-path "$ROOT/Cargo.toml" -p vrooom-icd
        sed -e "s|@LIBRARY_PATH@|$lib|g" -e "s|@API_VERSION@|1.4.369|g" \
            "$ROOT/vrooom_icd.json.in" > "$VROOOM_ICD"
    else
        VROOOM_ICD="$ROOT/vrooom_icd_release.json"
        local lib="$ROOT/target/release/libvulkan_vrooom.so"
        [[ -f "$lib" ]] || cargo build --manifest-path "$ROOT/Cargo.toml" --release -p vrooom-icd
        sed -e "s|@LIBRARY_PATH@|$lib|g" -e "s|@API_VERSION@|1.4.369|g" \
            "$ROOT/vrooom_icd.json.in" > "$VROOOM_ICD"
    fi
}

ICD_JSON=""
if [[ "$DRIVER" == "vrooom" ]]; then
    ensure_vrooom_icd
    ICD_JSON="$VROOOM_ICD"
elif [[ "$DRIVER" == "swiftshader" ]]; then
    require_swiftshader_icd "$SWIFTSHADER_ICD" "$ROOT"
    ICD_JSON="$SWIFTSHADER_ICD"
else
    require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
    ICD_JSON="$LAVAPIPE_ICD"
fi

MUSTPASS_DIR="$CTS_DIR/external/vulkancts/mustpass/main/vk-default"
CATS_JOINED="$(IFS=,; echo "${CATEGORIES[*]:-}")"

exec python3 - "$DEQP_BIN" "$MUSTPASS_DIR" "$ICD_JSON" "$DRIVER" \
    "$STRIDE" "$CATS_JOINED" "$CASELIST" "$PATTERN" \
    "$WORKERS" "$THREADS" "$BATCH_SIZE" "$TIMEOUT_SEC" "$WAVE_WIDTH" "$FAIL_LOG" <<'PY'
import collections, concurrent.futures, fnmatch, glob, os, re, sys, subprocess, tempfile, time

(
    deqp_bin, mustpass_dir, icd_json, driver,
    stride_s, cats_s, caselist, pattern,
    workers_s, threads_s, batch_s, timeout_s, wave_width, fail_log,
) = sys.argv[1:15]

stride = max(1, int(stride_s))
workers = max(1, int(workers_s))
threads = max(1, int(threads_s))
batch_size = max(1, int(batch_s))
batch_timeout = max(5, int(timeout_s))
cats_filter = set(c for c in cats_s.split(",") if c)
deqp_dir = os.path.dirname(os.path.abspath(deqp_bin))

def matches_pattern(tc):
    if not pattern:
        return True
    if any(ch in pattern for ch in "*?["):
        return fnmatch.fnmatchcase(tc, pattern)
    return pattern in tc

cat_cases = collections.defaultdict(list)
if caselist:
    with open(caselist, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            tc = line.strip()
            if not tc or tc.startswith("#"):
                continue
            if i % stride == 0 and matches_pattern(tc):
                parts = tc.split(".")
                cat = parts[1] if len(parts) > 1 else "custom"
                cat_cases[cat].append(tc)
else:
    for path in sorted(glob.glob(os.path.join(mustpass_dir, "**", "*.txt"), recursive=True)):
        rel = os.path.relpath(path, mustpass_dir)
        cat = rel.split(os.sep)[0].replace(".txt", "")
        if cats_filter and cat not in cats_filter:
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                tc = line.strip()
                if not tc or tc.startswith("#"):
                    continue
                if i % stride == 0 and matches_pattern(tc):
                    cat_cases[cat].append(tc)

total_sampled = sum(len(v) for v in cat_cases.values())
if total_sampled == 0:
    print("No CTS cases matched the selection.", file=sys.stderr)
    sys.exit(1)

batches = []
for cat, cases in sorted(cat_cases.items()):
    for b0 in range(0, len(cases), batch_size):
        batches.append((cat, cases[b0:b0 + batch_size]))

print(
    f"[run_cts] driver={driver} cases={total_sampled:,} categories={len(cat_cases)} "
    f"batches={len(batches)} workers={workers} threads={threads} stride={stride}"
)

env_base = os.environ.copy()
env_base["VK_ICD_FILENAMES"] = icd_json
env_base["VK_DRIVER_FILES"] = icd_json
if driver == "vrooom":
    env_base["VROOOM_THREADS"] = str(threads)
    if wave_width:
        env_base["VROOOM_WAVE_WIDTH"] = wave_width
elif driver == "lavapipe":
    env_base["LP_NUM_THREADS"] = str(threads)

RE_CASE = re.compile(r"^Test case '([^']+)'\.\.")
PASS_RESULTS = ("Pass", "QualityWarning", "CompatibilityWarning", "CapabilityWarning")
SKIP_RESULTS = ("NotSupported", "Waiver")
FAIL_RESULTS = ("Fail", "InternalError", "ResourceError", "DeviceLost")
RE_RES = re.compile(
    r"^\s+(" + "|".join(PASS_RESULTS + SKIP_RESULTS + FAIL_RESULTS + ("Crash", "Timeout"))
    + r")(?=\s|$)\s*(\(.*\))?"
)

def run_batch(args):
    cat, cases = args
    with tempfile.TemporaryDirectory(prefix="vrooom_cts_") as td:
        cf = os.path.join(td, "cases.txt")
        qpa = os.path.join(td, "out.qpa")
        with open(cf, "w") as f:
            f.write("\n".join(cases) + "\n")
        cmd = [
            deqp_bin,
            "--deqp-caselist-file=" + cf,
            "--deqp-log-filename=" + qpa,
            "--deqp-log-images=disable",
            "--deqp-log-shader-sources=disable",
            "--deqp-log-flush=disable",
            "--deqp-surface-type=fbo",
        ]
        run_cwd = deqp_dir
        if driver == "swiftshader":
            with open(os.path.join(td, "SwiftShader.ini"), "w") as f:
                f.write(f"[Processor]\nThreadCount={threads}\n")
            vk_assets = os.path.join(deqp_dir, "vulkan")
            if os.path.exists(vk_assets):
                os.symlink(vk_assets, os.path.join(td, "vulkan"))
            run_cwd = td
        timed_out = False
        rc = 0
        try:
            p = subprocess.run(
                cmd, cwd=run_cwd, env=env_base, capture_output=True, text=True, timeout=batch_timeout
            )
            out = p.stdout
            rc = p.returncode
        except subprocess.TimeoutExpired as e:
            timed_out = True
            out = e.stdout.decode("utf-8", errors="ignore") if isinstance(e.stdout, bytes) else (e.stdout or "")
            rc = -9

        counts = collections.Counter()
        fails = []
        cur_case = None
        remaining = collections.Counter(cases)
        for line in out.splitlines():
            m = RE_CASE.match(line)
            if m:
                cur_case = m.group(1)
                continue
            if cur_case in remaining:
                m2 = RE_RES.match(line)
                if m2:
                    st = m2.group(1)
                    reason = (m2.group(2) or "").strip()
                    remaining[cur_case] -= 1
                    if remaining[cur_case] == 0:
                        del remaining[cur_case]
                    counts[st] += 1
                    if st not in PASS_RESULTS + SKIP_RESULTS:
                        fails.append((cur_case, st, reason))
                    cur_case = None
        unfinished = cur_case if cur_case in remaining else next(iter(remaining), cases[-1])
        if timed_out:
            counts["Timeout"] += 1
            fails.append((unfinished, "Timeout", f"batch>{batch_timeout}s"))
            if unfinished in remaining:
                remaining[unfinished] -= 1
                if remaining[unfinished] == 0:
                    del remaining[unfinished]
            for tc in remaining.elements():
                counts["Incomplete"] += 1
                fails.append((tc, "Incomplete", "skipped after batch timeout"))
        elif rc < 0 or (rc != 0 and (remaining or not fails)):
            counts["Crash"] += 1
            reason = f"rc={rc}" if remaining else f"rc={rc} after all results"
            fails.append((unfinished, "Crash", reason))
            if unfinished in remaining:
                remaining[unfinished] -= 1
                if remaining[unfinished] == 0:
                    del remaining[unfinished]
            for tc in remaining.elements():
                counts["Incomplete"] += 1
                fails.append((tc, "Incomplete", "skipped after batch crash"))
        else:
            for tc in remaining.elements():
                counts["Incomplete"] += 1
                fails.append((tc, "Incomplete", "no result reported"))
        return cat, counts, fails

t0 = time.monotonic()
cat_totals = collections.defaultdict(collections.Counter)
cat_fails = collections.defaultdict(list)

with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    for cat, counts, fails in ex.map(run_batch, batches):
        cat_totals[cat].update(counts)
        if fails:
            cat_fails[cat].extend(fails)

wall = time.monotonic() - t0
if fail_log:
    with open(fail_log, "w") as f:
        for cat in sorted(cat_fails):
            f.write(f"\n=== {cat} ({len(cat_fails[cat])} failures/crashes/timeouts) ===\n")
            for tc, st, reason in cat_fails[cat]:
                f.write(f"  [{st}] {tc}  {reason}\n")

print(f"\nCompleted in {wall:.1f}s" + (f" | Fail log: {fail_log}" if fail_log else "") + "\n")
print(f"{'Category':<28} | {'Pass':>6} | {'Fail':>5} | {'Crash':>5} | {'T/O':>4} | {'NotSup':>6} | {'Waived':>6} | {'Pass%':>6}")
print("-" * 89)
gp = gf = gc = gt = gn = gw = 0
for cat in sorted(cat_totals):
    c = cat_totals[cat]
    ps = sum(c[status] for status in PASS_RESULTS)
    fl = sum(c[status] for status in FAIL_RESULTS) + c["Incomplete"]
    cr = c["Crash"]
    to = c["Timeout"]
    ns = c["NotSupported"]
    wa = c["Waiver"]
    gp += ps; gf += fl; gc += cr; gt += to; gn += ns; gw += wa
    denom = ps + fl + cr + to
    pct = f"{100.0 * ps / denom:5.1f}%" if denom > 0 else "  n/a "
    mark = "" if (fl + cr + to) == 0 else "  <--"
    print(f"{cat:<28} | {ps:>6} | {fl:>5} | {cr:>5} | {to:>4} | {ns:>6} | {wa:>6} | {pct}{mark}")
print("-" * 89)
gdenom = gp + gf + gc + gt
gpct = f"{100.0 * gp / gdenom:5.1f}%" if gdenom > 0 else "  n/a "
print(f"{'TOTAL':<28} | {gp:>6} | {gf:>5} | {gc:>5} | {gt:>4} | {gn:>6} | {gw:>6} | {gpct}")

if cat_fails:
    pref_cnt = collections.Counter()
    for flist in cat_fails.values():
        for tc, st, _ in flist:
            pref_cnt[(st, ".".join(tc.split(".")[:4]))] += 1
    print("\nTop Failure Hotspots:")
    for (st, pref), cnt in pref_cnt.most_common(15):
        print(f"  {cnt:>4}x [{st:<7}] {pref}")
    sys.exit(1)
PY
