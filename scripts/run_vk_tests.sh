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

# Lavapipe + VROOOM comparison test pipeline (local C E2E suites & Vulkan CTS dEQP).
#
# Usage:
#   ./scripts/run_vk_tests.sh [options]
#
# Options:
#   --driver vrooom|lavapipe|both   Driver(s) to run (default: both)
#   --suite local|deqp-smoke|deqp [pattern]
#                                   Test suite to run (default: deqp-smoke).
#                                   When --suite deqp is selected, supply the dEQP
#                                   case pattern as the next argument (or via --pattern).
#   --pattern <glob>                Explicit dEQP case pattern (implies --suite deqp)
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH for VROOOM runs
#   --debug-icd                     Use vrooom_icd.json (debug) instead of vrooom_icd_release.json
#   --vrooom-icd <path>             Override VROOOM ICD JSON path
#   --lavapipe-icd <path>           Override Lavapipe ICD JSON path
#   --deqp-bin <path>               Override deqp-vk binary path
#   --timeout <secs>                Per-test timeout for local suite (default: 60)
#   --keep-logs <dir>               Preserve test logs and .qpa files in <dir>
#   -v, --verbose                   Print live test output
#   -h, --help                      Show this help message
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

DRIVER="both"
SUITE="deqp-smoke"
DEQP_PATTERN=""
WAVE_WIDTH=""
DEBUG_ICD=0
VROOOM_ICD="${VROOOM_ICD:-}"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
DEQP_BIN="${DEQP_BIN:-$ROOT/target/deqp-build/external/vulkancts/modules/vulkan/deqp-vk}"
TEST_TIMEOUT=60
KEEP_LOGS_DIR=""
VERBOSE=0

usage() {
    sed -n '17,37p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 2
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
            SUITE="$2"; shift 2
            if [[ "$SUITE" == "deqp" && $# -ge 1 && "$1" != --* && "$1" != -* ]]; then
                DEQP_PATTERN="$1"; shift
            fi ;;
        --suite=*)
            SUITE="${1#*=}"; shift
            if [[ "$SUITE" == "deqp" && $# -ge 1 && "$1" != --* && "$1" != -* ]]; then
                DEQP_PATTERN="$1"; shift
            fi ;;
        --pattern|--deqp-case)
            [[ $# -ge 2 ]] || die "$1 requires an argument"
            DEQP_PATTERN="$2"; SUITE="deqp"; shift 2 ;;
        --pattern=*|--deqp-case=*)
            DEQP_PATTERN="${1#*=}"; SUITE="deqp"; shift ;;
        --wave-width)
            [[ $# -ge 2 ]] || die "--wave-width requires an argument"
            WAVE_WIDTH="$2"; shift 2 ;;
        --wave-width=*)
            WAVE_WIDTH="${1#*=}"; shift ;;
        --debug-icd)
            DEBUG_ICD=1; shift ;;
        --vrooom-icd)
            [[ $# -ge 2 ]] || die "--vrooom-icd requires an argument"
            VROOOM_ICD="$2"; shift 2 ;;
        --lavapipe-icd)
            [[ $# -ge 2 ]] || die "--lavapipe-icd requires an argument"
            LAVAPIPE_ICD="$2"; shift 2 ;;
        --deqp-bin)
            [[ $# -ge 2 ]] || die "--deqp-bin requires an argument"
            DEQP_BIN="$2"; shift 2 ;;
        --timeout)
            [[ $# -ge 2 ]] || die "--timeout requires an argument"
            TEST_TIMEOUT="$2"; shift 2 ;;
        --keep-logs)
            [[ $# -ge 2 ]] || die "--keep-logs requires an argument"
            KEEP_LOGS_DIR="$2"; shift 2 ;;
        -v|--verbose)
            VERBOSE=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            die "Unknown argument: $1 (use --help)" ;;
    esac
done

case "$DRIVER" in
    vrooom|lavapipe|both) ;;
    *) die "Invalid --driver '$DRIVER' (expected vrooom|lavapipe|both)" ;;
esac

case "$SUITE" in
    local) ;;
    deqp-smoke)
        DEQP_PATTERN="dEQP-VK.api.smoke.*" ;;
    deqp)
        [[ -n "$DEQP_PATTERN" ]] || die "--suite deqp requires a case pattern (e.g. --suite deqp 'dEQP-VK.api.smoke.*')" ;;
    *) die "Invalid --suite '$SUITE' (expected local|deqp-smoke|deqp)" ;;
esac

if [[ -n "$WAVE_WIDTH" ]]; then
    case "$WAVE_WIDTH" in
        4|16|64) ;;
        *) die "Invalid --wave-width '$WAVE_WIDTH' (expected 4|16|64)" ;;
    esac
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

DRIVERS=()
if [[ "$DRIVER" == "both" ]]; then
    DRIVERS=(vrooom lavapipe)
else
    DRIVERS=("$DRIVER")
fi

# Validate ICDs & tools upfront.
for d in "${DRIVERS[@]}"; do
    if [[ "$d" == "vrooom" ]]; then
        [[ -f "$VROOOM_ICD" ]] || die "VROOOM ICD manifest not found: $VROOOM_ICD"
    else
        require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
    fi
done

if [[ "$SUITE" == "deqp" || "$SUITE" == "deqp-smoke" ]]; then
    [[ -x "$DEQP_BIN" ]] || die "deqp-vk binary not found or not executable: $DEQP_BIN"
else
    command -v cc >/dev/null 2>&1 || die "C compiler 'cc' not found in PATH"
    command -v glslangValidator >/dev/null 2>&1 || die "'glslangValidator' not found in PATH"
fi

if [[ -n "$KEEP_LOGS_DIR" ]]; then
    WORKDIR="$KEEP_LOGS_DIR"
    mkdir -p "$WORKDIR"
else
    WORKDIR="$(mktemp -d /tmp/vrooom_vk_tests_XXXXXX)"
    trap 'rm -rf "$WORKDIR"' EXIT
fi

icd_for_driver() {
    if [[ "$1" == "vrooom" ]]; then
        echo "$VROOOM_ICD"
    else
        echo "$LAVAPIPE_ICD"
    fi
}

now_ms() {
    date +%s%3N
}

run_local_suite() {
    local spv_dir="$WORKDIR/spv"
    local pre_deqp_spv_dir="$WORKDIR/pre_deqp_spv"
    local bin_dir="$WORKDIR/bin"
    mkdir -p "$spv_dir" "$pre_deqp_spv_dir" "$bin_dir"

    echo "[setup] Compiling GLSL shaders in $ROOT/tests/shaders/ ..."
    local s base shader_errs=0
    for s in "$ROOT"/tests/shaders/*.vert "$ROOT"/tests/shaders/*.geom "$ROOT"/tests/shaders/*.frag "$ROOT"/tests/shaders/*.comp; do
        [[ -f "$s" ]] || continue
        base="$(basename "$s")"
        if ! glslangValidator --target-env vulkan1.3 "$s" -o "$spv_dir/${base}.spv" >"$WORKDIR/glslang_${base}.log" 2>&1; then
            echo "WARNING: glslangValidator failed on $base (tests requiring it may fail):" >&2
            head -n 5 "$WORKDIR/glslang_${base}.log" >&2
            shader_errs=$((shader_errs + 1))
        fi
    done

    local fixed_spv
    for fixed_spv in "$spv_dir"/pre_deqp_*.spv; do
        [[ -f "$fixed_spv" ]] && cp "$fixed_spv" "$pre_deqp_spv_dir/"
    done

    local tests=(
        loader_smoke
        feature_coherence_smoke
        compute_smoke
        triangle_smoke
        depth_bounds_smoke
        eds3_smoke
        multi_draw_smoke
        texture_ssbo_smoke
        tex_buf_gaps_smoke
        workgroup_subgroup_smoke
        shader_mrt_smoke
        rop_accessors_smoke
        pre_deqp_gaps_smoke
        geometry_smoke
        shader_output_layer_smoke
        msaa_smoke
        untyped_pointers_smoke
        headless_swapchain_smoke
        multi_queue_sync_smoke
        dlclose_lifecycle_smoke
        hardened_negative_smoke
    )

    echo "[setup] Compiling ${#tests[@]} local C E2E tests ..."
    local cc_inc=()
    local has_bundled_headers=0
    if [[ -f "$ROOT/third_party/Vulkan-Headers/include/vulkan/vulkan.h" ]]; then
        cc_inc+=("-I$ROOT/third_party/Vulkan-Headers/include")
        has_bundled_headers=1
    fi
    declare -A BUILD_OK
    local t
    for t in "${tests[@]}"; do
        if cc -O2 -Wall -Wextra "${cc_inc[@]}" "$ROOT/tests/${t}.c" -lvulkan -lm -ldl -lpthread -o "$bin_dir/$t" >"$WORKDIR/cc_${t}.log" 2>&1; then
            BUILD_OK["$t"]=1
        else
            BUILD_OK["$t"]=0
            echo "WARNING: cc failed on ${t}.c:" >&2
            head -n 5 "$WORKDIR/cc_${t}.log" >&2
            if [[ "$has_bundled_headers" -eq 0 ]]; then
                echo "HINT: If system Vulkan headers are older than 1.4, run:" >&2
                echo "      git submodule update --init --depth 1 third_party/Vulkan-Headers" >&2
            fi
        fi
    done

    declare -A RES_STATUS
    declare -A RES_TIME
    declare -A RES_DETAIL
    local any_fail=0

    local d icd
    for d in "${DRIVERS[@]}"; do
        icd="$(icd_for_driver "$d")"
        echo ""
        echo "=== Running local C E2E suite on ${d^^} (ICD: $icd${WAVE_WIDTH:+, wave=$WAVE_WIDTH}) ==="
        for t in "${tests[@]}"; do
            if [[ "${BUILD_OK[$t]}" -ne 1 ]]; then
                RES_STATUS["$d:$t"]="BUILD_FAIL"
                RES_TIME["$d:$t"]="0ms"
                RES_DETAIL["$d:$t"]="$(head -n 2 "$WORKDIR/cc_${t}.log" | tr '\n' ' ' | cut -c1-160)"
                any_fail=1
                printf "  %-26s %-16s (%s)\n" "$t" "${RES_STATUS[$d:$t]}" "${RES_TIME[$d:$t]}"
                continue
            fi
            local cmd=()
            case "$t" in
                loader_smoke)
                    cmd=("$bin_dir/loader_smoke") ;;
                feature_coherence_smoke)
                    cmd=("$bin_dir/feature_coherence_smoke") ;;
                compute_smoke)
                    cmd=("$bin_dir/compute_smoke" "$spv_dir/pass1.comp.spv" "$spv_dir/pass2.comp.spv") ;;
                triangle_smoke)
                    cmd=("$bin_dir/triangle_smoke" "$spv_dir/tri.vert.spv" "$spv_dir/tri.frag.spv" "$WORKDIR/${d}_tri.ppm") ;;
                depth_bounds_smoke)
                    cmd=("$bin_dir/depth_bounds_smoke" "$spv_dir/tri.vert.spv" "$spv_dir/tri.frag.spv") ;;
                eds3_smoke)
                    cmd=("$bin_dir/eds3_smoke" "$spv_dir/tri.vert.spv" "$spv_dir/tri.frag.spv" "$spv_dir/eds3_mrt.frag.spv" "$spv_dir/eds3_layer.geom.spv" "$spv_dir/pre_deqp_clip_cull.vert.spv" "$spv_dir/pre_deqp_color.frag.spv" "$spv_dir/eds3_alpha.frag.spv") ;;
                multi_draw_smoke)
                    cmd=("$bin_dir/multi_draw_smoke" "$spv_dir/multi_draw.vert.spv" "$spv_dir/multi_draw.geom.spv") ;;
                texture_ssbo_smoke)
                    cmd=("$bin_dir/texture_ssbo_smoke" "$spv_dir/tex_storage.comp.spv" "$spv_dir/tex_quad.vert.spv" "$spv_dir/tex_quad.frag.spv") ;;
                tex_buf_gaps_smoke)
                    cmd=("$bin_dir/tex_buf_gaps_smoke") ;;
                workgroup_subgroup_smoke)
                    cmd=("$bin_dir/workgroup_subgroup_smoke" "$spv_dir/workgroup_subgroup.comp.spv" "$spv_dir/workgroup_1024.comp.spv" "$spv_dir/workgroup_subgroup_var.comp.spv") ;;
                shader_mrt_smoke)
                    cmd=("$bin_dir/shader_mrt_smoke" "$spv_dir/shader_features.comp.spv" "$spv_dir/mrt_quad.vert.spv" "$spv_dir/mrt_quad.frag.spv") ;;
                rop_accessors_smoke)
                    cmd=("$bin_dir/rop_accessors_smoke" "$spv_dir") ;;
                pre_deqp_gaps_smoke)
                    cmd=("$bin_dir/pre_deqp_gaps_smoke" "$pre_deqp_spv_dir") ;;
                geometry_smoke)
                    cmd=("$bin_dir/geometry_smoke" "$spv_dir/geom_layered.vert.spv" "$spv_dir/geom_layered.geom.spv" "$spv_dir/geom_layered.frag.spv") ;;
                shader_output_layer_smoke)
                    cmd=("$bin_dir/shader_output_layer_smoke" "$spv_dir/layer_output.vert.spv" "$spv_dir/layer_output.frag.spv") ;;
                msaa_smoke)
                    cmd=("$bin_dir/msaa_smoke" "$spv_dir/msaa_quad.vert.spv" "$spv_dir/msaa_solid.frag.spv" "$spv_dir/msaa_sample_rate.frag.spv" "$spv_dir/msaa_fetch.frag.spv") ;;
                untyped_pointers_smoke)
                    cmd=("$bin_dir/untyped_pointers_smoke") ;;
                headless_swapchain_smoke)
                    cmd=("$bin_dir/headless_swapchain_smoke") ;;
                multi_queue_sync_smoke)
                    cmd=("$bin_dir/multi_queue_sync_smoke") ;;
                dlclose_lifecycle_smoke)
                    cmd=("$bin_dir/dlclose_lifecycle_smoke") ;;
                hardened_negative_smoke)
                    cmd=("$bin_dir/hardened_negative_smoke" "$spv_dir/hardened_bda_fuel.comp.spv") ;;
            esac

            local logfile="$WORKDIR/${d}_${t}.log"
            local t0 t1 dt rc=0
            t0="$(now_ms)"
            local env_args=(
                "VK_DRIVER_FILES=$icd"
                "VK_ICD_FILENAMES=$icd"
                "VK_LOADER_DEBUG=${VK_LOADER_DEBUG:-warn,error}"
                "VROOOM_SPV_DIR=$spv_dir"
            )
            if [[ "$d" == "vrooom" && -n "$WAVE_WIDTH" ]]; then
                env_args+=("VROOOM_WAVE_WIDTH=$WAVE_WIDTH")
            fi

            set +e
            if [[ "$VERBOSE" -eq 1 ]]; then
                timeout "$TEST_TIMEOUT" env "${env_args[@]}" "${cmd[@]}" 2>&1 | tee "$logfile"
                rc="${PIPESTATUS[0]}"
            else
                timeout "$TEST_TIMEOUT" env "${env_args[@]}" "${cmd[@]}" >"$logfile" 2>&1
                rc=$?
            fi
            set -e
            t1="$(now_ms)"
            dt=$((t1 - t0))

            RES_TIME["$d:$t"]="${dt}ms"
            if [[ "$rc" -eq 0 ]]; then
                RES_STATUS["$d:$t"]="PASS"
                RES_DETAIL["$d:$t"]=""
            elif [[ "$rc" -eq 124 ]]; then
                RES_STATUS["$d:$t"]="TIMEOUT"
                RES_DETAIL["$d:$t"]="exceeded ${TEST_TIMEOUT}s"
                any_fail=1
            else
                local sig_note="rc=$rc"
                if [[ "$rc" -gt 128 ]]; then
                    sig_note="SIG$((rc - 128))/rc=$rc"
                fi
                RES_STATUS["$d:$t"]="FAIL($sig_note)"
                local fail_line
                fail_line="$(grep -iE 'FAIL|ERROR|panic|Assertion' "$logfile" | head -n 3 | tr '\n' ' ' | sed 's/  */ /g' | cut -c1-200 || true)"
                if [[ -z "$fail_line" ]]; then
                    fail_line="$(tail -n 3 "$logfile" | tr '\n' ' ' | sed 's/  */ /g' | cut -c1-200)"
                fi
                RES_DETAIL["$d:$t"]="$fail_line"
                any_fail=1
            fi
            printf "  %-26s %-16s (%s)\n" "$t" "${RES_STATUS[$d:$t]}" "${RES_TIME[$d:$t]}"
        done
    done

    echo ""
    echo "================================================================================"
    echo "LOCAL E2E SUITE SUMMARY${WAVE_WIDTH:+ (VROOOM_WAVE_WIDTH=$WAVE_WIDTH)}"
    echo "================================================================================"
    if [[ "$DRIVER" == "both" ]]; then
        printf "%-26s | %-20s | %-20s | %s\n" "Test" "VROOOM" "Lavapipe" "Status"
        printf "%-26s-+-%-20s-+-%-20s-+-%s\n" "--------------------------" "--------------------" "--------------------" "----------"
        local vp=0 lp=0
        for t in "${tests[@]}"; do
            local vs="${RES_STATUS[vrooom:$t]}"
            local vt="${RES_TIME[vrooom:$t]}"
            local ls="${RES_STATUS[lavapipe:$t]}"
            local lt="${RES_TIME[lavapipe:$t]}"
            [[ "$vs" == "PASS" ]] && vp=$((vp + 1))
            [[ "$ls" == "PASS" ]] && lp=$((lp + 1))
            local cmp="DIFF"
            if [[ "$vs" == "PASS" && "$ls" == "PASS" ]]; then
                cmp="BOTH PASS"
            elif [[ "$vs" == "$ls" ]]; then
                cmp="BOTH FAIL"
            fi
            printf "%-26s | %-20s | %-20s | %s\n" "$t" "$vs ($vt)" "$ls ($lt)" "$cmp"
        done
        printf "%-26s-+-%-20s-+-%-20s-+-%s\n" "--------------------------" "--------------------" "--------------------" "----------"
        printf "%-26s | %-20s | %-20s |\n" "TOTAL PASSED" "$vp/${#tests[@]}" "$lp/${#tests[@]}"
    else
        local d="${DRIVERS[0]}"
        printf "%-26s | %-20s | %s\n" "Test" "${d^^}" "Elapsed"
        printf "%-26s-+-%-20s-+-%s\n" "--------------------------" "--------------------" "----------"
        local p=0
        for t in "${tests[@]}"; do
            local s="${RES_STATUS[$d:$t]}"
            [[ "$s" == "PASS" ]] && p=$((p + 1))
            printf "%-26s | %-20s | %s\n" "$t" "$s" "${RES_TIME[$d:$t]}"
        done
        printf "%-26s-+-%-20s-+-%s\n" "--------------------------" "--------------------" "----------"
        printf "%-26s | %d/%d passed\n" "TOTAL" "$p" "${#tests[@]}"
    fi

    if [[ "$any_fail" -ne 0 ]]; then
        echo ""
        echo "Failure details:"
        for d in "${DRIVERS[@]}"; do
            for t in "${tests[@]}"; do
                if [[ "${RES_STATUS[$d:$t]}" != "PASS" ]]; then
                    echo "  [$d] $t (${RES_STATUS[$d:$t]}): ${RES_DETAIL[$d:$t]}"
                fi
            done
        done
    fi

    if [[ -n "$KEEP_LOGS_DIR" ]]; then
        echo ""
        echo "Logs saved under: $WORKDIR"
    fi

    return "$any_fail"
}

run_deqp_suite() {
    local deqp_dir
    deqp_dir="$(dirname "$DEQP_BIN")"

    local any_fail=0
    local d icd
    for d in "${DRIVERS[@]}"; do
        icd="$(icd_for_driver "$d")"
        local qpa="$WORKDIR/${d}.qpa"
        local log="$WORKDIR/${d}_deqp.log"
        local env_args=(
            "VK_DRIVER_FILES=$icd"
            "VK_ICD_FILENAMES=$icd"
            "VK_LOADER_DEBUG=${VK_LOADER_DEBUG:-warn,error}"
        )
        if [[ "$d" == "vrooom" && -n "$WAVE_WIDTH" ]]; then
            env_args+=("VROOOM_WAVE_WIDTH=$WAVE_WIDTH")
        fi

        echo ""
        echo "=== Running dEQP-VK '$DEQP_PATTERN' on ${d^^} (ICD: $icd${WAVE_WIDTH:+, wave=$WAVE_WIDTH}) ==="
        local t0 t1 dt rc=0
        t0="$(now_ms)"
        set +e
        if [[ "$VERBOSE" -eq 1 ]]; then
            (cd "$deqp_dir" && env "${env_args[@]}" "$DEQP_BIN" \
                --deqp-case="$DEQP_PATTERN" \
                --deqp-log-filename="$qpa") 2>&1 | tee "$log"
            rc="${PIPESTATUS[0]}"
        else
            (cd "$deqp_dir" && env "${env_args[@]}" "$DEQP_BIN" \
                --deqp-case="$DEQP_PATTERN" \
                --deqp-log-filename="$qpa") >"$log" 2>&1
            rc=$?
        fi
        set -e
        t1="$(now_ms)"
        dt=$((t1 - t0))
        echo "${rc}:${dt}" > "$WORKDIR/${d}.meta"
        if [[ "$VERBOSE" -eq 0 ]]; then
            grep -E "^(Test run totals:|  (Passed|Failed|Not supported|Warnings|Waived):)" "$log" || tail -n 15 "$log"
        fi
    done

    echo ""
    python3 - "$WORKDIR" "$DRIVER" "$DEQP_PATTERN" "$WAVE_WIDTH" <<'PYEOF'
import os, re, sys

workdir, driver_mode, pattern, wave_width = sys.argv[1:5]
drivers = ["vrooom", "lavapipe"] if driver_mode == "both" else [driver_mode]

def parse_qpa(qpa_path, log_path):
    cases = {}
    device = ""
    if os.path.exists(qpa_path):
        cur = None
        with open(qpa_path, "r", errors="replace") as f:
            for line in f:
                if line.startswith("#sessionInfo deviceName "):
                    device = line.split("#sessionInfo deviceName ", 1)[1].strip()
                elif line.startswith("#beginTestCaseResult "):
                    cur = line.split("#beginTestCaseResult ", 1)[1].strip()
                    cases[cur] = "Crash/Incomplete"
                elif cur and "<Result StatusCode=\"" in line:
                    m = re.search(r'StatusCode="([^"]+)"', line)
                    if m:
                        cases[cur] = m.group(1)
                elif line.startswith("#endTestCaseResult"):
                    cur = None

    totals = {}
    if os.path.exists(log_path):
        with open(log_path, "r", errors="replace") as f:
            for line in f:
                m = re.match(r'\s*(Passed|Failed|Not supported|Warnings|Waived):\s+(\d+)/(\d+)', line)
                if m:
                    totals[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return device, cases, totals

data = {}
any_fail = 0
for d in drivers:
    meta_path = os.path.join(workdir, f"{d}.meta")
    rc, dt_ms = 0, 0
    if os.path.exists(meta_path):
        rc_s, dt_s = open(meta_path).read().strip().split(":")
        rc, dt_ms = int(rc_s), int(dt_s)
    device, cases, totals = parse_qpa(
        os.path.join(workdir, f"{d}.qpa"),
        os.path.join(workdir, f"{d}_deqp.log"),
    )
    failed = totals.get("Failed", (0, 0))[0]
    total_run = totals.get("Passed", (0, 0))[1]
    if total_run == 0 and cases:
        total_run = len(cases)
        failed = sum(1 for v in cases.values() if v not in ("Pass", "NotSupported", "QualityWarning", "CompatibilityWarning", "Waived"))
    if rc != 0 or failed > 0 or total_run == 0:
        any_fail = 1
    data[d] = {
        "rc": rc,
        "dt_ms": dt_ms,
        "device": device or "(unknown)",
        "cases": cases,
        "totals": totals,
        "total_run": total_run,
        "failed": failed,
    }

ww_note = f" (VROOOM_WAVE_WIDTH={wave_width})" if wave_width else ""
print("=" * 80)
print(f"dEQP-VK SUMMARY: {pattern}{ww_note}")
print("=" * 80)
for d in drivers:
    print(f"  {d.upper():8s} device : {data[d]['device']}")

def fmt_metric(d, key):
    t = data[d]["totals"]
    if key in t:
        return f"{t[key][0]}/{t[key][1]}"
    return "-"

if driver_mode == "both":
    print("")
    print(f"{'Metric':<18} | {'VROOOM':<22} | {'Lavapipe':<22}")
    print(f"{'-'*18}-+-{'-'*22}-+-{'-'*22}")
    for k in ("Passed", "Failed", "Not supported", "Warnings", "Waived"):
        print(f"{k:<18} | {fmt_metric('vrooom', k):<22} | {fmt_metric('lavapipe', k):<22}")
    print(f"{'Exit code':<18} | {str(data['vrooom']['rc']):<22} | {str(data['lavapipe']['rc']):<22}")
    print(f"{'Elapsed':<18} | {str(data['vrooom']['dt_ms']) + 'ms':<22} | {str(data['lavapipe']['dt_ms']) + 'ms':<22}")

    all_cases = sorted(set(data["vrooom"]["cases"]) | set(data["lavapipe"]["cases"]))
    diffs = [
        (c, data["vrooom"]["cases"].get(c, "MISSING"), data["lavapipe"]["cases"].get(c, "MISSING"))
        for c in all_cases
        if data["vrooom"]["cases"].get(c) != data["lavapipe"]["cases"].get(c)
    ]
    print("")
    if not diffs:
        print(f"Per-case comparison: 100% match across all {len(all_cases)} cases.")
    else:
        print(f"Per-case divergences ({len(diffs)}/{len(all_cases)} cases):")
        print(f"  {'Case':<52} | {'VROOOM':<14} | {'Lavapipe':<14}")
        print(f"  {'-'*52}-+-{'-'*14}-+-{'-'*14}")
        for c, vr, lr in diffs[:50]:
            print(f"  {c:<52} | {vr:<14} | {lr:<14}")
        if len(diffs) > 50:
            print(f"  ... and {len(diffs) - 50} more divergences.")
else:
    d = drivers[0]
    print("")
    print(f"{'Metric':<18} | {d.upper():<22}")
    print(f"{'-'*18}-+-{'-'*22}")
    for k in ("Passed", "Failed", "Not supported", "Warnings", "Waived"):
        print(f"{k:<18} | {fmt_metric(d, k):<22}")
    print(f"{'Exit code':<18} | {str(data[d]['rc']):<22}")
    print(f"{'Elapsed':<18} | {str(data[d]['dt_ms']) + 'ms':<22}")
    bad = [(c, s) for c, s in sorted(data[d]["cases"].items()) if s not in ("Pass", "NotSupported", "Waived")]
    if bad:
        print("")
        print(f"Non-passing cases ({len(bad)}):")
        for c, s in bad[:50]:
            print(f"  {c}: {s}")

sys.exit(any_fail)
PYEOF
    any_fail=$?

    if [[ -n "$KEEP_LOGS_DIR" ]]; then
        echo ""
        echo "Logs & QPA saved under: $WORKDIR"
    fi

    return "$any_fail"
}

if [[ "$SUITE" == "local" ]]; then
    run_local_suite
else
    run_deqp_suite
fi
