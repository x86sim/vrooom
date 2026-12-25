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

# Launch system Chrome/Chromium with Vulkan rasterization, ANGLE-Vulkan WebGL,
# and Dawn-Vulkan WebGPU pointed at either VROOOM or ToT Lavapipe.
#
# Usage:
#   ./scripts/run_chrome_vk.sh [options] [--] [URLs / extra Chrome flags...]
#
# Options:
#   --driver vrooom|lavapipe   Vulkan ICD to use (default: vrooom)
#   --threads <N>              Set VROOOM_THREADS (VROOOM) or LP_NUM_THREADS (Lavapipe)
#   --wave-width 4|16|64       Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --ozone wayland|x11|auto   Ozone platform selection (default: x11; Wayland is incompatible with Chrome Vulkan on Linux)
#   --chrome <path>            Explicit Chrome/Chromium binary path
#   --debug-icd                Use vrooom_icd.json (debug build) instead of vrooom_icd_release.json
#   --icd <path>               Explicit Vulkan ICD JSON path override
#   --profile-dir <dir>        Override isolated --user-data-dir (default: /tmp/chrome-vk-<driver>)
#   --clean-profile            Delete the isolated profile dir before launch
#   --graphite                 Also enable Skia Graphite (--enable-skia-graphite + SkiaGraphite feature)
#   --vulkan-from-angle        Also append VulkanFromANGLE to --enable-features (note: crashes Chrome 158
#                              GPU process when combined with --use-angle=vulkan)
#   --no-sandbox               Use --no-sandbox instead of the minimal --disable-gpu-sandbox
#   --keep-gpu-sandbox         Do not pass --disable-gpu-sandbox (test default GPU sandbox)
#   --verbose                  Enable Chrome stderr logging (--enable-logging=stderr --v=1)
#                              and VK_LOADER_DEBUG=driver,warn,error
#   --perfetto <path>          Record VROOOM Perfetto .pftrace to <path> (auto-builds --features perfetto)
#   --perfetto-level <frame|tile|all>
#                              Perfetto trace detail level (default: tile)
#   --perfetto-max-mb <N>      Cap Perfetto trace file size in MiB (default: 256)
#   --dry-run                  Print the environment and command without executing Chrome
#   -h, --help                 Show this help message
#
# Notes on verified Chrome 158 Linux flags:
#   - Minimal sandbox flag: --disable-gpu-sandbox disables ONLY the GPU process
#     seccomp-bpf sandbox (keeping renderer/utility sandboxes active) so custom
#     ICDs under user home directories, /dev/udmabuf, and JIT PROT_EXEC work
#     reliably regardless of driver thread-creation timing.
#   - Default Vulkan feature set: --use-gl=angle --use-angle=vulkan --use-vulkan=native
#     --ignore-gpu-blocklist --enable-unsafe-webgpu --enable-features=Vulkan,DefaultANGLEVulkan.
#   - Default target URL: chrome://gpu (when no positional URL argument is given).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

DRIVER="vrooom"
THREADS=""
WAVE_WIDTH=""
OZONE="x11"
CHROME_BIN=""
DEBUG_ICD=0
ICD_OVERRIDE=""
PROFILE_DIR=""
CLEAN_PROFILE=0
ENABLE_GRAPHITE=0
ENABLE_VULKAN_FROM_ANGLE=0
SANDBOX_MODE="disable-gpu"
VERBOSE=0
DRY_RUN=0
PERFETTO_FILE=""
PERFETTO_LEVEL=""
PERFETTO_MAX_MB=""

EXTRA_ARGS=()
HAS_URL=0

usage() {
    sed -n '16,55p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

detect_chrome() {
    local candidate
    for candidate in google-chrome google-chrome-beta google-chrome-unstable chromium chromium-browser; do
        if command -v "$candidate" >/dev/null 2>&1; then
            command -v "$candidate"
            return 0
        fi
    done
    return 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --driver)
            [[ $# -ge 2 ]] || die "--driver requires an argument"
            DRIVER="$2"; shift 2 ;;
        --driver=*)
            DRIVER="${1#*=}"; shift ;;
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
        --ozone)
            [[ $# -ge 2 ]] || die "--ozone requires an argument"
            OZONE="$2"; shift 2 ;;
        --ozone=*)
            OZONE="${1#*=}"; shift ;;
        --chrome)
            [[ $# -ge 2 ]] || die "--chrome requires an argument"
            CHROME_BIN="$2"; shift 2 ;;
        --chrome=*)
            CHROME_BIN="${1#*=}"; shift ;;
        --debug-icd)
            DEBUG_ICD=1; shift ;;
        --icd)
            [[ $# -ge 2 ]] || die "--icd requires an argument"
            ICD_OVERRIDE="$2"; shift 2 ;;
        --icd=*)
            ICD_OVERRIDE="${1#*=}"; shift ;;
        --profile-dir)
            [[ $# -ge 2 ]] || die "--profile-dir requires an argument"
            PROFILE_DIR="$2"; shift 2 ;;
        --profile-dir=*)
            PROFILE_DIR="${1#*=}"; shift ;;
        --clean-profile)
            CLEAN_PROFILE=1; shift ;;
        --graphite)
            ENABLE_GRAPHITE=1; shift ;;
        --vulkan-from-angle)
            ENABLE_VULKAN_FROM_ANGLE=1; shift ;;
        --no-sandbox)
            SANDBOX_MODE="none"; shift ;;
        --keep-gpu-sandbox)
            SANDBOX_MODE="default"; shift ;;
        --verbose)
            VERBOSE=1; shift ;;
        --perfetto)
            [[ $# -ge 2 ]] || die "--perfetto requires an argument"
            PERFETTO_FILE="$2"; shift 2 ;;
        --perfetto=*)
            PERFETTO_FILE="${1#*=}"; shift ;;
        --perfetto-level)
            [[ $# -ge 2 ]] || die "--perfetto-level requires an argument"
            PERFETTO_LEVEL="$2"; shift 2 ;;
        --perfetto-level=*)
            PERFETTO_LEVEL="${1#*=}"; shift ;;
        --perfetto-max-mb)
            [[ $# -ge 2 ]] || die "--perfetto-max-mb requires an argument"
            PERFETTO_MAX_MB="$2"; shift 2 ;;
        --perfetto-max-mb=*)
            PERFETTO_MAX_MB="${1#*=}"; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        --)
            shift
            while [[ $# -gt 0 ]]; do
                if [[ "$1" != -* ]]; then
                    HAS_URL=1
                fi
                EXTRA_ARGS+=("$1")
                shift
            done ;;
        -*)
            EXTRA_ARGS+=("$1"); shift ;;
        *)
            HAS_URL=1
            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

case "$DRIVER" in
    vrooom|lavapipe) ;;
    *) die "Invalid --driver '$DRIVER' (expected vrooom|lavapipe)" ;;
esac

if [[ -n "$THREADS" ]]; then
    [[ "$THREADS" =~ ^[1-9][0-9]*$ ]] || die "Invalid --threads '$THREADS' (expected positive integer)"
fi

if [[ -n "$WAVE_WIDTH" ]]; then
    case "$WAVE_WIDTH" in
        4|16|64) ;;
        *) die "Invalid --wave-width '$WAVE_WIDTH' (expected 4|16|64)" ;;
    esac
fi

case "$OZONE" in
    wayland|x11|auto) ;;
    *) die "Invalid --ozone '$OZONE' (expected wayland|x11|auto)" ;;
esac

if [[ -z "$CHROME_BIN" ]]; then
    CHROME_BIN="$(detect_chrome)" || die "No Chrome/Chromium binary found (checked google-chrome, google-chrome-beta, google-chrome-unstable, chromium, chromium-browser)"
elif [[ ! -x "$CHROME_BIN" ]]; then
    if command -v "$CHROME_BIN" >/dev/null 2>&1; then
        CHROME_BIN="$(command -v "$CHROME_BIN")"
    else
        die "Chrome binary not found or not executable: $CHROME_BIN"
    fi
fi

if [[ -n "$ICD_OVERRIDE" ]]; then
    ICD_JSON="$ICD_OVERRIDE"
elif [[ "$DRIVER" == "vrooom" ]]; then
    if [[ "$DEBUG_ICD" -eq 1 ]]; then
        ICD_JSON="$ROOT/vrooom_icd.json"
        if [[ -n "$PERFETTO_FILE" && "$DRY_RUN" -eq 0 ]]; then
            cargo build --manifest-path "$ROOT/Cargo.toml" -p vrooom-icd --features perfetto
        fi
    else
        ICD_JSON="$ROOT/vrooom_icd_release.json"
        if [[ -n "$PERFETTO_FILE" && "$DRY_RUN" -eq 0 ]]; then
            cargo build --manifest-path "$ROOT/Cargo.toml" --release -p vrooom-icd --features perfetto
        fi
    fi
else
    # shellcheck source=scripts/common_deps.sh
    source "$ROOT/scripts/common_deps.sh"
    ICD_JSON="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
    require_lavapipe_icd "$ICD_JSON" "$ROOT"
fi

[[ -f "$ICD_JSON" ]] || die "Vulkan ICD manifest not found: $ICD_JSON"

if [[ -z "$PROFILE_DIR" ]]; then
    PROFILE_DIR="/tmp/chrome-vk-${DRIVER}"
fi

if [[ "$CLEAN_PROFILE" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
    rm -rf "$PROFILE_DIR"
fi

FEATURES="Vulkan,DefaultANGLEVulkan"
if [[ "$ENABLE_VULKAN_FROM_ANGLE" -eq 1 ]]; then
    FEATURES="${FEATURES},VulkanFromANGLE"
fi
if [[ "$ENABLE_GRAPHITE" -eq 1 ]]; then
    FEATURES="${FEATURES},SkiaGraphite"
fi

CHROME_ARGS=(
    "--user-data-dir=$PROFILE_DIR"
    "--no-first-run"
    "--no-default-browser-check"
    "--ignore-gpu-blocklist"
    "--disable-gpu-driver-bug-workarounds"
    "--use-gl=angle"
    "--use-angle=vulkan"
    "--use-vulkan=native"
    "--enable-unsafe-webgpu"
    "--enable-features=$FEATURES"
)

if [[ "$ENABLE_GRAPHITE" -eq 1 ]]; then
    CHROME_ARGS+=("--enable-skia-graphite")
fi

case "$SANDBOX_MODE" in
    disable-gpu)
        CHROME_ARGS+=("--disable-gpu-sandbox") ;;
    none)
        CHROME_ARGS+=("--no-sandbox") ;;
    default)
        ;;
esac

case "$OZONE" in
    wayland)
        CHROME_ARGS+=("--ozone-platform=wayland") ;;
    x11)
        CHROME_ARGS+=("--ozone-platform=x11") ;;
    auto)
        CHROME_ARGS+=("--ozone-platform-hint=auto") ;;
esac

if [[ "$VERBOSE" -eq 1 ]]; then
    CHROME_ARGS+=("--enable-logging=stderr" "--v=1")
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CHROME_ARGS+=("${EXTRA_ARGS[@]}")
fi

if [[ "$HAS_URL" -eq 0 ]]; then
    CHROME_ARGS+=("chrome://gpu")
fi

export VK_DRIVER_FILES="$ICD_JSON"
export VK_ICD_FILENAMES="$ICD_JSON"
if [[ "$VERBOSE" -eq 1 ]]; then
    export VK_LOADER_DEBUG="${VK_LOADER_DEBUG:-driver,warn,error}"
else
    export VK_LOADER_DEBUG="${VK_LOADER_DEBUG:-warn,error}"
fi

if [[ "$DRIVER" == "vrooom" ]]; then
    if [[ -n "$THREADS" ]]; then
        export VROOOM_THREADS="$THREADS"
    fi
    if [[ -n "$WAVE_WIDTH" ]]; then
        export VROOOM_WAVE_WIDTH="$WAVE_WIDTH"
    fi
    if [[ -n "$PERFETTO_FILE" ]]; then
        export VROOOM_TRACE_FILE="$PERFETTO_FILE"
    fi
    if [[ -n "$PERFETTO_LEVEL" ]]; then
        export VROOOM_TRACE_LEVEL="$PERFETTO_LEVEL"
    fi
    if [[ -n "$PERFETTO_MAX_MB" ]]; then
        export VROOOM_TRACE_MAX_MB="$PERFETTO_MAX_MB"
    fi
elif [[ -n "$THREADS" ]]; then
    export LP_NUM_THREADS="$THREADS"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "VK_DRIVER_FILES=$VK_DRIVER_FILES"
    echo "VK_ICD_FILENAMES=$VK_ICD_FILENAMES"
    echo "VK_LOADER_DEBUG=$VK_LOADER_DEBUG"
    if [[ "$DRIVER" == "vrooom" && -n "${VROOOM_THREADS:-}" ]]; then
        echo "VROOOM_THREADS=$VROOOM_THREADS"
    elif [[ "$DRIVER" == "lavapipe" && -n "${LP_NUM_THREADS:-}" ]]; then
        echo "LP_NUM_THREADS=$LP_NUM_THREADS"
    fi
    if [[ -n "${VROOOM_WAVE_WIDTH:-}" ]]; then
        echo "VROOOM_WAVE_WIDTH=$VROOOM_WAVE_WIDTH"
    fi
    printf '%q ' "$CHROME_BIN" "${CHROME_ARGS[@]}"
    echo ""
    exit 0
fi

echo "[run_chrome_vk] Binary  : $CHROME_BIN" >&2
echo "[run_chrome_vk] Driver  : $DRIVER ($ICD_JSON)" >&2
echo "[run_chrome_vk] Profile : $PROFILE_DIR" >&2
if [[ "$DRIVER" == "vrooom" && -n "${VROOOM_THREADS:-}" ]]; then
    echo "[run_chrome_vk] Threads : VROOOM_THREADS=$VROOOM_THREADS" >&2
elif [[ "$DRIVER" == "lavapipe" && -n "${LP_NUM_THREADS:-}" ]]; then
    echo "[run_chrome_vk] Threads : LP_NUM_THREADS=$LP_NUM_THREADS" >&2
fi
if [[ "$DRIVER" == "vrooom" && -n "${VROOOM_WAVE_WIDTH:-}" ]]; then
    echo "[run_chrome_vk] Wave    : VROOOM_WAVE_WIDTH=$VROOOM_WAVE_WIDTH" >&2
fi

exec "$CHROME_BIN" "${CHROME_ARGS[@]}"
