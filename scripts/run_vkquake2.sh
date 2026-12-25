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

# Launch or benchmark vkQuake2 on VROOOM and/or Mesa Lavapipe via VK_KHR_xlib_surface.
#
# Usage:
#   ./scripts/run_vkquake2.sh [options] [-- <extra quake2 args...>]
#
# Options:
#   --driver vrooom|lavapipe|both   Vulkan ICD(s) to run (default: vrooom)
#   --threads <N>                   Set VROOOM_THREADS and LP_NUM_THREADS (default: min(nproc, 16))
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --mode <N>                      vkQuake2 vk_mode index (default: 6 -> 1024x768)
#   --msaa <0|2|4|8>                vk_msaa sample count (default: 0)
#   --vsync <0|1>                   vk_vsync setting (default: 0)
#   --map <name>                    Start directly on a map (e.g. demo1)
#   --timedemo <demo.dm2>           Run timedemo and quit cleanly on completion
#   --duration <secs>               Auto-terminate after N seconds (useful for headless map smoke tests)
#   --headless                      Run under a private Xvfb display (interns _NET_WM_STATE atoms)
#   --build                         Configure (if needed) and build ../vkQuake2 before running
#   --dir <path>                    Override vkQuake2 repo directory (default: ../vkQuake2)
#   --basedir <path>                Override Quake II data dir containing baseq2/pak0.pak (default: ../q2_demo)
#   --debug-icd                     Use vrooom_icd.json instead of vrooom_icd_release.json
#   --vrooom-icd <path>             Override VROOOM ICD manifest path
#   --lavapipe-icd <path>           Override Lavapipe ICD manifest path
#   --stats                         Enable VROOOM_STATS=1 (VROOOM only)
#   --profile                       Enable VROOOM_PROFILE=1 (VROOOM only)
#   --perfetto <path>               Record Perfetto .pftrace to <path> (auto-builds --features perfetto)
#   --perfetto-level <frame|tile|all>
#                                   Perfetto trace detail level (default: tile)
#   --perfetto-max-mb <N>           Cap Perfetto trace file size in MiB (default: 256)
#   -h, --help                      Show this help message
#
# Examples:
#   ./scripts/run_vkquake2.sh --driver vrooom --headless --map demo1 --duration 4 --stats
#   ./scripts/run_vkquake2.sh --driver both --headless --timedemo demo1.dm2
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"

NPROC="$(nproc 2>/dev/null || echo 16)"
DEFAULT_THREADS=$(( NPROC < 16 ? NPROC : 16 ))

DRIVER="vrooom"
THREADS="$DEFAULT_THREADS"
WAVE_WIDTH=""
VK_MODE="6"
MSAA="0"
VSYNC="0"
MAP_NAME=""
TIMEDEMO=""
DURATION=""
HEADLESS=0
DO_BUILD=0
VKQ2_DIR="${VKQUAKE2_DIR:-$ROOT/../vkQuake2}"
BASEDIR="${QUAKE2_BASEDIR:-$ROOT/../q2_demo}"
DEBUG_ICD=0
VROOOM_ICD="${VROOOM_ICD:-}"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
STATS=0
PROFILE=0
PERFETTO_FILE=""
PERFETTO_LEVEL=""
PERFETTO_MAX_MB=""
EXTRA_ARGS=()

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
        --threads)      THREADS="$2"; shift 2 ;;
        --threads=*)    THREADS="${1#*=}"; shift ;;
        --wave-width)   WAVE_WIDTH="$2"; shift 2 ;;
        --wave-width=*) WAVE_WIDTH="${1#*=}"; shift ;;
        --mode)         VK_MODE="$2"; shift 2 ;;
        --mode=*)       VK_MODE="${1#*=}"; shift ;;
        --msaa)         MSAA="$2"; shift 2 ;;
        --msaa=*)       MSAA="${1#*=}"; shift ;;
        --vsync)        VSYNC="$2"; shift 2 ;;
        --vsync=*)      VSYNC="${1#*=}"; shift ;;
        --map)          MAP_NAME="$2"; shift 2 ;;
        --map=*)        MAP_NAME="${1#*=}"; shift ;;
        --timedemo)     TIMEDEMO="$2"; shift 2 ;;
        --timedemo=*)   TIMEDEMO="${1#*=}"; shift ;;
        --duration)     DURATION="$2"; shift 2 ;;
        --duration=*)   DURATION="${1#*=}"; shift ;;
        --headless)     HEADLESS=1; shift ;;
        --build)        DO_BUILD=1; shift ;;
        --dir)          VKQ2_DIR="$2"; shift 2 ;;
        --dir=*)        VKQ2_DIR="${1#*=}"; shift ;;
        --basedir)      BASEDIR="$2"; shift 2 ;;
        --basedir=*)    BASEDIR="${1#*=}"; shift ;;
        --debug-icd)    DEBUG_ICD=1; shift ;;
        --vrooom-icd)   VROOOM_ICD="$2"; shift 2 ;;
        --vrooom-icd=*) VROOOM_ICD="${1#*=}"; shift ;;
        --lavapipe-icd) LAVAPIPE_ICD="$2"; shift 2 ;;
        --lavapipe-icd=*) LAVAPIPE_ICD="${1#*=}"; shift ;;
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
    vrooom|lavapipe|both) ;;
    *) die "--driver must be vrooom, lavapipe, or both" ;;
esac

if [[ "$DRIVER" == "both" ]]; then
    HEADLESS=1
fi

if [[ "$DO_BUILD" -eq 1 ]]; then
    [[ -d "$VKQ2_DIR" ]] || die "vkQuake2 repo not found at $VKQ2_DIR"
    cmake -S "$VKQ2_DIR" -B "$VKQ2_DIR/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$VKQ2_DIR/build" -j"$(nproc)"
fi

VKQ2_BUILD="$VKQ2_DIR/build"
VKQ2_BIN="$VKQ2_BUILD/quake2"
PAK_FILE="$BASEDIR/baseq2/pak0.pak"
require_vkquake2 "$VKQ2_DIR" "$VKQ2_BIN" "$PAK_FILE" "$ROOT"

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

if [[ "$DRIVER" == "vrooom" || "$DRIVER" == "both" ]]; then
    ensure_vrooom_icd
fi
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" ]]; then
    require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
fi

TMPDIR_RUN="$(mktemp -d -t vrooom_vkquake2_XXXXXX)"
XVFB_PID=""
ATOM_HELPER_PID=""

cleanup() {
    [[ -n "$ATOM_HELPER_PID" ]] && kill "$ATOM_HELPER_PID" 2>/dev/null || true
    [[ -n "$XVFB_PID" ]] && kill "$XVFB_PID" 2>/dev/null || true
    rm -rf "$TMPDIR_RUN"
}
trap cleanup EXIT

DISPLAY_TO_USE="${DISPLAY:-:0}"
if [[ "$HEADLESS" -eq 1 ]]; then
    command -v Xvfb >/dev/null 2>&1 || die "Xvfb not found (required for --headless)"
    local_disp=""
    for d in $(seq 50 99); do
        if [[ ! -e "/tmp/.X${d}-lock" ]]; then
            local_disp=":$d"
            break
        fi
    done
    [[ -n "$local_disp" ]] || die "No free Xvfb display number found"
    Xvfb "$local_disp" -screen 0 1280x960x24 >/dev/null 2>&1 &
    XVFB_PID=$!
    sleep 0.4
    # Keep a minimal X11 client alive with _NET_WM_STATE atoms interned so vkQuake2's
    # XInternAtom(..., True) does not trigger BadAtom on bare Xvfb.
    python3 - "$local_disp" <<'PY' &
import ctypes, signal, sys, time
x11 = ctypes.CDLL("libX11.so.6")
x11.XOpenDisplay.restype = ctypes.c_void_p
x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
x11.XInternAtom.restype = ctypes.c_ulong
x11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
x11.XFlush.argtypes = [ctypes.c_void_p]
x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
dpy = x11.XOpenDisplay(sys.argv[1].encode())
if not dpy:
    sys.exit(1)
x11.XInternAtom(dpy, b"_NET_WM_STATE", 0)
x11.XInternAtom(dpy, b"_NET_WM_STATE_FULLSCREEN", 0)
x11.XFlush(dpy)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
while True:
    time.sleep(1)
PY
    ATOM_HELPER_PID=$!
    sleep 0.2
    DISPLAY_TO_USE="$local_disp"
fi

run_one() {
    local drv="$1"
    local stage="$TMPDIR_RUN/stage_$drv"
    mkdir -p "$stage/baseq2"
    ln -s "$VKQ2_BIN" "$stage/quake2"
    ln -s "$VKQ2_BUILD/ref_vk.so" "$stage/ref_vk.so"
    ln -s "$VKQ2_BUILD/baseq2/gamex64.so" "$stage/baseq2/gamex64.so"
    for f in "$BASEDIR/baseq2/"*.pak; do
        [[ -e "$f" ]] && ln -s "$f" "$stage/baseq2/$(basename "$f")"
    done

    local env_args=("DISPLAY=$DISPLAY_TO_USE")
    if [[ "$drv" == "vrooom" ]]; then
        env_args+=("VK_ICD_FILENAMES=$VROOOM_ICD" "VK_DRIVER_FILES=$VROOOM_ICD")
        env_args+=("VROOOM_THREADS=$THREADS")
        [[ -n "$WAVE_WIDTH" ]] && env_args+=("VROOOM_WAVE_WIDTH=$WAVE_WIDTH")
        [[ "$STATS" -eq 1 ]] && env_args+=("VROOOM_STATS=1")
        [[ "$PROFILE" -eq 1 ]] && env_args+=("VROOOM_PROFILE=1")
        [[ -n "$PERFETTO_FILE" ]] && env_args+=("VROOOM_TRACE_FILE=$PERFETTO_FILE")
        [[ -n "$PERFETTO_LEVEL" ]] && env_args+=("VROOOM_TRACE_LEVEL=$PERFETTO_LEVEL")
        [[ -n "$PERFETTO_MAX_MB" ]] && env_args+=("VROOOM_TRACE_MAX_MB=$PERFETTO_MAX_MB")
    else
        env_args+=("VK_ICD_FILENAMES=$LAVAPIPE_ICD" "VK_DRIVER_FILES=$LAVAPIPE_ICD")
        env_args+=("LP_NUM_THREADS=$THREADS")
    fi

    local q2_args=(
        +set vid_ref vk
        +set vid_fullscreen 0
        +set vk_mode "$VK_MODE"
        +set vk_vsync "$VSYNC"
        +set vk_msaa "$MSAA"
        +set allow_download 0
    )
    if [[ "$HEADLESS" -eq 1 ]]; then
        q2_args+=(+set s_initsound 0)
    fi
    if [[ -n "$TIMEDEMO" ]]; then
        q2_args+=(+set timedemo 1 +set nextserver quit +demomap "$TIMEDEMO")
    elif [[ -n "$MAP_NAME" ]]; then
        q2_args+=(+map "$MAP_NAME")
    fi
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        q2_args+=("${EXTRA_ARGS[@]}")
    fi

    echo "=== Running vkQuake2 on $drv (mode=$VK_MODE, msaa=$MSAA, threads=$THREADS, display=$DISPLAY_TO_USE) ==="
    local rc=0
    if [[ -n "$DURATION" ]]; then
        (cd "$stage" && timeout -s TERM "$DURATION" env "${env_args[@]}" ./quake2 "${q2_args[@]}") || rc=$?
        if [[ "$rc" -eq 124 || "$rc" -eq 143 ]]; then
            rc=0
        fi
    else
        (cd "$stage" && env "${env_args[@]}" ./quake2 "${q2_args[@]}") || rc=$?
    fi
    return "$rc"
}

if [[ "$DRIVER" == "both" ]]; then
    run_one "vrooom"
    echo ""
    run_one "lavapipe"
else
    run_one "$DRIVER"
fi
