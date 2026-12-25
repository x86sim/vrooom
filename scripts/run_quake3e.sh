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

# Launch or benchmark Quake3e (Vulkan renderer) with OpenArena or Quake III data
# on VROOOM and/or Mesa Lavapipe.
#
# Usage:
#   ./scripts/run_quake3e.sh [options] [-- <extra quake3e args...>]
#
# Options:
#   --driver vrooom|lavapipe|swiftshader|both|all
#                                   Vulkan ICD(s) to run (default: vrooom)
#   --threads <N>                   Set VROOOM_THREADS, LP_NUM_THREADS, SwiftShader ThreadCount
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --width <W>                     Window width in pixels (default: 1024)
#   --height <H>                    Window height in pixels (default: 768)
#   --vsync <0|1>                   r_swapInterval (default: 0)
#   --basegame <name>               Game directory: baseoa or baseq3 (default: baseoa)
#   --basepath <path>               Data path (default: /usr/share/games/openarena if present)
#   --so-dir <path>                 Native game .so dir for baseoa (default: ../openarena-gamecode/build/release-linux-x86_64/oax)
#   --map <name>                    Start directly on a map (e.g. aggressor)
#   --timedemo <demo|auto>          Replay timedemo and exit; 'auto' records a reproducible
#                                   aggressor botmatch demo once and replays it on all drivers
#   --headless                      Run under a private Xvfb display (default when --driver both|all)
#   --build                         Build ../Quake3e (Vulkan) and ../openarena-gamecode (.so)
#   --dir <path>                    Override Quake3e repo directory (default: ../Quake3e)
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
#   ./scripts/run_quake3e.sh --driver both --headless --timedemo auto --threads 16
#   ./scripts/run_quake3e.sh --driver vrooom --map aggressor
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"

NPROC="$(nproc 2>/dev/null || echo 16)"
DEFAULT_THREADS=$(( NPROC < 16 ? NPROC : 16 ))

DRIVER="vrooom"
THREADS="$DEFAULT_THREADS"
WAVE_WIDTH=""
WIDTH="1024"
HEIGHT="768"
VSYNC="0"
BASEGAME="baseoa"
BASEPATH=""
SO_DIR="${OPENARENA_SO_DIR:-$ROOT/../openarena-gamecode/build/release-linux-x86_64/oax}"
MAP_NAME=""
TIMEDEMO=""
HEADLESS=0
DO_BUILD=0
Q3_DIR="${QUAKE3E_DIR:-$ROOT/../Quake3e}"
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
    sed -n '17,52p' "$0" | sed 's/^# \{0,1\}//'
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
        --width)        WIDTH="$2"; shift 2 ;;
        --width=*)      WIDTH="${1#*=}"; shift ;;
        --height)       HEIGHT="$2"; shift 2 ;;
        --height=*)     HEIGHT="${1#*=}"; shift ;;
        --vsync)        VSYNC="$2"; shift 2 ;;
        --vsync=*)      VSYNC="${1#*=}"; shift ;;
        --basegame)     BASEGAME="$2"; shift 2 ;;
        --basegame=*)   BASEGAME="${1#*=}"; shift ;;
        --basepath)     BASEPATH="$2"; shift 2 ;;
        --basepath=*)   BASEPATH="${1#*=}"; shift ;;
        --so-dir)       SO_DIR="$2"; shift 2 ;;
        --so-dir=*)     SO_DIR="${1#*=}"; shift ;;
        --map)          MAP_NAME="$2"; shift 2 ;;
        --map=*)        MAP_NAME="${1#*=}"; shift ;;
        --timedemo)     TIMEDEMO="$2"; shift 2 ;;
        --timedemo=*)   TIMEDEMO="${1#*=}"; shift ;;
        --headless)     HEADLESS=1; shift ;;
        --build)        DO_BUILD=1; shift ;;
        --dir)          Q3_DIR="$2"; shift 2 ;;
        --dir=*)        Q3_DIR="${1#*=}"; shift ;;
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

if [[ "$DRIVER" == "both" || "$DRIVER" == "all" ]]; then
    HEADLESS=1
fi

if [[ -z "$BASEPATH" ]]; then
    if [[ -d "/usr/share/games/openarena/$BASEGAME" ]]; then
        BASEPATH="/usr/share/games/openarena"
    else
        BASEPATH="$ROOT/../q3_demo"
    fi
fi

if [[ "$DO_BUILD" -eq 1 ]]; then
    [[ -d "$Q3_DIR" ]] || die "Quake3e repo not found at $Q3_DIR"
    make -C "$Q3_DIR" -j"$(nproc)" USE_CURL=0 USE_VULKAN=1 \
        USE_OPENGL=0 USE_OPENGL_API=0 RENDERER_DEFAULT=vulkan BUILD_SERVER=0
    if [[ "$BASEGAME" == "baseoa" && -d "$ROOT/../openarena-gamecode" ]]; then
        make -C "$ROOT/../openarena-gamecode" -j"$(nproc)" \
            BUILD_GAME_QVM=0 BUILD_GAME_SO=1 \
            CFLAGS="-std=gnu11 -O2 -Wno-implicit-function-declaration"
    fi
fi

Q3_BUILD="$Q3_DIR/build/release-linux-x86_64"
Q3_BIN="$Q3_BUILD/quake3e.x64"
require_quake3e "$Q3_DIR" "$Q3_BIN" "$BASEPATH" "$BASEGAME" "$ROOT"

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

TMPDIR_RUN="$(mktemp -d -t vrooom_quake3e_XXXXXX)"
XVFB_PID=""
cleanup() {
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
    DISPLAY_TO_USE="$local_disp"
fi

HOME_STAGE="$TMPDIR_RUN/home"
mkdir -p "$HOME_STAGE/$BASEGAME"

USE_NATIVE_SO=0
if [[ "$BASEGAME" == "baseoa" && -f "$SO_DIR/uix86_64.so" ]]; then
    for so in uix86_64.so cgamex86_64.so qagamex86_64.so; do
        [[ -f "$SO_DIR/$so" ]] && ln -s "$SO_DIR/$so" "$HOME_STAGE/$BASEGAME/$so"
    done
    USE_NATIVE_SO=1
fi

common_q3_args() {
    local args=(
        +set fs_basepath "$BASEPATH"
        +set fs_homepath "$HOME_STAGE"
        +set fs_basegame "$BASEGAME"
        +set cl_renderer vulkan
        +set r_fullscreen 0
        +set r_mode -1
        +set r_customwidth "$WIDTH"
        +set r_customheight "$HEIGHT"
        +set r_swapInterval "$VSYNC"
    )
    if [[ "$USE_NATIVE_SO" -eq 1 ]]; then
        args+=(+set vm_ui 0 +set vm_cgame 0 +set vm_game 0 +set sv_pure 0)
    fi
    if [[ "$HEADLESS" -eq 1 ]]; then
        args+=(+set s_initsound 0)
    fi
    printf '%s\n' "${args[@]}"
}

# If --timedemo auto, record a deterministic 350-tick botmatch demo on aggressor once.
DEMO_TO_RUN="$TIMEDEMO"
if [[ "$TIMEDEMO" == "auto" ]]; then
    cat > "$HOME_STAGE/$BASEGAME/vrooom_rec.cfg" <<'EOF'
set g_synchronousClients 1
set bot_enable 1
devmap aggressor
wait 60
addbot sarge 4
addbot major 4
addbot grism 4
addbot ayumi 4
record oa_bench
wait 350
stoprecord
quit
EOF
    REC_ICD="$VROOOM_ICD"
    [[ -z "$REC_ICD" ]] && REC_ICD="$LAVAPIPE_ICD"
    [[ ! -f "$REC_ICD" && -f "$SWIFTSHADER_ICD" ]] && REC_ICD="$SWIFTSHADER_ICD"
    echo "=== Recording reproducible aggressor botmatch demo (oa_bench.dm_68) ==="
    mapfile -t BASE_ARGS < <(common_q3_args)
    (cd "$Q3_BUILD" && env DISPLAY="$DISPLAY_TO_USE" SDL_VIDEODRIVER=x11 SDL_AUDIODRIVER=dummy \
        VK_ICD_FILENAMES="$REC_ICD" VK_DRIVER_FILES="$REC_ICD" \
        VROOOM_THREADS="$THREADS" LP_NUM_THREADS="$THREADS" \
        "$Q3_BIN" "${BASE_ARGS[@]}" +exec vrooom_rec.cfg >/dev/null 2>&1)
    DEMO_FILE="$(ls "$HOME_STAGE/$BASEGAME/demos/"oa_bench.* 2>/dev/null | head -n 1 || true)"
    [[ -n "$DEMO_FILE" ]] || die "Failed to record oa_bench demo"
    DEMO_TO_RUN="$(basename "$DEMO_FILE")"
fi

run_one() {
    local drv="$1"
    local out_file="$2"
    local env_args=("DISPLAY=$DISPLAY_TO_USE" "SDL_VIDEODRIVER=x11")
    [[ "$HEADLESS" -eq 1 ]] && env_args+=("SDL_AUDIODRIVER=dummy")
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

    mapfile -t Q3_ARGS < <(common_q3_args)
    if [[ -n "$DEMO_TO_RUN" ]]; then
        Q3_ARGS+=(+set timedemo 1 +set nextdemo quit +demo "$DEMO_TO_RUN")
    elif [[ -n "$MAP_NAME" ]]; then
        Q3_ARGS+=(+devmap "$MAP_NAME")
    fi
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        Q3_ARGS+=("${EXTRA_ARGS[@]}")
    fi

    echo "=== Running Quake3e Vulkan on $drv (${WIDTH}x${HEIGHT}, threads=$THREADS, game=$BASEGAME) ==="
    local run_dir="$Q3_BUILD"
    if [[ "$drv" == "swiftshader" ]]; then
        run_dir="$TMPDIR_RUN/sw_q3"
        mkdir -p "$run_dir"
        write_swiftshader_ini "$run_dir" "$THREADS"
    fi
    if [[ -n "$out_file" ]]; then
        (cd "$run_dir" && env "${env_args[@]}" "$Q3_BIN" "${Q3_ARGS[@]}") 2>&1 | tee "$out_file"
    else
        (cd "$run_dir" && env "${env_args[@]}" "$Q3_BIN" "${Q3_ARGS[@]}")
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

python3 - "$VRM_LOG" "$LVP_LOG" "$SWS_LOG" "$WIDTH" "$HEIGHT" "$THREADS" "$DEMO_TO_RUN" <<'PY'
import re, sys

vrm_log, lvp_log, sws_log, w, h, threads, demo = sys.argv[1:8]

def parse(path):
    if not path:
        return None, None, None, None
    fps = frames = secs = cgame = None
    for line in open(path, encoding="latin-1", errors="replace"):
        m = re.search(r"(\d+)\s+frames,\s+([0-9.]+)\s+seconds:\s+([0-9.]+)\s+fps", line)
        if m:
            frames, secs, fps = int(m.group(1)), float(m.group(2)), float(m.group(3))
        m2 = re.search(r"CL_InitCGame:\s+([0-9.]+)\s+seconds", line)
        if m2:
            cgame = float(m2.group(1))
    return frames, secs, fps, cgame

vf, vs, vfps, vc = parse(vrm_log)
lf, ls, lfps, lc = parse(lvp_log)
sf, ss, sfps, sc = parse(sws_log)

print("")
print("=" * 78)
print(f"Quake3e Vulkan Summary ({demo} @ {w}x{h} | threads={threads})")
print("=" * 78)
print(f"VROOOM      : {vfps:.1f} fps ({vf} frames, {vs:.2f}s) | CL_InitCGame={vc}s" if vfps else "VROOOM      : N/A")
print(f"Lavapipe    : {lfps:.1f} fps ({lf} frames, {ls:.2f}s) | CL_InitCGame={lc}s" if lfps else "Lavapipe    : N/A")
if sws_log:
    print(f"SwiftShader : {sfps:.1f} fps ({sf} frames, {ss:.2f}s) | CL_InitCGame={sc}s" if sfps else "SwiftShader : N/A")
if vfps and lfps:
    print(f"VROOOM / Lavapipe    : {vfps / lfps:.2f}x")
if vfps and sfps:
    print(f"VROOOM / SwiftShader : {vfps / sfps:.2f}x")
print("=" * 78)
PY
