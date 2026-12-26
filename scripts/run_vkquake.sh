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

# Launch or benchmark vkQuake on VROOOM and/or ToT Mesa Lavapipe with reproducible,
# apples-to-apples settings.
#
# Usage:
#   ./scripts/run_vkquake.sh [options] [-- <extra vkQuake args...>]
#
# Options:
#   --driver vrooom|lavapipe|swiftshader|both|all
#                                   Vulkan ICD(s) to run (default: vrooom)
#   --threads <N>                   Pin VROOOM_THREADS, LP_NUM_THREADS, SwiftShader ThreadCount (default: min(nproc, 32))
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --timedemo <demo1|demo2|demo3>  Run automated timedemo benchmark and exit cleanly on completion
#   --matrix                        Run 4 apples-to-apples points (1x/4x MSAA x ssao=0/1) with --timedemo
#   --headless                      Run under a private Xvfb display (does not touch :0 / Wayland)
#   --display auto|x11|wayland      Windowing backend when not --headless (default: auto -> x11 so both
#                                   drivers pick identical IMMEDIATE present mode; Wayland makes Lavapipe
#                                   use MAILBOX while VROOOM uses IMMEDIATE)
#   --width <W>                     Window width in pixels (default: 1024)
#   --height <H>                    Window height in pixels (default: 768)
#   --fsaa <0|2|4|8>                MSAA sample count (default: 4)
#   --ssao <0|1|2|3>                SSAO quality (0=off, 1=half-res, 2/3=full-res; default: 1)
#   --rtshadows <0|1|2|3>           Ray-traced lightmap shadows (0=off, 1=low 4spp, 2=med 8spp+entlights,
#                                   3=high 16spp; default: 0, supported by both VROOOM and Lavapipe)
#   --aniso <0|1>                   Anisotropic filtering (default: 1)
#   --vsync <0|1|2>                 Swapchain VSync (default: 0; >0 enables FIFO + VROOOM present_wait2)
#   --user-cfg                      Use ~/.vkquake config instead of an isolated apples-to-apples userdir
#   --stats                         Enable VROOOM_STATS=1 telemetry on VROOOM runs
#   --profile                       Enable VROOOM_PROFILE=1 per-shader/stage timing on VROOOM runs
#   --perfetto <path>               Record Perfetto .pftrace to <path> (auto-builds --features perfetto)
#   --perfetto-level <frame|tile|all>
#                                   Perfetto trace detail level (default: tile)
#   --perfetto-max-mb <N>           Cap Perfetto trace file size in MiB (default: 256)
#   --debug-icd                     Use vrooom_icd.json (debug) instead of vrooom_icd_release.json
#   --vrooom-icd <path>             Override VROOOM ICD manifest path
#   --lavapipe-icd <path>           Override Lavapipe ICD manifest path
#   --swiftshader-icd <path>        Override SwiftShader ICD manifest path
#   --vkquake <path>                Override vkquake binary path
#   --basedir <path>                Override Quake basedir (must contain id1/pak0.pak)
#   --userdir <path>                Override vkQuake -userdir (default: isolated temp dir)
#   --timeout <sec>                 Optional max seconds per timedemo run (0 = no timeout)
#   --verbose                       Enable VK_LOADER_DEBUG=driver,warn,error
#   --dry-run                       Print env, autoexec.cfg, and command without executing
#   -h, --help                      Show this help message
#
# Examples:
#   # Apples-to-apples timedemo (single point: 1024x768, 4x MSAA, SSAO=1, RT shadows=0, T=32, IMMEDIATE):
#   ./scripts/run_vkquake.sh --driver both --headless --timedemo demo1
#
#   # Full 4-point matrix (1x/4x MSAA x SSAO=0/1) with FPS + btop-equivalent CPU% table:
#   ./scripts/run_vkquake.sh --driver both --headless --timedemo demo1 --matrix
#
#   # Interactive side-by-side play with identical settings & on-screen FPS:
#   ./scripts/run_vkquake.sh --driver vrooom --fsaa 4 --ssao 0
#   ./scripts/run_vkquake.sh --driver lavapipe --fsaa 4 --ssao 0
#
# Apples-to-apples notes:
#   - Shareware Quake (pak0.pak without pak1.pak) skips setting `cmdline`, so vkQuake ignores
#     non-early `+...` CLI commands. This script writes pinned cvars into an isolated temporary
#     `id1/autoexec.cfg` AND forwards early `+vid_*` overrides on the CLI for CFG_ReadCvarOverrides().
#   - Pinned by default unless overridden: r_rtshadows 0, vid_vsync 0, vid_fsaa 4, vid_fsaamode 0,
#     r_ssao 1, vid_anisotropic 1, vid_filter 1, r_oit 1, r_waterwarpcompute 1, r_gpulightmapupdate 1,
#     host_maxfps 0, and identical VROOOM_THREADS == LP_NUM_THREADS.
#   - In `--headless` / `--timedemo` mode, `-listen -nolan` avoids vkQuake's 16ms unfocused SDL_Delay().
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

NPROC="$(nproc 2>/dev/null || echo 32)"
DEFAULT_THREADS="$NPROC"
if [[ "$DEFAULT_THREADS" -gt 32 ]]; then
    DEFAULT_THREADS=32
fi

DRIVER="vrooom"
THREADS="$DEFAULT_THREADS"
WAVE_WIDTH=""
TIMEDEMO=""
MATRIX=0
HEADLESS=0
DISPLAY_MODE="auto"
WIDTH=1024
HEIGHT=768
FSAA=4
SSAO=1
RTSHADOWS=0
ANISO=1
VSYNC=0
USE_USER_CFG=0
STATS=0
PROFILE=0
PERFETTO_FILE=""
PERFETTO_LEVEL=""
PERFETTO_MAX_MB=""
DEBUG_ICD=0
VROOOM_ICD="${VROOOM_ICD:-}"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
SWIFTSHADER_ICD="${SWIFTSHADER_ICD:-$(default_swiftshader_icd "$ROOT")}"
VKQUAKE_BIN="${VKQUAKE_BIN:-$ROOT/../vkQuake/build/vkquake}"
BASEDIR="${QUAKE_BASEDIR:-$ROOT/../origin-quake}"
USERDIR_OVERRIDE=""
TIMEOUT_SEC=0
VERBOSE=0
DRY_RUN=0

EXTRA_ARGS=()

usage() {
    sed -n '17,79p' "$0" | sed 's/^# \{0,1\}//'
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
        --timedemo)
            [[ $# -ge 2 ]] || die "--timedemo requires an argument"
            TIMEDEMO="$2"; shift 2 ;;
        --timedemo=*)
            TIMEDEMO="${1#*=}"; shift ;;
        --matrix)
            MATRIX=1; shift ;;
        --headless)
            HEADLESS=1; shift ;;
        --display)
            [[ $# -ge 2 ]] || die "--display requires an argument"
            DISPLAY_MODE="$2"; shift 2 ;;
        --display=*)
            DISPLAY_MODE="${1#*=}"; shift ;;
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
        --fsaa)
            [[ $# -ge 2 ]] || die "--fsaa requires an argument"
            FSAA="$2"; shift 2 ;;
        --fsaa=*)
            FSAA="${1#*=}"; shift ;;
        --ssao)
            [[ $# -ge 2 ]] || die "--ssao requires an argument"
            SSAO="$2"; shift 2 ;;
        --ssao=*)
            SSAO="${1#*=}"; shift ;;
        --rtshadows)
            [[ $# -ge 2 ]] || die "--rtshadows requires an argument"
            RTSHADOWS="$2"; shift 2 ;;
        --rtshadows=*)
            RTSHADOWS="${1#*=}"; shift ;;
        --aniso)
            [[ $# -ge 2 ]] || die "--aniso requires an argument"
            ANISO="$2"; shift 2 ;;
        --aniso=*)
            ANISO="${1#*=}"; shift ;;
        --vsync)
            [[ $# -ge 2 ]] || die "--vsync requires an argument"
            VSYNC="$2"; shift 2 ;;
        --vsync=*)
            VSYNC="${1#*=}"; shift ;;
        --user-cfg)
            USE_USER_CFG=1; shift ;;
        --stats)
            STATS=1; shift ;;
        --profile)
            PROFILE=1; shift ;;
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
        --vkquake)
            [[ $# -ge 2 ]] || die "--vkquake requires an argument"
            VKQUAKE_BIN="$2"; shift 2 ;;
        --vkquake=*)
            VKQUAKE_BIN="${1#*=}"; shift ;;
        --basedir)
            [[ $# -ge 2 ]] || die "--basedir requires an argument"
            BASEDIR="$2"; shift 2 ;;
        --basedir=*)
            BASEDIR="${1#*=}"; shift ;;
        --userdir)
            [[ $# -ge 2 ]] || die "--userdir requires an argument"
            USERDIR_OVERRIDE="$2"; shift 2 ;;
        --userdir=*)
            USERDIR_OVERRIDE="${1#*=}"; shift ;;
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
            die "Unknown option: $1 (pass extra vkQuake args after '--', or use --help)" ;;
    esac
done

case "$DRIVER" in
    vrooom|lavapipe|swiftshader|both|all) ;;
    *) die "Invalid --driver '$DRIVER' (expected vrooom|lavapipe|swiftshader|both|all)" ;;
esac

case "$DISPLAY_MODE" in
    auto|x11|wayland) ;;
    *) die "Invalid --display '$DISPLAY_MODE' (expected auto|x11|wayland)" ;;
esac

if [[ -n "$WAVE_WIDTH" ]]; then
    case "$WAVE_WIDTH" in
        4|16|64) ;;
        *) die "Invalid --wave-width '$WAVE_WIDTH' (expected 4|16|64)" ;;
    esac
fi

require_pos_int "--threads" "$THREADS"
require_pos_int "--width" "$WIDTH"
require_pos_int "--height" "$HEIGHT"
require_nonneg_int "--fsaa" "$FSAA"
require_nonneg_int "--ssao" "$SSAO"
require_nonneg_int "--rtshadows" "$RTSHADOWS"
require_nonneg_int "--aniso" "$ANISO"
require_nonneg_int "--vsync" "$VSYNC"
require_nonneg_int "--timeout" "$TIMEOUT_SEC"

if [[ "$MATRIX" -eq 1 && -z "$TIMEDEMO" ]]; then
    TIMEDEMO="demo1"
fi
if [[ -n "$TIMEDEMO" ]]; then
    TIMEDEMO="${TIMEDEMO%.dem}"
fi

if [[ -z "$VROOOM_ICD" ]]; then
    if [[ "$DEBUG_ICD" -eq 1 ]]; then
        VROOOM_ICD="$ROOT/vrooom_icd.json"
        if [[ -n "$PERFETTO_FILE" && "$DRY_RUN" -eq 0 && ( "$DRIVER" == "vrooom" || "$DRIVER" == "both" || "$DRIVER" == "all" ) ]]; then
            cargo build --manifest-path "$ROOT/Cargo.toml" -p vrooom-icd --features perfetto
        fi
    else
        VROOOM_ICD="$ROOT/vrooom_icd_release.json"
        if [[ -n "$PERFETTO_FILE" && "$DRY_RUN" -eq 0 && ( "$DRIVER" == "vrooom" || "$DRIVER" == "both" || "$DRIVER" == "all" ) ]]; then
            cargo build --manifest-path "$ROOT/Cargo.toml" --release -p vrooom-icd --features perfetto
        fi
    fi
fi

require_vkquake "$VKQUAKE_BIN" "$BASEDIR" "$ROOT"
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" || "$DRIVER" == "all" ]]; then
    require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
fi
if [[ "$DRIVER" == "swiftshader" || "$DRIVER" == "all" ]]; then
    require_swiftshader_icd "$SWIFTSHADER_ICD" "$ROOT"
fi

if [[ "$DRIVER" == "vrooom" || "$DRIVER" == "both" || "$DRIVER" == "all" ]]; then
    [[ -f "$VROOOM_ICD" ]] || die "VROOOM ICD manifest not found: $VROOOM_ICD"
fi
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" || "$DRIVER" == "all" ]]; then
    [[ -f "$LAVAPIPE_ICD" ]] || die "Lavapipe ICD manifest not found: $LAVAPIPE_ICD"
fi
if [[ "$HEADLESS" -eq 1 ]]; then
    command -v Xvfb >/dev/null 2>&1 || die "'Xvfb' not found in PATH (required for --headless)"
fi

HAS_USR_TIME=0
if [[ -x /usr/bin/time ]]; then
    HAS_USR_TIME=1
fi

is_early_vid_cvar() {
    case "$1" in
        vid_fullscreen|vid_width|vid_height|vid_refreshrate|vid_vsync|\
        vid_desktopfullscreen|vid_fsaamode|vid_fsaa|vid_borderless)
            return 0 ;;
        *)
            return 1 ;;
    esac
}

EXTRA_CLI_ARGS=()
USER_EARLY_CVAR_CLI_ARGS=()
USER_AUTOEXEC_CMDS=()
USER_OVERRIDDEN_CVARS=""

i=0
while [[ $i -lt ${#EXTRA_ARGS[@]} ]]; do
    tok="${EXTRA_ARGS[$i]}"
    if [[ "$tok" == +* ]]; then
        cmd_name="${tok#+}"
        cmd_line="$cmd_name"
        cmd_vals=()
        ((i += 1))
        while [[ $i -lt ${#EXTRA_ARGS[@]} ]]; do
            nxt="${EXTRA_ARGS[$i]}"
            if [[ "$nxt" == +* || ( "$nxt" == -* && ! "$nxt" =~ ^-[0-9] ) ]]; then
                break
            fi
            cmd_line+=" $nxt"
            cmd_vals+=("$nxt")
            ((i += 1))
        done
        if [[ -n "$TIMEDEMO" && "$cmd_name" == "quit" ]]; then
            continue
        fi
        USER_OVERRIDDEN_CVARS+="|${cmd_name}|"
        USER_AUTOEXEC_CMDS+=("$cmd_line")
        if is_early_vid_cvar "$cmd_name" && [[ ${#cmd_vals[@]} -ge 1 ]]; then
            USER_EARLY_CVAR_CLI_ARGS+=("+$cmd_name" "${cmd_vals[0]}")
        fi
    else
        EXTRA_CLI_ARGS+=("$tok")
        ((i += 1))
    fi
done

user_set_cvar() {
    [[ "$USER_OVERRIDDEN_CVARS" == *"|$1|"* ]]
}

WORKDIR="$(mktemp -d /tmp/vrooom_vkquake_XXXXXX)"
XVFB_PID=""
ACTIVE_VKQ_PID=""

cleanup() {
    if [[ -n "$ACTIVE_VKQ_PID" ]]; then
        kill -TERM "$ACTIVE_VKQ_PID" 2>/dev/null || true
    fi
    if [[ -n "$XVFB_PID" ]]; then
        kill -TERM "$XVFB_PID" 2>/dev/null || true
        wait "$XVFB_PID" 2>/dev/null || true
    fi
    rm -rf "$WORKDIR"
}
trap cleanup EXIT INT TERM

XVFB_DISPLAY=""
start_xvfb() {
    local disp_file="$WORKDIR/xvfb_display"
    : > "$disp_file"
    exec 3>"$disp_file"
    Xvfb -displayfd 3 -screen 0 "${WIDTH}x${HEIGHT}x24" -nolisten tcp >/dev/null 2>&1 &
    XVFB_PID=$!
    exec 3>&-

    local waited=0
    while [[ ! -s "$disp_file" ]]; do
        if ! kill -0 "$XVFB_PID" 2>/dev/null; then
            die "Xvfb failed to start for ${WIDTH}x${HEIGHT}x24"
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

if [[ "$HEADLESS" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
    start_xvfb
    # Prevent SDL_ShowSimpleMessageBox() from launching an interactive zenity dialog on Xvfb.
    mkdir -p "$WORKDIR/bin"
    printf '#!/bin/sh\nexit 0\n' > "$WORKDIR/bin/zenity"
    chmod +x "$WORKDIR/bin/zenity"
    export PATH="$WORKDIR/bin:$PATH"
fi

build_run_cvars() {
    local run_fsaa="$1"
    local run_ssao="$2"

    EARLY_CVAR_CLI_ARGS=()
    AUTOEXEC_CMDS=()

    if [[ "$USE_USER_CFG" -eq 0 ]]; then
        if ! user_set_cvar vid_vsync; then
            EARLY_CVAR_CLI_ARGS+=("+vid_vsync" "$VSYNC")
            AUTOEXEC_CMDS+=("vid_vsync $VSYNC")
        fi
        if ! user_set_cvar vid_fsaa; then
            EARLY_CVAR_CLI_ARGS+=("+vid_fsaa" "$run_fsaa")
            AUTOEXEC_CMDS+=("vid_fsaa $run_fsaa")
        fi
        if ! user_set_cvar vid_fsaamode; then
            EARLY_CVAR_CLI_ARGS+=("+vid_fsaamode" "0")
            AUTOEXEC_CMDS+=("vid_fsaamode 0")
        fi
        if ! user_set_cvar r_ssao; then
            AUTOEXEC_CMDS+=("r_ssao $run_ssao")
        fi
        if ! user_set_cvar r_rtshadows; then
            AUTOEXEC_CMDS+=("r_rtshadows $RTSHADOWS")
        fi
        if ! user_set_cvar vid_anisotropic; then
            AUTOEXEC_CMDS+=("vid_anisotropic $ANISO")
        fi
        if ! user_set_cvar vid_filter; then
            AUTOEXEC_CMDS+=("vid_filter 1")
        fi
        if ! user_set_cvar r_oit; then
            AUTOEXEC_CMDS+=("r_oit 1")
        fi
        if ! user_set_cvar r_waterwarpcompute; then
            AUTOEXEC_CMDS+=("r_waterwarpcompute 1")
        fi
        if ! user_set_cvar r_gpulightmapupdate; then
            AUTOEXEC_CMDS+=("r_gpulightmapupdate 1")
        fi
        if ! user_set_cvar host_maxfps; then
            AUTOEXEC_CMDS+=("host_maxfps 0")
        fi
        if [[ -z "$TIMEDEMO" ]] && ! user_set_cvar scr_showfps; then
            AUTOEXEC_CMDS+=("scr_showfps 1")
        fi
    else
        # Even with --user-cfg, timedemo mode disables vsync unless explicitly overridden.
        if [[ -n "$TIMEDEMO" ]] && ! user_set_cvar vid_vsync; then
            EARLY_CVAR_CLI_ARGS+=("+vid_vsync" "0")
        fi
    fi

    if [[ ${#USER_EARLY_CVAR_CLI_ARGS[@]} -gt 0 ]]; then
        EARLY_CVAR_CLI_ARGS+=("${USER_EARLY_CVAR_CLI_ARGS[@]}")
    fi
    if [[ ${#USER_AUTOEXEC_CMDS[@]} -gt 0 ]]; then
        AUTOEXEC_CMDS+=("${USER_AUTOEXEC_CMDS[@]}")
    fi
    if [[ -n "$TIMEDEMO" ]]; then
        AUTOEXEC_CMDS+=("timedemo $TIMEDEMO")
    fi
}

build_vkquake_args() {
    local userdir="$1"
    VKQ_ARGS=(
        -basedir "$BASEDIR"
        -window
        -width "$WIDTH"
        -height "$HEIGHT"
    )
    if [[ -n "$userdir" ]]; then
        VKQ_ARGS+=(-userdir "$userdir")
    fi
    if [[ "$HEADLESS" -eq 1 || -n "$TIMEDEMO" ]]; then
        # -listen disables the 16ms unfocused-window SDL_Delay() in Quake/platform/main.c.
        # -nolan prevents opening UDP sockets while listening.
        VKQ_ARGS+=(-listen -nolan -nosound -nojoy -noaddons)
    fi
    if [[ ${#EXTRA_CLI_ARGS[@]} -gt 0 ]]; then
        VKQ_ARGS+=("${EXTRA_CLI_ARGS[@]}")
    fi
    if [[ ${#EARLY_CVAR_CLI_ARGS[@]} -gt 0 ]]; then
        VKQ_ARGS+=("${EARLY_CVAR_CLI_ARGS[@]}")
    fi
}

EFFECTIVE_SDL_DRIVER=""
build_driver_env() {
    local drv="$1"
    local icd
    ENV_ARGS=()
    if [[ "$HEADLESS" -eq 1 ]]; then
        EFFECTIVE_SDL_DRIVER="x11 (Xvfb ${XVFB_DISPLAY:-:<xvfb>})"
        ENV_ARGS+=(-u WAYLAND_DISPLAY "DISPLAY=${XVFB_DISPLAY:-:<xvfb>}" "SDL_VIDEODRIVER=x11")
    elif [[ "$DISPLAY_MODE" == "x11" || ( "$DISPLAY_MODE" == "auto" && "$USE_USER_CFG" -eq 0 && -n "${DISPLAY:-}" ) ]]; then
        EFFECTIVE_SDL_DRIVER="x11 (DISPLAY=${DISPLAY:-:0})"
        ENV_ARGS+=(-u WAYLAND_DISPLAY "SDL_VIDEODRIVER=x11")
    elif [[ "$DISPLAY_MODE" == "wayland" ]]; then
        EFFECTIVE_SDL_DRIVER="wayland"
        ENV_ARGS+=("SDL_VIDEODRIVER=wayland")
    else
        EFFECTIVE_SDL_DRIVER="auto (env default)"
    fi

    if [[ "$drv" == "vrooom" ]]; then
        icd="$VROOOM_ICD"
        ENV_ARGS+=("VROOOM_THREADS=$THREADS")
        if [[ -n "$WAVE_WIDTH" ]]; then ENV_ARGS+=("VROOOM_WAVE_WIDTH=$WAVE_WIDTH"); fi
        if [[ "$STATS" -eq 1 ]]; then ENV_ARGS+=("VROOOM_STATS=1"); fi
        if [[ "$PROFILE" -eq 1 ]]; then ENV_ARGS+=("VROOOM_PROFILE=1"); fi
        if [[ -n "$PERFETTO_FILE" ]]; then ENV_ARGS+=("VROOOM_TRACE_FILE=$PERFETTO_FILE"); fi
        if [[ -n "$PERFETTO_LEVEL" ]]; then ENV_ARGS+=("VROOOM_TRACE_LEVEL=$PERFETTO_LEVEL"); fi
        if [[ -n "$PERFETTO_MAX_MB" ]]; then ENV_ARGS+=("VROOOM_TRACE_MAX_MB=$PERFETTO_MAX_MB"); fi
    elif [[ "$drv" == "swiftshader" ]]; then
        icd="$SWIFTSHADER_ICD"
    else
        icd="$LAVAPIPE_ICD"
        ENV_ARGS+=("LP_NUM_THREADS=$THREADS")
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

LAST_TIMEDEMO_LINE=""
LAST_TIME_FILE=""
LAST_LOG_FILE=""
RUN_SEQ=0

run_for_driver() {
    local drv="$1"
    local run_fsaa="$2"
    local run_ssao="$3"
    RUN_SEQ=$((RUN_SEQ + 1))

    LAST_TIMEDEMO_LINE=""
    LAST_TIME_FILE="$WORKDIR/time_${RUN_SEQ}_${drv}.txt"
    LAST_LOG_FILE="$WORKDIR/log_${RUN_SEQ}_${drv}.txt"
    rm -f "$LAST_TIME_FILE" "$LAST_LOG_FILE"

    build_run_cvars "$run_fsaa" "$run_ssao"

    local run_userdir=""
    if [[ -n "$USERDIR_OVERRIDE" ]]; then
        run_userdir="$USERDIR_OVERRIDE"
    elif [[ "$USE_USER_CFG" -eq 0 || -n "$TIMEDEMO" || ${#AUTOEXEC_CMDS[@]} -gt 0 ]]; then
        run_userdir="$WORKDIR/userdir_${RUN_SEQ}_${drv}"
    fi

    if [[ -n "$run_userdir" && ${#AUTOEXEC_CMDS[@]} -gt 0 && "$DRY_RUN" -eq 0 ]]; then
        mkdir -p "$run_userdir/id1"
        printf '%s\n' "${AUTOEXEC_CMDS[@]}" > "$run_userdir/id1/autoexec.cfg"
    fi

    build_driver_env "$drv"
    build_vkquake_args "$run_userdir"

    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "=== Driver: $drv ($CURRENT_ICD) | fsaa=$run_fsaa ssao=$run_ssao rts=$RTSHADOWS vsync=$VSYNC threads=$THREADS ==="
        if [[ ${#AUTOEXEC_CMDS[@]} -gt 0 ]]; then
            echo "# autoexec.cfg (in ${run_userdir}/id1/autoexec.cfg):"
            printf '  %s\n' "${AUTOEXEC_CMDS[@]}"
        fi
        printf 'env '
        printf '%q ' "${ENV_ARGS[@]}" "$VKQUAKE_BIN" "${VKQ_ARGS[@]}"
        echo ""
        return 0
    fi

    echo "[run_vkquake] Driver   : $drv ($CURRENT_ICD)" >&2
    echo "[run_vkquake] Config   : ${WIDTH}x${HEIGHT} | fsaa=${run_fsaa} | ssao=${run_ssao} | rtshadows=${RTSHADOWS} | aniso=${ANISO} | vsync=${VSYNC}" >&2
    echo "[run_vkquake] Display  : $EFFECTIVE_SDL_DRIVER | Threads: ${THREADS} (host CPUs: ${NPROC})" >&2
    if [[ "$drv" == "vrooom" ]]; then
        local extra_v=""
        if [[ -n "$WAVE_WIDTH" ]]; then extra_v+=" VROOOM_WAVE_WIDTH=$WAVE_WIDTH"; fi
        if [[ "$STATS" -eq 1 ]]; then extra_v+=" VROOOM_STATS=1"; fi
        if [[ "$PROFILE" -eq 1 ]]; then extra_v+=" VROOOM_PROFILE=1"; fi
        if [[ -n "$PERFETTO_FILE" ]]; then extra_v+=" VROOOM_TRACE_FILE=$PERFETTO_FILE"; fi
        if [[ -n "$PERFETTO_LEVEL" ]]; then extra_v+=" VROOOM_TRACE_LEVEL=$PERFETTO_LEVEL"; fi
        if [[ -n "$PERFETTO_MAX_MB" ]]; then extra_v+=" VROOOM_TRACE_MAX_MB=$PERFETTO_MAX_MB"; fi
        if [[ -n "$extra_v" ]]; then echo "[run_vkquake] VROOOM   :${extra_v}" >&2; fi
    fi
    if [[ -n "$TIMEDEMO" ]]; then
        echo "[run_vkquake] Timedemo : $TIMEDEMO" >&2
    fi

    local run_cwd="$PWD"
    if [[ "$drv" == "swiftshader" ]]; then
        run_cwd="$WORKDIR/sw_${RUN_SEQ}"
        mkdir -p "$run_cwd"
        write_swiftshader_ini "$run_cwd" "$THREADS"
    fi

    if [[ -z "$TIMEDEMO" ]]; then
        if [[ "$HAS_USR_TIME" -eq 1 ]]; then
            (cd "$run_cwd" && /usr/bin/time -f "[run_vkquake] CPU ($drv): wall=%es user=%Us sys=%Ss total_cpu=%P (btop ~= user+sys / wall / ${NPROC})" \
                env "${ENV_ARGS[@]}" "$VKQUAKE_BIN" "${VKQ_ARGS[@]}")
            return $?
        else
            (cd "$run_cwd" && env "${ENV_ARGS[@]}" "$VKQUAKE_BIN" "${VKQ_ARGS[@]}")
            return $?
        fi
    fi

    # Timedemo mode: line-buffer stdout, watch for "N frames X.X seconds Y.Y fps",
    # then send SIGTERM directly to vkquake so SDL3 posts SDL_EVENT_QUIT -> Sys_Quit()
    # -> Host_Shutdown() -> vkDestroyDevice() (ensuring VROOOM_STATS/PROFILE flushes cleanly).
    local fifo="$WORKDIR/out_${RUN_SEQ}_${drv}.fifo"
    rm -f "$fifo"
    mkfifo "$fifo"

    local cmd_prefix=()
    if [[ "$HAS_USR_TIME" -eq 1 ]]; then
        cmd_prefix=(/usr/bin/time -o "$LAST_TIME_FILE" -f "wall=%e user=%U sys=%S cpu=%P")
    fi
    if command -v stdbuf >/dev/null 2>&1; then
        cmd_prefix+=(stdbuf -oL)
    fi

    (cd "$run_cwd" && exec "${cmd_prefix[@]}" env "${ENV_ARGS[@]}" "$VKQUAKE_BIN" "${VKQ_ARGS[@]}") > "$fifo" 2>&1 &
    local outer_pid=$!
    ACTIVE_VKQ_PID="$outer_pid"

    # Helper to signal the actual vkquake child (do NOT kill /usr/bin/time itself on TERM,
    # otherwise it exits before writing CPU/wall metrics to $LAST_TIME_FILE).
    signal_vkquake() {
        local sig="$1"
        if [[ "$HAS_USR_TIME" -eq 1 ]]; then
            # /usr/bin/time -> stdbuf -> vkquake (or /usr/bin/time -> vkquake): signal direct child
            # and grandchildren so vkquake receives SIGTERM while /usr/bin/time stays alive to log.
            local cpid
            for cpid in $(pgrep -P "$outer_pid" 2>/dev/null || true); do
                pkill "-$sig" -P "$cpid" 2>/dev/null || true
                kill "-$sig" "$cpid" 2>/dev/null || true
            done
        else
            kill "-$sig" "$outer_pid" 2>/dev/null || true
        fi
    }

    local timeout_pid=""
    if [[ "$TIMEOUT_SEC" -gt 0 ]]; then
        (
            sleep "$TIMEOUT_SEC"
            echo "[run_vkquake] ERROR: Timed out after ${TIMEOUT_SEC}s; terminating vkquake ($outer_pid)" >&2
            pkill -TERM -P "$outer_pid" 2>/dev/null || true
            kill -TERM "$outer_pid" 2>/dev/null || true
            sleep 3
            pkill -KILL -P "$outer_pid" 2>/dev/null || true
            kill -KILL "$outer_pid" 2>/dev/null || true
        ) &
        timeout_pid=$!
    fi

    local kill_watchdog_pid=""
    local term_sent=0
    local line
    while IFS= read -r line || [[ -n "$line" ]]; do
        printf '%s\n' "$line"
        printf '%s\n' "$line" >> "$LAST_LOG_FILE"
        if [[ "$term_sent" -eq 0 && "$line" =~ [0-9]+[[:space:]]+frames[[:space:]]+[0-9.]+[[:space:]]+seconds[[:space:]]+[0-9.]+[[:space:]]+fps ]]; then
            LAST_TIMEDEMO_LINE="$line"
            term_sent=1
            signal_vkquake TERM
            (
                sleep 5
                pkill -KILL -P "$outer_pid" 2>/dev/null || true
                kill -KILL "$outer_pid" 2>/dev/null || true
            ) &
            kill_watchdog_pid=$!
        fi
    done < "$fifo"

    local rc=0
    wait "$outer_pid" || rc=$?
    ACTIVE_VKQ_PID=""

    if [[ -n "$kill_watchdog_pid" ]]; then
        kill "$kill_watchdog_pid" 2>/dev/null || true
        wait "$kill_watchdog_pid" 2>/dev/null || true
    fi
    if [[ -n "$timeout_pid" ]]; then
        kill "$timeout_pid" 2>/dev/null || true
        wait "$timeout_pid" 2>/dev/null || true
    fi

    if [[ -z "$LAST_TIMEDEMO_LINE" ]]; then
        echo "[run_vkquake] ERROR: $drv exited (rc=$rc) without reporting timedemo FPS" >&2
        return "${rc:-1}"
    fi
    if [[ "$rc" -ne 0 && "$rc" -ne 143 ]]; then
        echo "[run_vkquake] WARNING: $drv exited with rc=$rc after completing timedemo" >&2
    fi
    return 0
}

RESULTS_TSV="$WORKDIR/results.tsv"
: > "$RESULTS_TSV"

record_result() {
    local label="$1"
    local drv="$2"
    local td_line="$3"
    local tfile="$4"
    local lfile="$5"
    local tdata=""
    if [[ -f "$tfile" ]]; then tdata="$(tr '\n' ' ' < "$tfile")"; fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$label" "$drv" "$td_line" "$tdata" "$lfile" >> "$RESULTS_TSV"
}

print_summary() {
    python3 - "$RESULTS_TSV" "$TIMEDEMO" "$WIDTH" "$HEIGHT" "$THREADS" "$NPROC" "$RTSHADOWS" "$VSYNC" "$ANISO" "$WAVE_WIDTH" <<'PYEOF'
import os, re, sys

tsv_path, demo, w, h, threads, nproc_s, rts, vsync, aniso, wave = sys.argv[1:11]
nproc = max(1, int(nproc_s))
fps_pat = re.compile(r"(\d+)\s+frames\s+([\d.]+)\s+seconds\s+([\d.]+)\s+fps")
time_pat = re.compile(r"wall=([\d.]+)\s+user=([\d.]+)\s+sys=([\d.]+)")

def parse_log_meta(path):
    meta = {
        "sdl": "?", "present": "?", "aa": "?", "color": "?", "depth": "?",
        "fp16": False, "sops": False, "rq": False, "pw": False,
    }
    if not path or not os.path.exists(path):
        return meta
    with open(path, "r", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("SDL Video Driver:"):
                meta["sdl"] = s.split(":", 1)[1].strip()
            elif s.startswith("Using ") and s.endswith(" present mode"):
                meta["present"] = s[len("Using "):-len(" present mode")]
            elif s.endswith(" AA Samples"):
                meta["aa"] = s.split()[0] + "x"
            elif s == "Using FP16 shader arithmetic":
                meta["fp16"] = True
            elif s == "Using subgroup operations":
                meta["sops"] = True
            elif s == "Using ray queries":
                meta["rq"] = True
            elif s == "Using present wait":
                meta["pw"] = True
            elif s.startswith("Using ") and s.endswith(" color buffer format"):
                meta["color"] = s[len("Using "):-len(" color buffer format")]
            elif s.startswith("Using ") and s.endswith(" depth buffer format"):
                meta["depth"] = s[len("Using "):-len(" depth buffer format")]
    return meta

rows = []
order = []
by_label = {}
with open(tsv_path, "r") as f:
    for raw in f:
        parts = raw.rstrip("\n").split("\t")
        if len(parts) < 5:
            continue
        label, drv, td_line, tdata, lfile = parts[:5]
        m = fps_pat.search(td_line)
        fps_info = (int(m.group(1)), float(m.group(2)), float(m.group(3))) if m else None
        tm = time_pat.search(tdata)
        if tm:
            wall, user, sys_t = float(tm.group(1)), float(tm.group(2)), float(tm.group(3))
            btop_pct = ((user + sys_t) / wall / nproc * 100.0) if wall > 0 else 0.0
            eff_cores = ((user + sys_t) / wall) if wall > 0 else 0.0
            cpu_info = (wall, user, sys_t, btop_pct, eff_cores)
        else:
            cpu_info = None
        meta = parse_log_meta(lfile)
        if label not in by_label:
            order.append(label)
            by_label[label] = {}
        by_label[label][drv] = (fps_info, cpu_info, meta, td_line)

cfg_parts = [f"{demo} @ {w}x{h}", f"T={threads}/{nproc}", f"rtshadows={rts}", f"vsync={vsync}", f"aniso={aniso}"]
if wave:
    cfg_parts.append(f"W={wave}")

print()
print("=" * 98)
print(f"vkQuake Apples-to-Apples Summary ({' | '.join(cfg_parts)})")
print("=" * 98)

has_all = any("lavapipe" in by_label[l] and "vrooom" in by_label[l] and "swiftshader" in by_label[l] for l in order)
has_both = any("lavapipe" in by_label[l] and "vrooom" in by_label[l] for l in order)
if has_all:
    print(f"{'Mode':<15} {'VROOOM FPS':>13} {'Lavapipe FPS':>13} {'SwiftShdr FPS':>14} {'V/L':>7} {'V/S':>7}  {'VRM CPU':>10} {'LVP CPU':>10} {'SWS CPU':>10}")
    print("-" * 108)
    for label in order:
        vrm = by_label[label].get("vrooom")
        lvp = by_label[label].get("lavapipe")
        sws = by_label[label].get("swiftshader")
        vfps = f"{vrm[0][2]:.1f} ({vrm[0][1]:.1f}s)" if (vrm and vrm[0]) else "FAILED"
        lfps = f"{lvp[0][2]:.1f} ({lvp[0][1]:.1f}s)" if (lvp and lvp[0]) else "FAILED"
        sfps = f"{sws[0][2]:.1f} ({sws[0][1]:.1f}s)" if (sws and sws[0]) else "FAILED"
        vl = f"{vrm[0][2]/lvp[0][2]:.2f}x" if (vrm and lvp and vrm[0] and lvp[0] and lvp[0][2] > 0) else "-"
        vs = f"{vrm[0][2]/sws[0][2]:.2f}x" if (vrm and sws and vrm[0] and sws[0] and sws[0][2] > 0) else "-"
        vc = f"{vrm[1][4]:.1f}c" if (vrm and vrm[1]) else "-"
        lc = f"{lvp[1][4]:.1f}c" if (lvp and lvp[1]) else "-"
        sc = f"{sws[1][4]:.1f}c" if (sws and sws[1]) else "-"
        print(f"{label:<15} {vfps:>13} {lfps:>13} {sfps:>14} {vl:>7} {vs:>7}  {vc:>10} {lc:>10} {sc:>10}")
elif has_both:
    print(f"{'Mode':<15} {'Lavapipe FPS':>13} {'VROOOM FPS':>12} {'Speedup':>9}  {'LVP CPU(btop)':>14} {'VRM CPU(btop)':>14} {'User-s V/L':>11}")
    print("-" * 98)
    for label in order:
        lvp = by_label[label].get("lavapipe")
        vrm = by_label[label].get("vrooom")
        lfps = f"{lvp[0][2]:.1f} ({lvp[0][1]:.1f}s)" if (lvp and lvp[0]) else "FAILED"
        vfps = f"{vrm[0][2]:.1f} ({vrm[0][1]:.1f}s)" if (vrm and vrm[0]) else "FAILED"
        spd = f"{vrm[0][2]/lvp[0][2]:.2f}x" if (lvp and vrm and lvp[0] and vrm[0] and lvp[0][2] > 0) else "-"
        lcpu = f"{lvp[1][3]:.1f}% ({lvp[1][4]:.1f}c)" if (lvp and lvp[1]) else "-"
        vcpu = f"{vrm[1][3]:.1f}% ({vrm[1][4]:.1f}c)" if (vrm and vrm[1]) else "-"
        uratio = f"{vrm[1][1]/lvp[1][1]:.2f}x" if (lvp and vrm and lvp[1] and vrm[1] and lvp[1][1] > 0) else "-"
        print(f"{label:<15} {lfps:>13} {vfps:>12} {spd:>9}  {lcpu:>14} {vcpu:>14} {uratio:>11}")
else:
    print(f"{'Mode':<15} {'Driver':<10} {'FPS':>14} {'User-s':>9} {'Sys-s':>8} {'btop CPU%':>11} {'Avg Cores':>10}")
    print("-" * 98)
    for label in order:
        for drv, (fi, ci, meta, _) in by_label[label].items():
            fps_s = f"{fi[2]:.1f} ({fi[1]:.1f}s)" if fi else "FAILED"
            if ci:
                print(f"{label:<15} {drv:<10} {fps_s:>14} {ci[1]:>8.1f}s {ci[2]:>7.1f}s {ci[3]:>10.1f}% {ci[4]:>10.1f}")
            else:
                print(f"{label:<15} {drv:<10} {fps_s:>14} {'-':>9} {'-':>8} {'-':>11} {'-':>10}")

# Audit active features / present modes from the first entry for each driver
seen_drv = {}
for label in order:
    for drv, (_, _, meta, _) in by_label[label].items():
        if drv not in seen_drv:
            seen_drv[drv] = meta

print("-" * 98)
for drv, m in seen_drv.items():
    exts = []
    if m["fp16"]: exts.append("FP16")
    if m["sops"]: exts.append("subgroups")
    if m["rq"]: exts.append("ray_query" + ("(IDLE:rtshadows=0)" if rts == "0" else "(ACTIVE!)"))
    if m["pw"]: exts.append("present_wait2" + ("(IDLE:vsync=0)" if vsync == "0" else "(ACTIVE!)"))
    print(f"Audit [{drv:<8}]: sdl={m['sdl']} | present={m['present']} | rt={m['color']}+{m['depth']} | features={','.join(exts) or 'none'}")

if "lavapipe" in seen_drv and "vrooom" in seen_drv:
    lm, vm = seen_drv["lavapipe"], seen_drv["vrooom"]
    warns = []
    if lm["present"] != vm["present"]:
        warns.append(f"present mode differs (lavapipe={lm['present']} vs vrooom={vm['present']}; pass --display x11 or --headless)")
    if lm["rq"] != vm["rq"] and rts != "0":
        warns.append(f"r_rtshadows={rts} is active on Lavapipe only (pass --rtshadows 0 for apples-to-apples)")
    if lm["pw"] != vm["pw"] and vsync != "0":
        warns.append(f"vid_vsync={vsync} activates present_wait2 on VROOOM only (pass --vsync 0 for apples-to-apples)")
    if lm["color"] != vm["color"] or lm["depth"] != vm["depth"]:
        warns.append(f"render target format differs ({lm['color']}+{lm['depth']} vs {vm['color']}+{vm['depth']})")
    if warns:
        for wmsg in warns:
            print(f"WARNING        : {wmsg}")
    else:
        print("Parity check   : OK (matched present mode, formats, threads, and active shader paths)")
print("=" * 98)
PYEOF
}

run_point() {
    local label="$1"
    local p_fsaa="$2"
    local p_ssao="$3"

    if [[ "$DRIVER" == "both" || "$DRIVER" == "all" ]]; then
        run_for_driver lavapipe "$p_fsaa" "$p_ssao"
        if [[ "$DRY_RUN" -eq 0 && -n "$TIMEDEMO" ]]; then
            record_result "$label" lavapipe "$LAST_TIMEDEMO_LINE" "$LAST_TIME_FILE" "$LAST_LOG_FILE"
        fi
        if [[ "$DRIVER" == "all" ]]; then
            echo ""
            run_for_driver swiftshader "$p_fsaa" "$p_ssao"
            if [[ "$DRY_RUN" -eq 0 && -n "$TIMEDEMO" ]]; then
                record_result "$label" swiftshader "$LAST_TIMEDEMO_LINE" "$LAST_TIME_FILE" "$LAST_LOG_FILE"
            fi
        fi
        echo ""
        run_for_driver vrooom "$p_fsaa" "$p_ssao"
        if [[ "$DRY_RUN" -eq 0 && -n "$TIMEDEMO" ]]; then
            record_result "$label" vrooom "$LAST_TIMEDEMO_LINE" "$LAST_TIME_FILE" "$LAST_LOG_FILE"
        fi
    else
        run_for_driver "$DRIVER" "$p_fsaa" "$p_ssao"
        if [[ "$DRY_RUN" -eq 0 && -n "$TIMEDEMO" ]]; then
            record_result "$label" "$DRIVER" "$LAST_TIMEDEMO_LINE" "$LAST_TIME_FILE" "$LAST_LOG_FILE"
        fi
    fi
}

if [[ "$MATRIX" -eq 1 ]]; then
    run_point "1x ssao=0" 0 0
    echo ""
    run_point "4x ssao=0" 4 0
    echo ""
    run_point "1x ssao=1" 0 1
    echo ""
    run_point "4x ssao=1" 4 1
else
    point_label="${FSAA}x ssao=${SSAO}"
    if [[ "$FSAA" -eq 0 ]]; then point_label="1x ssao=${SSAO}"; fi
    run_point "$point_label" "$FSAA" "$SSAO"
fi

if [[ "$DRY_RUN" -eq 0 && -n "$TIMEDEMO" && -s "$RESULTS_TSV" ]]; then
    print_summary
fi
