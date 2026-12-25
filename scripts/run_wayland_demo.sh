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

# Build and launch VROOOM's live Wayland Vulkan spinning triangle window!
# Usage:
#   ./scripts/run_wayland_demo.sh [--release] [--frames N]
#   (Default: --frames 0 = stays open until you close the window!)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="debug"
FRAMES="0"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --release) PROFILE="release"; shift ;;
        --debug) PROFILE="debug"; shift ;;
        --frames) FRAMES="${2:?missing frame count}"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [[ "$PROFILE" == "release" ]]; then
    cargo build --release -p vrooom-icd --manifest-path "$ROOT/Cargo.toml"
    ICD_JSON="$ROOT/vrooom_icd_release.json"
    LIB_PATH="$ROOT/target/release/libvulkan_vrooom.so"
else
    cargo build -p vrooom-icd --manifest-path "$ROOT/Cargo.toml"
    ICD_JSON="$ROOT/vrooom_icd.json"
    LIB_PATH="$ROOT/target/debug/libvulkan_vrooom.so"
fi

cat > "$ICD_JSON" <<EOF
{
    "file_format_version": "1.0.1",
    "ICD": {
        "library_path": "$LIB_PATH",
        "api_version": "1.4.369",
        "library_arch": "64"
    }
}
EOF

TMPDIR="/tmp/vrooom_demo_$$"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

XDG_XML="/usr/share/wayland-protocols/stable/xdg-shell/xdg-shell.xml"
wayland-scanner client-header "$XDG_XML" "$TMPDIR/xdg-shell-client-protocol.h"
wayland-scanner private-code "$XDG_XML" "$TMPDIR/xdg-shell-client-protocol.c"
glslangValidator -V "$ROOT/tests/shaders/spin_tri.vert" -o "$TMPDIR/spin_tri.vert.spv" >/dev/null
glslangValidator -V "$ROOT/tests/shaders/tri.frag" -o "$TMPDIR/tri.frag.spv" >/dev/null
clang -O2 -Wall -Wextra -I"$TMPDIR" \
    "$ROOT/tests/wayland_window.c" "$TMPDIR/xdg-shell-client-protocol.c" \
    -lvulkan -lwayland-client -lm -o "$TMPDIR/wayland_window"

export VK_DRIVER_FILES="$ICD_JSON"
export VK_LOADER_DEBUG="${VK_LOADER_DEBUG:-warn,error}"
export VROOOM_DEBUG_WSI="${VROOOM_DEBUG_WSI:-1}"
export VROOOM_WAVE_WIDTH="${VROOOM_WAVE_WIDTH:-64}"

exec "$TMPDIR/wayland_window" "$TMPDIR/spin_tri.vert.spv" "$TMPDIR/tri.frag.spv" --frames "$FRAMES"
