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

# Build unmodified third_party/vkcube (krh/vkcube) and run it on VROOOM!
# Usage:
#   ./scripts/run_vkcube.sh [--debug|--release] [-- vkcube_args...]
# Examples:
#   ./scripts/run_vkcube.sh --release -- -m wayland -w 640 -h 640
#   ./scripts/run_vkcube.sh --release -- -n -w 512 -h 512 -o /tmp/vrooom_vkcube.png
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VKCUBE_DIR="$ROOT/third_party/vkcube"
PROFILE="release"
VKCUBE_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --release) PROFILE="release"; shift ;;
        --debug) PROFILE="debug"; shift ;;
        --) shift; VKCUBE_ARGS+=("$@"); break ;;
        *) VKCUBE_ARGS+=("$1"); shift ;;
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

BUILD_DIR="$ROOT/target/vkcube-build"
mkdir -p "$BUILD_DIR"

XDG_XML="/usr/share/wayland-protocols/stable/xdg-shell/xdg-shell.xml"
wayland-scanner client-header "$XDG_XML" "$BUILD_DIR/xdg-shell-protocol.h"
wayland-scanner private-code "$XDG_XML" "$BUILD_DIR/xdg-shell-protocol.c"

glslangValidator -V -x "$VKCUBE_DIR/vkcube.vert" -o "$BUILD_DIR/vkcube.vert.spv.h" >/dev/null
glslangValidator -V -x "$VKCUBE_DIR/vkcube.frag" -o "$BUILD_DIR/vkcube.frag.spv.h" >/dev/null

EXTRA_CFLAGS=()
EXTRA_LIBS=()

# If libpng-dev (png.h) is not installed on the host, provide a tiny zlib-backed
# PNG writer shim so unmodified third_party/vkcube compiles cleanly (including -n/-o PNG!).
if [[ ! -f /usr/include/png.h ]]; then
    cat > "$BUILD_DIR/png.h" <<'PNG_EOF'
#ifndef VROOOM_MINIMAL_PNG_H
#define VROOOM_MINIMAL_PNG_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#define PNG_LIBPNG_VER_STRING "1.6.0"
#define PNG_COLOR_TYPE_RGBA 6
#define PNG_INTERLACE_NONE 0
#define PNG_COMPRESSION_TYPE_DEFAULT 0
#define PNG_FILTER_TYPE_DEFAULT 0
#define PNG_TRANSFORM_IDENTITY 0

typedef uint8_t *png_bytep;
typedef struct { uint32_t rowbytes; } png_row_info, *png_row_infop;
typedef struct _vrooom_png_struct *png_structp;
typedef struct _vrooom_png_info *png_infop;
typedef void (*png_user_transform_ptr)(png_structp, png_row_infop, png_bytep);

struct _vrooom_png_info { int dummy; };
struct _vrooom_png_struct {
    FILE *fp;
    uint32_t width, height;
    uint8_t **rows;
    png_user_transform_ptr transform;
};

static inline png_structp png_create_write_struct(const char *v, void *a, void *b, void *c) {
    (void)v; (void)a; (void)b; (void)c;
    return (png_structp)calloc(1, sizeof(struct _vrooom_png_struct));
}
static inline png_infop png_create_info_struct(png_structp p) {
    (void)p;
    return (png_infop)calloc(1, sizeof(struct _vrooom_png_info));
}
static inline void png_init_io(png_structp p, FILE *f) { p->fp = f; }
static inline void png_set_IHDR(
    png_structp p, png_infop i, uint32_t w, uint32_t h, int bd, int ct, int il, int cm, int fm) {
    (void)i; (void)bd; (void)ct; (void)il; (void)cm; (void)fm;
    p->width = w; p->height = h;
}
static inline void png_write_info(png_structp p, png_infop i) { (void)p; (void)i; }
static inline void png_set_rows(png_structp p, png_infop i, uint8_t **rows) {
    (void)i; p->rows = rows;
}
static inline void png_set_write_user_transform_fn(png_structp p, png_user_transform_ptr fn) {
    p->transform = fn;
}
static inline void _vrooom_png_be32(uint8_t *dst, uint32_t v) {
    dst[0] = (v >> 24) & 0xFF; dst[1] = (v >> 16) & 0xFF;
    dst[2] = (v >> 8) & 0xFF;  dst[3] = v & 0xFF;
}
static inline void _vrooom_png_chunk(FILE *f, const char tag[4], const uint8_t *data, uint32_t len) {
    uint8_t hdr[8];
    _vrooom_png_be32(hdr, len);
    memcpy(hdr + 4, tag, 4);
    fwrite(hdr, 1, 8, f);
    if (len) fwrite(data, 1, len, f);
    uLong crc = crc32(0L, Z_NULL, 0);
    crc = crc32(crc, (const Bytef *)tag, 4);
    if (len) crc = crc32(crc, data, len);
    uint8_t crc_be[4];
    _vrooom_png_be32(crc_be, (uint32_t)crc);
    fwrite(crc_be, 1, 4, f);
}
static inline void png_write_png(png_structp p, png_infop i, int t, void *params) {
    (void)i; (void)t; (void)params;
    uint32_t rb = p->width * 4;
    size_t raw_sz = (size_t)p->height * (1 + rb);
    uint8_t *raw = (uint8_t *)malloc(raw_sz);
    for (uint32_t y = 0; y < p->height; y++) {
        uint8_t *dst = raw + (size_t)y * (1 + rb);
        dst[0] = 0;
        memcpy(dst + 1, p->rows[y], rb);
        if (p->transform) {
            png_row_info ri = { rb };
            p->transform(p, &ri, dst + 1);
        }
    }
    uLongf comp_sz = compressBound(raw_sz);
    uint8_t *comp = (uint8_t *)malloc(comp_sz);
    compress2(comp, &comp_sz, raw, raw_sz, Z_DEFAULT_COMPRESSION);
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    fwrite(sig, 1, 8, p->fp);
    uint8_t ihdr[13];
    _vrooom_png_be32(ihdr + 0, p->width);
    _vrooom_png_be32(ihdr + 4, p->height);
    ihdr[8] = 8; ihdr[9] = 6; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
    _vrooom_png_chunk(p->fp, "IHDR", ihdr, 13);
    _vrooom_png_chunk(p->fp, "IDAT", comp, (uint32_t)comp_sz);
    _vrooom_png_chunk(p->fp, "IEND", NULL, 0);
    free(comp);
    free(raw);
}
static inline void png_destroy_write_struct(png_structp *pp, png_infop *ip) {
    if (pp && *pp) { free(*pp); *pp = NULL; }
    if (ip && *ip) { free(*ip); *ip = NULL; }
}
#endif
PNG_EOF
    EXTRA_LIBS+=("-lz")
else
    EXTRA_LIBS+=("-lpng")
fi

# Check gbm library link availability
DRM_CFLAGS="$(pkg-config --cflags libdrm)"
DRM_LIBS="$(pkg-config --libs libdrm)"

clang -O2 -std=c11 -DENABLE_WAYLAND \
    -I"$BUILD_DIR" -I"$VKCUBE_DIR" $DRM_CFLAGS \
    "${EXTRA_CFLAGS[@]}" \
    "$VKCUBE_DIR/main.c" \
    "$VKCUBE_DIR/cube.c" \
    "$VKCUBE_DIR/esTransform.c" \
    "$BUILD_DIR/xdg-shell-protocol.c" \
    -lvulkan -lwayland-client -lgbm $DRM_LIBS "${EXTRA_LIBS[@]}" -lm \
    -o "$BUILD_DIR/vkcube"

export VK_DRIVER_FILES="$ICD_JSON"
export VK_LOADER_DEBUG="${VK_LOADER_DEBUG:-warn,error}"
export VROOOM_DEBUG_WSI="${VROOOM_DEBUG_WSI:-1}"
export VROOOM_WAVE_WIDTH="${VROOOM_WAVE_WIDTH:-64}"

exec "$BUILD_DIR/vkcube" "${VKCUBE_ARGS[@]}"
