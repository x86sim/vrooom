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

# Launch or benchmark offline MotionMark 1.3.2 on VROOOM and/or ToT Mesa Lavapipe
# with reproducible, apples-to-apples Chrome Vulkan settings.
#
# Usage:
#   ./scripts/run_motionmark.sh [options]
#
# Options:
#   --driver vrooom|lavapipe|both   Vulkan ICD(s) to run (default: vrooom)
#   --threads <N>                   Pin VROOOM_THREADS and LP_NUM_THREADS (default: min(nproc, 32))
#   --wave-width 4|16|64            Set VROOOM_WAVE_WIDTH (VROOOM only)
#   --headless                      Run automated CDP benchmark under private Xvfb (default when --driver both)
#   --interactive                   Open visible Chrome on local offline MotionMark server (single driver)
#   --test-interval <sec>           Seconds per subtest (default: 30 = official MotionMark 1.3.2)
#   --fps <N|auto>                  Target frame rate (default: 60 for apples-to-apples; 'auto' uses MotionMark detection)
#   --iterations <N>                Number of suite iterations (default: 1)
#   --tests <t1,t2,...>             Comma-separated subset of subtests (default: all 8 MotionMark tests)
#   --width <W>                     Window/Xvfb width (default: 1280 -> standard 'medium' 900x600 stage)
#   --height <H>                    Window/Xvfb height (default: 900)
#   --graphite                      Enable Skia Graphite instead of GaneshVulkan
#   --online                        Use https://browserbench.org/MotionMark1.3.2/ instead of offline clone
#   --motionmark-dir <path>         Override offline MotionMark checkout (default: third_party/MotionMark)
#   --chrome <path>                 Override Chrome binary path
#   --debug-icd                     Use vrooom_icd.json instead of vrooom_icd_release.json
#   --vrooom-icd <path>             Override VROOOM ICD manifest path
#   --lavapipe-icd <path>           Override Lavapipe ICD manifest path
#   --stats                         Enable VROOOM_STATS=1 (VROOOM only)
#   --profile                       Enable VROOOM_PROFILE=1 (VROOOM only)
#   --json-out <path>               Save structured JSON results to <path>
#   --timeout <sec>                 Max seconds per driver run (default: 600)
#   --verbose                       Print Chrome stderr log path / loader warnings
#   -h, --help                      Show this help message
#
# Examples:
#   # Full official MotionMark 1.3.2 apples-to-apples baseline (Lavapipe vs VROOOM, offline, headless):
#   ./scripts/run_motionmark.sh --driver both --headless
#
#   # Quick 10s-per-test smoke comparison:
#   ./scripts/run_motionmark.sh --driver both --headless --test-interval 10
#
#   # Interactive local offline MotionMark in visible Chrome on VROOOM:
#   ./scripts/run_motionmark.sh --driver vrooom --interactive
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
MODE="auto"
TEST_INTERVAL=30
TARGET_FPS="60"
ITERATIONS=1
TESTS_FILTER=""
WIDTH=1280
HEIGHT=900
ENABLE_GRAPHITE=0
ONLINE=0
MOTIONMARK_DIR="$ROOT/third_party/MotionMark"
CHROME_BIN=""
DEBUG_ICD=0
VROOOM_ICD="${VROOOM_ICD:-}"
# shellcheck source=scripts/common_deps.sh
source "$ROOT/scripts/common_deps.sh"
LAVAPIPE_ICD="${LAVAPIPE_ICD:-$(default_lavapipe_icd "$ROOT")}"
STATS=0
PROFILE=0
JSON_OUT=""
TIMEOUT_SEC=600
VERBOSE=0

usage() {
    sed -n '17,57p' "$0" | sed 's/^# \{0,1\}//'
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
        --driver) DRIVER="$2"; shift 2 ;;
        --driver=*) DRIVER="${1#*=}"; shift ;;
        --threads) THREADS="$2"; shift 2 ;;
        --threads=*) THREADS="${1#*=}"; shift ;;
        --wave-width) WAVE_WIDTH="$2"; shift 2 ;;
        --wave-width=*) WAVE_WIDTH="${1#*=}"; shift ;;
        --headless) MODE="headless"; shift ;;
        --interactive) MODE="interactive"; shift ;;
        --test-interval) TEST_INTERVAL="$2"; shift 2 ;;
        --test-interval=*) TEST_INTERVAL="${1#*=}"; shift ;;
        --fps) TARGET_FPS="$2"; shift 2 ;;
        --fps=*) TARGET_FPS="${1#*=}"; shift ;;
        --iterations) ITERATIONS="$2"; shift 2 ;;
        --iterations=*) ITERATIONS="${1#*=}"; shift ;;
        --tests) TESTS_FILTER="$2"; shift 2 ;;
        --tests=*) TESTS_FILTER="${1#*=}"; shift ;;
        --width) WIDTH="$2"; shift 2 ;;
        --width=*) WIDTH="${1#*=}"; shift ;;
        --height) HEIGHT="$2"; shift 2 ;;
        --height=*) HEIGHT="${1#*=}"; shift ;;
        --graphite) ENABLE_GRAPHITE=1; shift ;;
        --online) ONLINE=1; shift ;;
        --motionmark-dir) MOTIONMARK_DIR="$2"; shift 2 ;;
        --motionmark-dir=*) MOTIONMARK_DIR="${1#*=}"; shift ;;
        --chrome) CHROME_BIN="$2"; shift 2 ;;
        --chrome=*) CHROME_BIN="${1#*=}"; shift ;;
        --debug-icd) DEBUG_ICD=1; shift ;;
        --vrooom-icd) VROOOM_ICD="$2"; shift 2 ;;
        --vrooom-icd=*) VROOOM_ICD="${1#*=}"; shift ;;
        --lavapipe-icd) LAVAPIPE_ICD="$2"; shift 2 ;;
        --lavapipe-icd=*) LAVAPIPE_ICD="${1#*=}"; shift ;;
        --stats) STATS=1; shift ;;
        --profile) PROFILE=1; shift ;;
        --json-out) JSON_OUT="$2"; shift 2 ;;
        --json-out=*) JSON_OUT="${1#*=}"; shift ;;
        --timeout) TIMEOUT_SEC="$2"; shift 2 ;;
        --timeout=*) TIMEOUT_SEC="${1#*=}"; shift ;;
        --verbose) VERBOSE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1 (use --help)" ;;
    esac
done

case "$DRIVER" in
    vrooom|lavapipe|both) ;;
    *) die "Invalid --driver '$DRIVER' (expected vrooom|lavapipe|both)" ;;
esac

if [[ "$MODE" == "auto" ]]; then
    MODE="headless"
fi

if [[ "$MODE" == "interactive" && "$DRIVER" == "both" ]]; then
    die "--interactive requires a single --driver (vrooom or lavapipe)"
fi

if [[ -z "$CHROME_BIN" ]]; then
    CHROME_BIN="$(detect_chrome)" || die "No Chrome/Chromium binary found"
fi

if [[ -z "$VROOOM_ICD" ]]; then
    if [[ "$DEBUG_ICD" -eq 1 ]]; then
        VROOOM_ICD="$ROOT/vrooom_icd.json"
    else
        VROOOM_ICD="$ROOT/vrooom_icd_release.json"
    fi
fi

if [[ "$DRIVER" == "vrooom" || "$DRIVER" == "both" ]]; then
    [[ -f "$VROOOM_ICD" ]] || die "VROOOM ICD manifest not found: $VROOOM_ICD"
fi
if [[ "$DRIVER" == "lavapipe" || "$DRIVER" == "both" ]]; then
    require_lavapipe_icd "$LAVAPIPE_ICD" "$ROOT"
fi
if [[ "$ONLINE" -eq 0 ]]; then
    [[ -f "$MOTIONMARK_DIR/MotionMark/index.html" ]] || die "Offline MotionMark not found at $MOTIONMARK_DIR/MotionMark/index.html"
fi

TMP_ROOT="$(mktemp -d /tmp/vrooom_motionmark_XXXXXX)"
HTTP_PID=""
cleanup() {
    if [[ -n "$HTTP_PID" ]]; then
        kill "$HTTP_PID" 2>/dev/null || true
        wait "$HTTP_PID" 2>/dev/null || true
    fi
    rm -rf "$TMP_ROOT"
}
trap cleanup EXIT

TARGET_URL="https://browserbench.org/MotionMark1.3.2/"
if [[ "$ONLINE" -eq 0 ]]; then
    PORT_FILE="$TMP_ROOT/http_port"
    python3 - "$MOTIONMARK_DIR" "$PORT_FILE" << 'PY' >/dev/null 2>&1 &
import functools, http.server, socketserver, sys

root_dir, port_file = sys.argv[1], sys.argv[2]

class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

class ReuseTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

handler = functools.partial(QuietHandler, directory=root_dir)
httpd = ReuseTCPServer(("127.0.0.1", 0), handler)
with open(port_file, "w") as f:
    f.write(str(httpd.server_address[1]))
httpd.serve_forever()
PY
    HTTP_PID=$!
    for _ in $(seq 1 50); do
        [[ -s "$PORT_FILE" ]] && break
        sleep 0.05
    done
    [[ -s "$PORT_FILE" ]] || die "Failed to start local MotionMark HTTP server"
    HTTP_PORT="$(cat "$PORT_FILE")"
    TARGET_URL="http://127.0.0.1:${HTTP_PORT}/MotionMark/index.html"
fi

FEATURES="Vulkan,DefaultANGLEVulkan"
if [[ "$ENABLE_GRAPHITE" -eq 1 ]]; then
    FEATURES="${FEATURES},SkiaGraphite"
fi

if [[ "$MODE" == "interactive" ]]; then
    ICD_JSON="$VROOOM_ICD"
    [[ "$DRIVER" == "lavapipe" ]] && ICD_JSON="$LAVAPIPE_ICD"
    PROFILE_DIR="$TMP_ROOT/profile_${DRIVER}"
    mkdir -p "$PROFILE_DIR"
    export VK_DRIVER_FILES="$ICD_JSON"
    export VK_ICD_FILENAMES="$ICD_JSON"
    export VK_LOADER_DEBUG="${VK_LOADER_DEBUG:-warn,error}"
    export VROOOM_THREADS="$THREADS"
    export LP_NUM_THREADS="$THREADS"
    [[ -n "$WAVE_WIDTH" && "$DRIVER" == "vrooom" ]] && export VROOOM_WAVE_WIDTH="$WAVE_WIDTH"
    [[ "$STATS" -eq 1 && "$DRIVER" == "vrooom" ]] && export VROOOM_STATS=1
    [[ "$PROFILE" -eq 1 && "$DRIVER" == "vrooom" ]] && export VROOOM_PROFILE=1
    echo "[run_motionmark] Interactive mode | Driver: $DRIVER ($ICD_JSON) | Threads: $THREADS"
    echo "[run_motionmark] URL: $TARGET_URL"
    CHROME_ARGS=(
        "--user-data-dir=$PROFILE_DIR"
        "--window-size=${WIDTH},${HEIGHT}"
        "--no-first-run" "--no-default-browser-check"
        "--ignore-gpu-blocklist" "--disable-gpu-driver-bug-workarounds"
        "--use-gl=angle" "--use-angle=vulkan" "--use-vulkan=native"
        "--enable-unsafe-webgpu" "--enable-features=$FEATURES"
        "--disable-gpu-sandbox" "--ozone-platform=x11"
    )
    [[ "$ENABLE_GRAPHITE" -eq 1 ]] && CHROME_ARGS+=("--enable-skia-graphite")
    "$CHROME_BIN" "${CHROME_ARGS[@]}" "$TARGET_URL"
    exit 0
fi

# Headless automated CDP runner (supports single driver or sequential lavapipe -> vrooom comparison)
python3 - \
    "$DRIVER" "$VROOOM_ICD" "$LAVAPIPE_ICD" "$CHROME_BIN" "$TARGET_URL" \
    "$THREADS" "$WAVE_WIDTH" "$TEST_INTERVAL" "$TARGET_FPS" "$ITERATIONS" "$TESTS_FILTER" \
    "$WIDTH" "$HEIGHT" "$ENABLE_GRAPHITE" "$FEATURES" "$STATS" "$PROFILE" \
    "$TIMEOUT_SEC" "$VERBOSE" "$TMP_ROOT" "$JSON_OUT" << 'PY'
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import websocket

(
    driver_arg, vrooom_icd, lavapipe_icd, chrome_bin, target_url,
    threads_s, wave_width, test_interval_s, target_fps_s, iterations_s, tests_filter,
    width_s, height_s, graphite_s, features, stats_s, profile_s,
    timeout_s, verbose_s, tmp_root, json_out,
) = sys.argv[1:]

threads = int(threads_s)
test_interval = int(test_interval_s)
target_fps = None if target_fps_s == "auto" else int(target_fps_s)
iterations = int(iterations_s)
width = int(width_s)
height = int(height_s)
enable_graphite = int(graphite_s) != 0
enable_stats = int(stats_s) != 0
enable_profile = int(profile_s) != 0
timeout_sec = int(timeout_s)
verbose = int(verbose_s) != 0
selected_tests = [t.strip() for t in tests_filter.split(",") if t.strip()]

drivers = ["lavapipe", "vrooom"] if driver_arg == "both" else [driver_arg]
ncpu = os.cpu_count() or 32

def pick_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def pick_free_display():
    for d in range(25, 99):
        if not os.path.exists(f"/tmp/.X{d}-lock") and not os.path.exists(f"/tmp/.X11-unix/X{d}"):
            return d
    raise RuntimeError("No free Xvfb display found in :25..:98")

def find_gpu_pid(root_pid):
    """Return PID of Chrome's --type=gpu-process child under root_pid, or None."""
    children = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/stat", "r") as f:
                s = f.read()
            rp = s.rfind(")")
            ppid = int(s[rp + 2:].split()[1])
            children.setdefault(ppid, []).append(pid)
        except Exception:
            pass
    stack = [root_pid]
    seen = set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        try:
            with open(f"/proc/{p}/cmdline", "rb") as f:
                cmd = f.read().decode("utf-8", errors="ignore")
            if "--type=gpu-process" in cmd:
                return p
        except Exception:
            pass
        for c in children.get(p, []):
            stack.append(c)
    return None

def sum_proc_tree_cpu_secs(root_pid):
    """Sum user+sys CPU seconds of root_pid and all its descendants (approx via /proc)."""
    # Map ppid -> children
    children = {}
    stats = {}
    clk = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/stat", "r") as f:
                s = f.read()
            rp = s.rfind(")")
            fields = s[rp + 2:].split()
            ppid = int(fields[1])
            utime = int(fields[11]) / clk
            stime = int(fields[12]) / clk
            children.setdefault(ppid, []).append(pid)
            stats[pid] = (utime, stime)
        except Exception:
            pass
    u_tot = 0.0
    s_tot = 0.0
    stack = [root_pid]
    seen = set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        if p in stats:
            u_tot += stats[p][0]
            s_tot += stats[p][1]
        for c in children.get(p, []):
            stack.append(c)
    return u_tot, s_tot

class CdpClient:
    def __init__(self, ws_url):
        self.ws = websocket.create_connection(ws_url, timeout=30)
        self.mid = 0

    def call(self, method, params=None):
        self.mid += 1
        req_id = self.mid
        self.ws.send(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        while True:
            raw = self.ws.recv()
            msg = json.loads(raw)
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result", {})

    def eval(self, expr):
        res = self.call("Runtime.evaluate", {
            "expression": expr,
            "returnByValue": True,
            "awaitPromise": True,
        })
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass

def run_driver(drv):
    icd = vrooom_icd if drv == "vrooom" else lavapipe_icd
    disp = pick_free_display()
    cdp_port = pick_free_port()
    pdir = os.path.join(tmp_root, f"profile_{drv}")
    os.makedirs(pdir, exist_ok=True)
    log_path = os.path.join(tmp_root, f"chrome_{drv}.log")

    print(f"\n[run_motionmark] ============================================================", flush=True)
    print(f"[run_motionmark] Driver   : {drv} ({icd})", flush=True)
    print(f"[run_motionmark] Config   : {width}x{height} | T={threads}/{ncpu} | interval={test_interval}s | iters={iterations}" +
          (f" | tests={','.join(selected_tests)}" if selected_tests else " | tests=ALL(8)"), flush=True)
    print(f"[run_motionmark] URL      : {target_url}", flush=True)

    xvfb = subprocess.Popen(
        ["Xvfb", f":{disp}", "-screen", "0", f"{width}x{height}x24", "-nolisten", "tcp"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(0.35)

    env = os.environ.copy()
    env["DISPLAY"] = f":{disp}"
    env["VK_DRIVER_FILES"] = icd
    env["VK_ICD_FILENAMES"] = icd
    env["VK_LOADER_DEBUG"] = "driver,warn,error" if verbose else "warn,error"
    env["VROOOM_THREADS"] = str(threads)
    env["LP_NUM_THREADS"] = str(threads)
    if drv == "vrooom":
        if wave_width:
            env["VROOOM_WAVE_WIDTH"] = wave_width
        if enable_stats:
            env["VROOOM_STATS"] = "1"
        if enable_profile:
            env["VROOOM_PROFILE"] = "1"

    chrome_cmd = [
        chrome_bin,
        f"--user-data-dir={pdir}",
        f"--remote-debugging-port={cdp_port}",
        f"--window-size={width},{height}",
        "--window-position=0,0",
        "--no-first-run",
        "--no-default-browser-check",
        "--ignore-gpu-blocklist",
        "--disable-gpu-driver-bug-workarounds",
        "--use-gl=angle",
        "--use-angle=vulkan",
        "--use-vulkan=native",
        "--enable-unsafe-webgpu",
        f"--enable-features={features}",
        "--disable-gpu-sandbox",
        "--ozone-platform=x11",
        "--disable-background-timer-throttling",
        "--disable-backgrounding-occluded-windows",
        "--disable-renderer-backgrounding",
    ]
    if enable_graphite:
        chrome_cmd.append("--enable-skia-graphite")
    chrome_cmd.append("about:blank")

    log_f = open(log_path, "w")
    chrome = subprocess.Popen(chrome_cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    browser_cdp = None
    page_cdp = None
    gpu_fallback = False
    try:
        # 1. Connect to browser CDP endpoint and audit GPU/Skia/Vulkan state.
        browser_ws = None
        for _ in range(100):
            if chrome.poll() is not None:
                raise RuntimeError(f"Chrome exited prematurely ({chrome.returncode})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/version", timeout=1) as r:
                    browser_ws = json.loads(r.read())["webSocketDebuggerUrl"]
                break
            except Exception:
                time.sleep(0.2)
        if not browser_ws:
            raise RuntimeError("Timed out waiting for Chrome CDP endpoint")

        browser_cdp = CdpClient(browser_ws)
        sys_info = browser_cdp.call("SystemInfo.getInfo")
        gpu = sys_info.get("gpu", {})
        fstatus = gpu.get("featureStatus", {})
        aux = gpu.get("auxAttributes", {})
        gl_renderer = aux.get("glRenderer", "unknown")
        skia_backend = aux.get("skiaBackendType", "unknown")
        display_type = aux.get("displayType", "unknown")
        audit = {
            "glRenderer": gl_renderer,
            "skiaBackendType": skia_backend,
            "displayType": display_type,
            "vulkan": fstatus.get("vulkan"),
            "2d_canvas": fstatus.get("2d_canvas"),
            "gpu_compositing": fstatus.get("gpu_compositing"),
            "rasterization": fstatus.get("rasterization"),
            "webgl": fstatus.get("webgl"),
        }
        print(f"[run_motionmark] Audit    : skia={skia_backend} | display={display_type} | "
              f"vk={audit['vulkan']} | canvas2d={audit['2d_canvas']} | comp={audit['gpu_compositing']}", flush=True)
        print(f"[run_motionmark] Renderer : {gl_renderer}", flush=True)

        # Verify expected ICD and hardware Vulkan acceleration (no silent SwiftShader fallback!).
        # Under Skia GraphiteDawnVulkan, Chrome reports featureStatus.vulkan = disabled_off
        # because Dawn owns Vulkan directly rather than legacy Ganesh Vulkan.
        vk_ok = (audit["vulkan"] == "enabled_on") or (
            enable_graphite and "GraphiteDawnVulkan" in skia_backend
        )
        if not vk_ok or audit["2d_canvas"] != "enabled" or audit["gpu_compositing"] != "enabled":
            raise RuntimeError(f"GPU/Vulkan acceleration not enabled: {audit}")
        if drv == "vrooom" and "VROOOM" not in gl_renderer:
            raise RuntimeError(f"Expected VROOOM renderer, got: {gl_renderer}")
        if drv == "lavapipe" and "llvmpipe" not in gl_renderer:
            raise RuntimeError(f"Expected llvmpipe renderer, got: {gl_renderer}")
        initial_gpu_pid = find_gpu_pid(chrome.pid)
        gpu_restarts = 0
        gpu_fallback = False
        first_crash_test = None

        # 2. Connect to page target and navigate to MotionMark.
        page_ws = None
        for _ in range(50):
            with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1) as r:
                pages = json.loads(r.read())
            for p in pages:
                if p.get("type") == "page" and "webSocketDebuggerUrl" in p:
                    page_ws = p["webSocketDebuggerUrl"]
                    break
            if page_ws:
                break
            time.sleep(0.15)
        if not page_ws:
            raise RuntimeError("No inspectable Chrome page target found")

        page_cdp = CdpClient(page_ws)
        page_cdp.call("Page.enable")
        page_cdp.call("Runtime.enable")
        page_cdp.call("Page.navigate", {"url": target_url})

        # 3. Wait for MotionMark frame-rate calibration to complete (#start-button enabled).
        t_load = time.monotonic()
        ready_info = None
        while time.monotonic() - t_load < 45.0:
            info = page_cdp.eval("""(() => {
                const btn = document.getElementById('start-button');
                if (!btn || !window.benchmarkController) return {ready: false};
                return {
                    ready: !btn.disabled,
                    btnText: btn.textContent,
                    fps: benchmarkController.benchmarkDefaultParameters['frame-rate'],
                    sysFps: benchmarkController.benchmarkDefaultParameters['system-frame-rate'],
                    innerW: window.innerWidth,
                    innerH: window.innerHeight,
                };
            })()""")
            if info and info.get("ready"):
                ready_info = info
                break
            time.sleep(0.25)
        if not ready_info:
            raise RuntimeError("Timed out waiting for MotionMark frame-rate calibration")

        print(f"[run_motionmark] Ready    : detected={ready_info['sysFps']}fps (target={ready_info['fps']}fps) | "
              f"viewport={ready_info['innerW']}x{ready_info['innerH']}", flush=True)

        # 4. Configure parameters & install lightweight progress tracker without altering benchmark math.
        fps_override_js = (
            f"params['system-frame-rate'] = {target_fps}; params['frame-rate'] = {target_fps};"
            if target_fps is not None else ""
        )
        setup_js = f"""(() => {{
            const params = benchmarkController.benchmarkDefaultParameters;
            params['test-interval'] = {test_interval};
            {fps_override_js}
            benchmarkRunnerClient.iterationCount = {iterations};
            const filter = {json.dumps(selected_tests)};
            if (filter.length > 0) {{
                Suites[0].tests = Suites[0].tests.filter(t => filter.includes(t.name));
                if (Suites[0].tests.length === 0) throw new Error('No tests matched filter: ' + filter.join(','));
            }}
            window.__mm_completed = [];
            window.__mm_current = null;
            const origWill = benchmarkRunnerClient.willRunTest;
            benchmarkRunnerClient.willRunTest = function(suite, test) {{
                window.__mm_current = test.name;
                if (origWill) return origWill.apply(this, arguments);
            }};
            const origDid = benchmarkRunnerClient.didRunTest;
            benchmarkRunnerClient.didRunTest = function(testData) {{
                if (origDid) origDid.apply(this, arguments);
                const r = testData[Strings.json.result];
                let devPct = 0;
                try {{
                    const bs = r[Strings.json.complexity][Strings.json.bootstrap];
                    devPct = Statistics.largestDeviationPercentage(bs.confidenceLow, bs.median, bs.confidenceHigh) * 100;
                }} catch (e) {{}}
                window.__mm_completed.push({{
                    name: window.__mm_current,
                    score: r ? r[Strings.json.score] : 0,
                    devPct: devPct,
                }});
            }};
            benchmarkController.startBenchmark();
            const cfg = (document.body.className.match(/small|medium|large/) || ['unknown'])[0];
            return {{config: cfg, testCount: Suites[0].tests.length, targetFps: params['frame-rate']}};
        }})()"""
        start_info = page_cdp.eval(setup_js)
        print(f"[run_motionmark] Running  : stage={start_info['config']} | target={start_info['targetFps']}fps | "
              f"{start_info['testCount']} tests x {test_interval}s x {iterations} iter ...", flush=True)

        u0, s0 = sum_proc_tree_cpu_secs(chrome.pid)
        t_bench0 = time.monotonic()
        printed = 0
        final_res = None

        while time.monotonic() - t_bench0 < timeout_sec:
            if chrome.poll() is not None:
                raise RuntimeError(f"Chrome exited mid-benchmark (code={chrome.returncode})")
            st = page_cdp.eval("""(() => {
                const done = !!(document.getElementById('results') &&
                                document.getElementById('results').classList.contains('selected'));
                const out = {
                    done: done,
                    current: window.__mm_current,
                    completed: window.__mm_completed || [],
                };
                if (done && window.benchmarkRunnerClient && benchmarkRunnerClient.results) {
                    const db = benchmarkRunnerClient.results;
                    const iters = db.results;
                    const score = db.score;
                    const devPct = Statistics.largestDeviationPercentage(db.scoreLowerBound, score, db.scoreUpperBound) * 100;
                    const it0 = iters[0];
                    const suiteTests = it0[Strings.json.results.tests]['MotionMark'] || {};
                    const tests = {};
                    for (const tname of Object.keys(suiteTests)) {
                        let sSum = 0, loSum = 0, hiSum = 0, devSum = 0;
                        for (const it of iters) {
                            const tval = it[Strings.json.results.tests]['MotionMark'][tname];
                            sSum += tval[Strings.json.score];
                            loSum += tval[Strings.json.scoreLowerBound];
                            hiSum += tval[Strings.json.scoreUpperBound];
                            try {
                                const bs = tval[Strings.json.complexity][Strings.json.bootstrap];
                                devSum += Statistics.largestDeviationPercentage(bs.confidenceLow, bs.median, bs.confidenceHigh) * 100;
                            } catch (e) {}
                        }
                        const n = iters.length || 1;
                        tests[tname] = {
                            score: sSum / n,
                            devPct: devSum / n,
                            lower: loSum / n,
                            upper: hiSum / n,
                        };
                    }
                    out.final = {
                        version: db.version,
                        fps: db._targetFrameRate,
                        score: score,
                        devPct: devPct,
                        lower: db.scoreLowerBound,
                        upper: db.scoreUpperBound,
                        tests: tests,
                    };
                }
                return out;
            })()""")
            completed = st.get("completed") or []
            while printed < len(completed):
                c = completed[printed]
                cur_gpu_pid = find_gpu_pid(chrome.pid)
                tag = ""
                if cur_gpu_pid != initial_gpu_pid:
                    gpu_restarts += 1
                    if first_crash_test is None:
                        first_crash_test = c["name"]
                    tag = f"  [WARN: gpu-process PID changed {initial_gpu_pid} -> {cur_gpu_pid}!]"
                    initial_gpu_pid = cur_gpu_pid
                print(f"  [{drv:<8}] {c['name']:<14} : {c['score']:8.2f} (±{c['devPct']:.2f}%){tag}", flush=True)
                printed += 1
            if st.get("done") and st.get("final"):
                final_res = st["final"]
                break
            time.sleep(1.0)

        if not final_res:
            raise RuntimeError(f"Timed out after {timeout_sec}s waiting for MotionMark completion")

        # Post-run GPU audit: catch any mid-run GPU crash or software/SwiftShader fallback!
        post_info = browser_cdp.call("SystemInfo.getInfo")
        post_gpu = post_info.get("gpu", {})
        post_fs = post_gpu.get("featureStatus", {})
        post_aux = post_gpu.get("auxAttributes", {})
        post_renderer = post_aux.get("glRenderer", "unknown")
        post_skia = post_aux.get("skiaBackendType", "unknown")
        post_vk = post_fs.get("vulkan")
        post_c2d = post_fs.get("2d_canvas")
        post_comp = post_fs.get("gpu_compositing")
        expected_substr = "VROOOM" if drv == "vrooom" else "llvmpipe"
        post_vk_ok = (post_vk == "enabled_on") or (
            enable_graphite and "GraphiteDawnVulkan" in post_skia
        )
        if (not post_vk_ok or post_c2d != "enabled" or post_comp != "enabled"
                or expected_substr not in post_renderer or gpu_restarts > 0):
            gpu_fallback = True
            print(f"  [{drv:<8}] *** GPU CRASH / FALLBACK DETECTED (restarts={gpu_restarts}, first_at={first_crash_test}) ***", flush=True)
            print(f"  [{drv:<8}] Post-run audit: skia={post_skia} | vk={post_vk} | canvas2d={post_c2d} | comp={post_comp} | {post_renderer}", flush=True)

        wall_s = time.monotonic() - t_bench0
        u1, s1 = sum_proc_tree_cpu_secs(chrome.pid)
        user_s = max(0.0, u1 - u0)
        sys_s = max(0.0, s1 - s0)
        avg_cores = (user_s + sys_s) / max(wall_s, 1e-6)

        print(f"  [{drv:<8}] {'OVERALL':<14} : {final_res['score']:8.2f} (±{final_res['devPct']:.2f}%) @ {final_res['fps']}fps | "
              f"wall={wall_s:.1f}s | CPU={avg_cores:.1f}c (u={user_s:.1f}s s={sys_s:.1f}s)" +
              (" | INVALID(GPU_FALLBACK)" if gpu_fallback else " | GPU_OK"), flush=True)

        return {
            "driver": drv,
            "icd": icd,
            "audit": audit,
            "post_audit": {
                "glRenderer": post_renderer,
                "skiaBackendType": post_skia,
                "vulkan": post_vk,
                "2d_canvas": post_c2d,
                "gpu_compositing": post_comp,
                "gpu_restarts": gpu_restarts,
                "first_crash_test": first_crash_test,
                "gpu_fallback": gpu_fallback,
            },
            "stage": start_info["config"],
            "detected_fps": ready_info["sysFps"],
            "wall_s": wall_s,
            "user_s": user_s,
            "sys_s": sys_s,
            "avg_cores": avg_cores,
            "final": final_res,
        }
    finally:
        if page_cdp:
            page_cdp.close()
        if browser_cdp:
            browser_cdp.close()
        try:
            chrome.terminate()
            chrome.wait(timeout=5)
        except Exception:
            try:
                chrome.kill()
                chrome.wait(timeout=3)
            except Exception:
                pass
        try:
            xvfb.terminate()
            xvfb.wait(timeout=3)
        except Exception:
            try:
                xvfb.kill()
            except Exception:
                pass
        log_f.close()
        if verbose or enable_stats or enable_profile or gpu_fallback:
            with open(log_path, "r") as f:
                txt = f.read()
            if txt.strip():
                print(f"--- [{drv}] Chrome/Driver stderr ({len(txt)} B) ---")
                for line in txt.splitlines()[-80:]:
                    print("  ", line)

results = {}
for drv in drivers:
    results[drv] = run_driver(drv)

# Print final summary table
print("\n" + "=" * 98)
print(f"MotionMark 1.3.2 Apples-to-Apples Summary ({width}x{height} medium 900x600 | T={threads}/{ncpu} | interval={test_interval}s | iters={iterations})")
print("=" * 98)
if len(drivers) == 2:
    lvp = results["lavapipe"]
    vrm = results["vrooom"]
    test_order = list(lvp["final"]["tests"].keys())
    print(f"{'Subtest':<18} {'Lavapipe':>18} {'VROOOM':>18} {'Ratio (V/L)':>14}")
    print("-" * 98)
    for t in test_order:
        ls = lvp["final"]["tests"][t]
        vs = vrm["final"]["tests"].get(t, {"score": 0.0, "devPct": 0.0})
        ratio = vs["score"] / ls["score"] if ls["score"] > 0 else 0.0
        print(f"{t:<18} {ls['score']:8.2f} (±{ls['devPct']:4.1f}%) {vs['score']:8.2f} (±{vs['devPct']:4.1f}%) {ratio:13.2f}x")
    print("-" * 98)
    lf = lvp["final"]
    vf = vrm["final"]
    ov_ratio = vf["score"] / lf["score"] if lf["score"] > 0 else 0.0
    print(f"{'OVERALL SCORE':<18} {lf['score']:8.2f} (±{lf['devPct']:4.1f}%) {vf['score']:8.2f} (±{vf['devPct']:4.1f}%) {ov_ratio:13.2f}x")
    print(f"{'Avg Cores / Wall':<18} {lvp['avg_cores']:6.1f}c ({lvp['wall_s']:5.1f}s)   {vrm['avg_cores']:6.1f}c ({vrm['wall_s']:5.1f}s)")
    print("-" * 98)
    for drv in drivers:
        r = results[drv]
        a = r["audit"]
        pa = r.get("post_audit", {})
        status_str = "GPU_OK" if not pa.get("gpu_fallback") else f"GPU_FALLBACK(restarts={pa.get('gpu_restarts')},first={pa.get('first_crash_test')})"
        print(f"Audit [{drv:<8}]: {status_str} | skia={a['skiaBackendType']} | {a['displayType']} | vk={a['vulkan']} | canvas2d={a['2d_canvas']} | "
              f"stage={r['stage']} | fps={r['final']['fps']} | {a['glRenderer']}")
else:
    r = results[drivers[0]]
    f = r["final"]
    print(f"{'Subtest':<18} {'Score':>10} {'Confidence':>12}")
    print("-" * 98)
    for t, tv in f["tests"].items():
        print(f"{t:<18} {tv['score']:10.2f}   ±{tv['devPct']:5.2f}%")
    print("-" * 98)
    print(f"{'OVERALL SCORE':<18} {f['score']:10.2f}   ±{f['devPct']:5.2f}%  (@ {f['fps']}fps | {r['avg_cores']:.1f} avg cores | {r['wall_s']:.1f}s)")
    a = r["audit"]
    pa = r.get("post_audit", {})
    status_str = "GPU_OK" if not pa.get("gpu_fallback") else f"GPU_FALLBACK(restarts={pa.get('gpu_restarts')},first={pa.get('first_crash_test')})"
    print(f"Audit [{r['driver']:<8}]: {status_str} | skia={a['skiaBackendType']} | {a['displayType']} | vk={a['vulkan']} | canvas2d={a['2d_canvas']} | "
          f"stage={r['stage']} | {a['glRenderer']}")
print("=" * 98)

if json_out:
    with open(json_out, "w") as jf:
        json.dump(results, jf, indent=2)
    print(f"[run_motionmark] Wrote JSON report to {json_out}")
PY
