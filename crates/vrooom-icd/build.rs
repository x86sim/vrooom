// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn env_for_target(base: &str, target: &str) -> Option<String> {
    let target_us = target.replace('-', "_");
    let non_empty = |k: String| env::var(k).ok().filter(|v| !v.trim().is_empty());
    non_empty(format!("{base}_{target_us}"))
        .or_else(|| non_empty(format!("{base}_{}", target_us.to_ascii_uppercase())))
        .or_else(|| non_empty(base.to_string()))
}

fn find_wayland_protocols_dir() -> Option<PathBuf> {
    if let Ok(dir) = env::var("WAYLAND_PROTOCOLS_DIR") {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Ok(out) = Command::new("pkg-config")
        .args(["--variable=pkgdatadir", "wayland-protocols"])
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                let p = PathBuf::from(s);
                if p.is_dir() {
                    return Some(p);
                }
            }
        }
    }
    let fallback = PathBuf::from("/usr/share/wayland-protocols");
    fallback.is_dir().then_some(fallback)
}

struct XcbPresentProbe {
    available: bool,
    cflags: Vec<String>,
    link_dirs: Vec<String>,
}

fn probe_xcb_present(
    cc: &str,
    extra_cflags: &[String],
    target: &str,
    host: &str,
) -> XcbPresentProbe {
    let mut cflags = Vec::new();
    let mut link_dirs = Vec::new();
    let pkg_config = env_for_target("PKG_CONFIG", target).unwrap_or_else(|| "pkg-config".into());
    let native_or_pkg_cfg = target.is_empty()
        || target == host
        || env_for_target("PKG_CONFIG", target).is_some()
        || env::var_os("PKG_CONFIG_LIBDIR").is_some()
        || env::var_os("PKG_CONFIG_SYSROOT_DIR").is_some();
    if native_or_pkg_cfg {
        if let Ok(out) = Command::new(&pkg_config)
            .args(["--cflags", "xcb-present"])
            .output()
        {
            if out.status.success() {
                cflags.extend(
                    String::from_utf8_lossy(&out.stdout)
                        .split_whitespace()
                        .map(str::to_string),
                );
            }
        }
        if let Ok(out) = Command::new(&pkg_config)
            .args(["--libs-only-L", "xcb-present"])
            .output()
        {
            if out.status.success() {
                let mut iter = String::from_utf8_lossy(&out.stdout)
                    .split_whitespace()
                    .map(str::to_string)
                    .collect::<Vec<_>>()
                    .into_iter();
                while let Some(tok) = iter.next() {
                    if tok == "-L" {
                        if let Some(dir) = iter.next() {
                            if !dir.is_empty() {
                                link_dirs.push(dir);
                            }
                        }
                    } else if let Some(dir) = tok.strip_prefix("-L") {
                        if !dir.is_empty() {
                            link_dirs.push(dir.to_string());
                        }
                    }
                }
            }
        }
    }
    // Always verify that the configured target C compiler can actually preprocess
    // `<xcb/present.h>` (with both `CFLAGS` and any `pkg-config --cflags` forwarded), so
    // cross-compiles never mistakenly enable XPresent from host-only pkg-config metadata.
    let mut available = false;
    if let Ok(mut child) = Command::new(cc)
        .args(extra_cflags)
        .args(&cflags)
        .args(["-E", "-x", "c", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
    {
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            let _ = stdin.write_all(b"#include <xcb/present.h>\n");
        }
        if let Ok(st) = child.wait() {
            available = st.success();
        }
    }
    XcbPresentProbe {
        available,
        cflags,
        link_dirs,
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/wsi_wayland.c");
    println!("cargo:rerun-if-changed=src/wsi_xcb.c");
    println!("cargo:rerun-if-changed=src/wsi_none.c");
    for var in [
        "VROOOM_WSI",
        "CC",
        "AR",
        "CFLAGS",
        "PKG_CONFIG",
        "PKG_CONFIG_PATH",
        "PKG_CONFIG_LIBDIR",
        "PKG_CONFIG_SYSROOT_DIR",
        "WAYLAND_PROTOCOLS_DIR",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("android") {
        println!("cargo:rustc-link-lib=nativewindow");
        println!("cargo:rustc-link-lib=log");
        return;
    }

    // Offscreen / headless Linux build (`--no-default-features`): skip Wayland/XCB C shims
    // and system windowing libraries; `VK_EXT_headless_surface` remains built-in.
    if env::var_os("CARGO_FEATURE_WSI").is_none() {
        return;
    }

    let target = env::var("TARGET").unwrap_or_default();
    let target_under = target.replace('-', "_");
    let target_under_upper = target_under.to_ascii_uppercase();
    for var in ["CC", "AR", "CFLAGS", "PKG_CONFIG"] {
        if !target.is_empty() {
            println!("cargo:rerun-if-env-changed={var}_{target_under}");
            println!("cargo:rerun-if-env-changed={var}_{target_under_upper}");
        }
    }
    let host = env::var("HOST").unwrap_or_default();
    let explicit_cc = env_for_target("CC", &target);
    let cc = explicit_cc.clone().unwrap_or_else(|| "clang".to_string());
    let ar = env_for_target("AR", &target).unwrap_or_else(|| "ar".to_string());
    let mut extra_cflags: Vec<String> = env_for_target("CFLAGS", &target)
        .map(|s| s.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    if explicit_cc.is_none()
        && !target.is_empty()
        && !host.is_empty()
        && target != host
        && !extra_cflags
            .iter()
            .any(|f| f == "--target" || f == "-target" || f.starts_with("--target="))
    {
        extra_cflags.push(format!("--target={target}"));
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    if env::var("VROOOM_WSI").as_deref() == Ok("none") {
        let none_o = out_dir.join("wsi_none.o");
        let st = Command::new(&cc)
            .args(["-O2", "-fPIC", "-Wall", "-Wextra"])
            .args(&extra_cflags)
            .args(["-c", "src/wsi_none.c", "-o"])
            .arg(&none_o)
            .status()
            .expect("failed to compile src/wsi_none.c");
        assert!(st.success(), "{cc} failed on src/wsi_none.c");
        archive(&ar, &out_dir, &[none_o]);
        return;
    }
    let proto_root = find_wayland_protocols_dir().expect(
        "wayland-protocols directory not found via pkg-config or /usr/share/wayland-protocols \
         (build with --no-default-features for headless/offscreen Linux without WSI)",
    );
    let dmabuf_xml_candidates = [
        proto_root.join("stable/linux-dmabuf/linux-dmabuf-v1.xml"),
        proto_root.join("unstable/linux-dmabuf/linux-dmabuf-unstable-v1.xml"),
    ];
    let dmabuf_xml = dmabuf_xml_candidates
        .iter()
        .find(|p| Path::new(p).exists())
        .unwrap_or_else(|| {
            panic!(
                "linux-dmabuf wayland protocol XML not found under {}",
                proto_root.display()
            )
        });

    let proto_h = out_dir.join("linux-dmabuf-client-protocol.h");
    let proto_c = out_dir.join("linux-dmabuf-client-protocol.c");

    let st = Command::new("wayland-scanner")
        .arg("client-header")
        .arg(dmabuf_xml)
        .arg(&proto_h)
        .status()
        .expect("failed to execute wayland-scanner client-header");
    assert!(st.success(), "wayland-scanner client-header failed");

    let st = Command::new("wayland-scanner")
        .arg("private-code")
        .arg(dmabuf_xml)
        .arg(&proto_c)
        .status()
        .expect("failed to execute wayland-scanner private-code");
    assert!(st.success(), "wayland-scanner private-code failed");

    let proto_o = out_dir.join("linux-dmabuf-client-protocol.o");
    let shim_o = out_dir.join("wsi_wayland.o");
    let xcb_o = out_dir.join("wsi_xcb.o");

    let base_flags = ["-O2", "-fPIC", "-fvisibility=hidden", "-Wall", "-Wextra"];

    let st = Command::new(&cc)
        .args(base_flags)
        .args(&extra_cflags)
        .arg("-c")
        .arg(&proto_c)
        .arg("-o")
        .arg(&proto_o)
        .status()
        .expect("failed to compile linux-dmabuf-client-protocol.c");
    assert!(
        st.success(),
        "{cc} failed on linux-dmabuf-client-protocol.c"
    );

    let st = Command::new(&cc)
        .args(base_flags)
        .args(&extra_cflags)
        .arg("-I")
        .arg(&out_dir)
        .args(["-c", "src/wsi_wayland.c", "-o"])
        .arg(&shim_o)
        .status()
        .expect("failed to compile src/wsi_wayland.c");
    assert!(st.success(), "{cc} failed on src/wsi_wayland.c");

    let xcb_present = probe_xcb_present(&cc, &extra_cflags, &target, &host);

    let mut xcb_cmd = Command::new(&cc);
    xcb_cmd.args(base_flags).args(&extra_cflags);
    if xcb_present.available {
        xcb_cmd
            .args(&xcb_present.cflags)
            .arg("-DVROOOM_HAVE_XCB_PRESENT=1");
    }
    let st = xcb_cmd
        .args(["-c", "src/wsi_xcb.c", "-o"])
        .arg(&xcb_o)
        .status()
        .expect("failed to compile src/wsi_xcb.c");
    assert!(st.success(), "{cc} failed on src/wsi_xcb.c");

    archive(&ar, &out_dir, &[proto_o, shim_o, xcb_o]);
    println!("cargo:rustc-link-lib=wayland-client");
    println!("cargo:rustc-link-lib=xcb");
    println!("cargo:rustc-link-lib=xcb-shm");
    if xcb_present.available {
        for dir in &xcb_present.link_dirs {
            println!("cargo:rustc-link-search=native={dir}");
        }
        println!("cargo:rustc-link-lib=xcb-present");
    }
}

/// Link the C objects into the driver.
fn archive(ar: &str, out_dir: &Path, objects: &[PathBuf]) {
    let st = Command::new(ar)
        .arg("rcs")
        .arg(out_dir.join("libvrooom_wsi_wl.a"))
        .args(objects)
        .status()
        .expect("failed to run ar");
    assert!(st.success(), "{ar} failed");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=vrooom_wsi_wl");
}
