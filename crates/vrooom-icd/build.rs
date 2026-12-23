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

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/wsi_wayland.c");
    println!("cargo:rerun-if-changed=src/wsi_xcb.c");
    println!("cargo:rerun-if-changed=src/wsi_none.c");
    println!("cargo:rerun-if-env-changed=VROOOM_WSI");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("android") {
        println!("cargo:rustc-link-lib=nativewindow");
        println!("cargo:rustc-link-lib=log");
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    if env::var("VROOOM_WSI").as_deref() == Ok("none") {
        let none_o = out_dir.join("wsi_none.o");
        let st = Command::new("clang")
            .args(["-O2", "-fPIC", "-Wall", "-Wextra", "-c", "src/wsi_none.c", "-o"])
            .arg(&none_o)
            .status()
            .expect("failed to compile src/wsi_none.c");
        assert!(st.success(), "clang failed on src/wsi_none.c");
        archive(&out_dir, &[none_o]);
        return;
    }
    let dmabuf_xml_candidates = [
        "/usr/share/wayland-protocols/stable/linux-dmabuf/linux-dmabuf-v1.xml",
        "/usr/share/wayland-protocols/unstable/linux-dmabuf/linux-dmabuf-unstable-v1.xml",
    ];
    let dmabuf_xml = dmabuf_xml_candidates
        .iter()
        .find(|p| Path::new(p).exists())
        .expect("linux-dmabuf wayland protocol XML not found in /usr/share/wayland-protocols");

    let proto_h = out_dir.join("linux-dmabuf-client-protocol.h");
    let proto_c = out_dir.join("linux-dmabuf-client-protocol.c");

    let st = Command::new("wayland-scanner")
        .args(["client-header", dmabuf_xml])
        .arg(&proto_h)
        .status()
        .expect("failed to execute wayland-scanner client-header");
    assert!(st.success(), "wayland-scanner client-header failed");

    let st = Command::new("wayland-scanner")
        .args(["private-code", dmabuf_xml])
        .arg(&proto_c)
        .status()
        .expect("failed to execute wayland-scanner private-code");
    assert!(st.success(), "wayland-scanner private-code failed");

    let proto_o = out_dir.join("linux-dmabuf-client-protocol.o");
    let shim_o = out_dir.join("wsi_wayland.o");
    let xcb_o = out_dir.join("wsi_xcb.o");

    let st = Command::new("clang")
        .args(["-O2", "-fPIC", "-Wall", "-Wextra", "-c"])
        .arg(&proto_c)
        .arg("-o")
        .arg(&proto_o)
        .status()
        .expect("failed to compile linux-dmabuf-client-protocol.c");
    assert!(st.success(), "clang failed on linux-dmabuf-client-protocol.c");

    let st = Command::new("clang")
        .args(["-O2", "-fPIC", "-Wall", "-Wextra", "-I"])
        .arg(&out_dir)
        .args(["-c", "src/wsi_wayland.c", "-o"])
        .arg(&shim_o)
        .status()
        .expect("failed to compile src/wsi_wayland.c");
    assert!(st.success(), "clang failed on src/wsi_wayland.c");

    let st = Command::new("clang")
        .args(["-O2", "-fPIC", "-Wall", "-Wextra", "-c", "src/wsi_xcb.c", "-o"])
        .arg(&xcb_o)
        .status()
        .expect("failed to compile src/wsi_xcb.c");
    assert!(st.success(), "clang failed on src/wsi_xcb.c");

    archive(&out_dir, &[proto_o, shim_o, xcb_o]);
    println!("cargo:rustc-link-lib=wayland-client");
    println!("cargo:rustc-link-lib=xcb");
    println!("cargo:rustc-link-lib=xcb-shm");
}

/// Link the C objects into the driver.
fn archive(out_dir: &Path, objects: &[PathBuf]) {
    let st = Command::new("ar")
        .arg("rcs")
        .arg(out_dir.join("libvrooom_wsi_wl.a"))
        .args(objects)
        .status()
        .expect("failed to run ar");
    assert!(st.success(), "ar failed");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=vrooom_wsi_wl");
}
