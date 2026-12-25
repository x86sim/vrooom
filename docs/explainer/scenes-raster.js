/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* Chapter 3: Rasterization (i128 + MSAA), Barycentrics & Pull Interpolation, SPIR-V -> Cranelift JIT, Samplers & SIMD Image/Depth Ops */

(function () {
  "use strict";

  const { PALETTE, HEX_STR } = window.VrooomExplainer;

  const scenes = {
    // 3.1 Rasterization & i128 Half-Space Edge Equations (+ 4x MSAA toggle)
    rasterization: {
      kicker: "SCENE 3.1 · HALF-SPACE RASTERIZER",
      title: "i128 Edge Equations & 8×8 Tile Rasterization",
      subtitle: "Toggle 1× vs 4× MSAA to see sub-pixel sample evaluation across the triangle",
      camera: { theta: 0.62, phi: 0.92, radius: 12.8, target: [0, 0.9, 0] },
      controls: [
        {
          id: "msaa",
          type: "segment",
          options: [
            { label: "1× Single Sample", value: 1, active: true },
            { label: "4× MSAA Sub-Samples", value: 4 },
          ],
        },
      ],
      legend: [
        { color: HEX_STR.peach, label: "Triangle & Half-Space Edges" },
        { color: HEX_STR.mint, label: "Covered Pixel / Sub-Sample" },
        { color: HEX_STR.slate, label: "Outside Pixel" },
        { color: HEX_STR.sky, label: "8×8 Tile Evaluation Wave" },
      ],
      build(root, kit) {
        // Triangle vertices in XZ plane
        const v0 = new THREE.Vector2(-2.7, 2.2);
        const v1 = new THREE.Vector2(2.8, 1.5);
        const v2 = new THREE.Vector2(-0.2, -2.7);

        function edgeFn(a, b, px, pz) {
          return (px - a.x) * (b.y - a.y) - (pz - a.y) * (b.x - a.x);
        }
        function insideTri(px, pz) {
          const e0 = edgeFn(v0, v1, px, pz);
          const e1 = edgeFn(v1, v2, px, pz);
          const e2 = edgeFn(v2, v0, px, pz);
          return (e0 >= 0 && e1 >= 0 && e2 >= 0) || (e0 <= 0 && e1 <= 0 && e2 <= 0);
        }

        // 8x8 pixel grid
        const gridN = 8;
        const step = 0.78;
        const offset = ((gridN - 1) * step) / 2;
        const pixels = [];
        const msaaOffsets = [
          [-0.17, -0.17],
          [0.17, -0.17],
          [-0.17, 0.17],
          [0.17, 0.17],
        ];

        for (let gz = 0; gz < gridN; gz++) {
          for (let gx = 0; gx < gridN; gx++) {
            const px = gx * step - offset;
            const pz = gz * step - offset;
            const centerHit = insideTri(px, pz);

            const box = kit.makeBlock(0.64, 0.24, 0.64, centerHit ? PALETTE.mint : PALETTE.slateLight, {
              outlineOpacity: 0.22,
            });
            box.position.set(px, 0.14, pz);
            root.add(box);

            // 4 MSAA sub-sample pillars (visible when MSAA=4)
            const subMeshes = [];
            let subHits = 0;
            msaaOffsets.forEach(([ox, oz]) => {
              const hit = insideTri(px + ox, pz + oz);
              if (hit) subHits++;
              const pill = kit.makePill(
                0.085,
                hit ? 0.55 : 0.14,
                hit ? PALETTE.mintDeep : PALETTE.slateLight
              );
              pill.position.set(px + ox, hit ? 0.55 : 0.34, pz + oz);
              pill.visible = false;
              root.add(pill);
              subMeshes.push({ mesh: pill, hit });
            });

            pixels.push({
              box,
              px,
              pz,
              centerHit,
              subHits,
              subMeshes,
              mortonOrder: (gz * 8 + gx) / 64,
            });
          }
        }

        // Floating translucent pastel triangle outline above the grid
        const triPts = [
          new THREE.Vector3(v0.x, 1.35, v0.y),
          new THREE.Vector3(v1.x, 1.35, v1.y),
          new THREE.Vector3(v2.x, 1.35, v2.y),
          new THREE.Vector3(v0.x, 1.35, v0.y),
        ];
        const edgeTube = kit.makeTube(triPts, 0.075, PALETTE.peach, {
          emissive: PALETTE.peachDeep,
          emissiveIntensity: 0.25,
        });
        root.add(edgeTube.mesh);

        const triGeo = new THREE.BufferGeometry().setFromPoints([
          triPts[0],
          triPts[1],
          triPts[2],
        ]);
        triGeo.computeVertexNormals();
        const triMesh = new THREE.Mesh(
          triGeo,
          kit.makeMat(PALETTE.peach, { transparent: true, opacity: 0.22, doubleSide: true })
        );
        root.add(triMesh);

        // Sweeping SIMD evaluation scan bar
        const scanBar = kit.makeBlock(6.8, 0.08, 0.25, PALETTE.sky, {
          transparent: true,
          opacity: 0.65,
          emissive: PALETTE.skyDeep,
          emissiveIntensity: 0.4,
        });
        scanBar.position.y = 0.72;
        root.add(scanBar);

        const lbl = kit.makeLabel("8×8 Tile · i128 Edge Det · 8-bit Subpixel", { scale: 0.0112 });
        lbl.position.set(0, 2.35, -2.9);
        root.add(lbl);

        let msaa = 1;
        function applyMsaa(val) {
          msaa = val;
          pixels.forEach((p) => {
            p.subMeshes.forEach((sm) => {
              sm.mesh.visible = msaa === 4;
            });
            const anyHit = msaa === 4 ? p.subHits > 0 : p.centerHit;
            p.box.material.color.setHex(
              anyHit
                ? msaa === 4 && p.subHits < 4
                  ? PALETTE.butter
                  : PALETTE.mint
                : PALETTE.slateLight
            );
          });
        }

        return {
          onControl(id, val) {
            if (id === "msaa") applyMsaa(val);
          },
          update(elapsed) {
            const sweepZ = -3.1 + ((elapsed * 1.4) % 6.2);
            scanBar.position.z = sweepZ;

            pixels.forEach((p) => {
              const near = Math.abs(p.pz - sweepZ) < 0.65;
              const hit = msaa === 4 ? p.subHits > 0 : p.centerHit;
              const baseY = hit ? 0.28 : 0.14;
              const boost = near && hit ? 0.22 : 0;
              p.box.position.y += (baseY + boost - p.box.position.y) * 0.2;
            });
          },
        };
      },
    },

    // 3.2 Barycentric Coordinates & Pull-Model Interpolation
    barycentrics: {
      kicker: "SCENE 3.2 · PULL INTERPOLATION",
      title: "Barycentric Weights (λ₀, λ₁, λ₂) & Pull-Model FS",
      subtitle: "Attributes are pulled on demand from the 3 vertices via perspective-correct 1/w weights",
      camera: { theta: 0.56, phi: 0.96, radius: 11.8, target: [0, 1.4, 0] },
      legend: [
        { color: HEX_STR.peach, label: "Vertex 0 (λ₀)" },
        { color: HEX_STR.mint, label: "Vertex 1 (λ₁)" },
        { color: HEX_STR.sky, label: "Vertex 2 (λ₂)" },
        { color: HEX_STR.lavender, label: "Interpolated Fragment Probe" },
      ],
      build(root, kit) {
        const verts = [
          new THREE.Vector3(-2.8, 0.3, 2.0),
          new THREE.Vector3(2.8, 0.3, 1.8),
          new THREE.Vector3(0.0, 0.3, -2.8),
        ];
        const vColors = [PALETTE.peach, PALETTE.mint, PALETTE.sky];
        const vNames = ["V0 (Attr A)", "V1 (Attr B)", "V2 (Attr C)"];

        // 3 colored vertex pillars
        verts.forEach((v, i) => {
          const pillar = kit.makePill(0.36, 1.8, vColors[i]);
          pillar.position.set(v.x, 0.9, v.z);
          root.add(pillar);
          const lbl = kit.makeLabel(vNames[i], { scale: 0.011 });
          lbl.position.set(v.x, 2.3, v.z);
          root.add(lbl);
        });

        // Base triangle plate
        const baseGeo = new THREE.BufferGeometry().setFromPoints(verts);
        baseGeo.computeVertexNormals();
        const baseTri = new THREE.Mesh(
          baseGeo,
          kit.makeMat(PALETTE.slateLight, { transparent: true, opacity: 0.55, doubleSide: true })
        );
        root.add(baseTri);

        // 3 dynamic sub-triangles illustrating λ₀, λ₁, λ₂ areas!
        const subTris = [];
        const subPairs = [
          [1, 2, PALETTE.peach], // opposite V0 -> λ₀
          [2, 0, PALETTE.mint],  // opposite V1 -> λ₁
          [0, 1, PALETTE.sky],   // opposite V2 -> λ₂
        ];
        subPairs.forEach(([ia, ib, col]) => {
          const geo = new THREE.BufferGeometry();
          const positions = new Float32Array(9);
          geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
          const mesh = new THREE.Mesh(
            geo,
            kit.makeMat(col, { transparent: true, opacity: 0.52, doubleSide: true })
          );
          root.add(mesh);
          subTris.push({ geo, a: verts[ia], b: verts[ib] });
        });

        // Moving fragment probe + blended color crystal hovering above it
        const probe = kit.makeOrb(0.35, PALETTE.lavender);
        root.add(probe);

        const pullBeamGeo = new THREE.CylinderGeometry(0.05, 0.05, 1.6, 10);
        const pullBeam = new THREE.Mesh(
          pullBeamGeo,
          kit.makeMat(PALETTE.butter, { transparent: true, opacity: 0.7 })
        );
        root.add(pullBeam);

        const fsCard = kit.makeBlock(1.4, 0.5, 1.4, PALETTE.lavender);
        root.add(fsCard);
        const fsLbl = kit.makeLabel("Pull-Model FS: Σ λᵢ·Attrᵢ", { scale: 0.0112 });
        root.add(fsLbl);

        const c0 = new THREE.Color(PALETTE.peach);
        const c1 = new THREE.Color(PALETTE.mint);
        const c2 = new THREE.Color(PALETTE.sky);
        const blended = new THREE.Color();

        return {
          update(elapsed) {
            // Smoothly wander barycentric weights inside the triangle
            const a = 0.16 + 0.34 * (0.5 + 0.5 * Math.sin(elapsed * 0.9));
            const b = 0.16 + 0.34 * (0.5 + 0.5 * Math.cos(elapsed * 1.15));
            const c = Math.max(0.08, 1.0 - a - b);
            const sum = a + b + c;
            const l0 = a / sum;
            const l1 = b / sum;
            const l2 = c / sum;

            const px = l0 * verts[0].x + l1 * verts[1].x + l2 * verts[2].x;
            const pz = l0 * verts[0].z + l1 * verts[1].z + l2 * verts[2].z;

            probe.position.set(px, 0.62, pz);
            pullBeam.position.set(px, 1.42, pz);
            fsCard.position.set(px, 2.35, pz);
            fsCard.rotation.y = elapsed * 0.8;
            fsLbl.position.set(px, 3.12, pz);

            blended.setRGB(
              c0.r * l0 + c1.r * l1 + c2.r * l2,
              c0.g * l0 + c1.g * l1 + c2.g * l2,
              c0.b * l0 + c1.b * l1 + c2.b * l2
            );
            probe.material.color.copy(blended);
            fsCard.material.color.copy(blended);

            // Update the 3 sub-triangle areas
            subTris.forEach((st) => {
              const pos = st.geo.attributes.position.array;
              pos[0] = st.a.x; pos[1] = 0.36; pos[2] = st.a.z;
              pos[3] = st.b.x; pos[4] = 0.36; pos[5] = st.b.z;
              pos[6] = px;     pos[7] = 0.36; pos[8] = pz;
              st.geo.attributes.position.needsUpdate = true;
              st.geo.computeVertexNormals();
            });
          },
        };
      },
    },

    // 3.3 Deep Dive: SPIR-V -> Wide-Wave Cranelift IR Lowering
    "spirv-lowering": {
      kicker: "SCENE 3.3 · SPIR-V → CRANELIFT IR",
      title: "Wide-Wave IR Lowering: Strips, Masks & Splat Sinking",
      subtitle: "Toggle Sparse Mask vs Full 8×8 Fast Entry to see how Cranelift executes strips",
      camera: { theta: 0.54, phi: 0.98, radius: 16.0, target: [0.2, 1.5, 0] },
      controls: [
        {
          id: "entryMode",
          type: "segment",
          options: [
            { label: "Sparse Mask (Edge Tile)", value: "sparse", active: true },
            { label: "Full 8×8 Fast Entry (No Masks)", value: "full" },
          ],
        },
      ],
      legend: [
        { color: HEX_STR.peach, label: "SPIR-V Pre-Pass (Inline / Unroll / WaveTex)" },
        { color: HEX_STR.lavender, label: "Prologue Uniforms (vbroadcastss / ld1r)" },
        { color: HEX_STR.mint, label: "Active F32X4 Strip (Executed)" },
        { color: HEX_STR.slate, label: "Empty Strip (Skipped via exec_mask)" },
      ],
      build(root, kit) {
        // Left: SPIR-V Pre-Pass Funnel (Inline + Unroll + WaveTexPlan)
        const preBox = kit.makeBlock(2.2, 2.0, 3.0, PALETTE.peach);
        preBox.position.set(-4.6, 1.1, 0);
        root.add(preBox);
        const preLbl = kit.makeLabel("Pre-Pass: Inline · Unroll · WaveTexPlan", { scale: 0.011 });
        preLbl.position.set(-4.6, 2.75, 0);
        root.add(preLbl);

        // Top bridge: Prologue Uniform Rail (HoistedSplatLoad -> vbroadcastss / ld1r)
        const proBar = kit.makeBlock(5.2, 0.45, 1.0, PALETTE.lavender);
        proBar.position.set(0.4, 3.15, -1.8);
        root.add(proBar);
        const proLbl = kit.makeLabel("Wave Prologue + vbroadcastss / ld1r Sinking", { scale: 0.011 });
        proLbl.position.set(0.4, 3.95, -1.8);
        root.add(proLbl);

        // Center-right: 4x4 grid of 16 SIMD strips (W=64 = 16 x F32X4) + Two-Phase OpPhi ring
        const strips = [];
        const activePattern = [
          true, true, true, false,
          true, true, false, false,
          true, true, true, false,
          false, true, false, false,
        ];
        for (let rz = 0; rz < 4; rz++) {
          for (let rx = 0; rx < 4; rx++) {
            const idx = rz * 4 + rx;
            const st = kit.makeBlock(0.76, 0.55, 0.76, PALETTE.mint);
            st.position.set(-0.6 + rx * 0.96, 0.45, -1.45 + rz * 0.96);
            root.add(st);
            strips.push({ mesh: st, sparseActive: activePattern[idx], idx });
          }
        }

        const gridLbl = kit.makeLabel("16 × F32X4 Strips (exec_mask & Two-Phase OpPhi)", {
          scale: 0.0108,
        });
        gridLbl.position.set(0.85, 0.65, 2.75);
        root.add(gridLbl);

        // Right: Native x86-64 AVX2 / ARM64 NEON Emitter Gate
        const emitBox = kit.makeBlock(1.8, 2.2, 3.2, PALETTE.sky);
        emitBox.position.set(4.8, 1.2, 0);
        root.add(emitBox);
        const emitLbl = kit.makeLabel("Cranelift → AVX2+FMA / NEON", { scale: 0.011 });
        emitLbl.position.set(4.8, 2.9, 0);
        root.add(emitLbl);

        // Splat-broadcast orbs raining down from the Prologue rail into active strips
        const broadcasts = [];
        for (let i = 0; i < 4; i++) {
          const orb = kit.makeOrb(0.2, PALETTE.butter);
          root.add(orb);
          broadcasts.push({ mesh: orb, off: i / 4 });
        }

        // Execution pointer gliding over strips
        const cursorRing = new THREE.Mesh(
          new THREE.TorusGeometry(0.55, 0.06, 8, 24),
          kit.makeMat(PALETTE.rose, { emissive: PALETTE.roseDeep, emissiveIntensity: 0.35 })
        );
        cursorRing.rotation.x = Math.PI / 2;
        root.add(cursorRing);

        let fullFastEntry = false;

        return {
          onControl(id, val) {
            if (id === "entryMode") fullFastEntry = val === "full";
          },
          update(elapsed) {
            const step = Math.floor(elapsed * 5.2) % strips.length;
            const cur = strips[step];
            cursorRing.position.set(cur.mesh.position.x, 1.15, cur.mesh.position.z);

            strips.forEach((s, i) => {
              const live = fullFastEntry || s.sparseActive;
              const isCur = i === step;
              s.mesh.material.color.setHex(
                !live ? PALETTE.slateLight : isCur ? PALETTE.butter : PALETTE.mint
              );
              const targetY = !live ? 0.25 : isCur ? 0.92 : 0.52;
              s.mesh.position.y += (targetY - s.mesh.position.y) * 0.22;
              s.mesh.scale.y += (((!live ? 0.45 : isCur ? 1.45 : 1.0) - s.mesh.scale.y) * 0.22);
            });

            broadcasts.forEach((b, i) => {
              const p = (elapsed * 0.65 + b.off) % 1.0;
              b.mesh.position.set(
                -0.6 + i * 0.96,
                3.0 - p * 2.1,
                -1.8 + p * 1.8
              );
            });
          },
        };
      },
    },

    // 3.4 SHA-256 Cache & Shared W^X JitArenaPool
    "shader-jit": {
      kicker: "SCENE 3.4 · CACHE & W^X ARENA",
      title: "SHA-256 Deduplication & Shared W^X JitArenaPool",
      subtitle: "Drop JITModule immediately — relocate code into rotating RX/RO/RW mmap slabs",
      camera: { theta: 0.48, phi: 1.04, radius: 14.6, target: [0, 1.5, 0] },
      legend: [
        { color: HEX_STR.peach, label: "Compiled Shader Bytes" },
        { color: HEX_STR.butter, label: "SHA-256 Content Cache" },
        { color: HEX_STR.lavender, label: "Arc<JitCodeLease>" },
        { color: HEX_STR.mint, label: "W^X JitArenaPool (RX / RO / RW)" },
      ],
      build(root, kit) {
        // Stage 1: SPIR-V Decoder
        const spvBox = kit.makeBlock(1.8, 1.6, 2.4, PALETTE.peach);
        spvBox.position.set(-4.8, 0.9, 0);
        root.add(spvBox);
        const spvLbl = kit.makeLabel("SPIR-V Words", { scale: 0.0112 });
        spvLbl.position.set(-4.8, 2.3, 0);
        root.add(spvLbl);

        // Stage 2: SHA-256 Hash Prism (checks cache first!)
        const hashPrism = new THREE.Mesh(
          new THREE.OctahedronGeometry(0.95, 0),
          kit.makeMat(PALETTE.butter, {
            emissive: PALETTE.butterDeep,
            emissiveIntensity: 0.22,
          })
        );
        hashPrism.position.set(-2.0, 1.45, 0);
        hashPrism.castShadow = true;
        root.add(hashPrism);
        const hashLbl = kit.makeLabel("SHA-256 Cache", { scale: 0.0112 });
        hashLbl.position.set(-2.0, 2.9, 0);
        root.add(hashLbl);

        // Stage 3: Cranelift Wide-Wave Lowering
        const clifBox = kit.makeBlock(2.2, 1.9, 2.6, PALETTE.lavender);
        clifBox.position.set(1.0, 1.05, 0);
        root.add(clifBox);
        const clifLbl = kit.makeLabel("Cranelift (W/4 × F32X4)", { scale: 0.0112 });
        clifLbl.position.set(1.0, 2.55, 0);
        root.add(clifLbl);

        // Stage 4: Segregated W^X JitArenaPool slabs (RX, RO, RW)
        const arenaGroup = new THREE.Group();
        arenaGroup.position.set(4.5, 0, 0);
        root.add(arenaGroup);

        const slabSpecs = [
          { y: 0.55, color: PALETTE.mint, name: "RX Code Slab" },
          { y: 1.35, color: PALETTE.sky, name: "RO Const Slab" },
          { y: 2.15, color: PALETTE.rose, name: "RW Data Slab" },
        ];
        const slabs = [];
        slabSpecs.forEach((s) => {
          const m = kit.makeBlock(2.2, 0.52, 2.6, s.color);
          m.position.y = s.y;
          arenaGroup.add(m);
          slabs.push(m);
        });
        const arenaLbl = kit.makeLabel("W^X JitArenaPool (Epoch Reclaim)", { scale: 0.0112 });
        arenaLbl.position.set(4.5, 3.15, 0);
        root.add(arenaLbl);

        // Conveyor rail + flying SPIR-V tokens transforming into 4-wide SIMD bars
        const rail = kit.makeBlock(11.4, 0.14, 1.1, PALETTE.slateLight);
        rail.position.set(-0.2, 0.08, 0);
        root.add(rail);

        const tokens = [];
        for (let i = 0; i < 6; i++) {
          const t = kit.makeBlock(0.42, 0.42, 0.42, PALETTE.peach);
          root.add(t);
          tokens.push({ mesh: t, off: i / 6 });
        }

        return {
          update(elapsed) {
            hashPrism.rotation.y = elapsed * 1.4;
            hashPrism.rotation.z = Math.sin(elapsed * 1.1) * 0.25;

            slabs.forEach((s, i) => {
              s.position.y = 0.55 + i * 0.8 + Math.sin(elapsed * 1.8 + i) * 0.06;
            });

            tokens.forEach((tk) => {
              const p = (elapsed * 0.34 + tk.off) % 1.0;
              const x = -5.2 + p * 9.8;
              tk.mesh.position.set(x, 1.2 + Math.sin(p * Math.PI * 3) * 0.25, 0);
              if (x < -1.8) {
                // Scalar SPIR-V word cube
                tk.mesh.material.color.setHex(PALETTE.peach);
                tk.mesh.scale.set(1, 1, 1);
              } else if (x < 1.2) {
                // Hashed & lowered to wide SIMD ribbon
                tk.mesh.material.color.setHex(PALETTE.lavender);
                tk.mesh.scale.set(0.6, 0.5, 2.6);
              } else {
                // Relocated native AVX2/NEON machine code lease
                tk.mesh.material.color.setHex(PALETTE.mint);
                tk.mesh.scale.set(0.7, 0.45, 2.8);
              }
            });
          },
        };
      },
    },

    // 3.5 Monomorphized Texture Fetchers, JIT Samplers & SIMD Backend Ops
    "samplers-and-rops": {
      kicker: "SCENE 3.5 · MONOMORPHIZED FETCH, SAMPLERS & ROPS",
      title: "Monomorphized Wave Fetchers, JIT Samplers & MSAA4 Packing",
      subtitle: "Zero-branch const-generic texture fetch → JIT samplers → fearless_simd fx16 ROPs",
      camera: { theta: 0.56, phi: 0.98, radius: 16.2, target: [0, 1.5, 0] },
      legend: [
        { color: HEX_STR.sky, label: "Mipmaps, Cube & BC1–BC7/ASTC/YCbCr" },
        { color: HEX_STR.peach, label: "Monomorphized Wave Fetch <BGRA,SRGB,WRAP>" },
        { color: HEX_STR.lavender, label: "Specialized Sampler JIT + fearless_simd ROP" },
        { color: HEX_STR.butter, label: "TileMsaa4 Single-Sample Packed" },
      ],
      build(root, kit) {
        // Left: 3-level Mipmap Pyramid + rotating Cubemap
        const mip0 = kit.makeBlock(2.2, 0.34, 2.2, PALETTE.sky);
        mip0.position.set(-4.7, 0.24, 0);
        const mip1 = kit.makeBlock(1.45, 0.34, 1.45, PALETTE.skyDeep);
        mip1.position.set(-4.7, 0.68, 0);
        const mip2 = kit.makeBlock(0.85, 0.34, 0.85, PALETTE.mint);
        mip2.position.set(-4.7, 1.12, 0);
        root.add(mip0, mip1, mip2);

        const cubeTex = kit.makeBlock(0.95, 0.95, 0.95, PALETTE.peach);
        cubeTex.position.set(-4.7, 2.35, 0);
        root.add(cubeTex);
        const texLbl = kit.makeLabel("Mipmaps / Cube / BC1–7 / ASTC / YCbCr", { scale: 0.0108 });
        texLbl.position.set(-4.7, 3.45, 0);
        root.add(texLbl);

        // Center-Left: Monomorphized Const-Generic Wave Fetch Matrix (3x2 specialized lanes!)
        const monoGroup = new THREE.Group();
        monoGroup.position.set(-1.55, 0, 0);
        root.add(monoGroup);
        const monoTiles = [];
        for (let r = 0; r < 2; r++) {
          for (let c = 0; c < 3; c++) {
            const tile = kit.makeBlock(0.62, 0.62, 0.62, r === 0 ? PALETTE.peach : PALETTE.mint);
            tile.position.set((c - 1) * 0.78, 0.72 + r * 0.92, 0);
            monoGroup.add(tile);
            monoTiles.push(tile);
          }
        }
        const monoLbl = kit.makeLabel("Monomorphized <BGRA,SRGB,WRAP>", { scale: 0.0106 });
        monoLbl.position.set(-1.55, 2.75, 0);
        root.add(monoLbl);

        // Center-Right: Specialized Sampler JIT Crystal + SIMD fx16 Blend Bank
        const sampCrystal = kit.makeBlock(1.65, 1.85, 1.85, PALETTE.lavender);
        sampCrystal.position.set(1.25, 1.25, 0);
        root.add(sampCrystal);
        const sampLbl = kit.makeLabel("JIT Sampler + fearless_simd ROP", { scale: 0.0108 });
        sampLbl.position.set(1.25, 2.85, 0);
        root.add(sampLbl);

        // Right: MSAA4 4-sample -> 1-packed-sample compressor!
        const msaaBase = kit.makeBlock(2.9, 0.34, 2.9, PALETTE.slateLight);
        msaaBase.position.set(4.5, 0.22, 0);
        root.add(msaaBase);
        const msaaLbl = kit.makeLabel("TileMsaa4 Packed Resolve", { scale: 0.0108 });
        msaaLbl.position.set(4.5, 3.05, 0);
        root.add(msaaLbl);

        // 4 sub-sample cubes that periodically squash into 1 golden packed block!
        const msaaCubes = [];
        const offsets = [
          [-0.58, -0.58],
          [0.58, -0.58],
          [-0.58, 0.58],
          [0.58, 0.58],
        ];
        offsets.forEach(([ox, oz]) => {
          const c = kit.makeBlock(0.68, 0.68, 0.68, PALETTE.mint);
          c.position.set(4.5 + ox, 1.25, oz);
          root.add(c);
          msaaCubes.push({ mesh: c, ox, oz });
        });

        const packedCore = kit.makeBlock(1.05, 1.05, 1.05, PALETTE.butter, {
          emissive: PALETTE.butterDeep,
          emissiveIntensity: 0.25,
        });
        packedCore.position.set(4.5, 1.3, 0);
        root.add(packedCore);

        // Flowing texel packets
        const texels = [];
        for (let i = 0; i < 6; i++) {
          const p = kit.makeOrb(0.2, i % 2 === 0 ? PALETTE.sky : PALETTE.mint);
          root.add(p);
          texels.push({ mesh: p, off: i / 6 });
        }

        return {
          update(elapsed) {
            cubeTex.rotation.y = elapsed * 0.9;
            cubeTex.rotation.x = elapsed * 0.55;
            sampCrystal.rotation.y = Math.sin(elapsed * 0.8) * 0.3;

            const activeMono = Math.floor(elapsed * 2.2) % monoTiles.length;
            monoTiles.forEach((mt, i) => {
              const hot = i === activeMono;
              mt.scale.setScalar(hot ? 1.18 : 0.94);
              mt.rotation.y = hot ? elapsed * 2.5 : 0;
            });

            // Animate MSAA4 single-sample compression cycle
            const squash = 0.5 + 0.5 * Math.sin(elapsed * 1.6);
            msaaCubes.forEach((mc) => {
              mc.mesh.position.set(
                4.5 + mc.ox * (1 - squash * 0.82),
                1.3,
                mc.oz * (1 - squash * 0.82)
              );
              const s = 1 - squash * 0.55;
              mc.mesh.scale.setScalar(s);
              mc.mesh.visible = squash < 0.85;
            });
            packedCore.scale.setScalar(0.35 + squash * 0.85);
            packedCore.rotation.y = elapsed * 1.1;

            texels.forEach((tx) => {
              const p = (elapsed * 0.45 + tx.off) % 1.0;
              tx.mesh.position.set(
                -4.1 + p * 8.0,
                1.3 + Math.sin(p * Math.PI * 2) * 0.42,
                Math.sin(p * Math.PI * 4) * 0.45
              );
            });
          },
        };
      },
    },
  };

  window.VrooomExplainer.initPage({ scenes });
})();
