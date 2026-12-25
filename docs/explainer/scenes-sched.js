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

/* Chapter 2: 2-Level Tile Scheduling, Free Queues & Backpressure, Caches, Hi-Z & Fast Clears, Compute/VS/GS */

(function () {
  "use strict";

  const { PALETTE, HEX_STR } = window.VrooomExplainer;

  const scenes = {
    // 2.1 2-Level Tile-Based Wave Scheduling
    "two-level-tiles": {
      kicker: "SCENE 2.1 · SUPER-TILE SCHEDULER",
      title: "2-Level Bitmask Tree & Exclusive Super-Tiles",
      subtitle: "L2 → L1 → Super-Tile (32×32 default / 64×64) → 8×8 sub-tiles, one worker per super-tile",
      camera: { theta: 0.78, phi: 0.96, radius: 14.2, target: [0, 1.8, 0] },
      controls: [
        {
          id: "stSize",
          type: "segment",
          options: [
            { label: "S32 (32×32 = 4×4 tiles)", value: 32, active: true },
            { label: "S64 (64×64 = 8×8 tiles)", value: 64 },
          ],
        },
      ],
      legend: [
        { color: HEX_STR.lavender, label: "L2 / L1 Ready Bitmask" },
        { color: HEX_STR.sky, label: "Super-Tile (Owned Exclusively)" },
        { color: HEX_STR.mint, label: "Active 8×8 Sub-Tile Wave" },
        { color: HEX_STR.peach, label: "Worker Drone" },
      ],
      build(root, kit) {
        // Screen floor divided into 4x4 Super-Tiles
        const stTiles = [];
        const spacing = 1.65;
        const offset = 1.5 * spacing;

        for (let gz = 0; gz < 4; gz++) {
          for (let gx = 0; gx < 4; gx++) {
            const g = new THREE.Group();
            const plate = kit.makeBlock(1.48, 0.22, 1.48, PALETTE.sky, {
              roughness: 0.45,
            });
            plate.position.y = 0.14;
            g.add(plate);

            // Mini sub-tiles on top (4x4 representative grid)
            const subs = [];
            for (let sz = 0; sz < 3; sz++) {
              for (let sx = 0; sx < 3; sx++) {
                const sub = kit.makeBlock(0.36, 0.14, 0.36, PALETTE.mint, {
                  outline: false,
                });
                sub.position.set((sx - 1) * 0.42, 0.32, (sz - 1) * 0.42);
                sub.scale.y = 0.2;
                g.add(sub);
                subs.push(sub);
              }
            }

            // Ownership halo ring
            const halo = new THREE.Mesh(
              new THREE.TorusGeometry(0.88, 0.045, 8, 24),
              kit.makeMat(PALETTE.peach, {
                emissive: PALETTE.peachDeep,
                emissiveIntensity: 0.35,
              })
            );
            halo.rotation.x = Math.PI / 2;
            halo.position.y = 0.36;
            halo.visible = false;
            g.add(halo);

            g.position.set(gx * spacing - offset, 0, gz * spacing - offset);
            root.add(g);
            stTiles.push({ group: g, plate, subs, halo, gx, gz });
          }
        }

        // Floating L1 bitmask nodes (4 quadrants) and L2 root at the top
        const l1Nodes = [];
        const l1Coords = [
          [-1.7, -1.7],
          [1.7, -1.7],
          [-1.7, 1.7],
          [1.7, 1.7],
        ];
        l1Coords.forEach(([x, z], i) => {
          const b = kit.makeBlock(1.15, 0.42, 1.15, PALETTE.lavender);
          b.position.set(x, 2.75, z);
          root.add(b);
          l1Nodes.push(b);

          // Line to L2 root
          const { mesh } = kit.makeTube(
            [new THREE.Vector3(x, 2.95, z), new THREE.Vector3(0, 4.35, 0)],
            0.04,
            PALETTE.lavender,
            { transparent: true, opacity: 0.5 }
          );
          root.add(mesh);
          if (i === 0) {
            const l = kit.makeLabel("L1 Words (16×u64)", { scale: 0.011 });
            l.position.set(x - 1.2, 3.55, z);
            root.add(l);
          }
        });

        const l2Root = kit.makeBlock(1.5, 0.55, 1.5, PALETTE.lavenderDeep);
        l2Root.position.set(0, 4.45, 0);
        root.add(l2Root);
        const l2Lbl = kit.makeLabel("L2 Root (1×u64 → 8K Screen)", { scale: 0.0115 });
        l2Lbl.position.set(0, 5.2, 0);
        root.add(l2Lbl);

        // 3 Worker Drones claiming exclusive super-tiles
        const drones = [];
        for (let w = 0; w < 3; w++) {
          const d = new THREE.Group();
          const body = kit.makeOrb(0.32, PALETTE.peach);
          const ring = new THREE.Mesh(
            new THREE.TorusGeometry(0.45, 0.05, 8, 20),
            kit.makeMat(PALETTE.butter)
          );
          ring.rotation.x = Math.PI / 2;
          d.add(body, ring);
          root.add(d);
          drones.push({ group: d, ring, tileIdx: w * 5 });
        }

        let mode = 32;
        let modeLbl = null;
        function setModeLabel(m) {
          if (modeLbl) root.remove(modeLbl);
          modeLbl = kit.makeLabel(
            m === 64
              ? "S64: 64×64 Super-Tiles (8×8 sub-tiles, Morton Z)"
              : "S32: 32×32 Super-Tiles (4×4 sub-tiles, Morton Z)",
            { scale: 0.0108 }
          );
          modeLbl.position.set(0, 0.55, 4.2);
          root.add(modeLbl);
        }
        setModeLabel(32);

        return {
          onControl(id, val) {
            if (id === "stSize") {
              mode = val;
              setModeLabel(val);
              stTiles.forEach((t) => {
                const s = mode === 32 ? 0.84 : 1.0;
                t.plate.scale.set(s, 1, s);
              });
            }
          },
          update(elapsed) {
            // Morton-ish order visit for the 3 workers
            const visitOrder = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];
            const stepIdx = Math.floor(elapsed * 0.9);

            stTiles.forEach((t) => {
              t.halo.visible = false;
              t.plate.material.emissive.setHex(0x000000);
            });

            const activeQuads = new Set();
            drones.forEach((dr, wi) => {
              const ord = visitOrder[(stepIdx + wi * 5) % visitOrder.length];
              const tile = stTiles[ord];
              tile.halo.visible = true;
              tile.plate.material.emissive.setHex(PALETTE.skyDeep);
              tile.plate.material.emissiveIntensity = 0.22;

              const targetPos = new THREE.Vector3(
                tile.group.position.x,
                1.35 + Math.sin(elapsed * 3.5 + wi) * 0.14,
                tile.group.position.z
              );
              dr.group.position.lerp(targetPos, 0.12);
              dr.ring.rotation.z = elapsed * 2.5;

              // Animate sub-tiles inside claimed super-tile
              const subWave = (elapsed * 4.5 + wi * 3) % tile.subs.length;
              tile.subs.forEach((s, si) => {
                const active = Math.abs(si - subWave) < 1.3;
                s.scale.y += ((active ? 2.4 : 0.35) - s.scale.y) * 0.18;
              });

              const qIdx = (tile.gz >= 2 ? 2 : 0) + (tile.gx >= 2 ? 1 : 0);
              activeQuads.add(qIdx);
            });

            l1Nodes.forEach((n, i) => {
              const lit = activeQuads.has(i);
              n.material.emissive.setHex(lit ? PALETTE.lavenderDeep : 0x000000);
              n.material.emissiveIntensity = lit ? 0.45 : 0;
              n.position.y = 2.75 + (lit ? 0.12 : 0);
            });
            l2Root.rotation.y = elapsed * 0.45;
          },
        };
      },
    },

    // 2.2 Free Wave Queues & "Join the Party" Backpressure
    "free-queues-backpressure": {
      kicker: "SCENE 2.2 · FREE QUEUES & BACKPRESSURE",
      title: "Bounded Rings & \"Join the Party\" Backpressure",
      subtitle: "Toggle a backpressure spike to watch Geometry workers flip hats and drain tiles",
      camera: { theta: 0.48, phi: 1.06, radius: 14.5, target: [0, 1.4, 0] },
      controls: [
        {
          id: "pressure",
          type: "toggle",
          initial: false,
          labelOff: "Trigger Backpressure Storm!",
          labelOn: "Backpressure: JOIN THE PARTY!",
        },
      ],
      legend: [
        { color: HEX_STR.peach, label: "Geometry Worker / BinBlock" },
        { color: HEX_STR.mint, label: "Raster Worker (Draining Tiles)" },
        { color: HEX_STR.butter, label: "Free Queue (MagazineIndexPool)" },
        { color: HEX_STR.rose, label: "High-Water Backpressure" },
      ],
      build(root, kit) {
        // Left station: Geometry Binning
        const geomBox = kit.makeBlock(2.6, 1.5, 2.8, PALETTE.peach);
        geomBox.position.set(-4.2, 0.8, -0.5);
        root.add(geomBox);
        const geomLbl = kit.makeLabel("Geometry Shards", { scale: 0.0115 });
        geomLbl.position.set(-4.2, 2.15, -0.5);
        root.add(geomLbl);

        // Center buffer: BinBlockPool (512B blocks)
        const poolFrame = kit.makeBlock(3.4, 0.35, 2.8, PALETTE.slateLight);
        poolFrame.position.set(0, 0.22, -0.5);
        root.add(poolFrame);
        const poolLbl = kit.makeLabel("BinBlockPool (512B × 63 tris)", { scale: 0.011 });
        poolLbl.position.set(0, 2.8, -0.5);
        root.add(poolLbl);

        // Right station: Raster Backend
        const rastBox = kit.makeBlock(2.6, 1.5, 2.8, PALETTE.sky);
        rastBox.position.set(4.2, 0.8, -0.5);
        root.add(rastBox);
        const rastLbl = kit.makeLabel("Raster / Fragment", { scale: 0.0115 });
        rastLbl.position.set(4.2, 2.15, -0.5);
        root.add(rastLbl);

        // Return arc: Free Queue (MagazineIndexPool)
        const freeLoop = kit.makeTube(
          [
            new THREE.Vector3(4.2, 0.6, 1.1),
            new THREE.Vector3(2.2, 0.6, 3.3),
            new THREE.Vector3(-2.2, 0.6, 3.3),
            new THREE.Vector3(-4.2, 0.6, 1.1),
          ],
          0.11,
          PALETTE.butter,
          { transparent: true, opacity: 0.72 }
        );
        root.add(freeLoop.mesh);
        const freeLbl = kit.makeLabel("Free Queue (Recycle 512B Blocks)", { scale: 0.011 });
        freeLbl.position.set(0, 1.35, 3.55);
        root.add(freeLbl);

        // Stack of BinBlocks in the center pool
        const binStack = [];
        for (let i = 0; i < 12; i++) {
          const b = kit.makeBlock(0.72, 0.34, 0.72, PALETTE.peach);
          const col = i % 3;
          const row = Math.floor(i / 3);
          b.position.set((col - 1) * 0.92, 0.58 + row * 0.42, -0.5);
          root.add(b);
          binStack.push(b);
        }

        // Returning recycled empty blocks on the free queue
        const recycled = [];
        for (let i = 0; i < 5; i++) {
          const r = kit.makeBlock(0.36, 0.28, 0.36, PALETTE.butter);
          root.add(r);
          recycled.push({ mesh: r, off: i / 5 });
        }

        // 4 Worker agents that flip from Geometry (peach) to Raster (mint) under backpressure!
        const workers = [];
        for (let i = 0; i < 4; i++) {
          const g = new THREE.Group();
          const body = kit.makeOrb(0.34, i < 2 ? PALETTE.peach : PALETTE.mint);
          const hat = kit.makeBlock(0.54, 0.18, 0.54, i < 2 ? PALETTE.peachDeep : PALETTE.mintDeep);
          hat.position.y = 0.36;
          g.add(body, hat);
          root.add(g);
          workers.push({ group: g, body, hat, isGeomDefault: i < 2, idx: i });
        }

        let highPressure = false;

        return {
          onControl(id, val) {
            if (id === "pressure") highPressure = !!val;
          },
          update(elapsed) {
            // Bin stack fill level
            const fillCount = highPressure
              ? 10 + Math.round(Math.sin(elapsed * 4) * 1.5)
              : 4 + Math.round(Math.sin(elapsed * 2) * 1.5);

            binStack.forEach((b, i) => {
              const show = i < fillCount;
              b.visible = show;
              b.material.color.setHex(
                highPressure && i >= 6 ? PALETTE.rose : PALETTE.peach
              );
              b.position.y = 0.58 + Math.floor(i / 3) * 0.42 + Math.sin(elapsed * 3 + i) * 0.03;
            });

            // Free queue recycling loop
            const speed = highPressure ? 0.55 : 0.3;
            recycled.forEach((r) => {
              const t = (elapsed * speed + r.off) % 1.0;
              r.mesh.position.copy(freeLoop.curve.getPointAt(t));
              r.mesh.rotation.y = elapsed * 2;
            });

            // Workers: under high pressure, geometry workers rush over to Raster ("join the party!")
            workers.forEach((w, i) => {
              const helpingRaster = !w.isGeomDefault || highPressure;
              const targetX = helpingRaster
                ? 3.2 + (i % 2) * 1.6
                : -4.8 + i * 1.2;
              const targetZ = -2.4 + Math.floor(i / 2) * 1.1;
              const targetY = 1.6 + Math.sin(elapsed * 4 + i * 1.5) * 0.25;
              w.group.position.lerp(new THREE.Vector3(targetX, targetY, targetZ), 0.09);

              w.body.material.color.setHex(helpingRaster ? PALETTE.mint : PALETTE.peach);
              w.hat.material.color.setHex(helpingRaster ? PALETTE.mintDeep : PALETTE.peachDeep);
            });
          },
        };
      },
    },

    // 2.3 Cache Hierarchy
    "cache-hierarchy": {
      kicker: "SCENE 2.3 · MEMORY & TILE CACHES",
      title: "Four-Tier Cache Pyramid (Zero-Atomic Texture Hits)",
      subtitle: "L1 SuperTileCache → ScreenTileQuarterPool → SharedCachePool → DRAM",
      camera: { theta: 0.72, phi: 1.0, radius: 13.5, target: [0, 2.2, 0] },
      legend: [
        { color: HEX_STR.mint, label: "L1 SuperTileCache (Quad-Linear 8×8)" },
        { color: HEX_STR.sky, label: "ScreenTileQuarterPool (64 MiB, 4 Quarters)" },
        { color: HEX_STR.lavender, label: "SharedCachePool (64 KiB RT + RO Tex)" },
        { color: HEX_STR.slate, label: "Main Memory / DMA-BUF" },
      ],
      build(root, kit) {
        const tiers = [
          { y: 0.25, w: 7.4, h: 0.38, d: 7.4, color: PALETTE.slateLight, label: "Main RAM / Uncached DMA-BUF" },
          { y: 1.45, w: 5.5, h: 0.5, d: 5.5, color: PALETTE.lavender, label: "SharedCachePool (64 KiB chunks)" },
          { y: 2.75, w: 3.8, h: 0.55, d: 3.8, color: PALETTE.sky, label: "ScreenTileQuarterPool (64 MiB)" },
          { y: 4.05, w: 2.2, h: 0.65, d: 2.2, color: PALETTE.mint, label: "L1 SuperTileCache (Hot 8×8)" },
        ];

        const tierMeshes = [];
        tiers.forEach((t) => {
          const m = kit.makeBlock(t.w, t.h, t.d, t.color);
          m.position.y = t.y;
          root.add(m);
          const lbl = kit.makeLabel(t.label, { scale: 0.0112 });
          lbl.position.set(t.w / 2 + 1.5, t.y + 0.1, 0);
          root.add(lbl);
          tierMeshes.push(m);
        });

        // Floating 4-quarter blocks orbiting the QuarterPool tier
        const quarters = [];
        const qColors = [PALETTE.sky, PALETTE.mint, PALETTE.butter, PALETTE.peach];
        for (let i = 0; i < 4; i++) {
          const q = kit.makeBlock(0.55, 0.35, 0.55, qColors[i]);
          root.add(q);
          quarters.push({ mesh: q, a: (i / 4) * Math.PI * 2 });
        }

        // Streaming cache-hit blocks rising from SharedCache → L1
        const hits = [];
        for (let i = 0; i < 6; i++) {
          const h = kit.makeBlock(0.34, 0.34, 0.34, i % 2 === 0 ? PALETTE.mint : PALETTE.butter);
          root.add(h);
          hits.push({ mesh: h, off: i / 6, angle: i * 1.05 });
        }

        return {
          update(elapsed) {
            tierMeshes.forEach((m, i) => {
              m.rotation.y = Math.sin(elapsed * 0.4 + i * 0.6) * 0.06;
            });

            quarters.forEach((q, i) => {
              const a = q.a + elapsed * 0.7;
              q.mesh.position.set(Math.cos(a) * 2.55, 2.78 + Math.sin(elapsed * 2 + i) * 0.14, Math.sin(a) * 2.55);
              q.mesh.rotation.y = -a;
            });

            hits.forEach((h) => {
              const p = (elapsed * 0.45 + h.off) % 1.0;
              const y = 0.5 + p * 3.8;
              const r = 3.1 * (1 - p * 0.68);
              const a = h.angle + p * 2.4;
              h.mesh.position.set(Math.cos(a) * r, y, Math.sin(a) * r);
              h.mesh.rotation.x = elapsed * 2;
              h.mesh.rotation.y = elapsed * 1.5;
            });
          },
        };
      },
    },

    // 2.4 Hi-Z & Fast Clears (The Art of Doing Nothing)
    "hiz-fast-clear": {
      kicker: "SCENE 2.4 · HI-Z & FAST CLEARS",
      title: "Conservative Hi-Z Rejection & Deferred Fast Clears",
      subtitle: "Toggle Hi-Z or sweep a 1-bit Fast Clear across the tile grid",
      camera: { theta: 0.66, phi: 0.98, radius: 13.4, target: [0, 1.7, 0] },
      controls: [
        {
          id: "hiz",
          type: "toggle",
          initial: true,
          labelOn: "Hi-Z Pyramid: ON",
          labelOff: "Hi-Z Pyramid: OFF",
        },
        {
          id: "fastClear",
          type: "action",
          label: "Sweep Fast Clear",
        },
      ],
      legend: [
        { color: HEX_STR.sky, label: "Fast-Cleared Tile (1-bit flag)" },
        { color: HEX_STR.mint, label: "Near Occluder + Hi-Z Shield" },
        { color: HEX_STR.rose, label: "Rear Triangle Rejected by Hi-Z" },
        { color: HEX_STR.peach, label: "Touched / Materialized Tile" },
      ],
      build(root, kit) {
        // 5x5 tile grid representing FastClearPlane
        const tiles = [];
        for (let tz = 0; tz < 5; tz++) {
          for (let tx = 0; tx < 5; tx++) {
            const tile = kit.makeBlock(1.1, 0.25, 1.1, PALETTE.sky);
            tile.position.set((tx - 2) * 1.24, 0.16, (tz - 2) * 1.24);
            root.add(tile);
            tiles.push({ mesh: tile, tx, tz, touched: false, flash: 0 });
          }
        }

        // Near occluder slab + translucent Hi-Z depth ceiling covering center 3x3
        const occluder = kit.makeBlock(3.6, 0.28, 3.6, PALETTE.mint);
        occluder.position.set(0, 1.85, 0);
        root.add(occluder);

        const hizShield = kit.makeBlock(3.9, 0.12, 3.9, PALETTE.mint, {
          transparent: true,
          opacity: 0.32,
          emissive: PALETTE.mintDeep,
          emissiveIntensity: 0.35,
        });
        hizShield.position.set(0, 2.35, 0);
        root.add(hizShield);

        const hizLbl = kit.makeLabel("Hi-Z Depth Bound (z_max)", { scale: 0.0115 });
        hizLbl.position.set(0, 2.95, -2.2);
        root.add(hizLbl);

        // Incoming rear triangles (pyramids) falling from above
        const probes = [];
        const coneGeo = new THREE.ConeGeometry(0.45, 0.72, 3);
        for (let i = 0; i < 6; i++) {
          const m = new THREE.Mesh(coneGeo, kit.makeMat(PALETTE.peach));
          m.rotation.x = Math.PI;
          m.castShadow = true;
          root.add(m);
          const x = ((i % 3) - 1) * 1.24;
          const z = (Math.floor(i / 3) * 2 - 1) * 0.9;
          probes.push({ mesh: m, x, z, phase: i / 6 });
        }

        let hizEnabled = true;
        let clearSweep = 1.0;

        return {
          onControl(id, val) {
            if (id === "hiz") {
              hizEnabled = !!val;
              hizShield.visible = hizEnabled;
              hizLbl.visible = hizEnabled;
            } else if (id === "fastClear") {
              clearSweep = 0;
              tiles.forEach((t) => {
                t.touched = false;
                t.flash = 1.0;
              });
            }
          },
          update(elapsed, dt) {
            clearSweep = Math.min(1.5, clearSweep + dt * 1.8);

            // Animate tiles: crisp sky-blue when fast-cleared, peach when materialized
            tiles.forEach((t) => {
              const waveDist = (t.tx + t.tz) / 8;
              const sweeping = clearSweep < 1.3 && Math.abs(clearSweep - waveDist) < 0.25;
              if (sweeping) {
                t.mesh.position.y = 0.42;
                t.mesh.material.color.setHex(PALETTE.butter);
              } else {
                t.mesh.position.y += (0.16 - t.mesh.position.y) * 0.14;
                t.mesh.material.color.setHex(t.touched ? PALETTE.peach : PALETTE.sky);
              }
            });

            // Incoming rear triangles test against Hi-Z shield
            probes.forEach((pr) => {
              const p = (elapsed * 0.55 + pr.phase) % 1.0;
              if (hizEnabled) {
                // Fall to Hi-Z ceiling (y=2.6), turn rose, bounce away!
                if (p < 0.45) {
                  const u = p / 0.45;
                  pr.mesh.position.set(pr.x, 4.8 - u * 2.1, pr.z);
                  pr.mesh.material.color.setHex(PALETTE.peach);
                  pr.mesh.scale.setScalar(1);
                } else {
                  const u = (p - 0.45) / 0.55;
                  pr.mesh.position.set(
                    pr.x + Math.sin(pr.phase * 12) * u * 1.4,
                    2.7 + Math.sin(u * Math.PI) * 1.1,
                    pr.z + u * 1.6
                  );
                  pr.mesh.material.color.setHex(PALETTE.rose);
                  pr.mesh.scale.setScalar(Math.max(0.05, 1 - u * 0.85));
                }
              } else {
                // Without Hi-Z, every rear triangle crashes down and touches tiles!
                const u = p;
                pr.mesh.position.set(pr.x, 4.8 - u * 4.3, pr.z);
                pr.mesh.material.color.setHex(PALETTE.peach);
                pr.mesh.scale.setScalar(1);
                if (u > 0.88) {
                  tiles.forEach((t) => {
                    if (
                      Math.abs(t.mesh.position.x - pr.x) < 0.7 &&
                      Math.abs(t.mesh.position.z - pr.z) < 0.7
                    ) {
                      t.touched = true;
                    }
                  });
                }
              }
            });
          },
        };
      },
    },

    // 2.5 Compute Units, Vertex & Geometry Shader Scheduling
    "compute-vs-gs": {
      kicker: "SCENE 2.5 · GEOMETRY & COMPUTE UNITS",
      title: "Parallel VS/GS Shards & Compute Units with 64 KiB LDS",
      subtitle: "Wide vertex waves bin triangles while Compute Units yield at barriers",
      camera: { theta: 0.55, phi: 1.0, radius: 14.5, target: [0, 1.6, 0] },
      legend: [
        { color: HEX_STR.peach, label: "Parallel VS / GS Waves" },
        { color: HEX_STR.sky, label: "18-Vert Clipper & Bin Shards" },
        { color: HEX_STR.butter, label: "Compute Unit (64 KiB LDS)" },
        { color: HEX_STR.lavender, label: "OpControlBarrier / 2 MiB Spill" },
      ],
      build(root, kit) {
        // Left island: ParallelGeomBatch (VS -> GS -> Clipper -> Bin Shards)
        const geomDeck = kit.makeBlock(5.2, 0.25, 6.2, PALETTE.slateLight);
        geomDeck.position.set(-3.3, 0.14, 0);
        root.add(geomDeck);

        const vsBox = kit.makeBlock(1.8, 1.2, 4.6, PALETTE.peach);
        vsBox.position.set(-4.6, 0.88, 0);
        root.add(vsBox);
        const vsLbl = kit.makeLabel("Parallel VS / GS (W-wide)", { scale: 0.011 });
        vsLbl.position.set(-4.6, 2.05, 0);
        root.add(vsLbl);

        const clipBox = kit.makeBlock(1.1, 1.5, 4.2, PALETTE.sky, {
          transparent: true,
          opacity: 0.72,
        });
        clipBox.position.set(-2.2, 1.0, 0);
        root.add(clipBox);
        const clipLbl = kit.makeLabel("18-Vert Clip + Shards", { scale: 0.0105 });
        clipLbl.position.set(-2.2, 2.2, 0);
        root.add(clipLbl);

        // Flying geometry triangles from VS through Clipper
        const tris = [];
        const triGeo = new THREE.TetrahedronGeometry(0.32);
        for (let i = 0; i < 6; i++) {
          const t = new THREE.Mesh(triGeo, kit.makeMat(PALETTE.peachDeep));
          t.castShadow = true;
          root.add(t);
          tris.push({ mesh: t, z: (i - 2.5) * 0.72, off: i / 6 });
        }

        // Right island: ComputeUnit with 64 KiB LDS + OpControlBarrier gate + 2 MiB spill slab
        const cuDeck = kit.makeBlock(5.2, 0.25, 6.2, PALETTE.slateLight);
        cuDeck.position.set(3.3, 0.14, 0);
        root.add(cuDeck);

        const ldsCube = kit.makeBlock(1.8, 1.8, 1.8, PALETTE.butter, {
          emissive: PALETTE.butterDeep,
          emissiveIntensity: 0.18,
        });
        ldsCube.position.set(3.3, 1.18, -1.7);
        root.add(ldsCube);
        const ldsLbl = kit.makeLabel("64 KiB Workgroup LDS", { scale: 0.011 });
        ldsLbl.position.set(3.3, 2.65, -1.7);
        root.add(ldsLbl);

        const barrierGate = kit.makeBlock(3.8, 1.9, 0.18, PALETTE.lavender, {
          transparent: true,
          opacity: 0.52,
        });
        barrierGate.position.set(3.3, 1.2, 0.55);
        root.add(barrierGate);
        const barLbl = kit.makeLabel("OpControlBarrier (Coroutine Yield)", { scale: 0.0105 });
        barLbl.position.set(3.3, 2.65, 0.55);
        root.add(barLbl);

        // 4 Compute workgroup waves marching, pausing at barrier, then releasing together!
        const cuWaves = [];
        for (let i = 0; i < 4; i++) {
          const w = kit.makeBlock(0.62, 0.62, 0.62, PALETTE.mint);
          root.add(w);
          cuWaves.push({ mesh: w, x: 1.9 + i * 0.92, delay: i * 0.08 });
        }

        return {
          update(elapsed) {
            tris.forEach((tr) => {
              const p = (elapsed * 0.5 + tr.off) % 1.0;
              tr.mesh.position.set(-5.0 + p * 4.2, 1.0 + Math.sin(p * Math.PI) * 0.55, tr.z);
              tr.mesh.rotation.y = elapsed * 2.5;
              tr.mesh.rotation.x = elapsed * 1.8;
            });

            // Synchronized workgroup barrier dance!
            const cycle = (elapsed * 0.36) % 1.0;
            cuWaves.forEach((cw) => {
              let z;
              let col = PALETTE.mint;
              if (cycle < 0.42) {
                // Approach barrier at staggered speeds, stop at z=0.05
                const local = Math.min(1, Math.max(0, (cycle - cw.delay) / 0.25));
                z = 2.6 - local * 1.65;
                if (local >= 1) col = PALETTE.lavender; // Waiting at barrier!
              } else if (cycle < 0.58) {
                // All 4 arrived -> barrier flash!
                z = 0.95;
                col = PALETTE.butter;
              } else {
                // Released together toward LDS!
                const u = (cycle - 0.58) / 0.42;
                z = 0.95 - u * 1.9;
                col = PALETTE.mint;
              }
              cw.mesh.position.set(cw.x, 0.68, z);
              cw.mesh.material.color.setHex(col);
            });

            barrierGate.material.opacity =
              cycle >= 0.42 && cycle < 0.58 ? 0.14 : 0.55;
            ldsCube.rotation.y = elapsed * 0.35;
          },
        };
      },
    },
  };

  window.VrooomExplainer.initPage({ scenes });
})();
