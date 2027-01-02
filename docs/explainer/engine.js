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

/* Shared Three.js Scrollytelling Engine & Pastel 3D Kit for VROOOM Explainer for Humans */

(function () {
  "use strict";

  const THEME_KEY = "vrooom-explainer-theme";

  // Harmonious pastel palette (vivid enough to pop in both Light and Dark themes)
  const PALETTE = {
    mint: 0x6dd6b3,
    mintDeep: 0x38b48b,
    peach: 0xf79983,
    peachDeep: 0xe66c50,
    lavender: 0xa294fa,
    lavenderDeep: 0x7662e8,
    sky: 0x72c2fa,
    skyDeep: 0x3e9be6,
    butter: 0xf7cf65,
    butterDeep: 0xe0aa26,
    rose: 0xf28cb2,
    roseDeep: 0xd95989,
    sage: 0xa8cbbd,
    lilac: 0xcab0fa,
    cream: 0xeae2d6,
    slateLight: 0xbcb7d1,
    slateDark: 0x3b3a54,
  };

  const HEX_STR = {
    mint: "#74d4b3",
    peach: "#f79d87",
    lavender: "#a899ff",
    sky: "#78c4fa",
    butter: "#f7cf63",
    rose: "#f28fb4",
    slate: "#9b98b4",
  };

  function getSavedTheme() {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved === "light" || saved === "dark") return saved;
    } catch (_) {
      /* ignore storage errors */
    }
    if (
      window.matchMedia &&
      window.matchMedia("(prefers-color-scheme: dark)").matches
    ) {
      return "dark";
    }
    return "light";
  }

  function applyThemeToDOM(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch (_) {
      /* ignore */
    }
    const btn = document.getElementById("themeToggleBtn");
    if (btn) {
      btn.innerHTML =
        theme === "dark"
          ? '<span aria-hidden="true">&#9728;</span> Light Mode'
          : '<span aria-hidden="true">&#9790;</span> Dark Mode';
    }
  }

  // Apply theme immediately to avoid flash
  applyThemeToDOM(getSavedTheme());

  // 3D Kit Helpers
  function makeMat(color, opts) {
    const o = opts || {};
    return new THREE.MeshStandardMaterial({
      color: color,
      roughness: o.roughness !== undefined ? o.roughness : 0.42,
      metalness: o.metalness !== undefined ? o.metalness : 0.06,
      transparent: !!o.transparent,
      opacity: o.opacity !== undefined ? o.opacity : 1.0,
      emissive: o.emissive !== undefined ? o.emissive : 0x000000,
      emissiveIntensity:
        o.emissiveIntensity !== undefined ? o.emissiveIntensity : 0.2,
      flatShading: !!o.flatShading,
      side: o.doubleSide ? THREE.DoubleSide : THREE.FrontSide,
    });
  }

  function makeBlock(w, h, d, color, opts) {
    const o = opts || {};
    const geo = new THREE.BoxGeometry(w, h, d);
    const mesh = new THREE.Mesh(geo, makeMat(color, o));
    mesh.castShadow = o.shadow !== false;
    mesh.receiveShadow = o.shadow !== false;
    if (o.outline !== false) {
      const edges = new THREE.EdgesGeometry(geo);
      const lineMat = new THREE.LineBasicMaterial({
        color: o.outlineColor !== undefined ? o.outlineColor : 0x2d2a42,
        transparent: true,
        opacity: o.outlineOpacity !== undefined ? o.outlineOpacity : 0.22,
      });
      const wire = new THREE.LineSegments(edges, lineMat);
      wire.userData.isBlockEdge = true;
      mesh.add(wire);
    }
    return mesh;
  }

  function makePill(radius, length, color, opts) {
    const geo = new THREE.CylinderGeometry(radius, radius, length, 20);
    const mesh = new THREE.Mesh(geo, makeMat(color, opts));
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return mesh;
  }

  function makeOrb(radius, color, opts) {
    const geo = new THREE.SphereGeometry(radius, 20, 16);
    const mesh = new THREE.Mesh(geo, makeMat(color, opts));
    mesh.castShadow = true;
    return mesh;
  }

  // Crisp floating 3D label rendered onto a canvas texture
  function makeLabel(text, opts) {
    const o = opts || {};
    const canvas = document.createElement("canvas");
    const fontSize = o.fontSize || 34;
    const padX = 24;
    const padY = 14;
    const ctx = canvas.getContext("2d");
    ctx.font = `700 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    const metrics = ctx.measureText(text);
    const w = Math.ceil(metrics.width + padX * 2);
    const h = Math.ceil(fontSize + padY * 2);
    canvas.width = w;
    canvas.height = h;

    const draw = (isDark) => {
      ctx.clearRect(0, 0, w, h);
      const r = 16;
      ctx.beginPath();
      ctx.moveTo(r, 0);
      ctx.lineTo(w - r, 0);
      ctx.quadraticCurveTo(w, 0, w, r);
      ctx.lineTo(w, h - r);
      ctx.quadraticCurveTo(w, h, w - r, h);
      ctx.lineTo(r, h);
      ctx.quadraticCurveTo(0, h, 0, h - r);
      ctx.lineTo(0, r);
      ctx.quadraticCurveTo(0, 0, r, 0);
      ctx.closePath();

      ctx.fillStyle = o.bg
        ? o.bg
        : isDark
        ? "rgba(28, 28, 44, 0.88)"
        : "rgba(255, 255, 255, 0.92)";
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = o.border
        ? o.border
        : isDark
        ? "rgba(184, 172, 255, 0.45)"
        : "rgba(123, 107, 230, 0.30)";
      ctx.stroke();

      ctx.font = `700 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = o.color ? o.color : isDark ? "#f2f0ff" : "#242136";
      ctx.fillText(text, w / 2, h / 2 + 1);
    };

    const isDarkInit =
      document.documentElement.getAttribute("data-theme") === "dark";
    draw(isDarkInit);

    const tex = new THREE.CanvasTexture(canvas);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    const mat = new THREE.SpriteMaterial({
      map: tex,
      transparent: true,
      depthTest: o.depthTest !== undefined ? o.depthTest : true,
    });
    const sprite = new THREE.Sprite(mat);
    const scale = (o.scale || 0.0115) * 0.46;
    sprite.scale.set(w * scale, h * scale, 1);
    sprite.userData.redrawTheme = (isDark) => {
      draw(isDark);
      tex.needsUpdate = true;
    };
    return sprite;
  }

  function makeTube(points, radius, color, opts) {
    const curve = new THREE.CatmullRomCurve3(points);
    const geo = new THREE.TubeGeometry(curve, 32, radius, 10, false);
    const mesh = new THREE.Mesh(geo, makeMat(color, opts));
    return { mesh, curve };
  }

  function makeFloor(size) {
    const group = new THREE.Group();
    const s = size || 22;
    const plane = new THREE.Mesh(
      new THREE.CircleGeometry(s * 0.56, 48),
      new THREE.MeshStandardMaterial({
        color: 0xe9e6f3,
        roughness: 0.92,
        metalness: 0.0,
      })
    );
    plane.rotation.x = -Math.PI / 2;
    plane.position.y = -0.02;
    plane.receiveShadow = true;
    group.add(plane);

    const grid = new THREE.GridHelper(s, 22, 0xc4bed9, 0xd9d5e8);
    grid.material.transparent = true;
    grid.material.opacity = 0.45;
    group.add(grid);

    group.userData.applyTheme = (isDark) => {
      plane.material.color.setHex(isDark ? 0x1a1a2b : 0xe9e6f3);
      grid.material.color.setHex(isDark ? 0x3a3959 : 0xc6c0dc);
      grid.material.opacity = isDark ? 0.36 : 0.48;
    };
    return group;
  }

  // Main Controller
  function initPage(config) {
    const themeBtn = document.getElementById("themeToggleBtn");
    const canvasWrap = document.getElementById("stageCanvasWrap");
    const fallbackEl = document.getElementById("stageFallback");
    const kickerEl = document.getElementById("stageKicker");
    const titleEl = document.getElementById("stageTitle");
    const subEl = document.getElementById("stageSub");
    const controlsEl = document.getElementById("stageControls");
    const legendEl = document.getElementById("stageLegend");
    const dotsEl = document.getElementById("sceneDots");
    const playPauseBtn = document.getElementById("playPauseBtn");
    const resetCamBtn = document.getElementById("resetCamBtn");
    const progressEl = document.getElementById("readingProgress");

    // Reading progress bar
    function updateProgress() {
      if (!progressEl) return;
      const doc = document.documentElement;
      const max = doc.scrollHeight - window.innerHeight;
      const pct = max > 0 ? Math.min(100, Math.max(0, (window.scrollY / max) * 100)) : 0;
      progressEl.style.width = pct.toFixed(1) + "%";
    }
    window.addEventListener("scroll", updateProgress, { passive: true });
    updateProgress();

    // Verify Three.js + WebGL availability
    if (typeof window.THREE === "undefined") {
      if (fallbackEl) {
        fallbackEl.classList.add("visible");
        fallbackEl.innerHTML =
          "<strong>3D View Unavailable Offline</strong><span>Three.js could not be loaded from the CDN. Connect to the internet or serve a local copy of three.min.js to enjoy the interactive 3D animations.</span>";
      }
      if (themeBtn) {
        themeBtn.addEventListener("click", () => {
          const cur = document.documentElement.getAttribute("data-theme");
          applyThemeToDOM(cur === "dark" ? "light" : "dark");
        });
      }
      return;
    }

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    } catch (err) {
      if (fallbackEl) {
        fallbackEl.classList.add("visible");
        fallbackEl.innerHTML =
          "<strong>WebGL Unavailable</strong><span>Your browser did not provide a WebGL context for the 3D canvas.</span>";
      }
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.outputEncoding = THREE.sRGBEncoding;
    canvasWrap.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 120);
    camera.position.set(8.5, 6.2, 9.5);

    // Soft studio lighting for pastel look
    const hemiLight = new THREE.HemisphereLight(0xffffff, 0xc9c3e2, 0.92);
    hemiLight.position.set(0, 14, 0);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff9f0, 0.92);
    keyLight.position.set(9, 14, 10);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 1;
    keyLight.shadow.camera.far = 40;
    const d = 11;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.0005;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xb8d8ff, 0.45);
    rimLight.position.set(-10, 6, -8);
    scene.add(rimLight);

    const floor = makeFloor(24);
    scene.add(floor);

    const dioramaRoot = new THREE.Group();
    scene.add(dioramaRoot);

    // Camera orbit state (smooth spherical lerp, mouse drag never hijacks scroll)
    const camState = {
      target: new THREE.Vector3(0, 1.2, 0),
      goalTarget: new THREE.Vector3(0, 1.2, 0),
      theta: 0.72,
      goalTheta: 0.72,
      phi: 1.06,
      goalPhi: 1.06,
      radius: 13.5,
      goalRadius: 13.5,
      defaultTheta: 0.72,
      defaultPhi: 1.06,
      defaultRadius: 13.5,
      defaultTarget: new THREE.Vector3(0, 1.2, 0),
      dragging: false,
      lastX: 0,
      lastY: 0,
      userDragged: false,
      autoOrbit: 0.08,
    };

    canvasWrap.addEventListener("pointerdown", (e) => {
      camState.dragging = true;
      camState.userDragged = true;
      camState.lastX = e.clientX;
      camState.lastY = e.clientY;
      canvasWrap.setPointerCapture(e.pointerId);
    });

    canvasWrap.addEventListener("pointermove", (e) => {
      if (!camState.dragging) return;
      const dx = e.clientX - camState.lastX;
      const dy = e.clientY - camState.lastY;
      camState.lastX = e.clientX;
      camState.lastY = e.clientY;
      camState.goalTheta -= dx * 0.008;
      camState.goalPhi = Math.max(0.32, Math.min(1.42, camState.goalPhi - dy * 0.007));
    });

    const endDrag = () => {
      camState.dragging = false;
    };
    canvasWrap.addEventListener("pointerup", endDrag);
    canvasWrap.addEventListener("pointercancel", endDrag);

    if (resetCamBtn) {
      resetCamBtn.addEventListener("click", () => {
        camState.userDragged = false;
        camState.goalTheta = camState.defaultTheta;
        camState.goalPhi = camState.defaultPhi;
        camState.goalRadius = camState.defaultRadius;
        camState.goalTarget.copy(camState.defaultTarget);
      });
    }

    let paused = false;
    if (playPauseBtn) {
      playPauseBtn.addEventListener("click", () => {
        paused = !paused;
        playPauseBtn.textContent = paused ? "Resume" : "Pause";
      });
    }

    // Build all scenes upfront so switching on scroll is instant and stutter-free
    const builtScenes = {};
    const sceneOrder = [];
    const steps = Array.from(document.querySelectorAll(".story-step[data-scene]"));

    steps.forEach((el, idx) => {
      const id = el.getAttribute("data-scene");
      sceneOrder.push({ id, el, idx });
      const def = config.scenes[id];
      if (!def) return;
      const group = new THREE.Group();
      group.visible = false;
      dioramaRoot.add(group);
      const api = def.build(group, {
        PALETTE,
        HEX_STR,
        makeMat,
        makeBlock,
        makePill,
        makeOrb,
        makeLabel,
        makeTube,
      });
      builtScenes[id] = {
        id,
        def,
        group,
        api: api || {},
      };
    });

    // Build section dot rail
    if (dotsEl) {
      dotsEl.innerHTML = "";
      sceneOrder.forEach(({ id, el }) => {
        const dot = document.createElement("button");
        dot.className = "scene-dot";
        dot.type = "button";
        dot.title = (config.scenes[id] && config.scenes[id].title) || id;
        dot.setAttribute("aria-label", dot.title);
        dot.addEventListener("click", () => {
          el.scrollIntoView({ behavior: "smooth", block: "center" });
        });
        dotsEl.appendChild(dot);
      });
    }

    // Apply Light/Dark theme to Three.js scene & all sprites
    function syncSceneTheme(theme) {
      const isDark = theme === "dark";
      const bgHex = isDark ? 0x151522 : 0xeeebf7;
      scene.background = new THREE.Color(bgHex);
      scene.fog = new THREE.Fog(bgHex, 22, 46);
      hemiLight.color.setHex(isDark ? 0xd9dcff : 0xfaf9ff);
      hemiLight.groundColor.setHex(isDark ? 0x201f33 : 0xb3acc9);
      hemiLight.intensity = isDark ? 0.72 : 0.56;
      keyLight.intensity = isDark ? 0.82 : 0.66;
      rimLight.intensity = isDark ? 0.42 : 0.28;
      floor.userData.applyTheme(isDark);

      dioramaRoot.traverse((obj) => {
        if (obj.userData && typeof obj.userData.redrawTheme === "function") {
          obj.userData.redrawTheme(isDark);
        }
        if (obj.userData && obj.userData.isBlockEdge && obj.material) {
          obj.material.color.setHex(isDark ? 0xffffff : 0x2d2a42);
          obj.material.opacity = isDark ? 0.24 : 0.18;
        }
      });
    }

    syncSceneTheme(document.documentElement.getAttribute("data-theme") || "light");

    if (themeBtn) {
      themeBtn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme");
        const next = cur === "dark" ? "light" : "dark";
        applyThemeToDOM(next);
        syncSceneTheme(next);
      });
    }

    let activeId = null;

    function activateScene(id) {
      if (activeId === id || !builtScenes[id]) return;
      activeId = id;

      Object.keys(builtScenes).forEach((k) => {
        builtScenes[k].group.visible = k === id;
      });

      const entry = builtScenes[id];
      const def = entry.def;

      // Update active card & dots
      steps.forEach((el, idx) => {
        const match = el.getAttribute("data-scene") === id;
        el.classList.toggle("is-active", match);
        if (dotsEl && dotsEl.children[idx]) {
          dotsEl.children[idx].classList.toggle("active", match);
        }
      });

      // Update HUD text
      if (kickerEl) kickerEl.textContent = def.kicker || "3D DIORAMA";
      if (titleEl) titleEl.textContent = def.title || "";
      if (subEl) subEl.textContent = def.subtitle || "";

      // Update camera goals
      const camCfg = def.camera || {};
      camState.defaultTheta = camCfg.theta !== undefined ? camCfg.theta : 0.72;
      camState.defaultPhi = camCfg.phi !== undefined ? camCfg.phi : 1.05;
      camState.defaultRadius = camCfg.radius !== undefined ? camCfg.radius : 13.5;
      const t = camCfg.target || [0, 1.2, 0];
      camState.defaultTarget.set(t[0], t[1], t[2]);

      camState.userDragged = false;
      camState.goalTheta = camState.defaultTheta;
      camState.goalPhi = camState.defaultPhi;
      camState.goalRadius = camState.defaultRadius;
      camState.goalTarget.copy(camState.defaultTarget);

      // Reuse each scene's buttons so their state stays in sync with the scene.
      if (controlsEl && !entry.controlButtons) {
        entry.controlButtons = [];
        if (Array.isArray(def.controls)) {
          def.controls.forEach((ctrl) => {
            if (ctrl.type === "segment") {
              const buttons = [];
              ctrl.options.forEach((opt) => {
                const b = document.createElement("button");
                b.type = "button";
                b.className = "ctrl-btn" + (opt.active ? " active" : "");
                b.textContent = opt.label;
                b.addEventListener("click", () => {
                  // Deactivate sibling segment buttons
                  buttons.forEach((sb) => sb.classList.remove("active"));
                  b.classList.add("active");
                  if (entry.api && typeof entry.api.onControl === "function") {
                    entry.api.onControl(ctrl.id, opt.value);
                  }
                });
                buttons.push(b);
                entry.controlButtons.push(b);
              });
            } else if (ctrl.type === "toggle") {
              let on = !!ctrl.initial;
              const b = document.createElement("button");
              b.type = "button";
              b.className = "ctrl-btn" + (on ? " active" : "");
              b.textContent = on ? ctrl.labelOn : ctrl.labelOff;
              b.addEventListener("click", () => {
                on = !on;
                b.classList.toggle("active", on);
                b.textContent = on ? ctrl.labelOn : ctrl.labelOff;
                if (entry.api && typeof entry.api.onControl === "function") {
                  entry.api.onControl(ctrl.id, on);
                }
              });
              entry.controlButtons.push(b);
            } else if (ctrl.type === "action") {
              const b = document.createElement("button");
              b.type = "button";
              b.className = "ctrl-btn";
              b.textContent = ctrl.label;
              b.addEventListener("click", () => {
                if (entry.api && typeof entry.api.onControl === "function") {
                  entry.api.onControl(ctrl.id, true);
                }
              });
              entry.controlButtons.push(b);
            }
          });
        }
      }

      if (controlsEl) controlsEl.replaceChildren(...entry.controlButtons);

      // Build legend
      if (legendEl) {
        legendEl.innerHTML = "";
        (def.legend || []).forEach((item) => {
          const span = document.createElement("span");
          span.className = "legend-item";
          const sw = document.createElement("span");
          sw.className = "legend-swatch";
          sw.style.background = item.color;
          span.appendChild(sw);
          span.appendChild(document.createTextNode(item.label));
          legendEl.appendChild(span);
        });
      }

      if (entry.api && typeof entry.api.onEnter === "function") {
        entry.api.onEnter();
      }
    }

    // Scroll observer
    const observer = new IntersectionObserver(
      (entries) => {
        let best = null;
        entries.forEach((en) => {
          if (en.isIntersecting) {
            if (!best || en.intersectionRatio > best.intersectionRatio) {
              best = en;
            }
          }
        });
        if (best) {
          activateScene(best.target.getAttribute("data-scene"));
        }
      },
      {
        rootMargin: "-22% 0px -32% 0px",
        threshold: [0.15, 0.35, 0.6, 0.85],
      }
    );

    steps.forEach((el) => {
      observer.observe(el);
      el.addEventListener("click", () => {
        activateScene(el.getAttribute("data-scene"));
      });
    });

    if (sceneOrder.length > 0) {
      activateScene(sceneOrder[0].id);
    }

    // Resize handling
    function resize() {
      const rect = canvasWrap.getBoundingClientRect();
      const w = Math.max(1, Math.floor(rect.width));
      const h = Math.max(1, Math.floor(rect.height));
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    }

    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(resize).observe(canvasWrap);
    }
    window.addEventListener("resize", resize);
    resize();

    // Animation loop
    let lastTime = performance.now();
    let elapsed = 0;

    function tick(now) {
      requestAnimationFrame(tick);
      const dt = Math.max(0, Math.min(0.05, (now - lastTime) / 1000));
      lastTime = now;

      if (!paused) {
        elapsed += dt;
        if (!camState.userDragged && !camState.dragging) {
          camState.goalTheta =
            camState.defaultTheta + Math.sin(elapsed * 0.28) * 0.16;
        }
      }

      // Smooth camera interpolation
      const k = 1 - Math.exp(-6.5 * dt);
      camState.theta += (camState.goalTheta - camState.theta) * k;
      camState.phi += (camState.goalPhi - camState.phi) * k;
      camState.radius += (camState.goalRadius - camState.radius) * k;
      camState.target.lerp(camState.goalTarget, k);

      const sinPhi = Math.sin(camState.phi);
      camera.position.set(
        camState.target.x + camState.radius * sinPhi * Math.sin(camState.theta),
        camState.target.y + camState.radius * Math.cos(camState.phi),
        camState.target.z + camState.radius * sinPhi * Math.cos(camState.theta)
      );
      camera.lookAt(camState.target);

      if (activeId && builtScenes[activeId]) {
        const api = builtScenes[activeId].api;
        if (api && typeof api.update === "function" && !paused) {
          api.update(elapsed, dt);
        }
      }

      renderer.render(scene, camera);
    }

    requestAnimationFrame(tick);
  }

  window.VrooomExplainer = {
    PALETTE,
    HEX_STR,
    initPage,
  };
})();
