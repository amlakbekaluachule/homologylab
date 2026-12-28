"use strict";
/* HomologyLab demo engine + UI.
   The engine (top half) is a faithful JS port of the Python package:
   Vietoris-Rips filtration, GF(2) boundary ranks for Betti numbers, and
   standard matrix reduction for persistence pairs (H0 and H1).  It is
   exported for headless tests under Node. */

const MAX_POINTS = 36;
const EPS_MAX = 2.4;

function distances(points) {
  return points.map((p) =>
    points.map((q) => Math.hypot(p[0] - q[0], p[1] - q[1])));
}

/* All simplices of dimension <= 2 with their Rips diameter values,
   sorted by (value, dimension, lexicographic): faces before cofaces. */
function ripsEntries(points) {
  const d = distances(points);
  const n = points.length;
  const entries = [];
  for (let i = 0; i < n; i++) entries.push({ simplex: [i], value: 0 });
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++)
      entries.push({ simplex: [i, j], value: d[i][j] });
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++)
      for (let k = j + 1; k < n; k++)
        entries.push({
          simplex: [i, j, k],
          value: Math.max(d[i][j], d[i][k], d[j][k]),
        });
  entries.sort((a, b) =>
    a.value - b.value ||
    a.simplex.length - b.simplex.length ||
    a.simplex.join(",").localeCompare(b.simplex.join(",")));
  return entries;
}

function boundaryFaces(simplex) {
  if (simplex.length === 1) return [];
  return simplex.map((_, i) => simplex.filter((_, j) => j !== i));
}

/* Persistence pairs in dimensions 0 and 1 by standard GF(2) reduction.
   Columns are BigInt bitsets over the filtration order. */
function persistence(points) {
  const entries = ripsEntries(points);
  const index = new Map(entries.map((e, i) => [e.simplex.join(","), i]));
  const pivotColumn = new Map(); // low row -> reduced column
  const pairedCreator = new Map(); // creator index -> destroyer index
  const creators = [];
  entries.forEach((entry, j) => {
    let column = 0n;
    for (const face of boundaryFaces(entry.simplex))
      column |= 1n << BigInt(index.get(face.join(",")));
    while (column !== 0n) {
      const low = column.toString(2).length - 1;
      if (pivotColumn.has(low)) {
        column ^= pivotColumn.get(low);
      } else {
        pivotColumn.set(low, column);
        pairedCreator.set(low, j);
        break;
      }
    }
    if (column === 0n) creators.push(j);
  });
  const pairs = [];
  for (const j of creators) {
    const creator = entries[j];
    const dim = creator.simplex.length - 1;
    if (dim > 1) continue;
    const destroyer = pairedCreator.get(j);
    pairs.push({
      dim,
      birth: creator.value,
      death: destroyer === undefined ? Infinity : entries[destroyer].value,
    });
  }
  return pairs.sort((a, b) => a.dim - b.dim || a.birth - b.birth || a.death - b.death);
}

function rankGF2(columns) {
  const pivots = new Map();
  let rank = 0;
  for (let column of columns) {
    while (column !== 0n) {
      const pivot = (column & -column).toString(2).length - 1;
      if (pivots.has(pivot)) column ^= pivots.get(pivot);
      else { pivots.set(pivot, column); rank++; break; }
    }
  }
  return rank;
}

/* Betti numbers beta0, beta1 and simplex counts of the Rips complex at eps,
   via beta_k = n_k - rank(d_k) - rank(d_{k+1}). */
function bettiAt(points, eps) {
  const entries = ripsEntries(points).filter((e) => e.value <= eps);
  const byDim = [[], [], []];
  entries.forEach((e) => byDim[e.simplex.length - 1].push(e.simplex));
  const index = byDim.map(
    (simplices) => new Map(simplices.map((s, i) => [s.join(","), i])));
  const boundaryColumns = (dim) =>
    byDim[dim].map((simplex) => {
      let column = 0n;
      for (const face of boundaryFaces(simplex))
        column |= 1n << BigInt(index[dim - 1].get(face.join(",")));
      return column;
    });
  const rank1 = byDim[1].length ? rankGF2(boundaryColumns(1)) : 0;
  const rank2 = byDim[2].length ? rankGF2(boundaryColumns(2)) : 0;
  return {
    beta0: byDim[0].length - rank1,
    beta1: byDim[1].length - rank1 - rank2,
    vertices: byDim[0].length,
    edges: byDim[1].length,
    triangles: byDim[2].length,
  };
}

/* ------------------------------- presets ------------------------------- */

function seededRandom(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

const PRESETS = {
  circle() {
    return Array.from({ length: 18 }, (_, i) => {
      const t = (2 * Math.PI * i) / 18;
      return [Math.cos(t), Math.sin(t)];
    });
  },
  noisy() {
    const rand = seededRandom(7);
    return Array.from({ length: 26 }, () => {
      const t = rand() * 2 * Math.PI;
      return [Math.cos(t) + (rand() - 0.5) * 0.16,
              Math.sin(t) + (rand() - 0.5) * 0.16];
    });
  },
  eight() {
    return Array.from({ length: 28 }, (_, i) => {
      const t = (2 * Math.PI * i) / 28;
      return [1.25 * Math.sin(t), 1.25 * Math.sin(t) * Math.cos(t)];
    });
  },
  clusters() {
    const rand = seededRandom(3);
    const blob = (cx, cy) =>
      Array.from({ length: 12 }, () => [
        cx + (rand() + rand() - 1) * 0.34,
        cy + (rand() + rand() - 1) * 0.34,
      ]);
    return [...blob(-0.85, 0.15), ...blob(0.85, -0.15)];
  },
  moons() {
    const rand = seededRandom(11);
    const moon = (cx, cy, flip) =>
      Array.from({ length: 15 }, (_, i) => {
        const t = (Math.PI * i) / 14;
        return [cx + Math.cos(t) * 0.95 + (rand() - 0.5) * 0.07,
                cy + flip * Math.sin(t) * 0.8 + (rand() - 0.5) * 0.07];
      });
    return [...moon(-0.35, 0.35, 1), ...moon(0.35, -0.35, -1)];
  },
  random() {
    const rand = seededRandom((Math.random() * 1e9) | 0);
    return Array.from({ length: 24 }, () => [
      (rand() * 2 - 1) * 1.25, (rand() * 2 - 1) * 1.0,
    ]);
  },
};

if (typeof module !== "undefined" && module.exports) {
  module.exports = { persistence, bettiAt, ripsEntries, PRESETS, MAX_POINTS };
}

/* --------------------------------- UI ---------------------------------- */

if (typeof document !== "undefined") {
  const $ = (id) => document.getElementById(id);
  const canvas = $("canvas");
  const barcode = $("barcode");
  const diagram = $("diagram");
  const slider = $("epsilon");
  const epsOut = $("epsilon-value");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const INK = "#292524", MUTED = "#57534e", FAINT = "#a8a29e";
  const ACCENT = "#0f766e", GRAY = "#78716c", GRID = "#ede8dc", AXIS = "#d6d0c4";

  const DESCRIPTIONS = {
    circle: "Eighteen points on a unit circle. Grow ε and watch one loop be born, persist, and eventually fill in.",
    noisy: "Twenty-six points sampled around a circle with noise. One dominant H₁ bar survives; the rest is sampling noise.",
    eight: "A figure eight has two lobes — expect two long-lived loops in the barcode.",
    clusters: "Two separated clusters. β₀ stays at 2 until ε is large enough to bridge the gap.",
    moons: "Two interleaved moons. Components merge late; watch how the barcode records the interleaving.",
    random: "Twenty-four random points. Short bars everywhere — this is what noise looks like.",
  };

  let currentPreset = "circle";
  let points = PRESETS.circle();
  let pairs = persistence(points);
  let playing = false;
  let playFrame = null;
  let dragIndex = -1;
  let downPos = null;
  let moved = false;
  const show = { balls: true, triangles: true, grid: true };

  const WORLD = 1.55; // world half-extent mapped to canvas

  /* HiDPI: scale backing store, draw in CSS-pixel coordinates. */
  function fitCanvas(c) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = c.getBoundingClientRect();
    const w = Math.max(280, Math.round(rect.width));
    const ratio = c.id === "canvas" ? 600 / 960 : 360 / 640;
    const h = Math.round(w * ratio);
    if (c.width !== w * dpr || c.height !== h * dpr) {
      c.width = w * dpr; c.height = h * dpr;
      c.style.height = h + "px";
    }
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function geometry(w, h) {
    const scale = Math.min(w, h) / (2 * WORLD);
    return {
      scale,
      toCanvas: ([x, y]) => [w / 2 + x * scale, h / 2 - y * scale],
    };
  }
  function toWorld(event) {
    const rect = canvas.getBoundingClientRect();
    const { scale } = geometry(rect.width, rect.width * (600 / 960));
    const cx = event.clientX - rect.left, cy = event.clientY - rect.top;
    return [(cx - rect.width / 2) / scale,
            (rect.width * (600 / 960) / 2 - cy) / scale];
  }

  function draw() {
    const eps = parseFloat(slider.value);
    epsOut.textContent = eps.toFixed(3);
    const { ctx, w, h } = fitCanvas(canvas);
    const { scale, toCanvas } = geometry(w, h);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#fffefa";
    ctx.fillRect(0, 0, w, h);

    if (show.grid) {
      ctx.strokeStyle = GRID; ctx.lineWidth = 1;
      for (let v = -1.5; v <= 1.501; v += 0.5) {
        const [x] = toCanvas([v, 0]); const [, y] = toCanvas([0, v]);
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      }
      ctx.strokeStyle = AXIS;
      const [ox, oy] = toCanvas([0, 0]);
      ctx.beginPath(); ctx.moveTo(ox, 0); ctx.lineTo(ox, h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, oy); ctx.lineTo(w, oy); ctx.stroke();
    }

    const d = distances(points);

    if (show.balls && eps > 0) {
      ctx.fillStyle = "rgba(15,118,110,0.055)";
      ctx.strokeStyle = "rgba(15,118,110,0.16)";
      ctx.lineWidth = 1;
      for (const p of points) {
        const [x, y] = toCanvas(p);
        ctx.beginPath();
        ctx.arc(x, y, (eps / 2) * scale, 0, 2 * Math.PI);
        ctx.fill(); ctx.stroke();
      }
    }

    if (show.triangles) {
      ctx.fillStyle = "rgba(15,118,110,0.10)";
      for (let i = 0; i < points.length; i++)
        for (let j = i + 1; j < points.length; j++)
          for (let k = j + 1; k < points.length; k++)
            if (Math.max(d[i][j], d[i][k], d[j][k]) <= eps) {
              ctx.beginPath();
              [points[i], points[j], points[k]].forEach((p, m) => {
                const [x, y] = toCanvas(p);
                if (m === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
              });
              ctx.closePath(); ctx.fill();
            }
    }

    ctx.strokeStyle = "rgba(15,118,110,0.5)";
    ctx.lineWidth = 1.2;
    for (let i = 0; i < points.length; i++)
      for (let j = i + 1; j < points.length; j++)
        if (d[i][j] <= eps) {
          const [x1, y1] = toCanvas(points[i]);
          const [x2, y2] = toCanvas(points[j]);
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        }

    points.forEach((p, i) => {
      const [x, y] = toCanvas(p);
      ctx.beginPath();
      ctx.arc(x, y, i === dragIndex ? 7 : 5.5, 0, 2 * Math.PI);
      ctx.fillStyle = i === dragIndex ? ACCENT : "#ffffff";
      ctx.fill();
      ctx.strokeStyle = INK; ctx.lineWidth = 1.8; ctx.stroke();
    });

    if (points.length === 0) {
      ctx.fillStyle = MUTED;
      ctx.font = "16px -apple-system, Helvetica, Arial, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No points. Click to add some, or choose a preset.", w / 2, h / 2);
      ctx.textAlign = "left";
    }

    updateStats(eps);
  }

  function longestLoop() {
    const loops = pairs.filter((p) => p.dim === 1)
      .sort((a, b) => (b.death - b.birth) - (a.death - a.birth));
    return loops.length ? loops[0] : null;
  }

  function updateStats(eps) {
    const b = bettiAt(points, eps);
    $("beta0").textContent = b.beta0;
    $("beta1").textContent = b.beta1;
    $("chi").textContent = b.vertices - b.edges + b.triangles;
    $("stat-points").textContent = points.length;
    $("stat-simplices").textContent = `${b.vertices} · ${b.edges} · ${b.triangles}`;
    $("point-count").textContent =
      `${points.length} / ${MAX_POINTS} points`;
    $("undo").disabled = points.length === 0;
    $("clear").disabled = points.length === 0;
    $("jitter").disabled = points.length === 0;

    const top = longestLoop();
    const readout = $("readout");
    if (top && top.death - top.birth > 0.05) {
      $("stat-loop").textContent =
        `(${top.birth.toFixed(3)}, ${top.death === Infinity ? "∞" : top.death.toFixed(3)})`;
      readout.innerHTML =
        `Longest-lived loop: born at <strong>${top.birth.toFixed(3)}</strong>, ` +
        (top.death === Infinity
          ? "never dies in range."
          : `dies at <strong>${top.death.toFixed(3)}</strong> ` +
            `(persistence ${(top.death - top.birth).toFixed(3)}).`);
    } else {
      $("stat-loop").textContent = "none";
      readout.textContent = points.length
        ? "No significant loop in this point cloud yet — try the circle preset, or arrange points in a ring."
        : "Add points to begin. A ring of points creates a loop; two separated groups create two components.";
    }
    const total = pairs.filter((p) => p.dim === 1 && p.death !== Infinity)
      .reduce((s, p) => s + (p.death - p.birth), 0);
    $("stat-total").textContent = total.toFixed(3);
    $("stat-essential").textContent =
      pairs.filter((p) => p.death === Infinity).length;

    drawBarcode(eps);
    drawDiagram();
  }

  function axis(ctx, w, h, pad) {
    ctx.strokeStyle = AXIS; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad, h - pad); ctx.lineTo(w - 12, h - pad);
    ctx.moveTo(pad, h - pad); ctx.lineTo(pad, 12);
    ctx.stroke();
    ctx.fillStyle = FAINT;
    ctx.font = "11px -apple-system, Helvetica, Arial, sans-serif";
    ctx.textAlign = "center";
    for (const v of [0, 0.5, 1, 1.5, 2, 2.4]) {
      const x = pad + (v / EPS_MAX) * (w - pad - 16);
      ctx.strokeStyle = GRID;
      ctx.beginPath(); ctx.moveTo(x, 12); ctx.lineTo(x, h - pad); ctx.stroke();
      ctx.fillText(v.toFixed(1), x, h - pad + 17);
    }
    ctx.textAlign = "left";
  }

  function drawBarcode(eps) {
    const { ctx, w, h } = fitCanvas(barcode);
    ctx.clearRect(0, 0, w, h);
    const pad = 36;
    axis(ctx, w, h, pad);
    const shown = [...pairs]
      .sort((a, b) => (b.death - b.birth) - (a.death - a.birth))
      .slice(0, 26)
      .sort((a, b) => a.dim - b.dim || a.birth - b.birth);
    if (!shown.length) {
      ctx.fillStyle = MUTED;
      ctx.font = "14px -apple-system, Helvetica, Arial, sans-serif";
      ctx.fillText("No homology classes yet.", pad + 8, 36);
    }
    const rowH = Math.min(11, (h - pad - 20) / Math.max(shown.length, 1));
    shown.forEach((p, i) => {
      const y = 16 + i * rowH;
      const x1 = pad + (p.birth / EPS_MAX) * (w - pad - 16);
      const x2 = pad + (Math.min(p.death, EPS_MAX) / EPS_MAX) * (w - pad - 16);
      ctx.strokeStyle = p.dim === 0 ? GRAY : ACCENT;
      ctx.lineWidth = Math.max(2, rowH - 3.5);
      ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(x1, y); ctx.lineTo(Math.max(x2, x1 + 2), y); ctx.stroke();
      if (p.death === Infinity) {
        ctx.fillStyle = ctx.strokeStyle;
        ctx.beginPath();
        ctx.moveTo(w - 12, y); ctx.lineTo(w - 20, y - 4); ctx.lineTo(w - 20, y + 4);
        ctx.closePath(); ctx.fill();
      }
    });
    const x = pad + (eps / EPS_MAX) * (w - pad - 16);
    ctx.strokeStyle = INK; ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(x, 8); ctx.lineTo(x, h - pad); ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawDiagram() {
    const { ctx, w, h } = fitCanvas(diagram);
    ctx.clearRect(0, 0, w, h);
    const pad = 36;
    axis(ctx, w, h, pad);
    const X = (v) => pad + (v / EPS_MAX) * (w - pad - 16);
    const Y = (v) => h - pad - (v / EPS_MAX) * (h - pad - 18);
    ctx.strokeStyle = AXIS; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(EPS_MAX), Y(EPS_MAX)); ctx.stroke();
    for (const p of pairs) {
      const death = Math.min(p.death, EPS_MAX);
      ctx.beginPath();
      ctx.arc(X(p.birth), Y(death), p.dim === 1 ? 4.5 : 3.5, 0, 2 * Math.PI);
      ctx.fillStyle = p.dim === 0 ? "rgba(120,113,108,0.85)" : ACCENT;
      ctx.fill();
      if (p.death === Infinity) {
        ctx.strokeStyle = ctx.fillStyle; ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(X(p.birth), Y(EPS_MAX));
        ctx.lineTo(X(p.birth), Y(EPS_MAX) - 8);
        ctx.stroke();
      }
    }
    ctx.fillStyle = MUTED;
    ctx.font = "11.5px -apple-system, Helvetica, Arial, sans-serif";
    ctx.fillText("birth", w - 44, h - 10);
    ctx.save();
    ctx.translate(13, h / 2); ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText("death", 0, 0);
    ctx.restore();
    ctx.textAlign = "left";
  }

  let recomputeTimer = null;
  function refresh(recomputePairs) {
    if (recomputePairs) {
      clearTimeout(recomputeTimer);
      recomputeTimer = setTimeout(() => { pairs = persistence(points); draw(); }, 50);
    }
    draw();
  }
  function setPoints(next) {
    points = next;
    pairs = persistence(points);
    draw();
  }

  slider.addEventListener("input", draw);
  $("step-down").addEventListener("click", () => {
    slider.value = Math.max(0, parseFloat(slider.value) - 0.05); draw();
  });
  $("step-up").addEventListener("click", () => {
    slider.value = Math.min(EPS_MAX, parseFloat(slider.value) + 0.05); draw();
  });

  function applyPreset(name) {
    currentPreset = name;
    document.querySelectorAll("#presets button").forEach((b) => {
      const active = b.dataset.preset === name;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    $("preset-description").textContent = DESCRIPTIONS[name];
    setPoints(PRESETS[name]());
  }
  $("presets").addEventListener("click", (event) => {
    const name = event.target.closest("button")?.dataset.preset;
    if (name) applyPreset(name);
  });
  $("reset").addEventListener("click", () => applyPreset(currentPreset));
  $("jitter").addEventListener("click", () => {
    setPoints(points.map(([x, y]) => [
      Math.max(-WORLD, Math.min(WORLD, x + (Math.random() - 0.5) * 0.12)),
      Math.max(-WORLD, Math.min(WORLD, y + (Math.random() - 0.5) * 0.12)),
    ]));
  });
  $("undo").addEventListener("click", () => { points.pop(); refresh(true); });
  $("clear").addEventListener("click", () => setPoints([]));

  for (const key of ["balls", "triangles", "grid"]) {
    $("toggle-" + key).addEventListener("click", (event) => {
      show[key] = !show[key];
      event.currentTarget.classList.toggle("active", show[key]);
      event.currentTarget.setAttribute("aria-pressed", String(show[key]));
      draw();
    });
  }

  const playButton = $("play");
  function setPlaying(next) {
    playing = next;
    playButton.setAttribute("aria-pressed", String(playing));
    $("play-label").textContent = playing ? "Pause" : "Play";
    $("play-icon").innerHTML = playing
      ? '<rect x="1" y="1.5" width="3.5" height="11" fill="currentColor"/><rect x="7.5" y="1.5" width="3.5" height="11" fill="currentColor"/>'
      : '<path d="M1 1.5v11l10-5.5z" fill="currentColor"/>';
    if (!playing && playFrame) cancelAnimationFrame(playFrame);
  }
  playButton.addEventListener("click", () => {
    if (playing) { setPlaying(false); return; }
    if (parseFloat(slider.value) >= EPS_MAX) slider.value = 0;
    setPlaying(true);
    let last = performance.now();
    const step = (now) => {
      if (!playing) return;
      const dt = Math.min(50, now - last); last = now;
      const speed = parseFloat($("speed").value);
      const rate = (reducedMotion ? 0.00035 : 0.00055) * speed; // eps per ms
      slider.value = Math.min(EPS_MAX, parseFloat(slider.value) + rate * dt);
      draw();
      if (parseFloat(slider.value) >= EPS_MAX) { setPlaying(false); return; }
      playFrame = requestAnimationFrame(step);
    };
    playFrame = requestAnimationFrame(step);
  });

  function summary() {
    const eps = parseFloat(slider.value);
    const b = bettiAt(points, eps);
    const top = longestLoop();
    return {
      preset: currentPreset,
      epsilon: Number(eps.toFixed(3)),
      points: points.map(([x, y]) => [Number(x.toFixed(4)), Number(y.toFixed(4))]),
      betti: { beta0: b.beta0, beta1: b.beta1 },
      simplices: { vertices: b.vertices, edges: b.edges, triangles: b.triangles },
      eulerCharacteristic: b.vertices - b.edges + b.triangles,
      longestLoop: top
        ? { birth: Number(top.birth.toFixed(4)),
            death: top.death === Infinity ? null : Number(top.death.toFixed(4)) }
        : null,
      persistencePairs: pairs.map((p) => ({
        dim: p.dim,
        birth: Number(p.birth.toFixed(4)),
        death: p.death === Infinity ? null : Number(p.death.toFixed(4)),
      })),
    };
  }
  $("download").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(summary(), null, 2)],
      { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "homologylab.json";
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    $("export-status").textContent = "Downloaded homologylab.json";
  });
  async function copyText(text, statusEl, doneMessage) {
    try {
      await navigator.clipboard.writeText(text);
      statusEl.textContent = doneMessage;
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text; document.body.appendChild(ta);
      ta.select(); document.execCommand("copy"); ta.remove();
      statusEl.textContent = doneMessage;
    }
  }
  $("copy").addEventListener("click", () => {
    const s = summary();
    const text =
      `HomologyLab — ${s.preset}, ε = ${s.epsilon.toFixed(3)}, ${s.points.length} points\n` +
      `β₀ = ${s.betti.beta0}, β₁ = ${s.betti.beta1}, χ = ${s.eulerCharacteristic}\n` +
      (s.longestLoop
        ? `Longest-lived loop: (${s.longestLoop.birth.toFixed(3)}, ` +
          `${s.longestLoop.death === null ? "∞" : s.longestLoop.death.toFixed(3)})`
        : "No significant loop.");
    copyText(text, $("export-status"), "Summary copied");
  });
  $("copy-code").addEventListener("click", (event) => {
    copyText($("quickstart").textContent.trim(), event.currentTarget, "Copied");
    setTimeout(() => { event.currentTarget.textContent = "Copy"; }, 1600);
  });

  canvas.addEventListener("pointerdown", (event) => {
    const [x, y] = toWorld(event);
    downPos = [x, y]; moved = false;
    dragIndex = points.findIndex(([px, py]) => Math.hypot(px - x, py - y) < 0.09);
    if (dragIndex >= 0) canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!downPos) return;
    const [x, y] = toWorld(event);
    if (Math.hypot(x - downPos[0], y - downPos[1]) > 0.02) moved = true;
    if (dragIndex >= 0) {
      points[dragIndex] = [
        Math.max(-WORLD, Math.min(WORLD, x)),
        Math.max(-WORLD, Math.min(WORLD, y)),
      ];
      refresh(true);
    }
  });
  function endPointer(event) {
    if (event.type === "pointerup" && dragIndex < 0 && !moved &&
        points.length < MAX_POINTS) {
      const [x, y] = toWorld(event);
      if (Math.abs(x) <= WORLD && Math.abs(y) <= WORLD) {
        points.push([x, y]);
        refresh(true);
      }
    }
    dragIndex = -1; downPos = null;
    draw();
  }
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);
  canvas.addEventListener("keydown", (event) => {
    if (event.key === "ArrowRight" || event.key === "ArrowUp") {
      slider.value = Math.min(EPS_MAX, parseFloat(slider.value) + 0.05);
      draw(); event.preventDefault();
    } else if (event.key === "ArrowLeft" || event.key === "ArrowDown") {
      slider.value = Math.max(0, parseFloat(slider.value) - 0.05);
      draw(); event.preventDefault();
    } else if ((event.key === "Backspace" || event.key === "Delete") && points.length) {
      points.pop(); refresh(true); event.preventDefault();
    }
  });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(draw, 80);
  });

  
  /* ------------------------- accounts (local demo) ------------------------ */
  const USERS_KEY = "homologylab.users.v1";
  const SESSION_KEY = "homologylab.session.v1";
  const AVATAR_COLORS = ["#0f766e", "#1d1d1f", "#248a3d", "#bf4800", "#8944ab", "#0f766e"];
  let authMode = "signin"; // signin | signup | forgot | reset
  let resetEmail = null, resetCode = null;
  let pendingSave = false;

  function toast(message, isError) {
    const el = document.createElement("div");
    el.className = "toast" + (isError ? " error" : "");
    el.textContent = message;
    $("toast-stack").appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }
  function loadUsers() {
    try { return JSON.parse(localStorage.getItem(USERS_KEY)) || []; }
    catch { return []; }
  }
  function saveUsers(users) { localStorage.setItem(USERS_KEY, JSON.stringify(users)); }
  function findUser(email) {
    return loadUsers().find((u) => u.email === email.trim().toLowerCase()) || null;
  }
  async function hashPassword(password, salt) {
    const text = salt + ":" + password;
    if (window.crypto?.subtle) {
      const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
      return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
    }
    let h = 5381;
    for (let i = 0; i < text.length; i++) h = ((h << 5) + h + text.charCodeAt(i)) >>> 0;
    return "fallback-" + h.toString(16);
  }
  function makeSalt() {
    return [...crypto.getRandomValues(new Uint8Array(8))]
      .map((b) => b.toString(16).padStart(2, "0")).join("");
  }
  function currentUser() {
    let session = null;
    try {
      session = JSON.parse(localStorage.getItem(SESSION_KEY)) ||
                JSON.parse(sessionStorage.getItem(SESSION_KEY));
    } catch { session = null; }
    if (!session || (session.expires && session.expires < Date.now())) return null;
    return loadUsers().find((u) => u.id === session.userId) || null;
  }
  function startSession(user, remember) {
    const session = { userId: user.id, expires: Date.now() + 30 * 24 * 3600 * 1000 };
    (remember ? localStorage : sessionStorage).setItem(SESSION_KEY, JSON.stringify(session));
    if (!remember) localStorage.removeItem(SESSION_KEY);
  }
  function endSession() {
    localStorage.removeItem(SESSION_KEY);
    sessionStorage.removeItem(SESSION_KEY);
  }
  function initials(name) {
    return name.trim().split(/\s+/).slice(0, 2).map((w) => w[0].toUpperCase()).join("") || "?";
  }

  function showView(view) {
    $("view-home").hidden = view !== "home";
    $("view-auth").hidden = view !== "auth";
    $("view-profile").hidden = view !== "profile";
    window.scrollTo({ top: 0, behavior: reducedMotion ? "auto" : "smooth" });
    if (view === "home") draw();
    if (view === "profile") renderProfile();
  }
  function goHome(anchor) {
    showView("home");
    if (anchor) {
      const el = document.querySelector(anchor);
      if (el) setTimeout(() => el.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth" }), 30);
    }
  }

  function renderAccountNav() {
    const user = currentUser();
    $("nav-signin").hidden = !!user;
    $("avatar-wrap").hidden = !user;
    if (user) {
      $("avatar-initials").textContent = initials(user.name);
      $("avatar-btn").style.background = user.avatarColor || AVATAR_COLORS[0];
      $("menu-name").textContent = user.name;
      $("menu-email").textContent = user.email;
    }
  }

  function setFieldError(id, inputId, message) {
    $(id).textContent = message || "";
    if (inputId) $(inputId).classList.toggle("invalid", !!message);
    return !message;
  }
  const validEmail = (v) => /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(v.trim());

  function setAuthMode(mode) {
    authMode = mode;
    const titles = { signin: "Sign in", signup: "Create your account",
                     forgot: "Reset your password", reset: "Choose a new password" };
    const submits = { signin: "Sign in", signup: "Create account",
                      forgot: "Send reset code", reset: "Reset password" };
    $("auth-title").textContent = titles[mode];
    $("auth-submit").textContent = submits[mode];
    $("field-name").hidden = mode !== "signup";
    $("field-password").hidden = mode === "forgot" || mode === "reset";
    $("field-code").hidden = mode !== "reset";
    $("field-new-password").hidden = mode !== "reset";
    $("auth-options").hidden = mode !== "signin";
    $("auth-email").disabled = mode === "reset";
    $("auth-error").textContent = "";
    ["err-name", "err-email", "err-password", "err-code", "err-new-password"]
      .forEach((id) => { $(id).textContent = ""; });
    $("auth-switch").innerHTML =
      mode === "signin"
        ? 'New to HomologyLab? <button type="button" class="link-btn" id="switch-signup">Create an account</button>'
        : mode === "signup"
          ? 'Already have an account? <button type="button" class="link-btn" id="switch-signin">Sign in</button>'
          : '<button type="button" class="link-btn" id="switch-signin">Back to sign in</button>';
    const sw = $("switch-signup") || $("switch-signin");
    if (sw) sw.addEventListener("click", () =>
      setAuthMode(mode === "signin" ? "signup" : "signin"));
  }
  function openAuth(mode) { setAuthMode(mode || "signin"); showView("auth"); }

  $("nav-signin").addEventListener("click", () => openAuth("signin"));
  $("auth-back").addEventListener("click", () => goHome("#playground"));
  $("forgot-link").addEventListener("click", () => setAuthMode("forgot"));
  for (const [btn, input] of [["toggle-password", "auth-password"],
                              ["toggle-new-password", "auth-new-password"]]) {
    $(btn).addEventListener("click", () => {
      const el = $(input);
      const showIt = el.type === "password";
      el.type = showIt ? "text" : "password";
      $(btn).textContent = showIt ? "Hide" : "Show";
      $(btn).setAttribute("aria-pressed", String(showIt));
    });
  }

  $("auth-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const name = $("auth-name").value.trim();
    const email = $("auth-email").value.trim().toLowerCase();
    const password = $("auth-password").value;
    $("auth-error").textContent = "";

    if (authMode === "forgot") {
      if (!setFieldError("err-email", "auth-email",
          validEmail(email) ? "" : "Enter a valid email address.")) return;
      if (!findUser(email)) {
        $("auth-error").textContent = "No account uses that email in this browser.";
        return;
      }
      resetEmail = email;
      resetCode = String(Math.floor(100000 + Math.random() * 900000));
      setAuthMode("reset");
      $("auth-email").value = email;
      $("code-hint").textContent =
        `Demo reset code (normally emailed): ${resetCode}`;
      toast("Reset code generated — see the hint under the code field.");
      return;
    }
    if (authMode === "reset") {
      const code = $("auth-code").value.trim();
      const next = $("auth-new-password").value;
      let ok = setFieldError("err-code", "auth-code",
        code === resetCode ? "" : "That code does not match.");
      ok = setFieldError("err-new-password", "auth-new-password",
        next.length >= 8 ? "" : "Use at least 8 characters.") && ok;
      if (!ok) return;
      const users = loadUsers();
      const user = users.find((u) => u.email === resetEmail);
      user.salt = makeSalt();
      user.passHash = await hashPassword(next, user.salt);
      saveUsers(users);
      resetCode = null; resetEmail = null;
      setAuthMode("signin");
      $("auth-email").value = user.email;
      toast("Password updated. Sign in with your new password.");
      return;
    }

    let ok = setFieldError("err-email", "auth-email",
      validEmail(email) ? "" : "Enter a valid email address.");
    ok = setFieldError("err-password", "auth-password",
      password.length >= 8 ? "" : "Use at least 8 characters.") && ok;
    if (authMode === "signup") {
      ok = setFieldError("err-name", "auth-name",
        name.length >= 2 ? "" : "Enter your name.") && ok;
    }
    if (!ok) return;

    if (authMode === "signup") {
      if (findUser(email)) {
        $("auth-error").textContent =
          "An account with that email already exists. Sign in instead.";
        return;
      }
      const salt = makeSalt();
      const user = {
        id: "u" + Date.now().toString(36) + Math.random().toString(36).slice(2, 8),
        name, email, salt,
        passHash: await hashPassword(password, salt),
        avatarColor: AVATAR_COLORS[0],
        createdAt: new Date().toISOString(),
        experiments: [],
        prefs: { preset: "circle", balls: true, triangles: true, grid: true },
      };
      const users = loadUsers(); users.push(user); saveUsers(users);
      startSession(user, $("remember").checked);
      renderAccountNav(); applyPrefs(user);
      toast(`Welcome, ${user.name.split(" ")[0]}. Your account is ready.`);
      afterAuth();
      return;
    }
    // sign in
    const user = findUser(email);
    if (!user || (await hashPassword(password, user.salt)) !== user.passHash) {
      $("auth-error").textContent = "Email or password is incorrect.";
      return;
    }
    startSession(user, $("remember").checked);
    renderAccountNav(); applyPrefs(user);
    toast(`Welcome back, ${user.name.split(" ")[0]}.`);
    afterAuth();
  });

  function afterAuth() {
    if (pendingSave) { pendingSave = false; saveExperiment(); goHome("#playground"); }
    else showView("profile");
  }

  function applyPrefs(user) {
    if (!user?.prefs) return;
    for (const key of ["balls", "triangles", "grid"]) {
      show[key] = user.prefs[key] !== false;
      const btn = $("toggle-" + key);
      btn.classList.toggle("active", show[key]);
      btn.setAttribute("aria-pressed", String(show[key]));
    }
    if (user.prefs.preset && PRESETS[user.prefs.preset]) applyPreset(user.prefs.preset);
    else draw();
  }

  /* avatar menu */
  $("avatar-btn").addEventListener("click", () => {
    const menu = $("avatar-menu");
    const open = menu.hidden;
    menu.hidden = !open;
    $("avatar-btn").setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("click", (event) => {
    if (!$("avatar-wrap").contains(event.target)) {
      $("avatar-menu").hidden = true;
      $("avatar-btn").setAttribute("aria-expanded", "false");
    }
  });
  $("avatar-menu").addEventListener("click", (event) => {
    const action = event.target.closest("button")?.dataset.menu;
    if (!action) return;
    $("avatar-menu").hidden = true;
    if (action === "signout") signOut();
    else {
      showView("profile");
      const target = { profile: null, experiments: "profile-experiments",
                       settings: "profile-settings" }[action];
      if (target) setTimeout(() =>
        $(target).scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth" }), 30);
    }
  });
  function signOut() {
    endSession(); renderAccountNav(); goHome("#top");
    toast("You have been signed out.");
  }
  $("profile-signout").addEventListener("click", signOut);
  $("profile-playground").addEventListener("click", () => goHome("#playground"));

  /* nav/footer anchors work from any view */
  document.querySelectorAll('a[href^="#"]').forEach((a) => {
    a.addEventListener("click", (event) => {
      const hash = a.getAttribute("href");
      if (hash.length > 1 && document.querySelector(hash)) {
        event.preventDefault();
        goHome(hash);
      }
    });
  });

  /* experiments */
  function saveExperiment() {
    const user = currentUser();
    if (!user) { pendingSave = true; openAuth("signin"); toast("Sign in to save this experiment."); return; }
    const s = summary();
    const users = loadUsers();
    const record = users.find((u) => u.id === user.id);
    const label = currentPreset.replace(/^\w/, (c) => c.toUpperCase());
    record.experiments.unshift({
      id: "e" + Date.now().toString(36),
      name: `${label} · ε ${s.epsilon.toFixed(2)} · β [${s.betti.beta0}, ${s.betti.beta1}]`,
      savedAt: new Date().toISOString(),
      ...s,
    });
    saveUsers(users);
    toast("Experiment saved to your profile.");
  }
  $("save-experiment").addEventListener("click", saveExperiment);

  function renderExperiments(user) {
    const list = $("experiment-list");
    list.innerHTML = "";
    $("experiments-empty").hidden = user.experiments.length > 0;
    for (const exp of user.experiments) {
      const card = document.createElement("div");
      card.className = "experiment";
      const title = document.createElement("h4"); title.textContent = exp.name;
      const meta = document.createElement("p");
      meta.textContent =
        `${exp.points.length} points · ε ${exp.epsilon.toFixed(3)} · ` +
        `β₀ ${exp.betti.beta0}, β₁ ${exp.betti.beta1}, χ ${exp.eulerCharacteristic} · ` +
        new Date(exp.savedAt).toLocaleString();
      const actions = document.createElement("div");
      actions.className = "experiment-actions";
      const load = document.createElement("button");
      load.type = "button"; load.className = "btn-quiet btn-small"; load.textContent = "Load";
      load.addEventListener("click", () => {
        if (exp.preset && PRESETS[exp.preset]) {
          currentPreset = exp.preset;
          document.querySelectorAll("#presets button").forEach((b) => {
            const active = b.dataset.preset === exp.preset;
            b.classList.toggle("active", active);
            b.setAttribute("aria-pressed", String(active));
          });
          $("preset-description").textContent = DESCRIPTIONS[exp.preset];
        }
        slider.value = exp.epsilon;
        setPoints(exp.points.map(([x, y]) => [x, y]));
        goHome("#playground");
        toast("Experiment loaded in the playground.");
      });
      const rename = document.createElement("button");
      rename.type = "button"; rename.className = "btn-quiet btn-small"; rename.textContent = "Rename";
      rename.addEventListener("click", () => {
        const next = window.prompt("Experiment name", exp.name);
        if (!next?.trim()) return;
        const users = loadUsers();
        users.find((u) => u.id === user.id)
          .experiments.find((e) => e.id === exp.id).name = next.trim();
        saveUsers(users); renderProfile();
        toast("Experiment renamed.");
      });
      const del = document.createElement("button");
      del.type = "button"; del.className = "btn-quiet btn-small"; del.textContent = "Delete";
      del.addEventListener("click", () => {
        const users = loadUsers();
        const record = users.find((u) => u.id === user.id);
        record.experiments = record.experiments.filter((e) => e.id !== exp.id);
        saveUsers(users); renderProfile();
        toast("Experiment deleted.");
      });
      actions.append(load, rename, del);
      card.append(title, meta, actions);
      list.appendChild(card);
    }
  }

  let selectedColor = AVATAR_COLORS[0];
  function renderSwatches(user) {
    selectedColor = user.avatarColor || AVATAR_COLORS[0];
    const wrap = $("avatar-swatches");
    wrap.innerHTML = "";
    for (const color of AVATAR_COLORS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "swatch-btn" + (color === selectedColor ? " selected" : "");
      btn.style.background = color;
      btn.setAttribute("role", "radio");
      btn.setAttribute("aria-checked", String(color === selectedColor));
      btn.setAttribute("aria-label", "Avatar colour " + color);
      btn.addEventListener("click", () => {
        selectedColor = color;
        wrap.querySelectorAll(".swatch-btn").forEach((b) => {
          const sel = b === btn;
          b.classList.toggle("selected", sel);
          b.setAttribute("aria-checked", String(sel));
        });
        $("profile-avatar").style.background = color;
      });
      wrap.appendChild(btn);
    }
  }

  function renderProfile() {
    const user = currentUser();
    if (!user) { openAuth("signin"); return; }
    $("profile-name").textContent = user.name;
    $("profile-email").textContent = user.email;
    $("profile-meta").textContent =
      `Member since ${new Date(user.createdAt).toLocaleDateString()} · ` +
      `${user.experiments.length} saved experiment${user.experiments.length === 1 ? "" : "s"}`;
    $("profile-initials").textContent = initials(user.name);
    $("profile-avatar").style.background = user.avatarColor || AVATAR_COLORS[0];
    $("edit-name").value = user.name;
    $("edit-email").value = user.email;
    renderSwatches(user);
    $("pref-preset").value = user.prefs?.preset || "circle";
    $("pref-balls").checked = user.prefs?.balls !== false;
    $("pref-triangles").checked = user.prefs?.triangles !== false;
    $("pref-grid").checked = user.prefs?.grid !== false;
    renderExperiments(user);
  }

  $("profile-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const user = currentUser(); if (!user) return;
    const name = $("edit-name").value.trim();
    const email = $("edit-email").value.trim().toLowerCase();
    let ok = setFieldError("err-edit-name", "edit-name",
      name.length >= 2 ? "" : "Enter your name.");
    ok = setFieldError("err-edit-email", "edit-email",
      validEmail(email) ? "" : "Enter a valid email address.") && ok;
    if (!ok) return;
    const users = loadUsers();
    if (users.some((u) => u.id !== user.id && u.email === email)) {
      setFieldError("err-edit-email", "edit-email", "Another account uses that email.");
      return;
    }
    const record = users.find((u) => u.id === user.id);
    record.name = name; record.email = email; record.avatarColor = selectedColor;
    saveUsers(users);
    renderAccountNav(); renderProfile();
    toast("Profile updated.");
  });

  $("save-prefs").addEventListener("click", () => {
    const user = currentUser(); if (!user) return;
    const users = loadUsers();
    const record = users.find((u) => u.id === user.id);
    record.prefs = {
      preset: $("pref-preset").value,
      balls: $("pref-balls").checked,
      triangles: $("pref-triangles").checked,
      grid: $("pref-grid").checked,
    };
    saveUsers(users);
    applyPrefs(record);
    toast("Preferences saved.");
  });

  $("password-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const user = currentUser(); if (!user) return;
    const current = $("current-password").value;
    const next = $("next-password").value;
    let ok = setFieldError("err-current-password", "current-password",
      (await hashPassword(current, user.salt)) === user.passHash
        ? "" : "Current password is incorrect.");
    ok = setFieldError("err-next-password", "next-password",
      next.length >= 8 ? "" : "Use at least 8 characters.") && ok;
    if (!ok) return;
    const users = loadUsers();
    const record = users.find((u) => u.id === user.id);
    record.salt = makeSalt();
    record.passHash = await hashPassword(next, record.salt);
    saveUsers(users);
    $("current-password").value = ""; $("next-password").value = "";
    toast("Password updated.");
  });

  $("delete-account").addEventListener("click", () => {
    const user = currentUser(); if (!user) return;
    if (!window.confirm(
      "Delete your account and all saved experiments from this browser? This cannot be undone."))
      return;
    saveUsers(loadUsers().filter((u) => u.id !== user.id));
    endSession(); renderAccountNav(); goHome("#top");
    toast("Account deleted.");
  });

  renderAccountNav();
  const restored = currentUser();
  if (restored) applyPrefs(restored);

  draw();
}
