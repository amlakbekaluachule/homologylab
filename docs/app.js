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
  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const barcode = document.getElementById("barcode");
  const diagram = document.getElementById("diagram");
  const slider = document.getElementById("epsilon");
  const epsOut = document.getElementById("epsilon-value");

  let points = PRESETS.circle();
  let pairs = persistence(points);
  let playing = false;
  let dragIndex = -1;
  let downPos = null;
  let moved = false;

  const WORLD = 1.55; // world half-extent mapped to canvas
  function toCanvas([x, y]) {
    const scale = Math.min(canvas.width, canvas.height) / (2 * WORLD);
    return [canvas.width / 2 + x * scale, canvas.height / 2 - y * scale];
  }
  function toWorld(px, py) {
    const rect = canvas.getBoundingClientRect();
    const cx = (px - rect.left) * (canvas.width / rect.width);
    const cy = (py - rect.top) * (canvas.height / rect.height);
    const scale = Math.min(canvas.width, canvas.height) / (2 * WORLD);
    return [(cx - canvas.width / 2) / scale, (canvas.height / 2 - cy) / scale];
  }

  function draw() {
    const eps = parseFloat(slider.value);
    epsOut.textContent = eps.toFixed(3);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const d = distances(points);
    // epsilon balls
    const scale = Math.min(canvas.width, canvas.height) / (2 * WORLD);
    ctx.fillStyle = "rgba(45,212,191,0.07)";
    for (const p of points) {
      const [x, y] = toCanvas(p);
      ctx.beginPath();
      ctx.arc(x, y, (eps / 2) * scale, 0, 2 * Math.PI);
      ctx.fill();
    }
    // triangles
    ctx.fillStyle = "rgba(167,139,250,0.20)";
    for (let i = 0; i < points.length; i++)
      for (let j = i + 1; j < points.length; j++)
        for (let k = j + 1; k < points.length; k++)
          if (Math.max(d[i][j], d[i][k], d[j][k]) <= eps) {
            ctx.beginPath();
            [points[i], points[j], points[k]].forEach((p, m) => {
              const [x, y] = toCanvas(p);
              m === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
            });
            ctx.closePath(); ctx.fill();
          }
    // edges
    ctx.strokeStyle = "rgba(45,212,191,0.55)";
    ctx.lineWidth = 1.4;
    for (let i = 0; i < points.length; i++)
      for (let j = i + 1; j < points.length; j++)
        if (d[i][j] <= eps) {
          const [x1, y1] = toCanvas(points[i]);
          const [x2, y2] = toCanvas(points[j]);
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        }
    // points
    points.forEach((p, i) => {
      const [x, y] = toCanvas(p);
      ctx.beginPath();
      ctx.arc(x, y, i === dragIndex ? 8 : 6, 0, 2 * Math.PI);
      ctx.fillStyle = i === dragIndex ? "#fbbf24" : "#e5eaf6";
      ctx.fill();
      ctx.strokeStyle = "#0a0e1a"; ctx.lineWidth = 2; ctx.stroke();
    });
    updateStats(eps);
  }

  function updateStats(eps) {
    const b = bettiAt(points, eps);
    document.getElementById("beta0").textContent = b.beta0;
    document.getElementById("beta1").textContent = b.beta1;
    document.getElementById("chi").textContent =
      b.vertices - b.edges + b.triangles;
    document.getElementById("counts").textContent =
      `${b.vertices} vertices · ${b.edges} edges · ${b.triangles} triangles at ε = ${eps.toFixed(3)}`;
    const loops = pairs.filter((p) => p.dim === 1)
      .sort((a, c) => (c.death - c.birth) - (a.death - a.birth));
    const readout = document.getElementById("readout");
    if (loops.length && loops[0].death - loops[0].birth > 0.05) {
      const top = loops[0];
      readout.innerHTML =
        `Longest-lived loop: born at <strong>${top.birth.toFixed(3)}</strong>, ` +
        (top.death === Infinity
          ? "never dies in range."
          : `dies at <strong>${top.death.toFixed(3)}</strong> ` +
            `(persistence ${(top.death - top.birth).toFixed(3)}).`);
    } else {
      readout.textContent = "No significant loop in this point cloud yet — " +
        "try the circle preset, or arrange points in a ring.";
    }
    drawBarcode(eps);
    drawDiagram(eps);
  }

  function axis(c, w, h, pad) {
    c.strokeStyle = "#33415e"; c.lineWidth = 1;
    c.beginPath();
    c.moveTo(pad, h - pad); c.lineTo(w - 10, h - pad);
    c.moveTo(pad, h - pad); c.lineTo(pad, 10);
    c.stroke();
    c.fillStyle = "#93a4c4"; c.font = "11px system-ui";
    for (const v of [0, 0.5, 1, 1.5, 2, 2.4]) {
      const x = pad + (v / EPS_MAX) * (w - pad - 14);
      c.fillText(v.toFixed(1), x - 8, h - pad + 16);
    }
  }

  function drawBarcode(eps) {
    const c = barcode.getContext("2d");
    const { width: w, height: h } = barcode;
    c.clearRect(0, 0, w, h);
    const pad = 34;
    axis(c, w, h, pad);
    const shown = [...pairs]
      .sort((a, b) => (b.death - b.birth) - (a.death - a.birth))
      .slice(0, 26)
      .sort((a, b) => a.dim - b.dim || a.birth - b.birth);
    const rowH = Math.min(11, (h - pad - 16) / Math.max(shown.length, 1));
    shown.forEach((p, i) => {
      const y = 14 + i * rowH;
      const x1 = pad + (p.birth / EPS_MAX) * (w - pad - 14);
      const x2 = pad + (Math.min(p.death, EPS_MAX) / EPS_MAX) * (w - pad - 14);
      c.strokeStyle = p.dim === 0 ? "#2dd4bf" : "#a78bfa";
      c.lineWidth = Math.max(2, rowH - 3);
      c.beginPath(); c.moveTo(x1, y); c.lineTo(Math.max(x2, x1 + 2), y); c.stroke();
      if (p.death === Infinity) {
        c.fillStyle = c.strokeStyle;
        c.beginPath();
        c.moveTo(w - 12, y); c.lineTo(w - 20, y - 4); c.lineTo(w - 20, y + 4);
        c.closePath(); c.fill();
      }
    });
    // current epsilon marker
    const x = pad + (eps / EPS_MAX) * (w - pad - 14);
    c.strokeStyle = "#fbbf24"; c.lineWidth = 1.5;
    c.setLineDash([4, 4]);
    c.beginPath(); c.moveTo(x, 8); c.lineTo(x, h - pad); c.stroke();
    c.setLineDash([]);
  }

  function drawDiagram(eps) {
    const c = diagram.getContext("2d");
    const { width: w, height: h } = diagram;
    c.clearRect(0, 0, w, h);
    const pad = 34;
    axis(c, w, h, pad);
    const X = (v) => pad + (v / EPS_MAX) * (w - pad - 14);
    const Y = (v) => h - pad - (v / EPS_MAX) * (h - pad - 16);
    c.strokeStyle = "#33415e";
    c.beginPath(); c.moveTo(X(0), Y(0)); c.lineTo(X(EPS_MAX), Y(EPS_MAX)); c.stroke();
    for (const p of pairs) {
      const death = Math.min(p.death, EPS_MAX);
      c.beginPath();
      c.arc(X(p.birth), Y(death), p.dim === 1 ? 4.5 : 3.5, 0, 2 * Math.PI);
      c.fillStyle = p.dim === 0 ? "rgba(45,212,191,.8)" : "#a78bfa";
      c.fill();
      if (p.death === Infinity) {
        c.strokeStyle = c.fillStyle;
        c.beginPath(); c.moveTo(X(p.birth), Y(EPS_MAX));
        c.lineTo(X(p.birth), Y(EPS_MAX) - 8); c.stroke();
      }
    }
    c.fillStyle = "#93a4c4"; c.font = "11px system-ui";
    c.fillText("birth →", w - 62, h - 8);
    c.save();
    c.translate(12, h / 2); c.rotate(-Math.PI / 2);
    c.fillText("death →", -24, 0);
    c.restore();
    void eps;
  }

  let recomputeTimer = null;
  function refresh(recomputePairs) {
    if (recomputePairs) {
      clearTimeout(recomputeTimer);
      recomputeTimer = setTimeout(() => { pairs = persistence(points); draw(); }, 60);
    }
    draw();
  }

  slider.addEventListener("input", () => draw());

  document.getElementById("presets").addEventListener("click", (event) => {
    const name = event.target.dataset.preset;
    if (!name) return;
    document.querySelectorAll("#presets button")
      .forEach((b) => b.classList.toggle("active", b.dataset.preset === name));
    points = PRESETS[name]();
    pairs = persistence(points);
    draw();
  });
  document.getElementById("jitter").addEventListener("click", () => {
    points = points.map(([x, y]) => [
      x + (Math.random() - 0.5) * 0.12, y + (Math.random() - 0.5) * 0.12]);
    refresh(true);
  });
  document.getElementById("undo").addEventListener("click", () => {
    points.pop(); refresh(true);
  });
  document.getElementById("clear").addEventListener("click", () => {
    points = []; refresh(true);
  });

  const playButton = document.getElementById("play");
  playButton.addEventListener("click", () => {
    playing = !playing;
    playButton.textContent = playing ? "⏸" : "▶";
    if (playing && parseFloat(slider.value) >= EPS_MAX) slider.value = 0;
    const step = () => {
      if (!playing) return;
      slider.value = Math.min(EPS_MAX, parseFloat(slider.value) + 0.008);
      draw();
      if (parseFloat(slider.value) >= EPS_MAX) {
        playing = false; playButton.textContent = "▶"; return;
      }
      requestAnimationFrame(step);
    };
    if (playing) requestAnimationFrame(step);
  });

  canvas.addEventListener("pointerdown", (event) => {
    const [x, y] = toWorld(event.clientX, event.clientY);
    downPos = [x, y]; moved = false;
    dragIndex = points.findIndex(([px, py]) => Math.hypot(px - x, py - y) < 0.09);
    if (dragIndex >= 0) canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!downPos) return;
    const [x, y] = toWorld(event.clientX, event.clientY);
    if (Math.hypot(x - downPos[0], y - downPos[1]) > 0.02) moved = true;
    if (dragIndex >= 0) {
      points[dragIndex] = [
        Math.max(-WORLD, Math.min(WORLD, x)),
        Math.max(-WORLD, Math.min(WORLD, y)),
      ];
      refresh(true);
    }
  });
  canvas.addEventListener("pointerup", (event) => {
    if (dragIndex < 0 && !moved && points.length < MAX_POINTS) {
      points.push(toWorld(event.clientX, event.clientY));
      refresh(true);
    }
    dragIndex = -1; downPos = null;
    draw();
  });

  draw();
}
