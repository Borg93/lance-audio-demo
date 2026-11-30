"use strict";
// Map view: every transcribed chunk as a point (WebGL), thumbnails when zoomed in, lasso / cluster selection.

const maps = {};
let mapName = "img", colorMode = "cluster";
let cam = { cx: 0.5, cy: 0.5, zoom: 1 };
let embAsked = false, lastMove = 0, idleTimer = 0;
const tileThumbs = new Map();  // point index → { img, ready }; small LRU of single thumbnails for the map tiles
function tileThumb(i, mayLoad) {
  let t = tileThumbs.get(i);
  if (t) { tileThumbs.delete(i); tileThumbs.set(i, t); return t; }
  if (!mayLoad) return null;
  const { per_sheet } = meta.thumb, k = Math.floor(i / per_sheet), j = i % per_sheet;
  t = { img: new Image(), ready: false };
  t.img.onload = () => { t.ready = true; schedule(); };
  t.img.src = meta.thumbs ? V(`thumbs/${k}/${j}.jpg`) : "";
  tileThumbs.set(i, t);
  if (tileThumbs.size > 4000) tileThumbs.delete(tileThumbs.keys().next().value);
  return t;
}
let sel = new Uint8Array(0), selList = [], selSource = "", sampleOrder = [];
let candList = new Uint32Array(0);  // "find similar" candidates above the threshold, drawn cyan
let hover = -1, lasso = null, lassoMode = false, drawnThumbs = [];
const sheets = new Map();
const selectionListeners = [];

function initMaps() {
  for (const m of ["img", "cap", "txt"]) {
    const [x0, y0, x1, y1] = meta.maps[m], xr = x1 - x0, yr = y1 - y0, span = Math.max(xr, yr);
    const sx = xr / span, sy = yr / span, ox = (1 - sx) / 2, oy = (1 - sy) / 2;  // keep the projection's aspect
    const qx = P[m + "_x"], qy = P[m + "_y"], pos = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) {
      const bad = qx[i] === 65535;
      pos[2 * i] = bad ? NaN : ox + (qx[i] / 65534) * sx;
      pos[2 * i + 1] = bad ? NaN : oy + (qy[i] / 65534) * sy;
    }
    maps[m] = { pos, c: P[m + "_c"], grid: null, clusters: null };
  }
  sel = new Uint8Array(n);
}

// ── spatial grid per map (hover, lasso, viewport) ────────────────────────────
function grid() {
  const m = maps[mapName];
  if (m.grid) return m.grid;
  const G = 256, start = new Int32Array(G * G + 1), cell = new Int32Array(n), items = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const x = m.pos[2 * i], y = m.pos[2 * i + 1];
    if (Number.isNaN(x)) { cell[i] = -1; continue; }
    const c = Math.min(G - 1, Math.max(0, (y * G) | 0)) * G + Math.min(G - 1, Math.max(0, (x * G) | 0));
    cell[i] = c; start[c + 1]++;
  }
  for (let c = 0; c < G * G; c++) start[c + 1] += start[c];
  const fill = start.slice(0, G * G);
  for (let i = 0; i < n; i++) if (cell[i] >= 0) items[fill[cell[i]]++] = i;
  return (m.grid = { G, start, items });
}
function forEachInRect(x0, y0, x1, y1, fn) {
  const { G, start, items } = grid();
  const cx0 = Math.max(0, Math.floor(x0 * G)), cx1 = Math.min(G - 1, Math.floor(x1 * G));
  const cy0 = Math.max(0, Math.floor(y0 * G)), cy1 = Math.min(G - 1, Math.floor(y1 * G));
  for (let cy = cy0; cy <= cy1; cy++) for (let cx = cx0; cx <= cx1; cx++) {
    const c = cy * G + cx;
    for (let k = start[c]; k < start[c + 1]; k++) fn(items[k]);
  }
}

// ── view transform ───────────────────────────────────────────────────────────
const wrap = $("mapWrap"), glc = $("gl"), ovc = $("ov"), ov = ovc.getContext("2d");
let W = 1, H = 1, dpr = 1;
const unit = () => cam.zoom * Math.min(W, H) * 0.92;  // CSS px per normalized unit
const toScreen = (x, y) => [(x - cam.cx) * unit() + W / 2, (y - cam.cy) * unit() + H / 2];
const toWorld = (sx, sy) => [(sx - W / 2) / unit() + cam.cx, (sy - H / 2) / unit() + cam.cy];
function viewportWorld() { const [x0, y0] = toWorld(0, 0), [x1, y1] = toWorld(W, H); return [x0, y0, x1, y1]; }
function resize() {
  if (!wrap.clientWidth || !wrap.clientHeight) return;  // hidden view
  dpr = window.devicePixelRatio || 1; W = wrap.clientWidth; H = wrap.clientHeight;
  for (const c of [glc, ovc]) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  schedule();
}

// ── WebGL points ─────────────────────────────────────────────────────────────
const gl = glc.getContext("webgl2", { antialias: false, alpha: false });
let prog, posBuf, colBuf, selBuf, candBuf, selN = 0, candN = 0;
function initGL() {
  const vs = `#version 300 es
  in vec2 a_pos; in vec4 a_col; uniform vec4 u_view; uniform float u_size; uniform vec4 u_override; out vec4 v_col;
  void main(){ vec2 p=(a_pos-u_view.zw)*u_view.xy; gl_Position=vec4(p,0.,1.); gl_PointSize=u_size; v_col= u_override.a>0. ? u_override : a_col; }`;
  const fs = `#version 300 es
  precision mediump float; in vec4 v_col; out vec4 o;
  void main(){ vec2 d=gl_PointCoord-.5; if(dot(d,d)>.25) discard; o=vec4(v_col.rgb*v_col.a, v_col.a); }`;
  const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x);
    if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); return x; };
  prog = gl.createProgram(); gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(prog);
  posBuf = gl.createBuffer(); colBuf = gl.createBuffer(); selBuf = gl.createBuffer(); candBuf = gl.createBuffer();
  gl.useProgram(prog);
  const ap = gl.getAttribLocation(prog, "a_pos"), ac = gl.getAttribLocation(prog, "a_col");
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf); gl.enableVertexAttribArray(ap); gl.vertexAttribPointer(ap, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, colBuf); gl.enableVertexAttribArray(ac); gl.vertexAttribPointer(ac, 4, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
}
function uploadPositions() {
  const src = maps[mapName].pos, buf = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) buf[i] = Number.isNaN(src[i]) ? 1e6 : src[i];  // unmapped points far off-screen
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf); gl.bufferData(gl.ARRAY_BUFFER, buf, gl.STATIC_DRAW);
}
function uploadIndex(buffer, list) {
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, list, gl.DYNAMIC_DRAW);
}
function uploadSelection() { uploadIndex(selBuf, new Uint32Array(selList)); selN = selList.length; }
function setCandidates(list) { candList = list; uploadIndex(candBuf, list); candN = list.length; schedule(); }
function hsl(h, s, l) {
  const a = s * Math.min(l, 1 - l), f = (k) => { const t = (k + h / 30) % 12; return l - a * Math.max(-1, Math.min(t - 3, 9 - t, 1)); };
  return [Math.round(f(0) * 255), Math.round(f(8) * 255), Math.round(f(4) * 255)];
}
function ramp(v) {  // 0 → blue, .5 → yellow, 1 → red
  const t = Math.max(0, Math.min(1, v));
  return t < .5 ? [Math.round(60 + 380 * t), Math.round(120 + 220 * t), Math.round(220 - 300 * t)] : [250, Math.round(230 - 300 * (t - .5)), 70];
}
function recolor() {
  const colors = new Uint8Array(4 * n), m = maps[mapName];
  const set = (i, r, g, b, a) => { colors[4 * i] = r; colors[4 * i + 1] = g; colors[4 * i + 2] = b; colors[4 * i + 3] = a; };
  for (let i = 0; i < n; i++) {
    if (colorMode === "cluster") {
      const c = m.c[i];
      if (c < 0) set(i, 95, 99, 110, 90); else { const [r, g, b] = hsl((c * 137.508) % 360, .62, .58); set(i, r, g, b, 200); }
    } else if (colorMode === "label") { const [r, g, b, a] = LABEL_COL[labelOf[i]]; set(i, r, g, b, a); }
    else if (colorMode.startsWith("flag:")) { has(i, colorMode.slice(5)) ? set(i, 245, 96, 64, 255) : set(i, 85, 90, 102, 60); }
    else if (colorMode.startsWith("m:")) {
      const k = MEASURED.indexOf(colorMode.slice(2)), v = S[i * 5 + k];
      if (v === 255) set(i, 70, 74, 84, 45); else { const [r, g, b] = ramp(v / SHARE_MAX); set(i, r, g, b, 220); }
    } else if (colorMode === "ascore") {
      const v = P.ascore[i]; if (v === 255) set(i, 70, 74, 84, 45); else { const [r, g, b] = ramp(1 - v / 254); set(i, r, g, b, 210); }
    }
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, colBuf); gl.bufferData(gl.ARRAY_BUFFER, colors, gl.DYNAMIC_DRAW);
  legend(); schedule();
}

// ── render ───────────────────────────────────────────────────────────────────
let pending = false;
function schedule() { if (!pending) { pending = true; requestAnimationFrame(render); } }
function render() {
  pending = false;
  if (currentView !== "map") return;
  gl.viewport(0, 0, glc.width, glc.height); gl.clearColor(0.06, 0.067, 0.078, 1); gl.clear(gl.COLOR_BUFFER_BIT);
  const u = unit(), sx = (u * 2) / W, sy = -(u * 2) / H;
  gl.useProgram(prog);
  gl.uniform4f(gl.getUniformLocation(prog, "u_view"), sx, sy, cam.cx, cam.cy);
  const size = Math.max(2, Math.min(10, 1.2 + Math.sqrt(cam.zoom) * 1.3)) * dpr;
  const draw = (count, buffer, extra, rgb) => {
    gl.uniform1f(gl.getUniformLocation(prog, "u_size"), size + extra * dpr);
    gl.uniform4f(gl.getUniformLocation(prog, "u_override"), ...rgb, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer); gl.drawElements(gl.POINTS, count, gl.UNSIGNED_INT, 0);
  };
  gl.uniform1f(gl.getUniformLocation(prog, "u_size"), size);
  gl.uniform4f(gl.getUniformLocation(prog, "u_override"), 0, 0, 0, 0);
  gl.drawArrays(gl.POINTS, 0, n);
  if (candN) draw(candN, candBuf, 1.5, [0.25, 0.85, 0.95]);  // "find similar" candidates
  if (selN) draw(selN, selBuf, 2, [1, 0.88, 0.3]);            // selection on top
  drawOverlay();
}
function sheet(k) {
  let s = sheets.get(k);
  if (s) { sheets.delete(k); sheets.set(k, s); return s; }  // LRU touch
  s = { img: new Image(), ready: false }; s.img.onload = () => { s.ready = true; schedule(); }; s.img.src = V("sheets/" + k + ".jpg");
  sheets.set(k, s);
  if (sheets.size > 90) sheets.delete(sheets.keys().next().value);
  return s;
}
function drawOverlay() {
  ov.setTransform(dpr, 0, 0, dpr, 0, 0); ov.clearRect(0, 0, W, H); drawnThumbs = [];
  if ($("thumbsChk").checked && mapName !== "img") {
    $("hint").textContent = "Thumbnails on the map are shown on the Frames map (the sheets follow its layout). Hover still previews.";
  } else if ($("thumbsChk").checked) {
    const [x0, y0, x1, y1] = viewportWorld(), vis = [];
    forEachInRect(x0, y0, x1, y1, (i) => vis.push(i));
    if (vis.length && vis.length <= 30000) {  // sheets follow this map's Z-order, so a view needs only a few
      // Decluttered: the view is cut into tiles and each tile shows ONE frame, snapped to the tile so pictures
      // never overlap. Neighbouring tiles whose frames look the same (same slide, same shot) merge into the
      // first one, which carries the count. Dots stay visible underneath wherever no picture is drawn.
      const T = Math.max(72, Math.min(132, Math.sqrt((W * H) / vis.length) * 1.7)), th = T * 0.8, pos = maps[mapName].pos;
      const ox = ((W / 2 - cam.cx * unit()) % T + T) % T, oy = ((H / 2 - cam.cy * unit()) % th + th) % th;  // tiles move with the map
      const tiles = new Map();
      for (const i of vis) {
        const [px, py] = toScreen(pos[2 * i], pos[2 * i + 1]);
        if (px < 0 || py < 0 || px > W || py > H) continue;
        const tx = Math.floor((px - ox) / T), ty = Math.floor((py - oy) / th), k = ty * 4096 + tx;
        const d = (px - ox - (tx + 0.5) * T) ** 2 + (py - oy - (ty + 0.5) * th) ** 2 - (sel[i] ? 1e9 : 0);  // nearest the centre; selected first
        const t = tiles.get(k);
        if (!t) tiles.set(k, { i, d, n: 1, tx, ty }); else { t.n++; if (d < t.d) { t.i = i; t.d = d; } }
      }
      if (!emb && meta.emb && !embAsked) { embAsked = true; loadEmb().then((ok) => { if (ok) { setStatus(""); schedule(); } }); }
      const D = emb ? meta.emb.dim : 0;
      const alike = (a, b) => { let c = 0; for (let d = 0, oa = a * D, ob = b * D; d < D; d++) c += emb[oa + d] * emb[ob + d]; return c / (embNorm[a] * embNorm[b]) >= LOOKALIKE; };
      const order = [...tiles.values()].sort((a, b) => a.ty - b.ty || a.tx - b.tx);
      for (const t of order) {
        t.head = t;
        if (emb) for (const [dx, dy] of [[-1, 0], [0, -1], [-1, -1], [1, -1]]) {
          const nb = tiles.get((t.ty + dy) * 4096 + t.tx + dx);
          if (nb && alike(t.i, nb.head.i)) { t.head = nb.head; nb.head.n += t.n; break; }
        }
      }
      // pictures are fetched one small file each (about 4 KB), and only once the map has stopped moving
      const idle = performance.now() - lastMove > 160; let waiting = false;
      ov.font = "600 11px ui-monospace, Menlo, monospace"; ov.textBaseline = "bottom";
      for (const t of order) {
        if (t.head !== t) continue;
        const i = t.i, im = tileThumb(i, idle);
        const x = ox + t.tx * T + 2, y = oy + t.ty * th + 2, w = T - 4, h = th - 4;
        if (im && im.ready) ov.drawImage(im.img, x, y, w, h);
        else { ov.fillStyle = "#1c1f24"; ov.fillRect(x, y, w, h); if (!im) waiting = true; }
        const l = labelOf[i];
        ov.lineWidth = sel[i] || l ? 2 : 1; ov.strokeStyle = sel[i] ? "#ffe14d" : l ? `rgb(${LABEL_COL[l].slice(0, 3)})` : "rgba(255,255,255,.25)";
        ov.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
        if (t.n > 1) {
          const txt = "×" + num(t.n), tw2 = ov.measureText(txt).width + 6;
          ov.fillStyle = "rgba(0,0,0,.78)"; ov.fillRect(x + w - tw2 - 1, y + h - 15, tw2, 14);
          ov.fillStyle = "#ffe14d"; ov.fillText(txt, x + w - tw2 + 2, y + h - 1);
        }
        drawnThumbs.push([i, x, y, w, h]);
      }
      if (waiting) { clearTimeout(idleTimer); idleTimer = setTimeout(schedule, 200); }
      $("hint").textContent = `${num(vis.length)} points in view, shown as ${num(drawnThumbs.length)} pictures: ×N = how many chunks a picture stands for (look-alike neighbours merged) · zoom in for more`;
    } else {
      $("hint").textContent = vis.length ? `${num(vis.length)} points in view: zoom in to see thumbnails · L = lasso · C over a point = its cluster` : "No points here.";
    }
  }
  if (hover >= 0) {
    const [px, py] = toScreen(maps[mapName].pos[2 * hover], maps[mapName].pos[2 * hover + 1]);
    ov.lineWidth = 2; ov.strokeStyle = "#fff"; ov.beginPath(); ov.arc(px, py, 7, 0, Math.PI * 2); ov.stroke();
  }
  if (lasso && lasso.length > 1) {
    ov.lineWidth = 1.5; ov.strokeStyle = "#ffe14d"; ov.fillStyle = "rgba(255,225,77,.08)"; ov.beginPath();
    lasso.forEach(([x, y], k) => (k ? ov.lineTo(x, y) : ov.moveTo(x, y))); ov.closePath(); ov.fill(); ov.stroke();
  }
}

// ── hover + tooltip ──────────────────────────────────────────────────────────
function pick(sx, sy) {
  for (let k = drawnThumbs.length - 1; k >= 0; k--) {
    const [i, x, y, T, th] = drawnThumbs[k];
    if (sx >= x && sx <= x + T && sy >= y && sy <= y + th) return i;
  }
  const r = 10, [wx, wy] = toWorld(sx, sy), rw = r / unit();
  let best = -1, bd = r * r;
  forEachInRect(wx - rw, wy - rw, wx + rw, wy + rw, (i) => {
    const [px, py] = toScreen(maps[mapName].pos[2 * i], maps[mapName].pos[2 * i + 1]), d = (px - sx) ** 2 + (py - sy) ** 2;
    if (d < bd) { bd = d; best = i; }
  });
  return best;
}
let tipFor = -1;
async function showTip(i, sx, sy) {
  const tip = $("tip");
  if (i < 0) { tip.hidden = true; tipFor = -1; return; }
  tip.hidden = false;
  const left = sx + 320 > W ? sx - 316 : sx + 16, top = Math.max(4, Math.min(H - 330, sy - 20));
  tip.style.left = left + "px"; tip.style.top = top + "px";
  if (tipFor === i) return;
  tipFor = i;
  const d = docs[P.doc[i]], fl = flagsOf(i), lab = LABELS[labelOf[i]];
  const pic = thumbEl(i, 160); pic.style.alignSelf = "center"; pic.loading = "eager";
  const tx = el("div", {}, "…"), cp = el("div", { className: "cap" });
  tip.replaceChildren(pic, el("div", {}, d.title),
    el("div", { className: "meta" }, `${d.file} · ${fmt(P.start[i])}–${fmt(P.end[i])} · cluster ${maps[mapName].c[i]}` + (lab ? ` · label: ${lab}` : "")),
    el("div", { className: "meta" }, "measured: " + measuredLine(i)),
    el("div", { className: "meta" }, fl.length ? "flags: " + fl.join(", ") : "flags: none"), cp, tx);
  const det = await detail(i);
  if (tipFor !== i) return;
  cp.textContent = det.caption ? "Frame: " + det.caption : ""; tx.textContent = det.text ? "“" + det.text + "”" : "(no speech)";
}

// ── interaction ──────────────────────────────────────────────────────────────
let drag = null, mouse = [0, 0];
wrap.addEventListener("wheel", () => { lastMove = performance.now(); }, { passive: true });
wrap.addEventListener("pointermove", (e) => { if (e.buttons) lastMove = performance.now(); }, { passive: true });
wrap.addEventListener("wheel", (e) => {
  e.preventDefault();
  const r = wrap.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top, [wx, wy] = toWorld(sx, sy);
  cam.zoom = Math.max(0.5, Math.min(4000, cam.zoom * Math.exp(-e.deltaY * 0.0015)));
  const [nx, ny] = toWorld(sx, sy); cam.cx += wx - nx; cam.cy += wy - ny; schedule();
}, { passive: false });
wrap.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  wrap.setPointerCapture(e.pointerId);
  const r = wrap.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top;
  if (lassoMode) { lasso = [[sx, sy]]; drag = { lasso: true, add: e.shiftKey, sub: e.altKey }; }
  else { drag = { sx, sy, cx: cam.cx, cy: cam.cy, moved: false }; wrap.classList.add("dragging"); }
});
wrap.addEventListener("pointermove", (e) => {
  const r = wrap.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top; mouse = [sx, sy];
  if (drag && drag.lasso) { lasso.push([sx, sy]); schedule(); return; }
  if (drag) {
    if (Math.abs(sx - drag.sx) + Math.abs(sy - drag.sy) > 3) drag.moved = true;
    cam.cx = drag.cx - (sx - drag.sx) / unit(); cam.cy = drag.cy - (sy - drag.sy) / unit(); schedule(); return;
  }
  const i = pick(sx, sy);
  if (i !== hover) { hover = i; schedule(); }
  showTip(i, sx, sy);
});
wrap.addEventListener("pointerleave", () => { if (!drag) { hover = -1; showTip(-1); schedule(); } });
wrap.addEventListener("pointerup", (e) => {
  wrap.classList.remove("dragging");
  if (drag && drag.lasso) {
    const poly = lasso.map(([x, y]) => toWorld(x, y)); lasso = null;
    const xs = poly.map((p) => p[0]), ys = poly.map((p) => p[1]), hit = [];
    forEachInRect(Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys), (i) => {
      const x = maps[mapName].pos[2 * i], y = maps[mapName].pos[2 * i + 1];
      let inside = false;
      for (let a = 0, b = poly.length - 1; a < poly.length; b = a++) {
        const [xa, ya] = poly[a], [xb, yb] = poly[b];
        if ((ya > y) !== (yb > y) && x < ((xb - xa) * (y - ya)) / (yb - ya) + xa) inside = !inside;
      }
      if (inside) hit.push(i);
    });
    setSelection(hit, drag.sub ? "sub" : drag.add ? "add" : "replace", `lasso on ${mapName} map`);
  } else if (drag && !drag.moved) {
    const i = pick(drag.sx, drag.sy);
    if (i >= 0) setSelection([i], e.shiftKey ? "add" : "replace", "click");
  }
  drag = null; schedule();
});
wrap.addEventListener("dblclick", () => { const i = pick(mouse[0], mouse[1]); if (i >= 0) openPlayer([chunkItem(i)], 0); });
document.addEventListener("keydown", (e) => {
  if (currentView !== "map" || $("dlg").open || /^(SELECT|INPUT|TEXTAREA)$/.test(e.target.tagName)) return;
  if (e.key === "l" || e.key === "L") toggleLasso();
  else if ((e.key === "c" || e.key === "C") && hover >= 0) selectCluster(maps[mapName].c[hover]);
  else if (e.key === "Escape") setSelection([], "replace", "");
});
function toggleLasso() { lassoMode = !lassoMode; $("lassoBtn").setAttribute("aria-pressed", String(lassoMode)); wrap.classList.toggle("lasso", lassoMode); }

// ── selection ────────────────────────────────────────────────────────────────
function mulberry(seed) { return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function shuffle(a, rng) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
function setSelection(idx, mode, source) {
  if (mode === "replace") { for (const i of selList) sel[i] = 0; selList = []; }
  for (const i of idx) {
    if (mode === "sub") { if (sel[i]) sel[i] = 0; }
    else if (!sel[i]) { sel[i] = 1; selList.push(i); }
  }
  if (mode === "sub") selList = selList.filter((i) => sel[i]);
  selSource = mode === "add" && selSource && source !== selSource ? `${selSource} + ${source}`.slice(0, 180) : source;
  // stable random sample for the grid; with sprite sheets only, keep it to a few sheets
  const rng = mulberry(selList.length), per = meta.thumb.per_sheet, used = new Set();
  sampleOrder = [];
  for (const i of selList.length <= 120 ? selList : shuffle(selList.slice(), rng)) {
    const k = Math.floor(i / per);
    if (!meta.thumbs && !used.has(k) && used.size >= 24) continue;
    used.add(k); sampleOrder.push(i);
    if (sampleOrder.length >= 120) break;
  }
  uploadSelection(); renderSelection(); renderClusters(); schedule();
  for (const fn of selectionListeners) fn();
}
function renderSelection() {
  const N = selList.length, body = $("selBody"), box = $("selGrid");
  for (const b of ["bPrune", "bPicture", "bKeep", "bClear", "bSimilar"]) $(b).disabled = N === 0;
  $("bPrune").textContent = N ? `Prune ${num(N)}` : "Prune";
  if (!N) { $("selCount").textContent = "nothing selected"; body.textContent = "Lasso an area, click a cluster below, use a rule, or press C over a point."; box.replaceChildren(); return; }
  let dur = 0, meas = 0, mb = 0, mf = 0, ms = 0; const vids = new Set(), fl = new Map(), lab = [0, 0, 0, 0];
  for (const i of selList) {
    dur += P.end[i] - P.start[i]; vids.add(P.doc[i]); lab[labelOf[i]]++;
    for (const f of meta.flags) if (has(i, f)) fl.set(f, (fl.get(f) || 0) + 1);
    if (measured(i)) { meas++; mb += S[i * 5]; mf += S[i * 5 + 1]; ms += S[i * 5 + 2]; }
  }
  $("selCount").textContent = `${num(N)} chunks · ${hrs(dur)} · ${num(vids.size)} videos`;
  const rows = [];
  if (meas) for (const [k, v] of [["measured black", mb], ["measured still", mf], ["below −60 dB", ms]]) rows.push([k, v / SHARE_MAX / meas]);
  for (const [f, c] of [...fl.entries()].sort((a, b) => b[1] - a[1]).slice(0, 9)) rows.push([f, c / N]);
  const bars = el("div", { className: "bars" });
  for (const [k, v] of rows) {
    const fill = el("i"); fill.style.width = (v * 100).toFixed(1) + "%";
    bars.append(el("span", {}, k), el("div", { className: "bar" }, fill), el("span", { className: "meta" }, Math.round(v * 100) + "%"));
  }
  body.replaceChildren(bars, el("div", { className: "meta" },
    `measured ${num(meas)} of ${num(N)} · labelled: prune ${num(lab[1])}, picture ${num(lab[2])}, keep ${num(lab[3])} · from: ${selSource}`));
  // look-alike frames collapse into one thumbnail with a count (needs the similarity index; loaded once, in the background)
  const stacks = emb ? collapseLookalikes(sampleOrder) : sampleOrder.map((i) => ({ rep: i, members: [i] }));
  if (!emb && meta.emb && N > 1) loadEmb().then((ok) => { if (ok && selList.length === N) renderSelection(); });
  box.replaceChildren(...stacks.map((g) => {
    const t = thumbEl(g.rep, 80); t.classList.add("l" + labelOf[g.rep]);
    const cell = el("div", { className: "stack" }, t, g.members.length > 1 ? el("span", { className: "badge" }, "×" + g.members.length) : null);
    cell.title = `${docs[P.doc[g.rep]].file} ${fmt(P.start[g.rep])}` + (g.members.length > 1 ? ` — ${g.members.length} look-alike frames` : "");
    cell.onclick = () => openPlayer(g.members.map(chunkItem), 0); return cell;
  }));
  const note = (stacks.length < sampleOrder.length ? `${sampleOrder.length} frames shown as ${stacks.length} (look-alikes stacked)` : "") +
    (N > sampleOrder.length ? `${stacks.length < sampleOrder.length ? " · " : ""}random sample of ${sampleOrder.length} from ${num(N)}` : "");
  if (note) { const m = el("div", { className: "meta" }, note); m.style.gridColumn = "1/-1"; box.prepend(m); }
}

// ── clusters ─────────────────────────────────────────────────────────────────
function clusterIndex() {
  const m = maps[mapName];
  if (m.clusters) return m.clusters;
  const by = new Map();
  for (let i = 0; i < n; i++) { if (Number.isNaN(m.pos[2 * i])) continue; const c = m.c[i]; if (!by.has(c)) by.set(c, []); by.get(c).push(i); }
  const noiseBits = NOISE_FLAGS.filter((f) => bit[f] !== undefined).reduce((a, f) => a | (1 << bit[f]), 0) >>> 0;
  const list = [];
  for (const [c, idx] of by) {
    let noise = 0, meas = 0, sil = 0;
    for (const i of idx) { if ((P.flags[i] & noiseBits) >>> 0) noise++; if (measured(i)) { meas++; sil += S[i * 5 + 2]; } }
    list.push({ c, idx, noise: noise / idx.length, silent: meas ? sil / SHARE_MAX / meas : -1, meas });
  }
  return (m.clusters = list);
}
function renderClusters() {
  const list = clusterIndex().slice(), how = $("clSort").value;
  for (const cl of list) { let u = 0; for (const i of cl.idx) if (!labelOf[i]) u++; cl.unl = u; }
  const sorters = { noise: (a, b) => b.noise - a.noise || b.idx.length - a.idx.length, silent: (a, b) => b.silent - a.silent,
    size: (a, b) => b.idx.length - a.idx.length, unlabeled: (a, b) => b.unl - a.unl };
  list.sort(sorters[how]);
  const box = $("clusters"); box.replaceChildren();
  for (const cl of list.filter((x) => x.idx.length >= 15).slice(0, 120)) {
    const sw = el("span", { className: "sw" }); sw.style.background = cl.c < 0 ? "#5f636e" : `rgb(${hsl((cl.c * 137.508) % 360, .62, .58)})`;
    const nums = el("span", { className: "nums" }, `${num(cl.idx.length)} · noise ${Math.round(cl.noise * 100)}%` +
      (cl.silent >= 0 ? ` · quiet ${Math.round(cl.silent * 100)}%` : "") + (cl.unl < cl.idx.length ? ` · ${num(cl.idx.length - cl.unl)} labelled` : ""));
    const th = el("div", { className: "thumbs" });
    const rep = reps.maps[mapName][cl.c];  // [sheet, row, points] — 6 frames nearest the cluster centre
    if (rep) for (let j = 0; j < rep[2].length; j++) {
      const d = el("div", { className: "sprite" });
      d.style.cssText = `width:${reps.w}px;height:${reps.h}px;background-image:url(${V(`reps/${mapName}_${rep[0]}.jpg`)});background-position:-${j * reps.w}px -${rep[1] * reps.h}px`;
      th.append(d);
    }
    const row = el("div", { className: "cl" + (selSource === "cluster " + cl.c ? " on" : "") }, sw, el("span", {}, cl.c < 0 ? "unclustered" : "cluster " + cl.c), nums, th);
    row.onclick = () => selectCluster(cl.c);
    box.append(row);
  }
}
function selectCluster(c) {
  const cl = clusterIndex().find((x) => x.c === c); if (!cl) return;
  setSelection(cl.idx, "replace", "cluster " + c);
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0; const m = maps[mapName];
  for (const i of cl.idx) { const x = m.pos[2 * i], y = m.pos[2 * i + 1]; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  if (c >= 0) { cam.cx = (x0 + x1) / 2; cam.cy = (y0 + y1) / 2; cam.zoom = Math.max(1, Math.min(200, 0.8 / Math.max(x1 - x0, y1 - y0, 0.004))); }
  renderClusters(); schedule();
}

// ── legend + controls ────────────────────────────────────────────────────────
function legend() {
  const L = $("legend"); L.replaceChildren();
  const add = (rgb, t) => { const sw = el("i", { className: "sw" }); sw.style.background = `rgb(${rgb})`; L.append(el("span", {}, sw, t)); };
  if (colorMode === "cluster") add([180, 180, 190], "colour = cluster (grey = unclustered)");
  else if (colorMode === "label") { add(LABEL_COL[1].slice(0, 3), "prune"); add(LABEL_COL[2].slice(0, 3), "picture only"); add(LABEL_COL[3].slice(0, 3), "keep"); add(LABEL_COL[0].slice(0, 3), "unlabelled"); }
  else if (colorMode.startsWith("flag:")) { add([245, 96, 64], colorMode.slice(5)); add([85, 90, 102], "not flagged"); }
  else {
    const score = colorMode === "ascore";
    L.append(score ? "transcript alignment score" : "measured share of the chunk: " + { black: "black picture", still: "still picture", silent: "below −60 dB" }[colorMode.slice(2)]);
    add(ramp(0), score ? "high (good)" : "0%"); add(ramp(.5), "50%"); add(ramp(1), score ? "low (made-up text?)" : "100%"); add([70, 74, 84], "not measured");
  }
  if (candN) add([64, 217, 242], "similar to the selection");
}

onReady(() => {
  initGL(); initMaps();
  const cs = $("colorSel"), opts = [["cluster", "Cluster"], ["label", "My labels"], ["m:black", "Measured: black picture"], ["m:still", "Measured: still picture"],
    ["m:silent", "Measured: below −60 dB (quiet)"], ["ascore", "Transcript alignment score"], ...meta.flags.map((f) => ["flag:" + f, "Flag: " + f])];
  for (const [v, t] of opts) cs.append(el("option", { value: v }, t));
  cs.onchange = () => { colorMode = cs.value; recolor(); };
  $("mapSel").onchange = () => { mapName = $("mapSel").value; cam = { cx: 0.5, cy: 0.5, zoom: 1 }; uploadPositions(); recolor(); renderClusters(); };
  $("thumbsChk").onchange = schedule;
  $("lassoBtn").onclick = toggleLasso;
  $("clSort").onchange = renderClusters;
  for (const [id, l] of [["bPrune", "prune"], ["bPicture", "picture"], ["bKeep", "keep"], ["bClear", "clear"]])
    $(id).onclick = () => setLabels(selList.map(chunkItem), l, selSource);
  onLabelsChanged(() => { if (colorMode === "label") recolor(); else schedule(); renderSelection(); renderClusters(); });
  new ResizeObserver(resize).observe(wrap);
  uploadPositions(); recolor(); renderClusters(); renderSelection();
  views.map = { el: $("mapView"), show: () => { resize(); schedule(); } };
});
