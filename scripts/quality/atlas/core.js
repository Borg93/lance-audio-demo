"use strict";
// Shared state for the noise atlas: exported data, labels (append-only on the server), undo, view switching.
// The scripts are plain classic scripts that share these top-level bindings; load order is in index.html.

const DATA = "/atlas/data/";
const $ = (id) => document.getElementById(id);
const LABELS = ["", "prune", "picture", "keep"];
const LABEL_COL = [[95, 99, 110, 70], [229, 83, 61, 255], [227, 167, 47, 255], [69, 179, 107, 255]];
const LABEL_CSS = { prune: "#e5533d", picture: "#e3a72f", keep: "#45b36b" };
const NOISE_FLAGS = ["drop", "visual_useless", "cap_black", "cap_slate", "cap_testcard", "cap_noise", "cap_blank"];
const MEASURED = ["black", "still", "silent"];  // stats.bin columns 0-2: share of the chunk's span, 0..SHARE_MAX (255 = not measured)
const SHARE_MAX = 254;
const fmt = (s) => { s = Math.max(0, Math.floor(s)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60;
  return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(x).padStart(2, "0"); };
const num = (v) => v.toLocaleString("en-US");
const hrs = (s) => (s / 3600).toFixed(s < 36000 ? 1 : 0) + " h";
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids.filter((k) => k != null)); return e; };

let meta, reps, video = null, n = 0, docs = [];
let P = {}, S = new Uint8Array(0), bit = {};
let labelOf = new Uint8Array(0);     // per point: index into LABELS
const keyIndex = new Map();          // chunk key "doc_id:chunk_id" → point index
const rangeLabels = new Map();       // "<gap|range|video>:<file>:<start>:<end>" → label
const fileIndex = new Map();         // file name → index into video.videos
const undoStack = [];
const labelListeners = [];
const readyFns = [];
let isReady = false;

/** Data URL with the build id, so the server can mark it immutable (see serve.ts). */
const V = (path) => DATA + path + "?v=" + (meta.build || 0);
const onReady = (fn) => (isReady ? fn() : readyFns.push(fn));
const onLabelsChanged = (fn) => labelListeners.push(fn);
const setStatus = (text) => { $("gstatus").textContent = text; };

const key = (i) => docs[P.doc[i]].doc_id + ":" + P.chunk[i];
const fileOf = (i) => docs[P.doc[i]].file;
const has = (i, f) => bit[f] !== undefined && ((P.flags[i] >>> bit[f]) & 1) === 1;
const measured = (i) => S[i * 5] !== 255;
const flagsOf = (i) => meta.flags.filter((f) => has(i, f));
function measuredLine(i) {
  if (!measured(i)) return "not measured yet";
  const rms = S[i * 5 + 3];
  const pct = (k) => Math.round((100 * S[i * 5 + k]) / SHARE_MAX);
  return `black ${pct(0)}% · still ${pct(1)}% · below −60 dB ${pct(2)}%` +
    (rms < 254 ? ` · ${Math.round(rms / 2 - 120)} dB` : "");
}

// ── items: anything that can be played and labelled ──────────────────────────
const chunkItem = (i) => ({ kind: "chunk", i, key: key(i), file: fileOf(i), title: docs[P.doc[i]].title, start: P.start[i], end: P.end[i] });
const rangeKey = (kind, file, s, e) => `${kind}:${file}:${(+s).toFixed(1)}:${(+e).toFixed(1)}`;
function rangeItem(kind, file, s, e, extra = {}) {
  const v = video && fileIndex.has(file) ? video.videos[fileIndex.get(file)] : null;
  return { kind, key: rangeKey(kind, file, s, e), file, title: v ? v.title : "", start: +(+s).toFixed(1), end: +(+e).toFixed(1), ...extra };
}
function parseRangeKey(k) { const [kind, file, s, e] = k.split(":"); return rangeItem(kind, file, +s, +e); }
const itemLabel = (it) => (it.kind === "chunk" ? LABELS[labelOf[it.i]] : rangeLabels.get(it.key) || "");

// ── load ─────────────────────────────────────────────────────────────────────
async function loadCore() {
  meta = await (await fetch(DATA + "meta.json", { cache: "no-cache" })).json();
  n = meta.n; docs = meta.docs;
  const get = async (path) => { const r = await fetch(V(path)); if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`); return r; };
  const [pts, stats, repsJson, videoJson, saved] = await Promise.all([
    get("points.bin").then((r) => r.arrayBuffer()), get("stats.bin").then((r) => r.arrayBuffer()), get("reps.json").then((r) => r.json()),
    meta.video ? get("video.json").then((r) => r.json()) : null, fetch("/atlas/api/labels", { cache: "no-store" }).then((r) => r.json()),
  ]);
  const T = { uint16: Uint16Array, int16: Int16Array, uint32: Uint32Array, float32: Float32Array, uint8: Uint8Array };
  for (const l of meta.layout) P[l.name] = new T[l.dtype](pts, l.offset, n);
  S = new Uint8Array(stats); reps = repsJson; video = videoJson;
  meta.flags.forEach((f, i) => (bit[f] = i));
  if (video) video.videos.forEach((v, i) => fileIndex.set(v.file, i));
  labelOf = new Uint8Array(n);
  for (let i = 0; i < n; i++) keyIndex.set(key(i), i);
  for (const [k, l] of Object.entries(saved)) {
    const i = keyIndex.get(k);
    if (i !== undefined) labelOf[i] = LABELS.indexOf(l);
    else if (/^(gap|range|video):/.test(k)) rangeLabels.set(k, l);
  }
}
const details = new Map();
async function detail(i) {
  const k = Math.floor(i / meta.thumb.per_sheet);
  if (!details.has(k)) details.set(k, fetch(V("details/" + k + ".json")).then((r) => r.json()));
  const d = await details.get(k), j = i % meta.thumb.per_sheet;
  return { text: d.text[j], caption: d.caption[j] };
}

// ── thumbnails: one small file per point (falls back to the sprite sheets if not built) ──
function spriteStyle(i, scale = 1) {
  const { w, h, cols, per_sheet } = meta.thumb, k = Math.floor(i / per_sheet), j = i % per_sheet;
  return `width:${w * scale}px;height:${h * scale}px;background-image:url(${V("sheets/" + k + ".jpg")});` +
    `background-size:${w * cols * scale}px ${h * cols * scale}px;background-position:-${(j % cols) * w * scale}px -${Math.floor(j / cols) * h * scale}px`;
}
function thumbEl(i, w = 80) {
  const { per_sheet } = meta.thumb, k = Math.floor(i / per_sheet), j = i % per_sheet, h = Math.round(w * 0.8);
  if (!meta.thumbs) { const d = el("div", { className: "thumb sprite" }); d.style.cssText = spriteStyle(i, w / meta.thumb.w); return d; }
  return el("img", { className: "thumb", width: w, height: h, loading: "lazy", decoding: "async", alt: "", src: V(`thumbs/${k}/${j}.jpg`) });
}

// ── labels ───────────────────────────────────────────────────────────────────
async function postLabels(items, label, source) {
  const payload = items.map((it) => ({ key: it.key, file: it.file, start: +(+it.start).toFixed(2), end: +(+it.end).toFixed(2) }));
  try {
    for (let a = 0; a < payload.length; a += 20000) {
      const r = await fetch("/atlas/api/labels", { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ items: payload.slice(a, a + 20000), label, source }) });
      if (!r.ok) throw new Error((await r.json()).error || r.status);
    }
    return true;
  } catch (e) { setStatus("Not saved: " + e.message + ". Nothing changed."); return false; }
}
function applyLocal(items, label) {
  const v = label === "clear" ? 0 : LABELS.indexOf(label);
  for (const it of items) {
    if (it.kind === "chunk") labelOf[it.i] = v;
    else if (v) rangeLabels.set(it.key, label); else rangeLabels.delete(it.key);
  }
}
/** Label items (chunks, gaps, ranges, whole videos). Saved on the server first; undo restores what each item had. */
async function setLabels(items, label, source) {
  if (!items.length) return false;
  const before = items.map((it) => [it, itemLabel(it) || "clear"]);
  setStatus("Saving…");
  if (!(await postLabels(items, label, source))) return false;
  applyLocal(items, label);
  undoStack.push(before); $("undoBtn").disabled = false;
  const dur = items.reduce((a, it) => a + (it.end - it.start), 0);
  setStatus(`${label === "clear" ? "Cleared labels on" : "Labelled " + label + ":"} ${num(items.length)} item${items.length > 1 ? "s" : ""} (${hrs(dur)}). Saved.`);
  for (const fn of labelListeners) fn();
  return true;
}
async function undoLast() {
  const before = undoStack.pop();
  if (!before) return;
  const groups = new Map();
  for (const [it, l] of before) { if (!groups.has(l)) groups.set(l, []); groups.get(l).push(it); }
  setStatus("Undoing…");
  for (const [l, items] of groups) { if (!(await postLabels(items, l, "undo"))) return; applyLocal(items, l); }
  $("undoBtn").disabled = undoStack.length === 0;
  setStatus("Undone.");
  for (const fn of labelListeners) fn();
}
function renderTotals() {
  const c = { prune: [0, 0, 0, 0], picture: [0, 0, 0, 0], keep: [0, 0, 0, 0] };  // chunks, chunk seconds, stretches, stretch seconds
  for (let i = 0; i < n; i++) { const l = labelOf[i]; if (l) { const t = c[LABELS[l]]; t[0]++; t[1] += P.end[i] - P.start[i]; } }
  for (const [k, l] of rangeLabels) { const it = parseRangeKey(k), t = c[l]; if (t) { t[2]++; t[3] += it.end - it.start; } }
  const part = (name, t) => { const s = el("span", {}, name + " "); const b = el("b");
    b.textContent = `${num(t[0])} chunks ${hrs(t[1])}` + (t[2] ? ` + ${num(t[2])} stretches ${hrs(t[3])}` : ""); s.append(b); return s; };
  $("totals").replaceChildren(part("prune", c.prune), part("picture only", c.picture), part("keep", c.keep),
    el("span", {}, `measured ${num(meta.measured_videos)}/${video ? num(video.videos.length) : "?"} videos`));
}

// ── views ────────────────────────────────────────────────────────────────────
const views = {};        // name → { el, show() }
let currentView = "map";
function setView(name) {
  currentView = name;
  for (const [k, v] of Object.entries(views)) v.el.hidden = k !== name;
  document.querySelectorAll("[data-view]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === name)));
  document.querySelectorAll(".mapOnly").forEach((e) => (e.hidden = name !== "map"));
  views[name].show();
}

async function boot() {
  try {
    await loadCore();
    isReady = true;
    for (const fn of readyFns) fn();
    $("undoBtn").onclick = undoLast;
    document.querySelectorAll("[data-view]").forEach((b) => (b.onclick = () => setView(b.dataset.view)));
    onLabelsChanged(renderTotals);
    renderTotals();
    $("loading").remove();
    setView("map");
  } catch (e) { $("loading").textContent = "Could not load: " + e.message; throw e; }
}
