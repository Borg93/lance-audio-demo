"use strict";
// Video-level tools: the player with its timeline (context + hand-drawn ranges), the "No transcript" view
// (stretches with no transcript — dead air, breaks, music — which have no point on the map) and the per-video list.

const KIND_TEXT = ["before the first words", "between chunks", "after the last words", "silent stretch (video never transcribed)"];
const STATE = {  // strip states from build_atlas_video.py
  S: ["#3f7d5a", "speech"], B: ["#c9952f", "speech, black picture"], F: ["#8a6fd1", "speech, still picture"],
  N: ["#d0743c", "sound, no transcript"], D: ["#c2412d", "dead air (silent, no transcript)"],
  s: ["#3f6f96", "speech (not measured)"], g: ["#59606b", "no transcript (not measured)"],
  x: ["#6f7c8a", "sound (never transcribed)"], b: ["#7d6226", "black picture (never transcribed)"], "?": ["#2a2f37", "no data yet"],
};
const TLC = { chunk: "#4d7ea8", drop: "#8c4a40", visual: "#8a6a2c", black: "#c9952f", still: "#8a6fd1", moving: "#2b3640", sound: "#9fb4c8", silent: "#c2412d" };
const stemOf = (file) => file.replace(/\.mp4$/, "");

// ── chunks per video (for the timeline) ──────────────────────────────────────
let pointsByDoc = null;
const docByFile = new Map();
function chunksOfFile(file) {
  if (!pointsByDoc) {
    pointsByDoc = docs.map(() => []);
    for (let i = 0; i < n; i++) pointsByDoc[P.doc[i]].push(i);
    for (const a of pointsByDoc) a.sort((x, y) => P.start[x] - P.start[y]);
    docs.forEach((d, i) => docByFile.set(d.file, i));
  }
  const d = docByFile.get(file);
  return d === undefined ? [] : pointsByDoc[d];
}

// ── player ───────────────────────────────────────────────────────────────────
let dlgList = [], dlgPos = 0, clipT0 = 0;
function openPlayer(items, pos) {
  dlgList = items; dlgPos = Math.max(0, pos);
  if (!$("dlg").open) $("dlg").showModal();
  showPlayer();
}
function stepPlayer(d) { const p = dlgPos + d; if (p < 0 || p >= dlgList.length) return; dlgPos = p; showPlayer(); }
function playFrom(file, s, len = 20) {
  const v = video && fileIndex.has(file) ? video.videos[fileIndex.get(file)] : null, dur = v && v.dur ? v.dur : Infinity;
  s = Math.max(0, Math.min(s, dur - 1)); const e = Math.min(dur, s + Math.max(1, Math.min(len, 118)));
  clipT0 = s;
  const vid = $("vid"); vid.src = `/atlas/clip?f=${encodeURIComponent(file)}&s=${s.toFixed(1)}&e=${e.toFixed(1)}`; vid.play().catch(() => {});
}
function gapStats(g) {
  const G = video.gaps;
  if (g === undefined) return "";
  return G.si[g] < 0 ? "not measured yet" : `silent ${G.si[g]}% · black ${G.b[g]}% · still ${G.f[g]}% · ${G.rms[g]} dB`;
}
async function showPlayer() {
  const it = dlgList[dlgPos], at = `${dlgPos + 1}/${dlgList.length}`, lab = itemLabel(it), labTxt = lab ? ` · label: ${lab}` : "";
  $("dTitle").textContent = it.title || it.file;
  $("dCap").textContent = "";
  document.querySelector('#dlg [data-l="picture"]').hidden = it.kind === "gap" || it.kind === "range";
  if (it.kind === "chunk") {
    playFrom(it.file, it.start - 1, Math.min(it.end - it.start, 25) + 2);
    $("dMeta").textContent = `${it.file} · ${fmt(it.start)}–${fmt(it.end)} · ${at} · ${measuredLine(it.i)} · flags: ${flagsOf(it.i).join(", ") || "none"}${labTxt}`;
    $("dText").textContent = "…";
  } else {
    playFrom(it.file, it.start, 20);
    const span = `${fmt(it.start)}–${fmt(it.end)} (${fmt(it.end - it.start)})`;
    if (it.kind === "gap") {
      $("dMeta").textContent = `${it.file} · no transcript ${span} · ${KIND_TEXT[video.gaps.k[it.g]] || ""} · ${at} · measured: ${gapStats(it.g)}${labTxt}`;
      $("dText").textContent = "No transcript for this stretch. The clip shows its first 20 s; click the timeline to sample other parts.";
    } else if (it.kind === "video") {
      const v = video.videos[fileIndex.get(it.file)], pc = (x) => (x < 0 || !v.dur ? "n/a" : Math.round(100 * x / v.dur) + "%");
      $("dMeta").textContent = `${it.file} · whole video ${fmt(v.dur)} · ${v.ds ? `transcript covers ${pc(v.speech)}` : "never transcribed"} · ` +
        (v.meas ? `measured: dead air ${pc(v.dead)} · black ${pc(v.black)} · still ${pc(v.still)}` : "not measured yet") + labTxt;
      $("dText").textContent = "Click the timeline to play from any point; drag on the lower strip to mark a range.";
    } else {
      $("dMeta").textContent = `${it.file} · marked range ${span}${labTxt}`;
      $("dText").textContent = "";
    }
  }
  showTimeline(it);
  if (it.kind === "chunk") {
    const det = await detail(it.i);
    if (dlgList[dlgPos] !== it) return;
    $("dText").textContent = det.text ? "“" + det.text + "”" : "(no speech)"; $("dCap").textContent = det.caption ? "Frame: " + det.caption : "";
  }
}

// ── timeline ─────────────────────────────────────────────────────────────────
const TL = { file: null, v: null, data: null, m: 0, dur: 1, chunks: [], ranges: [], w0: 0, w1: 1, mark: null, drag: null };
function tlRanges() { TL.ranges = []; const tag = ":" + TL.file + ":"; for (const [k, l] of rangeLabels) if (k.includes(tag)) TL.ranges.push({ ...parseRangeKey(k), label: l }); }
function setWindow(a, b) {
  const span = Math.min(TL.dur, Math.max(60, b - a)), s = Math.max(0, Math.min(TL.dur - span, a));
  TL.w0 = s; TL.w1 = s + span;
}
async function showTimeline(it) {
  const v = video && fileIndex.has(it.file) ? video.videos[fileIndex.get(it.file)] : null;
  $("tlWrap").hidden = !v;
  if (!v) return;
  if (TL.file !== it.file) {
    Object.assign(TL, { file: it.file, v, dur: Math.max(1, v.dur), data: null, m: 0, mark: null, chunks: chunksOfFile(it.file) });
    tlRanges();
    if (v.meas) {
      try { const r = await fetch(V(`timeline/${stemOf(it.file)}.bin`)); if (r.ok && TL.file === it.file) { TL.data = new Uint8Array(await r.arrayBuffer()); TL.m = TL.data.length / 3; } } catch {}
    }
    if (TL.file !== it.file) return;
  }
  TL.mark = it.kind === "range" || it.kind === "gap" ? { a: it.start, b: it.end, key: it.key } : null;
  if (it.kind === "video") setWindow(0, 600);  // a whole video plays from its start
  else { const mid = (it.start + it.end) / 2, half = Math.max(300, (it.end - it.start) * 0.7); setWindow(mid - half, mid + half); }
  drawTimeline();
}
function chunkColour(i) {
  const l = LABELS[labelOf[i]];
  return l ? LABEL_CSS[l] : has(i, "drop") ? TLC.drop : has(i, "visual_useless") ? TLC.visual : TLC.chunk;
}
function drawStrip(cv, t0, t1, detailed) {
  const r = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (!W) return;
  if (cv.width !== Math.round(W * r)) { cv.width = Math.round(W * r); cv.height = Math.round(H * r); }
  const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
  g.fillStyle = "#0c0e11"; g.fillRect(0, 0, W, H);
  const X = (t) => ((t - t0) / (t1 - t0)) * W, top = detailed ? 14 : 0;
  const rows = detailed ? { sp: [top, 16], pic: [top + 19, 10], snd: [top + 32, 18] } : { sp: [2, 10], pic: [14, 8], snd: [24, 14] };
  for (const i of TL.chunks) {  // transcript row
    const s = P.start[i], e = P.end[i];
    if (e < t0 || s > t1) continue;
    g.fillStyle = chunkColour(i); g.fillRect(X(s), rows.sp[0], Math.max(1, X(e) - X(s) - (detailed ? 1 : 0)), rows.sp[1]);
  }
  if (TL.data) {  // picture + sound rows from the measurements
    const bin = video.bin, m = TL.m, d = TL.data;
    for (let x = 0; x < W; x++) {
      const ta = t0 + (x / W) * (t1 - t0), tb = t0 + ((x + 1) / W) * (t1 - t0);
      const a = Math.max(0, Math.floor(ta / bin)), b = Math.min(m, Math.max(a + 1, Math.ceil(tb / bin)));
      if (a >= m) break;
      let black = 0, still = 0, have = 0, lvl = -1;
      for (let k = a; k < b; k++) {
        const ym = d[k];
        if (ym > 0) { have++; if (ym <= 24) black++; else if (d[m + k] < 6) still++; }
        const lv = d[2 * m + k]; if (lv !== 255 && lv > lvl) lvl = lv;
      }
      if (have) { g.fillStyle = black / have >= 0.5 ? TLC.black : still / have >= 0.5 ? TLC.still : TLC.moving; g.fillRect(x, rows.pic[0], 1, rows.pic[1]); }
      if (lvl >= 0) {
        const db = lvl / 2 - 120, [sy, sh] = rows.snd;
        if (db < -60) { g.fillStyle = TLC.silent; g.fillRect(x, sy + sh - 2, 1, 2); }
        else { const h = Math.max(3, Math.min(1, (db + 62) / 40) * sh); g.fillStyle = TLC.sound; g.fillRect(x, sy + sh - h, 1, h); }
      }
    }
  } else { g.fillStyle = "#8d949e"; g.font = "11px system-ui"; g.fillText(TL.v.meas ? "loading measurements…" : "picture and sound not measured yet", 6, rows.pic[0] + 10); }
  for (const rg of TL.ranges) {  // labelled stretches
    if (rg.end < t0 || rg.start > t1) continue;
    const x0 = Math.max(0, X(rg.start)), x1 = Math.min(W, X(rg.end)), col = LABEL_CSS[rg.label] || "#fff";
    g.globalAlpha = 0.22; g.fillStyle = col; g.fillRect(x0, 0, Math.max(1, x1 - x0), H); g.globalAlpha = 1;
    g.fillStyle = col; g.fillRect(x0, H - 3, Math.max(1, x1 - x0), 3);
  }
  if (TL.mark) {
    const x0 = Math.max(0, X(TL.mark.a)), x1 = Math.min(W, X(TL.mark.b));
    if (x1 >= 0 && x0 <= W) { g.strokeStyle = "#ffe14d"; g.lineWidth = 1.5; g.strokeRect(x0 + 0.5, 1, Math.max(1, x1 - x0 - 1), H - 2); g.globalAlpha = 0.1; g.fillStyle = "#ffe14d"; g.fillRect(x0, 0, x1 - x0, H); g.globalAlpha = 1; }
  }
  if (detailed) {  // time ticks
    const span = t1 - t0, step = [5, 10, 30, 60, 120, 300, 600, 1800, 3600].find((s) => (s / span) * W >= 70) || 7200;
    g.fillStyle = "#8d949e"; g.font = "10px ui-monospace, monospace";
    for (let t = Math.ceil(t0 / step) * step; t < t1; t += step) { const x = X(t); g.fillRect(x, top - 3, 1, 3); g.fillText(fmt(t), x + 3, 10); }
  } else {  // window of the detail strip
    g.strokeStyle = "#e6e8eb"; g.lineWidth = 1; g.strokeRect(X(TL.w0) + 0.5, 0.5, Math.max(2, X(TL.w1) - X(TL.w0) - 1), H - 1);
  }
  const now = clipT0 + ($("vid").currentTime || 0);
  if (now >= t0 && now <= t1) { g.fillStyle = "#fff"; g.fillRect(X(now), 0, 1.5, H); }
}
function drawTimeline() {
  if (!$("dlg").open || $("tlWrap").hidden) return;
  drawStrip($("tlOver"), 0, TL.dur, false);
  drawStrip($("tlDetail"), TL.w0, TL.w1, true);
  const mk = TL.mark, row = $("tlRange");
  row.hidden = !mk;
  if (mk) {
    $("tlRangeText").textContent = `${fmt(mk.a)}–${fmt(mk.b)} (${fmt(mk.b - mk.a)})`;
    $("tlClear").hidden = !(mk.key && rangeLabels.has(mk.key));
  }
  $("tlInfo").textContent = `whole video ${fmt(TL.dur)} above · ${fmt(TL.w0)}–${fmt(TL.w1)} below (scroll to zoom, drag to mark a range, click to play from there)`;
}
const tAt = (cv, e, t0, t1) => t0 + (Math.max(0, Math.min(cv.clientWidth, e.offsetX)) / cv.clientWidth) * (t1 - t0);
function markItem() {
  const mk = TL.mark;
  return mk.key ? { ...parseRangeKey(mk.key), ...(dlgList[dlgPos].key === mk.key ? { g: dlgList[dlgPos].g } : {}) } : rangeItem("range", TL.file, mk.a, mk.b);
}

// ── dead-air view ────────────────────────────────────────────────────────────
let gapList = [], gapShown = 0, gapAnchor = -1;
const gapSel = new Set();
const gapItem = (g) => { const G = video.gaps; return rangeItem("gap", video.videos[G.v[g]].file, G.s[g], G.e[g], { g }); };
const gapLabel = (g) => { const G = video.gaps; return rangeLabels.get(rangeKey("gap", video.videos[G.v[g]].file, G.s[g], G.e[g])) || ""; };
function gapSignature(g) {
  const G = video.gaps, si = G.si[g];
  if (si < 0) return "unmeasured";
  if (si >= 80) return G.b[g] >= 80 || G.f[g] >= 80 ? "dead" : "silentMoving";
  return si < 50 ? "sound" : "mixed";
}
function filterGaps() {
  const G = video.gaps, kind = $("gKind").value, sig = $("gSig").value, min = +$("gMin").value, unl = $("gUnl").checked, sort = $("gSort").value;
  gapList = [];
  for (let g = 0; g < G.v.length; g++) {
    if (kind !== "all" && G.k[g] !== +kind) continue;
    if (G.e[g] - G.s[g] < min) continue;
    if (sig !== "all" && gapSignature(g) !== sig) continue;
    if (unl && gapLabel(g)) continue;
    gapList.push(g);
  }
  const len = (g) => G.e[g] - G.s[g];
  const sorters = { long: (a, b) => len(b) - len(a), video: (a, b) => G.v[a] - G.v[b] || G.s[a] - G.s[b],
    silent: (a, b) => G.si[b] - G.si[a] || len(b) - len(a), loud: (a, b) => (G.si[a] < 0) - (G.si[b] < 0) || G.si[a] - G.si[b] || len(b) - len(a) };
  gapList.sort(sorters[sort]);
  for (const g of [...gapSel]) if (!gapList.includes(g)) gapSel.delete(g);
  gapShown = 0; gapAnchor = -1;
  $("gapsGrid").replaceChildren();
  moreGaps(); gapSummary();
}
function gapCard(g) {
  const G = video.gaps, v = video.videos[G.v[g]], s = G.s[g], e = G.e[g], lab = gapLabel(g);
  const frames = el("div", { className: "gframes" }, ...[0.1, 0.5, 0.9].map((p) =>
    el("img", { loading: "lazy", decoding: "async", alt: "", width: 120, height: 96, src: `/atlas/frame?f=${encodeURIComponent(v.file)}&t=${(s + (e - s) * p).toFixed(1)}` })));
  const play = el("button", { type: "button", className: "gplay", title: "Play and see the timeline" }, "▶ Play");
  play.onclick = (ev) => { ev.stopPropagation(); openPlayer(gapList.map(gapItem), gapList.indexOf(g)); };
  const card = el("article", { className: "gap" + (gapSel.has(g) ? " sel" : "") + (lab ? " l-" + lab : "") }, frames,
    el("div", { className: "gtitle", title: v.title }, v.title || v.file),
    el("div", { className: "meta" }, `${stemOf(v.file)} · ${fmt(s)}–${fmt(e)} · ${fmt(e - s)} · ${KIND_TEXT[G.k[g]]}`),
    el("div", { className: "meta" }, gapStats(g) + (lab ? ` · label: ${lab}` : "")), play);
  card.dataset.g = g;
  card.onclick = (ev) => {
    const pos = gapList.indexOf(g);
    if (ev.shiftKey && gapAnchor >= 0) { const [a, b] = [Math.min(gapAnchor, pos), Math.max(gapAnchor, pos)]; for (let k = a; k <= b; k++) gapSel.add(gapList[k]); }
    else { gapSel.has(g) ? gapSel.delete(g) : gapSel.add(g); gapAnchor = pos; }
    refreshGapCards();
  };
  return card;
}
function moreGaps() {
  const next = gapList.slice(gapShown, gapShown + 36);
  $("gapsGrid").append(...next.map(gapCard));
  gapShown += next.length;
  $("gapsMore").hidden = gapShown >= gapList.length;
}
function refreshGapCards() {
  for (const c of $("gapsGrid").children) {
    const g = +c.dataset.g, lab = gapLabel(g);
    c.className = "gap" + (gapSel.has(g) ? " sel" : "") + (lab ? " l-" + lab : "");
  }
  gapSummary();
}
function gapSummary() {
  const G = video.gaps, len = (g) => G.e[g] - G.s[g];
  const total = gapList.reduce((a, g) => a + len(g), 0), vids = new Set(gapList.map((g) => G.v[g])).size;
  const selDur = [...gapSel].reduce((a, g) => a + len(g), 0);
  $("gapsCount").textContent = `${num(gapList.length)} stretches · ${hrs(total)} · ${num(vids)} videos` + (gapSel.size ? ` — selected ${num(gapSel.size)} (${hrs(selDur)})` : "");
  for (const id of ["gPrune", "gKeep", "gClear", "gNone"]) $(id).disabled = gapSel.size === 0;
  $("gPrune").textContent = gapSel.size ? `Prune ${num(gapSel.size)} (${hrs(selDur)})` : "Prune selected";
  $("gAll").textContent = `Select all ${num(gapList.length)}`;
}

// ── video list ───────────────────────────────────────────────────────────────
let vidList = [], vidShown = 0;
const videoItem = (v) => rangeItem("video", v.file, 0, v.dur);
const videoLabel = (v) => rangeLabels.get(rangeKey("video", v.file, 0, v.dur)) || "";
const shareOf = (v, k) => (v[k] < 0 || !v.dur ? -1 : v[k] / v.dur);
function filterVideos() {
  const q = $("vSearch").value.trim().toLowerCase(), f = $("vFilter").value, sort = $("vSort").value;
  vidList = video.videos.filter((v) => (!q || (v.title + " " + v.file).toLowerCase().includes(q)) &&
    (f === "all" || (f === "ds" && v.ds) || (f === "nods" && !v.ds) || (f === "meas" && v.meas) || (f === "lab" && videoLabel(v))));
  const noTr = (v) => (v.ds && v.dur ? 1 - v.speech / v.dur : -1);
  const sorters = { dead: (a, b) => shareOf(b, "dead") - shareOf(a, "dead"), notr: (a, b) => noTr(b) - noTr(a), black: (a, b) => shareOf(b, "black") - shareOf(a, "black"),
    still: (a, b) => shareOf(b, "still") - shareOf(a, "still"), long: (a, b) => b.dur - a.dur, file: (a, b) => a.file.localeCompare(b.file) };
  vidList.sort(sorters[sort]);
  vidShown = 0; $("vidRows").replaceChildren(); moreVideos();
  const dur = vidList.reduce((a, v) => a + v.dur, 0);
  $("vidCount").textContent = `${num(vidList.length)} videos · ${hrs(dur)}`;
}
function videoRow(v) {
  const cv = el("canvas", { className: "vstrip", width: 180, height: 12, title: "Start → end of the video; colours in the legend above" });
  const g = cv.getContext("2d"); [...v.strip].forEach((c, k) => { g.fillStyle = (STATE[c] || STATE["?"])[0]; g.fillRect(k * 3, 0, 3, 12); });
  const pc = (x) => (x < 0 ? "–" : Math.round(x * 100) + "%");
  const sel = el("select", { title: "Decision for the whole video" },
    ...[["", "no decision"], ["prune", "prune video"], ["picture", "picture only"], ["keep", "keep"]].map(([val, t]) => el("option", { value: val }, t)));
  sel.value = videoLabel(v);
  sel.onchange = async () => { if (!(await setLabels([videoItem(v)], sel.value || "clear", "video list"))) sel.value = videoLabel(v); };
  const open = el("button", { type: "button" }, "▶ Open");
  open.onclick = () => openPlayer(vidList.map(videoItem), vidList.indexOf(v));
  const lab = videoLabel(v);
  return el("div", { className: "vrow" + (lab ? " l-" + lab : "") }, cv,
    el("div", { className: "vt" }, el("div", { className: "vtitle", title: v.title }, v.title || "(no title)"),
      el("div", { className: "meta" }, `${stemOf(v.file)} · ${fmt(v.dur)} · ${v.ds ? num(v.n) + " chunks" : "never transcribed"}${v.meas ? "" : " · not measured yet"}`)),
    el("span", { className: "vnum" }, v.ds && v.dur ? pc(v.speech / v.dur) : "–"), el("span", { className: "vnum" }, pc(shareOf(v, "dead"))),
    el("span", { className: "vnum" }, pc(shareOf(v, "black"))), el("span", { className: "vnum" }, pc(shareOf(v, "still"))), open, sel);
}
function moreVideos() {
  const next = vidList.slice(vidShown, vidShown + 100);
  $("vidRows").append(...next.map(videoRow));
  vidShown += next.length;
  $("vidMore").hidden = vidShown >= vidList.length;
}

// ── wiring ───────────────────────────────────────────────────────────────────
onReady(() => {
  // player
  document.querySelectorAll("#dlg [data-l]").forEach((b) => (b.onclick = async () => { await setLabels([dlgList[dlgPos]], b.dataset.l, "player"); if ($("dlg").open) showPlayer(); }));
  $("dPrev").onclick = () => stepPlayer(-1); $("dNext").onclick = () => stepPlayer(1); $("dClose").onclick = () => $("dlg").close();
  $("dlg").addEventListener("close", () => { const v = $("vid"); v.pause(); v.removeAttribute("src"); v.load(); });
  $("vid").addEventListener("timeupdate", drawTimeline);
  document.addEventListener("keydown", (e) => {
    if (!$("dlg").open || /^(SELECT|INPUT|TEXTAREA)$/.test(e.target.tagName)) return;
    const l = { p: "prune", o: "picture", k: "keep" }[e.key.toLowerCase()], it = dlgList[dlgPos];
    if (l && !(l === "picture" && (it.kind === "gap" || it.kind === "range"))) setLabels([it], l, "player").then(() => { if (dlgPos < dlgList.length - 1) stepPlayer(1); else showPlayer(); });
    else if (e.key === "ArrowRight") stepPlayer(1); else if (e.key === "ArrowLeft") stepPlayer(-1);
  });
  // timeline
  const over = $("tlOver"), det = $("tlDetail");
  over.addEventListener("click", (e) => { const t = tAt(over, e, 0, TL.dur), half = (TL.w1 - TL.w0) / 2; setWindow(t - half, t + half); playFrom(TL.file, t); drawTimeline(); });
  det.addEventListener("pointerdown", (e) => { det.setPointerCapture(e.pointerId); TL.drag = { x: e.offsetX, t: tAt(det, e, TL.w0, TL.w1), moved: false }; });
  det.addEventListener("pointermove", (e) => {
    if (!TL.drag) return;
    if (Math.abs(e.offsetX - TL.drag.x) > 4) TL.drag.moved = true;
    if (TL.drag.moved) { const t = tAt(det, e, TL.w0, TL.w1); TL.mark = { a: Math.round(Math.min(TL.drag.t, t) * 2) / 2, b: Math.round(Math.max(TL.drag.t, t) * 2) / 2 }; drawTimeline(); }
  });
  det.addEventListener("pointerup", () => {
    const d = TL.drag; TL.drag = null;
    if (!d) return;
    if (!d.moved) {  // click: play from here; clicking a labelled stretch also picks it up
      const hit = TL.ranges.find((r) => d.t >= r.start && d.t <= r.end);
      TL.mark = hit ? { a: hit.start, b: hit.end, key: hit.key } : null;
      playFrom(TL.file, d.t);
    } else if (TL.mark && TL.mark.b - TL.mark.a < 1) TL.mark = null;
    drawTimeline();
  });
  det.addEventListener("wheel", (e) => {
    e.preventDefault();
    const t = tAt(det, e, TL.w0, TL.w1), k = Math.exp(e.deltaY * 0.0015), a = t - (t - TL.w0) * k, b = t + (TL.w1 - t) * k;
    setWindow(a, b); drawTimeline();
  }, { passive: false });
  const labelMark = async (l) => { const it = markItem(); if (await setLabels([it], l, "timeline")) { TL.mark = l === "clear" ? null : { a: it.start, b: it.end, key: it.key }; drawTimeline(); } };
  $("tlPrune").onclick = () => labelMark("prune"); $("tlKeep").onclick = () => labelMark("keep"); $("tlClear").onclick = () => labelMark("clear");
  $("tlPlay").onclick = () => playFrom(TL.file, TL.mark.a, Math.min(60, TL.mark.b - TL.mark.a));
  $("tlCancel").onclick = () => { TL.mark = null; drawTimeline(); };
  onLabelsChanged(() => { if (TL.file) { tlRanges(); drawTimeline(); } });

  if (!video) { document.querySelectorAll('[data-view="gaps"], [data-view="videos"]').forEach((b) => (b.disabled = true)); return; }
  // dead air
  for (const id of ["gKind", "gSig", "gMin", "gSort", "gUnl"]) $(id).addEventListener("change", filterGaps);
  $("gapsMore").onclick = moreGaps;
  new IntersectionObserver((en) => { if (en[0].isIntersecting && currentView === "gaps") moreGaps(); }, { root: $("gapsScroll"), rootMargin: "600px" }).observe($("gapsMore"));
  $("gAll").onclick = () => { gapList.forEach((g) => gapSel.add(g)); refreshGapCards(); };
  $("gNone").onclick = () => { gapSel.clear(); refreshGapCards(); };
  const labelGaps = async (l) => { const items = [...gapSel].map(gapItem); if (await setLabels(items, l, `dead air: ${$("gSig").selectedOptions[0].text}`)) gapSel.clear(); refreshGapCards(); };
  $("gPrune").onclick = () => labelGaps("prune"); $("gKeep").onclick = () => labelGaps("keep"); $("gClear").onclick = () => labelGaps("clear");
  $("gapsLegend").textContent = `Runs of ${Math.round(video.min_gap / 60)} minutes or more with no real speech (no transcript, or only junk such as 'Tack.' or 'Musik'). Shorter pauses between talk are never proposed, and 5 s is left next to the speech on each side. Each card shows three frames: near the start, the middle and the end.`;
  views.gaps = { el: $("gapsView"), show: () => { if (!$("gapsGrid").children.length) filterGaps(); } };
  // videos
  for (const id of ["vFilter", "vSort"]) $(id).addEventListener("change", filterVideos);
  $("vSearch").addEventListener("input", filterVideos);
  $("vidMore").onclick = moreVideos;
  $("vidLegend").replaceChildren(...Object.values(STATE).map(([c, t]) => { const sw = el("i", { className: "sw" }); sw.style.background = c; sw.style.borderRadius = "2px"; return el("span", {}, sw, t); }));
  views.videos = { el: $("videosView"), show: () => { if (!$("vidRows").children.length) filterVideos(); } };
  onLabelsChanged(() => {
    if (currentView === "gaps") { if ($("gUnl").checked) filterGaps(); else refreshGapCards(); }
    else $("gapsGrid").replaceChildren();          // rebuilt when the view is shown again
    if (currentView !== "videos") $("vidRows").replaceChildren();
    else document.querySelectorAll("#vidRows .vrow").forEach((row, k) => { const lab = videoLabel(vidList[k]); row.className = "vrow" + (lab ? " l-" + lab : ""); row.querySelector("select").value = lab; });
  });
  $("tabGaps").textContent = `Dead runs, 2 min+ (${num(video.gaps.v.length)})`;
  $("tabVideos").textContent = `Videos (${num(video.videos.length)})`;
});
