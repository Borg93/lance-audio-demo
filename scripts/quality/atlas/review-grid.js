"use strict";
// Flagged chunks as a grid of cards, one junk type at a time: three frames across the chunk, its
// transcript, what was measured. Click cards to select, then label the selection (or the whole type).
// Uses core.js (labels, items) and the player from video-tools.js.

const RG_TYPES = [  // [value, flags (any of), proposal, label in the menu]
  ["filler", ["filler_low_wps"], "prune", "Only 'Tack.' / 'Ja.' over silence"],
  ["slides", ["slate_silent"], "prune", "Information slide, nobody talking"],
  ["music", ["music_only"], "prune", "Transcript only says 'Musik'"],
  ["blacknoise", ["black_silent", "noise_silent", "talking_clock"], "prune", "Black / test card / static with no speech, talking clock"],
  ["blackspeech", ["black_with_speech"], "picture", "Black picture, real speech"],
  ["slidespeech", ["slate_with_speech", "noise_with_speech"], "picture", "Slide or broken picture while people talk"],
  ["loop", ["asr_loop"], "keep", "Looping or garbage transcript (text needs repair)"],
  ["lowwps", ["low_wps"], "keep", "Very few words (often short real replies)"],
];
const RG_WORD = { prune: "prune (cut from the video)", picture: "picture only (keep audio and transcript)", keep: "keep" };
let rgText = null, rgList = [], rgGroups = [], rgShown = 0, rgAnchor = -1;
const rgSel = new Set();
const rgMask = (flags) => flags.reduce((m, f) => (bit[f] === undefined ? m : (m | (1 << bit[f])) >>> 0), 0);
const rgType = () => RG_TYPES.find((t) => t[0] === $("rgType").value);

/** Stacks of look-alike chunks (same video, near-identical frame, both checked) or one stack per chunk. */
async function rgGroup() {
  const one = () => rgList.map((i) => ({ rep: i, members: [i] }));
  if (!$("rgStack").checked || !meta.emb || !(await loadEmb())) return one();
  setStatus("");
  const out = [], byDoc = new Map();
  for (const i of rgList) { if (!byDoc.has(P.doc[i])) byDoc.set(P.doc[i], []); byDoc.get(P.doc[i]).push(i); }
  const first = new Map();  // keep the list's order: a stack sits where its first chunk was
  rgList.forEach((i, k) => first.set(i, k));
  for (const list of byDoc.values()) out.push(...collapseLookalikes(list));
  return out.sort((a, b) => first.get(a.rep) - first.get(b.rep));
}
async function rgLoadText() {
  if (rgText) return;
  const d = await (await fetch(V("flagged.json"))).json();
  rgText = new Map(d.idx.map((i, k) => [i, { text: d.text[k], caption: d.caption[k] }]));
}
async function rgFilter() {
  const mask = rgMask(rgType()[1]), unl = $("rgUnl").checked, sort = $("rgSort").value;
  rgList = [];
  for (let i = 0; i < n; i++) if ((P.flags[i] & mask) >>> 0 && !(unl && labelOf[i])) rgList.push(i);
  const len = (i) => P.end[i] - P.start[i];
  if (sort === "random") {  // fixed shuffle: the first cards are a fair sample of the type, and stay put between visits
    let s = 12345; const rnd = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
    const keyOf = new Map(rgList.slice().sort((a, b) => a - b).map((i) => [i, rnd()]));
    rgList.sort((a, b) => keyOf.get(a) - keyOf.get(b));
  } else if (sort === "video") rgList.sort((a, b) => P.doc[a] - P.doc[b] || P.start[a] - P.start[b]);
  else if (sort === "long") rgList.sort((a, b) => len(b) - len(a));
  else if (sort === "words") rgList.sort((a, b) => P.wps[b] - P.wps[a]);  // most speech first = likeliest mistakes
  for (const i of [...rgSel]) if (!rgList.includes(i)) rgSel.delete(i);
  rgGroups = await rgGroup();
  rgShown = 0; rgAnchor = -1;
  $("rgGrid").replaceChildren();
  rgMore(); rgSummary();
}
function rgCard(g) {
  const i = g.rep, m = g.members, gdur = m.reduce((a, j) => a + P.end[j] - P.start[j], 0);
  const d = docs[P.doc[i]], s = P.start[i], e = P.end[i], lab = LABELS[labelOf[i]], t = rgText.get(i) || { text: "", caption: "" };
  const frames = el("div", { className: "gframes" }, ...[0.05, 0.5, 0.95].map((p) =>
    el("img", { loading: "lazy", decoding: "async", alt: "", width: 120, height: 96, src: `/atlas/frame?f=${encodeURIComponent(d.file)}&t=${(s + (e - s) * p).toFixed(1)}` })));
  const play = el("button", { type: "button", className: "gplay", title: "Play this chunk and see the video's timeline" }, "▶ Play");
  play.onclick = (ev) => { ev.stopPropagation(); openPlayer(m.length > 1 ? m.map(chunkItem) : rgList.map(chunkItem), m.length > 1 ? 0 : rgList.indexOf(i)); };
  const texts = m.length > 1 ? [...new Set(m.map((j) => (rgText.get(j) || {}).text || "(no words)"))] : [];
  const card = el("article", { className: "gap rg" + (rgSel.has(i) ? " sel" : "") + (lab ? " l-" + lab : "") }, frames,
    m.length > 1 ? el("div", { className: "rgstack" }, `×${m.length} look-alike chunks in this video · ${fmt(gdur)} in total`) : null,
    el("div", { className: "rgtext" }, m.length > 1 ? texts.slice(0, 6).map((x) => "“" + x + "”").join("  ") + (texts.length > 6 ? " …" : "") : t.text ? "“" + t.text + "”" : "(no words)"),
    el("div", { className: "meta" }, `${d.file.replace(/\.mp4$/, "")} · ${fmt(s)}–${fmt(e)} · ${Math.round(e - s)} s · ${(P.wps[i] / 40).toFixed(1)} words/s`),
    el("div", { className: "meta" }, measuredLine(i) + (lab ? ` · label: ${lab}` : "")), play);
  card.dataset.g = rgGroups.indexOf(g); card.title = d.title + (t.caption ? "\nFirst frame: " + t.caption : "");
  card.onclick = (ev) => {
    const pos = rgGroups.indexOf(g);
    if (ev.shiftKey && rgAnchor >= 0) { const [a, b] = [Math.min(rgAnchor, pos), Math.max(rgAnchor, pos)]; for (let k = a; k <= b; k++) rgGroups[k].members.forEach((j) => rgSel.add(j)); }
    else { const on = rgSel.has(i); m.forEach((j) => (on ? rgSel.delete(j) : rgSel.add(j))); rgAnchor = pos; }
    rgRefresh();
  };
  return card;
}
function rgMore() {
  const next = rgGroups.slice(rgShown, rgShown + 30);
  $("rgGrid").append(...next.map(rgCard));
  rgShown += next.length;
  $("rgMoreBtn").hidden = rgShown >= rgGroups.length;
}
function rgRefresh() {
  for (const c of $("rgGrid").children) {
    const i = rgGroups[+c.dataset.g].rep, lab = LABELS[labelOf[i]];
    c.className = "gap rg" + (rgSel.has(i) ? " sel" : "") + (lab ? " l-" + lab : "");
  }
  rgSummary();
}
function rgSummary() {
  const len = (i) => P.end[i] - P.start[i], [, flags, proposal] = rgType(), mask = rgMask(flags);
  let all = 0, done = 0;
  for (let i = 0; i < n; i++) if ((P.flags[i] & mask) >>> 0) { all++; if (labelOf[i]) done++; }
  const total = rgList.reduce((a, i) => a + len(i), 0), selDur = [...rgSel].reduce((a, i) => a + len(i), 0);
  $("rgCount").textContent = `${num(rgList.length)} chunks` + (rgGroups.length < rgList.length ? ` in ${num(rgGroups.length)} cards` : "") + ` · ${hrs(total)} · decided ${num(done)} of ${num(all)}` + (rgSel.size ? ` — selected ${num(rgSel.size)} (${hrs(selDur)})` : "");
  for (const id of ["rgPrune", "rgPicture", "rgKeep", "rgClear", "rgNone"]) $(id).disabled = rgSel.size === 0;
  $("rgAll").textContent = `Select all ${num(rgList.length)}`;
  $("rgLegend").textContent = `My proposal for this type: ${RG_WORD[proposal]}. Each card shows three frames (start, middle, end of the chunk) and its transcript. ` +
    "Click cards to select them (Shift-click for a run), then choose what happens to them. Nothing is removed from the videos.";
}

onReady(() => {
  const sel = $("rgType");
  for (const [v, flags, , text] of RG_TYPES) {
    const mask = rgMask(flags); let c = 0;
    for (let i = 0; i < n; i++) if ((P.flags[i] & mask) >>> 0) c++;
    sel.append(el("option", { value: v }, `${text} (${num(c)})`));
  }
  const allMask = rgMask(RG_TYPES.flatMap((t) => t[1])); let total = 0;
  for (let i = 0; i < n; i++) if ((P.flags[i] & allMask) >>> 0) total++;
  $("tabReview").textContent = `Flagged chunks (${num(total)})`;
  for (const id of ["rgType", "rgSort", "rgUnl", "rgStack"]) $(id).addEventListener("change", () => { if (id === "rgType") rgSel.clear(); rgFilter(); });
  $("rgMoreBtn").onclick = rgMore;
  new IntersectionObserver((en) => { if (en[0].isIntersecting && currentView === "review" && rgText) rgMore(); }, { root: $("rgScroll"), rootMargin: "600px" }).observe($("rgMoreBtn"));
  $("rgAll").onclick = () => { rgList.forEach((i) => rgSel.add(i)); rgRefresh(); };
  $("rgNone").onclick = () => { rgSel.clear(); rgRefresh(); };
  const labelSel = async (l) => { const items = [...rgSel].map(chunkItem); if (await setLabels(items, l, "flagged: " + rgType()[0])) rgSel.clear(); rgRefresh(); };
  $("rgPrune").onclick = () => labelSel("prune"); $("rgPicture").onclick = () => labelSel("picture");
  $("rgKeep").onclick = () => labelSel("keep"); $("rgClear").onclick = () => labelSel("clear");
  views.review = { el: $("reviewView"), show: async () => { await rgLoadText(); if (!$("rgGrid").children.length) await rgFilter(); } };
  onLabelsChanged(() => {
    if (currentView !== "review") { $("rgGrid").replaceChildren(); return; }  // rebuilt when shown again
    if ($("rgUnl").checked) rgFilter(); else rgRefresh();
  });
});
