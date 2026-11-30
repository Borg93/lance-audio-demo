"use strict";
// Two ways to turn one confirmed junk pattern into a bulk selection:
//   · Select by rule  — flags, measured black / still / below −60 dB share, words per second, alignment score, video title
//   · Find similar    — frames that look like the current selection (frame embedding, reduced to 128-d int8)

// ── select by rule ───────────────────────────────────────────────────────────
const ruleFlags = new Set();
function ruleState() {
  const titleQ = $("rTitle").value.trim().toLowerCase();
  let docSet = null;
  if (titleQ) { docSet = new Set(); docs.forEach((d, i) => { if ((d.title + " " + d.file).toLowerCase().includes(titleQ)) docSet.add(i); }); }
  let mask = 0;
  for (const f of ruleFlags) mask |= 1 << bit[f];
  const r = { mask: mask >>> 0, black: +$("rBlack").value, still: +$("rStill").value, silent: +$("rSilent").value,
    wps: +$("rWps").value, align: +$("rAlign").value, docSet, unl: $("rUnlabelled").checked, within: $("rWithin").checked };
  r.wpsOn = r.wps < +$("rWps").max; r.alignOn = r.align < +$("rAlign").max;
  r.any = r.mask !== 0 || r.black > 0 || r.still > 0 || r.silent > 0 || r.wpsOn || r.alignOn || docSet !== null || r.unl || r.within;
  return r;
}
function ruleMatches(r) {
  const out = [], needMeasured = r.black > 0 || r.still > 0 || r.silent > 0;
  const k = SHARE_MAX / 100, b = r.black * k, st = r.still * k, si = r.silent * k, wps = r.wps * 40, al = r.align * 254;
  for (let i = 0; i < n; i++) {
    if (r.mask && (P.flags[i] & r.mask) === 0) continue;
    if (needMeasured && (S[i * 5] === 255 || S[i * 5] < b || S[i * 5 + 1] < st || S[i * 5 + 2] < si)) continue;
    if (r.wpsOn && P.wps[i] > wps) continue;
    if (r.alignOn && (P.ascore[i] === 255 || P.ascore[i] > al)) continue;
    if (r.docSet && !r.docSet.has(P.doc[i])) continue;
    if (r.unl && labelOf[i]) continue;
    if (r.within && !sel[i]) continue;
    out.push(i);
  }
  return out;
}
function ruleText(r) {
  const p = [];
  if (ruleFlags.size) p.push("flag " + [...ruleFlags].join(" or "));
  if (r.black) p.push(`black ≥ ${r.black}%`); if (r.still) p.push(`still ≥ ${r.still}%`); if (r.silent) p.push(`below −60 dB ≥ ${r.silent}%`);
  if (r.wpsOn) p.push(`≤ ${r.wps} words/s`); if (r.alignOn) p.push(`alignment ≤ ${r.align}`);
  if (r.docSet) p.push(`title has “${$("rTitle").value.trim()}”`); if (r.unl) p.push("unlabelled"); if (r.within) p.push("within selection");
  return "rule: " + p.join(", ");
}
let ruleTimer = 0;
function ruleUpdate() {
  $("rBlackV").textContent = +$("rBlack").value ? $("rBlack").value + "%" : "any";
  $("rStillV").textContent = +$("rStill").value ? $("rStill").value + "%" : "any";
  $("rSilentV").textContent = +$("rSilent").value ? $("rSilent").value + "%" : "any";
  const r = ruleState();
  $("rWpsV").textContent = r.wpsOn ? r.wps.toFixed(1) : "any";
  $("rAlignV").textContent = r.alignOn ? r.align.toFixed(2) : "any";
  $("rSelect").disabled = $("rAdd").disabled = !r.any;
  cancelAnimationFrame(ruleTimer);
  ruleTimer = requestAnimationFrame(() => {
    if (!r.any) { $("ruleCount").textContent = "set at least one condition"; return; }
    const m = ruleMatches(r); let dur = 0; const vids = new Set();
    for (const i of m) { dur += P.end[i] - P.start[i]; vids.add(P.doc[i]); }
    $("ruleCount").textContent = `${num(m.length)} chunks · ${hrs(dur)} · ${num(vids.size)} videos`;
  });
}
function ruleApply(mode) { const r = ruleState(); if (r.any) setSelection(ruleMatches(r), mode, ruleText(r)); }

// ── find similar ─────────────────────────────────────────────────────────────
let emb = null, embNorm = null, sim = null;  // sim: { order: Uint32Array (most similar first), score: Float32Array aligned with order }
async function loadEmb() {
  if (emb) return true;
  if (!meta.emb) { setStatus("The similarity index has not been built (build_atlas_tool.py --emb-only)."); return false; }
  setStatus("Loading the similarity index (19 MB, once)…");
  const D = meta.emb.dim;
  emb = new Int8Array(await (await fetch(V("emb.bin"))).arrayBuffer());
  embNorm = new Float32Array(n);
  for (let i = 0, o = 0; i < n; i++) { let s = 0; for (let d = 0; d < D; d++, o++) s += emb[o] * emb[o]; embNorm[i] = Math.sqrt(s) || 1; }
  return true;
}
/** Up to k exemplars that cover the selection's variety: farthest-point sampling on cosine similarity. */
function pickExemplars(idx, k) {
  const D = meta.emb.dim, pool = idx.length <= 400 ? idx.slice() : shuffle(idx.slice(), mulberry(idx.length)).slice(0, 400);
  const cos = (a, b) => { let s = 0; for (let d = 0, oa = a * D, ob = b * D; d < D; d++) s += emb[oa + d] * emb[ob + d]; return s / (embNorm[a] * embNorm[b]); };
  const chosen = [pool[0]], best = pool.map((p) => cos(p, pool[0]));  // best = similarity to the nearest chosen exemplar
  while (chosen.length < Math.min(k, pool.length)) {
    let far = -1, low = 2;
    for (let j = 0; j < pool.length; j++) if (best[j] < low) { low = best[j]; far = j; }
    if (far < 0 || low > 0.97) break;  // everything left is a near-duplicate of an exemplar already
    chosen.push(pool[far]);
    for (let j = 0; j < pool.length; j++) best[j] = Math.max(best[j], cos(pool[j], pool[far]));
  }
  return chosen;
}
async function findSimilar() {
  if (!selList.length || !(await loadEmb())) return;
  setStatus("Comparing frames…");
  await new Promise((r) => setTimeout(r, 0));  // let the status paint
  const D = meta.emb.dim, ex = pickExemplars(selList, 8), score = new Float32Array(n).fill(-1);
  for (const e of ex) {
    const q = new Float32Array(D); for (let d = 0; d < D; d++) q[d] = emb[e * D + d] / embNorm[e];
    for (let i = 0, o = 0; i < n; i++, o += D) {
      let s = 0; for (let d = 0; d < D; d++) s += emb[o + d] * q[d];
      s /= embNorm[i]; if (s > score[i]) score[i] = s;
    }
  }
  const cand = [];
  for (let i = 0; i < n; i++) if (!sel[i] && score[i] >= 0.7) cand.push(i);
  cand.sort((a, b) => score[b] - score[a]);
  sim = { order: Uint32Array.from(cand), score: Float32Array.from(cand, (i) => score[i]), exemplars: ex.length, from: selSource };
  $("simBox").hidden = false;
  setStatus(`Compared ${num(n)} frames with ${ex.length} example${ex.length > 1 ? "s" : ""} from the selection.`);
  simUpdate();
}
function simCount(thr) {  // candidates are sorted by score, descending → binary search
  let lo = 0, hi = sim.score.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (sim.score[mid] >= thr) lo = mid + 1; else hi = mid; }
  return lo;
}
function simUpdate() {
  if (!sim) return;
  const thr = +$("simThr").value, c = simCount(thr), top = sim.order.subarray(0, c);
  let dur = 0; const vids = new Set();
  for (const i of top) { dur += P.end[i] - P.start[i]; vids.add(P.doc[i]); }
  $("simThrV").textContent = thr.toFixed(3);
  $("simCount").textContent = `${num(c)} more chunks · ${hrs(dur)} · ${num(vids.size)} videos`;
  $("simAdd").disabled = c === 0; $("simAdd").textContent = c ? `Add ${num(c)} to the selection` : "Nothing above the threshold";
  const cell = (i, k, list) => { const t = thumbEl(i, 80); t.title = `similarity ${sim.score[k].toFixed(3)} · ${docs[P.doc[i]].file} ${fmt(P.start[i])}`;
    t.onclick = () => openPlayer(Array.from(list, (p) => chunkItem(p)), list.indexOf(i)); return t; };
  const first = sim.order.subarray(0, Math.min(8, c)), edge = sim.order.subarray(Math.max(0, c - 8), c);
  $("simTop").replaceChildren(...Array.from(first, (i, k) => cell(i, k, first)));
  $("simEdge").replaceChildren(...Array.from(edge, (i, k) => cell(i, Math.max(0, c - 8) + k, edge)));
  setCandidates(top); legend();
}
function simClose() { sim = null; $("simBox").hidden = true; setCandidates(new Uint32Array(0)); legend(); }

onReady(() => {
  const chips = $("ruleFlags");
  for (const f of meta.flags) {
    const b = el("button", { type: "button", className: "chip", title: "Match chunks with this flag" }, f);
    b.setAttribute("aria-pressed", "false");
    b.onclick = () => { ruleFlags.has(f) ? ruleFlags.delete(f) : ruleFlags.add(f); b.setAttribute("aria-pressed", String(ruleFlags.has(f))); ruleUpdate(); };
    chips.append(b);
  }
  for (const id of ["rBlack", "rStill", "rSilent", "rWps", "rAlign", "rTitle", "rUnlabelled", "rWithin"]) $(id).addEventListener("input", ruleUpdate);
  $("rSelect").onclick = () => ruleApply("replace");
  $("rAdd").onclick = () => ruleApply("add");
  $("rReset").onclick = () => {
    ruleFlags.clear(); chips.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    for (const id of ["rBlack", "rStill", "rSilent"]) $(id).value = 0;
    $("rWps").value = $("rWps").max; $("rAlign").value = $("rAlign").max; $("rTitle").value = ""; $("rUnlabelled").checked = $("rWithin").checked = false;
    ruleUpdate();
  };
  $("bSimilar").onclick = findSimilar;
  $("simThr").addEventListener("input", simUpdate);
  $("simAdd").onclick = () => { const c = simCount(+$("simThr").value), thr = (+$("simThr").value).toFixed(3); const top = Array.from(sim.order.subarray(0, c));
    simClose(); setSelection(top, "add", `similar ≥ ${thr}`); };
  $("simClose").onclick = simClose;
  selectionListeners.push(() => { if (sim) simClose(); ruleUpdate(); });
  onLabelsChanged(ruleUpdate);
  ruleUpdate();
});
