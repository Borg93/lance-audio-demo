// Browser-only search over the static export (run inside a Web Worker).
//   npm i @huggingface/transformers minisearch snowball-stemmers
import { AutoConfig, AutoModel, AutoTokenizer } from "@huggingface/transformers";
import MiniSearch from "minisearch";
import { newStemmer } from "snowball-stemmers";

const DATA = "data";
const W = { text: 1.0, bm25: 1.0, audio: 0.5, clip: 0.5 }; // tune on labeled queries
const K = 50, RRF_K = 60;

let meta, rows, legs = {}, bm25, model, tok;
const sv = newStemmer("swedish");
const processTerm = (t) => (t.length < 2 ? null : sv.stem(t.toLowerCase())); // same as build_bm25.mjs

const bin = async (f, T) => new T(await (await fetch(`${DATA}/${f}`)).arrayBuffer());

export async function init() {
  meta = await (await fetch(`${DATA}/meta.json`)).json();
  rows = await (await fetch(`${DATA}/rows.json`)).json();
  for (const leg of meta.legs) {
    legs[leg] = meta.quant === "int8"
      ? { v: await bin(`${leg}.i8`, Int8Array), s: await bin(`${leg}.scale.f32`, Float32Array) }
      : { v: await bin(`${leg}.f16`, Float16Array), s: null };
  }
  bm25 = MiniSearch.loadJSON(await (await fetch(`${DATA}/bm25.json`)).text(), { fields: ["text"], processTerm });

  const config = await AutoConfig.from_pretrained(meta.model);
  config.vision_config = config.audio_config = null; // text-only encoder (~270M)
  model = await AutoModel.from_pretrained(meta.model, { config, device: "webgpu", dtype: "q4" });
  tok = await AutoTokenizer.from_pretrained(meta.model);
}

async function embedQuery(q) {
  const { sentence_embedding } = await model(await tok([meta.query_prefix + q]));
  return sentence_embedding.slice(null, [0, meta.dim]).normalize(2, -1).data; // Float32Array(dim)
}

function topk({ v, s }, q) {
  const D = meta.dim, n = meta.count, best = [];
  for (let i = 0; i < n; i++) {
    let d = 0;
    for (let j = 0, o = i * D; j < D; j++) d += q[j] * v[o + j];
    if (s) d *= s[i];
    if (best.length < K) { best.push([d, i]); if (best.length === K) best.sort((a, b) => a[0] - b[0]); }
    else if (d > best[0][0]) { best[0] = [d, i]; best.sort((a, b) => a[0] - b[0]); }
  }
  return best.sort((a, b) => b[0] - a[0]).map(([, i]) => i);
}

export async function search(query, n = 20) {
  const q = await embedQuery(query);
  const lists = Object.fromEntries(meta.legs.map((leg) => [leg, topk(legs[leg], q)]));
  lists.bm25 = bm25.search(query).slice(0, K).map((h) => h.id);

  const score = new Map();
  for (const [leg, ids] of Object.entries(lists))
    ids.forEach((id, r) => score.set(id, (score.get(id) ?? 0) + (W[leg] ?? 0) / (RRF_K + r)));

  return [...score].sort((a, b) => b[1] - a[1]).slice(0, n).map(([i, sc]) => {
    const doc = meta.docs[rows.doc[i]];
    return { row: i, score: sc, doc: doc.id, title: doc.title, media: doc.media,
             start: rows.start[i], end: rows.end[i] };   // player: video.currentTime = start
  });
}

const textCache = new Map();
export async function snippet(hit) {          // lazy transcript text for one result
  const d = rows.doc[hit.row];
  if (!textCache.has(d)) textCache.set(d, await (await fetch(`${DATA}/text/${d}.json`)).json());
  const first = rows.doc.indexOf(d);
  return textCache.get(d)[hit.row - first];
}
