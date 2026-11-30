// Build the browser BM25 index from bm25_docs.jsonl (written by export_static.py).
//
// The SAME tokenize/processTerm lives in web/eg2/search.js — index and query must
// stem identically or Swedish words won't match. Run:
//   cd scripts/eg2 && npm i minisearch snowball-stemmers && node build_bm25.mjs ../../web/eg2/public/data
import fs from "node:fs";
import readline from "node:readline";
import MiniSearch from "minisearch";
import { newStemmer } from "snowball-stemmers";

const dir = process.argv[2] ?? "web/eg2/public/data";
const sv = newStemmer("swedish");
export const processTerm = (t) => (t.length < 2 ? null : sv.stem(t.toLowerCase()));

const ms = new MiniSearch({ fields: ["text"], storeFields: [], processTerm });
const rl = readline.createInterface({ input: fs.createReadStream(`${dir}/bm25_docs.jsonl`) });
let batch = [];
for await (const line of rl) {
  batch.push(JSON.parse(line));
  if (batch.length === 5000) { ms.addAll(batch); batch = []; }
}
ms.addAll(batch);
fs.writeFileSync(`${dir}/bm25.json`, JSON.stringify(ms));
console.log(`bm25: ${ms.documentCount} docs → ${(fs.statSync(`${dir}/bm25.json`).size / 1e6).toFixed(1)} MB`);
