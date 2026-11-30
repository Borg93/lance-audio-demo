# EmbeddingGemma 2 static WebGPU demo — blueprint

Browser-only search over the press-conference corpus: **no backend**. Lance is the
build input; the browser downloads plain files and the EG2 text encoder, embeds the
query on WebGPU, and searches locally.

```
transcripts_v2.lance/chunks.lance ──► runners/eg2/embed.py ──► eg2_text / eg2_clip / eg2_audio .lance
                                                                    │
                     scripts/eg2/export_static.py ◄─────────────────┘
                                │
   web/eg2/public/data/  meta.json · rows.json · {text,clip,audio}.i8(+scale) · text/*.json · bm25_docs.jsonl
                                │
                     scripts/eg2/build_bm25.mjs ──► bm25.json
                                │
                     web/eg2/search.js (Web Worker): EG2 query → dot products + BM25 → weighted RRF
```

## Why new embeddings

Query and corpus must come from the **same model**. The browser runs EG2
(`onnx-community/embeddinggemma-2-ONNX`, text-only ~270M params, q4), so the corpus
needs EG2 vectors. The Qwen3-VL columns stay untouched and keep powering the server
app, Atlas, and topics.

## Files

| File | Env | Role |
|---|---|---|
| `runners/eg2/pyproject.toml` | own (sentence-transformers, transformers ≥5) | runner env, like `topics`/`voiceprint` |
| `runners/eg2/embed.py` | runner | per doc: text → `eg2_text`, 16 kHz wav slice → `eg2_audio`, low-res mp4 clip → `eg2_clip`; appends to one table per modality (`eg2_text.lance`, …); each resumes independently; prints chunks/s + ETA |
| `scripts/eg2/detect_quality.py` | ratch | ffmpeg `blackdetect` + `silencedetect` per video → `black_frac`, `silence_frac`, `keep` per chunk in `chunk_quality.lance`; embed/export honour it via `--keep-only` (`EG2_KEEP_ONLY=1` default) |
| `scripts/eg2/export_static.py` | ratch | key-join, truncate 768→`--dim`, re-normalise, int8 (per-row scale) or f16, rows/meta/text shards, BM25 input |
| `scripts/eg2/build_bm25.mjs` | node | MiniSearch + Snowball Swedish stemmer → `bm25.json` |
| `web/eg2/search.js` | browser | load files + model, `search(q)` → hits with `{media, start, end}`, `snippet(hit)` lazy text |

## Run

```bash
make eg2-quality EG2_LIMIT_DOCS=3               # tune black/silence thresholds on a few videos
make eg2-quality                                # chunk_quality.lance (keep flag), CPU only
make eg2-smoke                                  # model loads; Swedish relevant > irrelevant
make eg2-embed EG2_LIMIT_DOCS=10                # benchmark → read chunks/s and ETA in the log
make eg2-embed EG2_MODALITIES=text              # demo usable after this (fast)
make eg2-embed EG2_MODALITIES=audio,clip       # add media later — text is not redone
make eg2-export EG2_MEDIA_BASE=https://…/videos/
make eg2-bm25
```

Resume is per modality: a chunk is skipped for `clip` only if `eg2_clip.lance` already
has it. Chunks shorter than 1 s (or with a missing source file) never get media vectors
and are simply retried cheaply on the next run.

## Embedding choices

- Document text: `title: {namn} | text: {chunk}` · query: `task: search result | query: {q}`
- Media gets **no** prefix. Spans shorter than 1 s → NULL (exported as zeros, never ranked).
- bf16 on GPU, fp32 on CPU — **never fp16** (model card: NaN/silent garbage).
- Store 768-d; truncate at export (256 ≈ lossless per the card; 128 hurts multimodal).

## Browser budget at 145k chunks

| Export | Per leg | 3 legs |
|---|---|---|
| int8, 256-d (default) | ~38 MB | ~115 MB |
| int8, 128-d | ~19 MB | ~57 MB |
| f16, 256-d | ~74 MB | ~222 MB |

Plus `rows.json` (~4 MB), `bm25.json` (measure — likely tens of MB at this size),
model q4 ~170 MB (cached after first visit). Brute-force search over 3 legs ≈ 110M
multiply-adds per query — a few hundred ms in a worker. If too heavy: `--limit-docs`
for a subset demo, drop a leg, or move `topk` into a WGSL compute shader.

## Fusion

Weighted RRF (`W` in `search.js`): text 1.0, bm25 1.0, audio 0.5, clip 0.5. Captions
are not a vector leg (they duplicate the frame vector); if wanted, add caption text
to `bm25_docs.jsonl`. Tune weights on labeled queries (nDCG@10).

## Verify before trusting

- `eg2-smoke` passes.
- Corpus embedded server-side (PyTorch bf16) vs queries in browser (ONNX q4) — spot-check
  ~20 queries: browser top-10 vs a Python run of the same queries. Large drift → embed the
  corpus with the same ONNX model (Node) instead.
- Media inputs use the documented `{"video": path}` / `{"audio": path}` forms; check the
  first `EG2_LIMIT_DOCS=1` run produces non-NULL `eg2_clip`/`eg2_audio`.
