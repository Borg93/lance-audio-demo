# EG2 static demo — handoff to the local session

Branch `eg2-static` (one patch). Read `docs/EG2_STATIC.md` for the full blueprint.

## Decisions already made (don't relitigate)

- **Browser-only demo, no backend.** Lance is build input only; the browser loads static files.
- **EmbeddingGemma 2** for the demo (official transformers.js ONNX build, text encoder ~170 MB q4).
  Qwen3-VL columns stay for the server app / Atlas / topics — untouched.
- **New embeddings required**: query and corpus must share a model. Output tables
  `eg2_text.lance`, `eg2_clip.lance`, `eg2_audio.lance` (one per modality, each resumable).
- **Fusion = weighted RRF** over legs `text 1.0, bm25 1.0, audio 0.5, clip 0.5`; never mix raw
  cosines across modalities (modality gap). **No caption vectors** (they duplicate the frame
  vector); captions may go into BM25 text only.
- **Export**: 256-d Matryoshka truncation + re-normalise, int8 with per-row scale.
- **BM25**: MiniSearch + Snowball Swedish; identical `processTerm` in builder and browser.
- **Quality filter before embedding**: ffmpeg `blackdetect` + `silencedetect` → `keep` flag.

## Status

| Piece | State |
|---|---|
| `runners/eg2/embed.py` | tested with a **fake** model + real ffmpeg (resume per modality, short/missing media, wav/clip prep). **Not yet run with the real EG2 model.** |
| `scripts/eg2/export_static.py` | tested on synthetic Lance (alignment, NULL→zeros, int8/f16, `--keep-only`, `--limit-docs`) |
| `scripts/eg2/build_bm25.mjs` | tested (Swedish stemming matches `försvarets`→`försvaret`) |
| `scripts/eg2/detect_quality.py` | tested on a generated video with known black/silent spans |
| `web/eg2/search.js` | written, **not run in a browser yet** |

## Next steps, in order

1. `make eg2-quality EG2_LIMIT_DOCS=3` → eyeball intervals, tune `--pix-th` / `--noise-db`.
2. `make eg2-quality`
3. `make eg2-smoke` — must pass with the real model.
4. `make eg2-embed EG2_LIMIT_DOCS=1` → confirm `eg2_clip` / `eg2_audio` rows exist
   (verifies the `{"video": path}` / `{"audio": path}` input forms), then `EG2_LIMIT_DOCS=10`
   to read vectors/s + ETA.
5. `make eg2-embed EG2_MODALITIES=text` → `make eg2-export` → `make eg2-bm25`.
6. Build a minimal Svelte page in `web/eg2/` around `search.js` (Web Worker, video player seeks
   to `start`, `snippet()` for transcript text). Check: ~20 queries, browser top-10 vs a Python
   run of the same queries (bf16 corpus vs q4 ONNX query drift).
7. Overnight: `make eg2-embed EG2_MODALITIES=audio,clip`.

## Open / not built yet

- Ad removal: near-duplicate clusters across docs on existing Qwen vectors (cos > 0.95, ≥3
  other docs) → label clusters in the atlas → logistic-regression probe → review lowest
  confidence. Fold result into `keep`.
- Whisper hallucination over silence: chunks with `silence_frac` ≈ 1 but non-empty text.
- `--clip-fps` (0.5 fps halves clip time); overlap ffmpeg cuts with GPU encode.
- Weights in `search.js` are guesses — tune with labeled queries (nDCG@10).

## Paste-ready prompt

```
/goal Finish the EG2 browser-only demo on branch eg2-static. Read docs/EG2_HANDOFF.md and
docs/EG2_STATIC.md first; the decisions there are settled. Run the next steps in order,
stop after step 4 and report the real vectors/s, ETA, and whether clip/audio rows were
written. Don't change the Qwen pipeline.
```
