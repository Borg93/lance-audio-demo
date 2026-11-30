"""Export ``chunks`` + ``eg2_{text,clip,audio}`` → static files for the browser-only demo.

Output (``--out``, e.g. ``web/eg2/public/data``)::

    meta.json            {count, dim, quant, legs, docs:[{id, title, media}]}
    rows.json            {doc:[…], start:[…], end:[…]}   row i ↔ vector row i
    {leg}.i8 + {leg}.scale.f32   (quant=int8, default)  or  {leg}.f16 (quant=f16)
    text/{doc_idx}.json  [chunk texts]  — lazy-loaded for result snippets
    bm25_docs.jsonl      {id, text}     — input to build_bm25.mjs

Vectors: first ``--dim`` of the 768 EG2 dims, re-normalised (Matryoshka). int8
uses a per-row scale (q·x ≈ scale_i · (q·x8_i)); NULL vectors export as zeros
(score 0 → never in a leg's top-k).

Run in ratch's env::

    uv run python scripts/eg2/export_static.py --db transcripts_v2.lance --out web/eg2/public/data \
        --media-base https://huggingface.co/buckets/<you>/videos/resolve/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

KEYS = ["doc_id", "speech_id", "chunk_id"]
LEGS = ("text", "clip", "frame", "audio")


def vectors(arr: pa.FixedSizeListArray, dim: int) -> np.ndarray:
    out = np.zeros((len(arr), dim), dtype=np.float32)
    valid = arr.is_valid().to_numpy(zero_copy_only=False)
    if valid.any():
        flat = arr.filter(arr.is_valid()).flatten().to_numpy().reshape(-1, 768)[:, :dim].copy()
        flat /= np.linalg.norm(flat, axis=1, keepdims=True).clip(1e-12)
        out[valid] = flat
    return out


def write_leg(v: np.ndarray, out: Path, leg: str, quant: str) -> int:
    if quant == "f16":
        v.astype("<f2").tofile(out / f"{leg}.f16")
        return v.nbytes // 2
    scale = (np.abs(v).max(axis=1) / 127.0).clip(1e-12).astype("<f4")
    np.round(v / scale[:, None]).astype(np.int8).tofile(out / f"{leg}.i8")
    scale.tofile(out / f"{leg}.scale.f32")
    return v.size + scale.nbytes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dim", type=int, default=256, choices=[128, 256, 512, 768])
    p.add_argument("--quant", default="int8", choices=["int8", "f16"])
    p.add_argument("--legs", default="text,clip,audio")
    p.add_argument("--media-base", default="", help="URL prefix for videos; basename(audio_path) is appended")
    p.add_argument("--limit-docs", type=int, default=None, help="export a subset (smaller demo)")
    p.add_argument("--keep-only", action="store_true", help="drop chunks with keep=False in chunk_quality.lance")
    p.add_argument("--spans", type=Path, default=None,
                   help="uploaded.jsonl from scripts/quality/make_hls.py: drop chunks that start in a pruned run, "
                        "write times on the pruned HLS playlist, and point media at <media-base><stem>/index.m3u8")
    p.add_argument("--drop-junk", action="store_true",
                   help="drop chunks with keep=False in chunk_signals.lance (filler such as 'Tack.', 'Musik', slides with no speech)")
    args = p.parse_args()
    spans: dict[str, list[list[float]]] = {}
    if args.spans:
        for line in args.spans.read_text().splitlines():
            r = json.loads(line)
            spans[r["file"]] = r["spans"]  # [original_start, original_end, playlist_start]
    legs = [l for l in args.legs.split(",") if l in LEGS]

    cols = [*KEYS, "audio_path", "start", "end", "text"]
    cds = lance.dataset(str(args.db / "chunks.lance"))
    if "namn" in cds.schema.names:
        cols.append("namn")
    chunks = cds.to_table(columns=cols)
    # One table per modality (runners/eg2/embed.py). Arrow's hash join can't carry
    # fixed-size-list columns → align by key index. Rows = chunks that have the
    # first leg (text by default); other legs missing for a chunk → zeros.
    chunks = chunks.sort_by([(k, "ascending") for k in KEYS])
    ckeys = list(zip(*(chunks[c].to_pylist() for c in KEYS), strict=True))
    leg_tables, leg_pos = {}, {}
    for leg in legs:
        lt = lance.dataset(str(args.db / f"eg2_{leg}.lance")).to_table(columns=[*KEYS, f"eg2_{leg}"])
        leg_tables[leg] = lt
        leg_pos[leg] = {k: i for i, k in enumerate(zip(*(lt[c].to_pylist() for c in KEYS), strict=True))}
    keep = None
    if args.keep_only:
        q = lance.dataset(str(args.db / "chunk_quality.lance")).to_table(columns=[*KEYS, "keep"])
        keep = set(zip(*(q.filter(q["keep"])[k].to_pylist() for k in KEYS), strict=True))
    if args.drop_junk:
        q = lance.dataset(str(args.db / "chunk_signals.lance")).to_table(columns=["doc_id", "chunk_id", "keep"])
        junk = set(zip(*(q.filter(pc.invert(q["keep"]))[k].to_pylist() for k in ("doc_id", "chunk_id")), strict=True))
        ok = {k for k in ckeys if (k[0], k[2]) not in junk}
        keep = ok if keep is None else keep & ok

    def span_of(f: str, s: float):
        return next((sp for sp in spans.get(Path(f).name, []) if sp[0] <= s < sp[1]), None)

    c_path, c_start = chunks["audio_path"].to_pylist(), chunks["start"].to_pylist()
    have = [i for i, k in enumerate(ckeys) if k in leg_pos[legs[0]] and (keep is None or k in keep)
            and (not args.spans or span_of(c_path[i], c_start[i]) is not None)]
    t = chunks.take(have)
    aligned = {}
    for leg in legs:
        vec = leg_tables[leg][f"eg2_{leg}"].combine_chunks()
        idx = pa.array([leg_pos[leg].get(ckeys[i]) for i in have], type=pa.int64())
        aligned[leg] = vec.take(idx)  # null index → null vector → zeros at export

    doc_ids = list(dict.fromkeys(t["doc_id"].to_pylist()))
    if args.limit_docs:
        doc_ids = doc_ids[: args.limit_docs]
        mask = pc.is_in(t["doc_id"], pa.array(doc_ids))
        t = t.filter(mask)
        aligned = {leg: a.filter(mask) for leg, a in aligned.items()}
    doc_idx = {d: i for i, d in enumerate(doc_ids)}

    out = args.out
    (out / "text").mkdir(parents=True, exist_ok=True)

    # docs + rows
    first = {}
    for i, d in enumerate(t["doc_id"].to_pylist()):
        first.setdefault(d, i)
    names = t["namn"].to_pylist() if "namn" in t.column_names else [None] * t.num_rows
    paths = t["audio_path"].to_pylist()
    def media(f: str) -> str:
        return f"{args.media_base}{Path(f).stem}/index.m3u8" if args.spans else f"{args.media_base}{Path(f).name}"

    docs = [{"id": d, "title": names[first[d]] or d, "media": media(paths[first[d]])} for d in doc_ids]
    starts, ends = t["start"].to_pylist(), t["end"].to_pylist()
    rows = {"doc": [doc_idx[d] for d in t["doc_id"].to_pylist()], "c": t["chunk_id"].to_pylist()}  # c: stable chunk id (names the preview clip)
    if args.spans:  # start/end = time on the pruned playlist (what the player seeks to); o = original video time
        ps, pe = [], []
        for f, s, e in zip(paths, starts, ends, strict=True):
            a, b, c = span_of(f, s)
            ps.append(round(s - a + c, 2)); pe.append(round(min(e, b) - a + c, 2))
        rows |= {"start": ps, "end": pe, "o": [round(x, 2) for x in starts]}
    else:
        rows |= {"start": [round(x, 2) for x in starts], "end": [round(x, 2) for x in ends]}
    (out / "rows.json").write_text(json.dumps(rows, separators=(",", ":")))

    # lazy text shards + bm25 input
    texts = t["text"].to_pylist()
    by_doc: dict[int, list[str]] = {}
    with open(out / "bm25_docs.jsonl", "w", encoding="utf-8") as f:
        for i, (d, txt) in enumerate(zip(rows["doc"], texts, strict=True)):
            by_doc.setdefault(d, []).append(txt or "")
            f.write(json.dumps({"id": i, "text": txt or ""}, ensure_ascii=False) + "\n")
    for d, lst in by_doc.items():
        (out / "text" / f"{d}.json").write_text(json.dumps(lst, ensure_ascii=False))

    # vectors
    sizes = {}
    for leg in legs:
        sizes[leg] = write_leg(vectors(aligned[leg], args.dim), out, leg, args.quant)

    meta = {"count": t.num_rows, "dim": args.dim, "quant": args.quant, "legs": legs,
            "model": "onnx-community/embeddinggemma-2-ONNX",
            "query_prefix": "task: search result | query: ", "docs": docs}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    mb = {k: round(v / 1e6, 1) for k, v in sizes.items()}
    print(f"exported {t.num_rows} chunks / {len(docs)} docs → {out}  vector MB: {mb}")


if __name__ == "__main__":
    main()
