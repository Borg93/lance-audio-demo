"""EmbeddingGemma 2 → ``eg2_{text,clip,audio}.lance`` (one table per modality).

Why separate tables (not ``add_columns`` on ``chunks``): same reason as
``chunk_frames`` / ``speaker_turns`` — we never ``merge_insert`` against the wide
``chunks`` schema. Rows are appended per document, keyed by
``(doc_id, speech_id, chunk_id)``. One table per modality means each one resumes
independently: run ``--modalities text`` today, add ``clip,audio`` tomorrow.

Each table holds ``keys + vector`` (768-d float32, L2-normalised; truncate at export):

* ``eg2_text``  — ``"title: {namn} | text: {chunk text}"`` (EG2 document prefix)
* ``eg2_clip``  — the chunk's video span as a short low-res mp4 (model samples 1 fps)
* ``eg2_audio`` — the chunk's audio span, 16 kHz mono wav
* ``eg2_frame`` — the chunk's single stored picture from ``chunk_frames`` (cheap stand-in for ``clip``)

Run (own env, ratch importable from the repo root)::

    uv run --project runners/eg2 --with-editable . \
        python -m runners.eg2.embed --db transcripts_v2.lance --audio-root input/sv --smoke
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from ratch.ingest.audio import resolve_source
from ratch.modalities.av.wav import TARGET_SAMPLE_RATE, extract_wav_16k_mono

logger = logging.getLogger("eg2")

MODEL_ID = "google/embeddinggemma-2"
DIM = 768
KEYS = ["doc_id", "speech_id", "chunk_id"]
MODALITIES = ("text", "clip", "audio", "frame")
MIN_MEDIA_S = 1.0  # shorter spans carry no usable audio/visual signal → NULL
VEC = pa.list_(pa.float32(), DIM)

def out_schema(modality: str) -> pa.Schema:
    return pa.schema(
        [
            pa.field("doc_id", pa.string(), nullable=False),
            pa.field("speech_id", pa.int32(), nullable=False),
            pa.field("chunk_id", pa.int32(), nullable=False),
            pa.field(f"eg2_{modality}", VEC, nullable=False),
        ]
    )


# ───────────────────────────── model ─────────────────────────────


def load_model(modalities: set[str]):
    import torch
    from sentence_transformers import SentenceTransformer

    # bf16 or fp32 only — the model card: fp16 overflows (NaN / silent garbage).
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    config_kwargs: dict = {}
    if not ({"clip", "frame"} & modalities):
        config_kwargs["vision_config"] = None
    if "audio" not in modalities:
        config_kwargs["audio_config"] = None
    logger.info("loading %s (%s, encoders: %s)", MODEL_ID, dtype, sorted(modalities))
    return SentenceTransformer(MODEL_ID, model_kwargs={"torch_dtype": dtype}, config_kwargs=config_kwargs)


def encode(model, inputs: list, batch_size: int) -> np.ndarray:
    vecs = model.encode(
        inputs,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    vecs = np.asarray(vecs, dtype=np.float32)
    if not np.isfinite(vecs).all():
        raise RuntimeError("EG2 returned non-finite values — are you running in float16?")
    return vecs


# ───────────────────────────── media prep (CPU) ─────────────────────────────


def cut_clip(src: Path, start: float, end: float, dest: Path, width: int) -> Path:
    """Re-encode [start, end) as a small silent mp4 (fast-seek, low res)."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{end - start:.3f}",
        "-an", "-vf", f"scale={width}:-2", "-c:v", "libx264", "-preset", "ultrafast",
        "-crf", "28", str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, timeout=120)
    if proc.returncode != 0 or not dest.exists():
        raise RuntimeError(f"clip cut failed {src}@{start:.1f}: {proc.stderr.decode()[-200:]}")
    return dest


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def write_wav(samples: np.ndarray, dest: Path) -> Path:
    with wave.open(str(dest), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TARGET_SAMPLE_RATE)
        w.writeframes(samples.tobytes())
    return dest


# ───────────────────────────── per-document work ─────────────────────────────


def embed_doc(model, rows: pa.Table, src: Path | None, modalities: set[str], args, tmp: Path) -> dict[str, pa.Table]:
    """``rows`` = this doc's chunks still missing in at least one requested modality.
    Returns one table per modality with only the chunks embedded for it."""
    n = rows.num_rows
    starts = rows["start"].to_numpy()
    ends = rows["end"].to_numpy()
    out: dict[str, list] = {f"eg2_{m}": [None] * n for m in MODALITIES}

    if "text" in modalities and args.todo["text"]:
        title = (rows["namn"][0].as_py() or rows["doc_id"][0].as_py()) if "namn" in rows.column_names else rows["doc_id"][0].as_py()
        idx = [i for i in range(n) if args.todo["text"][i]]
        all_texts = rows["text"].to_pylist()
        texts = [f"title: {title} | text: {all_texts[i] or ''}" for i in idx]
        for i, v in zip(idx, encode(model, texts, args.batch_text), strict=True):
            out["eg2_text"][i] = v

    # frame: the one picture per chunk already stored in chunk_frames (no video decoding; ~14x faster than clip)
    frm = [i for i in range(n) if args.todo["frame"][i]] if "frame" in modalities else []
    if frm:
        import io

        from PIL import Image

        keys = list(zip(rows["doc_id"].to_pylist(), rows["chunk_id"].to_pylist(), strict=True))
        have = [(i, args.frame_rowid[keys[i]]) for i in frm if keys[i] in args.frame_rowid]
        if have:
            blobs = args.frames_ds.take_blobs("frame_blob", ids=[r for _, r in have])
            imgs = [Image.open(io.BytesIO(b.read())).convert("RGB") for b in blobs]
            for (i, _), v in zip(have, encode(model, imgs, args.batch_frame), strict=True):
                out["eg2_frame"][i] = v

    media_ok = [i for i in range(n) if ends[i] - starts[i] >= MIN_MEDIA_S]
    if src is None or not media_ok:
        return _to_tables(rows, out)

    aud = [i for i in media_ok if args.todo["audio"][i]] if "audio" in modalities else []
    if aud:
        wav = tmp / "doc.wav"
        extract_wav_16k_mono(src, wav)
        pcm = read_wav(wav)
        paths = []
        for i in aud:
            a, b = int(starts[i] * TARGET_SAMPLE_RATE), int(ends[i] * TARGET_SAMPLE_RATE)
            paths.append(str(write_wav(pcm[a:b], tmp / f"a{i}.wav")))
        vecs = encode(model, [{"audio": p} for p in paths], args.batch_media)
        for i, v in zip(aud, vecs, strict=True):
            out["eg2_audio"][i] = v

    vid = [i for i in media_ok if args.todo["clip"][i]] if "clip" in modalities else []
    if vid:
        with ThreadPoolExecutor(args.workers) as ex:
            clips = list(ex.map(lambda i: str(cut_clip(src, starts[i], ends[i], tmp / f"c{i}.mp4", args.clip_width)), vid))
        vecs = encode(model, [{"video": p} for p in clips], args.batch_media)
        for i, v in zip(vid, vecs, strict=True):
            out["eg2_clip"][i] = v

    return _to_tables(rows, out)


def _to_tables(rows: pa.Table, out: dict[str, list]) -> dict[str, pa.Table]:
    tables = {}
    for m in MODALITIES:
        vals = out[f"eg2_{m}"]
        idx = [i for i, v in enumerate(vals) if v is not None]
        if not idx:
            continue
        sub = rows.take(idx)
        cols = [sub["doc_id"], sub["speech_id"].cast(pa.int32()), sub["chunk_id"].cast(pa.int32()),
                pa.array([vals[i].tolist() for i in idx], type=VEC)]
        tables[m] = pa.Table.from_arrays(cols, schema=out_schema(m))
    return tables


# ───────────────────────────── driver ─────────────────────────────


def done_keys(out_uri: str) -> set[tuple]:
    if not Path(out_uri).exists():
        return set()
    t = lance.dataset(out_uri).to_table(columns=KEYS)
    return set(zip(*(t[k].to_pylist() for k in KEYS), strict=True))


def smoke(model) -> None:
    """One query vs a tiny Swedish corpus — sanity-check prefixes + normalisation."""
    q = encode(model, ["task: search result | query: regeringens budget för försvaret"], 1)
    docs = encode(model, [
        "title: none | text: Vi höjer anslagen till Försvarsmakten med tre miljarder kronor nästa år.",
        "title: none | text: Vädret i Stockholm blir soligt med temperaturer kring tjugo grader.",
    ], 2)
    s = (q @ docs.T)[0]
    logger.info("smoke: relevant=%.3f irrelevant=%.3f (relevant must be higher)", s[0], s[1])
    if s[0] <= s[1]:
        raise SystemExit("smoke test failed: check model/transformers version and prefixes")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--audio-root", type=Path, default=None, help="resolves chunks.audio_path (e.g. input/sv)")
    p.add_argument("--modalities", default="text,clip,audio")
    p.add_argument("--limit-docs", type=int, default=None, help="benchmark on N documents first")
    p.add_argument("--batch-text", type=int, default=128)
    p.add_argument("--batch-media", type=int, default=8)
    p.add_argument("--batch-frame", type=int, default=32)
    p.add_argument("--clip-width", type=int, default=448)
    p.add_argument("--workers", type=int, default=8, help="parallel ffmpeg clip cuts")
    p.add_argument("--smoke", action="store_true", help="run the sanity check and exit")
    p.add_argument("--keep-only", action="store_true", help="skip chunks with keep=False in chunk_quality.lance")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    modalities = {m.strip() for m in args.modalities.split(",") if m.strip()}
    model = load_model(modalities)
    smoke(model)
    if args.smoke:
        return

    out_uri = {m: str((args.db / f"eg2_{m}.lance").resolve()) for m in modalities}
    cols = [*KEYS, "audio_path", "start", "end", "text"]
    chunks_ds = lance.dataset(str(args.db / "chunks.lance"))
    if "namn" in chunks_ds.schema.names:
        cols.append("namn")
    chunks = chunks_ds.to_table(columns=cols).sort_by([(k, "ascending") for k in KEYS])

    if args.keep_only:
        q = lance.dataset(str(args.db / "chunk_quality.lance")).to_table(columns=[*KEYS, "keep"])
        keep = set(zip(*(q.filter(q["keep"])[k].to_pylist() for k in KEYS), strict=True))
        ck = zip(*(chunks[k].to_pylist() for k in KEYS), strict=True)
        chunks = chunks.take([i for i, k in enumerate(ck) if k in keep])
        logger.info("keep-only: %d chunks pass the quality filter", chunks.num_rows)
    if "frame" in modalities:
        args.frames_ds = lance.dataset(str(args.db / "chunk_frames.lance"))
        ft = args.frames_ds.to_table(columns=["doc_id", "chunk_id"], with_row_id=True)
        args.frame_rowid = dict(zip(zip(ft["doc_id"].to_pylist(), ft["chunk_id"].to_pylist(), strict=True), ft["_rowid"].to_pylist(), strict=True))
    done = {m: done_keys(u) for m, u in out_uri.items()}
    docs = pc.unique(chunks["doc_id"]).to_pylist()
    if args.limit_docs:
        docs = docs[: args.limit_docs]
    logger.info("%d docs, %d chunks; already embedded: %s", len(docs), chunks.num_rows,
                {m: len(d) for m, d in done.items()})
    todo_total = sum(chunks.num_rows - len(d) for d in done.values())

    t0, n_done = time.time(), 0
    for di, doc in enumerate(docs):
        rows = chunks.filter(pc.equal(chunks["doc_id"], doc))
        keys = list(zip(*(rows[c].to_pylist() for c in KEYS), strict=True))
        todo = {m: [m in modalities and k not in done.get(m, ()) for k in keys] for m in MODALITIES}
        keep = [i for i in range(len(keys)) if any(todo[m][i] for m in MODALITIES)]
        if not keep:
            continue
        rows = rows.take(keep)
        args.todo = {m: [todo[m][i] for i in keep] for m in MODALITIES}
        src = resolve_source(rows["audio_path"][0].as_py(), args.audio_root)
        with tempfile.TemporaryDirectory(prefix="eg2_") as td:
            tables = embed_doc(model, rows, src, modalities, args, Path(td))
        for m, table in tables.items():
            mode = "append" if Path(out_uri[m]).exists() else "create"
            lance.write_dataset(table, out_uri[m], schema=out_schema(m), mode=mode)
        added = {m: t.num_rows for m, t in tables.items()}
        n_done += sum(added.values())
        rate = n_done / max(time.time() - t0, 1e-9)
        logger.info("[%d/%d] %s +%s | %.2f vectors/s | ETA %.1f h", di + 1, len(docs), doc, added,
                    rate, (todo_total - n_done) / max(rate, 1e-9) / 3600)


if __name__ == "__main__":
    main()
