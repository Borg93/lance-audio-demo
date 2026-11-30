"""Black-frame + silence detection per chunk → ``chunk_quality.lance``.

One ffmpeg pass per source video (``blackdetect`` + ``silencedetect``, decoded at
low resolution, nothing written), then each chunk gets the fraction of its
``[start, end)`` covered by black / silence. No ML, CPU only, videos in parallel.

Columns: ``doc_id, speech_id, chunk_id, black_frac, silence_frac, keep``.
``keep = black_frac <= --max-black AND silence_frac <= --max-silence``.
``eg2-embed`` / ``eg2-export`` read it with ``--keep-only``.

Tune thresholds on a few videos first (a dim studio is not black; room hum is
not silence)::

    uv run python scripts/eg2/detect_quality.py --db transcripts_v2.lance --audio-root input/sv \
        --limit-docs 3 --verbose
"""

from __future__ import annotations

import argparse
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor  # work happens in ffmpeg subprocesses; avoids forking lance
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.compute as pc

KEYS = ["doc_id", "speech_id", "chunk_id"]
SCHEMA = pa.schema([
    pa.field("doc_id", pa.string(), nullable=False),
    pa.field("speech_id", pa.int32(), nullable=False),
    pa.field("chunk_id", pa.int32(), nullable=False),
    pa.field("black_frac", pa.float32()),
    pa.field("silence_frac", pa.float32()),
    pa.field("keep", pa.bool_(), nullable=False),
])


def detect(path: str, pix_th: float, noise_db: float, min_dur: float) -> tuple[list, list, float]:
    """Return (black intervals, silence intervals, duration) for one media file."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", path,
           "-vf", f"scale=160:-2,blackdetect=d={min_dur}:pix_th={pix_th}",
           "-af", f"silencedetect=noise={noise_db}dB:d={min_dur}",
           "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True, check=False).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    black = [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", err)]
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    silence = list(zip(starts, ends + [dur] * (len(starts) - len(ends)), strict=True))  # open-ended at EOF
    if not any(s.startswith("Stream") and "Video" in s for s in re.findall(r"Stream #\S+ .*", err)):
        black = None  # audio-only source: black is undefined, not 0
    return black, silence, dur


def frac(start: float, end: float, intervals: list | None) -> float | None:
    if intervals is None:
        return None
    cov = sum(max(0.0, min(end, b) - max(start, a)) for a, b in intervals)
    return min(1.0, cov / max(end - start, 1e-9))


def process_doc(job: tuple) -> tuple[pa.Table, str]:
    doc, src, rows, a = job
    if src is None:
        bl, si = None, None
        note = f"{doc}: source missing → keep=True (not judged)"
    else:
        bl, si, _ = detect(str(src), a["pix_th"], a["noise_db"], a["min_dur"])
        note = f"{doc}: black={bl and [(round(x), round(y)) for x, y in bl][:6]} silence={[(round(x), round(y)) for x, y in si][:6]}"
    starts, ends = rows["start"].to_pylist(), rows["end"].to_pylist()
    bf = [frac(s, e, bl) for s, e in zip(starts, ends, strict=True)]
    sf = [frac(s, e, si) for s, e in zip(starts, ends, strict=True)]
    keep = [not ((b or 0) > a["max_black"] or (x or 0) > a["max_silence"]) for b, x in zip(bf, sf, strict=True)]
    t = pa.Table.from_arrays([rows["doc_id"], rows["speech_id"].cast(pa.int32()), rows["chunk_id"].cast(pa.int32()),
                              pa.array(bf, pa.float32()), pa.array(sf, pa.float32()), pa.array(keep)], schema=SCHEMA)
    return t, note


def main() -> None:
    from ratch.ingest.audio import resolve_source  # ratch env

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--db", type=Path, required=True)
    p.add_argument("--audio-root", type=Path, default=None)
    p.add_argument("--pix-th", type=float, default=0.10, help="pixel darkness threshold (0–1)")
    p.add_argument("--noise-db", type=float, default=-35.0, help="silence threshold in dB")
    p.add_argument("--min-dur", type=float, default=1.0, help="ignore black/silence shorter than this (s)")
    p.add_argument("--max-black", type=float, default=0.8, help="drop chunk if black share above this")
    p.add_argument("--max-silence", type=float, default=0.8, help="drop chunk if silent share above this")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit-docs", type=int, default=None)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    a = {k: getattr(args, k) for k in ("pix_th", "noise_db", "min_dur", "max_black", "max_silence")}

    chunks = lance.dataset(str(args.db / "chunks.lance")).to_table(columns=[*KEYS, "audio_path", "start", "end"])
    chunks = chunks.sort_by([(k, "ascending") for k in KEYS])
    docs = pc.unique(chunks["doc_id"]).to_pylist()[: args.limit_docs]
    jobs = []
    for d in docs:
        rows = chunks.filter(pc.equal(chunks["doc_id"], d))
        jobs.append((d, resolve_source(rows["audio_path"][0].as_py(), args.audio_root), rows, a))

    tables = []
    with ThreadPoolExecutor(args.workers) as ex:
        for t, note in ex.map(process_doc, jobs):
            tables.append(t)
            if args.verbose:
                print(note)
    out = pa.concat_tables(tables)
    uri = str(args.db / "chunk_quality.lance")
    lance.write_dataset(out, uri, schema=SCHEMA, mode="overwrite")
    n_drop = out.num_rows - pc.sum(out["keep"].cast(pa.int64())).as_py()
    print(f"{out.num_rows} chunks judged, {n_drop} dropped ({100 * n_drop / max(out.num_rows, 1):.1f}%) → {uri}")


if __name__ == "__main__":
    main()
