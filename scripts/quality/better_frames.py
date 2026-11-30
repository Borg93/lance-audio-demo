"""Better thumbnails for chunks whose frame (taken at chunk.start) is black or very dark although a
normal picture appears later in the same chunk (fade-ins, cuts).

Uses the measured timelines (input/quality_timeline) to pick the first moment the picture is normal,
grabs that frame from the video, and checks the new frame really is brighter. Writes a NEW table
``<db>/better_frames.lance`` (doc_id, chunk_id, old_time, frame_time, frame_blob, old/new brightness);
``chunk_frames.lance`` is not touched, so captions and Qwen frame embeddings there still describe the
old frame. With ``--tool`` it also swaps the thumbnails in the pruning tool's export.

    uv run --no-project --python 3.13 --with pylance --with pyarrow --with pandas --with pillow \
        python scripts/quality/better_frames.py --tool
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
from PIL import Image, ImageStat

BLACK_YMAX, NORMAL_YMAX = 24, 60     # brightest pixel: black frame vs clearly a picture
NOT_BLACK_YMAX = 40                  # brightest pixel: anything above this is some picture
DARK_YAVG, NORMAL_YAVG = 40, 60      # mean brightness: very dark vs normal
FW, FH = 448, 358                    # same size as the frames in chunk_frames


def pick_time(ymax: np.ndarray, yavg: np.ndarray, st: float) -> float | None:
    """Offset (s) into the chunk of its most stable non-black picture, or None if the first frame is fine or the chunk is black throughout."""
    if not len(ymax):
        return None
    # Only truly black first frames. A dim but real picture (a dark close-up, a dark slide) is content:
    # swapping it for a brighter shot seconds later changes what the thumbnail shows (checked by eye, 2026-11-29).
    black, dark = ymax[0] <= BLACK_YMAX, False
    if not black:
        return None
    # Any moment in the chunk that is not black counts; take the middle of the longest such stretch,
    # which is the most stable picture the chunk has (as many black thumbnails fixed as possible).
    ok = ymax > NOT_BLACK_YMAX
    best, run_start = None, None
    for i, v in enumerate([*ok, False]):
        if v and run_start is None:
            run_start = i
        elif not v and run_start is not None:
            if best is None or i - run_start > best[1] - best[0]:
                best = (run_start, i)
            run_start = None
    return None if best is None else (best[0] + best[1]) / 2 * st


def grab(src: Path, t: float) -> bytes:
    r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(src), "-frames:v", "1",
                        "-vf", f"scale={FW}:{FH}", "-q:v", "3", "-f", "mjpeg", "pipe:1"], capture_output=True)
    return r.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("transcripts_v2.lance"))
    ap.add_argument("--src", type=Path, default=Path("input/sv"))
    ap.add_argument("--cache", type=Path, default=Path("input/quality_timeline"))
    ap.add_argument("--tool", action="store_true", help="also swap the thumbnails in input/atlas_tool/data")
    ap.add_argument("--tool-dir", type=Path, default=Path("input/atlas_tool/data"))
    a = ap.parse_args()

    c = lance.dataset(str(a.db / "chunks.lance")).to_table(columns=["doc_id", "chunk_id", "audio_path", "start", "end"]).to_pandas()
    cand = []
    for f, g in c.groupby("audio_path"):
        p = a.cache / f"{f[:-4]}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        st = r["step"]
        ymax = np.nan_to_num(np.array(r["ymax"], float), nan=255)
        yavg = np.nan_to_num(np.array(r["yavg"], float), nan=128)
        for row in g.itertuples():
            i, j = int(row.start / st), max(int(row.start / st) + 1, int(row.end / st))
            off = pick_time(ymax[i:j], yavg[i:j], st)
            if off is not None and row.start + off < row.end:
                alt = float(row.start + (int(np.argmax(yavg[i:j])) + 0.5) * st)  # second try: the chunk's brightest moment
                cand.append((row.doc_id, int(row.chunk_id), f, float(row.start), float(row.start + off), float(yavg[i]), min(alt, float(row.end) - 0.1)))
    print(f"candidates: {len(cand)}", flush=True)

    with ThreadPoolExecutor(8) as ex:
        blobs = list(ex.map(lambda x: grab(a.src / x[2], x[4]), cand))
    def luma(blob: bytes) -> float:
        try:
            return ImageStat.Stat(Image.open(io.BytesIO(blob)).convert("L")).mean[0]
        except Exception:
            return 0.0

    rows = []
    for (doc, ch, f, old_t, new_t, old_y, alt_t), blob in zip(cand, blobs, strict=True):
        new_y = luma(blob)
        if not (new_y >= 24 and new_y >= old_y + 6):  # the grabbed frame must really show something (black is ~16)
            blob, new_t = grab(a.src / f, alt_t), alt_t
            new_y = luma(blob)
        if new_y >= 24 and new_y >= old_y + 6:
            rows.append((doc, ch, f, old_t, new_t, old_y, new_y, blob))
    print(f"improved: {len(rows)} (dropped {len(cand) - len(rows)} where the new frame was not clearly brighter)")

    table = pa.table({
        "doc_id": [r[0] for r in rows], "chunk_id": pa.array([r[1] for r in rows], pa.int32()),
        "audio_path": [r[2] for r in rows], "old_time": pa.array([r[3] for r in rows], pa.float32()),
        "frame_time": pa.array([r[4] for r in rows], pa.float32()),
        "old_brightness": pa.array([r[5] for r in rows], pa.float32()), "new_brightness": pa.array([r[6] for r in rows], pa.float32()),
        "frame_blob": pa.array([r[7] for r in rows], pa.large_binary()),
    })
    prev = set()
    if (a.db / "better_frames.lance").exists():  # chunks swapped by an earlier run and no longer chosen get their original back
        t = lance.dataset(str(a.db / "better_frames.lance")).to_table(columns=["doc_id", "chunk_id"]).to_pandas()
        prev = set(zip(t.doc_id, t.chunk_id.astype(int))) - {(r[0], r[1]) for r in rows}
    restore = []
    if prev and a.tool:
        fr = lance.dataset(str(a.db / "chunk_frames.lance"))
        ids = fr.to_table(columns=["doc_id", "chunk_id"], with_row_id=True).to_pandas()
        for d0, c0, rid in zip(ids.doc_id, ids.chunk_id, ids["_rowid"]):
            if (d0, int(c0)) in prev:
                restore.append((d0, int(c0), None, 0, 0, 0, 0, fr.take_blobs("frame_blob", ids=[int(rid)])[0].read()))
        print(f"restoring {len(restore)} thumbnails to the original frame")
    lance.write_dataset(table, str(a.db / "better_frames.lance"), mode="overwrite")
    print(f"wrote {a.db / 'better_frames.lance'} ({len(rows)} rows); median shift {np.median([r[4] - r[3] for r in rows]):.1f} s")

    if a.tool and (rows or restore):
        d = a.tool_dir
        meta = json.loads((d / "meta.json").read_text())
        buf, n, per, cols = (d / "points.bin").read_bytes(), meta["n"], meta["thumb"]["per_sheet"], meta["thumb"]["cols"]
        col = lambda name: np.frombuffer(buf, dtype=next(l["dtype"] for l in meta["layout"] if l["name"] == name), count=n,
                                         offset=next(l["offset"] for l in meta["layout"] if l["name"] == name))
        index = {(meta["docs"][dd]["doc_id"], int(cc)): i for i, (dd, cc) in enumerate(zip(col("doc"), col("chunk")))}
        by_sheet: dict[int, list[tuple[int, Image.Image]]] = {}
        for doc, ch, *_, blob in [*rows, *restore]:
            i = index.get((doc, ch))
            if i is None:
                continue
            im = Image.open(io.BytesIO(blob)).convert("RGB")
            k, j = divmod(i, per)
            if meta.get("thumbs"):
                im.resize((meta["thumbs"]["w"], meta["thumbs"]["h"]), Image.BILINEAR).save(d / "thumbs" / str(k) / f"{j}.jpg", quality=78)
            by_sheet.setdefault(k, []).append((j, im))
        tw, th = meta["thumb"]["w"], meta["thumb"]["h"]
        for k, items in by_sheet.items():
            sheet = Image.open(d / "sheets" / f"{k}.jpg").convert("RGB")
            for j, im in items:
                sheet.paste(im.resize((tw, th), Image.BILINEAR), ((j % cols) * tw, (j // cols) * th))
            sheet.save(d / "sheets" / f"{k}.jpg", quality=72, optimize=True)
        meta["build"] = int(time.time())  # new build id → browsers fetch the changed thumbnails
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
        print(f"tool thumbnails swapped in {len(by_sheet)} sheets")


if __name__ == "__main__":
    main()
