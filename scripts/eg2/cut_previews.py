"""Cut the card previews for the static demo: one 4 s muted clip + its first frame per exported chunk.

Reads the export (meta.json + rows.json from export_static.py --spans) and the original videos; writes
<out>/<video stem>/<chunk_id>.mp4 and .jpg (stable names: they do not change when the export is filtered differently). Resumable: existing clips are skipped. Originals are only read.

    python3 scripts/eg2/cut_previews.py --data web/eg2/public/data --src input/sv --out input/eg2_previews --workers 8
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SECONDS, FPS, WIDTH, CRF = 4.0, 12, 320, 30


def cut(job: tuple[Path, float, Path]) -> bool:
    src, start, dst = job
    if dst.exists() and dst.with_suffix(".jpg").exists():
        return True
    tmp = dst.with_name(dst.stem + ".part.mp4")
    vf = f"fps={FPS},scale={WIDTH}:-2"
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{start:.2f}", "-t", f"{SECONDS}", "-i", str(src),
         "-an", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
         "-an", "-vf", vf, "-frames:v", "1", "-q:v", "6", str(dst.with_suffix(".jpg"))],
        capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return False
    tmp.rename(dst)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("web/eg2/public/data"))
    ap.add_argument("--src", type=Path, default=Path("input/sv"))
    ap.add_argument("--out", type=Path, default=Path("input/eg2_previews"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    meta, rows = json.loads((a.data / "meta.json").read_text()), json.loads((a.data / "rows.json").read_text())
    jobs = []
    for d, c, o in zip(rows["doc"], rows["c"], rows["o"], strict=True):
        stem = meta["docs"][d]["media"].rstrip("/").split("/")[-2]  # …/<stem>/index.m3u8
        jobs.append((a.src / f"{stem}.mp4", o, a.out / stem / f"{c}.mp4"))
    for d in {j[2].parent for j in jobs}:
        d.mkdir(parents=True, exist_ok=True)
    jobs = jobs[: a.limit] if a.limit else jobs
    t0, ok, bad = time.time(), 0, 0
    with ThreadPoolExecutor(a.workers) as ex:
        for n, good in enumerate(ex.map(cut, jobs), 1):
            ok, bad = ok + good, bad + (not good)
            if n % 2000 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"[{n}/{len(jobs)}] ok {ok} failed {bad} | {n / el:.0f}/s | ETA {(len(jobs) - n) / (n / el) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
