"""Cut a small preview clip per review sample → ``review/clips/<doc>_<chunk>.mp4``.

The page plays these instead of seeking inside the full source mp4 (a 3-4 MB moov + multi-MB
ranges per click is slow over an SSH tunnel). Clip = [start-2s, min(end, start+30)+2s], 480 px
wide, CRF 30, faststart. Skips samples whose source video is not downloaded yet; rerun to fill in.

    python3 scripts/quality/cut_clips.py --workers 16
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def cut(r: dict, src_root: Path, out: Path) -> str:
    dst = out / f"{r['doc_id']}_{r['chunk_id']}.mp4"
    src = src_root / r["audio_path"]
    if dst.exists():
        return "exists"
    if not src.exists():
        return "missing"
    ss = max(0.0, r["start"] - 2)
    t = min(r["end"], r["start"] + 30) + 2 - ss
    tmp = dst.with_suffix(".part.mp4")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{ss:.2f}", "-i", str(src), "-t", f"{t:.2f}",
           "-vf", "scale=480:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
           "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-movflags", "+faststart", str(tmp)]
    if subprocess.run(cmd).returncode != 0:
        tmp.unlink(missing_ok=True)
        return "error"
    tmp.rename(dst)
    return "cut"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", type=Path, default=Path("review"))
    ap.add_argument("--src", type=Path, default=Path("input/sv"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    rows = json.loads((a.review / "data.json").read_text())["rows"]
    # a chunk can be sampled under several reasons; cut it once (parallel writes to one .part race)
    rows = list({(r["doc_id"], r["chunk_id"]): r for r in rows}.values())
    out = a.review / "clips"
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda r: cut(r, a.src, out), rows))
    print({k: res.count(k) for k in set(res)})


if __name__ == "__main__":
    main()
