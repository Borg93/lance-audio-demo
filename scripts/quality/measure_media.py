"""Measure every source video once → raw per-step timelines (read-only; nothing is modified).

One ffmpeg decode per video records, every ``--step`` seconds (default 0.5 s):
  yavg   mean luma (0-255; ~16 = video black)        ymax  brightest pixel (black frames stay low)
  ydif   mean luma change vs previous sample (≈0 = frozen picture: slide, test card, still)
  satavg mean saturation (colour bars / test cards are high)
  rms    audio RMS level in dBFS (silence ≈ -60 or lower)
Thresholds ("black", "frozen", "silent") are applied later, from these numbers, so they can be
tuned without decoding the 834 GB again.

Per-video JSON cache → ``--cache`` (resumable: finished videos are skipped).
``--aggregate`` packs the cache into ``<db>/media_timeline.lance`` (one row per video).

    python3 scripts/quality/measure_media.py --workers 16              # measure (resumable)
    uv run --no-project --python 3.13 --with pylance --with pyarrow \
        python scripts/quality/measure_media.py --aggregate            # → media_timeline.lance
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

KEYS = {"yavg": "lavfi.signalstats.YAVG", "ymax": "lavfi.signalstats.YMAX",
        "ydif": "lavfi.signalstats.YDIF", "satavg": "lavfi.signalstats.SATAVG"}
RMS_KEY = "lavfi.astats.Overall.RMS_level"


def parse_metadata(path: Path, key: str) -> list[tuple[float, float]]:
    """ffmpeg ``metadata=print`` file → [(pts_time, value)]."""
    out, t = [], None
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("frame:"):
            m = re.search(r"pts_time:([-\d.e]+)", line)
            t = float(m.group(1)) if m else None
        elif line.startswith(key + "=") and t is not None:
            v = line.split("=", 1)[1]
            out.append((t, float("-inf") if v.strip() in ("-inf", "inf") else float(v)))
    return out


def resample(series: list[tuple[float, float]], n: int, step: float, fill: float) -> list[float]:
    """Place samples on the fixed grid i*step (last value per bin wins; gaps take ``fill``)."""
    grid = [fill] * n
    for t, v in series:
        i = int(t / step + 1e-6)
        if 0 <= i < n:
            grid[i] = v
    return grid


def measure(src: Path, step: float) -> dict:
    t0 = time.time()
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
                               capture_output=True, text=True, check=True).stdout.strip())
    has_audio = bool(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                     "-of", "csv=p=0", str(src)], capture_output=True, text=True).stdout.strip())
    with tempfile.TemporaryDirectory(prefix="measure_") as td:
        tdp = Path(td)
        vchain = f"[0:v]fps={1 / step},scale=160:-2,signalstats" + "".join(
            f",metadata=print:key={k}:file={tdp / n}.txt" for n, k in KEYS.items()) + "[vo]"
        fc = vchain
        maps = ["-map", "[vo]"]
        if has_audio:
            sr = 16000
            fc += (f";[0:a]aresample={sr},aformat=channel_layouts=mono,asetnsamples=n={int(sr * step)}:p=1,"
                   f"astats=metadata=1:reset=1:measure_perchannel=none:measure_overall=RMS_level,"
                   f"ametadata=print:key={RMS_KEY}:file={tdp / 'rms'}.txt[ao]")
            maps += ["-map", "[ao]"]
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-skip_frame", "noref", "-i", str(src),
               "-filter_complex", fc, *maps, "-f", "null", "-"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-500:])
        n = int(dur / step) + 1
        res = {"file": src.name, "duration": dur, "step": step, "has_audio": has_audio}
        for name, key in KEYS.items():
            res[name] = [round(v, 2) for v in resample(parse_metadata(tdp / f"{name}.txt", key), n, step, float("nan"))]
        rms = resample(parse_metadata(tdp / "rms.txt", RMS_KEY), n, step, float("nan")) if has_audio else [float("nan")] * n
        res["rms"] = [round(max(v, -120.0), 1) if v == v else v for v in rms]
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def run(a: argparse.Namespace) -> None:
    a.cache.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in a.src.glob("*.mp4"))
    if a.only:
        files = [p for p in files if p.name in set(a.only)]
    if a.first_from:  # dataset videos first (their names), then the rest
        first = set(json.loads(Path(a.first_from).read_text()))
        files.sort(key=lambda p: (p.name not in first, p.name))
    todo = [p for p in files if not (a.cache / f"{p.stem}.json").exists()]
    print(f"{len(files)} videos, {len(files) - len(todo)} already measured, {len(todo)} to go", flush=True)
    done, t0 = 0, time.time()

    def one(p: Path) -> str:
        res = measure(p, a.step)
        tmp = a.cache / f"{p.stem}.json.part"
        tmp.write_text(json.dumps(res, allow_nan=True))
        tmp.rename(a.cache / f"{p.stem}.json")
        return f"{p.name} {res['duration'] / 60:.0f} min in {res['elapsed_s']:.0f}s"

    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, p): p for p in todo}
        for f in as_completed(futs):
            done += 1
            try:
                msg = f.result()
            except Exception as e:  # keep going; a rerun retries failures
                msg = f"FAILED {futs[f].name}: {e}"
            rate = done / (time.time() - t0)
            print(f"[{done}/{len(todo)}] {msg} | ETA {(len(todo) - done) / rate / 60:.0f} min", flush=True)


def aggregate(a: argparse.Namespace) -> None:
    import lance
    import pyarrow as pa

    rows = [json.loads(p.read_text()) for p in sorted(a.cache.glob("*.json"))]
    f32 = pa.list_(pa.float32())
    t = pa.table({
        "file": [r["file"] for r in rows], "duration": pa.array([r["duration"] for r in rows], pa.float32()),
        "step": pa.array([r["step"] for r in rows], pa.float32()), "has_audio": [r["has_audio"] for r in rows],
        **{k: pa.array([r[k] for r in rows], f32) for k in ("yavg", "ymax", "ydif", "satavg", "rms")},
    })
    out = a.db / "media_timeline.lance"
    lance.write_dataset(t, str(out), mode="overwrite")
    print(f"wrote {out} ({len(rows)} videos)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("input/sv"))
    ap.add_argument("--cache", type=Path, default=Path("input/quality_timeline"))
    ap.add_argument("--db", type=Path, default=Path("transcripts_v2.lance"))
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--only", nargs="*", help="measure just these file names")
    ap.add_argument("--first-from", help="JSON list of file names to measure first")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    aggregate(a) if a.aggregate else run(a)


if __name__ == "__main__":
    sys.exit(main())
