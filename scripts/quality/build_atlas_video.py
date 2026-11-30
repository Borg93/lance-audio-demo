"""Video-level export for the pruning tool → input/atlas_tool/data/ (read-only on the DB and videos).

  video.json      videos: one entry per mp4 in input/sv (also the ones never transcribed) with duration,
                  transcribed time, measured black / still / silent / dead-air time and a 60-step state strip.
                  gaps: stretches >= 30 s with no transcript (before the first chunk / between chunks / after
                  the last), each with its measured black / still / silent share. For videos that were never
                  transcribed there are no chunks, so their gaps are the measured silent stretches >= 30 s.
  timeline/X.bin  per measured video, uint8 × 3 channels at 2 s per bin:
                  brightest pixel (max; 0 = no data) · motion ×10 (mean) · level dB+120, ×2 (max; 255 = no audio)

Re-run any time; it uses whatever input/quality_timeline holds so far (unmeasured videos keep -1 stats).

    uv run --no-project --python 3.13 --with pylance --with pyarrow --with pandas \
        python scripts/quality/build_atlas_video.py
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lance
import numpy as np

from build_atlas_tool import BLACK_YMAX, SILENT_DB, STILL_YDIF, touch_build

# The pruning rule (decided 2026-11-29): only a run of at least MIN_GAP seconds with no real speech may be
# cut. A shorter pause between two stretches of talk stays, so a cut never looks like part of a conversation
# was removed. "No real speech" = no transcript, or only chunks flagged as junk ('Tack.', 'Musik', slides…).
# PAD seconds of the run are left next to the speech on each side so words are not clipped.
MIN_GAP = 120.0
PAD = 5.0
BIN = 2.0        # timeline resolution in seconds
STRIP = 60       # state-strip steps per video
KIND = {"head": 0, "gap": 1, "tail": 2, "silent": 3}


def runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """[start, end) index pairs of True-runs at least ``min_len`` long."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return [(int(s), int(e)) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if e - s >= min_len]


def probe_duration(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def share(mask: np.ndarray) -> int:
    return int(round(100 * float(mask.mean()))) if len(mask) else -1


def strip_states(dur: float, speech: np.ndarray | None, m: dict[str, np.ndarray] | None, st: float) -> str:
    """One character per strip step — see the legend in the page (video-tools.js)."""
    if dur <= 0:
        return "?" * STRIP
    out = []
    n = len(speech) if speech is not None else (len(m["silent"]) if m else 0)
    for k in range(STRIP):
        a, b = int(k * n / STRIP), max(int(k * n / STRIP) + 1, int((k + 1) * n / STRIP))
        sp = speech[a:b].mean() >= 0.5 if speech is not None and n else None
        if m is None:
            out.append("?" if sp is None else ("s" if sp else "g"))
            continue
        black, still, silent = (m[x][a:b].mean() >= 0.5 if len(m[x][a:b]) else False for x in ("black", "still", "silent"))
        if sp is None:      # never transcribed: only the measurements speak
            out.append("D" if silent else ("b" if black else "x"))
        elif sp:
            out.append("B" if black else ("F" if still else "S"))
        else:
            out.append("D" if silent else "N")
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("transcripts_v2.lance"))
    ap.add_argument("--src", type=Path, default=Path("input/sv"))
    ap.add_argument("--cache", type=Path, default=Path("input/quality_timeline"))
    ap.add_argument("--out", type=Path, default=Path("input/atlas_tool/data"))
    a = ap.parse_args()
    (a.out / "timeline").mkdir(parents=True, exist_ok=True)

    chunks = lance.dataset(str(a.db / "chunks.lance")).to_table(columns=["audio_path", "start", "end"]).to_pandas()
    docs = lance.dataset(str(a.db / "documents.lance")).to_table(columns=["audio_path", "namn", "duration"]).to_pandas()
    doc = {r.audio_path: r for r in docs.itertuples()}
    by_file = {f: g.sort_values("start")[["start", "end"]].to_numpy() for f, g in chunks.groupby("audio_path")}
    sig = lance.dataset(str(a.db / "chunk_signals.lance")).to_table(columns=["doc_id", "chunk_id", "keep"]).to_pandas()
    keyed = lance.dataset(str(a.db / "chunks.lance")).to_table(columns=["doc_id", "chunk_id", "audio_path", "start", "end"]).to_pandas()
    real = keyed.merge(sig, on=["doc_id", "chunk_id"], how="left")
    real = real[real.keep.fillna(True).astype(bool)]
    real_by_file = {f: g.sort_values("start")[["start", "end"]].to_numpy() for f, g in real.groupby("audio_path")}
    titles: dict[str, str] = {}
    meta_csv = a.src / "video_batcher.csv"
    if meta_csv.exists():
        with meta_csv.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter=";"):
                titles[(row.get("bildid") or "").strip() + ".mp4"] = (row.get("namn") or "").strip()

    files = sorted(p.name for p in a.src.glob("*.mp4") if p.name in doc)  # only the transcribed videos
    unmeasured_unknown = [f for f in files if f not in doc and not (a.cache / f"{Path(f).stem}.json").exists()]
    with ThreadPoolExecutor(8) as ex:
        probed = dict(zip(unmeasured_unknown, ex.map(lambda f: probe_duration(a.src / f), unmeasured_unknown)))

    videos, gaps = [], {k: [] for k in ("v", "s", "e", "k", "b", "f", "si", "rms")}

    def add_gap(v: int, s: float, e: float, kind: str, m: dict[str, np.ndarray] | None, st: float) -> None:
        stats = (-1, -1, -1, 0)
        if m is not None:
            i, j = int(s / st), int(e / st)
            lvl = m["rms"][i:j]
            if j > i and len(lvl):
                med = float(np.nanmedian(lvl)) if np.isfinite(lvl).any() else -120.0
                stats = (share(m["black"][i:j]), share(m["still"][i:j]), share(m["silent"][i:j]), int(round(med)))
        for key, val in zip(("v", "s", "e", "k", "b", "f", "si", "rms"), (v, round(s, 1), round(e, 1), KIND[kind], *stats)):
            gaps[key].append(val)

    for v, f in enumerate(files):
        in_ds = f in doc
        cache = a.cache / f"{Path(f).stem}.json"
        m, st, dur = None, 0.5, float(doc[f].duration) if in_ds else probed.get(f, 0.0)
        if cache.exists():
            r = json.loads(cache.read_text())
            st = r["step"]
            dur = dur or float(r["duration"])
            ymax, ydif, rms = (np.array(r[k], float) for k in ("ymax", "ydif", "rms"))
            m = {"black": np.nan_to_num(ymax, nan=255) <= BLACK_YMAX, "still": np.nan_to_num(ydif, nan=99) < STILL_YDIF,
                 "silent": np.nan_to_num(rms, nan=-120) < SILENT_DB, "rms": rms}
            # compact timeline for the player strip
            per = int(round(BIN / st))
            pad = (-len(ymax)) % per
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN bins are expected at the tail
                b_ymax = np.nanmax(np.pad(ymax, (0, pad), constant_values=np.nan).reshape(-1, per), axis=1)
                b_ydif = np.nanmean(np.pad(ydif, (0, pad), constant_values=np.nan).reshape(-1, per), axis=1)
                b_rms = np.nanmax(np.pad(rms, (0, pad), constant_values=np.nan).reshape(-1, per), axis=1)
            tl = np.stack([
                np.where(np.isnan(b_ymax), 0, np.clip(b_ymax, 1, 254)),
                np.where(np.isnan(b_ydif), 255, np.clip(b_ydif * 10, 0, 254)),
                np.where(np.isnan(b_rms), 255, np.clip((b_rms + 120) * 2, 0, 240)),
            ]).astype(np.uint8)
            (a.out / "timeline" / f"{Path(f).stem}.bin").write_bytes(tl.tobytes())

        speech = None
        if in_ds:
            n = len(m["silent"]) if m else int(dur / st) + 1
            speech = np.zeros(n, bool)
            segs = by_file.get(f, np.zeros((0, 2)))
            for s, e in segs:
                speech[int(s / st):int(e / st)] = True
            prev = 0.0
            for s, e in real_by_file.get(f, np.zeros((0, 2))):
                if s - prev >= MIN_GAP:
                    add_gap(v, prev + (PAD if prev > 0 else 0.0), float(s) - PAD, "head" if prev == 0.0 else "gap", m, st)
                prev = max(prev, float(e))
            if dur - prev >= MIN_GAP:
                add_gap(v, prev + (PAD if prev > 0 else 0.0), dur, "tail", m, st)
            dead = sum(e - s for s, e in runs(m["silent"] & ~speech[:len(m["silent"])], int(MIN_GAP / st))) * st if m else -1
        else:
            dead = -1
            if m is not None:
                silent_runs = runs(m["silent"], int(MIN_GAP / st))
                dead = sum(e - s for s, e in silent_runs) * st
                for s, e in silent_runs:
                    add_gap(v, s * st, e * st, "silent", m, st)

        videos.append({
            "file": f, "title": (doc[f].namn if in_ds else titles.get(f, "")) or "", "dur": round(dur, 1), "ds": int(in_ds),
            "n": int(len(by_file.get(f, []))), "speech": round(float(sum(e - s for s, e in by_file.get(f, []))), 1) if in_ds else -1,
            "meas": int(m is not None),
            "black": round(float(m["black"].sum() * st), 1) if m else -1, "still": round(float(m["still"].sum() * st), 1) if m else -1,
            "silent": round(float(m["silent"].sum() * st), 1) if m else -1, "dead": round(float(dead), 1),
            "strip": strip_states(dur, speech, m, st),
        })

    (a.out / "video.json").write_text(json.dumps(
        {"bin": BIN, "min_gap": MIN_GAP, "kinds": list(KIND), "videos": videos, "gaps": gaps}, ensure_ascii=False))
    touch_build(a.out, measured_videos=sum(x["meas"] for x in videos), video={"bin": BIN, "strip": STRIP})
    ng, hrs = len(gaps["v"]), sum(e - s for s, e in zip(gaps["s"], gaps["e"])) / 3600
    meas_g = sum(1 for x in gaps["si"] if x >= 0)
    print(f"videos: {len(videos)} ({sum(x['ds'] for x in videos)} in dataset, {sum(x['meas'] for x in videos)} measured) · "
          f"gaps: {ng} = {hrs:.0f} h ({meas_g} measured)")


if __name__ == "__main__":
    main()
