"""Package videos as single-file HLS for a Hugging Face bucket, with the pruned runs left out of the playlist.

Per video ``<stem>/``:
  index.m4s    the whole video, repackaged without re-encoding (pieces start at keyframes, about 10 s each)
  full.m3u8    playlist of every piece (the untouched video)
  index.m3u8   playlist without the pieces that lie wholly inside a pruned run (EXT-X-DISCONTINUITY at each cut)
  map.json     kept intervals [original_start, original_end, playlist_start]: converts a chunk's time in the
               original video to its time in the pruned playlist

Pruning is only in the playlist: index.m4s keeps every byte, so a prune decision is undone by editing a
small text file. Playlists carry full bucket URLs because Hugging Face redirects each file to a signed
CDN address, which breaks relative names.

    python3 scripts/quality/make_hls.py --bucket Riksarkivet/press-conference-videos --out <dir> [--only T0000234_00001.mp4 …]
    python3 scripts/quality/make_hls.py --bucket … --out <dir> --upload --delete-local     # all videos, resumable
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path


def prune_ranges(labels: Path, video_json: Path) -> dict[str, list[tuple[float, float]]]:
    """file → [(start, end)] of every range labelled prune (latest label per key wins)."""
    latest: dict[str, dict] = {}
    if labels.exists():
        for line in labels.read_text().splitlines():
            if line:
                r = json.loads(line)
                latest[r["key"]] = r
    out: dict[str, list[tuple[float, float]]] = {}
    for r in latest.values():
        if r["label"] == "prune" and re.match(r"^(gap|range|video):", r["key"]):
            out.setdefault(r["file"], []).append((float(r["start"]), float(r["end"])))
    return {f: sorted(v) for f, v in out.items()}


def package(src: Path, out: Path, base: str, cuts: list[tuple[float, float]]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src.resolve()), "-c", "copy", "-f", "hls", "-hls_time", "6",
                    "-hls_playlist_type", "vod", "-hls_segment_type", "fmp4", "-hls_flags", "single_file", "raw.m3u8"],
                   cwd=out, check=True)
    (out / "raw.m4s").rename(out / "index.m4s")
    lines = (out / "raw.m3u8").read_text().splitlines()
    (out / "raw.m3u8").unlink()
    url = f"{base}/index.m4s"
    head, pieces, dur = [], [], None
    for ln in lines:
        if ln.startswith("#EXT-X-MAP"):
            head.append(re.sub(r'URI="[^"]*"', f'URI="{url}"', ln))
        elif ln.startswith("#EXTINF:"):
            dur = float(ln[8:].rstrip(","))
        elif ln.startswith("#EXT-X-BYTERANGE:"):
            pieces.append((dur, ln))
        elif ln.startswith("#EXT-X-ENDLIST") or not ln.startswith("#"):
            continue
        else:
            head.append(ln)

    def playlist(keep: list[bool]) -> str:
        body, prev_kept, first = [], True, True
        for (d, rng), k in zip(pieces, keep, strict=True):
            if k:
                if not prev_kept and not first:
                    body.append("#EXT-X-DISCONTINUITY")
                body += [f"#EXTINF:{d:.6f},", rng, url]
                first = False
            prev_kept = k
        return "\n".join([*head, *body, "#EXT-X-ENDLIST"]) + "\n"

    t, keep, spans, new_t = 0.0, [], [], 0.0
    for d, _ in pieces:
        inside = any(t >= a - 0.01 and t + d <= b + 0.01 for a, b in cuts)
        keep.append(not inside)
        if not inside:
            if spans and abs(spans[-1][1] - t) < 0.01:
                spans[-1][1] = t + d
            else:
                spans.append([t, t + d, new_t])
            new_t += d
        t += d
    if not any(keep):  # never publish an empty playlist: an all-pruned video keeps its full one
        keep, spans, new_t = [True] * len(pieces), [[0.0, t, 0.0]], t
    (out / "full.m3u8").write_text(playlist([True] * len(pieces)))
    (out / "index.m3u8").write_text(playlist(keep))
    info = {"file": src.name, "duration": round(t, 2), "kept": round(new_t, 2), "pieces": len(pieces), "pieces_kept": sum(keep),
            "spans": [[round(a, 2), round(b, 2), round(c, 2)] for a, b, c in spans]}
    (out / "map.json").write_text(json.dumps(info))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("input/sv"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bucket", required=True, help="owner/name")
    ap.add_argument("--labels", type=Path, default=Path("input/atlas_tool/labels.jsonl"))
    ap.add_argument("--video-json", type=Path, default=Path("input/atlas_tool/data/video.json"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--upload", action="store_true", help="hf buckets sync each video, then record it as done")
    ap.add_argument("--delete-local", action="store_true", help="remove the local HLS copy after a successful upload")
    a = ap.parse_args()

    cuts = prune_ranges(a.labels, a.video_json)
    files = [v["file"] for v in json.loads(a.video_json.read_text())["videos"]]  # the transcribed videos
    if a.only:
        files = [f for f in files if f in set(a.only)]
    a.out.mkdir(parents=True, exist_ok=True)
    done_log = a.out / "uploaded.jsonl"
    done = {json.loads(l)["file"] for l in done_log.read_text().splitlines()} if done_log.exists() else set()
    todo = [f for f in files if f not in done] if a.upload else files
    print(f"{len(files)} videos, {len(files) - len(todo)} already uploaded, {len(todo)} to go", flush=True)
    t0 = time.time()
    for k, f in enumerate(todo, 1):
        stem = f[:-4]
        try:
            info = package(a.src / f, a.out / stem, f"https://huggingface.co/buckets/{a.bucket}/resolve/{stem}", cuts.get(f, []))
            if a.upload:
                subprocess.run(["hf", "buckets", "sync", str(a.out / stem), f"hf://buckets/{a.bucket}/{stem}", "--quiet"], check=True,
                               capture_output=True)
                with done_log.open("a") as fh:
                    fh.write(json.dumps(info) + "\n")
                if a.delete_local:
                    shutil.rmtree(a.out / stem)
            rate = k / (time.time() - t0)
            print(f"[{k}/{len(todo)}] {f} {info['duration'] / 60:.0f} min, kept {info['kept'] / 60:.0f} min | ETA {(len(todo) - k) / rate / 60:.0f} min", flush=True)
        except subprocess.CalledProcessError as e:  # keep going; rerun retries what is not in uploaded.jsonl
            print(f"[{k}/{len(todo)}] FAILED {f}: {(e.stderr or b'').decode()[-300:]}", flush=True)


if __name__ == "__main__":
    main()
