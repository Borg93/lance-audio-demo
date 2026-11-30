"""Random samples per noise category → one picture (3 frames across each sample + transcript) and one
montage clip (5 s per sample, same order) per category. Read-only.

    uv run --no-project --python 3.13 --with pylance --with pyarrow --with pandas --with pillow \
        python scripts/quality/category_samples.py --out <dir> [--n 8]
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lance
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

FW, FH = 200, 160
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONTB if bold else FONT, size)
    except OSError:
        return ImageFont.load_default(size)


def frame(src: Path, t: float) -> Image.Image:
    r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{max(0, t):.2f}", "-i", str(src), "-frames:v", "1",
                        "-vf", f"scale={FW}:{FH}", "-f", "mjpeg", "pipe:1"], capture_output=True)
    try:
        return Image.open(io.BytesIO(r.stdout)).convert("RGB")
    except Exception:
        return Image.new("RGB", (FW, FH), (60, 0, 0))


def fmt(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("transcripts_v2.lance"))
    ap.add_argument("--src", type=Path, default=Path("input/sv"))
    ap.add_argument("--cache", type=Path, default=Path("input/quality_timeline"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--only", nargs="*", help="category slugs to build")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    s = lance.dataset(str(a.db / "chunk_signals.lance")).to_table(
        columns=["doc_id", "chunk_id", "start", "end", "duration", "reason", "text", "wps"]).to_pandas()
    docs = lance.dataset(str(a.db / "documents.lance")).to_table(columns=["doc_id", "audio_path", "namn", "duration"]).to_pandas()
    s = s.merge(docs.rename(columns={"duration": "doc_duration"}), on="doc_id")
    has = lambda r: s.reason.str.contains(rf"(?:^|,){r}(?:,|$)", regex=True)

    # measured untranscribed stretches (>= 30 s) on the videos measured so far
    gaps = []
    measured = {p.stem for p in a.cache.glob("*.json")}
    for f, g in s[s.audio_path.str[:-4].isin(measured)].sort_values("start").groupby("audio_path"):
        r = json.loads((a.cache / f"{f[:-4]}.json").read_text())
        st = r["step"]
        rms, ymax, ydif = (np.array(r[k], float) for k in ("rms", "ymax", "ydif"))
        prev = 0.0
        for b0, b1 in [*zip(g.start, g.end), (r["duration"], r["duration"])]:
            if b0 - prev >= 30:
                i, j = int(prev / st), int(b0 / st)
                seg = np.nan_to_num(rms[i:j], nan=-120)
                gaps.append({"audio_path": f, "namn": g.namn.iloc[0], "start": prev, "end": b0, "duration": b0 - prev,
                             "silent": float((seg < -60).mean()), "db": float(np.median(seg)),
                             "still": float(((ydif[i:j] < 0.6) | (ymax[i:j] <= 24)).mean()), "text": "", "wps": 0.0})
            prev = max(prev, b1)
    gaps = pd.DataFrame(gaps)
    n_meas = len(measured & set(docs.audio_path.str[:-4]))
    scale = len(docs) / max(1, n_meas)  # extrapolate measured videos → whole dataset

    dead = gaps[(gaps.silent >= 0.8)]
    sound = gaps[(gaps.silent < 0.3)]
    cats = [
        ("1_dead_air", "Dead air: no transcript, measured silent", "PRUNE (cut from the video)", dead,
         f"~{dead.duration.sum() / 3600 * scale:.0f} h (estimated from {n_meas} measured videos)"),
        ("2_sound_no_transcript", "Sound but no transcript (music? applause? missed speech?)", "UNSURE - need your eyes and ears", sound,
         f"~{sound.duration.sum() / 3600 * scale:.0f} h (estimated from {n_meas} measured videos)"),
        ("3_slides_no_speech", "Information slides, nobody talking", "PRUNE", s[has("slate_silent")], None),
        ("4_filler_only", "Transcript is only 'Tack.' / 'Ja.' over silence", "PRUNE", s[has("filler_low_wps")], None),
        ("5_music_only", "Transcript just says 'Musik'", "PRUNE", s[has("music_only")], None),
        ("6_black_or_noise_no_speech", "Black / test card / static, no speech, or talking clock", "PRUNE",
         s[has("black_silent") | has("noise_silent") | has("talking_clock")], None),
        ("7_black_with_speech", "Black picture, real speech (audio-only recordings)", "KEEP AUDIO, drop picture", s[has("black_with_speech")], None),
        ("8_slide_with_speech", "Slide / test card on screen while people talk", "KEEP AUDIO, drop picture",
         s[has("slate_with_speech") | has("noise_with_speech")], None),
    ]

    summary = []
    for slug, title, proposal, df, size in cats:
        if df.empty or (a.only and slug not in a.only):
            continue
        pick = df.sample(min(a.n, len(df)), random_state=a.seed).reset_index(drop=True)
        size = size or f"{len(df):,} chunks = {df.duration.sum() / 3600:.1f} h"
        times = [(a.src / r.audio_path, r.start + (r.end - r.start) * p) for r in pick.itertuples() for p in (0.1, 0.5, 0.9)]
        with ThreadPoolExecutor(8) as ex:
            frames = list(ex.map(lambda x: frame(*x), times))

        head, rowh, W = 96, FH + 14, 3 * FW + 440
        img = Image.new("RGB", (W, head + rowh * len(pick)), (20, 22, 26))
        d = ImageDraw.Draw(img)
        d.text((12, 8), title, font=font(22, True), fill=(240, 240, 240))
        d.text((12, 40), f"My proposal: {proposal}", font=font(16, True), fill=(255, 190, 80))
        d.text((12, 64), f"Size: {size}.  {len(pick)} random samples; 3 frames each (start / middle / end of the stretch).",
               font=font(14), fill=(170, 175, 185))
        for k, r in enumerate(pick.itertuples()):
            y = head + k * rowh
            for j in range(3):
                img.paste(frames[k * 3 + j], (j * FW, y))
            x = 3 * FW + 12
            d.text((x, y), f"#{k + 1}  {r.audio_path}  {fmt(r.start)}-{fmt(r.end)}", font=font(13, True), fill=(235, 235, 235))
            extra = (f"{r.duration:.0f} s, {r.silent:.0%} silent, {r.db:.0f} dB, picture still {r.still:.0%}" if "silent" in pick.columns
                     else f"{r.duration:.0f} s, {r.wps:.1f} words/s")
            d.text((x, y + 18), extra, font=font(12), fill=(150, 200, 255))
            d.text((x, y + 36), "\n".join(textwrap.wrap(str(r.namn), 60)[:2]), font=font(12), fill=(150, 155, 165))
            body = f"“{r.text}”" if r.text else "(no transcript)"
            d.text((x, y + 72), "\n".join(textwrap.wrap(body, 60)[:5]), font=font(13), fill=(225, 225, 225))
        img.save(a.out / f"{slug}.jpg", quality=85)

        # review reel: per sample a card (what / why / transcript / 3 frames) beside the playing clip,
        # with a live sound-level strip underneath so silence is visible as a flat line
        parts = []
        for k, r in enumerate(pick.itertuples()):
            is_gap = "silent" in pick.columns
            dur = min(10.0, r.end - r.start)
            ss = r.start + (max(0, (r.end - r.start) / 2 - dur / 2) if is_gap else 0)
            card = Image.new("RGB", (960, 640), (20, 22, 26))
            c = ImageDraw.Draw(card)
            c.text((12, 6), f"{proposal}  -  {title}", font=font(18, True), fill=(255, 190, 80))
            c.text((12, 32), f"Sample {k + 1} of {len(pick)}   {r.audio_path}   {fmt(r.start)}-{fmt(r.end)}   (playing from {fmt(ss)})",
                   font=font(14), fill=(200, 205, 215))
            x = 612
            c.text((x, 64), "TRANSCRIPT", font=font(12, True), fill=(150, 155, 165))
            body = f"\u201c{r.text}\u201d" if r.text else "None. The speech detector found\nno speech in this stretch."
            c.text((x, 82), "\n".join(sum((textwrap.wrap(l, 38) for l in body.split("\n")), [])[:9]), font=font(14), fill=(235, 235, 235))
            c.text((x, 262), "MEASURED", font=font(12, True), fill=(150, 155, 165))
            meas = (f"Length {r.duration:.0f} s\nSilent {r.silent:.0%} of the time\nTypical level {r.db:.0f} dB (speech is -30 to -45)\nPicture still {r.still:.0%} of the time"
                    if is_gap else f"Length {r.duration:.0f} s\n{r.wps:.1f} words per second (normal is about 2)")
            c.text((x, 280), meas, font=font(14), fill=(150, 200, 255))
            c.text((x, 372), "START / MIDDLE / END OF THE STRETCH", font=font(12, True), fill=(150, 155, 165))
            for j in range(3):
                card.paste(frames[k * 3 + j].resize((110, 88)), (x + j * 114, 392))
            c.text((x, 488), "\n".join(textwrap.wrap(str(r.namn), 40)[:3]), font=font(12), fill=(150, 155, 165))
            c.text((12, 546), "SOUND LEVEL (flat line = silence)", font=font(12, True), fill=(150, 155, 165))
            png = a.out / f"_{slug}_{k}.png"
            card.save(png)
            part = a.out / f"_{slug}_{k}.mp4"
            flt = ("[1:v]scale=600:480,setsar=1,fps=25[v];[1:a]aresample=44100,aformat=channel_layouts=mono,asplit[a1][a2];"
                   "[a1]showwaves=s=960x70:mode=cline:colors=0x6ea8fe:rate=25[w];"
                   "[0:v][v]overlay=0:60[t];[t][w]overlay=0:566:shortest=1,format=yuv420p[o]")
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-loop", "1", "-framerate", "25", "-t", f"{dur:.2f}", "-i", str(png),
                            "-ss", f"{ss:.2f}", "-t", f"{dur:.2f}", "-i", str(a.src / r.audio_path), "-filter_complex", flt,
                            "-map", "[o]", "-map", "[a2]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-c:a", "aac", "-b:a", "64k",
                            "-ar", "44100", "-t", f"{dur:.2f}", str(part)], check=True)
            parts.append(part)
        lst = a.out / f"_{slug}.txt"
        lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        "-movflags", "+faststart", str(a.out / f"{slug}.mp4")], check=True)
        for p in [*parts, lst, *a.out.glob(f"_{slug}_*.png")]:
            p.unlink()
        summary.append((slug, title, proposal, size))
        print(f"{slug}: {size}", flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
