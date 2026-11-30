"""Cut-plan bundle for the phone review page: per rule → stats, rationale, 8 examples
(frame thumb + 12 s clip + transcript). Reads chunk_signals.lance + review/data.json + review/frames.

    uv run --no-project --python 3.13 --with pylance --with pyarrow --with pandas \
        python scripts/quality/build_cut_plan.py --out <dir>
Writes <dir>/plan.json and <dir>/clips/<id>.mp4 (320 px, ~150 KB each).
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lance

# action: cut = drop the chunk · visual = keep audio+text, drop the picture · repair = fix text ·
# trim = cut silent video time (not chunks) · none = informational only
RULES = [
    ("slate_silent", "Info slides, nobody talking", "cut",
     "Broadcaster slides (PRESSKONFERENSER / BELLA VENEZIA / ROSENBAD / PAUS) with no speech or only 'Tack.'. "
     "Found from the caption, plus near-duplicates of known slides.", "22/24 junk"),
    ("filler_low_wps", "Only 'Tack.' / 'Ja.' over silence", "cut",
     "The transcript is one filler word stretched over up to 30 s: empty rooms before the start, applause, people leaving.",
     "19/24 junk"),
    ("music_only", "Transcript just says 'Musik'", "cut",
     "Mostly the vignette music under slides or exterior shots of Rosenbad. A few are real performances (a flautist).",
     "17/24 junk"),
    ("black_silent", "Black picture, no speech", "cut",
     "A completely black frame and no real speech (filler only, or under 0.3 words/s).", "re-check: rule tightened"),
    ("noise_silent", "Noise / test card / blank, no speech", "cut",
     "Static, colour bars, test patterns or a single-colour screen, and no speech.", "~20/24 junk pictures"),
    ("talking_clock", "Talking clock", "cut",
     "The audio is a talking clock reading the time ('14, 3 och 30. 14, 3 och 40…'), usually over a test card.",
     "10/10 junk"),
    ("black_with_speech", "Black picture, real speech", "visual",
     "Audio-only recordings: the picture is black but the speech is real. Keep audio and text; skip the picture "
     "(no frame/clip embedding).", "speech real in ~22/24"),
    ("slate_with_speech", "Slide on screen, someone talking", "visual",
     "A slide or test card is on screen while people talk. Keep audio and text; skip the picture. "
     "Some are real speakers with a caption bar along the bottom.", "18/24 slides"),
    ("noise_with_speech", "Broken picture, real speech", "visual",
     "Picture is noise or a test card, but the audio is a real press conference.", "~14/24 real speech"),
    ("asr_loop", "Looping or garbage transcript", "repair",
     "Real speech whose transcript ends in a loop ('Hej då! Hej då! …') or '&lt &gt' garbage. Strip the loop, keep the chunk.",
     "21/24 junk text"),
    ("dead_tail", "Silence after the last words", "trim",
     "More than 2 minutes with no speech after the last transcribed chunk: idle camera or black after the event ends. "
     "Cut that video time; no chunks are dropped.", "not checked by eye"),
    ("silence_after", "Long gaps inside a video", "trim",
     "Over 2 minutes with no speech between two chunks: breaks, waiting, test cards. Cut the video time only.",
     "not checked by eye"),
    ("low_wps", "Very few words (no action)", "none",
     "Under 0.3 words/s. About half are short real replies, so on its own this changes nothing.", "13/24 junk"),
]
N_EX = 8


def clip(src: Path, dst: Path, ss: float, t: float = 12.0) -> bool:
    if dst.exists():
        return True
    tmp = dst.with_suffix(".part.mp4")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{max(0, ss):.2f}", "-i", str(src), "-t", f"{t}",
           "-vf", "scale=320:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "32", "-c:a", "aac", "-b:a", "48k",
           "-ac", "1", "-movflags", "+faststart", str(tmp)]
    ok = subprocess.run(cmd).returncode == 0
    if ok:
        tmp.rename(dst)
    else:
        tmp.unlink(missing_ok=True)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("transcripts_v2.lance"))
    ap.add_argument("--review", type=Path, default=Path("review"))
    ap.add_argument("--src", type=Path, default=Path("input/sv"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    s = lance.dataset(str(a.db / "chunk_signals.lance")).to_table(
        columns=["doc_id", "chunk_id", "duration", "gap_after", "reason"]).to_pandas()
    rows = json.loads((a.review / "data.json").read_text())["rows"]
    (a.out / "clips").mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    jobs, rules = [], []
    for key, title, action, why, audit in RULES:
        m = s.reason.str.contains(rf"(?:^|,){key}(?:,|$)", regex=True)
        hours = (s.gap_after[m].clip(lower=0).sum() if action == "trim" else s.duration[m].sum()) / 3600
        pool = [r for r in rows if r["group"] == key]
        ex = []
        for r in rng.sample(pool, min(N_EX, len(pool))):
            cid = f"{r['doc_id']}_{r['chunk_id']}"
            # trim rules: show what happens right after the last words; others: the chunk itself
            ss = r["end"] + 1 if action == "trim" else r["start"] - 1
            jobs.append((a.src / r["audio_path"], a.out / "clips" / f"{key}_{cid}.mp4", ss))
            thumb = (a.review / "frames" / f"{cid}.jpg").read_bytes()
            small = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-vf", "scale=240:-2", "-q:v", "6",
                                    "-f", "mjpeg", "pipe:1"], input=thumb, capture_output=True, check=True).stdout
            ex.append({"id": cid, "clip": f"clips/{key}_{cid}.mp4", "title": r["namn"], "file": r["audio_path"], "start": r["start"], "end": r["end"],
                       "gap_after": r["gap_after"], "wps": r["wps"], "text": r["text"][:400], "caption": r["caption"],
                       "thumb": "data:image/jpeg;base64," + base64.b64encode(small).decode()})
        rules.append({"key": key, "title": title, "action": action, "why": why, "audit": audit,
                      "chunks": int(m.sum()), "hours": round(float(hours), 1), "examples": ex})
    with ThreadPoolExecutor(16) as pool:
        ok = list(pool.map(lambda j: clip(*j), jobs))
    total = {"chunks": len(s), "hours": round(float(s.duration.sum()) / 3600, 1), "videos": int(s.doc_id.nunique())}
    (a.out / "plan.json").write_text(json.dumps({"total": total, "rules": rules}, ensure_ascii=False))
    print(f"{len(rules)} rules, {len(jobs)} examples, clips ok {sum(ok)}/{len(ok)}")


if __name__ == "__main__":
    main()
