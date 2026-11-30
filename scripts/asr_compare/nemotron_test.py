"""Compare NVIDIA Nemotron 3.5 Transcribe with the transcripts we already have, on a random sample of our own chunks.

KB-Whisper (the text in chunks.lance) is the baseline. Read-only on the dataset; results are written to
``--out`` chunk by chunk, so a crash keeps what was done.

  A. text        Nemotron transcribes each sampled chunk's audio. Word error rate is counted against the
                 KB-Whisper text. That number measures how far Nemotron is from the baseline; where the two
                 differ it cannot say which one is right, so the report prints the most different chunks
                 side by side to be read (or listened to).
  B. timestamps  Nemotron's word times (its CTC head + forced alignment) against the wav2vec2 word times
                 already stored in alignments_json, on the words both systems agree on.

  C. other prompts  the model card's other tasks (clean transcript, speaker tags, context terms, numbers, nearest
                 speaker, code-switching, exact values, translation, language ID) on a small subset.

    WAIT_FOR_EMBED=1 scripts/asr_compare/run_nemotron_test.sh [--n 400]   # waits for the GPU, then runs
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import re
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
WHISPER = "KBLab/kb-whisper-large"


def norm(s: str) -> list[str]:
    """Lowercase words without punctuation or model tags, for comparing two transcripts."""
    s = re.sub(r"<[^>]+>", " ", s or "").lower()
    return re.sub(r"[^\w\såäöéü]", " ", s).split()


def wer(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    """(edit distance in words, reference length)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1], len(ref)


def pick_chunks(db: Path, seed: int, n: int) -> list[dict]:
    """A plain random sample of chunks (every chunk equally likely), labelled by the flags it already carries."""
    import lance

    s = lance.dataset(str(db / "chunk_signals.lance")).to_table(
        columns=["doc_id", "chunk_id", "start", "end", "reason", "keep", "wps", "text"]).to_pandas()
    c = lance.dataset(str(db / "chunks.lance")).to_table(columns=["doc_id", "chunk_id", "audio_path", "namn", "alignments_json"]).to_pandas()
    s = s.merge(c, on=["doc_id", "chunk_id"]).sample(n, random_state=seed)
    rows = []
    for r in s.itertuples():
        group = "flagged junk (filler, music, loops…)" if (not r.keep or "asr_loop" in r.reason) else "normal speech"
        words = [(w["start"], w["end"], w["text"].strip()) for seg in json.loads(r.alignments_json or "[]") for w in seg.get("words", [])]
        rows.append({"group": group, "id": f"{r.doc_id}_{r.chunk_id}", "doc_id": r.doc_id, "title": r.namn or "", "file": r.audio_path, "start": float(r.start), "end": float(r.end),
                     "flags": r.reason, "whisper": r.text or "", "whisper_words": words})
    return rows


def cut_wav(src: Path, start: float, end: float, dst: Path) -> None:
    if not dst.exists():
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{end - start:.3f}",
                        "-vn", "-ac", "1", "-ar", "16000", str(dst)], check=True)


VERBATIM = ("Audio transcription. Language: as spoken. Wording: verbatim, including fillers and repetitions. "
            "Formatting: punctuation and capitalization. Output: transcript only.")


class Nemotron:
    """Client for a vLLM server that already has the model loaded (see run_nemotron_vllm.sh). Nothing is loaded here."""

    def __init__(self, url: str, model: str) -> None:
        self.url, self.model, self.load_s = url.rstrip("/"), model, 0.0

    def transcribe(self, wav: str, timestamps: bool = True, max_new_tokens: int = 1024, prompt: str | None = None) -> dict:
        import base64
        import urllib.request

        audio = base64.b64encode(Path(wav).read_bytes()).decode()
        body = {"model": self.model, "temperature": 0, "top_p": 1.0, "max_tokens": max_new_tokens, "seed": 0,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt or VERBATIM},
                    {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{audio}"}}]}],
                "chat_template_kwargs": {"enable_thinking": False}, "skip_special_tokens": False, "spaces_between_special_tokens": False}
        if timestamps:
            body["mm_processor_kwargs"] = {"capture_ctc_timestamps": True}
        req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.loads(r.read())
        res: dict = {"gen_s": time.time() - t0, "tokens": out.get("usage", {}).get("completion_tokens", 0)}
        raw = out["choices"][0]["message"]["content"] or ""
        res["raw"] = raw
        res["text"] = re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", raw)).strip()
        if timestamps:
            al = out.get("ctc_timestamps")
            if not al:
                res["ts_error"] = "no ctc_timestamps in the response"
            elif al.get("error"):
                res["ts_error"] = str(al["error"])[:400]
            else:
                res["words"] = [{k: w.get(k) for k in ("word", "start", "end", "speaker")} for w in al.get("words", [])]
                res["diarization"] = al.get("diarization")
        return res


def part_archive(m: Nemotron, a: argparse.Namespace) -> None:
    rows = pick_chunks(a.db, a.seed, a.n)
    wavs = a.out / "wav"
    wavs.mkdir(parents=True, exist_ok=True)
    out = []
    for k, r in enumerate(rows, 1):
        wav = wavs / f"{r['id']}.wav"
        try:
            cut_wav(a.src / r["file"], r["start"], r["end"], wav)
            res = m.transcribe(str(wav))
        except Exception as e:
            res = {"error": f"{type(e).__name__}: {e}"[:400]}
            if k <= 3:
                traceback.print_exc()
        out.append({**r, **res})
        if k <= 3 or k % 20 == 0:
            print(f"[A {k}/{len(rows)}] {r['group']} | {res.get('gen_s', 0):.1f} s | {str(res.get('text', res.get('error')))[:90]!r} | ts: {res.get('ts_error', len(res.get('words', [])))}", flush=True)
        (a.out / "archive.json").write_text(json.dumps(out, ensure_ascii=False))


# The other things the model card says it can do, with the card's recommended prompts (system prompt left empty).
# kind: "asr" = scored against KB-Whisper like the main test; "other" = shown, not scored.
TASKS = [
    ("clean", "Clean written transcript", "asr",
     "Audio transcription. Language: as spoken. Wording: omit fillers and accidental repetitions; keep the remaining spoken wording unchanged. "
     "Formatting: punctuation and capitalization. Output: transcript only."),
    ("speakers", "Speaker tags + word timestamps", "asr",
     "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. Write numbers in their standard "
     "written form. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription."),
    ("context", "Contextual: the video title given as context terms", "asr", "Transcribe with punctuation and capitalization. Context terms: {title}."),
    ("numbers", "Numbers as spoken words, no punctuation", "asr",
     "Transcribe word for word without punctuation. Write numbers as spoken words and keep individually spoken letters separate."),
    ("nearfield", "Nearest speaker only (experimental)", "asr",
     "Transcribe this audio. Include all spoken words and verbal fillers. Write numbers as spoken. No punctuation or capitalization. "
     "Transcribe only the speaker nearest to the microphone. Do not transcribe any other voices."),
    ("codeswitch", "Code-switching (Swedish + English)", "asr",
     "Transcribe verbatim in the original languages. Preserve hesitations and false starts. Write Swedish in Latin script and English in Latin script. "
     "Return only the transcript."),
    ("written", "Exact values (emails, URLs, IDs)", "asr",
     "Transcribe as a clean written transcript. Preserve exact values and punctuation/separators in emails, URLs, file paths, commands, and identifiers. "
     "Use conventional written forms."),
    ("translate", "Translation to English", "other", "Please translate the given speech to English."),
    ("langid", "Language identification", "other",
     "Identify the spoken language. Respond with exactly one label from sv, en, fi, no, da, de and nothing else."),
]


def part_tasks(m: Nemotron, a: argparse.Namespace) -> None:
    """Every other prompt on the same small subset of normal-speech chunks from the main sample."""
    import lance

    main = json.loads((a.out / "archive.json").read_text())
    subset = [r for r in main if r["group"] == "normal speech" and "text" in r][: a.task_n]
    turns = lance.dataset(str(a.db / "speaker_turns.lance")).to_table().to_pandas()
    by_doc = {d: g for d, g in turns[turns.doc_id.isin({r["doc_id"] for r in subset})].groupby("doc_id")}
    out = []
    for k, r in enumerate(subset, 1):
        g = by_doc.get(r["doc_id"])
        ours = sorted(set(g[(g.end > r["start"]) & (g.start < r["end"])].speaker_label)) if g is not None else []
        row = {key: r[key] for key in ("id", "file", "title", "start", "end", "whisper")} | {"verbatim": r["text"], "pyannote_speakers": len(ours), "tasks": {}}
        for key, _, _, prompt in TASKS:
            try:
                res = m.transcribe(str(a.out / "wav" / f"{r['id']}.wav"), timestamps=key == "speakers", prompt=prompt.format(title=r["title"][:300]))
                if key == "speakers":
                    tags = set(re.findall(r"<spk:(\d+)>", res.get("raw", "")))
                    res["speakers"] = len(tags)
                    res["words_with_time"] = len(res.get("words", []))
                    res.pop("words", None)
                row["tasks"][key] = res
            except Exception as e:
                row["tasks"][key] = {"error": f"{type(e).__name__}: {e}"[:300]}
        out.append(row)
        (a.out / "tasks.json").write_text(json.dumps(out, ensure_ascii=False))
        if k <= 2 or k % 10 == 0:
            print(f"[tasks {k}/{len(subset)}] " + " | ".join(f"{key}: {str(v.get('text', v.get('error')))[:40]!r}" for key, v in row["tasks"].items()), flush=True)


def report_tasks(a: argparse.Namespace) -> list[str]:
    p = a.out / "tasks.json"
    if not p.exists():
        return []
    rows = json.loads(p.read_text())
    L = ["## C. The other prompts", "", f"Each prompt from the model card, on the same {len(rows)} normal-speech chunks. "
         "WER is against KB-Whisper, so prompts that deliberately change the text (clean-up, numbers as words) score worse by design.", "",
         "| Prompt | Ran | WER vs KB-Whisper | Words out / Whisper words | Seconds per chunk |", "|---|---|---|---|---|"]
    for key, name, kind, _ in TASKS:
        got = [r for r in rows if "text" in r["tasks"].get(key, {})]
        e = n = hw = 0
        for r in got:
            d, k = wer(norm(r["whisper"]), norm(r["tasks"][key]["text"])); e += d; n += k; hw += len(norm(r["tasks"][key]["text"]))
        score = f"{100 * e / max(n, 1):.1f}%" if kind == "asr" and got else "not scored"
        secs = f"{np.mean([r['tasks'][key]['gen_s'] for r in got]):.1f}" if got else "–"
        L.append(f"| {name} | {len(got)}/{len(rows)} | {score} | {hw} / {n} | {secs} |")
    errs = [f"{key}: {r['tasks'][key]['error']}" for r in rows for key in r["tasks"] if "error" in r["tasks"][key]]
    if errs:
        L += ["", f"{len(errs)} calls failed, e.g. `{errs[0]}`"]
    sp = [r for r in rows if "speakers" in r["tasks"].get("speakers", {})]
    if sp:
        same = sum(1 for r in sp if r["tasks"]["speakers"]["speakers"] == r["pyannote_speakers"])
        timed = sum(1 for r in sp if r["tasks"]["speakers"].get("words_with_time", 0) > 0)
        L += ["", f"**Speakers:** Nemotron's number of speaker tags matches our pyannote speaker count in {same} of {len(sp)} chunks "
              f"(the card lists multi-speaker transcription as not supported for Swedish). Word times came back for {timed} of {len(sp)}."]
    lang = [r["tasks"]["langid"]["text"].strip().lower() for r in rows if "text" in r["tasks"].get("langid", {})]
    if lang:
        L += ["", "**Language identification:** " + ", ".join(f"{v} × {lang.count(v)}" for v in sorted(set(lang), key=lambda v: -lang.count(v)))]
    L += ["", "### Examples (first 5 chunks, every prompt)", ""]
    for r in rows[:5]:
        L += [f"**{r['file']} {r['start']:.0f}–{r['end']:.0f} s** · {r['title'][:90]}", f"- KB-Whisper: {r['whisper'][:350]}", f"- Nemotron verbatim: {r['verbatim'][:350]}"]
        for key, name, _, _ in TASKS:
            t = r["tasks"].get(key, {})
            L.append(f"- {name}: {str(t.get('raw') if key == 'speakers' and t.get('raw') else t.get('text', 'FAILED: ' + str(t.get('error'))))[:350]}")
        L.append("")
    return L


def report(a: argparse.Namespace, info: dict) -> None:
    L = ["# Nemotron 3.5 Transcribe vs KB-Whisper on Swedish", "", f"Model: `{MODEL}` " + " · ".join(f"{k}: {v}" for k, v in info.items()), ""]
    p = a.out / "archive.json"
    if p.exists():
        rows = json.loads(p.read_text())
        okr = [r for r in rows if "text" in r]
        L += ["## A. Random chunks from the archive, KB-Whisper as the baseline", "",
              "| Group | Chunks | Word error rate against KB-Whisper | Nemotron words / Whisper words |", "|---|---|---|---|"]
        for g in dict.fromkeys(r["group"] for r in rows):
            gr = [r for r in okr if r["group"] == g]
            e = n = hw = 0
            for r in gr:
                d, k = wer(norm(r["whisper"]), norm(r["text"])); e += d; n += k; hw += len(norm(r["text"]))
            L.append(f"| {g} | {len(gr)} | {100 * e / max(n, 1):.1f}% | {hw} / {n} |")
        audio = sum(r["end"] - r["start"] for r in okr)
        gen = sum(r["gen_s"] for r in okr)
        L += ["", f"{len(okr)} of {len(rows)} chunks transcribed, {audio / 60:.0f} min of audio in {gen / 60:.1f} min ({audio / max(gen, 1e-9):.1f}× real time, one chunk at a time).", ""]
        # B. timestamps on the words both agree on
        diffs, n_ts, errs = [], 0, [r["ts_error"] for r in okr if "ts_error" in r]
        for r in okr:
            ws = r.get("words") or []
            if not ws:
                continue
            n_ts += 1
            a_words = [w[2].lower().strip(".,!?") for w in r["whisper_words"]]
            b_words = [str(w.get("text", w.get("word", ""))).lower().strip(".,!?") for w in ws]
            for tag, i1, i2, j1, _ in difflib.SequenceMatcher(None, a_words, b_words, autojunk=False).get_opcodes():
                if tag == "equal":
                    for off in range(i2 - i1):
                        diffs.append((ws[j1 + off]["start"] + r["start"]) - r["whisper_words"][i1 + off][0])
        L += ["## B. Word timestamps", ""]
        if diffs:
            d = np.abs(np.array(diffs))
            L += [f"Nemotron returned word times for {n_ts} of {len(okr)} chunks. On {len(d)} words both systems agree on, its word start differs from the "
                  f"wav2vec2 alignment by a median of {np.median(d) * 1000:.0f} ms (90% within {np.percentile(d, 90) * 1000:.0f} ms; mean offset {np.mean(diffs) * 1000:+.0f} ms).", ""]
        else:
            L += [f"No usable word times ({n_ts} chunks had any).", ""]
        if errs:
            L += [f"Timestamp errors on {len(errs)} chunks, e.g. `{errs[0]}`", ""]
        # where they differ most: these are the chunks to read to decide which system is right
        def chunk_wer(r: dict) -> float:
            d, k = wer(norm(r["whisper"]), norm(r["text"]))
            return d / max(k, 1)
        per = sorted(okr, key=chunk_wer)
        same = sum(1 for r in okr if norm(r["whisper"]) == norm(r["text"]))
        L += [f"Identical after ignoring case and punctuation: {same} of {len(okr)} chunks. Median chunk WER {100 * np.median([chunk_wer(r) for r in okr]):.1f}%.", "",
              "## The 25 chunks where they differ most", ""]
        for r in per[::-1][:25]:
            L += [f"**{r['group']}** · {r['file']} {r['start']:.0f}–{r['end']:.0f} s · WER {100 * chunk_wer(r):.0f}% · flags: {r.get('flags') or 'none'}",
                  f"- Whisper: {r['whisper'][:500]}", f"- Nemotron: {r['text'][:500]}", ""]
        L += ["## 10 typical chunks (around the median)", ""]
        mid = len(per) // 2
        for r in per[max(0, mid - 5):mid + 5]:
            L += [f"{r['file']} {r['start']:.0f}–{r['end']:.0f} s · WER {100 * chunk_wer(r):.0f}%", f"- Whisper: {r['whisper'][:400]}", f"- Nemotron: {r['text'][:400]}", ""]
    L += report_tasks(a)
    (a.out / "report.md").write_text("\n".join(L))
    print(f"report → {a.out / 'report.md'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("transcripts_v2.lance"))
    ap.add_argument("--src", type=Path, default=Path("input/sv"))
    ap.add_argument("--out", type=Path, default=Path("logs/nemotron_test"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n", type=int, default=400, help="how many random chunks to compare")
    ap.add_argument("--task-n", type=int, default=30, help="chunks for the other prompts (part C)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8011/v1")
    ap.add_argument("--model", default="nemotron")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    info: dict = {}
    if not a.report_only:
        m = Nemotron(a.url, a.model)
        info = {"variant": "NVFP4 served with vLLM"}
        for name, fn in (("archive", part_archive), ("tasks", part_tasks)):
            try:
                fn(m, a)
            except Exception:
                print(f"PART {name} FAILED", flush=True)
                traceback.print_exc()
        (a.out / "info.json").write_text(json.dumps(info))
    elif (a.out / "info.json").exists():
        info = json.loads((a.out / "info.json").read_text())
    report(a, info)


if __name__ == "__main__":
    main()
