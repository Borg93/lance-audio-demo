"""One transcript + speakers file per video for the archive wall's viewer → <data>/sidecar/<stem>.json.

Shape (audio-poc/src/lib/viewer/sidecar.ts): {language, segments: [{start, end, speaker, text, words: [{start, end, text}]}]}.
Segments are the aligned sentences in chunks.alignments_json; each gets the pyannote speaker that overlaps it most.
Only the chunks in the export are written, and every time is on the pruned playlist (what the player's clock shows),
converted with the kept spans from make_hls.py.

    uv run --no-project --python 3.13 --with pylance --with pyarrow --with pandas \
        python scripts/eg2/build_sidecars.py --db transcripts_v2.lance --data web/eg2/public/data --spans input/hls_out/uploaded.jsonl
"""

from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import lance


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("transcripts_v2.lance"))
    ap.add_argument("--data", type=Path, default=Path("web/eg2/public/data"))
    ap.add_argument("--spans", type=Path, default=Path("input/hls_out/uploaded.jsonl"))
    a = ap.parse_args()
    meta, rows = json.loads((a.data / "meta.json").read_text()), json.loads((a.data / "rows.json").read_text())
    stems = [d["media"].rstrip("/").split("/")[-2] for d in meta["docs"]]
    kept = {(stems[d], c) for d, c in zip(rows["doc"], rows["c"], strict=True)}
    spans = {Path(r["file"]).stem: r["spans"] for r in map(json.loads, a.spans.read_text().splitlines())}

    chunks = lance.dataset(str(a.db / "chunks.lance")).to_table(
        columns=["doc_id", "chunk_id", "audio_path", "start", "end", "text", "alignments_json"]).to_pandas()
    chunks["stem"] = chunks.audio_path.map(lambda p: Path(p).stem)
    turns = lance.dataset(str(a.db / "speaker_turns.lance")).to_table().to_pandas().sort_values(["doc_id", "start"])
    turns_by_doc = {d: (g.start.to_numpy(), g.end.to_numpy(), g.speaker_label.to_numpy()) for d, g in turns.groupby("doc_id")}

    def speaker(doc: str, s: float, e: float) -> str | None:
        t = turns_by_doc.get(doc)
        if t is None:
            return None
        ts, te, lab = t
        best: dict[str, float] = {}
        i = max(0, bisect.bisect_left(ts, s) - 8)      # turns are short and may overlap; look a little back
        while i < len(ts) and ts[i] < e:
            ov = min(e, te[i]) - max(s, ts[i])
            if ov > 0:
                best[lab[i]] = best.get(lab[i], 0.0) + ov
            i += 1
        return max(best, key=best.get) if best else None

    out = a.data / "sidecar"
    out.mkdir(parents=True, exist_ok=True)
    n_files = n_seg = 0
    for stem, g in chunks.groupby("stem"):
        segs = []
        for r in g.sort_values("start").itertuples():
            if (stem, r.chunk_id) not in kept:
                continue
            sp = next((x for x in spans.get(stem, []) if x[0] <= r.start < x[1]), None)
            if sp is None:
                continue
            lo, hi, shift = sp[0], sp[1], sp[2] - sp[0]
            conv = lambda t: round(min(max(t, lo), hi) + shift, 2)  # noqa: E731
            sents = json.loads(r.alignments_json or "[]") or [{"start": r.start, "end": r.end, "text": r.text or "", "words": []}]
            for s in sents:
                text = (s.get("text") or "").strip()
                if not text:
                    continue
                seg = {"start": conv(s["start"]), "end": conv(s["end"]), "text": text}
                who = speaker(r.doc_id, s["start"], s["end"])
                if who:
                    seg["speaker"] = who
                words = [{"start": conv(w["start"]), "end": conv(w["end"]), "text": w["text"]} for w in s.get("words", [])
                         if w.get("start") is not None and w.get("end") is not None]
                if words:
                    seg["words"] = words
                segs.append(seg)
        if segs:
            (out / f"{stem}.json").write_text(json.dumps({"language": "sv", "segments": segs}, ensure_ascii=False, separators=(",", ":")))
            n_files, n_seg = n_files + 1, n_seg + len(segs)
    print(f"sidecars: {n_files} videos, {n_seg} segments → {out}")


if __name__ == "__main__":
    main()
