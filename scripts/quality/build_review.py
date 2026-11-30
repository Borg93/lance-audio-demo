"""Sample chunks per noise reason → ``review/`` (frame JPEGs + data.json) for ``review/index.html``.

    uv run --no-project --python 3.13 --with pylance --with pyarrow --with pandas \
        python scripts/quality/build_review.py --db transcripts_v2.lance --per-reason 60
    bun scripts/quality/serve.ts          # then open http://localhost:8765/review/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lance
import pandas as pd

KEYS = ["doc_id", "chunk_id"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("transcripts_v2.lance"))
    ap.add_argument("--out", type=Path, default=Path("review"))
    ap.add_argument("--per-reason", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    s = lance.dataset(str(a.db / "chunk_signals.lance")).to_table().to_pandas()
    docs = lance.dataset(str(a.db / "documents.lance")).to_table(columns=["doc_id", "audio_path", "namn"]).to_pandas()
    s = s.merge(docs, on="doc_id")
    s["reasons"] = s.reason.str.split(",").map(lambda r: [x for x in r if x])

    picks = []
    for r in sorted({x for rs in s.reasons for x in rs}):
        sub = s[s.reasons.map(lambda rs, r=r: r in rs)]
        picks.append(sub.sample(min(a.per_reason, len(sub)), random_state=a.seed).assign(group=r))
    clean = s[s.reasons.map(len) == 0]
    picks.append(clean.sample(a.per_reason, random_state=a.seed).assign(group="clean (control)"))
    p = pd.concat(picks, ignore_index=True)

    frames = lance.dataset(str(a.db / "chunk_frames.lance"))
    idx = frames.to_table(columns=KEYS, with_row_id=True).to_pandas().merge(p[KEYS].drop_duplicates(), on=KEYS)
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    for (doc, ch), rid in zip(idx[KEYS].itertuples(index=False), idx._rowid, strict=True):
        f = a.out / "frames" / f"{doc}_{ch}.jpg"
        if not f.exists():
            f.write_bytes(frames.take_blobs("frame_blob", ids=[int(rid)])[0].read())

    # player context: word timings (absolute video seconds) + the neighbouring chunks' text
    ch = lance.dataset(str(a.db / "chunks.lance")).to_table(columns=[*KEYS, "start", "text", "alignments_json"]).to_pandas()
    ch = ch.sort_values(KEYS[:1] + ["start"])
    ch["prev_text"] = ch.groupby("doc_id").text.shift(1)
    ch["next_text"] = ch.groupby("doc_id").text.shift(-1)

    def words(js: str | None) -> list:
        try:
            return [[round(w["start"], 2), round(w["end"], 2), w["text"]]
                    for seg in json.loads(js or "[]") for w in seg.get("words", []) if "start" in w]
        except (ValueError, TypeError):
            return []

    ctx = ch[KEYS + ["prev_text", "next_text", "alignments_json"]].merge(p[KEYS].drop_duplicates(), on=KEYS)
    ctx["word_times"] = ctx.alignments_json.map(words)
    p = p.merge(ctx.drop(columns="alignments_json"), on=KEYS, how="left")

    cols = [*KEYS, "group", "reason", "namn", "audio_path", "start", "end", "words", "wps", "gap_before", "gap_after",
            "doc_coverage", "frame_black_sim", "caption", "text", "prev_text", "next_text", "word_times",
            "atlas_img_cluster", "atlas_cap_cluster"]
    rows = p[cols].round(2).fillna("").to_dict("records")
    summary = s.reasons.explode().dropna().value_counts().to_dict()
    (a.out / "data.json").write_text(json.dumps({"rows": rows, "summary": summary, "total": len(s)}, ensure_ascii=False))
    print(f"wrote {len(rows)} samples, {len(idx)} frames → {a.out}/")


if __name__ == "__main__":
    main()
