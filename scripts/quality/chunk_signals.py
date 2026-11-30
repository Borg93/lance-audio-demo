"""Per-chunk noise signals → ``<db>/chunk_signals.lance`` (one row per chunk, keyed by doc_id + chunk_id).

Uses only columns already in the DB (no media decode): timing gaps, words/s, filler/looping
ASR text, cross-video duplicate text, Gemma caption flags, and frame-embedding similarity to
black frames. ffmpeg-measured black/silence (``detect_quality.py`` → ``chunk_quality.lance``)
is a separate, complementary table.

    uv run --no-project --python 3.13 --with pylance --with pyarrow --with pandas \
        python scripts/quality/chunk_signals.py --db transcripts_v2.lance
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import lance
import numpy as np
import pandas as pd
import pyarrow as pa

FILLER = {
    "tack", "tack så mycket", "ja", "nej", "musik", "okej", "mm", "hej", "ja, just det",
    "ja, precis", "precis", "jaha", "aa", "eh", "applåder", "skratt", "",
}
CAPTION_FLAGS = {
    "cap_black": r"helt svart|svart bild|svart skärm|mörk bild|nästan svart",
    "cap_blur": r"suddig|oskarp",
    "cap_noise": r"\bbrus|flimmer|störningar",
    "cap_testcard": r"testbild|färgstaplar|färgband|testmönster",
    "cap_logo": r"logotyp|logga",
    "cap_blank": r"vit bild|tom skärm|enfärgad|blå bild|grå bild|helt blå yta",
    # the broadcaster's info slides / bumpers between and around press conferences
    # must be ON-SCREEN TEXT: ordinary panel shots are captioned "… under en presskonferens"
    "cap_slate": r"bella venezia|pressrummet|testbild|"
                 r"(text|texten|lyder|bokstäver)[^.]*(presskonferens|vecka \d+|kl\. ?\d|\d+ (jan|feb|mar|apr|maj|jun|jul|aug|sep|okt|nov|dec))",
}
KEYS = ["doc_id", "chunk_id"]


def norm(s: str) -> str:
    return re.sub(r"[^\wåäö, ]", "", s.lower()).strip(" ,")


def loop_ratio(s: str) -> float:
    w = s.lower().split()
    if len(w) < 8:
        return 0.0
    tri = [tuple(w[i : i + 3]) for i in range(len(w) - 2)]
    return 1 - len(set(tri)) / len(tri)


def unit(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)


def build(db: Path) -> pd.DataFrame:
    c = lance.dataset(str(db / "chunks.lance")).to_table(
        columns=[*KEYS, "start", "end", "duration", "text", "atlas_img_cluster", "atlas_cap_cluster", "atlas_cluster"]
    ).to_pandas()
    docs = lance.dataset(str(db / "documents.lance")).to_table(columns=["doc_id", "duration"]).to_pandas()
    fr = lance.dataset(str(db / "chunk_frames.lance")).to_table(columns=[*KEYS, "caption", "frame_embedding"]).to_pandas()

    c = c.merge(docs.rename(columns={"duration": "doc_duration"}), on="doc_id").sort_values(["doc_id", "start"])
    text = c.text.fillna("")
    c["words"] = text.str.split().str.len().astype("int32")
    c["wps"] = (c.words / c.duration.clip(lower=0.1)).astype("float32")
    grp = c.groupby("doc_id")
    c["gap_before"] = (c.start - grp.end.shift().fillna(0)).astype("float32")
    c["gap_after"] = (grp.start.shift(-1).fillna(c.doc_duration) - c.end).astype("float32")
    c["is_last"] = grp.cumcount(ascending=False) == 0
    cov = grp.duration.sum() / grp.doc_duration.first()
    c["doc_coverage"] = c.doc_id.map(cov).astype("float32")

    tn = text.map(norm)
    c["filler_only"] = tn.isin(FILLER) | (c.words <= 2)
    c["musik"] = tn.str.contains(r"\bmusik\b") & (c.words <= 4)
    c["loop_ratio"] = text.map(loop_ratio).astype("float32")
    c["html_junk"] = text.str.contains(r"&lt|&gt|<\w+>", regex=True)
    c["dup_docs"] = tn.map(c.assign(tn=tn).groupby("tn").doc_id.nunique()).astype("int32")
    # talking clock over test cards: "14, 0 och 10. 14, 0 och 20." / "tretton, femtiosex och tjugo"
    num = (r"\d+|och|noll|ett|en|två|tre|fyra|fem|sex|sju|åtta|nio|tio|elva|tolv|tretton|fjorton|femton|sexton|"
           r"sjutton|arton|nitton|tjugo|trettio|fyrtio|femtio|sextio|\w+(tio|ton)\w*")
    toks = text.str.lower().str.findall(r"[\wåäö]+")
    c["talking_clock"] = toks.map(lambda t: len(t) >= 3 and all(re.fullmatch(num, w) for w in t))

    cap = fr.caption.fillna("").str.lower()
    for col, rx in CAPTION_FLAGS.items():
        fr[col] = cap.str.contains(rx, regex=True)
    emb = unit(np.stack(fr.frame_embedding.to_numpy()).astype("float32"))
    black = fr.cap_black.to_numpy()
    centroid = unit(emb[black].mean(0, keepdims=True))[0] if black.sum() >= 20 else np.zeros(emb.shape[1], "float32")
    fr["frame_black_sim"] = (emb @ centroid).astype("float32")
    # slate similarity: max cosine to slate frames' embeddings (slates come in a few designs, so a
    # single centroid would blur them; max-over-exemplars keeps each design sharp)
    slate = fr.cap_slate.to_numpy()
    if slate.sum() >= 20:
        ex = emb[slate]
        fr["frame_slate_sim"] = np.concatenate([(emb[i:i + 8192] @ ex.T).max(1) for i in range(0, len(emb), 8192)]).astype("float32")
    else:
        fr["frame_slate_sim"] = np.float32(0)
    c = c.merge(fr[[*KEYS, "caption", *CAPTION_FLAGS, "frame_black_sim", "frame_slate_sim"]], on=KEYS, how="left")

    # black-frame similarity threshold: 5th percentile of caption-confirmed black frames
    thr = float(np.quantile(c.frame_black_sim[c.cap_black.fillna(False)], 0.05)) if black.sum() >= 20 else 1.1
    c["frame_black"] = c.frame_black_sim >= thr
    # a frame is a slate if captioned as one, or a near-duplicate of a captioned slate
    # (self-similarity of slate frames is 1.0, so the threshold only matters for uncaptioned ones)
    c["frame_slate"] = c.cap_slate.fillna(False) | (c.frame_slate_sim >= 0.95)

    is_black = c.cap_black.fillna(False) | c.frame_black
    broken = c.cap_testcard.fillna(False) | c.cap_noise.fillna(False) | c.cap_blank.fillna(False)
    no_speech = c.filler_only | (c.wps < 0.3) | c.talking_clock
    # picture is junk (black / noise / test card / slate) but someone is talking: keep the audio + text,
    # drop only the visual (no clip/frame embedding). Picture junk AND no speech: drop the chunk.
    visual_junk = is_black | broken | c.frame_slate
    c["visual_useless"] = visual_junk & ~no_speech
    reasons = {
        "black_silent": is_black & no_speech,
        "black_with_speech": is_black & ~no_speech,
        "slate_silent": c.frame_slate & no_speech,
        "slate_with_speech": c.frame_slate & ~no_speech,
        "noise_silent": broken & no_speech,
        "noise_with_speech": broken & ~no_speech,
        "talking_clock": c.talking_clock,
        "asr_loop": (c.loop_ratio > 0.5) | c.html_junk,  # repair text (strip loop / &lt), don't drop
        "music_only": c.musik,
        "filler_low_wps": c.filler_only & (c.wps < 0.5),
        "low_wps": (c.wps < 0.3) & ~c.filler_only,  # informational: half are short real replies
        "silence_after": (c.gap_after > 120) & ~c.is_last,
        "dead_tail": c.is_last & (c.gap_after > 120),
    }
    c["reason"] = ""
    for name, m in reasons.items():
        c.loc[m, "reason"] = c.loc[m, "reason"].where(c.loc[m, "reason"] == "", c.loc[m, "reason"] + ",") + name
    # gap reasons describe the *space after* a chunk, not the chunk itself, so they don't drop it
    # audited 24 samples per reason (29 Nov): these are the ones that are junk >~75% of the time
    drop = ["black_silent", "slate_silent", "noise_silent", "music_only", "filler_low_wps", "talking_clock"]
    c["keep"] = ~pd.concat([reasons[r] for r in drop], axis=1).any(axis=1)
    c.attrs["black_thr"] = thr
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("transcripts_v2.lance"))
    a = ap.parse_args()
    c = build(a.db)
    cols = [*KEYS, "start", "end", "duration", "words", "wps", "gap_before", "gap_after", "is_last", "doc_coverage",
            "filler_only", "musik", "talking_clock", "loop_ratio", "html_junk", "dup_docs", *CAPTION_FLAGS, "frame_black_sim",
            "frame_black", "frame_slate_sim", "frame_slate", "visual_useless", "caption", "text", "atlas_img_cluster", "atlas_cap_cluster", "atlas_cluster", "reason", "keep"]
    lance.write_dataset(pa.Table.from_pandas(c[cols], preserve_index=False), str(a.db / "chunk_signals.lance"), mode="overwrite")

    print(f"frame_black_sim threshold: {c.attrs['black_thr']:.3f}")
    r = c.reason.str.split(",").explode()
    r = r[r != ""]
    print("chunks per reason:\n" + r.value_counts().to_string())
    gaps = c.gap_after.where(c.gap_after > 120, 0).sum() / 3600
    print(f"\ndrop (keep=False): {(~c.keep).sum()} chunks = {c.duration[~c.keep].sum() / 3600:.1f} h")
    print(f"silent spans >120s after chunks (incl. tails): {gaps:.0f} h  → cut from media, not chunks")
    print(f"wrote {a.db / 'chunk_signals.lance'} ({len(c)} rows)")


if __name__ == "__main__":
    main()
