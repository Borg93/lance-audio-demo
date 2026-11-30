"""Export what the pruning tool needs from Lance → input/atlas_tool/data/ (read-only on the DB).

  meta.json      counts, docs, flag names, map ranges, sheet layout
  points.bin     per chunk (Z-order of the image map): 3 maps × (x,y uint16, cluster int16),
                 doc uint16, chunk uint16, start/end float32, flags uint32, wps/ascore uint8
  stats.bin      per chunk, from the video measurements (input/quality_timeline): black/still/silent
                 share (0..254), median rms, median motion — uint8, 255 = not measured yet  (--stats-only refreshes)
  sheets/K.jpg   sprite sheet of 1024 thumbnails (80×64) from chunk_frames.frame_blob
  details/K.json transcript (≤300 chars) + caption for the points of sheet K
  thumbs/K/J.jpg one 160×128 thumbnail per point (sheet K, slot J) — for tooltips and grids, where
                 points are scattered and a whole 1 MB sheet per thumbnail would be wasteful  (--thumbs-only)
  emb.bin        int8[n,128]: frame embeddings reduced by uncentred PCA, for in-browser "find similar".
                 Checked against exact 2048-d cosine on 300 queries: recall@10 0.85, recall@100 0.88;
                 exact >= 0.95 maps to reduced >= 0.97 (p5), exact < 0.85 to reduced <= 0.80 (p99)  (--emb-only)
  reps/, reps.json  6 preview frames per cluster  (--reps-only)

    uv run --no-project --python 3.13 --with pylance --with pyarrow --with pandas --with pillow \
        python scripts/quality/build_atlas_tool.py            # full export
        python scripts/quality/build_atlas_tool.py --stats-only   # after more videos are measured
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lance
import numpy as np
import pandas as pd

KEYS = ["doc_id", "chunk_id"]
MAPS = {"img": ("atlas_img_x", "atlas_img_y", "atlas_img_cluster"),
        "txt": ("atlas_x", "atlas_y", "atlas_cluster"),
        "cap": ("atlas_cap_x", "atlas_cap_y", "atlas_cap_cluster")}
TW, TH, COLS = 80, 64, 32  # thumb size, sheet grid → 1024 thumbs per sheet
PER_SHEET = COLS * COLS

# Thresholds on the raw measurements (measure_media.py), calibrated on captioned frames of 105 videos:
# black frames have ymax == 16 exactly (clean p10: 202); speech rms p10 is -56 dB, gaps median -70 dB.
# "Still" means a digitally frozen picture; a noisy analogue slide still measures as moving (median 4.3).
BLACK_YMAX = 24    # brightest pixel at or below this → black picture
STILL_YDIF = 0.6   # mean luma change between samples below this → still picture
SILENT_DB = -60.0  # RMS level below this → silent


def zorder(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    def spread(v: np.ndarray) -> np.ndarray:
        v = v.astype(np.uint64)
        for s, m in ((16, 0x0000FFFF0000FFFF), (8, 0x00FF00FF00FF00FF), (4, 0x0F0F0F0F0F0F0F0F),
                     (2, 0x3333333333333333), (1, 0x5555555555555555)):
            v = (v | (v << np.uint64(s))) & np.uint64(m)
        return v
    return spread(x) | (spread(y) << np.uint64(1))


_ds = None


def make_sheet(args: tuple[str, str, int, list[int]]) -> int:
    from PIL import Image
    global _ds
    frames_uri, out, k, rowids = args
    if _ds is None:
        _ds = lance.dataset(frames_uri)
    sheet = Image.new("RGB", (TW * COLS, TH * COLS), (0, 0, 0))
    # keep each thumb at its point's slot: rows without a frame (-1) leave their slot black
    valid = [(pos, rid) for pos, rid in enumerate(rowids) if rid >= 0]
    blobs = _ds.take_blobs("frame_blob", ids=[rid for _, rid in valid]) if valid else []
    for (pos, _), b in zip(valid, blobs, strict=True):
        try:
            im = Image.open(io.BytesIO(b.read()))
            im.draft("RGB", (TW * 2, TH * 2))  # JPEG fast path: decode at reduced scale
            im = im.convert("RGB").resize((TW, TH), Image.BILINEAR)
            sheet.paste(im, ((pos % COLS) * TW, (pos // COLS) * TH))
        except Exception:
            pass  # unreadable frame stays black; the point still exists
    sheet.save(f"{out}/sheets/{k}.jpg", quality=72, optimize=True)
    return k


RW, RH, REPS, CL_PER_SHEET = 48, 38, 6, 64  # cluster previews: 6 thumbs per cluster, 64 clusters per sheet


def load_points(out: Path) -> tuple[dict, dict[str, np.ndarray]]:
    meta = json.loads((out / "meta.json").read_text())
    buf = (out / "points.bin").read_bytes()
    pts = {l["name"]: np.frombuffer(buf, dtype=l["dtype"], count=meta["n"], offset=l["offset"]) for l in meta["layout"]}
    return meta, pts


def make_rep_sheet(args: tuple[str, str, list[int]]) -> str:
    """One preview sheet: row r = cluster r of this sheet, REPS thumbs across; -1 slots stay black."""
    from PIL import Image
    global _ds
    frames_uri, path, rowids = args
    if _ds is None:
        _ds = lance.dataset(frames_uri)
    rows = (len(rowids) + REPS - 1) // REPS
    sheet = Image.new("RGB", (RW * REPS, RH * rows), (0, 0, 0))
    valid = [(pos, rid) for pos, rid in enumerate(rowids) if rid >= 0]
    for (pos, _), b in zip(valid, _ds.take_blobs("frame_blob", ids=[r for _, r in valid]) if valid else [], strict=True):
        try:
            im = Image.open(io.BytesIO(b.read()))
            im.draft("RGB", (RW * 2, RH * 2))
            sheet.paste(im.convert("RGB").resize((RW, RH), Image.BILINEAR), ((pos % REPS) * RW, (pos // REPS) * RH))
        except Exception:
            pass
    sheet.save(path, quality=74, optimize=True)
    return path


def build_reps(db: Path, out: Path, workers: int) -> None:
    """Per map: clusters (>= 15 points) → 6 points nearest the centroid → small preview sheets + index."""
    meta, pts = load_points(out)
    keys = pd.DataFrame({"doc_id": [meta["docs"][d]["doc_id"] for d in pts["doc"]], "chunk_id": pts["chunk"].astype(np.int64)})
    fr = lance.dataset(str(db / "chunk_frames.lance"))
    rid = keys.merge(fr.to_table(columns=KEYS, with_row_id=True).to_pandas(), on=KEYS, how="left")._rowid.fillna(-1).astype(np.int64).to_numpy()
    (out / "reps").mkdir(exist_ok=True)
    jobs, index = [], {}
    for m in MAPS:
        x, y, c = pts[f"{m}_x"].astype(float), pts[f"{m}_y"].astype(float), pts[f"{m}_c"]
        ok = (x != 65535) & (c >= 0)
        ids = np.flatnonzero(ok)
        order = ids[np.argsort(c[ids], kind="stable")]
        cl_ids, starts = np.unique(c[order], return_index=True)
        bounds = list(starts) + [len(order)]
        entries, slots = {}, []
        for r, (cid, a, b) in enumerate(zip(cl_ids, bounds[:-1], bounds[1:])):
            members = order[a:b]
            if len(members) < 15:
                continue
            mx, my = x[members].mean(), y[members].mean()
            near = members[np.argsort((x[members] - mx) ** 2 + (y[members] - my) ** 2)[:REPS]]
            k, row = divmod(len(entries), CL_PER_SHEET)
            entries[int(cid)] = [k, row, near.tolist()]
            slots.extend(list(near) + [-1] * (REPS - len(near)))
        index[m] = entries
        for k in range((len(entries) + CL_PER_SHEET - 1) // CL_PER_SHEET):
            chunk = slots[k * CL_PER_SHEET * REPS:(k + 1) * CL_PER_SHEET * REPS]
            jobs.append((str(db / "chunk_frames.lance"), str(out / "reps" / f"{m}_{k}.jpg"), [int(rid[i]) if i >= 0 else -1 for i in chunk]))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        list(ex.map(make_rep_sheet, jobs))
    (out / "reps.json").write_text(json.dumps({"w": RW, "h": RH, "reps": REPS, "maps": index}))
    print(f"cluster previews: {sum(len(v) for v in index.values())} clusters, {len(jobs)} sheets")


def touch_build(out: Path, **extra: object) -> None:
    """Bump meta.build (the cache-busting id the page appends to every data URL) and merge ``extra``."""
    meta = json.loads((out / "meta.json").read_text())
    meta.update(extra)
    meta["build"] = int(time.time())
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))


def point_rowids(db: Path, out: Path) -> np.ndarray:
    """chunk_frames _rowid per point, in point order (-1 = the chunk has no frame)."""
    meta, pts = load_points(out)
    keys = pd.DataFrame({"doc_id": [meta["docs"][d]["doc_id"] for d in pts["doc"]], "chunk_id": pts["chunk"].astype(np.int64)})
    fr = lance.dataset(str(db / "chunk_frames.lance")).to_table(columns=KEYS, with_row_id=True).to_pandas()
    return keys.merge(fr, on=KEYS, how="left")._rowid.fillna(-1).astype(np.int64).to_numpy()


BW, BH = 160, 128  # individual thumbnail size (2× the sheet thumbs)


def make_thumbs(args: tuple[str, str, int, list[int]]) -> int:
    from PIL import Image
    global _ds
    frames_uri, out, k, rowids = args
    if _ds is None:
        _ds = lance.dataset(frames_uri)
    d = Path(out) / "thumbs" / str(k)
    d.mkdir(parents=True, exist_ok=True)
    valid = [(pos, rid) for pos, rid in enumerate(rowids) if rid >= 0]
    for (pos, _), b in zip(valid, _ds.take_blobs("frame_blob", ids=[r for _, r in valid]) if valid else [], strict=True):
        try:
            im = Image.open(io.BytesIO(b.read()))
            im.draft("RGB", (BW * 2, BH * 2))
            im.convert("RGB").resize((BW, BH), Image.BILINEAR).save(d / f"{pos}.jpg", quality=70)
        except Exception:
            pass  # no file → the page shows a black box
    return k


def build_thumbs(db: Path, out: Path, workers: int) -> None:
    rid = point_rowids(db, out)
    jobs = [(str(db / "chunk_frames.lance"), str(out), k, rid[k * PER_SHEET:(k + 1) * PER_SHEET].tolist())
            for k in range((len(rid) + PER_SHEET - 1) // PER_SHEET)
            if not (out / "thumbs" / str(k) / ".done").exists()]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for i, k in enumerate(ex.map(make_thumbs, jobs), 1):
            (out / "thumbs" / str(k) / ".done").touch()
            if i % 20 == 0 or i == len(jobs):
                print(f"  thumbs {i}/{len(jobs)} sheets", flush=True)
    touch_build(out, thumbs={"w": BW, "h": BH})


def build_emb(db: Path, out: Path, dim: int = 128) -> None:
    meta, pts = load_points(out)
    keys = pd.DataFrame({"doc_id": [meta["docs"][d]["doc_id"] for d in pts["doc"]], "chunk_id": pts["chunk"].astype(np.int64)})
    t = lance.dataset(str(db / "chunk_frames.lance")).to_table(columns=[*KEYS, "frame_embedding"])
    src = t.select(KEYS).to_pandas()
    src["row"] = np.arange(len(src))
    row = keys.merge(src, on=KEYS, how="left").row
    emb = np.stack(t.column("frame_embedding").to_numpy(zero_copy_only=False)).astype(np.float32)
    e = np.zeros((len(keys), emb.shape[1]), np.float32)
    has = row.notna().to_numpy()
    e[has] = emb[row[has].astype(np.int64).to_numpy()]
    e /= np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-9, None)
    rng = np.random.default_rng(0)
    sample = e[rng.choice(len(e), min(30000, len(e)), replace=False)]
    _, _, vt = np.linalg.svd(sample, full_matrices=False)  # uncentred: keeps cosine ranking closest to exact
    z = e @ vt[:dim].T
    z /= np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-9, None)
    q = np.clip(np.round(z * (127 / np.percentile(np.abs(z), 99.9))), -127, 127).astype(np.int8)
    q[~has] = 0
    (out / "emb.bin").write_bytes(q.tobytes())
    touch_build(out, emb={"dim": dim})
    print(f"emb.bin: {q.shape}, {q.nbytes / 1e6:.1f} MB, {int((~has).sum())} points without a frame")


def chunk_stats(order: pd.DataFrame, cache: Path) -> np.ndarray:
    """uint8[n,5]: black, still, silent share (×254), rms (dB+120)×2, motion×10; 255 = unmeasured."""
    out = np.full((len(order), 5), 255, np.uint8)
    by_file = {f: g for f, g in order.groupby("audio_path")}
    for f, g in by_file.items():
        p = cache / f"{Path(f).stem}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        st = r["step"]
        ymax, ydif, rms = (np.array(r[k], float) for k in ("ymax", "ydif", "rms"))
        for idx, s, e in zip(g.index, g.start, g.end):
            a, b = int(s / st), max(int(s / st) + 1, int(e / st))
            ym, yd, rm = ymax[a:b], ydif[a:b], rms[a:b]
            if not len(ym):
                continue
            # shares are scaled to 0..254 so that 255 stays free as the "not measured" marker
            out[idx, 0] = round(254 * np.nanmean(ym <= BLACK_YMAX))
            out[idx, 1] = round(254 * np.nanmean(yd < STILL_YDIF))
            out[idx, 2] = round(254 * np.nanmean(np.nan_to_num(rm, nan=0) < SILENT_DB))
            med = np.nanmedian(rm) if np.isfinite(rm).any() else np.nan
            out[idx, 3] = 254 if np.isnan(med) else int(np.clip((med + 120) * 2, 0, 240))
            out[idx, 4] = int(np.clip(np.nanmedian(yd) * 10, 0, 254)) if np.isfinite(yd).any() else 254
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("transcripts_v2.lance"))
    ap.add_argument("--out", type=Path, default=Path("input/atlas_tool/data"))
    ap.add_argument("--cache", type=Path, default=Path("input/quality_timeline"))
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--reps-only", action="store_true", help="only (re)build the cluster preview sheets")
    ap.add_argument("--thumbs-only", action="store_true", help="only (re)build the individual thumbnails")
    ap.add_argument("--emb-only", action="store_true", help="only (re)build emb.bin")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    out = a.out
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    (out / "details").mkdir(parents=True, exist_ok=True)

    if a.reps_only:
        build_reps(a.db, out, a.workers)
        touch_build(out)
        return
    if a.thumbs_only:
        build_thumbs(a.db, out, a.workers)
        return
    if a.emb_only:
        build_emb(a.db, out)
        return
    if a.stats_only:
        order = pd.read_parquet(out / "order.parquet")
        stats = chunk_stats(order, a.cache)
        (out / "stats.bin").write_bytes(stats.tobytes())
        touch_build(out, measured_videos=len(list(a.cache.glob("*.json"))))
        print(f"stats refreshed: {(stats[:, 0] != 255).sum()} of {len(stats)} chunks measured")
        return

    c = lance.dataset(str(a.db / "chunks.lance")).to_table(
        columns=[*KEYS, "audio_path", "start", "end", "text", "alignments_json", *[col for m in MAPS.values() for col in m]]
    ).to_pandas()
    sig = lance.dataset(str(a.db / "chunk_signals.lance")).to_table().to_pandas()
    docs = lance.dataset(str(a.db / "documents.lance")).to_table(columns=["doc_id", "audio_path", "namn", "duration"]).to_pandas()
    c = c.merge(sig[[*KEYS, "reason", "keep", "visual_useless", "wps", "caption",
                     *[k for k in sig.columns if k.startswith("cap_")]]], on=KEYS, how="left")

    def ascore(js: str | None) -> float:
        w = [x["score"] for g in json.loads(js or "[]") for x in g.get("words", []) if x.get("score") is not None]
        return float(np.mean(w)) if w else np.nan

    c["ascore"] = c.alignments_json.map(ascore)
    c = c.drop(columns="alignments_json")

    # flags: every reason + drop/visual + caption flags
    reasons = sorted({r for rs in c.reason.fillna("") for r in rs.split(",") if r})
    capf = sorted(k for k in c.columns if k.startswith("cap_"))
    flag_names = reasons + ["drop", "visual_useless"] + capf
    flags = np.zeros(len(c), np.uint32)
    rs = c.reason.fillna("")
    for i, name in enumerate(flag_names):
        if name in reasons:
            m = rs.str.contains(rf"(?:^|,){name}(?:,|$)", regex=True).to_numpy()
        elif name == "drop":
            m = ~c.keep.fillna(True).astype(bool).to_numpy()
        elif name == "visual_useless":
            m = c.visual_useless.fillna(False).astype(bool).to_numpy()
        else:
            m = c[name].fillna(False).astype(bool).to_numpy()
        flags |= (m.astype(np.uint32) << np.uint32(i))

    # Z-order by the image map so each 1024-thumb sheet covers a compact region of it
    ix, iy, _ = MAPS["img"]
    valid = c[ix].notna() & c[iy].notna()
    xr = (c[ix].min(), c[ix].max())
    yr = (c[iy].min(), c[iy].max())
    qx = np.where(valid, ((c[ix] - xr[0]) / (xr[1] - xr[0]) * 65535), 0).astype(np.uint32)
    qy = np.where(valid, ((c[iy] - yr[0]) / (yr[1] - yr[0]) * 65535), 0).astype(np.uint32)
    order_idx = np.argsort(zorder(qx, qy), kind="stable")
    c = c.iloc[order_idx].reset_index(drop=True)
    flags = flags[order_idx]
    n = len(c)

    doc_index = {d: i for i, d in enumerate(docs.doc_id)}
    cols, ranges = {}, {}
    for name, (xc, yc, cc) in MAPS.items():
        x, y = c[xc].to_numpy(float), c[yc].to_numpy(float)
        lo, hi = (np.nanmin(x), np.nanmin(y)), (np.nanmax(x), np.nanmax(y))
        ranges[name] = [lo[0], lo[1], hi[0], hi[1]]
        qxx = np.where(np.isnan(x), 65535, np.round((x - lo[0]) / (hi[0] - lo[0]) * 65534)).astype(np.uint16)
        qyy = np.where(np.isnan(y), 65535, np.round((y - lo[1]) / (hi[1] - lo[1]) * 65534)).astype(np.uint16)
        cols[f"{name}_x"], cols[f"{name}_y"] = qxx, qyy
        cols[f"{name}_c"] = c[cc].fillna(-2).astype(np.int16).to_numpy()
    cols["doc"] = c.doc_id.map(doc_index).astype(np.uint16).to_numpy()
    cols["chunk"] = c.chunk_id.astype(np.uint16).to_numpy()
    cols["start"] = c.start.astype(np.float32).to_numpy()
    cols["end"] = c.end.astype(np.float32).to_numpy()
    cols["flags"] = flags
    cols["wps"] = np.clip(c.wps.fillna(0) * 40, 0, 255).astype(np.uint8).to_numpy()
    cols["ascore"] = np.where(c.ascore.isna(), 255, np.clip(c.ascore * 254, 0, 254)).astype(np.uint8)

    layout, buf, off = [], bytearray(), 0
    for k, arr in cols.items():  # 4-byte align every array for typed-array views
        pad = (-off) % 4
        buf += b"\0" * pad
        off += pad
        layout.append({"name": k, "dtype": str(arr.dtype), "offset": off})
        buf += arr.tobytes()
        off += arr.nbytes
    (out / "points.bin").write_bytes(bytes(buf))

    c[["audio_path", "start", "end"]].to_parquet(out / "order.parquet")
    stats = chunk_stats(c[["audio_path", "start", "end"]], a.cache)
    (out / "stats.bin").write_bytes(stats.tobytes())

    n_sheets = (n + PER_SHEET - 1) // PER_SHEET
    for k in range(n_sheets):
        sl = slice(k * PER_SHEET, min(n, (k + 1) * PER_SHEET))
        (out / "details" / f"{k}.json").write_text(json.dumps(
            {"text": c.text.iloc[sl].fillna("").str.slice(0, 300).tolist(),
             "caption": c.caption.iloc[sl].fillna("").tolist()}, ensure_ascii=False))

    meta = {"n": n, "maps": ranges, "layout": layout, "flags": flag_names,
            "docs": [{"doc_id": d, "file": f, "title": t, "duration": float(du)}
                     for d, f, t, du in zip(docs.doc_id, docs.audio_path, docs.namn.fillna(""), docs.duration)],
            "thumb": {"w": TW, "h": TH, "cols": COLS, "per_sheet": PER_SHEET, "sheets": n_sheets},
            "measured_videos": len(list(a.cache.glob("*.json")))}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    print(f"points: {n}, flags: {len(flag_names)}, sheets: {n_sheets} — building thumbnails…", flush=True)

    fr = lance.dataset(str(a.db / "chunk_frames.lance"))
    rid = fr.to_table(columns=KEYS, with_row_id=True).to_pandas()
    rid = c[KEYS].merge(rid, on=KEYS, how="left")._rowid
    jobs = []
    for k in range(n_sheets):
        if (out / "sheets" / f"{k}.jpg").exists():
            continue
        ids = rid.iloc[k * PER_SHEET:(k + 1) * PER_SHEET].fillna(-1).astype(np.int64).tolist()
        jobs.append((str(a.db / "chunk_frames.lance"), str(out), k, ids))
    # spawn, not fork: Lance's runtime threads in this process don't survive a fork
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for i, k in enumerate(ex.map(make_sheet, jobs), 1):
            if i % 20 == 0 or i == len(jobs):
                print(f"  sheets {i}/{len(jobs)}", flush=True)
    build_reps(a.db, out, a.workers)
    build_thumbs(a.db, out, a.workers)
    build_emb(a.db, out)
    print("done")


if __name__ == "__main__":
    main()
