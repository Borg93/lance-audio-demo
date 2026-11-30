"""Transcript + caption for every flagged chunk → input/atlas_tool/data/flagged.json (for the Flagged
chunks grid, which would otherwise pull a 360 KB details file per card). Reads only the tool's own export.

    python3 scripts/quality/build_flagged_text.py
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

OUT = Path("input/atlas_tool/data")


def main() -> None:
    meta = json.loads((OUT / "meta.json").read_text())
    n, per = meta["n"], meta["thumb"]["per_sheet"]
    off = next(l["offset"] for l in meta["layout"] if l["name"] == "flags")
    flags = struct.unpack_from(f"<{n}I", (OUT / "points.bin").read_bytes(), off)
    mask = sum(1 << i for i, f in enumerate(meta["flags"]) if not f.startswith("cap_"))
    idx, text, cap = [], [], []
    for k in range(meta["thumb"]["sheets"]):
        hit = [i for i in range(k * per, min(n, (k + 1) * per)) if flags[i] & mask]
        if not hit:
            continue
        d = json.loads((OUT / "details" / f"{k}.json").read_text())
        for i in hit:
            idx.append(i)
            text.append(d["text"][i - k * per])
            cap.append(d["caption"][i - k * per])
    (OUT / "flagged.json").write_text(json.dumps({"idx": idx, "text": text, "caption": cap}, ensure_ascii=False))
    print(f"flagged chunks: {len(idx)} → {OUT / 'flagged.json'} ({(OUT / 'flagged.json').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
