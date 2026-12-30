"""E6R: clean images that either rule (any4 / gen, p(yes) > 0.5) would restore, i.e. the false alarms.

  python explore/e6r_flagged.py
Reads results/e6r/<bench>__clean__decide-e6any4__deepeyes.jsonl; writes the ids to
results/e6r/flagged_clean_<bench>.txt and the clean images as PNG to data/e6_degraded/clean0/<stem>.png
(the input folder for scripts/foundir_restore.py; FoundIR outputs go to the global cache under clean0/).
"""
import json
import os
import re
import sys

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data  # noqa: E402


def main():
    out = os.path.join(ROOT, "data", "e6_degraded", "clean0")
    os.makedirs(out, exist_ok=True)
    for bench in ("mmerw_ocr", "vstar"):
        recs = [json.loads(l) for l in open(os.path.join(ROOT, "results", "e6r",
                                                          f"{bench}__clean__decide-e6any4__deepeyes.jsonl"))]
        ids = sorted(r["id"] for r in recs if r["p_any4"] > 0.5 or r["p_gen"] > 0.5)
        with open(os.path.join(ROOT, "results", "e6r", f"flagged_clean_{bench}.txt"), "w") as f:
            f.write("".join(i + "\n" for i in ids))
        by_id = {s.id: s for s in data.load(bench)}
        for i in ids:
            p = os.path.join(out, re.sub(r"[^\w]", "_", i) + ".png")
            if not os.path.exists(p):
                Image.open(by_id[i].image_path).convert("RGB").save(p, compress_level=1)
        print(f"[flagged] {bench}: {len(ids)}/{len(recs)} clean images flagged by any4 or gen")


if __name__ == "__main__":
    main()
