"""E6R: check the extracted E6 images against our benchmarks before any run.

  python explore/e6r_check_data.py --type rain
For mmerw_ocr severity 2 and vstar severities 2 and 3: one PNG per sample id (no missing, no extra), each the
size of the clean image (headers only), and the zip's manifest agrees with data.load (question, options, answer).
Exits non-zero on any mismatch.
"""
import argparse
import json
import os
import re
import sys

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data  # noqa: E402

SETS = [("mmerw_ocr", 2), ("vstar", 2), ("vstar", 3)]


def stem(sid):
    return re.sub(r"[^\w]", "_", sid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True)
    ap.add_argument("--sets", nargs="+", default=[f"{b}:{s}" for b, s in SETS], help="e.g. vstar:3")
    ap.add_argument("--root", default=os.path.join(ROOT, "data", "e6_degraded"))
    a = ap.parse_args()
    bad = 0
    for bench, sev in [(x.split(":")[0], int(x.split(":")[1])) for x in a.sets]:
        samples = data.load(bench)
        d = os.path.join(a.root, bench, f"{a.type}{sev}")
        files = {f[:-4] for f in os.listdir(d) if f.endswith(".png")}
        want = {stem(s.id): s for s in samples}
        missing, extra = set(want) - files, files - set(want)
        wrong = [k for k, s in want.items() if k in files
                 and Image.open(os.path.join(d, k + ".png")).size != Image.open(s.image_path).size]
        man_bad = 0
        mp = os.path.join(a.root, bench, "manifest.jsonl")
        if os.path.exists(mp):
            by_id = {s.id: s for s in samples}
            for r in map(json.loads, open(mp)):
                s = by_id.get(r["id"])
                man_bad += s is None or (r["question"], r["options"], r["answer"]) != (s.question, s.options, s.answer)
        ok = not (missing or extra or wrong or man_bad)
        bad += not ok
        print(f"[check] {bench} {a.type}{sev}: {len(files)} files for {len(want)} samples, missing {len(missing)}, "
              f"extra {len(extra)}, wrong size {len(wrong)}, manifest mismatches {man_bad}"
              f"{'' if os.path.exists(mp) else ' (no manifest)'} -> {'OK' if ok else 'FAIL'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
