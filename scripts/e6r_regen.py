"""E6R: regenerate the teammate's E6 degraded images locally instead of downloading the Drive zips (quota).

  python scripts/e6r_regen.py --type rain --sets vstar:3 [--ref origin/e6-degradation-detection] [--workers 16]
Writes data/e6_degraded/<bench>/<type><sev>/<stem(id)>.png, the layout of explore/e6_export.py on the teammate's
branch, with that branch's src/degrade.py (taken with `git show <ref>:src/degrade.py`, loaded as a module, never
copied into src/). Every random part of a degradation is seeded by the sample id, so the images are the exported
ones; e6r.sh checks this afterwards by comparing the stage-1 p(yes) with the teammate's E6 probe on the same
images. Existing files are skipped; writes are atomic (.part, then rename).
"""
import argparse
import importlib.util
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data  # noqa: E402

MOD = os.path.join(ROOT, "data", "e6_teammate_degrade.py")  # data/ is gitignored
_deg = None


def stem(sid):
    return re.sub(r"[^\w]", "_", sid)


def _module():
    global _deg
    if _deg is None:
        spec = importlib.util.spec_from_file_location("e6_degrade", MOD)
        _deg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_deg)
    return _deg


def one(sid, image_path, t, sev, out):
    p = os.path.join(out, stem(sid) + ".png")
    if os.path.exists(p):
        return 0
    img = Image.open(image_path).convert("RGB")
    _module().apply(img, t, sev, key=sid).save(p + ".part", "PNG", compress_level=1)
    os.replace(p + ".part", p)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True)
    ap.add_argument("--sets", nargs="+", required=True, help="bench:severity, e.g. vstar:3")
    ap.add_argument("--ref", default="origin/e6-degradation-detection")
    ap.add_argument("--root", default=os.path.join(ROOT, "data", "e6_degraded"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    src = subprocess.run(["git", "-C", ROOT, "show", f"{a.ref}:src/degrade.py"], check=True,
                         capture_output=True, text=True).stdout
    with open(MOD, "w") as f:
        f.write(src)
    if a.type not in _module().FUNCS:
        sys.exit(f"{a.type} is not a degradation of {a.ref}")
    for bs in a.sets:
        bench, sev = bs.split(":")[0], int(bs.split(":")[1])
        out = os.path.join(a.root, bench, f"{a.type}{sev}")
        os.makedirs(out, exist_ok=True)
        samples = data.load(bench)
        with ProcessPoolExecutor(a.workers) as ex:
            n = sum(ex.map(one, [s.id for s in samples], [s.image_path for s in samples],
                           [a.type] * len(samples), [sev] * len(samples), [out] * len(samples)))
        print(f"[regen] {bench} {a.type}{sev}: {n} written, {len(samples)} samples", flush=True)


if __name__ == "__main__":
    main()
