"""Save every E6 degraded image as lossless PNG, to share the exact inputs with teammates.

  python explore/e6_export.py [--benches vstar mmerw_ocr] [--workers 20] [--out data/e6_degraded]
Writes <out>/<bench>/<deg><sev>/<sample id>.png for 7 types x 3 severities, plus <out>/<bench>/manifest.jsonl.
The images match the E6 runs because the random parts of each degradation depend only on the sample id.
They are derived from benchmark images, so they stay out of git (dataset licences).
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data, degrade  # noqa: E402

TYPES = degrade.DEGRADATIONS_E6 + ["lowlight"]


def stem(sid):
    return re.sub(r"[^\w]", "_", sid)


def export(sid, image_path, bench_dir):
    """Write the 21 degraded versions of one sample; skip files that exist. Returns the number written."""
    todo = [(d, s) for d in TYPES for s in (1, 2, 3)
            if not os.path.exists(os.path.join(bench_dir, f"{d}{s}", stem(sid) + ".png"))]
    if not todo:
        return 0
    img = Image.open(image_path).convert("RGB")
    for d, s in todo:
        p = os.path.join(bench_dir, f"{d}{s}", stem(sid) + ".png")
        degrade.apply(img, d, s, key=sid).save(p + ".part", "PNG", compress_level=1)
        os.replace(p + ".part", p)  # a killed run never leaves a truncated PNG behind
    return len(todo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benches", nargs="+", default=["vstar", "mmerw_ocr"])
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "e6_degraded"))
    a = ap.parse_args()
    for bench in a.benches:
        samples = data.load(bench)
        bench_dir = os.path.join(a.out, bench)
        for d in TYPES:
            for s in (1, 2, 3):
                os.makedirs(os.path.join(bench_dir, f"{d}{s}"), exist_ok=True)
        with open(os.path.join(bench_dir, "manifest.jsonl"), "w") as f:
            for x in samples:
                f.write(json.dumps({"id": x.id, "file": stem(x.id) + ".png", "source": os.path.relpath(x.image_path, ROOT),
                                    "question": x.question, "options": x.options, "answer": x.answer}) + "\n")
        done = 0
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(export, x.id, x.image_path, bench_dir) for x in samples]
            for i, fu in enumerate(futs, 1):
                done += fu.result()
                if i % 50 == 0 or i == len(futs):
                    print(f"{bench}: {i}/{len(futs)} samples, {done} images written", flush=True)


if __name__ == "__main__":
    main()
