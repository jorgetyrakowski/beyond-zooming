"""Sanity check of the OCR-phase restorers on real MME-RealWorld OCR zoom crops (no server needed).

For N questions, take the region DeepEyes zoomed into on the clean image, degrade the whole image, restore that
region with each tool and measure PSNR against the clean region (low resolution: after resizing to the clean size).

    RESTORE_DEVICE=cuda python explore/o_check_restorers.py --n 20      (when vLLM is not running)
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import agent, data, degrade, restorers  # noqa: E402

TOOLS = {"lowres": ["bicubic", "sr_esrgan", "sr_swinir"],
         "motion_blur": ["identity", "deblur_motion", "deblur_dpir"],
         "gauss_blur": ["identity", "deblur_defocus", "deblur_motion", "deblur_dpir"]}


def psnr(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return 10 * np.log10(255 ** 2 / max(1e-6, ((a - b) ** 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    S = {s.id: s for s in data.load("mmerw_ocr")}
    recs = [json.loads(l) for l in open(os.path.join(ROOT, "results/e1/mmerw_ocr__clean__none__deepeyes.jsonl"))]
    recs = [r for r in recs if any(c.get("box") for c in r["tool_calls"])][: a.n]
    res = {}
    for r in recs:
        s = S[r["id"]]
        clean = Image.open(s.image_path).convert("RGB")
        box = [c for c in r["tool_calls"] if c.get("box")][0]["box"]
        ref = clean.crop(tuple(box))
        for deg, tools in TOOLS.items():
            img = degrade.apply(clean, deg, 2, key=s.id)
            b = agent.map_box(box, clean.size, img.size)
            region = img.crop(b)
            k = degrade.kernel(deg, 2, s.id, img.size)
            for t in tools:
                out = restorers.apply(t, region, kernel=k)
                out = out if out.size == ref.size else out.resize(ref.size, Image.BICUBIC)
                res.setdefault((deg, t), []).append(psnr(out, ref))
    for (deg, t), v in res.items():
        print(f"{deg:12s} {t:16s} PSNR {np.mean(v):6.2f} dB  (n={len(v)})")


if __name__ == "__main__":
    main()
