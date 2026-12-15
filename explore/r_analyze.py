"""R analysis (MME-RealWorld OCR): low-resolution accuracy against the visual-token budget the model receives,
and the paired comparisons that separate token budget from restored information.

    python explore/r_analyze.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import scoring  # noqa: E402

RUNS = {  # label -> (tag, condition)
    "clean": ("e1", "clean__none"),
    "lowres x2": ("e1", "lowres1__none"),
    "lowres x4": ("e1", "lowres2__none"),
    "lowres x4 + nearest (original size)": ("r1", "lowres2__global-nearest"),
    "lowres x4 + bicubic x2 (size unknown)": ("r1", "lowres2__global-bicubic_x2"),
    "lowres x4 + bicubic (original size)": ("e2", "lowres2__global-bicubic"),
    "lowres x4 + SwinIR": ("o2", "lowres2__global-sr_swinir"),
    "lowres x4 + Real-ESRGAN": ("e2", "lowres2__global-sr_esrgan"),
    "camera-like x4": ("r2", "lowres_real2__none"),
    "camera-like x4 + bicubic": ("r2", "lowres_real2__global-bicubic"),
    "camera-like x4 + SwinIR": ("r2", "lowres_real2__global-sr_swinir"),
    "camera-like x4 + Real-ESRGAN": ("r2", "lowres_real2__global-sr_esrgan"),
    "camera-like x4 + Real-ESRNet": ("r2", "lowres_real2__global-sr_esrnet"),
    "camera-like x4 + bicubic x2 (size unknown)": ("r3", "lowres_real2__global-bicubic_x2"),
    "camera-like x2": ("r3", "lowres_real1__none"),
    "camera-like x2 + bicubic": ("r3", "lowres_real1__global-bicubic"),
}
PAIRS = [  # (a, b): is b different from a?
    ("lowres x4", "lowres x4 + nearest (original size)"),
    ("lowres x4 + nearest (original size)", "lowres x4 + bicubic (original size)"),
    ("lowres x4", "lowres x4 + bicubic x2 (size unknown)"),
    ("lowres x4 + bicubic x2 (size unknown)", "lowres x4 + bicubic (original size)"),
    ("lowres x2", "lowres x4 + bicubic x2 (size unknown)"),
    ("lowres x4", "camera-like x4"),
    ("camera-like x4", "camera-like x4 + bicubic"),
    ("camera-like x4 + bicubic", "camera-like x4 + SwinIR"),
    ("camera-like x4 + bicubic", "camera-like x4 + Real-ESRGAN"),
    ("camera-like x4 + bicubic", "camera-like x4 + Real-ESRNet"),
    ("camera-like x4 + SwinIR", "camera-like x4 + Real-ESRNet"),
    ("camera-like x4", "camera-like x4 + bicubic x2 (size unknown)"),
    ("camera-like x4 + bicubic x2 (size unknown)", "camera-like x4 + bicubic"),
    ("lowres x2", "camera-like x2"),
    ("camera-like x2", "camera-like x2 + bicubic"),
]


def load(tag, cond):
    p = os.path.join(ROOT, "results", tag, f"mmerw_ocr__{cond}__deepeyes.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None


def main():
    data = {k: load(*v) for k, v in RUNS.items()}
    print(f"{'condition':44s} {'n':>5s} {'acc':>5s} {'95% CI':>13s} {'visual tokens (median)':>23s}")
    for k, d in data.items():
        if d is None or len(d) < 1000:
            print(f"{k:44s}  ({'not run yet' if d is None else f'running, {len(d)} done'})")
            continue
        c = [r["correct"] for r in d.values()]
        _, lo, hi = scoring.bootstrap_ci(c)
        tok = np.median([r["visual_tokens"] for r in d.values()])
        print(f"{k:44s} {len(c):5d} {100 * np.mean(c):5.1f} [{100 * lo:5.1f},{100 * hi:5.1f}] {tok:23.0f}")
    print("\npaired (exact McNemar): b vs a")
    for a, b in PAIRS:
        if any(data[x] is None or len(data[x]) < 1000 for x in (a, b)):
            continue
        ids = sorted(set(data[a]) & set(data[b]))
        n01, n10, p = scoring.mcnemar([data[a][i]["correct"] for i in ids], [data[b][i]["correct"] for i in ids])
        da = 100 * np.mean([data[b][i]["correct"] for i in ids]) - 100 * np.mean([data[a][i]["correct"] for i in ids])
        print(f"  {b:40s} vs {a:40s} {da:+5.1f}  (+{n01}/-{n10}, p={p:.2g})")


if __name__ == "__main__":
    main()
