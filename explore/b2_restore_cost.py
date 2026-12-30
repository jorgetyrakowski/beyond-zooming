"""B2 cost: wall time of one whole-image restoration, per image, same code path as precompute_global.py
(degrade -> restorers.apply(whole_image=True) -> resize back to the original size).
Run in a GPU window so the GPU is not shared with vLLM:
  bash scripts/gpu_window.sh explore/b2_restore_cost.py --n 50
Writes results/b2/restore_cost.json (per-image times + summary)."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data, degrade, restorers  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--bench", default="mmerw_ocr")
p.add_argument("--n", type=int, default=50)
p.add_argument("--conds", default="clean:0,lowres:2,motion_blur:2")
p.add_argument("--tools", default="sr_swinir,bicubic,deblur_motion")
p.add_argument("--out", default=os.path.join(ROOT, "results", "b2", "restore_cost.json"))
a = p.parse_args()

samples = data.load(a.bench)
samples = samples[:: max(1, len(samples) // a.n)][: a.n]   # spread over the (category-sorted) list
sync = torch.cuda.synchronize if restorers.DEVICE == "cuda" else (lambda: None)
# which restorer belongs to which degradation (clean is timed with every tool: the false-alarm cost)
fits = {"lowres": {"sr_swinir", "bicubic"}, "motion_blur": {"deblur_motion"}}

rows = []
for cond in a.conds.split(","):
    deg, sev = cond.split(":")[0], int(cond.split(":")[1])
    for tool in a.tools.split(","):
        if deg != "clean" and tool not in fits.get(deg, set()):
            continue
        # warm-up (model load, cudnn autotune) on the first image, not timed
        s0 = samples[0]
        img0 = degrade.apply(Image.open(s0.image_path).convert("RGB"), deg, sev, key=s0.id)
        restorers.apply(tool, img0, whole_image=True, kernel=degrade.kernel(deg, sev, s0.id, img0.size))
        for s in samples:
            clean = Image.open(s.image_path).convert("RGB")
            img = degrade.apply(clean, deg, sev, key=s.id)
            sync()
            t = time.perf_counter()
            out = restorers.apply(tool, img, whole_image=True, kernel=degrade.kernel(deg, sev, s.id, img.size))
            sync()
            t_model = time.perf_counter() - t
            if out.size != clean.size:
                out = out.resize(clean.size, Image.LANCZOS)
            rows.append({"id": s.id, "deg": deg, "sev": sev, "tool": tool, "in_size": list(img.size),
                         "orig_size": list(clean.size), "time": t_model, "time_total": time.perf_counter() - t})
        ts = np.array([r["time_total"] for r in rows if r["deg"] == deg and r["tool"] == tool])
        print(f"[cost] {deg}{sev} {tool}: n={len(ts)} mean={ts.mean():.2f}s median={np.median(ts):.2f}s "
              f"max={ts.max():.2f}s device={restorers.DEVICE}", flush=True)

summary = {}
for r in rows:
    summary.setdefault(f"{r['deg']}{r['sev']}:{r['tool']}", []).append(r["time_total"])
summary = {k: {"n": len(v), "mean": float(np.mean(v)), "median": float(np.median(v)), "max": float(np.max(v))}
           for k, v in summary.items()}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"device": restorers.DEVICE, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "summary": summary, "rows": rows}, open(a.out, "w"), indent=1)
print(f"[cost] wrote {a.out}", flush=True)
