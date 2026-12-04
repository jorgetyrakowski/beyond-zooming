"""Precompute crop restorations on the GPU (while vLLM is stopped) so crop-restoration runs do not spend hours
restoring on the CPU.

The first zoom of a restoration run is identical to the first zoom of the reference run it is listed with
(greedy decoding, same input until the first tool response), so its box is known in advance. Each restored crop is
written to agent.crop_cache_path(...), keyed by the box in DEGRADED-image pixels; agent.Episode reads it and falls
back to the CPU on a miss (later zooms, or the ~2-3% of boxes that vLLM nondeterminism moves).

Usage (normally as a queue line through scripts/gpu_window.sh):
  RESTORE_DEVICE=cuda python scripts/precompute_crops.py --bench mmerw_ocr \\
      --job motion_blur:2:deblur_dpir:results/e1/mmerw_ocr__motion_blur2__none__deepeyes.jsonl ...
"""
import argparse
import json
import os
import sys
import time

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import agent, data, degrade, restorers  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def first_boxes(path):
    out = {}
    for r in map(json.loads, open(os.path.join(ROOT, path))):
        zs = [c for c in r.get("tool_calls", []) if c.get("box") and c.get("name") == "image_zoom_in_tool"]
        if zs:
            out[r["id"]] = (zs[0]["box"], r["input_size"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="mmerw_ocr")
    ap.add_argument("--job", action="append", required=True, help="deg:sev:tool:reference_results.jsonl")
    a = ap.parse_args()
    samples = {s.id: s for s in data.load(a.bench)}
    for job in a.job:
        deg, sev, tool, ref = job.split(":", 3)
        sev = int(sev)
        boxes = first_boxes(ref)
        t0, n_new = time.time(), 0
        for sid, (box, size) in boxes.items():
            s = samples.get(sid)
            if s is None:
                continue
            img = degrade.apply(Image.open(s.image_path).convert("RGB"), deg, sev, key=sid)
            # same mapping as agent.Episode._zoom_postprocess
            b = tuple(box) if tuple(size) == img.size else agent.map_box(box, size, img.size)
            p = agent.crop_cache_path(sid, deg, sev, tool, b)
            if os.path.exists(p):
                continue
            out = restorers.apply(tool, img.crop(b), kernel=degrade.kernel(deg, sev, sid, img.size))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            out.save(p + ".tmp.png", compress_level=1)
            os.replace(p + ".tmp.png", p)
            n_new += 1
        print(f"[precompute_crops] {deg}{sev} {tool} <- {ref}: {n_new} new of {len(boxes)} "
              f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
