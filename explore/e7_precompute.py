"""E7: fill the whole-image restoration cache (agent.global_cache_path) on the GPU while vLLM is stopped.

  RESTORE_DEVICE=cuda python explore/e7_precompute.py --oracle vstar mmerw_ocr --ids results/e7/mmerw_ocr300_ids.txt
  RESTORE_DEVICE=cuda python explore/e7_precompute.py --decisions results/e7/decisions_vstar.json --bench vstar
  RESTORE_DEVICE=cuda python explore/e7_precompute.py --queue results/e7/defer_queue.jsonl
Jobs: --oracle = every sample x E6 type at --severity with its E7 restorer; --decisions = design A's choices;
--queue = the restorations that design B2 episodes asked for. Existing cache files are skipped.
"""
import argparse
import json
import os
import sys
import time

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import agent, data, degrade, restorers  # noqa: E402

E7 = restorers.restorers_e7.FAMILY_E7
TYPES = ["overexposure_ev", "defocus_blur", "haze_veil", "rain", "snow", "underwater", "lowlight"]


def samples(bench, ids):
    s = data.load(bench)
    if ids:
        keep = set(open(ids).read().split())
        s = [x for x in s if x.id in keep]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", nargs="*", default=[])
    ap.add_argument("--decisions", nargs="*", default=[])
    ap.add_argument("--bench", nargs="*", default=[], help="benchmark of each --decisions file")
    ap.add_argument("--queue", nargs="*", default=[])
    ap.add_argument("--ids", default=None, help="mmerw_ocr only: restrict to these sample ids")
    ap.add_argument("--severity", type=int, default=2)
    a = ap.parse_args()
    jobs = set()  # (id, image path, degradation or None, severity, tool)
    for bench in a.oracle:
        for x in samples(bench, a.ids if bench == "mmerw_ocr" else None):
            for d in TYPES:
                jobs.add((x.id, x.image_path, d, a.severity, E7[degrade.FAMILY[d]]))
    for path, bench in zip(a.decisions, a.bench):
        path_of = {x.id: x.image_path for x in data.load(bench)}
        for key, fam in json.load(open(path)).items():
            sid, cond = key.split("|")
            if fam is None or cond not in ["clean"] + [f"{d}{a.severity}" for d in TYPES]:
                continue
            d, s = ("clean", 0) if cond == "clean" else (cond[:-1], int(cond[-1]))
            jobs.add((sid, path_of[sid], d, s, E7[fam]))
    for path in a.queue:
        for q in map(json.loads, open(path)):
            jobs.add((q["id"], q["image"], q["deg"], q["sev"], q["tool"]))
    todo = sorted((j for j in jobs if not os.path.exists(agent.global_cache_path(j[0], j[2], j[3], j[4]))),
                  key=lambda j: (j[4], j[0]))
    print(f"{len(jobs)} jobs, {len(todo)} to compute", flush=True)
    t0 = time.time()
    for i, (sid, path, d, s, tool) in enumerate(todo, 1):
        clean = Image.open(path).convert("RGB")
        img = degrade.apply(clean, d, s, key=sid)
        out = restorers.fit_to(restorers.apply(tool, img, whole_image=True), clean.size, tool)
        cache = agent.global_cache_path(sid, d, s, tool)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        out.save(cache + ".tmp.png", compress_level=1)
        os.replace(cache + ".tmp.png", cache)
        if i % 100 == 0 or i == len(todo):
            print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.2f}s/image", flush=True)


if __name__ == "__main__":
    main()
