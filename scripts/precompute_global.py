"""Precompute whole-image ("global") restorations into data/cache/global so that the global-baseline
runs never need GPU memory while vLLM is serving. Same code path as agent.Episode (policy=global).
Usage: RESTORE_DEVICE=cuda python scripts/precompute_global.py                    (E2 jobs)
       RESTORE_DEVICE=cuda python scripts/precompute_global.py --mixed mixed,mixedB  (E5c draws)
       RESTORE_DEVICE=cuda python scripts/precompute_global.py --job mmerw_ocr:motion_blur:2:deblur_dpir ...
(normally through scripts/gpu_window.sh, which first stops the vLLM unit)"""
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import agent, data, degrade, restorers, rules  # noqa: E402

MIXED = "--mixed" in sys.argv
DRAWS = sys.argv[sys.argv.index("--mixed") + 1].split(",") if MIXED and len(sys.argv) > sys.argv.index("--mixed") + 1 \
    else ["mixed"]
JOBS = [] if MIXED else [("vstar", "lowres", 2, "sr_esrgan"), ("vstar", "lowres", 3, "sr_esrgan")]
for d in ([] if MIXED else ["gauss_blur", "motion_blur", "noise", "lowlight", "jpeg"]):
    JOBS.append(("vstar", d, 2, restorers.FAMILY_TOOL[degrade.FAMILY[d]]))
JOBS += [] if MIXED else [("mmerw_ocr", "lowres", 2, "sr_esrgan"), ("mmerw_ocr", "lowres", 3, "sr_esrgan")]
# exact-match deblurring for Gaussian blur (FAMILY_TOOL uses the motion model for all blur)
JOBS += [] if MIXED else [("vstar", "gauss_blur", 2, "deblur_defocus")]

if MIXED:
    # E5c: per-sample (deg, sev); tools = oracle, generalist (sr_esrgan), and the image-rule prediction
    RULES = rules.load_rules(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                          "data", "rules_image.json"))
    for bench in ["vstar"]:
        for s, draw in [(s, d) for d in DRAWS for s in data.load(bench)]:
            deg, sev = degrade.resolve(draw, 0, s.id)
            img = degrade.apply(Image.open(s.image_path).convert("RGB"), deg, sev, key=s.id)
            tools = {restorers.FAMILY_TOOL[degrade.FAMILY[deg]], "sr_esrgan",
                     restorers.FAMILY_TOOL[rules.classify(rules.features(img), RULES)]} - {"identity"}
            JOBS += [(bench, deg, sev, t, s.id) for t in sorted(tools)]


# explicit jobs (OCR phase): --job bench:deg:sev:tool, repeatable; replaces the default list
if "--job" in sys.argv:
    JOBS = [(j.split(":")[0], j.split(":")[1], int(j.split(":")[2]), j.split(":")[3])
            for i, j in enumerate(sys.argv[1:], 1) if sys.argv[i - 1] == "--job"]

_LOADED = {}


def todo(job):
    bench = job[0]
    if bench not in _LOADED:
        _LOADED[bench] = data.load(bench)
    return [s for s in _LOADED[bench] if len(job) == 4 or s.id == job[4]]


for job in JOBS:
    bench, deg, sev, tool = job[:4]
    samples = todo(job)
    n_new = 0
    for s in samples:
        p = agent.global_cache_path(s.id, deg, sev, tool)
        if os.path.exists(p):
            continue
        clean = Image.open(s.image_path).convert("RGB")
        img = degrade.apply(clean, deg, sev, key=s.id)
        out = restorers.apply(tool, img, whole_image=True, kernel=degrade.kernel(deg, sev, s.id, img.size))
        if out.size != clean.size:
            out = out.resize(clean.size, Image.LANCZOS)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        out.save(p + ".tmp.png", compress_level=1)
        os.replace(p + ".tmp.png", p)
        n_new += 1
    if len(job) == 4 or n_new:
        print(f"[precompute] {bench} {deg}{sev} {tool}: {n_new} new, device={restorers.DEVICE}", flush=True)
print("[precompute] DONE", flush=True)
