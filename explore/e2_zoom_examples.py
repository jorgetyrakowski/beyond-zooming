"""Visual examples of the grounding failure on V*: where DeepEyes zooms on the clean image, on the degraded image,
with the zoomed crop restored, and with the whole image restored first. Boxes: green = ground-truth target,
orange = first zoom box. Uses the recorded trajectories (E0/E1/E2), no server needed.

    python explore/e2_zoom_examples.py --deg motion_blur2 --n 3
    python explore/e2_zoom_examples.py --deg lowres2 --n 3

Writes results/zoom_examples/*.jpg (git-ignored: they contain benchmark images).
"""
import argparse
import json
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "explore"))
import e2_grounding_iou as g  # noqa: E402
from src import agent, degrade, restorers  # noqa: E402

OUT = os.path.join(ROOT, "results", "zoom_examples")
GREEN, ORANGE, TEXT = "#008a17", "#f47230", "#191919"
# whole-image restorer used in E2 for each degradation, and the crop policy file
GLOBAL = {"motion_blur2": ("global-oracle", "deblur_motion"), "lowres2": ("global-bicubic", "bicubic"),
          "gauss_blur2": ("global-oracle", "deblur_motion"), "noise2": ("global-oracle", "denoise_restormer")}
CROP = {"motion_blur2": "oracle", "lowres2": "forced-sr_esrgan", "gauss_blur2": "oracle", "noise2": "oracle"}


def load(tag, deg, pol):
    p = os.path.join(ROOT, "results", tag, f"vstar__{deg}__{pol}__deepeyes.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))}


def first_box(r, s):
    """First zoom box in original-image pixels, and its coverage of the GT target."""
    zs = [c for c in r["tool_calls"] if c.get("box")]
    if not zs:
        return None, 0.0
    W0, H0 = g.orig_size(s)
    fx, fy = W0 / r["input_size"][0], H0 / r["input_size"][1]
    b = zs[0]["box"]
    b = [b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy]
    gts = [[x, y, x + w, y + h] for x, y, w, h in s.meta["bbox"]]
    return b, max(g.iou(b, gt)[1] for gt in gts)


def crop(img, b, W0, H0):
    fx, fy = img.size[0] / W0, img.size[1] / H0
    return img.crop((round(b[0] * fx), round(b[1] * fy), round(b[2] * fx), round(b[3] * fy)))


def panel(ax_full, ax_crop, img, b, s, rec, title, crop_img=None):
    W0, H0 = g.orig_size(s)
    ax_full.imshow(img, extent=(0, W0, H0, 0))
    for x, y, w, h in s.meta["bbox"]:
        ax_full.add_patch(patches.Rectangle((x, y), w, h, fill=False, ec=GREEN, lw=2))
    if b:
        ax_full.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=ORANGE, lw=2))
    verdict = "right" if rec["correct"] else "wrong"
    ax_full.set_title(f"{title}\nanswer {rec.get('pred_letter') or '?'}: {verdict}", fontsize=9, color=TEXT)
    if b:
        ax_crop.imshow(crop_img if crop_img is not None else crop(img, b, W0, H0))
        ax_crop.set_title("what the zoom returns", fontsize=8, color=TEXT)
    for a in (ax_full, ax_crop):
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deg", default="motion_blur2")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    deg, sev = a.deg[:-1], int(a.deg[-1])
    gpol, gtool = GLOBAL[a.deg]
    clean, none = load("e0", "clean", "none"), load("e1", a.deg, "none")
    cropr, glob = load("e2", a.deg, CROP[a.deg]), load("e2", a.deg, gpol)
    picks = []
    for sid, rn in none.items():
        s = g.S.get(sid)
        if not s or not s.meta.get("bbox") or not all(sid in d for d in (clean, cropr, glob)):
            continue
        bc, cc = first_box(clean[sid], s)
        bn, cn = first_box(rn, s)
        bg, cg = first_box(glob[sid], s)
        # clean: hit and right; degraded: miss and wrong; whole-image restored: hit and right
        if clean[sid]["correct"] and cc >= 0.5 and not rn["correct"] and cn < 0.5 and glob[sid]["correct"] and cg >= 0.5:
            picks.append((sid, s))
    print(f"[examples] {a.deg}: {len(picks)} questions fit the pattern; drawing {min(a.n, len(picks))}")
    os.makedirs(OUT, exist_ok=True)
    for sid, s in picks[:a.n]:
        img0 = Image.open(s.image_path).convert("RGB")
        W0, H0 = img0.size
        imgd = degrade.apply(img0, deg, sev, key=sid)
        gp = agent.global_cache_path(sid, deg, sev, gtool)
        if os.path.exists(gp):
            imgg = Image.open(gp).convert("RGB")
        else:   # same path as agent.Episode (policy=global): restore, then back to the original size
            imgg = restorers.TOOLS[gtool](imgd)
            imgg = imgg if imgg.size == img0.size else imgg.resize(img0.size, Image.LANCZOS)
        bc, _ = first_box(clean[sid], s)
        bn, _ = first_box(none[sid], s)
        br, _ = first_box(cropr[sid], s)
        bg, _ = first_box(glob[sid], s)
        tool = restorers.FAMILY_TOOL[degrade.FAMILY[deg]] if CROP[a.deg] == "oracle" else CROP[a.deg].split("-")[1]
        rcrop = restorers.TOOLS[tool](crop(imgd, br, W0, H0)) if br else None
        fig, ax = plt.subplots(2, 4, figsize=(15, 6.6), gridspec_kw={"height_ratios": [2.2, 1]})
        panel(ax[0, 0], ax[1, 0], img0, bc, s, clean[sid], "clean image")
        panel(ax[0, 1], ax[1, 1], imgd, bn, s, none[sid], f"degraded ({a.deg}), no restoration")
        panel(ax[0, 2], ax[1, 2], imgd, br, s, cropr[sid], f"degraded, zoomed crop restored ({tool})", rcrop)
        panel(ax[0, 3], ax[1, 3], imgg, bg, s, glob[sid], f"whole image restored first ({gtool})")
        opts = "   ".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(s.options))
        q = textwrap.shorten(s.question, 140)
        fig.suptitle(f"{q}\n{opts}   (correct: {s.answer})", fontsize=10, color=TEXT, x=0.01, y=0.98, ha="left")
        fig.text(0.01, 0.005, "green = ground-truth target    orange = where DeepEyes zoomed (first zoom)",
                 fontsize=9, color=TEXT)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.05, wspace=0.05, hspace=0.25)
        name = f"{a.deg}__{sid.replace('/', '_')}.jpg"
        fig.savefig(os.path.join(OUT, name), dpi=110)
        plt.close(fig)
        print(f"[examples] wrote results/zoom_examples/{name}")


if __name__ == "__main__":
    main()
