"""Sanity check: for each degradation x severity, degrade crops of a few V* images, restore with the
matched tool (and bicubic / generalist), report PSNR/SSIM vs the clean crop, and save visual grids."""
import glob
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data, degrade, restorers  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "check_restorers")
os.makedirs(OUT, exist_ok=True)

CANDIDATES = {
    "lowres": ["bicubic", "sr_esrnet", "sr_esrgan"],
    "gauss_blur": ["identity", "deblur_defocus", "deblur_motion", "sr_esrgan"],
    "motion_blur": ["identity", "deblur_motion", "deblur_defocus", "sr_esrgan"],
    "noise": ["identity", "denoise_restormer", "denoise_scunet", "sr_esrgan"],
    "lowlight": ["identity", "lowlight_zerodce", "lowlight_gamma"],
    "jpeg": ["identity", "dejpeg_fbcnn", "sr_esrgan"],
}


def target_crop(s, img):
    x, y, w, h = s.meta["bbox"][0]
    pad = max(w, h)
    return img.crop((max(0, x - pad), max(0, y - pad), min(img.size[0], x + w + pad), min(img.size[1], y + h + pad)))


def main(n=6):
    samples = data.load("vstar")[:: max(1, 191 // n)][:n]
    rows = []
    for deg, tools in CANDIDATES.items():
        for sev in (1, 2, 3):
            stats = {t: [] for t in tools}
            grid = []
            for s in samples:
                full = Image.open(s.image_path).convert("RGB")
                d_full = degrade.apply(full, deg, sev, key=s.id)
                f = d_full.size[0] / full.size[0]
                clean_crop = target_crop(s, full)
                # same region in the degraded image
                x, y, w, h = s.meta["bbox"][0]
                pad = max(w, h)
                box = (max(0, x - pad), max(0, y - pad), min(full.size[0], x + w + pad), min(full.size[1], y + h + pad))
                d_crop = d_full.crop(tuple(round(v * f) for v in box))
                row = [clean_crop, d_crop]
                for t in tools:
                    t0 = time.time()
                    r = restorers.apply(t, d_crop)
                    dt = time.time() - t0
                    rr = r.resize(clean_crop.size, Image.BICUBIC)
                    a, b = np.asarray(clean_crop), np.asarray(rr)
                    stats[t].append((psnr(a, b), ssim(a, b, channel_axis=2), dt))
                    row.append(r)
                grid.append(row)
            for t in tools:
                v = np.array(stats[t])
                rows.append((deg, sev, t, *v.mean(0)))
                print(f"{deg:12s} s{sev} {t:18s} PSNR={v[:, 0].mean():6.2f} SSIM={v[:, 1].mean():.3f} t={v[:, 2].mean():.2f}s", flush=True)
            save_grid(grid, ["clean", f"{deg}{sev}"] + tools, os.path.join(OUT, f"{deg}_{sev}.jpg"))
    with open(os.path.join(OUT, "psnr.tsv"), "w") as fo:
        fo.write("degradation\tseverity\ttool\tpsnr\tssim\tseconds\n")
        for r in rows:
            fo.write("\t".join(str(round(x, 4)) if isinstance(x, float) else str(x) for x in r) + "\n")


def save_grid(grid, header, path, cell=256):
    H = len(grid) * cell + 20
    W = len(header) * cell
    canvas = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(canvas)
    for j, h in enumerate(header):
        dr.text((j * cell + 4, 4), h, fill="black")
    for i, row in enumerate(grid):
        for j, im in enumerate(row):
            im = im.resize((cell, cell), Image.NEAREST)
            canvas.paste(im, (j * cell, 20 + i * cell))
    canvas.save(path, quality=90)


if __name__ == "__main__":
    main()
