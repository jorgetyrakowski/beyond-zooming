"""Whole-image restoration with the FoundIR generalist (ICCV 2025), run in its own env (FOUNDIR_PY).

  $FOUNDIR_PY scripts/foundir_restore.py --src_dir data/e6_degraded/vstar/rain2 \
      --dst_dir data/cache/global/foundir/rain2 [--ids_file ids.txt] [--n 10]

Reads <src_dir>/<stem>.png, writes <dst_dir>/<stem>.png (same size; the layout of agent.global_cache_path),
skips existing outputs, appends per-image timing to --time_log. Same settings as FoundIR's test.py: residual
diffusion, 4 DDIM steps, model-2000.pt (EMA weights), 1024 tiles with 512 overlap averaged back.
Two changes: fp16 autocast by default (2.1x faster on an RTX 3090; outputs within 56-58 dB PSNR of fp32 on the
pilot images, i.e. invisible after 8-bit rounding; --precision fp32 for the original), and a tiling fix:
test.py's img2patch uses 1024 tiles even when a side is shorter than 1024 (an image with area > 1024^2 but a
short side < 1024 gets a negative offset); here a tile side is min(1024, image side).
The seed is reset per image, so an image's output does not depend on the order or the batch it ran in.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOUNDIR_DIR = os.environ.get("FOUNDIR_DIR")
if not FOUNDIR_DIR:
    sys.exit("set FOUNDIR_DIR (in .env.local) to the FoundIR checkout")
sys.path.insert(0, FOUNDIR_DIR)
os.chdir(FOUNDIR_DIR)  # src/model.py imports its 'metrics' package relative to the checkout
from ema_pytorch import EMA  # noqa: E402
from src.model import ResidualDiffusion, UnetRes  # noqa: E402

TILE, OVERLAP = 1024, 512


def build(weights, device):
    model = UnetRes(dim=64, dim_mults=(1, 2, 4, 8), num_unet=1, condition=True, objective="pred_res",
                    test_res_or_noise="res")
    diffusion = ResidualDiffusion(model, image_size=1024, timesteps=1000, delta_end=1.4e-3, sampling_timesteps=4,
                                  ddim_sampling_eta=0.0, objective="pred_res", loss_type="l1", condition=True,
                                  sum_scale=0.01, test_res_or_noise="res")
    ema = EMA(diffusion, beta=0.995, update_every=10)
    ema.load_state_dict(torch.load(weights, map_location="cpu")["ema"])
    net = ema.ema_model
    net.init()
    return net.eval().to(device)


def starts(n, tile, step):
    """Tile start offsets along one axis: every `step`, the last one flush with the border."""
    if n <= tile:
        return [0]
    s = list(range(0, n - tile, step))
    return s + [n - tile]


def run_one(net, x):
    out = net.sample(x, batch_size=1, last=True)
    return (out[-1] if isinstance(out, list) else out).float()


@torch.no_grad()
def restore(net, img, device, seed=10, precision="fp16"):
    with torch.autocast("cuda", dtype=torch.float16, enabled=precision == "fp16"):
        return _restore(net, img, device, seed)


def _restore(net, img, device, seed):
    x = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
    _, _, h, w = x.shape
    torch.manual_seed(seed)
    if h * w <= TILE * TILE:
        y = run_one(net, x)
    else:
        th, tw = min(TILE, h), min(TILE, w)
        acc = torch.zeros_like(x)
        cnt = torch.zeros((1, 1, h, w), device=device)
        for i in starts(h, th, th - OVERLAP if th > OVERLAP else th):
            for j in starts(w, tw, tw - OVERLAP if tw > OVERLAP else tw):
                acc[:, :, i:i + th, j:j + tw] += run_one(net, x[:, :, i:i + th, j:j + tw])
                cnt[:, :, i:i + th, j:j + tw] += 1
        y = acc / cnt
    y = (y[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_dir", required=True)
    ap.add_argument("--dst_dir", required=True)
    ap.add_argument("--ids_file", default=None, help="only these file stems (or sample ids)")
    ap.add_argument("--n", type=int, default=None, help="first n files (pilot)")
    ap.add_argument("--weights", default=os.path.join(FOUNDIR_DIR, "premodel", "model-2000.pt"))
    ap.add_argument("--time_log", default=os.path.join("results", "e6r", "foundir_time.tsv"))
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    a = ap.parse_args()
    a.time_log = os.path.join(ROOT, a.time_log)  # relative paths are relative to the repo (cwd is the checkout)
    src, dst = os.path.join(ROOT, a.src_dir), os.path.join(ROOT, a.dst_dir)
    names = sorted(f for f in os.listdir(src) if f.endswith(".png"))
    if a.ids_file:
        import re
        keep = {re.sub(r"[^\w]", "_", l.strip()) for l in open(os.path.join(ROOT, a.ids_file)) if l.strip()}
        names = [f for f in names if f[:-4] in keep]
    names = names[:a.n] if a.n else names
    todo = [f for f in names if not os.path.exists(os.path.join(dst, f))]
    print(f"[foundir] {a.src_dir}: {len(names)} images, {len(todo)} to do", flush=True)
    if not todo:
        return
    device = "cuda"
    net = build(a.weights, device)
    os.makedirs(dst, exist_ok=True)
    os.makedirs(os.path.dirname(a.time_log), exist_ok=True)
    log = open(a.time_log, "a")
    t_all = time.time()
    for k, f in enumerate(todo, 1):
        img = Image.open(os.path.join(src, f)).convert("RGB")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        out = restore(net, img, device, precision=a.precision)
        torch.cuda.synchronize()
        dt = time.time() - t0
        assert out.size == img.size
        p = os.path.join(dst, f)
        out.save(p + ".part.png", compress_level=1)
        os.replace(p + ".part.png", p)
        mem = torch.cuda.max_memory_allocated() / 2**30
        log.write(f"{a.src_dir}\t{a.precision}\t{f}\t{img.size[0]}\t{img.size[1]}\t{dt:.2f}\t{mem:.2f}\n")
        log.flush()
        if k % 10 == 0 or k == len(todo) or k <= 3:
            el = time.time() - t_all
            print(f"[foundir] {k}/{len(todo)} {img.size[0]}x{img.size[1]} {dt:.1f}s peak {mem:.1f} GiB  "
                  f"eta {el / k * (len(todo) - k) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
