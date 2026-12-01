"""Restoration toolbox: name -> callable(PIL) -> PIL.

Learned models are loaded with spandrel from the official release weights and run tiled in fp16
on the GPU. SR-type tools upscale by s = clip(sqrt(CROP_CAP / (w*h)), 1, 4) so that the output of a
learned SR model and of the bicubic control always have the same size (= same number of visual
tokens)."""
import math
import os
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "..", "weights")
CROP_CAP = 1024 * 1024  # max pixels of an upscaled crop

URLS = {
    "RealESRGAN_x4plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "RealESRNet_x4plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
    "motion_deblurring.pth": "https://github.com/swz30/Restormer/releases/download/v1.0/motion_deblurring.pth",
    "single_image_defocus_deblurring.pth": "https://github.com/swz30/Restormer/releases/download/v1.0/single_image_defocus_deblurring.pth",
    "gaussian_color_denoising_blind.pth": "https://github.com/swz30/Restormer/releases/download/v1.0/gaussian_color_denoising_blind.pth",
    "scunet_color_real_psnr.pth": "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
    "fbcnn_color.pth": "https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth",
    "zerodce_pp.pth": "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE_extension/main/Zero-DCE%2B%2B/snapshots_Zero_DCE%2B%2B/Epoch99.pth",
}

# Restorers default to the CPU: vLLM overshoots its GPU budget when encoding large images, and any
# client GPU allocation can make it crash. Set RESTORE_DEVICE=cuda only when vLLM is NOT running
# (e.g. scripts/precompute_global.py).
DEVICE = os.environ.get("RESTORE_DEVICE", "cpu")
if DEVICE == "cuda" and not torch.cuda.is_available():
    DEVICE = "cpu"
if DEVICE == "cpu":
    torch.set_num_threads(int(os.environ.get("RESTORE_THREADS", "12")))


def weight_path(name):
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    p = os.path.join(WEIGHTS_DIR, name)
    if not os.path.exists(p):
        print(f"[restorers] downloading {name}")
        urllib.request.urlretrieve(URLS[name], p + ".tmp")
        os.rename(p + ".tmp", p)
    return p


GLOBAL_CAP = 16384 * 28 * 28  # whole-image restoration: up to the model's max_pixels
_cap = CROP_CAP


def sr_scale(img):
    w, h = img.size
    return float(np.clip(math.sqrt(_cap / (w * h)), 1.0, 4.0))


def to_tensor(img):
    a = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)[None]


def to_pil(t):
    a = t[0].clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()
    return Image.fromarray((a * 255.0).round().astype(np.uint8))


@torch.no_grad()
def run_tiled(model, x, scale=1, tile=384, overlap=32, pad_to=8, half=True):
    """Run an image-to-image model in overlapping tiles with linear blending."""
    _, c, h, w = x.shape
    out = torch.zeros(1, c, h * scale, w * scale)
    weight = torch.zeros(1, 1, h * scale, w * scale)
    step = tile - overlap
    ys = list(range(0, max(h - overlap, 1), step)) if h > tile else [0]
    xs = list(range(0, max(w - overlap, 1), step)) if w > tile else [0]
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            y0_, x0_ = max(0, y1 - tile), max(0, x1 - tile)
            patch = x[:, :, y0_:y1, x0_:x1]
            ph, pw = patch.shape[2:]
            padh, padw = (-ph) % pad_to, (-pw) % pad_to
            if padh or padw:
                patch = F.pad(patch, (0, padw, 0, padh), mode="reflect" if min(ph, pw) > max(padh, padw) else "replicate")
            patch = patch.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=half and DEVICE == "cuda"):
                r = model(patch)
            if isinstance(r, (tuple, list)):
                r = r[0]
            r = r.float()[:, :, : ph * scale, : pw * scale].cpu()
            # linear ramp weights to blend the overlaps
            wy = torch.ones(ph * scale)
            wx = torch.ones(pw * scale)
            ramp = overlap * scale
            if ramp > 0:
                if y0_ > 0:
                    wy[:ramp] = torch.linspace(0.01, 1, ramp)
                if y1 < h:
                    wy[-ramp:] = torch.linspace(1, 0.01, ramp)
                if x0_ > 0:
                    wx[:ramp] = torch.linspace(0.01, 1, ramp)
                if x1 < w:
                    wx[-ramp:] = torch.linspace(1, 0.01, ramp)
            wm = (wy[:, None] * wx[None, :])[None, None]
            out[:, :, y0_ * scale:y1 * scale, x0_ * scale:x1 * scale] += r * wm
            weight[:, :, y0_ * scale:y1 * scale, x0_ * scale:x1 * scale] += wm
    return out / weight.clamp_min(1e-8)


# --------------------------------------------------------------------------- Zero-DCE++
class _CSDN(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.depth_conv = nn.Conv2d(i, i, 3, 1, 1, groups=i)
        self.point_conv = nn.Conv2d(i, o, 1, 1, 0)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class ZeroDCEpp(nn.Module):
    def __init__(self, scale_factor=1):
        super().__init__()
        f = 32
        self.scale_factor = scale_factor
        self.e_conv1, self.e_conv2, self.e_conv3, self.e_conv4 = _CSDN(3, f), _CSDN(f, f), _CSDN(f, f), _CSDN(f, f)
        self.e_conv5, self.e_conv6, self.e_conv7 = _CSDN(2 * f, f), _CSDN(2 * f, f), _CSDN(2 * f, 3)

    def forward(self, x):
        xd = x if self.scale_factor == 1 else F.interpolate(x, scale_factor=1 / self.scale_factor, mode="bilinear")
        r = F.relu
        x1 = r(self.e_conv1(xd)); x2 = r(self.e_conv2(x1)); x3 = r(self.e_conv3(x2)); x4 = r(self.e_conv4(x3))
        x5 = r(self.e_conv5(torch.cat([x3, x4], 1))); x6 = r(self.e_conv6(torch.cat([x2, x5], 1)))
        xr = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        if self.scale_factor != 1:
            xr = F.interpolate(xr, size=x.shape[2:], mode="bilinear")
        for _ in range(8):
            x = x + xr * (x * x - x)
        return x


# --------------------------------------------------------------------------- registry
_CACHE = {}


def _spandrel(fname):
    if fname not in _CACHE:
        import spandrel
        try:
            import spandrel_extra_arches
            spandrel_extra_arches.install()
        except Exception:
            pass
        m = spandrel.ModelLoader().load_from_file(weight_path(fname))
        _CACHE[fname] = m.eval().to(DEVICE)
    return _CACHE[fname]


def _zerodce():
    if "zerodce" not in _CACHE:
        m = ZeroDCEpp(scale_factor=1)
        sd = torch.load(weight_path("zerodce_pp.pth"), map_location="cpu")
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        m.load_state_dict(sd)
        _CACHE["zerodce"] = m.eval().to(DEVICE)
    return _CACHE["zerodce"]


def _resize_to(img, size):
    return img if img.size == size else img.resize(size, Image.LANCZOS)


def identity(img):
    return img


def bicubic(img):
    s = sr_scale(img)
    w, h = img.size
    return img.resize((round(w * s), round(h * s)), Image.BICUBIC)


def _sr(fname):
    def f(img):
        s = sr_scale(img)
        w, h = img.size
        target = (round(w * s), round(h * s))
        if s <= 1.0:
            return img
        m = _spandrel(fname)
        y = to_pil(run_tiled(m.model, to_tensor(img), scale=m.scale, tile=256, overlap=16, pad_to=1))
        return _resize_to(y, target)
    return f


def _one2one(fname, tile=384, half=True):
    def f(img):
        m = _spandrel(fname)
        return to_pil(run_tiled(m.model, to_tensor(img), scale=1, tile=tile, overlap=32, pad_to=8, half=half))
    return f


def zerodce(img):
    return to_pil(run_tiled(_zerodce(), to_tensor(img), tile=1024, overlap=0, pad_to=1, half=False))


def autogamma(img, target=0.45):
    """Classical low-light baseline: gamma so that mean luminance -> target."""
    a = np.asarray(img).astype(np.float32) / 255.0
    m = float(a.mean())
    if m <= 1e-4 or m >= target:
        return img
    g = math.log(target) / math.log(m)
    return Image.fromarray((np.power(a, g) * 255).round().clip(0, 255).astype(np.uint8))


def autocontrast(img):
    return ImageOps.autocontrast(img, cutoff=0.5)


TOOLS = {
    "identity": identity,
    "bicubic": bicubic,                              # control for the number of visual tokens
    "sr_esrgan": _sr("RealESRGAN_x4plus.pth"),       # SR (GAN) -- also the blind "generalist"
    "sr_esrnet": _sr("RealESRNet_x4plus.pth"),       # SR (PSNR-oriented, less hallucination)
    "deblur_motion": _one2one("motion_deblurring.pth"),
    "deblur_defocus": _one2one("single_image_defocus_deblurring.pth"),
    "denoise_restormer": _one2one("gaussian_color_denoising_blind.pth"),
    "denoise_scunet": _one2one("scunet_color_real_psnr.pth", tile=256, half=False),
    "dejpeg_fbcnn": _one2one("fbcnn_color.pth", tile=384, half=False),
    "lowlight_zerodce": zerodce,
    "lowlight_gamma": autogamma,
}

# default tool per degradation family (the "oracle" / typed-tool mapping; may be revised after E5b)
FAMILY_TOOL = {
    "lowres": "sr_esrgan",
    "blur": "deblur_motion",
    "noise": "denoise_restormer",
    "lowlight": "lowlight_zerodce",
    "jpeg": "dejpeg_fbcnn",
    "clean": "identity",
}
# the typed tool's argument values -> family
TYPED_ARG_FAMILY = {"low_resolution": "lowres", "blur": "blur", "noise": "noise",
                    "low_light": "lowlight", "jpeg_artifacts": "jpeg"}


def _to_cpu():
    """Move every cached model to the CPU (fallback when vLLM leaves no GPU memory)."""
    global DEVICE
    DEVICE = "cpu"
    for k, m in _CACHE.items():
        _CACHE[k] = m.to("cpu")
        if hasattr(m, "model"):
            m.model.float()
    torch.cuda.empty_cache()


def apply(name, img, whole_image=False):
    """whole_image=True raises the SR output cap from CROP_CAP to GLOBAL_CAP (global baseline).
    On CUDA OOM (vLLM shares the GPU): free the cache and retry, then fall back to the CPU."""
    global _cap
    _cap = GLOBAL_CAP if whole_image else CROP_CAP
    try:
        for attempt in range(3):
            try:
                return TOOLS[name](img.convert("RGB"))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if attempt == 1 and DEVICE == "cuda":
                    print(f"[restorers] CUDA OOM on {name} {img.size} -> falling back to CPU", flush=True)
                    _to_cpu()
                elif attempt == 2:
                    raise
                else:
                    import time as _t
                    _t.sleep(2)
    finally:
        _cap = CROP_CAP
