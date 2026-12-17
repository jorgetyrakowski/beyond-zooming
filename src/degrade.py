"""Deterministic synthetic degradations applied to the WHOLE input image.

Spatial parameters (blur sigma, motion length) scale with the image short side relative to
1024 px, so a given severity looks similar across benchmarks of different resolution.
Every function takes/returns an RGB PIL image; randomness is seeded by the sample id."""
import hashlib
import io

import cv2
import numpy as np
from PIL import Image

# severity -> parameter (calibrated in E1; see EXPERIMENTS.md)
LEVELS = {
    "lowres": {1: 2, 2: 4, 3: 8},                 # downsample factor
    "gauss_blur": {1: 1.5, 2: 3.0, 3: 6.0},       # sigma at 1024 px short side
    "motion_blur": {1: 9, 2: 17, 3: 33},          # kernel length at 1024 px short side
    "noise": {1: 15, 2: 30, 3: 50},               # gaussian sigma on 0..255
    "lowlight": {1: (1.5, 0.45), 2: (2.0, 0.30), 3: (2.5, 0.18)},  # (gamma, gain)
    "jpeg": {1: 20, 2: 10, 3: 5},                 # JPEG quality
}
DEGRADATIONS = list(LEVELS)

# which degradation "family" each one belongs to (for tool matching / probe labels)
FAMILY = {"lowres": "lowres", "gauss_blur": "blur", "motion_blur": "blur", "noise": "noise",
          "lowlight": "lowlight", "jpeg": "jpeg", "clean": "clean"}
# E6 types: images are pre-made by a teammate's degrade code (explore/e6_export.py on the e6 branch) and
# read from disk with run.py --image_root; only their families are needed here.
FAMILY.update({"defocus_blur": "blur", "haze_veil": "haze", "rain": "rain"})


def _rng(key):
    h = int(hashlib.md5(str(key).encode()).hexdigest()[:8], 16)
    return np.random.default_rng(h)


def _scale(img):
    return min(img.size) / 1024.0


def lowres(img, f, key=None):
    w, h = img.size
    return img.resize((max(28, round(w / f)), max(28, round(h / f))), Image.BICUBIC)


def gauss_blur(img, sigma, key=None):
    s = sigma * _scale(img)
    a = np.asarray(img)
    return Image.fromarray(cv2.GaussianBlur(a, (0, 0), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_REFLECT))


def _motion_kernel(size, length, key):
    L = max(3, int(round(length * min(size) / 1024.0)) | 1)
    angle = _rng(("motion", key)).uniform(0, 180)
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, M, (L, L))
    k /= k.sum()
    return k


def motion_blur(img, length, key=None):
    k = _motion_kernel(img.size, length, key)
    return Image.fromarray(cv2.filter2D(np.asarray(img), -1, k, borderType=cv2.BORDER_REFLECT))


def _gauss_kernel(size, sigma):
    s = sigma * min(size) / 1024.0
    ks = int(round(s * 3 * 2 + 1)) | 1          # the kernel size cv2.GaussianBlur picks for 8-bit images
    g = cv2.getGaussianKernel(ks, s).astype(np.float32)
    return g @ g.T


def kernel(degradation, severity, key, size):
    """The exact blur PSF applied to an image of `size` (W, H), for non-blind deblurring (DPIR); None otherwise."""
    if degradation == "motion_blur":
        return _motion_kernel(size, LEVELS["motion_blur"][severity], key)
    if degradation == "gauss_blur":
        return _gauss_kernel(size, LEVELS["gauss_blur"][severity])
    return None


def noise(img, sigma, key=None):
    a = np.asarray(img).astype(np.float32)
    n = _rng(("noise", key)).normal(0, sigma, a.shape).astype(np.float32)
    return Image.fromarray(np.clip(a + n, 0, 255).round().astype(np.uint8))


def lowlight(img, p, key=None):
    gamma, gain = p
    a = np.asarray(img).astype(np.float32) / 255.0
    out = gain * np.power(a, gamma)
    return Image.fromarray(np.clip(out * 255.0, 0, 255).round().astype(np.uint8))


def jpeg(img, q, key=None):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


FUNCS = {"lowres": lowres, "gauss_blur": gauss_blur, "motion_blur": motion_blur, "noise": noise,
         "lowlight": lowlight, "jpeg": jpeg}


def apply(img, degradation, severity, key=None):
    img = img.convert("RGB")
    if degradation in (None, "clean", "none") or severity == 0:
        return img
    if "+" in degradation:  # composite, e.g. "lowres+noise"
        for d in degradation.split("+"):
            img = apply(img, d, severity, key)
        return img
    return FUNCS[degradation](img, LEVELS[degradation][severity], key=key)


# E5c mixed set: each sample gets one (degradation, severity) drawn deterministically from its id.
# 7 equiprobable types (clean + 6) x severity 1..3  -> ~14% clean.
MIXED_TYPES = ["clean"] + DEGRADATIONS


def resolve(degradation, severity, key):
    """Map the run-level (degradation, severity) to the per-sample one (only 'mixed' differs)."""
    if not (degradation or "").startswith("mixed"):
        return degradation, severity
    # "mixed" = first draw; "mixedB", "mixedC", ... = independent re-draws over the same images
    h = int(hashlib.md5((degradation + str(key)).encode()).hexdigest()[:8], 16)
    d = MIXED_TYPES[h % len(MIXED_TYPES)]
    return (d, 0) if d == "clean" else (d, 1 + (h // len(MIXED_TYPES)) % 3)
