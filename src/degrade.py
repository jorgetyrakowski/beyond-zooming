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
DEGRADATIONS = list(LEVELS)  # the original 6 (E1-E5); the ones below were added in the R/D phase
LEVELS.update({
    "lowres_real": {1: 2, 2: 4, 3: 8},            # camera-like low resolution: downsample factor (as lowres)
    "overexposure": {1: 1.6, 2: 2.2, 3: 3.0},     # exposure gain before clipping
    "haze": {1: 0.7, 2: 0.5, 3: 0.3},             # mean transmission t
})

# E6 detection study. overexposure_ev and haze_veil are E6's own variants of overexposure and haze.
LEVELS_E6 = {
    "overexposure_ev": {1: 1.0, 2: 2.0, 3: 3.0},  # exposure gain in EV stops (linear light), then clip
    "defocus_blur": {1: 3.0, 2: 6.0, 3: 12.0},    # disk (pillbox) radius at 1024 px short side
    "haze_veil": {1: 0.7, 2: 0.5, 3: 0.3},        # uniform transmission t of I = J t + A (1 - t)
    "rain": {1: 1, 2: 2, 3: 4},                   # streak density multiplier
    "snow": {1: 1, 2: 2, 3: 4},                   # flake density multiplier
    "underwater": {1: 0.5, 2: 1.5, 3: 3.0},       # water path length d of t_c = exp(-b_c d)
}
LEVELS.update(LEVELS_E6)
DEGRADATIONS_E6 = list(LEVELS_E6)

# which degradation "family" each one belongs to (for tool matching / probe labels)
FAMILY = {"lowres": "lowres", "gauss_blur": "blur", "motion_blur": "blur", "noise": "noise",
          "lowlight": "lowlight", "jpeg": "jpeg", "clean": "clean",
          "lowres_real": "lowres", "overexposure": "overexposure", "haze": "haze",
          "overexposure_ev": "overexposure", "defocus_blur": "blur", "haze_veil": "haze", "rain": "rain",
          "snow": "snow", "underwater": "underwater"}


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


def lowres_real(img, f, key=None):
    """Camera-like low resolution (first-order BSRGAN / Real-ESRGAN style), unlike `lowres` (plain bicubic):
    optical blur (sigma 0.5*f on the HR image) -> area downsample by f -> sensor noise (sigma 3) -> JPEG q75."""
    a = np.asarray(img)
    a = cv2.GaussianBlur(a, (0, 0), sigmaX=0.5 * f, sigmaY=0.5 * f, borderType=cv2.BORDER_REFLECT)
    h, w = a.shape[:2]
    a = cv2.resize(a, (max(28, round(w / f)), max(28, round(h / f))), interpolation=cv2.INTER_AREA)
    n = _rng(("lowres_real", key)).normal(0, 3.0, a.shape).astype(np.float32)
    a = np.clip(a.astype(np.float32) + n, 0, 255).round().astype(np.uint8)
    return jpeg(Image.fromarray(a), 75)


def overexposure(img, gain, key=None):
    """Overexposed photo: exposure gain in linear light, clipping, back to sRGB-like gamma."""
    a = np.power(np.asarray(img).astype(np.float32) / 255.0, 2.2)
    a = np.power(np.clip(a * gain ** 2.2, 0, 1), 1 / 2.2)
    return Image.fromarray((a * 255.0).round().astype(np.uint8))


def haze(img, t_mean, key=None):
    """Atmospheric scattering I = J t + A (1 - t), airlight A = 0.9. No depth map, so transmission falls
    linearly from the bottom (near) to the top (far) of the image, around t_mean (+-0.15)."""
    a = np.asarray(img).astype(np.float32) / 255.0
    h = a.shape[0]
    t = np.clip(t_mean + 0.15 * np.linspace(-1.0, 1.0, h, dtype=np.float32), 0.05, 1.0)[:, None, None]
    out = a * t + 0.9 * (1.0 - t)
    return Image.fromarray((np.clip(out, 0, 1) * 255.0).round().astype(np.uint8))


def _srgb_to_linear(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(a):
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - 0.055)


def overexposure_ev(img, ev, key=None):
    a = _srgb_to_linear(np.asarray(img).astype(np.float32) / 255.0)
    out = _linear_to_srgb(np.clip(a * 2.0 ** ev, 0, 1))
    return Image.fromarray((out * 255.0).round().astype(np.uint8))


def _disk_kernel(r):
    # 4x supersampled disk: an anti-aliased pillbox, the usual defocus PSF
    R = int(np.ceil(r))
    n = 2 * R + 1
    ss = 4
    yy, xx = np.mgrid[0:n * ss, 0:n * ss]
    c = (n * ss - 1) / 2
    inside = ((xx - c) ** 2 + (yy - c) ** 2) <= (r * ss) ** 2
    k = inside.reshape(n, ss, n, ss).mean((1, 3)).astype(np.float32)
    return k / k.sum()


def defocus_blur(img, radius, key=None):
    r = max(1.0, radius * _scale(img))
    return Image.fromarray(cv2.filter2D(np.asarray(img), -1, _disk_kernel(r), borderType=cv2.BORDER_REFLECT))


def _veil(a, t, A):
    """Atmospheric scattering with uniform transmission: I = J t + A (1 - t); a, A in 0..1."""
    return a * t + np.asarray(A, np.float32) * (1 - t)


def haze_veil(img, t, key=None):
    a = np.asarray(img).astype(np.float32) / 255.0
    A = 0.85 + 0.1 * _rng(("haze", key)).random()     # grey-white airlight, varies a little per image
    return Image.fromarray((np.clip(_veil(a, t, A), 0, 1) * 255.0).round().astype(np.uint8))


def _work_size(img):
    """Overlay layers are drawn at short side 1024 and resized to the image, so they scale with it."""
    w, h = img.size
    f = 1024.0 / min(w, h)
    return max(1, round(w * f)), max(1, round(h * f))


def rain(img, density, key=None):
    rng = _rng(("rain", key))
    W, H = _work_size(img)
    drops = (rng.random((H, W)) < 0.0015 * density).astype(np.float32) * rng.uniform(0.6, 1.0, (H, W)).astype(np.float32)
    L = int(round(rng.uniform(25, 40))) | 1
    k = np.zeros((L, L), np.float32)
    k[:, L // 2] = 1.0
    angle = rng.uniform(-20, 20)                       # from vertical
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), angle, 1.0), (L, L))
    k /= k.max()                                       # a streak is as bright as its drop
    layer = cv2.filter2D(drops, -1, k)
    layer = cv2.GaussianBlur(layer, (0, 0), 0.7)
    layer = np.clip(layer * 0.8, 0, 1)
    layer = cv2.resize(layer, img.size, interpolation=cv2.INTER_LINEAR)[..., None]
    a = np.asarray(img).astype(np.float32) / 255.0
    a = _veil(a, 1.0 - 0.06 * density, 0.8)            # rain comes with a light veil
    out = 1 - (1 - a) * (1 - layer)                    # screen blend
    return Image.fromarray((np.clip(out, 0, 1) * 255.0).round().astype(np.uint8))


def snow(img, density, key=None):
    rng = _rng(("snow", key))
    W, H = _work_size(img)
    layer = np.zeros((H, W), np.float32)
    area = W * H / 1e6
    # far flakes: many, small, slightly smeared; near flakes: few, large, soft
    for n, rmin, rmax, sig in ((int(900 * density * area), 1, 2.5, 0.8), (int(120 * density * area), 3, 7, 2.0)):
        part = np.zeros((H, W), np.float32)
        xs, ys = rng.integers(0, W, n), rng.integers(0, H, n)
        rs, vs = rng.uniform(rmin, rmax, n), rng.uniform(0.6, 1.0, n)
        for x, y, r, v in zip(xs, ys, rs, vs):
            cv2.circle(part, (int(x), int(y)), int(round(r)), float(v), -1, lineType=cv2.LINE_AA)
        layer = np.maximum(layer, cv2.GaussianBlur(part, (0, 0), sig))
    layer = cv2.resize(np.clip(layer, 0, 1), img.size, interpolation=cv2.INTER_LINEAR)[..., None]
    a = np.asarray(img).astype(np.float32) / 255.0
    a = _veil(a, 1.0 - 0.07 * density, 0.9)
    out = a * (1 - layer) + 0.97 * layer
    return Image.fromarray((np.clip(out, 0, 1) * 255.0).round().astype(np.uint8))


# per-channel attenuation (R, G, B): red is absorbed first, blue last; veiling light is blue-green
_UW_B = np.array([0.50, 0.12, 0.07], np.float32)
_UW_BG = np.array([0.05, 0.40, 0.50], np.float32)


def underwater(img, d, key=None):
    a = np.asarray(img).astype(np.float32) / 255.0
    t = np.exp(-_UW_B * d)
    return Image.fromarray((np.clip(_veil(a, t, _UW_BG), 0, 1) * 255.0).round().astype(np.uint8))


FUNCS = {"lowres": lowres, "gauss_blur": gauss_blur, "motion_blur": motion_blur, "noise": noise,
         "lowlight": lowlight, "jpeg": jpeg, "lowres_real": lowres_real, "overexposure": overexposure,
         "haze": haze, "overexposure_ev": overexposure_ev, "defocus_blur": defocus_blur, "haze_veil": haze_veil,
         "rain": rain, "snow": snow, "underwater": underwater}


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
MIXED_TYPES = ["clean", "lowres", "gauss_blur", "motion_blur", "noise", "lowlight", "jpeg"]  # frozen: E5c draws


def resolve(degradation, severity, key):
    """Map the run-level (degradation, severity) to the per-sample one (only 'mixed' differs)."""
    if not (degradation or "").startswith("mixed"):
        return degradation, severity
    # "mixed" = first draw; "mixedB", "mixedC", ... = independent re-draws over the same images
    h = int(hashlib.md5((degradation + str(key)).encode()).hexdigest()[:8], 16)
    d = MIXED_TYPES[h % len(MIXED_TYPES)]
    return (d, 0) if d == "clean" else (d, 1 + (h // len(MIXED_TYPES)) % 3)
