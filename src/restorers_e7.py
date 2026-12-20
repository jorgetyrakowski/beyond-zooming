"""E7 restorers for the E6 degradation types: name -> callable(PIL) -> PIL, merged into restorers.TOOLS.

Model code comes from repos cloned into third_party/ (scripts/setup_third_party.sh) and weights from weights/e7/.
"""
import contextlib
import importlib
import os
import sys
import types

import numpy as np
import torch
from PIL import Image

from src import restorers as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TP = os.path.join(ROOT, "third_party")
W = os.path.join(ROOT, "weights", "e7")
ONERESTORE_TYPES = ["clear", "low", "haze", "rain", "snow"]  # first entries of OneRestore's combine_type list


@contextlib.contextmanager
def _repo(path, *packages):
    """Import from a cloned repo whose top-level package names (net, model) clash with other repos."""
    for p in packages:
        for k in [k for k in sys.modules if k == p or k.startswith(p + ".")]:
            del sys.modules[k]
    sys.path.insert(0, path)
    try:
        yield
    finally:
        sys.path.remove(path)
        for p in packages:
            for k in [k for k in sys.modules if k == p or k.startswith(p + ".")]:
                del sys.modules[k]


def _cidnet(name):
    key = "cidnet_" + name
    if key not in R._CACHE:
        from safetensors.torch import load_file
        with _repo(os.path.join(TP, "HVI-CIDNet"), "net"):
            CIDNet = importlib.import_module("net.CIDNet").CIDNet
            m = CIDNet()
        m.load_state_dict(load_file(os.path.join(W, "cidnet", name, "model.safetensors")))
        m.trans.gated = m.trans.gated2 = True  # as in the repo's eval_hf.py (alpha_s = alpha_i = gamma = 1)
        R._CACHE[key] = m.eval().to(R.DEVICE)
    return R._CACHE[key]


def _deanet(ckpt):
    key = "deanet_" + ckpt
    if key not in R._CACHE:
        with _repo(os.path.join(TP, "DEA-Net", "code"), "model"):
            m = importlib.import_module("model").Backbone()
        m.load_state_dict(torch.load(os.path.join(W, "deanet", ckpt), map_location="cpu", weights_only=True))
        R._CACHE[key] = m.eval().to(R.DEVICE)
    return R._CACHE[key]


def _onerestore(ckpt, kind):
    """OneRestore restorer plus the text embedding of `kind`, computed from the embedder's word table."""
    key = f"onerestore_{ckpt}_{kind}"
    if key not in R._CACHE:
        sys.modules.setdefault("thop", types.ModuleType("thop"))  # imported by the repo for profiling only
        sys.modules["thop"].profile = None
        with _repo(os.path.join(TP, "OneRestore"), "model", "utils"):
            m = importlib.import_module("model.OneRestore").OneRestore()
        m.load_state_dict(torch.load(os.path.join(W, "onerestore", ckpt), map_location="cpu", weights_only=True))
        emb = torch.load(os.path.join(W, "onerestore", "embedder_model.tar"), map_location="cpu", weights_only=True)
        e = torch.relu(emb["mlp.0.weight"] @ emb["embedder.weight"][ONERESTORE_TYPES.index(kind)] + emb["mlp.0.bias"])
        R._CACHE[key] = (m.eval().to(R.DEVICE), e[None].to(R.DEVICE))
    return R._CACHE[key]


def _tiled(model, img, pad_to, tile=768, half=False):
    return R.to_pil(R.run_tiled(model, R.to_tensor(img), tile=tile, overlap=64, pad_to=pad_to, half=half))


def cidnet(name):
    return lambda img: _tiled(_cidnet(name), img, pad_to=8)


def deanet(ckpt):
    return lambda img: _tiled(_deanet(ckpt), img, pad_to=4)


def onerestore(ckpt, kind):
    def f(img):
        m, e = _onerestore(ckpt, kind)
        return _tiled(lambda x: m(x, e), img, pad_to=16)
    return f


def underwater_cc(img):
    """Red-channel compensation from the green channel, then gray-world white balance (Ancuti et al., TIP 2018)."""
    a = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    r, g = a[..., 0], a[..., 1]
    a[..., 0] = r + (g.mean() - r.mean()) * (1.0 - r) * g
    a = a * (a.mean() / a.reshape(-1, 3).mean(0).clip(1e-6))
    return Image.fromarray((a.clip(0, 1) * 255).round().astype(np.uint8))


R.URLS["deraining.pth"] = "https://github.com/swz30/Restormer/releases/download/v1.0/deraining.pth"
TOOLS = {
    "lowlight_cidnet": cidnet("HVI-CIDNet-Generalization"),
    "lowlight_cidnet_lol": cidnet("HVI-CIDNet-LOLv1-wperc"),
    "expo_cidnet_sice": cidnet("HVI-CIDNet-SICE"),
    "dehaze_deanet": deanet("OTS/PSNR3659_SSIM9897.pth"),
    "derain_restormer": R._one2one("deraining.pth"),
    "desnow_onerestore": onerestore("onerestore_snow100k.tar", "snow"),
    "underwater_cc": underwater_cc,
}
# restorer per degradation family (degrade.FAMILY), chosen with explore/e7_check_restorers.py
FAMILY_E7 = {"lowlight": "lowlight_cidnet_lol", "overexposure": "expo_cidnet_sice", "haze": "dehaze_deanet",
             "blur": "deblur_defocus", "rain": "derain_restormer", "snow": "desnow_onerestore",
             "underwater": "underwater_cc"}
TYPED7_ARG_FAMILY = {"low_light": "lowlight", "overexposure": "overexposure", "blur": "blur", "haze": "haze",
                     "rain": "rain", "snow": "snow", "underwater": "underwater"}
