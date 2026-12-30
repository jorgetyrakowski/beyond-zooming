"""E6 Track B: the same F1/F2 probes on real degraded photos and their clean references (detection only).

  python explore/e6_trackb.py --n 100 --tag e6b
Results: results/<tag>/trackb__probe__<model>.jsonl, one record per (pair id, side), cond = "real" or "clean".
Datasets live in data/trackb/ (downloaded from Hugging Face, not versioned, not redistributed).
"""
import argparse
import asyncio
import glob
import hashlib
import io
import json
import os
import re
import sys

from openai import AsyncOpenAI
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import agent  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "explore"))
from e6_probe import probe_one  # noqa: E402

D = os.path.join(ROOT, "data", "trackb")


def _pairs_dirs(deg_dir, clean_dir, prefix):
    out = []
    for p in sorted(glob.glob(os.path.join(deg_dir, "*"))):
        c = os.path.join(clean_dir, os.path.basename(p))
        if os.path.exists(c):
            out.append((f"{prefix}/{os.path.basename(p)}", p, c))
    return out


def _from_parquet(pattern, deg_col, clean_col, name):
    """Extract image pairs from parquet shards once, into data/trackb/<name>/extracted/{deg,clean}/."""
    import pyarrow.parquet as pq
    out_dir = os.path.join(D, name, "extracted")
    if not os.path.exists(os.path.join(out_dir, "DONE")):
        for sub in ("deg", "clean"):
            os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
        k = 0
        for f in sorted(glob.glob(os.path.join(D, name, pattern))):
            for b in pq.ParquetFile(f).iter_batches(batch_size=4, columns=[deg_col, clean_col]):
                for dv, cv in zip(b.column(deg_col).to_pylist(), b.column(clean_col).to_pylist()):
                    for sub, v in (("deg", dv), ("clean", cv)):
                        Image.open(io.BytesIO(v["bytes"])).convert("RGB").save(
                            os.path.join(out_dir, sub, f"{k:05d}.png"), compress_level=1)
                    k += 1
        open(os.path.join(out_dir, "DONE"), "w").close()
    return _pairs_dirs(os.path.join(out_dir, "deg"), os.path.join(out_dir, "clean"), name)


def _sice():
    """SICE Part 1 (SICE authors' Google Drive): brightest frame of each 7- or 9-photo exposure sequence / reference.

    The frame just after the middle one is not used: in 40 of 100 sequences it is not brighter than the reference.
    """
    out = []
    for lab in sorted(glob.glob(f"{D}/sice_full/Dataset_Part1/Label/*.JPG")):
        seq = f"{D}/sice_full/Dataset_Part1/{os.path.basename(lab)[:-4]}"
        n = len(glob.glob(f"{seq}/*.JPG"))
        if n in (7, 9):
            out.append((f"sice/{os.path.basename(seq)}", f"{seq}/{n}.JPG", lab))
    return out


def datasets():
    """{family: [(pair id, degraded path, clean path)]}."""
    lol = _pairs_dirs(f"{D}/lol/test/low", f"{D}/lol/test/high", "lol_test") + \
        _pairs_dirs(f"{D}/lol/train/low", f"{D}/lol/train/high", "lol_train")
    haze = _pairs_dirs(f"{D}/nhhaze/data/train/hazy", f"{D}/nhhaze/data/train/clean", "nhhaze_train") + \
        _pairs_dirs(f"{D}/nhhaze/data/test/hazy", f"{D}/nhhaze/data/test/clean", "nhhaze_test")
    rain = _pairs_dirs(f"{D}/realrain/RealRain-1k-H/test/input", f"{D}/realrain/RealRain-1k-H/test/target", "realrain_H")
    snow = _pairs_dirs(f"{D}/snow100k/Snow100K/test2000/Snow", f"{D}/snow100k/Snow100K/test2000/Gt", "snow100k")
    out = {"lowlight": lol, "haze": haze, "rain": rain, "snow": snow, "overexposure": _sice()}
    for fam, (name, pattern, dcol, ccol) in PARQUET.items():
        out[fam] = _from_parquet(pattern, dcol, ccol, name)
    return out


PARQUET = {"blur": ("dpdd", "combined/test-*.parquet", "source", "target"),       # DPDD: defocused / all-in-focus
           "underwater": ("uieb", "data/val-*.parquet", "raw", "gt")}             # UIEB: raw / reference


def pick(pairs, n):
    """Deterministic subset: the n pairs with the smallest md5 of their id."""
    return sorted(pairs, key=lambda p: hashlib.md5(p[0].encode()).hexdigest())[:n]


async def main(a):
    client = AsyncOpenAI(api_key="EMPTY", base_url=a.api_url, timeout=1800)
    model = a.model or (await client.models.list()).data[0].id
    out_dir = os.path.join(ROOT, "results", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"trackb__probe__{os.path.basename(model.rstrip('/'))}.jsonl")
    done = {(r["id"], r["cond"]) for r in map(json.loads, open(out_path))} if os.path.exists(out_path) else set()
    items = []
    for fam, pairs in datasets().items():
        if a.families and fam not in a.families:
            continue
        for pid, dp, cp in pick(pairs, a.n):
            for cond, p in (("real", dp), ("clean", cp)):
                if (pid, cond) not in done:
                    items.append((fam, pid, cond, p))
    print(f"[e6b] {out_path}: {len(done)} done, {len(items)} to go", flush=True)
    fout = open(out_path, "a")
    sem = asyncio.Semaphore(a.concurrency)
    tmp = os.path.join(ROOT, "tmp", a.tag)
    os.makedirs(tmp, exist_ok=True)

    async def one(fam, pid, cond, path):
        async with sem:
            img = agent.to_model_size(Image.open(path).convert("RGB"))
            p = os.path.join(tmp, re.sub(r"[^\w]", "_", f"{pid}_{cond}") + ".png")
            img.save(p, compress_level=1)
            try:
                rec = await probe_one(client, model, pid, p, a.formats)
            finally:
                os.remove(p)
            rec.update(id=pid, bench="trackb", cond=cond, deg=fam if cond == "real" else "clean",
                       sev=0, family=fam if cond == "real" else "clean", dataset_family=fam,
                       model_input_size=img.size)
            fout.write(json.dumps(rec) + "\n")
            fout.flush()

    await asyncio.gather(*[one(*it) for it in items])
    fout.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--formats", nargs="+", default=["mc11", "yn"])
    p.add_argument("--families", nargs="+", default=None, help="only these dataset families")
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--api_url", default="http://localhost:18900/v1")
    p.add_argument("--model", default=None)
    p.add_argument("--tag", default="e6b")
    asyncio.run(main(p.parse_args()))
