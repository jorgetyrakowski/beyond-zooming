"""Pilot RL data: MME-RealWorld "OCR with Complex Context" questions that the 1000-question eval set never sees.

Questions are taken only from images that no eval question uses, and train / val never share an image. Each
question is clean or motion-blurred (severity 2) with the repo's degrade.py, half and half per category. For every
question the whole-image deblurred version (Restormer, `deblur_motion`, the same call as
scripts/precompute_global.py) is written to disk: image_restore_tool returns it during training.

Stages (run with the python of the main environment; `images` with RESTORE_DEVICE=cuda):
  select                manifest.json: train / val questions, condition, paths
  images --shard i/n    degraded PNG + deblurred PNG per question (skips files that exist)
  parquet               train_{A,C1}.parquet, val_{A,C1}.parquet in the DeepEyes/verl format
                        A = zoom + image_restore_tool, C1 = zoom only (same questions, images and order)
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RL_ROOT = os.path.dirname(HERE)
REPRO = os.environ.get("BZ_UPSTREAM") or os.path.dirname(RL_ROOT)
sys.path.insert(0, REPRO)
sys.path.insert(0, RL_ROOT)
from PIL import Image  # noqa: E402

from src import data  # noqa: E402
from bz_rl import prompts_rl  # noqa: E402

OUT = os.path.join(os.environ.get("BZ_DATA") or os.path.join(RL_ROOT, "data"), "pilot")
MMERW = os.path.join(REPRO, "data", "mmerw")
MAX_MP = 4.0            # keep trajectories short enough to train: <= ~5100 visual tokens for the input image
PER_CAT_TRAIN = 120     # 5 categories -> 600
PER_CAT_VAL = 20        # -> 100
MAX_Q_PER_IMAGE = 2
DEG, SEV = "motion_blur", 2
TOOL = "deblur_motion"


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def select():
    items = json.load(open(os.path.join(MMERW, "MME_RealWorld.json")))
    ocr = [it for it in items if it["Task"] == "Perception" and it["Subtask"] == "OCR with Complex Context"]
    ev = data.load_mmerw_ocr()
    ev_ids = {s.id for s in ev}
    ev_imgs = {os.path.realpath(s.image_path) for s in ev}
    pool = [it for it in ocr if f"mmerw/{it['Question_id']}" not in ev_ids
            and os.path.realpath(os.path.join(MMERW, it["Image"])) not in ev_imgs]
    mp = {}
    for im in sorted({it["Image"] for it in pool}):
        w, hh = Image.open(os.path.join(MMERW, im)).size
        mp[im] = w * hh / 1e6
    pool = [it for it in pool if mp[it["Image"]] <= MAX_MP]
    # images -> train or val (never both); ~1/6 of the images are val
    split_of = {im: ("val" if h("split" + im) % 6 == 0 else "train") for im in mp}
    rng = random.Random(0)
    out = {"train": [], "val": []}
    for split, per in (("train", PER_CAT_TRAIN), ("val", PER_CAT_VAL)):
        by = {}
        for it in sorted(pool, key=lambda x: str(x["Question_id"])):
            if split_of[it["Image"]] == split:
                by.setdefault(it["Category"], []).append(it)
        for cat in sorted(by):
            lst = by[cat]
            rng.shuffle(lst)
            used, picked = {}, []
            for it in lst:
                if used.get(it["Image"], 0) >= MAX_Q_PER_IMAGE:
                    continue
                used[it["Image"]] = used.get(it["Image"], 0) + 1
                picked.append(it)
                if len(picked) == per:
                    break
            for k, it in enumerate(picked):
                sid = f"mmerw/{it['Question_id']}"
                choices = [re.sub(r"^\([A-E]\)\s*", "", c).strip() for c in it["Answer choices"]]
                opts, ans = data._shuffle(sid, choices, data.ABC.index(it["Ground truth"].strip()[0]), False)
                deg, sev = (DEG, SEV) if k % 2 == 0 else ("clean", 0)
                qid = str(it["Question_id"]).replace("/", "_")
                cond = f"{deg}{sev}"
                out[split].append(dict(
                    id=sid, qid=qid, split=split, category=cat, image=os.path.realpath(os.path.join(MMERW, it["Image"])),
                    mp=round(mp[it["Image"]], 2), question=it["Text"], options=opts, answer=ans,
                    degradation=deg, severity=sev,
                    input_path=os.path.join(OUT, "images", cond, qid + ".png"),
                    restore_path=os.path.join(OUT, "restore", TOOL, cond, qid + ".png")))
        print(split, len(out[split]), {c: sum(r["category"] == c for r in out[split]) for c in sorted(by)},
              "blurred", sum(r["degradation"] == DEG for r in out[split]))
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(max_mp=MAX_MP, degradation=DEG, severity=SEV, tool=TOOL, **out),
              open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    imgs = {r["image"] for s in out.values() for r in s}
    print("distinct images", len(imgs), "| eval images reused:", len(imgs & ev_imgs))


def save(img, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f".{os.getpid()}.tmp.png"
    img.save(tmp, compress_level=1)
    os.replace(tmp, p)


def images(shard):
    import torch
    torch.set_num_threads(int(os.environ.get("HELPER_THREADS", "6")))
    from src import degrade, restorers
    i, n = map(int, shard.split("/"))
    m = json.load(open(os.path.join(OUT, "manifest.json")))
    rows = m["train"] + m["val"]
    done = 0
    for k, r in enumerate(rows):
        if k % n != i:
            continue
        if os.path.exists(r["input_path"]) and os.path.exists(r["restore_path"]):
            continue
        clean = Image.open(r["image"]).convert("RGB")
        img = degrade.apply(clean, r["degradation"], r["severity"], key=r["id"])
        save(img, r["input_path"])
        out = restorers.apply(TOOL, img, whole_image=True)   # same as scripts/precompute_global.py
        if out.size != clean.size:
            out = out.resize(clean.size, Image.LANCZOS)
        save(out, r["restore_path"])
        done += 1
        if done % 20 == 0:
            print(f"[{i}/{n}] {done}", flush=True)
    print(f"[{i}/{n}] DONE {done} new", flush=True)


def parquet():
    import pandas as pd
    m = json.load(open(os.path.join(OUT, "manifest.json")))
    for split in ("train", "val"):
        rows = m[split]
        order = sorted(range(len(rows)), key=lambda k: h("order" + rows[k]["id"]))
        for variant in ("A", "C1"):
            system, user_suffix = prompts_rl.training_prompt(variant)
            recs = []
            for idx, k in enumerate(order):
                r = rows[k]
                q = prompts_rl.question_text(r["question"], r["options"])
                recs.append({
                    "data_source": "bz_mmerw_ocr",
                    "prompt": [{"role": "system", "content": system},
                               {"role": "user", "content": "<image>" + q + user_suffix}],
                    "images": [{"bytes": open(r["input_path"], "rb").read(), "path": ""}],
                    "ability": "ocr",
                    "env_name": prompts_rl.ENV_NAME[variant],
                    "reward_model": {"ground_truth": r["answer"], "style": "rule"},
                    "extra_info": {"answer": r["answer"], "index": str(idx), "question": r["question"],
                                   "options": json.dumps(r["options"]), "split": split, "id": r["id"],
                                   "category": r["category"], "degradation": r["degradation"],
                                   "severity": str(r["severity"])},
                    "restore_path": r["restore_path"] if variant == "A" else "",
                })
            p = os.path.join(OUT, f"{split}_{variant}.parquet")
            pd.DataFrame(recs).to_parquet(p)
            print(p, len(recs), f"{os.path.getsize(p) / 1e9:.2f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "images", "parquet"])
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    {"select": select, "images": lambda: images(a.shard), "parquet": parquet}[a.stage]()
