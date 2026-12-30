"""Benchmark loaders -> list[Sample]. Options are shuffled with a per-sample seed unless keep_order."""
import base64
import glob
import hashlib
import io
import json
import os
import random
import re
from dataclasses import dataclass, field

from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
ABC = "ABCDEFGH"


@dataclass
class Sample:
    id: str
    image_path: str
    question: str
    options: list
    answer: str            # letter of the correct option (after shuffling)
    category: str = ""
    meta: dict = field(default_factory=dict)


def _shuffle(sid, options, correct_idx, keep_order):
    order = list(range(len(options)))
    if not keep_order:
        seed = int(hashlib.md5(("opt" + sid).encode()).hexdigest()[:8], 16)
        random.Random(seed).shuffle(order)
    opts = [options[i] for i in order]
    return opts, ABC[order.index(correct_idx)]


def load_vstar(keep_order=False):
    out = []
    for sub in ["direct_attributes", "relative_position"]:
        d = os.path.join(ROOT, "vstar_bench", sub)
        for jp in sorted(glob.glob(os.path.join(d, "*.json"))):
            anno = json.load(open(jp))
            stem = os.path.splitext(os.path.basename(jp))[0]
            imgs = [p for p in glob.glob(os.path.join(d, stem + ".*")) if not p.endswith(".json")]
            sid = f"vstar/{sub}/{stem}"
            opts, ans = _shuffle(sid, anno["options"], 0, keep_order)
            out.append(Sample(sid, imgs[0], anno["question"], opts, ans, sub,
                              {"target": anno.get("target_object"), "bbox": anno.get("bbox")}))
    return out


def load_hrbench(split="hr_bench_4k", keep_order=False):
    import pyarrow.parquet as pq
    d = os.path.join(ROOT, "hrbench")
    img_dir = os.path.join(d, split + "_images")
    pf = pq.ParquetFile(os.path.join(d, split + ".parquet"))
    if not os.path.exists(os.path.join(img_dir, "DONE")):
        # stream the image column in small batches (the whole parquet does not fit the RAM budget)
        os.makedirs(img_dir, exist_ok=True)
        for b in pf.iter_batches(batch_size=8, columns=["index", "image"]):
            for idx, raw in zip(b.column("index").to_pylist(), b.column("image").to_pylist()):
                ip = os.path.join(img_dir, f"{idx}.png")
                if not os.path.exists(ip):
                    raw = base64.b64decode(raw) if isinstance(raw, str) else raw
                    Image.open(io.BytesIO(raw)).convert("RGB").save(ip, compress_level=1)
        open(os.path.join(img_dir, "DONE"), "w").close()
    cols = [c for c in pf.schema_arrow.names if c != "image"]
    df = pf.read(columns=cols).to_pandas()
    out = []
    for _, r in df.iterrows():
        sid = f"hrbench/{split}/{r['index']}"
        ip = os.path.join(img_dir, f"{r['index']}.png")
        options = [r["A"], r["B"], r["C"], r["D"]]
        opts, ans = _shuffle(sid, options, ABC.index(r["answer"]), keep_order)
        out.append(Sample(sid, ip, r["question"], opts, ans, r["category"]))
    return out


def load_mmerw_ocr(n=1000, seed=0, keep_order=False):
    """Stratified sample (by Subtask) of MME-RealWorld 'OCR in the wild' perception questions."""
    d = os.path.join(ROOT, "mmerw")
    items = json.load(open(os.path.join(d, "MME_RealWorld.json")))
    items = [it for it in items if it["Task"] == "Perception" and it["Subtask"] == "OCR with Complex Context"]
    by = {}
    for it in items:  # 5 categories: adver_and_product, book_map_poster, text_recog, license, phone_and_address
        by.setdefault(it["Category"], []).append(it)
    rng = random.Random(seed)
    keys = sorted(by)
    per = max(1, n // len(keys))
    picked = []
    for k in keys:
        lst = sorted(by[k], key=lambda x: str(x["Question_id"]))
        rng.shuffle(lst)
        picked += lst[:per]
    return [_mmerw_sample(it, d, keep_order) for it in picked]


def _mmerw_sample(it, d, keep_order):
    sid = f"mmerw/{it['Question_id']}"
    choices = [re.sub(r"^\([A-F]\)\s*", "", c).strip() for c in it["Answer choices"]]
    opts, ans = _shuffle(sid, choices, ABC.index(it["Ground truth"].strip()[0]), keep_order)
    return Sample(sid, os.path.join(d, it["Image"]), it["Text"], opts, ans,
                  it.get("Category", ""), {"task": it.get("Task"), "subtask": it.get("Subtask")})


def load_mmerw_all(keep_order=False):
    """Every MME-RealWorld question whose image is on disk (E8 scans for real degradations).
    One Question_id appears twice in the release: both copies are dropped."""
    d = os.path.join(ROOT, "mmerw")
    items = json.load(open(os.path.join(d, "MME_RealWorld.json")))
    n = {}
    for it in items:
        n[it["Question_id"]] = n.get(it["Question_id"], 0) + 1
    return [_mmerw_sample(it, d, keep_order) for it in items
            if n[it["Question_id"]] == 1 and os.path.exists(os.path.join(d, it["Image"]))]


def load(bench, keep_order=False, n=None):
    if bench == "vstar":
        s = load_vstar(keep_order)
    elif bench in ("hr4k", "hr8k"):
        s = load_hrbench("hr_bench_4k" if bench == "hr4k" else "hr_bench_8k", keep_order)
    elif bench == "mmerw_ocr":
        s = load_mmerw_ocr(keep_order=keep_order)
    elif bench == "mmerw_all":
        s = load_mmerw_all(keep_order=keep_order)
    else:
        raise ValueError(bench)
    return s[:n] if n else s
