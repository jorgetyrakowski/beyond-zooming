"""Collect the 10 hardest samples per benchmark x E6 degradation type, for evaluating other agents.

  python explore/e6_hard_set.py [--k 10] [--out data/e6_hard]
Hardest = DeepEyes (no restore, results/e6h) is right on the clean image but wrong on the most severities.
V* ties: wrong at a milder severity ranks first. MME-RealWorld has only severity 2 runs, so its ties are spread
round-robin over the 5 OCR categories. Remaining ties use a fixed hash of the sample id.
Writes images/<bench>/<type>/<sample>/{clean,sev1,sev2,sev3}, questions.jsonl (no answers), answers.jsonl, README.md.
Needs data/e6_degraded from explore/e6_export.py. The images come from benchmarks, so they stay out of git.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "explore"))
from src import data  # noqa: E402
from e6_export import TYPES, stem  # noqa: E402

RUN_SEVS = {"vstar": (1, 2, 3), "mmerw_ocr": (2,)}
README = """# E6 hard set

每個 benchmark（V*、MME-RealWorld OCR）的每種退化類型，各挑 {k} 題 DeepEyes 最常答錯的題目。
挑選條件：DeepEyes 在乾淨圖答對，但在退化圖答錯的嚴重度最多（DeepEyes 不做 restore，結果在 results/e6h）。
MME-RealWorld 只跑過嚴重度 2，所以它的題目只依嚴重度 2 挑選；嚴重度 1 和 3 的圖也附上，但沒有 DeepEyes 的答案。

- images/<bench>/<type>/<sample>/：clean（原圖）、sev1、sev2、sev3（嚴重度 1 到 3）。
- questions.jsonl：一行一題（{n} 題），有圖片路徑、題目、選項，沒有答案。可以直接交給受測的 agent。
- answers.jsonl：同樣的 qid，有正確答案和 DeepEyes 的回答。評分時才打開，不要讓受測的 agent 看到。

退化類型：overexposure_ev（過曝）、defocus_blur（失焦模糊）、haze_veil（霧）、rain（雨）、snow（雪）、underwater（水下）、lowlight（低光）。
圖片來自 V* 和 MME-RealWorld，授權不允許公開散布，只能私下分享。
"""


def load_run(bench, cond):
    path = os.path.join(ROOT, "results", "e6h", f"{bench}__{cond}__none__deepeyes.jsonl")
    return {r["id"]: r for r in map(json.loads, open(path))}


def tie(sid):
    return hashlib.md5(sid.encode()).hexdigest()


def pick(bench, deg, samples, clean, k):
    """Return the k hardest samples for one degradation type, hardest first."""
    runs = {s: load_run(bench, f"{deg}{s}") for s in RUN_SEVS[bench]}
    pool = [x for x in samples if clean[x.id]["correct"]]
    pool.sort(key=lambda x: (-sum(not runs[s][x.id]["correct"] for s in runs),
                             [runs[s][x.id]["correct"] for s in sorted(runs)], tie(x.id)))
    if bench != "mmerw_ocr":
        return pool[:k], runs
    top = [x for x in pool if not runs[2][x.id]["correct"]]
    by_cat = {}
    for x in top:
        by_cat.setdefault(x.category, []).append(x)
    out = []
    while len(out) < k and any(by_cat.values()):
        for c in sorted(by_cat):
            if by_cat[c] and len(out) < k:
                out.append(by_cat[c].pop(0))
    return out, runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "e6_hard"))
    a = ap.parse_args()
    shutil.rmtree(a.out, ignore_errors=True)
    qf = []
    af = []
    for bench in RUN_SEVS:
        samples = data.load(bench)
        clean = load_run(bench, "clean")
        for deg in TYPES:
            chosen, runs = pick(bench, deg, samples, clean, a.k)
            for rank, x in enumerate(chosen, 1):
                rel = os.path.join("images", bench, deg, stem(x.id))
                os.makedirs(os.path.join(a.out, rel))
                ext = os.path.splitext(x.image_path)[1]
                shutil.copy(x.image_path, os.path.join(a.out, rel, "clean" + ext))
                imgs = {"clean": os.path.join(rel, "clean" + ext)}
                for s in (1, 2, 3):
                    shutil.copy(os.path.join(ROOT, "data", "e6_degraded", bench, f"{deg}{s}", stem(x.id) + ".png"),
                                os.path.join(a.out, rel, f"sev{s}.png"))
                    imgs[f"sev{s}"] = os.path.join(rel, f"sev{s}.png")
                options = [f"{chr(65 + i)}. {o}" for i, o in enumerate(x.options)]
                deepeyes = {"clean": clean[x.id]["pred"]} | {f"sev{s}": runs[s][x.id]["pred"] for s in runs}
                for cond, img in imgs.items():
                    qid = f"{bench}/{deg}/{stem(x.id)}/{cond}"
                    qf.append({"qid": qid, "bench": bench, "degradation": deg, "severity": cond, "image": img,
                               "question": x.question, "options": options})
                    af.append({"qid": qid, "sample_id": x.id, "rank": rank, "answer": x.answer,
                               "answer_text": options[ord(x.answer) - 65], "deepeyes": deepeyes.get(cond)})
    with open(os.path.join(a.out, "questions.jsonl"), "w") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in qf)
    with open(os.path.join(a.out, "answers.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in af)
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write(README.format(k=a.k, n=len(qf)))
    print(f"{len(qf)} questions -> {a.out}")


if __name__ == "__main__":
    main()
