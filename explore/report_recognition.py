"""Report table "Degradation recognition": share of images DeepEyes recognizes with each question format (E6 probes).

  python explore/report_recognition.py
Four question formats, each with a fixed rule (no calibration):
  yes/no per type: p(yes) > 0.5 on the question of the true type (on clean images: any of the 7 questions);
  generic: p(yes) > 0.5 on "Is the visual quality of this image degraded?";
  listed: p(yes) > 0.5 on the question that names all seven types (results/e6l and e6lb, severity 2 only);
  choose the type: the picked option of the 11-option multiple choice is the true type (on clean: not "clean").
The listed records come from e6_probe.py --formats listed --tag e6l and e6_trackb.py --formats listed --tag e6lb.
Synthetic: V* (191) and MME-RealWorld OCR (300), severity 2. Real: the paired real datasets (trackb).
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "explore"))
from e6_analyze import load_probe  # noqa: E402

TYPES = ["lowlight", "overexposure", "blur", "haze", "rain", "snow", "underwater"]
COND = {"lowlight": "lowlight", "overexposure": "overexposure_ev", "blur": "defocus_blur", "haze": "haze_veil",
        "rain": "rain", "snow": "snow", "underwater": "underwater"}
FORMATS = ["yes/no per type", "generic \"degraded?\"", "listed", "choose the type (11 options)"]
THREE = [0, 1, 3]  # the formats of the severity table
BENCHES = ["vstar", "mmerw_ocr"]


def hits(rec, fam):
    """(yes/no, generic, types listed, choose) hit for one record whose true type is fam ('clean' = false alarm)."""
    yn = rec["yn"]
    listed = yn["listed"]["p_yes"] > 0.5 if "listed" in yn else np.nan
    if fam == "clean":
        return (any(yn[t]["p_yes"] > 0.5 for t in TYPES), yn["degraded"]["p_yes"] > 0.5, listed,
                rec.get("mc_pred") not in ("clean", None))
    return yn[fam]["p_yes"] > 0.5, yn["degraded"]["p_yes"] > 0.5, listed, rec.get("mc_pred") == fam


def rates(recs, keys, fam):
    h = np.array([hits(r, fam) for k in keys for r in recs[k].values()], dtype=float)
    return h.mean(0) * 100, len(h)


def main():
    recs = load_probe("e6", "deepeyes")
    for k, d in load_probe("e6l", "deepeyes").items():
        for i, rec in d.items():
            recs[k][i]["yn"].update(rec["yn"])
    syn = {t: rates(recs, [(b, f"{COND[t]}{s}") for b in BENCHES], t) for t in TYPES for s in [2]}
    syn["clean"] = rates(recs, [(b, "clean") for b in BENCHES], "clean")
    sev = {(t, s): rates(recs, [(b, f"{COND[t]}{s}") for b in BENCHES], t)[0] for t in TYPES for s in (1, 2, 3)}
    real = {t: rates(recs, [("trackb", f"real_{t}")], t) for t in TYPES if ("trackb", f"real_{t}") in recs}

    L = ["# Degradation recognition (DeepEyes-7B, % of images)", "",
         "Synthetic = V* + MME-RealWorld OCR, severity 2. Clean = false alarms on the undegraded images.", "",
         "| set | type | n | " + " | ".join(FORMATS) + " |", "|---|---|---|" + "---|" * len(FORMATS)]
    for name, d in (("synthetic", syn), ("real", real)):
        for t, (r, n) in d.items():
            L.append(f"| {name} | {t} | {n} | " + " | ".join(f"{x:.1f}" for x in r) + " |")
    L += ["", "Real sets: LOL (low light), SICE Part 1 (overexposure, brightest frame of each sequence), DPDD "
          "(defocus blur), NH-HAZE (haze), RealRain-1k, Snow100K (snow, "
          "synthesized), UIEB (underwater). Their reference images are not always clean: the matched yes/no question "
          "fires on 46% of the NH-HAZE, 27% of the rain and 100% of the UIEB references (results/e6/summary_deepeyes.md)."]
    L += ["", "Synthetic, by severity (1 / 2 / 3)", "", "| type | " + " | ".join(FORMATS[i] for i in THREE) + " |", "|---|---|---|---|"]
    for t in TYPES:
        L.append(f"| {t} | " + " | ".join(" / ".join(f"{sev[(t, s)][i]:.0f}" for s in (1, 2, 3)) for i in THREE) + " |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
