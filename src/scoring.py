"""Rule-based multiple-choice scoring (no LLM judge) + paired statistics."""
import re

import numpy as np

ABC = "ABCDEFGHIJK"


def _norm(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def extract_choice(pred, options):
    """Return the predicted option letter, or None if it cannot be parsed."""
    if pred is None:
        return None
    letters = ABC[: len(options)]
    p = pred.strip()
    m = re.search(r"\\boxed\{([^}]*)\}", p)
    if m:
        p = m.group(1).strip()
    # bare letter forms: "A", "A.", "(A)", "A)", "A: ..." , "A. text"
    m = re.match(rf"^\(?([{letters}])\)?(?:[\.\):,]|\s|$)", p)
    if m:
        return m.group(1)
    m = re.search(rf"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([{letters}])\)?(?:[\.\):,]|\s|$)", p, re.I)
    if m:
        return m.group(1).upper()
    # option-text match: prefer the longest option whose text appears in the prediction
    np_ = _norm(p)
    hits = [(len(_norm(o)), ABC[i]) for i, o in enumerate(options) if _norm(o) and re.search(rf"\b{re.escape(_norm(o))}\b", np_)]
    if hits:
        hits.sort(reverse=True)
        if len(hits) == 1 or hits[0][0] > hits[1][0]:
            return hits[0][1]
        return None
    # prediction is a fragment of exactly one option
    if np_:
        cont = [ABC[i] for i, o in enumerate(options) if np_ in _norm(o)]
        if len(cont) == 1:
            return cont[0]
    return None


def bootstrap_ci(correct, n_boot=2000, seed=0):
    c = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(c), (n_boot, len(c)))
    means = c[idx].mean(1)
    return float(c.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar(a, b):
    """Exact McNemar test on paired binary outcomes. Returns (b01, b10, p)."""
    from scipy.stats import binomtest
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    n01 = int((~a & b).sum())  # wrong -> right
    n10 = int((a & ~b).sum())  # right -> wrong
    n = n01 + n10
    p = 1.0 if n == 0 else binomtest(n01, n, 0.5).pvalue
    return n01, n10, float(p)
