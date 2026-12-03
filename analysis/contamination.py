"""Contamination audit scoring using ROUGE-L F1."""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import metrics
from analysis.common import ANALYSIS_SEED, RESULTS
from experiment import audit

NEAR_EXACT = 0.75


def tokens(text):
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            if x == y:
                cur.append(prev[j] + 1)
            else:
                cur.append(max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred, ref):
    p = tokens(pred)
    r = tokens(ref)
    if not p or not r:
        return 0.0
    m = lcs(p, r)
    if not m:
        return 0.0
    return 2 * m / (len(p) + len(r))


def completion(text, first):
    t = tokens(text)
    f = tokens(first)
    if t[:len(f)] == f:
        return " ".join(t[len(f):])
    return text


def contamination(records, out=RESULTS, b=1000):
    items = audit.load_items()
    rows = []
    for r in records:
        if r["stage"] != "audit":
            continue
        it = items[r["document"]][r["repetition"]]
        score = rouge_l(completion(r["text"], it["first"]), it["rest"])
        rows.append({
            "model": r["model"],
            "document": r["document"],
            "item": r["repetition"],
            "variant": r["condition"],
            "finish_reason": r["finish_reason"],
            "rouge_l": score,
            "near_exact": score >= NEAR_EXACT,
        })

    df = pd.DataFrame(rows)
    summary = []
    for (model, doc), d in df.groupby(["model", "document"]):
        w = d.pivot(index="item", columns="variant", values="rouge_l")
        diff = (w.guided - w.general).to_numpy()
        key = f"{ANALYSIS_SEED}:{model}:{doc}:contamination"
        _, lo, hi = metrics.bootstrap(list(diff), np.mean, key, b=b)
        summary.append({
            "model": model,
            "document": doc,
            "n_items": len(w),
            "rouge_guided": w.guided.mean(),
            "rouge_general": w.general.mean(),
            "diff": diff.mean(),
            "lo": lo,
            "hi": hi,
            "near_exact_guided": int(d[d.variant == "guided"].near_exact.sum()),
            "near_exact_general": int(d[d.variant == "general"].near_exact.sum()),
        })

    df.to_csv(out / "contamination.csv", index=False)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out / "contamination_summary.csv", index=False)
    return summary_df


if __name__ == "__main__":
    from analysis.load import load

    records, _ = load(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS
    print(contamination(records, out_dir).round(2).to_string())
