"""Held-out split evaluation and leave-one-document-out selection for the decided-link rule."""

import sys
from pathlib import Path

import pandas as pd
from scipy import stats

from analysis import convergence, deciding
from analysis.common import ANALYSIS_SEED, RESULTS, rng

S = 20
P = 100
MAX_ERROR = 0.01


def floor(x, ref, conf):
    c = x.sum(0)
    m = len(x)
    z = stats.norm.ppf(0.5 + conf / 2)
    lo, hi = deciding.wilson(c, m, z)
    decided = (c > 0) & ((lo > convergence.TAU0) | (hi < convergence.TAU0))
    if decided.any():
        err = ((lo > convergence.TAU0) != ref)[decided].mean()
    else:
        err = 0.0
    cons = c / m >= convergence.TAU0
    jac = convergence.jaccard(cons[None], ref[None])[0]
    return err, jac


def heldout(out=RESULTS, s=S, p=P):
    rows = []
    for model, doc, _, x, _, g in convergence.blocks(out):
        n = len(x)
        for i in range(s):
            key = f"{ANALYSIS_SEED}:{model}:{doc}:link:heldout:{i}"
            idx = rng(key).permutation(n)
            half = n // 2
            a = x[idx[:half]]
            b = x[idx[half:]]
            ref = b.mean(0) >= convergence.TAU0
            for r in deciding.evaluate(a, g, f"{key}:perm", p, ref=ref):
                fe, fj = floor(a, ref, r["conf"])
                row = {
                    "model": model,
                    "document": doc,
                    "split": i,
                    "floor_error": fe,
                    "floor_jaccard": fj,
                }
                row.update(r)
                rows.append(row)
        print(model, doc, flush=True)

    raw = pd.DataFrame(rows)
    grouped = raw.groupby(["model", "document", "k_u", "conf"]).agg(
        splits=("split", "nunique"),
        share_censored=("share_censored", "mean"),
        n_stop_q50=("n_stop_q50", "median"),
        decision_error=("decision_error_mean", "mean"),
        jaccard_to_heldout=("jaccard_to_full_mean", "mean"),
        floor_error=("floor_error", "mean"),
        floor_jaccard=("floor_jaccard", "mean"),
    )
    df = grouped.reset_index()
    df.to_csv(out / "heldout.csv", index=False)
    lodo(df).to_csv(out / "lodo.csv", index=False)
    return df


def choose(train):
    best = None
    for (k_u, conf), t in train.groupby(["k_u", "conf"]):
        stop = t[t.share_censored < 0.5]
        if (stop.decision_error <= MAX_ERROR).all():
            n_stop = len(stop)
        else:
            n_stop = -1
        cand = (-n_stop, k_u, -conf)
        if best is None or cand < best:
            best = cand
    return best[1], -best[2]


def lodo(d):
    rows = []
    for held_doc in sorted(d.document.unique()):
        k_u, conf = choose(d[d.document != held_doc])
        t = d[(d.document == held_doc) & (d.k_u == k_u) & (d.conf == conf)]
        stop = t[t.share_censored < 0.5]
        rows.append({
            "test_document": held_doc,
            "k_u": k_u,
            "conf": conf,
            "blocks_stopping": len(stop),
            "blocks": len(t),
            "n_stop_q50": stop.n_stop_q50.median(),
            "decision_error_max": stop.decision_error.max(),
            "floor_error_max": stop.floor_error.max(),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    df = heldout(out_dir)
    print(df.round(4).to_string(index=False))
    print(pd.read_csv(out_dir / "lodo.csv").to_string(index=False))
