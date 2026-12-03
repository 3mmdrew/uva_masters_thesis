"""Paired bootstrap differences between variable, link, and loop Jaccard stability."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from analysis import canonicalise, loops, metrics
from analysis.common import ANALYSIS_SEED, RESULTS, rng

B = 1000
LEVELS = ("variable", "link", "loop")


def kmap(out, doc):
    df = pd.read_csv(out / "canon" / f"{doc}.csv", dtype=str, keep_default_na=False)
    out_map = {}
    for r, k, f in zip(df.raw, df.cluster, df.flip):
        out_map[r] = (int(k), f == "1")
    return out_map


def cells(records, out):
    maps = {}
    by_cell = {}
    filtered = [
        r for r in records
        if r["stage"] in ("main", "extend")
        and r["condition"] == "sampled"
        and r["valid"]
    ]
    filtered.sort(key=lambda r: (r["stage"], r["repetition"]))

    for r in filtered:
        doc = r["document"]
        if doc not in maps:
            maps[doc] = kmap(out, doc)
        km = maps[doc]
        var_set = frozenset(km[v][0] for v in r["variables"])
        link_set = canonicalise.map_links(r["links"], km)
        by_cell.setdefault((r["model"], doc), []).append((var_set, link_set))
    return by_cell


def matrix(sets):
    all_units = sorted({u for s in sets for u in s})
    units = {u: j for j, u in enumerate(all_units)}
    rows = []
    cols = []
    for i, s in enumerate(sets):
        for u in s:
            rows.append(i)
            cols.append(units[u])

    data = np.ones(len(rows))
    shape = (len(sets), max(len(units), 1))
    x = sparse.csr_matrix((data, (rows, cols)), shape=shape)
    n = np.array([len(s) for s in sets], dtype=float)
    inter = (x @ x.T).toarray()
    return metrics.FROM_COUNTS[metrics.jaccard](inter, n[:, None], n[None, :])


def block(job):
    (model, doc), runs, b = job
    sets = {
        "variable": [v for v, _ in runs],
        "link": [k for _, k in runs],
        "loop": [loops.loops(k) for _, k in runs],
    }
    js = {lv: matrix(sets[lv]) for lv in LEVELS}
    n = len(runs)
    iu = np.triu_indices(n, k=1)

    def means(idx):
        return {lv: js[lv][np.ix_(idx, idx)][iu].mean() for lv in LEVELS}

    point = means(np.arange(n))
    gen = rng(f"{ANALYSIS_SEED}:{model}:{doc}:levels")
    draws = [means(gen.integers(n, size=n)) for _ in range(b)]

    row = {"model": model, "document": doc, "n": n}
    for lv in LEVELS:
        row[f"jaccard_{lv}"] = point[lv]

    for a, z in (("variable", "link"), ("link", "loop")):
        diffs = [d[a] - d[z] for d in draws]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        row[f"{a}_minus_{z}"] = point[a] - point[z]
        row[f"{a}_minus_{z}_lo"] = lo
        row[f"{a}_minus_{z}_hi"] = hi

    print(model, doc, n, "runs", flush=True)
    return row


def levels(records, out=RESULTS, b=B):
    jobs = []
    for key, runs in sorted(cells(records, out).items()):
        if len(runs) >= 2:
            jobs.append((key, runs, b))
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(block, jobs))
    pd.DataFrame(rows).to_csv(out / "levels.csv", index=False)


if __name__ == "__main__":
    from analysis.load import load

    records, _ = load(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS
    levels(records, out_dir)
