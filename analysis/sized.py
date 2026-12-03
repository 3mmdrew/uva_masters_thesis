"""Compare scale-aware (size-hint) arm against main arm per cell."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import convergence, match, metrics
from analysis.common import ANALYSIS_SEED, RESULTS, rng

B = 1000


def stats(runs, gold, signed=frozenset(), pairs=frozenset()):
    p = metrics.recurrence(runs)
    g = metrics.consensus(p, metrics.TAU0)
    pr, rc, f = metrics.prf(g, gold)
    pf, rf, ff = metrics.prf_fidelity(g, gold, signed, pairs)
    sizes = metrics.modes(runs)
    return {
        "recall": rc,
        "precision": pr,
        "f1": f,
        "distinct_outputs": len(set(runs)),
        "n_modes": len(sizes),
        "mode_share": sizes[0] / len(runs),
        "auroc": metrics.discrimination(p, gold)[0],
        "recall_fidelity": rf,
        "precision_fidelity": pf,
        "f1_fidelity": ff,
        "recall_unstated": metrics.recall_unstated(g, gold, signed, pairs),
    }


def compare(main, sized_runs, gold, key, b=B, signed=frozenset(), pairs=frozenset()):
    gen = rng(key)
    a = stats(main, gold, signed, pairs)
    s = stats(sized_runs, gold, signed, pairs)

    draws = []
    n_main = len(main)
    n_sized = len(sized_runs)
    for _ in range(b):
        m_sample = [main[i] for i in gen.integers(n_main, size=n_main)]
        s_sample = [sized_runs[i] for i in gen.integers(n_sized, size=n_sized)]
        m_stats = stats(m_sample, gold, signed, pairs)
        z_stats = stats(s_sample, gold, signed, pairs)
        draws.append({k: z_stats[k] - m_stats[k] for k in a})

    df = pd.DataFrame(draws)
    df["distinct_outputs"] = np.nan

    rows = []
    for k in a:
        rows.append({
            "metric": k,
            "main": a[k],
            "sized": s[k],
            "diff": s[k] - a[k],
            "lo": float(np.nanpercentile(df[k], 2.5)),
            "hi": float(np.nanpercentile(df[k], 97.5)),
        })
    return rows


def sized(out=RESULTS, b=B):
    rl = pd.read_csv(out / "run_links.csv")
    gl = pd.read_csv(out / "gold_links.csv")
    runs = pd.read_csv(out / "runs.csv")
    nstar_df = pd.read_csv(out / "nstar.csv")

    by_run = {}
    for k, d in rl.groupby("run_id"):
        by_run[k] = frozenset(zip(d.source, d.target, d.polarity))

    rows = []
    sized_runs = runs[(runs.condition == "sized") & runs.valid]
    for (model, doc), d in sized_runs.groupby(["model", "document"]):
        gd = gl[gl.document == doc]
        tier_map = dict(zip(zip(gd.source, gd.target, gd.polarity), gd.tier))
        gold, signed, pairs = match.sets(tier_map)

        main_mask = (
            (runs.model == model)
            & (runs.document == doc)
            & (runs.stage == "main")
            & (runs.condition == "sampled")
            & runs.valid
        )
        main_df = runs[main_mask]
        main_sets = [by_run.get(k, frozenset()) for k in main_df.run_id]
        sized_sets = [by_run.get(k, frozenset()) for k in d.run_id]

        key = f"{ANALYSIS_SEED}:{model}:{doc}:sized"
        for r in compare(main_sets, sized_sets, gold, key, b, signed, pairs):
            row = {"model": model, "document": doc}
            row.update(r)
            rows.append(row)

        units, x = metrics.incidence(sized_sets, extra=gold)
        gold_mask = np.array([u in gold for u in units])
        c, _ = convergence.curve(
            x, units, gold_mask, "link", f"{key}:curve", convergence.R
        )
        ns_mask = (
            (nstar_df.model == model)
            & (nstar_df.document == doc)
            & (nstar_df.level == "link")
            & (nstar_df.metric == "n_stab")
        )
        n_main = nstar_df[ns_mask].iloc[0]
        n_stab = min(m for m, (j, _) in c.items() if j >= convergence.ETA_STAB)
        rows.append({
            "model": model,
            "document": doc,
            "metric": "n_stab",
            "main": n_main.value,
            "sized": n_stab,
            "diff": n_stab - n_main.value,
            "lo": np.nan,
            "hi": np.nan,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out / "sized.csv", index=False)
    return df


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    print(sized(out_dir).round(2).to_string())
