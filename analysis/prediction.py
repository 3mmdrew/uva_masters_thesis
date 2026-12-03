"""Analytical prediction of N*_stab from the link recurrence spectrum."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis import convergence
from analysis.common import RESULTS


def exact(k, n, m):
    return stats.hypergeom.sf(np.ceil(convergence.TAU0 * m) - 1, n, k, m)


def normal(k, n, m):
    p = k / n
    fpc = (n - m) / (n - 1) if n > 1 else 0.0
    var = p * (1 - p) / m * fpc
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (convergence.TAU0 - p) / np.sqrt(var)
        fallback = (p >= convergence.TAU0).astype(float)
        return np.where(var > 0, stats.norm.sf(z), fallback)


def jaccard_curve(k, n, tail):
    full = k / n >= convergence.TAU0
    out = {}
    for m in convergence.sizes(n):
        p = tail(k, n, m)
        den = full.sum() + p[~full].sum()
        out[m] = p[full].sum() / den if den > 0 else 1.0
    return out


def nstar_pred(k, n, tail=exact):
    curve_map = jaccard_curve(k, n, tail)
    return min(m for m, j in curve_map.items() if j >= convergence.ETA_STAB)


def prediction(out=RESULTS):
    obs = pd.read_csv(out / "nstar.csv")
    obs = obs[(obs.level == "link") & (obs.metric == "n_stab")]
    obs = obs.set_index(["model", "document"])

    rows = []
    for model, doc, _, x, _, _ in convergence.blocks(out):
        k = x.sum(0).astype(int)
        n = len(x)
        o = obs.loc[(model, doc)]
        pred = nstar_pred(k, n)
        rows.append({
            "model": model,
            "document": doc,
            "n_v": n,
            "n_links": int((k > 0).sum()),
            "n_consensus": int((k / n >= convergence.TAU0).sum()),
            "n_stab": o.value,
            "lo": o.lo,
            "hi": o.hi,
            "n_stab_pred": pred,
            "n_stab_normal": nstar_pred(k, n, normal),
            "inside": bool(o.lo <= pred <= o.hi),
            "ratio": pred / o.value,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out / "nstar_pred.csv", index=False)
    rho = stats.spearmanr(df.n_stab_pred, df.n_stab)
    print(df.to_string(index=False))
    print(
        f"inside the bootstrap interval: {df.inside.sum()} of {len(df)}; "
        f"Spearman rho = {rho.statistic:.3f} (p = {rho.pvalue:.3g})"
    )
    return df


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    prediction(out_dir)
