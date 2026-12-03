"""Decided-link stopping rule evaluation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis import convergence
from analysis.common import ANALYSIS_SEED, RESULTS, rng

W = convergence.W
N_MIN = convergence.N_MIN
CONFIGS = [(0, 0.95), (1, 0.95), (3, 0.95), (0, 0.90)]
CHUNK = 100


def wilson(c, m, z):
    p = c / m
    denom = 1 + z * z / m
    centre = (p + z * z / (2 * m)) / denom
    half = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / denom
    return centre - half, centre + half


def _safe_mean(values):
    if not values:
        return np.nan
    return float(np.mean(values))


def evaluate(x, g, key, n_perm=convergence.N_PERM, configs=CONFIGS, ref=None):
    n = len(x)
    gen = rng(key)
    perms = np.stack([gen.permutation(n) for _ in range(n_perm)])
    cps = [m for m in range(W, n + 1, W) if m >= N_MIN]

    full = x.mean(0) >= convergence.TAU0
    target = full if ref is None else ref
    f_full = convergence.f1(full[None], g)[0]

    zs = {conf: stats.norm.ppf(0.5 + conf / 2) for _, conf in configs}
    stop = {cfg: np.full(n_perm, -1) for cfg in configs}
    at_stop = {cfg: [None] * n_perm for cfg in configs}

    for lo in range(0, n_perm, CHUNK):
        cum = np.cumsum(x[perms[lo:lo + CHUNK]], axis=1, dtype=np.uint16)
        for m in cps:
            c = cum[:, m - 1].astype(float)
            for cfg in configs:
                k_u, conf = cfg
                lo_b, hi_b = wilson(c, m, zs[conf])
                undecided = (
                    (lo_b <= convergence.TAU0) & (hi_b >= convergence.TAU0) & (c > 0)
                ).sum(1)
                ready = (stop[cfg][lo:lo + CHUNK] < 0) & (undecided <= k_u)
                for i in np.flatnonzero(ready):
                    stop[cfg][lo + i] = m
                    at_stop[cfg][lo + i] = c[i]

    rows = []
    for cfg in configs:
        k_u, conf = cfg
        done = np.flatnonzero(stop[cfg] >= 0)
        if len(done):
            q = np.percentile(stop[cfg][done], [10, 25, 50, 75, 90])
        else:
            q = [np.nan] * 5

        f1_loss = []
        jac = []
        err = []
        und = []
        for i in done:
            c = at_stop[cfg][i]
            m = stop[cfg][i]
            cons = c / m >= convergence.TAU0
            lo_b, hi_b = wilson(c, m, zs[conf])
            seen = c > 0
            decided = seen & ((lo_b > convergence.TAU0) | (hi_b < convergence.TAU0))
            f1_loss.append(f_full - convergence.f1(cons[None], g)[0])
            jac.append(convergence.jaccard(cons[None], target[None])[0])
            if decided.any():
                err.append(((lo_b > convergence.TAU0) != target)[decided].mean())
            else:
                err.append(0.0)
            und.append((seen & ~decided).sum())

        row = {
            "k_u": k_u,
            "conf": conf,
            "n_perm": n_perm,
            "share_censored": 1 - len(done) / n_perm,
            "n_stop_q10": q[0],
            "n_stop_q25": q[1],
            "n_stop_q50": q[2],
            "n_stop_q75": q[3],
            "n_stop_q90": q[4],
            "n_stop_mean": _safe_mean(list(stop[cfg][done])),
            "f1_loss_mean": _safe_mean(f1_loss),
            "jaccard_to_full_mean": _safe_mean(jac),
            "decision_error_mean": _safe_mean(err),
            "undecided_at_stop_mean": _safe_mean(und),
        }
        rows.append(row)
    return rows


def deciding(out=RESULTS, n_perm=convergence.N_PERM):
    rows = []
    for model, doc, _, x, _, g in convergence.blocks(out):
        key = f"{ANALYSIS_SEED}:{model}:{doc}:link:stop"
        for r in evaluate(x, g, key, n_perm):
            row = {"model": model, "document": doc}
            row.update(r)
            rows.append(row)
        print(model, doc, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "deciding.csv", index=False)
    return df


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    d = deciding(out_dir)
    s = pd.read_csv(out_dir / "stopping.csv")
    mask = (
        (s.level == "link")
        & (s.w == convergence.W)
        & (s.k == convergence.K)
        & (s.eta == convergence.ETA_STOP)
    )
    s = s[mask][["model", "document", "n_stop_q50", "share_censored"]]
    primary = d[(d.k_u == 0) & (d.conf == 0.95)]
    merged = primary.merge(s, on=["model", "document"], suffixes=("", "_windowed"))
    cols = [
        "model",
        "document",
        "share_censored",
        "n_stop_q50",
        "n_stop_q50_windowed",
        "share_censored_windowed",
        "f1_loss_mean",
        "jaccard_to_full_mean",
        "decision_error_mean",
    ]
    print(merged[cols].to_string(index=False))
