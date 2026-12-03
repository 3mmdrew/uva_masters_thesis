"""Convergence curves, N*, retrospective stopping rule, and cost axis."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import loops, metrics
from analysis.common import ANALYSIS_SEED, RESULTS, rng
from experiment import plan

TAU0 = metrics.TAU0
ETA_STAB = 0.95
EPS_VAL = 0.01
W = 5
K = 3
ETA_STOP = 0.95
N_MIN = 10
GRID = [(w, k) for w in (3, 5, 10) for k in (2, 3, 4)]
R = 100
B = 200
N_PERM = 1000
BAND_COLUMNS = ("jaccard_to_full_lo", "jaccard_to_full_hi", "f1_lo", "f1_hi")

loops_of = lru_cache(maxsize=20_000)(loops.loops)


def sizes(n):
    grid = set(range(1, min(20, n) + 1))
    grid.update(range(25, min(n, 100) + 1, 5))
    grid.update(range(125, n + 1, 25))
    grid.add(n)
    return sorted(grid)


def jaccard(a, b):
    return metrics.FROM_COUNTS[metrics.jaccard]((a & b).sum(-1), a.sum(-1), b.sum(-1))


def f1(a, g):
    return metrics.FROM_COUNTS[metrics.f1]((a & g).sum(-1), a.sum(-1), g.sum())


def to_sets(units, a):
    out = []
    for row in np.atleast_2d(a):
        link_set = frozenset(units[i] for i in np.flatnonzero(row))
        out.append(loops_of(link_set))
    return out


def scorer(units, g, full, level):
    if level == "link":
        def link_score(a):
            return jaccard(a, full), f1(a, g)
        return link_score

    full_l = to_sets(units, full)[0]
    gold_l = to_sets(units, g)[0]

    def loop_score(a):
        j_vals = []
        f_vals = []
        for s in to_sets(units, a):
            j_vals.append(metrics.jaccard(s, full_l))
            f_vals.append(metrics.f1(s, gold_l))
        return np.array(j_vals), np.array(f_vals)

    return loop_score


def curve(x, units, g, level, key, r, bands=None):
    gen = rng(key)
    n = len(x)
    full = x.mean(0) >= TAU0
    score = scorer(units, g, full, level)
    out = {}
    for m in sizes(n):
        idx = np.stack([gen.choice(n, m, replace=False) for _ in range(r)])
        j, f = score(x[idx].mean(1) >= TAU0)
        out[m] = (j.mean(), f.mean())
        if bands is not None:
            j_lo, j_hi = np.percentile(j, [2.5, 97.5])
            f_lo, f_hi = np.percentile(f, [2.5, 97.5])
            bands[m] = (j_lo, j_hi, f_lo, f_hi)
    f_full = score(full[None])[1][0]
    return out, f_full


def nstar(c, f_full):
    n_stab = min(m for m, (j, _) in c.items() if j >= ETA_STAB)
    n_val = min(m for m, (_, f) in c.items() if abs(f - f_full) <= EPS_VAL)
    return n_stab, n_val


def stopping(x, units, g, level, key, n_perm):
    gen = rng(key)
    n = len(x)
    raw_rules = [(W, K, ETA_STOP), (W, K, 1.0)]
    for w, k in GRID:
        raw_rules.append((w, k, ETA_STOP))
    rules = list(dict.fromkeys(raw_rules))

    cps = {w: list(range(w, n + 1, w)) for w, _, _ in rules}
    ns = sorted({m for c in cps.values() for m in c})
    perms = np.stack([gen.permutation(n) for _ in range(n_perm)])

    cons_chunks = {m: [] for m in ns}
    for lo in range(0, n_perm, 100):
        cum = np.cumsum(x[perms[lo:lo + 100]], axis=1, dtype=np.uint16)
        for m in ns:
            cons_chunks[m].append(cum[:, m - 1] / m >= TAU0)
    cons = {m: np.concatenate(v) for m, v in cons_chunks.items()}

    full = x.mean(0) >= TAU0
    score = scorer(units, g, full, level)
    jf = {}
    f_map = {}
    for m in ns:
        j_arr, f_arr = score(cons[m])
        jf[m] = j_arr
        f_map[m] = f_arr

    f_full = score(full[None])[1][0]
    sets = {m: to_sets(units, cons[m]) for m in ns} if level == "loop" else {}

    def succ(m1, m2):
        if level == "link":
            return jaccard(cons[m1], cons[m2])
        return np.array([metrics.jaccard(a, b) for a, b in zip(sets[m1], sets[m2])])

    rows = []
    for w, k, eta in rules:
        c = cps[w]
        if len(c) > 1:
            j = np.stack([succ(c[i - 1], c[i]) for i in range(1, len(c))], axis=1)
        else:
            j = np.zeros((n_perm, 0))

        stop = np.full(n_perm, -1)
        for i in range(k, len(c)):
            if c[i] >= N_MIN:
                ok = (stop < 0) & (j[:, i - k:i] >= eta).all(1)
                stop[ok] = i

        done = stop >= 0
        at = [c[i] for i in stop[done]]
        perm_idx = np.flatnonzero(done)
        if done.any():
            q = np.percentile(at, [10, 25, 50, 75, 90])
            n_stop_mean = np.mean(at)
            f1_loss_mean = np.mean([f_full - f_map[m][i] for m, i in zip(at, perm_idx)])
            jac_mean = np.mean([jf[m][i] for m, i in zip(at, perm_idx)])
        else:
            q = [np.nan] * 5
            n_stop_mean = np.nan
            f1_loss_mean = np.nan
            jac_mean = np.nan

        rows.append({
            "w": w,
            "k": k,
            "eta": eta,
            "n_perm": n_perm,
            "share_censored": 1 - done.mean(),
            "n_stop_q10": q[0],
            "n_stop_q25": q[1],
            "n_stop_q50": q[2],
            "n_stop_q75": q[3],
            "n_stop_q90": q[4],
            "n_stop_mean": n_stop_mean,
            "f1_loss_mean": f1_loss_mean,
            "jaccard_to_full_mean": jac_mean,
        })
    return rows


def cell(job):
    model, doc, level, x, units, g, main, cost, cost_once, r, b, n_perm = job
    key = f"{ANALYSIS_SEED}:{model}:{doc}:{level}"
    tag = {"model": model, "document": doc, "level": level}

    bands = {}
    c, f_full = curve(x, units, g, level, f"{key}:curve", r, bands)
    curves = []
    for m, (j_val, f_val) in c.items():
        row = dict(tag)
        row.update({
            "N": m,
            "jaccard_to_full": j_val,
            "f1": f_val,
            "cost": m * cost,
            "cost_prompt_once": cost_once(m),
        })
        for col, val in zip(BAND_COLUMNS, bands[m]):
            row[col] = val
        curves.append(row)

    ns = nstar(c, f_full)
    lo, hi = interval(x, units, g, level, f"{key}:boot", r, b)
    nstars = []
    for name, v, lo_v, hi_v in zip(("n_stab", "n_val"), ns, lo, hi):
        row = dict(tag)
        row.update({"metric": name, "value": v, "lo": lo_v, "hi": hi_v})
        nstars.append(row)

    stops = []
    for srow in stopping(x, units, g, level, f"{key}:stop", n_perm):
        row = dict(tag)
        row.update(srow)
        stops.append(row)

    ext = []
    if not main.all():
        xm = x[main]
        cm, fm = curve(xm, units, g, level, f"{key}:main", r)
        nm = nstar(cm, fm)
        mlo, mhi = interval(xm, units, g, level, f"{key}:main:boot", r, b)
        full_cons = x.mean(0) >= TAU0
        main_cons = xm.mean(0) >= TAU0
        j_main = scorer(units, g, full_cons, level)(main_cons[None])[0][0]

        row = dict(tag)
        row.update({
            "n_main": len(xm),
            "n_pooled": len(x),
            "jaccard_main_pooled": j_main,
            "f1_main": fm,
            "f1_pooled": f_full,
        })
        for i, name in enumerate(("n_stab", "n_val")):
            row[f"{name}_main"] = nm[i]
            row[f"{name}_main_lo"] = mlo[i]
            row[f"{name}_main_hi"] = mhi[i]
            row[f"{name}_pooled"] = ns[i]

        inside = all(mlo[i] <= ns[i] <= mhi[i] for i in (0, 1))
        row["x1"] = j_main >= ETA_STAB
        row["x2"] = inside
        row["x3"] = abs(f_full - fm) <= EPS_VAL
        ext = [row]

    print(model, doc, level, *ns, flush=True)
    return curves, nstars, stops, ext


def interval(x, units, g, level, key, r, b):
    gen = rng(key)
    n = len(x)
    draws = []
    for i in range(b):
        sample = x[gen.integers(n, size=n)]
        c, f_full = curve(sample, units, g, level, f"{key}:{i}", r)
        draws.append(nstar(c, f_full))
    return np.percentile(draws, [2.5, 97.5], axis=0)


def blocks(out):
    rl = pd.read_csv(out / "run_links.csv")
    gl = pd.read_csv(out / "gold_links.csv")
    runs = pd.read_csv(out / "runs.csv")
    mask = runs.stage.isin(("main", "extend")) & (runs.condition == "sampled") & runs.valid
    runs = runs[mask]

    by_run = {}
    for k, d in rl.groupby("run_id"):
        by_run[k] = frozenset(zip(d.source, d.target, d.polarity))

    for (model, doc), d in runs.groupby(["model", "document"]):
        sets = [by_run.get(k, frozenset()) for k in d.run_id]
        gd = gl[gl.document == doc]
        gold = frozenset(zip(gd.source, gd.target, gd.polarity))
        units, x = metrics.incidence(sets, extra=gold)
        gold_mask = np.array([u in gold for u in units])
        yield model, doc, d, x, units, gold_mask


def convergence(out=RESULTS, r=R, b=B, n_perm=N_PERM):
    jobs = []
    for model, doc, d, x, units, g in blocks(out):
        p = plan.MODELS[model]["params"]
        n_in = d.prompt_tokens.mean()
        n_out = d.completion_tokens.mean()
        is_main = (d.stage == "main").to_numpy()
        mean_cost = d.cost.mean()
        cost_once = partial(_cost_once, p, n_in, n_out)
        for level in ("link", "loop"):
            jobs.append((
                model, doc, level, x, units, g, is_main, mean_cost, cost_once, r, b, n_perm
            ))

    with ProcessPoolExecutor() as pool:
        parts = list(pool.map(cell, jobs))

    names = ("convergence", "nstar", "stopping", "extend")
    for i, name in enumerate(names):
        rows = [row for part in parts for row in part[i]]
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)


def _cost_once(p, n_in, n_out, m):
    return 2 * p * (n_in + m * n_out)


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    convergence(out_dir)
