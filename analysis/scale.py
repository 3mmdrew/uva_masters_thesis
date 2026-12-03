"""Scale trend tests (Page's L) and binomial GLM slopes of link recurrence."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import page_trend_test

from analysis.common import ANALYSIS_SEED, RESULTS, rng
from experiment import plan

B = 200


def page(m, family, metric):
    mask = (
        m.model.str.startswith(family)
        & (m.condition == "sampled")
        & (m.variant == "valid")
        & (m.level == "link")
        & (m.metric == metric)
    )
    t = m[mask].pivot(index="document", columns="model", values="value")
    cols = sorted(t.columns, key=lambda c: plan.MODELS[c]["params"])
    t = t[cols]
    if t.shape[1] < 3:
        return np.nan, np.nan
    res = page_trend_test(t.to_numpy(), method="exact")
    return float(res.statistic), float(res.pvalue)


def design(counts):
    docs = sorted(counts.document.unique())
    log_params = np.log(counts.model.map(lambda m: plan.MODELS[m]["params"]))
    x = pd.DataFrame({"logp": log_params, "logtok": np.log(counts.tokens)})
    for d in docs[1:]:
        x[f"doc_{d}"] = (counts.document == d).astype(float)
    for d in docs:
        x[f"slope_{d}"] = x.logp * (counts.document == d)
    x = x.drop(columns="logp")
    if counts.model.nunique() < 3:
        x = x.drop(columns="logtok")
    return sm.add_constant(x), counts.k / counts.n, counts.n, docs


def slopes(counts):
    x, y, w, docs = design(counts)
    fit = sm.GLM(y, x, family=sm.families.Binomial(), freq_weights=w).fit()
    return {d: fit.params[f"slope_{d}"] for d in docs}


def counts_from(run_sets, tokens, gold):
    rows = []
    for (doc, model), runs in run_sets.items():
        union = set().union(*runs) | gold[doc]
        n_runs = len(runs)
        tok = tokens[(doc, model)]
        for link in union:
            k = sum(link in r for r in runs)
            rows.append({
                "document": doc,
                "model": model,
                "link": link,
                "k": k,
                "n": n_runs,
                "tokens": tok,
            })
    return pd.DataFrame(rows)


def scale(out=RESULTS, b=B):
    m = pd.read_csv(out / "metrics.csv")
    runs = pd.read_csv(out / "runs.csv")
    rl = pd.read_csv(out / "run_links.csv")
    gl = pd.read_csv(out / "gold_links.csv")

    gold = {}
    for d, g in gl.groupby("document"):
        gold[d] = frozenset(zip(g.source, g.target, g.polarity))

    by_run = {}
    for k, d in rl.groupby("run_id"):
        by_run[k] = frozenset(zip(d.source, d.target, d.polarity))

    main_mask = runs.stage.isin(("main", "extend")) & (runs.condition == "sampled") & runs.valid
    main = runs[main_mask]

    rows = []
    for family in ("qwen", "llama"):
        l_stat, p_val = page(m, family, "jaccard")
        rows.append({
            "family": family,
            "document": "all",
            "metric": "page_L_jaccard",
            "value": l_stat,
            "lo": np.nan,
            "hi": np.nan,
        })
        rows.append({
            "family": family,
            "document": "all",
            "metric": "page_p_jaccard",
            "value": p_val,
            "lo": np.nan,
            "hi": np.nan,
        })

        fam = main[main.model.str.startswith(family)]
        if fam.model.nunique() < 2:
            continue

        run_sets = {}
        tokens = {}
        for (model, doc), d in fam.groupby(["model", "document"]):
            run_sets[(doc, model)] = [by_run.get(k, frozenset()) for k in d.run_id]
            tokens[(doc, model)] = d.completion_tokens.mean()

        point = slopes(counts_from(run_sets, tokens, gold))
        gen = rng(f"{ANALYSIS_SEED}:{family}:scale")
        draws = []
        for _ in range(b):
            boot = {}
            for k, v in run_sets.items():
                boot[k] = [v[i] for i in gen.integers(len(v), size=len(v))]
            draws.append(slopes(counts_from(boot, tokens, gold)))

        for doc, val in point.items():
            ds = [d[doc] for d in draws]
            rows.append({
                "family": family,
                "document": doc,
                "metric": "slope",
                "value": val,
                "lo": float(np.percentile(ds, 2.5)),
                "hi": float(np.percentile(ds, 97.5)),
            })

    df = pd.DataFrame(rows)
    df.to_csv(out / "scale.csv", index=False)
    return df


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    print(scale(out_dir).round(3).to_string())
