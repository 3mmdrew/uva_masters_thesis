"""Equal-cost comparisons of model scale against sample count."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import convergence
from analysis.common import ANALYSIS_SEED, RESULTS, rng
from experiment import plan

B = 1000


def expected_f1(x, g, k, gen, r=convergence.R):
    idx = np.stack([gen.choice(len(x), k, replace=False) for _ in range(r)])
    cons = x[idx].mean(1) >= convergence.TAU0
    return convergence.f1(cons, g).mean()


def draws(x, g, k, key, b=B, r=convergence.R):
    gen = rng(key)
    n = len(x)
    out = []
    for _ in range(b):
        sample = x[gen.integers(n, size=n)]
        out.append(expected_f1(sample, g, k, gen, r))
    return np.array(out)


def cost(out=RESULTS, b=B, r=convergence.R):
    conv = pd.read_csv(out / "convergence.csv")
    conv = conv[conv.level == "link"].set_index(["model", "document", "N"]).f1

    cells = {}
    for m, doc, d, x, _, g in convergence.blocks(out):
        cells[(m, doc)] = (x, g, d.cost.mean())

    rows = []
    for doc in sorted({doc for _, doc in cells}):
        for family in ("qwen", "llama"):
            ms = [m for m, dd in cells if dd == doc and m.startswith(family)]
            ms.sort(key=lambda m: plan.MODELS[m]["params"])
            if len(ms) < 2:
                continue

            budget = cells[(ms[-1], doc)][2]
            k_map = {}
            boot = {}
            for m in ms:
                x, g, mean_cost = cells[(m, doc)]
                k_val = max(1, int(budget // mean_cost))
                k_map[m] = k_val
                key = f"{ANALYSIS_SEED}:{m}:{doc}:cost"
                boot[m] = draws(x, g, k_val, key, b, r)

            for a, z in combinations(ms, 2):
                lo, hi = np.percentile(boot[a] - boot[z], [2.5, 97.5])
                fa = conv[(a, doc, k_map[a])]
                fz = conv[(z, doc, k_map[z])]
                rows.append({
                    "family": family,
                    "document": doc,
                    "budget": budget,
                    "model_a": a,
                    "k_a": k_map[a],
                    "f1_a": fa,
                    "model_b": z,
                    "k_b": k_map[z],
                    "f1_b": fz,
                    "diff": fa - fz,
                    "lo": lo,
                    "hi": hi,
                })
            print(doc, family, k_map, flush=True)

    pd.DataFrame(rows).to_csv(out / "cost.csv", index=False)


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    cost(out_dir)
