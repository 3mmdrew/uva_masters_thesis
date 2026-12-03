"""Canonicalisation ablation across alias table and clustering threshold."""

import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import canonicalise, convergence, deciding, match, metrics
from analysis.common import ANALYSIS_SEED, RESULTS

MAPS = {
    "A0": (True, canonicalise.DELTA),
    "A1": (False, canonicalise.DELTA),
    "A2": (False, 1e-6),
}


@contextmanager
def aliases(on):
    saved = canonicalise.ALIASES
    canonicalise.ALIASES = saved if on else {}
    try:
        yield
    finally:
        canonicalise.ALIASES = saved


def build(raw, doc, embed, on, delta):
    with aliases(on):
        kappa = canonicalise.canonicalise(raw, embed, delta)
        links = match.gold_links(doc)
        labels = {v for s, t, _ in links for v in (s, t)}
        gold_spec = {v: match.ANTONYMS[doc].get(v, (v, False)) for v in labels}
        gmap = canonicalise.assign_gold(gold_spec, kappa, embed, delta)
    return kappa["map"], canonicalise.map_links(links, gmap), kappa["names"]


def lost_links(cons):
    touched = set(canonicalise.ALIASES) | set(canonicalise.ALIASES.values())
    rows = []
    for (model, doc), by_map in sorted(cons.items()):
        for change, a, b in (("lost", "A0", "A1"), ("gained", "A1", "A0")):
            for s, t, q in sorted(by_map[a] - by_map[b]):
                rows.append({
                    "model": model,
                    "document": doc,
                    "change": change,
                    "source": s,
                    "target": t,
                    "polarity": q,
                    "alias_endpoint": s in touched or t in touched,
                })
    return pd.DataFrame(rows)


def block_stats(model, doc, sets, gold):
    units, x = metrics.incidence(sets, extra=gold)
    g = np.array([u in gold for u in units])
    key = f"{ANALYSIS_SEED}:{model}:{doc}:link"
    full = x.mean(0) >= convergence.TAU0

    curve_map, _ = convergence.curve(x, units, g, "link", f"{key}:curve", convergence.R)
    stop_rows = convergence.stopping(
        x, units, g, "link", f"{key}:stop", convergence.N_PERM
    )
    windowed = None
    for r in stop_rows:
        if (r["w"], r["k"], r["eta"]) == (
            convergence.W,
            convergence.K,
            convergence.ETA_STOP,
        ):
            windowed = r
            break

    dec_rows = deciding.evaluate(
        x, g, f"{key}:stop", convergence.N_PERM, [(0, 0.95), (3, 0.95)]
    )
    dec = {(r["k_u"], r["conf"]): r for r in dec_rows}

    n_stab = min(m for m, (j, _) in curve_map.items() if j >= convergence.ETA_STAB)
    return {
        "n_v": len(sets),
        "n_links": int((x.sum(0) > 0).sum()),
        "n_consensus": int(full.sum()),
        "jaccard": metrics.pairwise(sets, metrics.jaccard),
        "f1": convergence.f1(full[None], g)[0],
        "auroc": metrics.discrimination(metrics.recurrence(sets), gold)[0],
        "n_stab": n_stab,
        "n_stop_windowed": windowed["n_stop_q50"],
        "n_stop_decided": dec[(0, 0.95)]["n_stop_q50"],
        "censored_decided": dec[(0, 0.95)]["share_censored"],
        "error_decided": dec[(0, 0.95)]["decision_error_mean"],
        "n_stop_decided3": dec[(3, 0.95)]["n_stop_q50"],
        "censored_decided3": dec[(3, 0.95)]["share_censored"],
    }


def check_a0(d, out):
    a0 = d[d["map"] == "A0"].set_index(["model", "document"])
    m = pd.read_csv(out / "metrics.csv")
    mask = (
        (m.stage == "main")
        & (m.condition == "sampled")
        & (m.variant == "valid")
        & (m.level == "link")
    )
    stored = m[mask].pivot_table(
        index=["model", "document"], columns="metric", values="value"
    )
    ns = pd.read_csv(out / "nstar.csv")
    ns = ns[(ns.level == "link") & (ns.metric == "n_stab")]
    ns = ns.set_index(["model", "document"]).value

    st = pd.read_csv(out / "stopping.csv")
    st_mask = (
        (st.level == "link")
        & (st.w == convergence.W)
        & (st.k == convergence.K)
        & (st.eta == convergence.ETA_STOP)
    )
    st = st[st_mask].set_index(["model", "document"]).n_stop_q50

    dc = pd.read_csv(out / "deciding.csv")
    dc = dc[(dc.k_u == 0) & (dc.conf == 0.95)].set_index(["model", "document"])

    pairs = [
        (a0.f1, stored[f"f1@{metrics.TAU0}"]),
        (a0.jaccard, stored["jaccard"]),
        (a0.auroc, stored["auroc"]),
        (a0.n_stab, ns),
        (a0.n_stop_windowed, st),
        (a0.n_stop_decided, dc.n_stop_q50),
    ]
    bad = []
    for a_ser, s_ser in pairs:
        for idx in a_ser.index:
            if not np.isclose(a_ser[idx], s_ser[idx], equal_nan=True):
                bad.append((a_ser.name, idx))
    if bad:
        raise SystemExit(f"A0 does not reproduce the stored values: {bad[:8]}")


def ablation(records, embed, out=RESULTS):
    ext = [r for r in records if r["stage"] != "audit"]
    rows = []
    cons = {}

    for doc in sorted({r["document"] for r in ext}):
        raw = Counter()
        for r in ext:
            if r["document"] == doc and r["variables"] is not None:
                raw.update(r["variables"])

        main = [
            r for r in ext
            if r["document"] == doc
            and r["stage"] in ("main", "extend")
            and r["condition"] == "sampled"
            and r["valid"]
        ]

        for name, (on, delta) in MAPS.items():
            kmap, gold, names = build(raw, doc, embed, on, delta)
            by_model = {}
            for r in main:
                mapped = canonicalise.map_links(r["links"], kmap)
                by_model.setdefault(r["model"], []).append(mapped)

            for model, sets in sorted(by_model.items()):
                stats = block_stats(model, doc, sets, gold)
                row = {"model": model, "document": doc, "map": name}
                row.update(stats)
                rows.append(row)

                c = metrics.consensus(metrics.recurrence(sets), metrics.TAU0)
                named = {(names[s], names[t], q) for s, t, q in c}
                cons.setdefault((model, doc), {})[name] = named
                print(doc, name, model, flush=True)

    df = pd.DataFrame(rows)
    check_a0(df, out)
    df.to_csv(out / "ablation.csv", index=False)
    lost_links(cons).to_csv(out / "ablation_links.csv", index=False)
    return df


if __name__ == "__main__":
    from analysis.load import load

    records, _ = load(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS
    embedder = canonicalise.sentence_embedder(canonicalise.E)
    d = ablation(records, embedder, out_dir)

    cols = [
        "jaccard",
        "f1",
        "auroc",
        "n_links",
        "n_stab",
        "n_stop_windowed",
        "n_stop_decided3",
    ]
    w = d.pivot_table(index=["model", "document"], columns="map", values=cols)
    diff_cols = []
    for c in cols:
        for a in ("A1", "A2"):
            w[(c, f"{a}-A0")] = w[(c, a)] - w[(c, "A0")]
            diff_cols.append((c, f"{a}-A0"))
    print(w[diff_cols].round(3).to_string())
