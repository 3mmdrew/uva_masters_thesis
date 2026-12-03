"""Dynamic behaviour comparison of consensus diagrams against references."""

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import expm

from analysis import loops
from analysis.common import ANALYSIS_SEED, RESULTS, rng
from analysis.deciding import wilson
from analysis.metrics import TAU0

LOW = 0.1
HIGH = 1.0
RHO = 0.9
RHOS = (0.5, 0.7, 0.9)
DRAWS = 1000
OUTCOME = {"social_norms": "group-level bmi"}
TIMES = np.linspace(0, 40, 81)
SWEEP = np.round(np.arange(0.05, 1.0, 0.025), 3)


def diagrams(out=RESULTS):
    d = pd.read_csv(out / "links.csv")
    mask = (d.stage == "main") & (d.condition == "sampled") & (d.variant == "valid")
    d = d[mask]
    for (model, doc), b in d.groupby(["model", "document"]):
        ref = b[b.in_gold]
        cons = b[b.p >= TAU0]
        assert not cons.duplicated(["source", "target"]).any(), (model, doc)
        ref_map = dict(zip(zip(ref.source, ref.target), ref.polarity))
        cons_map = dict(zip(zip(cons.source, cons.target), cons.polarity))
        yield model, doc, ref_map, cons_map


def matrix(diagram, strength, index):
    n = len(index)
    w = np.zeros((n, n))
    for (s, t), q in diagram.items():
        val = strength[(s, t)]
        w[index[t], index[s]] = val if q == "+" else -val
    return w


def paths(diagram, variables):
    g = nx.DiGraph(list(diagram))
    rows = []
    for i in variables:
        row = []
        for j in variables:
            has_path = i != j and j in g and i in nx.descendants(g, j)
            row.append(has_path)
        rows.append(row)
    return np.array(rows)


def draws(ref, other, key, rho, n=DRAWS):
    variables = sorted({v for pair in (*ref, *other) for v in pair})
    index = {v: i for i, v in enumerate(variables)}
    pairs = sorted(set(ref) | set(other))
    g = rng(key)
    for _ in range(n):
        strength = dict(zip(pairs, g.uniform(LOW, HIGH, len(pairs))))
        w_ref = matrix(ref, strength, index)
        w_other = matrix(other, strength, index)
        radius = np.abs(np.linalg.eigvals(np.abs(w_ref))).max()
        assert radius > 0, "a reference without loops has no feedback to scale"
        yield variables, w_ref * rho / radius, w_other * rho / radius


def settles(w):
    return np.linalg.eigvals(w).real.max() < 1


def compare(ref, other, key, rho=RHO, outcome=None):
    ref_vars = sorted({v for pair in ref for v in pair})
    had = paths(ref, ref_vars)
    has = paths(other, ref_vars)
    if outcome is not None:
        had[[v != outcome for v in ref_vars]] = False
    kept = had & has

    flipped = []
    ratios = []
    settled = 0
    for variables, w_ref, w_other in draws(ref, other, key, rho):
        if not settles(w_other):
            continue
        settled += 1
        ref_idx = [variables.index(v) for v in ref_vars]
        rows = np.ix_(ref_idx, ref_idx)
        eye = np.eye(len(variables))
        a = np.linalg.inv(eye - w_ref)[rows][kept]
        b = np.linalg.inv(eye - w_other)[rows][kept]
        flipped.append((np.sign(a) != np.sign(b)).sum() / had.sum())
        ratios.append(np.abs(np.log(np.abs(b / a))))

    all_ref_paths = paths(ref, ref_vars)
    factor = (
        float(np.exp(np.median(np.concatenate(ratios))))
        if settled and kept.any()
        else np.nan
    )
    return {
        "n_effects": int(had.sum()),
        "lost": (had & ~has).sum() / had.sum(),
        "new": int((has & ~all_ref_paths).sum()),
        "settles": settled / DRAWS,
        "reversed": np.mean(flipped) if settled else np.nan,
        "factor": factor,
    }


def differences(ref, cons):
    out = {}
    for pair in sorted(set(ref) | set(cons)):
        if ref.get(pair) == cons.get(pair):
            continue
        if pair in ref and pair in cons:
            kind = "sign"
        elif pair in ref:
            kind = "missing"
        else:
            kind = "extra"

        variant = {k: v for k, v in ref.items() if k != pair}
        if pair in cons:
            variant[pair] = cons[pair]
        out[(kind, pair[0], pair[1])] = variant
    return out


def loop_types(diagram):
    link_list = [(s, t, q) for (s, t), q in diagram.items()]
    kinds = [kind for _, kind in loops.loops(link_list)]
    return kinds.count("R"), kinds.count("B")


def response(ref, cons, key, outcome, rho=RHO):
    ref_vars = sorted({v for pair in ref for v in pair})
    ref_paths = paths(ref, ref_vars)
    out_idx = ref_vars.index(outcome)
    paths_to = {
        v for v in ref_vars
        if v != outcome and ref_paths[out_idx, ref_vars.index(v)]
    }

    curves = {
        (name, v): []
        for name in ("reference", "consensus")
        for v in paths_to
    }
    for variables, w_ref, w_cons in draws(ref, cons, key, rho, n=200):
        eye = np.eye(len(variables))
        o = variables.index(outcome)
        for name, w in (("reference", w_ref), ("consensus", w_cons)):
            a = w - eye
            traj = []
            for t in TIMES:
                traj.append(np.linalg.solve(a, expm(a * t) - eye)[o])
            x = np.array(traj)
            for v in paths_to:
                curves[(name, v)].append(x[:, variables.index(v)])

    rows = []
    for (name, v), xs in curves.items():
        q = np.quantile(xs, [0.1, 0.5, 0.9], axis=0)
        for i, t in enumerate(TIMES):
            rows.append({
                "diagram": name,
                "source": v,
                "t": t,
                "q10": q[0, i],
                "q50": q[1, i],
                "q90": q[2, i],
            })
    return pd.DataFrame(rows)


def effects(ref, cons, key, rho=RHO):
    a_list = []
    b_list = []
    variables = None
    for variables, w_ref, w_cons in draws(ref, cons, key, rho):
        eye = np.eye(len(variables))
        a_list.append(np.linalg.inv(eye - w_ref))
        b_list.append(np.linalg.inv(eye - w_cons))

    a = np.array(a_list)
    b = np.array(b_list)
    ref_vars = sorted({v for pair in ref for v in pair})

    rows = []
    for s in ref_vars:
        j = variables.index(s)
        for t in ref_vars:
            if s == t:
                continue
            i = variables.index(t)
            rows.append({
                "source": s,
                "target": t,
                "reference": np.median(a[:, i, j]),
                "consensus": np.median(b[:, i, j]),
                "reversed": np.mean(np.sign(a[:, i, j]) != np.sign(b[:, i, j])),
            })
    return pd.DataFrame(rows)


def sweep(ref, cons, key, outcome, rhos=SWEEP, n=200):
    rows = []
    for rho in rhos:
        got = {"reference": [], "consensus": []}
        variables = None
        for variables, w_ref, w_cons in draws(ref, cons, key, rho, n):
            o = variables.index(outcome)
            eye = np.eye(len(variables))
            for name, w in (("reference", w_ref), ("consensus", w_cons)):
                lead = np.linalg.eigvals(w).real.max()
                if lead < 1:
                    eff = np.linalg.inv(eye - w)[o]
                else:
                    eff = np.full(len(variables), np.nan)
                got[name].append((lead, eff))

        for name, xs in got.items():
            lead = np.array([x[0] for x in xs])
            s = np.array([x[1] for x in xs])
            if (lead < 1).any():
                q = np.nanquantile(s, [0.1, 0.5, 0.9], axis=0)
                settle_rate = (lead < 1).mean()
                med_lead = np.median(lead)
                for i, v in enumerate(variables):
                    if v == outcome:
                        continue
                    rows.append({
                        "diagram": name,
                        "source": v,
                        "rho": rho,
                        "settles": settle_rate,
                        "q10": q[0, i],
                        "q50": q[1, i],
                        "q90": q[2, i],
                        "lead": med_lead,
                    })
    return pd.DataFrame(rows)


def case(model, doc, ref, cons, out):
    runs = pd.read_csv(out / "runs.csv")
    run_mask = (
        (runs.model == model)
        & (runs.document == doc)
        & runs.stage.isin(["main", "extend"])
        & (runs.condition == "sampled")
        & runs.valid
    )
    n_v = int(run_mask.sum())

    links_df = pd.read_csv(out / "links.csv")
    link_mask = (
        (links_df.model == model)
        & (links_df.document == doc)
        & (links_df.stage == "main")
        & (links_df.condition == "sampled")
        & (links_df.variant == "valid")
    )
    p_series = links_df[link_mask].set_index(["source", "target", "polarity"]).p

    key = f"{ANALYSIS_SEED}:{model}:{doc}:behaviour"
    z = stats.norm.ppf(0.975)
    n_r, n_b = loop_types(ref)
    rows = [{"variant": "reference", "n_r": n_r, "n_b": n_b}]

    variants = dict(differences(ref, cons))
    variants[("consensus",)] = cons

    for (kind, *pair), diagram in variants.items():
        row = {"variant": kind}
        if pair:
            row["source"] = pair[0]
            row["target"] = pair[1]
        if kind in ("sign", "extra"):
            pol = cons[(pair[0], pair[1])]
            rec = p_series[(pair[0], pair[1], pol)]
            lo, hi = wilson(round(rec * n_v), n_v, z)
            row["polarity"] = pol
            row["p"] = rec
            row["lo"] = lo
            row["hi"] = hi

        n_r, n_b = loop_types(diagram)
        every = compare(ref, diagram, key)
        on_outcome = compare(ref, diagram, key, outcome=OUTCOME[doc])
        row.update({
            "n_r": n_r,
            "n_b": n_b,
            "lost": every["lost"],
            "settles": every["settles"],
            "reversed": every["reversed"],
            "factor": every["factor"],
            "reversed_outcome": on_outcome["reversed"],
            "factor_outcome": on_outcome["factor"],
        })
        rows.append(row)

    df = pd.DataFrame(rows)
    df.insert(0, "document", doc)
    df.insert(0, "model", model)
    cols = [
        "model",
        "document",
        "variant",
        "source",
        "target",
        "polarity",
        "p",
        "lo",
        "hi",
        "n_r",
        "n_b",
        "lost",
        "settles",
        "reversed",
        "factor",
        "reversed_outcome",
        "factor_outcome",
    ]
    return df[cols]


def behaviour(out=RESULTS):
    m = pd.read_csv(out / "metrics.csv")
    mask = (
        (m.stage == "main")
        & (m.condition == "sampled")
        & (m.variant == "valid")
        & (m.level == "link")
        & (m.metric == f"f1@{TAU0}")
    )
    f1 = m[mask].set_index(["model", "document"]).value

    rows = []
    block_map = {}
    for model, doc, ref, cons in diagrams(out):
        block_map[(model, doc)] = (ref, cons)
        shared = set(ref) & set(cons)
        size = {
            "f1": f1[(model, doc)],
            "n_missing": len(set(ref) - set(cons)),
            "n_extra": len(set(cons) - set(ref)),
            "n_sign": sum(ref[k] != cons[k] for k in shared),
        }
        key = f"{ANALYSIS_SEED}:{model}:{doc}:behaviour"
        for rho in RHOS:
            row = {"model": model, "document": doc, "rho": rho}
            row.update(size)
            row.update(compare(ref, cons, key, rho))
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out / "behaviour.csv", index=False)

    model, doc = f1[f1 < 1].idxmax()
    ref, cons = block_map[(model, doc)]
    case_df = case(model, doc, ref, cons, out)
    case_df.to_csv(out / "behaviour_case.csv", index=False)

    key = f"{ANALYSIS_SEED}:{model}:{doc}:behaviour"
    effects(ref, cons, key).to_csv(out / "behaviour_effects.csv", index=False)
    sweep(ref, cons, key, OUTCOME[doc]).to_csv(out / "behaviour_sweep.csv", index=False)
    response(ref, cons, key, OUTCOME[doc]).to_csv(
        out / "behaviour_response.csv", index=False
    )

    primary = df[df.rho == RHO].drop(columns="rho")
    print(primary.to_string(index=False, float_format="%.2f"))
    print(case_df.to_string(index=False, float_format="%.2f"))
    return df, case_df


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS
    behaviour(out_dir)
