"""Score the archived extraction runs across all models, documents, and conditions."""

import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import canonicalise, loops, match, metrics
from analysis.common import ANALYSIS_SEED, RESULTS
from experiment import plan

CAUSE = {"length": "truncated", "rejected": "rejected"}
CI_METRICS = ("alpha", "ac1", "jaccard", f"f1@{metrics.TAU0}", "auroc")
RUN_KEYS = (
    "run_id",
    "model",
    "document",
    "stage",
    "condition",
    "repetition",
    "position",
    "valid",
    "finish_reason",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "slurm_job_id",
    "slurm_step_id",
)


def pick(xs, idx):
    return [xs[i] for i in idx]


def row(metric, value, lo=np.nan, hi=np.nan):
    return {"metric": metric, "value": value, "lo": lo, "hi": hi}


def _empty_extra(_idx):
    return {}


def score(runs, gold, cons, tau_star, key, b, extra=_empty_extra, fidelity=None):
    def compute_stats(i):
        rs = pick(runs, i)
        p = metrics.recurrence(rs)
        r = {
            "n": len(rs),
            "mean_size": float(np.mean([len(s) for s in rs])),
            "jaccard": metrics.pairwise(rs, metrics.jaccard),
            "f1_pairwise": metrics.pairwise(rs, metrics.f1),
        }
        x = metrics.incidence(rs)[1]
        r["alpha"] = metrics.alpha(x)
        r["ac1"] = metrics.ac1(x)

        sizes = metrics.modes(rs)
        r["n_modes"] = len(sizes)
        r["mode_share"] = sizes[0] / len(rs)

        for tau in metrics.TAUS:
            g = cons(i, tau)
            prec, rec, f1_val = metrics.prf(g, gold)
            r[f"size@{tau}"] = len(g)
            r[f"precision@{tau}"] = prec
            r[f"recall@{tau}"] = rec
            r[f"f1@{tau}"] = f1_val

        r["tau_star"] = tau_star
        r["f1@tau_star"] = metrics.prf(cons(i, tau_star), gold)[2]

        f1s = [metrics.prf(s, gold)[2] for s in rs]
        r["f1_run_mean"] = float(np.mean(f1s))
        r["f1_run_sd"] = float(np.std(f1s))
        f1_cons = r[f"f1@{metrics.TAU0}"]
        r["share_runs_below_consensus"] = float(np.mean([f < f1_cons for f in f1s]))
        r["gain_run_mean"] = f1_cons - r["f1_run_mean"]

        auroc, ap = metrics.discrimination(p, gold)
        r["auroc"] = auroc
        r["ap"] = ap
        auroc_pad, ap_pad = metrics.discrimination(p, gold, pad=True)
        r["auroc_pad"] = auroc_pad
        r["ap_pad"] = ap_pad

        if fidelity is not None:
            g = cons(i, metrics.TAU0)
            pf, rf, ff = metrics.prf_fidelity(g, gold, *fidelity)
            r[f"precision_fidelity@{metrics.TAU0}"] = pf
            r[f"recall_fidelity@{metrics.TAU0}"] = rf
            r[f"f1_fidelity@{metrics.TAU0}"] = ff
            r[f"recall_unstated@{metrics.TAU0}"] = metrics.recall_unstated(
                g, gold, *fidelity
            )
            fid_f1s = [metrics.prf_fidelity(s, gold, *fidelity)[2] for s in rs]
            r["f1_fidelity_run_mean"] = float(np.mean(fid_f1s))
            r["gain_run_mean_fidelity"] = ff - r["f1_fidelity_run_mean"]
            r["auroc_fidelity"] = metrics.discrimination_fidelity(
                p, gold, *fidelity
            )[0]

        r.update(extra(i))
        return r

    idx = list(range(len(runs)))
    p = metrics.recurrence(runs)
    point = compute_stats(idx)

    def _alpha(i):
        return metrics.alpha(metrics.incidence(pick(runs, i))[1])

    def _ac1(i):
        return metrics.ac1(metrics.incidence(pick(runs, i))[1])

    def _jaccard(i):
        return metrics.pairwise(pick(runs, i), metrics.jaccard)

    def _f1_cons(i):
        return metrics.prf(cons(i, metrics.TAU0), gold)[2]

    def _auroc(i):
        return metrics.discrimination(metrics.recurrence(pick(runs, i)), gold)[0]

    def _f1_fid(i):
        return metrics.prf_fidelity(cons(i, metrics.TAU0), gold, *fidelity)[2]

    def _gain(i):
        cons_f1 = metrics.prf(cons(i, metrics.TAU0), gold)[2]
        mean_f1 = np.mean([metrics.prf(s, gold)[2] for s in pick(runs, i)])
        return cons_f1 - mean_f1

    def _gain_fid(i):
        cons_f1 = metrics.prf_fidelity(cons(i, metrics.TAU0), gold, *fidelity)[2]
        mean_f1 = np.mean(
            [metrics.prf_fidelity(s, gold, *fidelity)[2] for s in pick(runs, i)]
        )
        return cons_f1 - mean_f1

    boot_fns = {
        "alpha": _alpha,
        "ac1": _ac1,
        "jaccard": _jaccard,
        f"f1@{metrics.TAU0}": _f1_cons,
        "auroc": _auroc,
        f"f1_fidelity@{metrics.TAU0}": _f1_fid,
        "gain_run_mean": _gain,
        "gain_run_mean_fidelity": _gain_fid,
    }

    rows = [row(m, v) for m, v in point.items()]
    row_by_metric = {rw["metric"]: rw for rw in rows}

    ci_list = list(CI_METRICS) + ["gain_run_mean"]
    if fidelity is not None:
        ci_list.extend([f"f1_fidelity@{metrics.TAU0}", "gain_run_mean_fidelity"])

    for m in ci_list:
        _, lo, hi = metrics.bootstrap(idx, boot_fns[m], f"{key}:{m}", b=b)
        row_by_metric[m]["lo"] = lo
        row_by_metric[m]["hi"] = hi

    return rows, p


def block(rs, gold, gold_loops, names, key, b, fidelity, loop_fidelity):
    lk = [r["_links"] for r in rs]
    lp = [r["_loops"] for r in rs]
    vr = [r["_vars"] for r in rs]

    def cons_links(i, tau):
        return metrics.consensus(metrics.recurrence(pick(lk, i)), tau)

    def cons_loops(i, tau):
        return loops.loops(cons_links(i, tau))

    def cons_vars(i, tau):
        return metrics.consensus(metrics.recurrence(pick(vr, i)), tau)

    tau_star = metrics.density_matched_tau(
        metrics.recurrence(lk),
        np.mean([len(s) for s in lk]),
    )

    def link_extras(i):
        sub = pick(lk, i)
        unsigned_sets = [metrics.unsigned(s) for s in sub]
        return {
            "polarity_flip_rate": metrics.polarity_flip_rate(sub),
            "alpha_unsigned": metrics.alpha(metrics.incidence(unsigned_sets)[1]),
            f"polarity_accuracy@{metrics.TAU0}": metrics.polarity_accuracy(
                cons_links(i, metrics.TAU0), gold
            ),
        }

    link_rows, p_links = score(
        lk, gold, cons_links, tau_star, f"{key}:link", b, link_extras, fidelity
    )
    _, lo, hi = metrics.bootstrap(
        list(range(len(lk))),
        lambda i: metrics.polarity_flip_rate(pick(lk, i)),
        f"{key}:link:polarity_flip_rate",
        b=b,
    )
    for rw in link_rows:
        if rw["metric"] == "polarity_flip_rate":
            rw["lo"] = lo
            rw["hi"] = hi
            break

    metric_rows = [{"level": "link", **rw} for rw in link_rows]

    links_out = []
    for s, t, q in set(p_links) | gold:
        links_out.append({
            "source": names[s],
            "target": names[t],
            "polarity": q,
            "p": p_links.get((s, t, q), 0.0),
            "in_gold": (s, t, q) in gold,
        })

    loop_rows, p_loops = score(
        lp, gold_loops, cons_loops, tau_star, f"{key}:loop", b, fidelity=loop_fidelity
    )
    metric_rows.extend({"level": "loop", **rw} for rw in loop_rows)

    loops_out = []
    for nodes, typ in set(p_loops) | gold_loops:
        loops_out.append({
            "loop": " > ".join(names[n] for n in nodes),
            "type": typ,
            "length": len(nodes),
            "p": p_loops.get((nodes, typ), 0.0),
            "in_gold": (nodes, typ) in gold_loops,
        })

    gold_vars = {x for s, t, _ in gold for x in (s, t)}
    var_rows, _ = score(vr, gold_vars, cons_vars, tau_star, f"{key}:variable", b)
    metric_rows.extend({"level": "variable", **rw} for rw in var_rows)

    return metric_rows, links_out, loops_out


def _block(job):
    _, rs, gold, gold_loops, names, key, b, fidelity, loop_fidelity = job
    return block(rs, gold, gold_loops, names, key, b, fidelity, loop_fidelity)


def analyse(records, embed, out=RESULTS, b=1000):
    out.mkdir(parents=True, exist_ok=True)
    ext = [r for r in records if r["stage"] != "audit"]

    kappa = {}
    tier = {}
    gold = {}
    gold_loops = {}
    fidelity = {}
    loop_fidelity = {}

    for doc in sorted({r["document"] for r in ext}):
        raw = Counter()
        for r in ext:
            if r["document"] == doc and r["variables"] is not None:
                raw.update(r["variables"])
        kappa[doc] = canonicalise.canonicalise(raw, embed)
        tier[doc] = match.gold_tiers(doc, kappa[doc], embed)
        g_full, signed, pairs = match.sets(tier[doc])
        gold[doc] = g_full
        gold_loops[doc] = loops.loops(g_full)
        fidelity[doc] = (signed, pairs)
        loop_fidelity[doc] = (loops.loops(signed), frozenset())
        canonicalise.write(doc, raw, kappa[doc], out)

    gold_links = []
    metric_rows = []
    for d in gold:
        for s, t, q in sorted(gold[d]):
            gold_links.append({
                "document": d,
                "source": s,
                "target": t,
                "polarity": q,
                "tier": tier[d][(s, t, q)],
            })
        gold_row = {
            "model": "gold",
            "document": d,
            "stage": "gold",
            "condition": "gold",
            "variant": "gold",
            "level": "loop",
        }
        gold_row.update(row("share_beyond_cap", loops.share_beyond(gold[d])))
        metric_rows.append(gold_row)

    runs_out = []
    links_out = []
    loops_out = []
    run_links = []

    for r in ext:
        doc = r["document"]
        kmap = kappa[doc]["map"]
        if r["valid"]:
            r["_links"] = canonicalise.map_links(r["links"], kmap)
            r["_vars"] = frozenset(kmap[v][0] for v in r["variables"])
        else:
            r["_links"] = frozenset()
            r["_vars"] = frozenset()
        r["_loops"] = loops.loops(r["_links"])

        g = gold[doc]
        pr, rc, f1_val = metrics.prf(r["_links"], g)
        cause = "valid" if r["valid"] else CAUSE.get(r["finish_reason"], "unparseable")
        params = plan.MODELS[r["model"]]["params"]
        total_tokens = r["prompt_tokens"] + r["completion_tokens"]

        run_row = {k: r[k] for k in RUN_KEYS}
        run_row.update({
            "cause": cause,
            "n_vars": len(r["_vars"]),
            "n_links": len(r["_links"]),
            "n_loops": len(r["_loops"]),
            "loops_truncated": len(r["_loops"]) >= loops.MAX_LOOPS,
            "cost": 2 * params * total_tokens,
            "precision": pr,
            "recall": rc,
            "f1": f1_val,
            "f1_fidelity": metrics.prf_fidelity(r["_links"], g, *fidelity[doc])[2],
            "polarity_accuracy": metrics.polarity_accuracy(r["_links"], g),
            "loop_f1": metrics.prf(r["_loops"], gold_loops[doc])[2],
            "wave_seconds": r["wave_end"] - r["wave_start"],
        })
        runs_out.append(run_row)

        base_keys = {k: r[k] for k in RUN_KEYS[:5]}
        for s, t, q in sorted(r["_links"]):
            item = dict(base_keys)
            item.update({"source": s, "target": t, "polarity": q})
            run_links.append(item)

    groups = {}
    for r in ext:
        stage = "main" if r["stage"] == "extend" else r["stage"]
        group_key = (r["model"], r["document"], stage, r["condition"])
        groups.setdefault(group_key, []).append(r)

    jobs = []
    for (model, doc, stage, cond), recs in sorted(groups.items()):
        recs.sort(key=lambda r: (r["stage"], r["repetition"]))
        variants = (
            ("valid", [r for r in recs if r["valid"]]),
            ("all", recs),
        )
        for variant, rs in variants:
            if len(rs) < 2:
                continue
            tag = {
                "model": model,
                "document": doc,
                "stage": stage,
                "condition": cond,
                "variant": variant,
            }
            slim = [
                {"_links": r["_links"], "_loops": r["_loops"], "_vars": r["_vars"]}
                for r in rs
            ]
            seed_key = f"{ANALYSIS_SEED}:{':'.join(tag.values())}"
            jobs.append((
                tag,
                slim,
                gold[doc],
                gold_loops[doc],
                kappa[doc]["names"],
                seed_key,
                b,
                fidelity[doc],
                loop_fidelity[doc],
            ))

    with ProcessPoolExecutor() as pool:
        for (tag, rs, *_), (m_rows, lk_rows, lp_rows) in zip(jobs, pool.map(_block, jobs)):
            for rw in m_rows:
                metric_rows.append({**tag, **rw})
            for rw in lk_rows:
                links_out.append({**tag, **rw})
            for rw in lp_rows:
                loops_out.append({**tag, **rw})
            print(*tag.values(), len(rs), "runs", flush=True)

    outputs = (
        ("runs", runs_out),
        ("links", links_out),
        ("loops", loops_out),
        ("metrics", metric_rows),
        ("run_links", run_links),
        ("gold_links", gold_links),
    )
    for name, table_rows in outputs:
        pd.DataFrame(table_rows).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    from analysis.load import load

    records, _ = load(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS
    embedder = canonicalise.sentence_embedder(canonicalise.E)
    analyse(records, embedder, out_dir)
