"""Generate LaTeX tabular fragments from results/*.csv."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import RESULTS
from experiment import plan

DOCS = {
    "social_norms": "Social norms",
    "depressive_symptoms": "Depressive symptoms",
    "emergency_department": "Emergency department",
}
MODELS = sorted(
    plan.MODELS,
    key=lambda m: (m.startswith("llama"), plan.MODELS[m]["params"]),
)
NAME = {
    m: f"{'Llama' if m.startswith('llama') else 'Qwen'} {plan.MODELS[m]['params']}B"
    for m in MODELS
}
RULE = {"w": 5, "k": 3, "eta": 0.95}


def num(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{d}f}"


def signed(v, d=2):
    if np.isnan(v):
        return "--"
    if round(v, d):
        return f"${v:+.{d}f}$"
    return f"${0:.{d}f}$"


def ci(v, lo, hi):
    if np.isnan(v):
        return "--"
    return f"{v:.2f}\\,{{\\scriptsize[{lo:.2f}, {hi:.2f}]}}"


def tabular(header, rows, align):
    out = [
        f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    for i, (doc, model, cells) in enumerate(rows):
        if i == 0 or rows[i - 1][0] != doc:
            out.append(
                f"\\multicolumn{{{len(header)}}}{{@{{}}l}}{{\\textit{{{DOCS[doc]}}}}} \\\\"
            )
        out.append(" & ".join([model, *cells]) + " \\\\")
    out.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(out)


def _read_optional(path, index_cols=None):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if index_cols is not None:
        return df.set_index(index_cols)
    return df


class Results:
    def __init__(self, src):
        self.m = pd.read_csv(src / "metrics.csv")
        self.runs = pd.read_csv(src / "runs.csv")
        self.nstar = _read_optional(src / "nstar.csv")
        self.stop = _read_optional(src / "stopping.csv")
        self.contam = _read_optional(src / "contamination_summary.csv")
        self.fp = _read_optional(src / "footprint.csv", "model")
        self.cost = _read_optional(src / "cost.csv")
        self.levels = _read_optional(src / "levels.csv", ["model", "document"])
        self.sized = _read_optional(src / "sized.csv", ["model", "document", "metric"])
        self.pred = _read_optional(src / "nstar_pred.csv", ["model", "document"])
        self.heldout = _read_optional(src / "heldout.csv")
        self.ablation = _read_optional(src / "ablation.csv", ["model", "document", "map"])
        self.behaviour = _read_optional(
            src / "behaviour.csv", ["model", "document", "rho"]
        )
        self.case = _read_optional(src / "behaviour_case.csv")

    def get(self, model, doc, condition, level, metric, variant="valid"):
        mask = (
            (self.m.model == model)
            & (self.m.document == doc)
            & (self.m.condition == condition)
            & (self.m.stage != "control")
            & (self.m.level == level)
            & (self.m.metric == metric)
            & (self.m.variant == variant)
        )
        d = self.m[mask]
        if not len(d):
            return np.nan, np.nan, np.nan
        return tuple(d.iloc[0][["value", "lo", "hi"]])

    def blocks(self, sized=True):
        have = {(r.model, r.document, r.condition) for r in self.m.itertuples()}
        for doc in DOCS:
            for model in MODELS:
                if (model, doc, "sampled") in have:
                    yield doc, model, "sampled", "greedy", NAME[model]
                if sized and (model, doc, "sized") in have:
                    yield doc, model, "sized", "sized_greedy", NAME[model] + "$^\\dagger$"

    def n_star(self, model, doc, level, metric):
        if self.nstar is None:
            return "--"
        mask = (
            (self.nstar.model == model)
            & (self.nstar.document == doc)
            & (self.nstar.level == level)
            & (self.nstar.metric == metric)
        )
        d = self.nstar[mask]
        if not len(d):
            return "--"
        val = int(d.value.iloc[0])
        lo = int(d.lo.iloc[0])
        hi = int(d.hi.iloc[0])
        return f"{val}\\,{{\\scriptsize[{lo}, {hi}]}}"

    def r1a(self):
        header = ["Model", "$N_v$", "$|E|$", "Jaccard", "Floor", "Flip"]
        rows = []
        for doc, model, s, g, label in self.blocks():
            n_val = self.get(model, doc, s, "link", "n")[0]
            mean_sz = self.get(model, doc, s, "link", "mean_size")[0]
            jac = self.get(model, doc, s, "link", "jaccard")
            floor_val = self.get(model, doc, g, "link", "jaccard")[0]
            flip = self.get(model, doc, s, "link", "polarity_flip_rate")
            cells = [
                num(n_val, 0),
                num(mean_sz, 1),
                ci(*jac),
                num(floor_val),
                ci(*flip),
            ]
            rows.append((doc, label, cells))
        return tabular(header, rows, "l" + "r" * 5)

    def r1b(self):
        header = [
            "Model",
            "$|G_C|$",
            "F1 reproduction",
            "F1 fidelity",
            "Greedy",
            "Gain",
            "AUROC",
        ]
        rows = []
        for doc, model, s, g, label in self.blocks():
            sz = self.get(model, doc, s, "link", "size@0.5")[0]
            f1_rep = self.get(model, doc, s, "link", "f1@0.5")
            f1_fid = self.get(model, doc, s, "link", "f1_fidelity@0.5")
            g_rep = self.get(model, doc, g, "link", "f1@0.5")[0]
            g_fid = self.get(model, doc, g, "link", "f1_fidelity@0.5")[0]
            if np.isnan(g_rep):
                greedy = "--"
            else:
                greedy = f"{num(g_rep)}/{num(g_fid)}"
            gain = self.get(model, doc, s, "link", "gain_run_mean")
            auroc = self.get(model, doc, s, "link", "auroc")
            cells = [
                num(sz, 0),
                ci(*f1_rep),
                ci(*f1_fid),
                greedy,
                ci(*gain),
                ci(*auroc),
            ]
            rows.append((doc, label, cells))
        return tabular(header, rows, "l" + "r" * 6)

    def r1c(self):
        header = [
            "Model",
            "$N^\\ast_{\\mathrm{stab}}$",
            "$N^\\ast_{\\mathrm{pred}}$",
            "$N^\\ast_{\\mathrm{val}}$",
        ]
        rows = []
        for doc, model, _, _, label in self.blocks(sized=False):
            if self.pred is not None and (model, doc) in self.pred.index:
                pred = str(int(self.pred.loc[(model, doc)].n_stab_pred))
            else:
                pred = "--"
            cells = [
                self.n_star(model, doc, "link", "n_stab"),
                pred,
                self.n_star(model, doc, "link", "n_val"),
            ]
            rows.append((doc, label, cells))
        return tabular(header, rows, "l" + "r" * 3)

    def r2(self):
        header = [
            "Model",
            "Jaccard",
            "F1 $G_C$",
            "F1 greedy",
            "Recall",
            "Cut",
            "Jaccard",
            "F1 $G_C$",
        ]
        rows = []
        for doc, model, s, g, label in self.blocks():
            run_mask = (
                (self.runs.model == model)
                & (self.runs.document == doc)
                & (self.runs.condition == s)
                & self.runs.valid
            )
            r = self.runs[run_mask]
            if r.loops_truncated.any():
                cut = f"{int(r.loops_truncated.sum())}/{len(r)}"
            else:
                cut = ""
            cells = [
                num(self.get(model, doc, s, "loop", "jaccard")[0]),
                ci(*self.get(model, doc, s, "loop", "f1@0.5")),
                num(self.get(model, doc, g, "loop", "f1@0.5")[0]),
                num(self.get(model, doc, s, "loop", "recall@0.5")[0]),
                cut,
                num(self.get(model, doc, s, "variable", "jaccard")[0]),
                num(self.get(model, doc, s, "variable", "f1@0.5")[0]),
            ]
            rows.append((doc, label, cells))
        return tabular(header, rows, "l" + "r" * 7)

    def _stopping_row(self, model, doc):
        if self.stop is None:
            return pd.DataFrame()
        mask = (
            (self.stop.model == model)
            & (self.stop.document == doc)
            & (self.stop.level == "link")
            & (self.stop.w == RULE["w"])
            & (self.stop.k == RULE["k"])
            & (self.stop.eta == RULE["eta"])
        )
        return self.stop[mask]

    def r3(self):
        header = [
            "Model",
            "$N_{\\mathrm{stop}}$ median [q10, q90]",
            "Censored",
            "F1 loss",
            "Jaccard to $G_C(N_v)$",
        ]
        rows = []
        for doc, model, _, _, label in self.blocks(sized=False):
            d = self._stopping_row(model, doc)
            if len(d):
                row = d.iloc[0]
                q50 = num(row.n_stop_q50, 0)
                q10 = num(row.n_stop_q10, 0)
                q90 = num(row.n_stop_q90, 0)
                cells = [
                    f"{q50}\\,{{\\scriptsize[{q10}, {q90}]}}",
                    num(row.share_censored),
                    num(row.f1_loss_mean),
                    num(row.jaccard_to_full_mean),
                ]
            else:
                cells = ["--"] * 4
            rows.append((doc, label, cells))
        return tabular(header, rows, "l" + "r" * 4)

    def p1(self):
        header = [
            "Model",
            "Links $N^\\ast_{\\mathrm{stab}}$",
            "Decided-link $N_{\\mathrm{stop}}$",
            "Windowed $N_{\\mathrm{stop}}$",
            "Loops $N^\\ast_{\\mathrm{stab}}$",
        ]
        main_mask = (
            self.runs.stage.isin(("main", "extend"))
            & (self.runs.condition == "sampled")
            & self.runs.valid
        )
        nv = self.runs[main_mask].groupby(["model", "document"]).size()

        def ns(model, doc, level):
            mask = (
                (self.nstar.model == model)
                & (self.nstar.document == doc)
                & (self.nstar.level == level)
                & (self.nstar.metric == "n_stab")
            )
            d = self.nstar[mask]
            if not len(d):
                return "--"
            v = int(d.value.iloc[0])
            if v >= nv.get((model, doc), np.inf):
                return f"$\\geq${v}"
            return str(v)

        def stop(model, doc):
            d = self._stopping_row(model, doc)
            if not len(d):
                return "--"
            if d.share_censored.iloc[0] > 0.5:
                return "cens."
            return num(d.n_stop_q50.iloc[0], 0)

        def decided(model, doc):
            if self.heldout is None:
                return "--"
            h = self.heldout
            mask = (
                (h.model == model)
                & (h.document == doc)
                & (h.k_u == 3)
                & (h.conf == 0.95)
            )
            d = h[mask]
            if not len(d):
                return "--"
            if d.share_censored.iloc[0] >= 0.5:
                return "cens."
            return f"{d.n_stop_q50.iloc[0]:.0f}"

        out = [
            "\\begin{tabular}{@{}lrrrr@{}}",
            "\\toprule",
            " & ".join(header) + " \\\\",
            "\\midrule",
        ]
        for m in MODELS:
            cols = [
                NAME[m],
                " / ".join(ns(m, d, "link") for d in DOCS),
                " / ".join(decided(m, d) for d in DOCS),
                " / ".join(stop(m, d) for d in DOCS),
                " / ".join(ns(m, d, "loop") for d in DOCS),
            ]
            out.append(" & ".join(cols) + " \\\\")
        out.extend(["\\bottomrule", "\\end{tabular}", ""])
        return "\n".join(out)

    def e3(self):
        header = [
            "Model",
            "Fidelity precision",
            "Fidelity recall",
            "F1 fidelity run mean",
            "Recall unstated",
            "Loop fidelity recall",
            "Fidelity AUROC",
        ]
        rows = []
        for doc, model, s, _, label in self.blocks():
            cells = [
                num(self.get(model, doc, s, "link", "precision_fidelity@0.5")[0]),
                num(self.get(model, doc, s, "link", "recall_fidelity@0.5")[0]),
                num(self.get(model, doc, s, "link", "f1_fidelity_run_mean")[0]),
                num(self.get(model, doc, s, "link", "recall_unstated@0.5")[0]),
                num(self.get(model, doc, s, "loop", "recall_fidelity@0.5")[0]),
                num(self.get(model, doc, s, "link", "auroc_fidelity")[0]),
            ]
            rows.append((doc, label, cells))
        return tabular(header, rows, "l" + "r" * 6)

    def e4(self):
        header = [
            "Configuration $a$",
            "Configuration $b$",
            "F1 $a$",
            "F1 $b$",
            "Difference $a-b$",
        ]
        rows = []
        if self.cost is not None:
            for doc in DOCS:
                for c in self.cost[self.cost.document == doc].itertuples():
                    left = f"{NAME[c.model_a]} $\\times$ {c.k_a}"
                    right = f"{NAME[c.model_b]} $\\times$ {c.k_b}"
                    cells = [right, num(c.f1_a), num(c.f1_b), ci(c.diff, c.lo, c.hi)]
                    rows.append((doc, left, cells))
        return tabular(header, rows, "llrrr")

    def r4(self):
        cols = ("recall", "precision", "f1", "f1_fidelity", "auroc", "mode_share")
        header = ["", "Recall", "Precision", "F1", "F1 fidelity", "AUROC", "Mode share"]
        out = [
            "\\begin{tabular}{@{}lrrrrrr@{}}",
            "\\toprule",
            " & ".join(header) + " \\\\",
            "\\midrule",
        ]

        def bound(v):
            if round(v, 2) < 0:
                return f"${v:.2f}$"
            return f"{abs(v):.2f}"

        for doc in DOCS:
            for model in MODELS:
                if self.sized is None or (model, doc, "recall") not in self.sized.index:
                    continue
                rs = [self.sized.loc[(model, doc, c)] for c in cols]
                title = f"{NAME[model].replace(' ', '~')}, {DOCS[doc].lower()}"
                out.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
                out.append(" & ".join(["Main", *(num(x["main"]) for x in rs)]) + " \\\\")
                out.append(
                    " & ".join(["Size hint", *(num(x["sized"]) for x in rs)]) + " \\\\"
                )
                out.append(
                    " & ".join(["Difference", *(signed(x["diff"]) for x in rs)]) + " \\\\"
                )
                ci_cells = []
                for x in rs:
                    if np.isnan(x["lo"]):
                        ci_cells.append("")
                    else:
                        ci_cells.append(
                            f"{{\\scriptsize[{bound(x['lo'])}, {bound(x['hi'])}]}}"
                        )
                out.append(" & ".join(["", *ci_cells]) + " \\\\")
        out.extend(["\\bottomrule", "\\end{tabular}", ""])
        return "\n".join(out)

    def e2(self):
        m = self.m[(self.m.level == "link") & (self.m.metric.isin(["jaccard", "n"]))]
        out = [
            "\\begin{tabular}{@{}llccccc@{}}",
            "\\toprule",
            "Model & Stage & TP & $N_{\\mathrm{g}}$ & Social & Depressive & Emergency \\\\",
            "\\midrule",
        ]
        groups = (
            ("Main", "main", "greedy", MODELS),
            ("Size hint", "sized", "sized_greedy", [x for x in MODELS if x in plan.SIZED]),
            (
                "Control",
                "control",
                "greedy",
                [x for x in MODELS if "control" in plan.MODELS[x]["stages"]],
            ),
        )
        for i, (name, stage, cond, models) in enumerate(groups):
            if i:
                out.append("\\midrule")
            for model in models:
                d = m[(m.model == model) & (m.stage == stage) & (m.condition == cond)]
                cells = []
                for doc in DOCS:
                    e = d[d.document == doc]
                    v = e[(e.variant == "valid") & (e.metric == "jaccard")].value
                    if e.empty:
                        cells.append("")
                    elif len(v):
                        cells.append(num(v.iloc[0]))
                    else:
                        cells.append("--")
                n_val = int(d[(d.variant == "all") & (d.metric == "n")].value.max())
                ver = "~2.5~" if model.startswith("qwen") else "~3.1~"
                label = NAME[model].replace(" ", ver)
                row_vals = [label, name, str(plan.MODELS[model]["tp"]), str(n_val), *cells]
                out.append(" & ".join(row_vals) + " \\\\")
        out.extend(["\\bottomrule", "\\end{tabular}", ""])
        return "\n".join(out)

    def r5(self):
        header = [
            "Model",
            "Windowed $N_{\\mathrm{stop}}$",
            "Censored",
            "$N_{\\mathrm{stop}}$",
            "Error (\\%)",
            "Floor (\\%)",
            "Jaccard",
            "Floor",
        ]
        rows = []
        if self.heldout is not None and self.stop is not None:
            h_mask = (self.heldout.k_u == 3) & (self.heldout.conf == 0.95)
            h = self.heldout[h_mask].set_index(["model", "document"])
            for doc, model, _, _, label in self.blocks(sized=False):
                w = self._stopping_row(model, doc)
                r = h.loc[(model, doc)]
                star = "$^\\ast$" if r.share_censored >= 0.5 else ""
                cens = num(r.share_censored) + star
                w_stop = num(w.n_stop_q50.iloc[0], 1) if len(w) else "--"
                cells = [
                    w_stop,
                    cens,
                    num(r.n_stop_q50, 1),
                    num(100 * r.decision_error),
                    num(100 * r.floor_error),
                    num(r.jaccard_to_heldout),
                    num(r.floor_jaccard),
                ]
                rows.append((doc, label, cells))
        return tabular(header, rows, "l" + "r" * 7)

    def d3(self):
        stats_names = ("Jaccard", "F1", "$N^\\ast_{\\mathrm{stab}}$")
        header = ["Model"] + ["Frozen", "$\\Delta$ alias", "$\\Delta$ norm."] * len(
            stats_names
        )
        mcols = " & ".join(f"\\multicolumn{{3}}{{c}}{{{c}}}" for c in stats_names)
        cmids = "".join(
            f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(stats_names))
        )
        groups = f" & {mcols} \\\\ {cmids}"

        rows = []
        if self.ablation is not None:
            for doc, model, _, _, label in self.blocks(sized=False):
                a = {m: self.ablation.loc[(model, doc, m)] for m in ("A0", "A1", "A2")}
                cells = []
                for col, dec in (("jaccard", 2), ("f1", 2), ("n_stab", 0)):
                    cells.append(num(a["A0"][col], dec))
                    cells.append(signed(a["A1"][col] - a["A0"][col], dec))
                    cells.append(signed(a["A2"][col] - a["A0"][col], dec))
                rows.append((doc, label, cells))

        table = tabular(header, rows, "l" + "r" * 9)
        return table.replace("\\toprule\n", "\\toprule\n" + groups + "\n", 1)

    def e6(self):
        header = [
            "Model",
            "F1",
            "Missing",
            "Extra",
            "Sign",
            "Effects",
            "Lost",
            "Reversed",
            "0.5",
            "0.7",
            "0.9",
            "Settles",
        ]
        groups = (
            " & " * 8 + "\\multicolumn{3}{c}{Factor at $\\rho$} & \\\\ \\cmidrule(lr){9-11}"
        )
        rows = []
        if self.behaviour is not None:
            for doc, model, _, _, label in self.blocks(sized=False):
                b = {rho: self.behaviour.loc[(model, doc, rho)] for rho in (0.5, 0.7, 0.9)}
                main = b[0.9]
                counts = [
                    str(int(main[c])) for c in ("n_missing", "n_extra", "n_sign", "n_effects")
                ]
                factors = [num(b[rho].factor) for rho in b]
                cells = [
                    num(main.f1),
                    *counts,
                    num(main.lost),
                    num(main.reversed),
                    *factors,
                    num(main.settles),
                ]
                rows.append((doc, label, cells))

        table = tabular(header, rows, "l" + "r" * 11)
        return table.replace("\\toprule\n", "\\toprule\n" + groups + "\n", 1)

    def e7(self):
        header = [
            "Diagram",
            "$p_\\ell$",
            "R",
            "B",
            "Reversed",
            "Factor",
            "Reversed",
            "Factor",
        ]
        out = [
            "\\begin{tabular}{@{}p{0.30\\textwidth}rrrrrrr@{}}",
            "\\toprule",
            (
                " & & \\multicolumn{2}{c}{Loops} & "
                "\\multicolumn{2}{c}{All effects} & "
                "\\multicolumn{2}{c}{Effects on the outcome} \\\\ "
                "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}"
            ),
            " & ".join(header) + " \\\\",
            "\\midrule",
        ]
        iter_rows = self.case.itertuples() if self.case is not None else ()
        for r in iter_rows:
            if r.variant in ("reference", "consensus"):
                name = r.variant.capitalize()
                p_cell = ""
            else:
                link = f"{r.source} $\\to$ {r.target} (${r.polarity}$)".replace("bmi", "BMI")
                verb = "without" if r.variant == "missing" else "with"
                name = f"\\raggedright\\hangindent=1em {verb} {link}"
                p_cell = "" if r.variant == "missing" else ci(r.p, r.lo, r.hi)

            if r.variant == "reference":
                cells = [""] * 4
            else:
                cells = [
                    num(r.reversed),
                    num(r.factor),
                    num(r.reversed_outcome),
                    num(r.factor_outcome),
                ]
            out.append(" & ".join([name, p_cell, str(r.n_r), str(r.n_b), *cells]) + " \\\\")
        out.extend(["\\bottomrule", "\\end{tabular}", ""])
        return "\n".join(out)

    def e5(self):
        header = ["Model", "Variable $-$ link", "Link $-$ loop"]
        rows = []
        if self.levels is not None:
            for doc, model, _, _, label in self.blocks(sized=False):
                if (model, doc) in self.levels.index:
                    r = self.levels.loc[(model, doc)]
                    v_l = ci(
                        r.variable_minus_link,
                        r.variable_minus_link_lo,
                        r.variable_minus_link_hi,
                    )
                    l_lp = ci(r.link_minus_loop, r.link_minus_loop_lo, r.link_minus_loop_hi)
                    rows.append((doc, label, [v_l, l_lp]))
        return tabular(header, rows, "lrr")

    def b1(self):
        model = next(m for m in MODELS if "pilot" in plan.MODELS[m]["stages"])
        main_temp = plan.MODELS[model]["pins"]["temperature"]
        conds = [
            ("greedy", "0"),
            ("T0.2", "0.2"),
            ("T0.5", "0.5"),
            ("sampled", f"{main_temp} (main)"),
            ("T0.8", "0.8"),
        ]
        doc_headers = [f"\\multicolumn{{2}}{{c}}{{{DOCS[d]}}}" for d in DOCS]
        out = [
            "\\begin{tabular}{@{}l" + "rr" * len(DOCS) + "@{}}",
            "\\toprule",
            " & ".join(["$T$", *doc_headers]) + " \\\\",
            " & ".join(["", *(["Jaccard & F1 $G_C$"] * len(DOCS))]) + " \\\\",
            "\\midrule",
        ]
        for cond, t_label in conds:
            cells = []
            for d in DOCS:
                for k in ("jaccard", "f1@0.5"):
                    cells.append(num(self.get(model, d, cond, "link", k)[0]))
            out.append(" & ".join([t_label, *cells]) + " \\\\")
        out.extend(["\\bottomrule", "\\end{tabular}", ""])
        return "\n".join(out)

    def c1(self):
        if self.contam is None:
            return ""
        rows = []
        for doc in DOCS:
            for model in MODELS:
                d = self.contam[(self.contam.model == model) & (self.contam.document == doc)]
                if len(d):
                    r = d.iloc[0]
                    cells = [
                        num(r.rouge_guided),
                        num(r.rouge_general),
                        ci(r["diff"], r.lo, r.hi),
                        f"{r.near_exact_guided}/{r.near_exact_general}",
                    ]
                    rows.append((doc, NAME[model], cells))
        return tabular(["Model", "Guided", "General", "Difference", "Near-exact"], rows, "l" + "r" * 4)

    def compute(self):
        if self.fp is None:
            return ""
        out = [
            "\\begin{tabular}{@{}lrrrrrrrr@{}}",
            "\\toprule",
            "Model & GPUs & Jobs & Waves & Requests & Load (h) & Generation (h) & GPU-hours & SBU \\\\",
            "\\midrule",
        ]

        def fmt_row(name, r, gpus):
            line = (
                f"{name} & {gpus} & {int(r.steps)} & {int(r.waves)} & "
                f"{int(r.requests):,} & {num(r.load_hours)} & "
                f"{num(r.wave_hours)} & {num(r.gpu_hours)} & {r.sbu:,.0f} \\\\"
            )
            return line.replace(",", "{,}")

        for m in MODELS:
            if m in self.fp.index:
                r = self.fp.loc[m]
                out.append(fmt_row(NAME[m], r, int(r.tp)))
        out.append("\\midrule")
        out.append(fmt_row("Total", self.fp.sum(numeric_only=True), ""))
        out.extend(["\\bottomrule", "\\end{tabular}", ""])
        return "\n".join(out)


def write(src=RESULTS, out=RESULTS.parent / "report" / "Tables"):
    out.mkdir(parents=True, exist_ok=True)
    r = Results(src)
    table_names = (
        "r1a", "r1b", "r1c", "r2", "r3", "r4", "p1",
        "e2", "e3", "e4", "e5", "e6", "e7",
        "r5", "d3", "b1", "c1", "compute",
    )
    for name in table_names:
        (out / f"{name}.tex").write_text(getattr(r, name)())
    return r


if __name__ == "__main__":
    write(*(Path(a) for a in sys.argv[1:]))
