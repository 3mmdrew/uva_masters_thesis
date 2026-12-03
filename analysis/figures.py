"""Generate report figures from results/*.csv and data/gold."""

import itertools
import json
import re
import sys
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch

from analysis import metrics, tables
from analysis.tables import DOCS, MODELS, NAME

matplotlib.use("Agg")
plt.rcParams.update({
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#8a8985",
    "axes.linewidth": 0.6,
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
    "grid.color": "#e6e5e1",
    "grid.linewidth": 0.5,
})

W = 6.0
COLOR = {
    "qwen7b": "#86b6ef",
    "qwen14b": "#3987e5",
    "qwen32b": "#1c5cab",
    "qwen72b": "#0d366b",
    "llama8b": "#f4a07a",
    "llama70b": "#b8431a",
}
MARKER = dict.fromkeys(COLOR, "o")
INK = "#0b0b0b"
GREY = "#8a8985"
MUTED = "#c3c2b7"
GOLD = "#1c5cab"
NOTGOLD = "#d95926"
MINUS = "#b0125b"
TAU = 0.5
NEVER = "#e6e5e1"

DISPLAY = {
    "proinflammatory processe": "proinflammatory processes",
    "anti-inflammatory processe": "anti-inflammatory processes",
    "depressive symptom": "depressive symptoms",
    "daily hassle": "daily hassles",
    "24 7 care mentality": "24/7-care mentality",
    "feelings of fear shame": "feelings of fear and shame",
    "language cultural barrier": "language and cultural barriers",
    "older persons ed visit": "older persons' ED visit",
    "availability of alternatives for the ed": "availability of alternatives for the ED",
    "norm": "norm BMI",
    "sociocultural ideal bmi": "socio-cultural ideal BMI",
}


def display(label):
    return re.sub(r"\bbmi\b", "BMI", DISPLAY.get(label, label))


def plain(label):
    return re.sub(r"\s*\([^)]*\)", "", label)


class Data(tables.Results):
    def __init__(self, src, gold_dir):
        super().__init__(src)
        self.links = pd.read_csv(src / "links.csv")
        conv_path = src / "convergence.csv"
        self.conv = pd.read_csv(conv_path) if conv_path.exists() else None
        sized_path = src / "sized.csv"
        self.sized_df = pd.read_csv(sized_path) if sized_path.exists() else None
        self.gold_json = {
            d: json.loads((gold_dir / f"{d}.json").read_text()) for d in DOCS
        }
        present = set(self.m.model)
        self.models = [m for m in MODELS if m in present]

    def spectrum(self, model, doc, cond):
        mask = (
            (self.links.model == model)
            & (self.links.document == doc)
            & (self.links.condition == cond)
            & (self.links.variant == "valid")
        )
        return self.links[mask].sort_values(["p", "in_gold"], ascending=False)

    def consensus(self, model, doc, cond):
        d = self.spectrum(model, doc, cond)
        return d[d.p >= TAU], d[d.in_gold & (d.p < TAU)]

    def runs_of(self, model, doc, cond):
        r = self.runs
        mask = (
            (r.model == model)
            & (r.document == doc)
            & (r.condition == cond)
            & r.valid
            & (r.stage != "control")
        )
        return r[mask]


def legend(fig, data, extra=(), ncol=None):
    handles = []
    for m in data.models:
        handles.append(
            plt.Line2D(
                [], [], marker=MARKER[m], color=COLOR[m],
                linestyle="", markersize=5, label=NAME[m],
            )
        )
    handles.extend(extra)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncol=ncol or len(handles),
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.0,
    )


FILLED = plt.Line2D([], [], marker="o", color=INK, linestyle="", markersize=5, label="consensus")
HOLLOW = plt.Line2D(
    [], [], marker="o", markerfacecolor="none", markeredgecolor=INK,
    linestyle="", markersize=5, label="greedy",
)
MEMBER = [
    plt.Rectangle((0, 0), 1, 1, color=GOLD, label="in the reference"),
    plt.Rectangle((0, 0), 1, 1, color=NOTGOLD, label="not in the reference"),
]


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def spectrum_panel(ax, d, title):
    x = np.arange(len(d))
    col = np.where(d.in_gold, GOLD, NOTGOLD)
    ax.bar(x, d.p, width=1.0, color=col, linewidth=0)
    zero = d.p == 0
    ax.plot(
        x[zero],
        np.full(zero.sum(), 0.015),
        "|",
        color=GOLD,
        markersize=3,
        markeredgewidth=0.5,
    )
    ax.axhline(TAU, color=GREY, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-0.5, max(len(d), 1) - 0.5)
    ax.set_xticks([])
    n_cons = int((d.p >= TAU).sum())
    n_gold = int(d.in_gold.sum())
    ax.set_title(f"{title}: {n_cons}/{n_gold}", loc="left", pad=2, fontsize=6.5)


def spectra(data, cells, ncols, out, name):
    fig, axes = plt.subplots(
        len(cells), ncols, figsize=(W, 1.25 * len(cells) + 0.3), squeeze=False
    )
    for r, row in enumerate(cells):
        for c in range(ncols):
            ax = axes[r, c]
            if c >= len(row):
                ax.axis("off")
                continue
            model, doc, cond, title = row[c]
            spectrum_panel(ax, data.spectrum(model, doc, cond), title)
            if c:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(DOCS[doc] + "\n$p_\\ell$")
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    fig.legend(
        handles=MEMBER, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2, frameon=False
    )
    save(fig, out, name)


def fig1(data, out):
    cells = [[(m, d, "sampled", NAME[m]) for m in data.models] for d in DOCS]
    spectra(data, cells, len(data.models), out, "fig1_spectrum")


def fig_composition(data, out):
    fig, axes = plt.subplots(1, len(DOCS), figsize=(W, 2.3), sharey=True)
    parts = (
        (lambda s: s.in_gold & (s.p >= TAU), GOLD),
        (lambda s: s.in_gold & (s.p > 0) & (s.p < TAU), shade(GOLD, TAU)),
        (lambda s: s.in_gold & (s.p == 0), NEVER),
    )
    ys = range(len(data.models) - 1, -1, -1)
    for ax, doc in zip(axes, DOCS):
        for y, m in zip(ys, data.models):
            s = data.spectrum(m, doc, "sampled")
            left = 0.0
            gold_count = s.in_gold.sum()
            for sel, colour in parts:
                w = sel(s).sum() / gold_count
                ax.barh(y, w, left=left, height=0.72, color=colour, linewidth=0)
                left += w
            out_ref = ~s.in_gold
            n_above = int((out_ref & (s.p >= TAU)).sum())
            n_below = int((out_ref & (s.p > 0) & (s.p < TAU)).sum())
            ax.text(1.15, y, n_above, ha="center", va="center", fontsize=6.5, color=NOTGOLD)
            ax.text(1.43, y, f"{n_below:,}", ha="center", va="center", fontsize=6.5, color=INK)

        top = len(data.models) - 0.45
        ax.text(1.15, top, "$\\geq\\tau_0$", ha="center", va="bottom", fontsize=6, color=NOTGOLD)
        ax.text(1.43, top, "$<\\tau_0$", ha="center", va="bottom", fontsize=6, color=INK)
        ax.text(1.29, top + 0.62, "not in reference", ha="center", va="bottom", fontsize=6, color=INK)
        ax.set_xlim(0, 1.58)
        ax.set_ylim(-0.6, len(data.models) + 0.75)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(DOCS[doc], loc="left")
        ax.set_xlabel("share of reference links", x=1 / 1.58 / 2)

    axes[0].set_yticks(list(ys))
    axes[0].set_yticklabels([NAME[m] for m in data.models])
    fig.tight_layout(w_pad=0.8)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GOLD, label="reference link in the consensus"),
        plt.Rectangle((0, 0), 1, 1, color=shade(GOLD, TAU), label="produced, below $\\tau_0$"),
        plt.Rectangle((0, 0), 1, 1, color=NEVER, label="never produced"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncol=3,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    save(fig, out, "fig1_composition")


def fig_rq5_spectrum(data, out):
    if data.sized_df is None:
        return
    cells = []
    for (model, doc), _ in data.sized_df.groupby(["model", "document"], sort=False):
        cells.append([
            (model, doc, "sampled", f"{NAME[model]}, main"),
            (model, doc, "sized", f"{NAME[model]}, size hint"),
        ])
    if cells:
        spectra(data, cells, 2, out, "fig_rq5_spectrum")


def yerr(ax, x, v, colour):
    y, lo, hi = v
    if not np.isnan(lo):
        ax.errorbar(
            x,
            y,
            yerr=[[max(y - lo, 0)], [max(hi - y, 0)]],
            fmt="none",
            ecolor=colour,
            elinewidth=0.7,
            capsize=0,
            zorder=1,
        )


LEVELS2 = [
    ("variable", "jaccard", "Variable Jaccard"),
    ("link", "jaccard", "Link Jaccard"),
    ("link", "polarity_flip_rate", "Polarity-flip rate"),
    ("loop", "jaccard", "Loop Jaccard"),
]


def fig2(data, out):
    fig, axes = plt.subplots(
        len(LEVELS2),
        len(DOCS),
        figsize=(W, 1.35 * len(LEVELS2) + 0.4),
        sharex=True,
        sharey="row",
    )
    families = (("qwen", "-", GREY), ("llama", (0, (1, 1.5)), GREY))
    for i, (level, metric, label) in enumerate(LEVELS2):
        for j, doc in enumerate(DOCS):
            ax = axes[i, j]
            for fam, style, colour in families:
                ms = [m for m in data.models if m.startswith(fam)]
                xs = [tables.plan.MODELS[m]["params"] for m in ms]
                yv = [data.get(m, doc, "sampled", level, metric) for m in ms]
                ax.plot(xs, [v[0] for v in yv], linestyle=style, color=colour, linewidth=0.8, zorder=1)
                for m, x, v in zip(ms, xs, yv):
                    yerr(ax, x, v, COLOR[m])
                    ax.plot(
                        x,
                        v[0],
                        MARKER[m],
                        color=COLOR[m],
                        markersize=5,
                        markeredgecolor="white",
                        markeredgewidth=0.5,
                        zorder=3,
                    )
            ax.set_xscale("log")
            ax.set_xticks([7, 14, 32, 72])
            ax.set_xticklabels(["7", "14", "32", "72"])
            ax.minorticks_off()
            ax.set_ylim(-0.02, 0.52 if metric == "polarity_flip_rate" else 1.02)
            ax.grid(axis="y")
            if i == 0:
                ax.set_title(DOCS[doc], loc="left")
            if j == 0:
                ax.set_ylabel(label)
            if i == len(LEVELS2) - 1:
                ax.set_xlabel("parameters (B)")
    fig.tight_layout(h_pad=0.5, w_pad=0.6)
    legend(fig, data, ncol=6)
    save(fig, out, "fig2_stability_scale")


SERIES3 = (
    ("jaccard", "link-set Jaccard between runs (stability)", "s", INK, "white"),
    ("f1@0.5", "consensus F1, reproduction", "o", INK, INK),
    ("f1_fidelity@0.5", "consensus F1, fidelity", "o", INK, "white"),
)


def _series_linestyle(idx):
    if idx == 0:
        return "-"
    if idx == 1:
        return (0, (3, 1.5))
    return (0, (1, 1.2))


def fig3(data, out):
    fig, axes = plt.subplots(1, len(DOCS), figsize=(W, 2.35), sharey=True)
    fams = [[m for m in data.models if m.startswith(f)] for f in ("qwen", "llama")]
    xpos = {}
    offset = 0
    for k, ms in enumerate(fams):
        for i, m in enumerate(ms):
            xpos[m] = offset + i + 0.6 * k
        offset += len(ms)

    for ax, doc in zip(axes, DOCS):
        for s_idx, (metric, _, marker, edge, face) in enumerate(SERIES3):
            dx = (s_idx - 1) * 0.2
            ls = _series_linestyle(s_idx)
            for ms in fams:
                pts = []
                for m in ms:
                    y, lo, hi = data.get(m, doc, "sampled", "link", metric)
                    if not np.isnan(y):
                        pts.append((xpos[m] + dx, y, lo, hi))
                ax.plot(
                    [t[0] for t in pts],
                    [t[1] for t in pts],
                    color=GREY,
                    linewidth=0.7,
                    zorder=1,
                    linestyle=ls,
                )
                for x, y, lo, hi in pts:
                    yerr(ax, x, (y, lo, hi), INK)
                    ax.plot(
                        x,
                        y,
                        marker,
                        markerfacecolor=face,
                        markeredgecolor=edge,
                        markersize=4.5,
                        markeredgewidth=0.8,
                        zorder=3,
                    )
        ax.set_xticks([xpos[m] for m in data.models])
        ax.set_xticklabels([short(m) for m in data.models], fontsize=6.5)
        ax.set_xlim(-0.5, max(xpos.values()) + 0.5)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(axis="y")
        ax.set_title(DOCS[doc], loc="left")

    axes[0].set_ylabel("Jaccard or F1")
    fig.tight_layout(w_pad=0.6)
    handles = []
    for i, (_, lab, mk, ec, fc) in enumerate(SERIES3):
        handles.append(
            plt.Line2D(
                [], [], marker=mk, markerfacecolor=fc, markeredgecolor=ec,
                color=GREY, markersize=5, linestyle=_series_linestyle(i), label=lab,
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncol=3,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.4,
    )
    save(fig, out, "fig3_stability_validity")


def short(model):
    return NAME[model].replace("Qwen ", "").replace("Llama ", "L")


def fig4(data, out):
    fig, axes = plt.subplots(1, len(DOCS), figsize=(W, 1.9 + 0.5), sharey=True)
    g = np.random.default_rng(0)
    blocks = list(data.blocks())
    for j, doc in enumerate(DOCS):
        ax = axes[j]
        cells = [b for b in blocks if b[0] == doc]
        for x, (_, model, s_cond, g_cond, _) in enumerate(cells):
            r = data.runs_of(model, doc, s_cond)
            jitter = g.uniform(-0.28, 0.28, len(r))
            ax.plot(x + jitter, r.f1, ".", color=MUTED, markersize=2.2, zorder=1)
            s_val = data.get(model, doc, s_cond, "link", "f1@0.5")
            g_val = data.get(model, doc, g_cond, "link", "f1@0.5")
            yerr(ax, x, s_val, INK)
            yerr(ax, x + 0.18, g_val, COLOR[model])
            ax.plot(
                x, s_val[0], "o", color=COLOR[model], markersize=5.5,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3,
            )
            if not np.isnan(g_val[0]):
                ax.plot(
                    x + 0.18, g_val[0], "o", markerfacecolor="none",
                    markeredgecolor=COLOR[model], markersize=5.5, zorder=2,
                )
        ax.set_xticks(range(len(cells)))
        xlabels = [
            lab.replace("Qwen ", "").replace("Llama ", "L").replace("$^\\dagger$", "\u2020")
            for *_, lab in cells
        ]
        ax.set_xticklabels(xlabels, fontsize=6, rotation=90)
        ax.set_xlim(-0.6, len(cells) - 0.4)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y")
        ax.set_title(DOCS[doc], loc="left")
        if j == 0:
            ax.set_ylabel("link F1")

    fig.tight_layout(h_pad=0.6, w_pad=0.5)
    one_run = plt.Line2D([], [], marker=".", color=MUTED, linestyle="", markersize=4, label="one run")
    fig.legend(
        handles=[FILLED, HOLLOW, one_run],
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncol=3,
        frameon=False,
    )
    save(fig, out, "fig4_run_f1")


ROWS5 = [
    ("link", "jaccard_to_full", "link Jaccard to $G_C(N_v)$"),
    ("link", "f1", "link F1"),
]
LOOPS5 = [
    ("loop", "jaccard_to_full", "loop Jaccard to $L(G_C(N_v))$"),
    ("loop", "f1", "loop F1"),
]


def fig5(data, out, rows=ROWS5, name="fig5_convergence"):
    fig, axes = plt.subplots(
        len(rows), len(DOCS), figsize=(W, 1.35 * len(rows) + 0.4), sharex=True, sharey="row"
    )
    for i, (level, col, label) in enumerate(rows):
        for j, doc in enumerate(DOCS):
            ax = axes[i, j]
            for m in data.models:
                c_mask = (
                    (data.conv.model == m)
                    & (data.conv.document == doc)
                    & (data.conv.level == level)
                )
                c = data.conv[c_mask]
                if c.empty:
                    continue
                if f"{col}_lo" in c:
                    ax.fill_between(
                        c.N, c[f"{col}_lo"], c[f"{col}_hi"],
                        color=COLOR[m], alpha=0.12, linewidth=0, zorder=0,
                    )
                ax.plot(c.N, c[col], "-", color=COLOR[m], linewidth=1.2)

                metric = "n_stab" if col == "jaccard_to_full" else "n_val"
                n_mask = (
                    (data.nstar.model == m)
                    & (data.nstar.document == doc)
                    & (data.nstar.level == level)
                    & (data.nstar.metric == metric)
                )
                n = data.nstar[n_mask]
                if len(n):
                    nv = c.N.max()
                    v = n.value.iloc[0]
                    lo = n.lo.iloc[0]
                    hi = n.hi.iloc[0]
                    reached = v < nv
                    y = c[c.N == v][col].iloc[0]
                    ax.errorbar(
                        v,
                        y,
                        xerr=[[max(v - lo, 0)], [max(hi - v, 0)]],
                        fmt="none",
                        ecolor=COLOR[m],
                        elinewidth=3,
                        alpha=0.35,
                        capsize=0,
                        zorder=2,
                    )
                    ax.plot(
                        v,
                        y,
                        MARKER[m],
                        color=COLOR[m] if reached else "none",
                        markeredgecolor=COLOR[m],
                        markersize=5,
                        zorder=3,
                    )

                if level == "link" and col == "jaccard_to_full" and data.stop is not None:
                    s_mask = (
                        (data.stop.model == m)
                        & (data.stop.document == doc)
                        & (data.stop.level == "link")
                        & (data.stop.w == tables.RULE["w"])
                        & (data.stop.k == tables.RULE["k"])
                        & (data.stop.eta == tables.RULE["eta"])
                    )
                    s = data.stop[s_mask]
                    if len(s) and not np.isnan(s.n_stop_q50.iloc[0]) and s.share_censored.iloc[0] <= 0.5:
                        ax.plot(
                            s.n_stop_q50.iloc[0],
                            1.0,
                            "|",
                            color=COLOR[m],
                            markersize=5,
                            markeredgewidth=1.2,
                            clip_on=False,
                        )

            ax.set_xscale("log")
            ax.set_xticks([1, 3, 10, 30, 100, 300])
            ax.set_xticklabels(["1", "3", "10", "30", "100", "300"])
            ax.minorticks_off()
            ax.set_ylim(-0.02, 1.05)
            ax.grid(axis="y")
            if i == 0:
                ax.set_title(DOCS[doc], loc="left")
            if j == 0:
                ax.set_ylabel(label)
            if i == len(rows) - 1:
                ax.set_xlabel("samples $N'$")

    fig.tight_layout(h_pad=0.5, w_pad=0.6)
    extra = [
        plt.Line2D([], [], marker="o", color=INK, linestyle="", markersize=5, label="$N^\\ast$ (open: not reached)")
    ]
    if rows[0][0] == "link":
        extra.append(
            plt.Line2D([], [], marker="|", color=INK, linestyle="", markersize=6, label="median $N_{\\mathrm{stop}}$")
        )
    legend(fig, data, extra, ncol=4)
    save(fig, out, name)


def app_convergence_loops(data, out):
    fig5(data, out, LOOPS5, "app_convergence_loops")


def fig6(data, out):
    rows = [("f1", "consensus link F1")]
    fig, axes = plt.subplots(
        len(rows),
        len(DOCS),
        figsize=(W, 1.6 * len(rows) + 0.4),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for i, (col, label) in enumerate(rows):
        for j, doc in enumerate(DOCS):
            ax = axes[i, j]
            for m in data.models:
                c_mask = (
                    (data.conv.model == m)
                    & (data.conv.document == doc)
                    & (data.conv.level == "link")
                )
                c = data.conv[c_mask]
                if c.empty:
                    continue
                if f"{col}_lo" in c:
                    ax.fill_between(
                        c.cost, c[f"{col}_lo"], c[f"{col}_hi"],
                        color=COLOR[m], alpha=0.12, linewidth=0, zorder=0,
                    )
                ax.plot(c.cost, c[col], "-", color=COLOR[m], linewidth=1.2)
                sel = c[c.N.isin([1, 10, 100])]
                ax.plot(
                    sel.cost, sel[col], MARKER[m], color=COLOR[m],
                    markersize=3.5, markeredgecolor="white", markeredgewidth=0.4, linestyle="",
                )
                ax.plot(
                    c.cost.iloc[0], c[col].iloc[0], MARKER[m], color=COLOR[m],
                    markersize=4, markeredgecolor="white", markeredgewidth=0.4,
                )
                if col == "f1":
                    gv = data.get(m, doc, "greedy", "link", "f1@0.5")[0]
                    if not np.isnan(gv):
                        ax.plot(
                            c.cost.iloc[0], gv, MARKER[m],
                            markerfacecolor="none", markeredgecolor=COLOR[m], markersize=5,
                        )
            ax.set_xscale("log")
            ax.set_ylim(-0.02, 1.05)
            ax.grid(axis="y")
            if i == 0:
                ax.set_title(DOCS[doc], loc="left")
            if j == 0:
                ax.set_ylabel(label)
            if i == len(rows) - 1:
                ax.set_xlabel("cost, $2P_m$-weighted tokens")
    fig.tight_layout(h_pad=0.5, w_pad=0.6)
    legend(fig, data, [HOLLOW], ncol=4)
    save(fig, out, "fig6_cost")


def shade(hex_colour, p):
    c = np.array(to_rgb(hex_colour))
    t = (p - TAU) / (1 - TAU)
    weight = 0.45 + 0.55 * t
    return tuple(c * weight + (1 - weight))


def spread(pos, half, w, h, gap=3, rounds=400):
    pos = {v: np.array(p, dtype=float) for v, p in pos.items()}
    for _ in range(rounds):
        moved = False
        for a, b in itertools.combinations(pos, 2):
            d = pos[b] - pos[a]
            ox = half[a][0] + half[b][0] + gap - abs(d[0])
            oy = half[a][1] + half[b][1] + gap - abs(d[1])
            if ox > 0 and oy > 0:
                moved = True
                rel_x = ox / (half[a][0] + half[b][0])
                rel_y = oy / (half[a][1] + half[b][1])
                k = 0 if rel_x < rel_y else 1
                s = np.sign(d[k]) or 1
                shift = (ox, oy)[k] / 2
                pos[a][k] -= s * shift
                pos[b][k] += s * shift
        for v in pos:
            pos[v][0] = min(max(pos[v][0], half[v][0] + 2), w - half[v][0] - 2)
            pos[v][1] = min(max(pos[v][1], half[v][1] + 2), h - half[v][1] - 2)
        if not moved:
            break
    return pos


def cld(ax, links, missing=(), lw=None, by_sign=False):
    g = nx.DiGraph()
    g.add_edges_from((s, t) for s, t, *_ in links)
    g.add_edges_from((s, t) for s, t, _ in missing)

    w, h = ax.figure.get_size_inches() * 72
    ax.set_position([0, 0, 1, 1])

    label = {v: textwrap.fill(display(v), 16, break_long_words=False) for v in g}
    half = {}
    for v in g:
        lines = label[v].split("\n")
        hw = 1.54 * max(len(line) for line in lines) + 3.0
        hh = 3.41 * len(lines) + 2.6
        half[v] = (hw, hh)

    mx = max(q[0] for q in half.values()) + 6
    my = max(q[1] for q in half.values()) + 6

    def place(graph):
        if len(g) > 1:
            raw = nx.kamada_kawai_layout(graph)
        else:
            raw = {v: (0.0, 0.0) for v in g}
        xs = np.array([q[0] for q in raw.values()])
        ys = np.array([q[1] for q in raw.values()])
        x_span = max(np.ptp(xs), 1e-9)
        y_span = max(np.ptp(ys), 1e-9)
        scaled = {}
        for v, (x, y) in raw.items():
            px = mx + (x - xs.min()) * (w - 2 * mx) / x_span
            py = my + (y - ys.min()) * (h - 2 * my) / y_span
            scaled[v] = (px, py)
        return spread(scaled, half, w, h)

    def hidden(pos):
        def hits(a, b, v):
            x0, y0 = pos[a]
            x1, y1 = pos[b]
            cx, cy = pos[v]
            hw, hh = half[v]
            ts = np.linspace(0.0, 1.0, 41)
            in_x = abs(x0 + ts * (x1 - x0) - cx) < hw
            in_y = abs(y0 + ts * (y1 - y0) - cy) < hh
            return bool(np.any(in_x & in_y))

        total = 0
        for a, b in g.edges:
            for v in g:
                if v not in (a, b) and hits(a, b, v):
                    total += 1
        return total

    pos = min((place(g), place(g.to_undirected())), key=hidden)
    both = {(s, t) for s, t in g.edges if g.has_edge(t, s)}

    def clear(v, ang):
        hw, hh = half[v]
        return min(hw / max(abs(np.cos(ang)), 1e-9), hh / max(abs(np.sin(ang)), 1e-9)) + 1.0

    taken = [np.array(q) for q in pos.values()]
    all_edges = [(s, t, q, None, None) for s, t, q in missing] + list(links)
    for s, t, q, p, gold in all_edges:
        if p is None:
            colour = GREY
            width = 0.6
        else:
            if by_sign:
                base = GOLD if q == "+" else MINUS
            else:
                base = GOLD if gold else NOTGOLD
            colour = shade(base, p)
            width = lw or 0.6 + 1.6 * (p - TAU) / (1 - TAU)

        rad = 0.22 if (s, t) in both else 0.10
        x0, y0 = pos[s]
        x1, y1 = pos[t]
        dx = x1 - x0
        dy = y1 - y0
        cx = (x0 + x1) / 2 + rad * dy
        cy = (y0 + y1) / 2 - rad * dx
        out_ang = np.arctan2(cy - y0, cx - x0)
        in_ang = np.arctan2(cy - y1, cx - x1)

        arrow = FancyArrowPatch(
            pos[s],
            pos[t],
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>",
            mutation_scale=7,
            linewidth=width,
            color=colour,
            linestyle=(0, (3, 2)) if p is None else "-",
            shrinkA=clear(s, out_ang),
            shrinkB=clear(t, in_ang),
            zorder=1,
        )
        ax.add_patch(arrow)

        spots = []
        for u in (0.62, 0.70, 0.54, 0.46, 0.78):
            bx = (1 - u) ** 2 * x0 + 2 * (1 - u) * u * cx + u ** 2 * x1
            by = (1 - u) ** 2 * y0 + 2 * (1 - u) * u * cy + u ** 2 * y1
            spots.append(np.array([bx, by]))

        spot = max(spots, key=lambda c: min(min(np.hypot(*(c - o)) for o in taken), 9.0))
        taken.append(spot)
        sign_text = "\u2212" if q == "-" else q
        ax.text(
            spot[0],
            spot[1],
            sign_text,
            fontsize=6,
            ha="center",
            va="center",
            color=colour,
            zorder=3,
            bbox={"boxstyle": "circle,pad=0.05", "facecolor": "white", "edgecolor": "none"},
        )

    for v, (x, y) in pos.items():
        ax.text(
            x,
            y,
            label[v],
            fontsize=5.5,
            ha="center",
            va="center",
            zorder=4,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": MUTED,
                "linewidth": 0.5,
            },
        )
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")


def gold_links(data, doc):
    return [
        (plain(l["source"]), plain(l["target"]), l["polarity"], 1.0, True)
        for l in data.gold_json[doc]["links"]
    ]


def consensus_links(data, model, doc, cond):
    hit, miss = data.consensus(model, doc, cond)
    present = [(r.source, r.target, r.polarity, r.p, bool(r.in_gold)) for r in hit.itertuples()]
    absent = [(r.source, r.target, r.polarity) for r in miss.itertuples()]
    return present, absent


def size_for(links, missing=()):
    nodes = set()
    for edge in list(links) + list(missing):
        nodes.add(edge[0])
        nodes.add(edge[1])
    n = len(nodes)
    if n <= 10:
        return W, 4.2
    if n <= 16:
        return W, W
    return W, 7.6


def ref_clds(data, out):
    for doc in DOCS:
        g_links = gold_links(data, doc)
        fig, ax = plt.subplots(figsize=size_for(g_links))
        cld(ax, [(s, t, q, 1.0, True) for s, t, q, *_ in g_links], lw=0.9, by_sign=True)
        save(fig, out, f"ref_cld_{doc}")


def fig7(data, out, model="qwen32b", doc="depressive_symptoms"):
    links, missing = consensus_links(data, model, doc, "sampled")
    fig, ax = plt.subplots(figsize=size_for(links, missing))
    cld(ax, links, missing)
    save(fig, out, f"fig7_cld_{doc}_{model}")


PUSHES = ("physical activity level", "total daily energy expenditure")
CASE_ORDER = [
    "sociocultural ideal bmi",
    "healthy bmi",
    "norm",
    "individual ideal bmi",
    "total daily energy intake",
    "physical activity level",
    "total daily energy expenditure",
    "basal metabolic rate",
    "individual bmi",
    "group-level bmi",
]
PAIR = (("reference", GOLD), ("consensus", NOTGOLD))


def fig8(data, out, src):
    e = pd.read_csv(src / "behaviour_effects.csv")
    sw = pd.read_csv(src / "behaviour_sweep.csv")
    model = pd.read_csv(src / "behaviour_case.csv").model.iloc[0]

    fig = plt.figure(figsize=(W, 5.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.6, 1])
    n = len(CASE_ORDER)
    at = {v: i for i, v in enumerate(CASE_ORDER)}
    lim = np.abs(e[["reference", "consensus"]].to_numpy()).max()

    image = None
    for k, name in enumerate(("reference", "consensus")):
        ax = fig.add_subplot(grid[0, k])
        m = np.full((n, n), np.nan)
        m[e.target.map(at), e.source.map(at)] = e[name]
        image = ax.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim)
        if name == "consensus":
            flip = e[e.reversed > 0.5]
            ax.plot(flip.source.map(at), flip.target.map(at), ".", color=INK, markersize=3)
        ax.set_xticks(range(n))
        ax.set_xticklabels([display(v) for v in CASE_ORDER], rotation=90, fontsize=6)
        ax.set_yticks(range(n))
        ax.set_yticklabels([display(v) for v in CASE_ORDER] if k == 0 else [], fontsize=6)
        ax.tick_params(length=0)
        ax.grid(False)
        ax.set_title(name if k == 0 else f"consensus ({tables.NAME[model]})", loc="left")
        ax.set_xlabel("push on")
        if k == 0:
            ax.set_ylabel("effect on")

    bar = fig.colorbar(image, ax=fig.axes, shrink=0.6, pad=0.02)
    bar.set_label("steady-state effect", fontsize=6)
    bar.ax.tick_params(labelsize=6)

    low = None
    for k, push in enumerate(PUSHES):
        ax = fig.add_subplot(grid[1, k], sharey=low)
        if low is None:
            low = ax
        for name, colour in PAIR:
            c = sw[(sw.diagram == name) & (sw.source == push)]
            ax.fill_between(c.rho, c.q10, c.q90, color=colour, alpha=0.15, linewidth=0)
            ax.plot(c.rho, c.q50, "-", color=colour, linewidth=1.2, label=name)
        ax.axhline(0, color=GREY, linewidth=0.6)
        ax.axvline(1, color=INK, linewidth=0.6, linestyle=(0, (3, 2)))
        ax.set_ylim(-6, 6)
        ax.set_xlim(0, 1.02)
        ax.set_title(f"push on {display(push)}", loc="left")
        ax.set_xlabel("feedback strength $\\rho$")
        ax.grid(axis="y")
        if k:
            plt.setp(ax.get_yticklabels(), visible=False)
        else:
            ax.set_ylabel("effect on group-level BMI")
            ax.legend(loc="lower left", frameon=False)
    save(fig, out, "fig8_behaviour")


def tau_frontier(data, out):
    fig, axes = plt.subplots(1, len(DOCS), figsize=(W, W / 3 + 0.3), sharey=True)
    for ax, doc in zip(axes, DOCS):
        for m in data.models:
            pts = []
            for t in metrics.TAUS:
                rec = data.get(m, doc, "sampled", "link", f"recall@{t}")[0]
                prec = data.get(m, doc, "sampled", "link", f"precision@{t}")[0]
                sz = data.get(m, doc, "sampled", "link", f"size@{t}")[0]
                if not np.isnan(rec) and sz > 0:
                    pts.append((rec, prec))
            if pts:
                ax.plot(
                    *zip(*pts),
                    "-",
                    color=COLOR[m],
                    linewidth=1,
                    marker=MARKER[m],
                    markersize=3.5,
                )
                r0 = data.get(m, doc, "sampled", "link", f"recall@{TAU}")[0]
                p0 = data.get(m, doc, "sampled", "link", f"precision@{TAU}")[0]
                ax.plot(
                    r0,
                    p0,
                    MARKER[m],
                    markerfacecolor="none",
                    markeredgecolor=COLOR[m],
                    markersize=8,
                    markeredgewidth=1.0,
                )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(DOCS[doc], loc="left")
        ax.set_xlabel("recall")

    axes[0].set_ylabel("precision")
    fig.tight_layout(w_pad=0.6)
    tau_marker = plt.Line2D(
        [], [], marker="o", markerfacecolor="none", markeredgecolor=INK,
        linestyle="", markersize=7, label="$\\tau_0 = 0.5$",
    )
    legend(fig, data, [tau_marker], ncol=4)
    save(fig, out, "app_tau_frontier")


def write(
    src=tables.RESULTS,
    out=tables.RESULTS.parent / "report" / "Figures",
    gold_dir=tables.RESULTS.parent / "data" / "gold",
):
    out.mkdir(parents=True, exist_ok=True)
    data = Data(src, gold_dir)
    fig1(data, out)
    fig_composition(data, out)
    fig_rq5_spectrum(data, out)
    fig2(data, out)
    fig3(data, out)
    fig4(data, out)
    if data.conv is not None:
        fig5(data, out)
        app_convergence_loops(data, out)
        fig6(data, out)
    ref_clds(data, out)
    fig7(data, out)
    if (src / "behaviour_response.csv").exists():
        fig8(data, out, src)
    tau_frontier(data, out)
    return data


if __name__ == "__main__":
    write(*(Path(a) for a in sys.argv[1:]))
