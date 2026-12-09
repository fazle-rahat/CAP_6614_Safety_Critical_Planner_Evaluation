"""Waymo results figures (figures4papers house style, same encodings as the navtest figures 2-9).

figW1_transfer          strict safe-scene rate and PDMS, navtest vs Waymo (human-feasible), per planner
figW2_tiers             unmatched PDMS change, tier minus rest of Waymo (strict / moderate / lenient)
figW3_sweep             each criterion alone vs rest of Waymo, mean over the 4 planners
figW4_selector_error    P(sel*) on ordinary vs moderate scenes (all candidates, own top 20)
figW5_matched_control   strict safe-scene rate, critical minus matched (moderate, strict, lenient,
                        moderate at 0.3-20 m/s)
figW6_scene_types       strict safe-scene rate in the unflagged scene types NAVSIM's curation removes
figW7_failure_causes    strict failures on the moderate tier by cause
figW8_selection_pairs   executed vs best-ranked safe candidate in the moderate selection failures
Inputs: waymo/results/paper_v2 (paper_waymo_results.py), waymo/results/matched (tier_eval.py),
        waymo/results/headline_metrics.csv (waymo_eval.py), waymo/results/diag (diag_missed_failures.py)
Outputs: figures/waymo_v2/*.png|pdf
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

from style import (PALETTE, PLANNERS, PLANNER_COLORS, PLANNER_LABELS, OUT, signed,
                   FigureStyle, apply_publication_style, finalize_figure, legend_panel, gold_label)

# Repository paths: env.sh sets CAP_ROOT / XP_ROOT; the defaults follow this repository's layout.
import os as _os
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
CAP_ROOT = _Path(_os.environ.get("CAP_ROOT", _REPO / "cap6614"))
XP_ROOT = _Path(_os.environ.get("XP_ROOT", _REPO / "cross_paradigm"))


def latest_csv(d):
    """Newest NAVSIM result CSV (timestamped name) in run directory d."""
    return sorted(_Path(d).glob("2*.csv"))[-1]


WY = CAP_ROOT / "waymo"
MINER = "v2"                     # the frozen v2 tiers (column "miner" in the paper_v2 tables)
R = WY / "results/paper_v2"
MV = WY / "results/matched"      # tier_eval.py outputs
O = OUT / "waymo_v2"
TAG = ""
SERIES = PLANNERS + ["Human"]
CAND = ["Drive-JEPA", "WoTE", "DiffusionDrive"]


def pct(v):
    return f"{math.floor(v + 0.5):d}%"


def planner_legend(ax, series=SERIES, extra=(), ncols=5, fontsize=15):
    h = [Patch(facecolor=PLANNER_COLORS[p], edgecolor="black", linewidth=1.5, label=PLANNER_LABELS.get(p, p))
         for p in series] + list(extra)
    legend_panel(ax, h, [x.get_label() for x in h], ncols=ncols, fontsize=fontsize, handlelength=1.4, columnspacing=1.5)


# ---------------------------------------------------------------------------------------------- W1
def plot_transfer():
    h = pd.read_csv(WY / "results/headline_metrics.csv")
    nav = h[(h.dataset == "navtest")].set_index("planner")
    way = h[(h.dataset == "waymo") & (h.subset == "hf")].set_index("planner")
    fig = plt.figure(figsize=(12, 5.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.11, 1], hspace=0.3, wspace=0.18)
    w = 0.36
    for i, (col, title, ylim) in enumerate([("strict_safe", "Strict safe-scene rate (%)", (60, 100)),
                                            ("score", "PDMS", (60, 100))]):
        ax = fig.add_subplot(gs[1, i])
        x = np.arange(len(PLANNERS))
        for xi, p in zip(x, PLANNERS):
            a, b = nav.loc[p, col], way.loc[p, col]
            c = PLANNER_COLORS[p]
            ax.bar(xi - w / 2, a, w, color=to_rgba(c, 0.28), hatch="//", edgecolor="black", linewidth=1.5)
            ax.bar(xi + w / 2, b, w, color=c, edgecolor="black", linewidth=1.5)
            ax.text(xi - w / 2, a + 0.5, f"{a:.1f}", ha="center", va="bottom", fontsize=11.5)
            ax.text(xi + w / 2, b + 0.5, f"{b:.1f}", ha="center", va="bottom", fontsize=11.5)
            ax.text(xi, ylim[0] + 1.5, signed(b - a), ha="center", va="bottom", fontsize=13, fontweight="bold",
                    color="white", bbox=dict(boxstyle="round,pad=0.15", facecolor="black", edgecolor="none"))
        hv = way.loc["Human", col]
        ax.axhline(hv, color=PALETTE["grey_mid"], ls="--", lw=2)
        ax.text(len(PLANNERS) - 0.45, hv - 0.5 if hv > 97 else hv + 0.4, f"human (Waymo) {hv:.1f}", ha="right",
                va="top" if hv > 97 else "bottom", fontsize=12, color=PALETTE["grey_dark"])
        ax.set_xticks(x); ax.set_xticklabels([p.replace("Diffusion", "Diffusion-\n") for p in PLANNERS], fontsize=13.5)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=17, pad=14)
    hs = [Patch(facecolor=to_rgba("#767676", 0.28), hatch="//", edgecolor="black", linewidth=1.5, label="navtest (12,146)"),
          Patch(facecolor="#767676", edgecolor="black", linewidth=1.5, label="Waymo, human-feasible (5,255)"),
          Patch(facecolor="black", edgecolor="none", label="Waymo − navtest")]
    legend_panel(fig.add_subplot(gs[0, :]), hs, [x.get_label() for x in hs], ncols=3, fontsize=14.5,
                 handlelength=1.6, columnspacing=1.6)
    finalize_figure(fig, O / "figW1_transfer", pad=None)


# ---------------------------------------------------------------------------------------------- W2
def plot_tiers():
    df = pd.read_csv(R / "tiers.csv")
    panels = [("v2", "strict", "Strict"), ("v2", "moderate", "Moderate"), ("v2", "lenient", "Lenient")]
    fig = plt.figure(figsize=(12, 5.6))
    gs = gridspec.GridSpec(2, len(panels), height_ratios=[0.12, 1], hspace=0.32, wspace=0.10)
    x = np.arange(len(SERIES))
    for i, (mn, key, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i])
        d = df[(df.miner == mn) & (df.set == key)].set_index("planner").loc[SERIES]
        err = np.vstack([d.delta - d.delta_lo, d.delta_hi - d.delta])
        ax.bar(x, d.delta, yerr=err, capsize=4, width=0.78, color=[PLANNER_COLORS[p] for p in SERIES],
               edgecolor="black", linewidth=1.5, error_kw=dict(ecolor="black", elinewidth=1.5, capthick=1.5))
        for xi, v, lo, hi in zip(x, d.delta, d.delta_lo, d.delta_hi):
            ax.text(xi, lo - 0.5 if v < 0 else hi + 0.5, signed(v), ha="center", va="top" if v < 0 else "bottom",
                    fontsize=12)
        ax.axhline(0, color="black", linewidth=1.5)
        ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
        ax.set_ylim(-20, 20); ax.set_yticks([-15, -10, -5, 0, 5, 10, 15])
        if i == 0:
            ax.set_ylabel(r"$\Delta$PDMS, critical $-$ rest", fontsize=18)
        else:
            ax.set_yticklabels([])
        n, s = int(d.n.iloc[0]), int(d.segments.iloc[0])
        bold = key == "moderate" and mn == MINER
        ax.set_title(f"{title}\n{n} scenes ({s} seg.)", fontsize=16, fontweight="bold" if bold else "normal", pad=8)
        if bold:
            ax.set_facecolor("#F4F7FB")
    planner_legend(fig.add_subplot(gs[0, :]))
    finalize_figure(fig, O / "figW2_tiers", pad=None)


# ---------------------------------------------------------------------------------------------- W3
def plot_sweep():
    df = pd.read_csv(R / "sweep.csv")
    a = df[(df.miner == MINER) & df.planner.isin(PLANNERS) & (df.n > 0)]
    g = a.groupby(["criterion", "value"]).agg(n=("n", "first"), seg=("segments", "first"),
                                              dpdms=("delta", "mean")).reset_index()
    g = g[g.n >= 5]
    order = {"ttc": 0, "drac": 1, "pet": 2, "ped": 3, "bike": 4, "lat_gap": 5}
    g = g.assign(o=g.criterion.map(order)).sort_values(["o", "value"]).reset_index(drop=True)
    fmt = {"ttc": "TTC < {} s", "drac": "DRAC > {} m/s²", "pet": "PET < {} s", "ped": "Pedestrian < {} m",
           "bike": "Cyclist < {} m", "lat_gap": "Side gap < {} m"}
    family = {"ttc": "long", "drac": "long", "pet": "cross", "ped": "prox", "bike": "prox", "lat_gap": "prox"}
    style = {"long": dict(color=PALETTE["blue_secondary"], hatch=""), "cross": dict(color=PALETTE["neutral"], hatch="//"),
             "prox": dict(color=PALETTE["neutral"], hatch="")}
    fig = plt.figure(figsize=(12, 0.55 * len(g) + 1.8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.09 * 14 / max(len(g), 8), 1], hspace=0.04)
    ax = fig.add_subplot(gs[1])
    y = np.arange(len(g))[::-1]
    lo, hi = min(g.dpdms.min() - 5, -6), max(g.dpdms.max(), 0) + 9
    for yi, (_, r) in zip(y, g.iterrows()):
        st = style[family[r.criterion]]
        ax.barh(yi, r.dpdms, height=0.74, color=st["color"], hatch=st["hatch"], edgecolor="black", linewidth=1.5)
        v = 0.0 if abs(r.dpdms) < 0.05 else r.dpdms
        ax.text(v - 0.25 if v < 0 else v + 0.25, yi, signed(v) if v else "0.0", va="center",
                ha="right" if v < 0 else "left", fontsize=13)
        ax.text(hi, yi, f"{int(r.n)} ({int(r.seg)})", va="center", ha="right", fontsize=13, color=PALETTE["grey_dark"])
    ax.text(hi, y[0] + 0.85, "scenes (seg.)", va="bottom", ha="right", fontsize=13, color=PALETTE["grey_dark"])
    ax.set_yticks(y); ax.set_yticklabels([fmt[c].format(f"{v:g}") for c, v in zip(g.criterion, g.value)], fontsize=15)
    ax.axvline(0, color="black", linewidth=1.5)
    ax.set_xlim(lo, hi + 0.3); ax.set_ylim(-0.6, len(g) - 0.1)
    ax.set_xlabel(r"Mean $\Delta$PDMS over the 4 planners (criterion alone vs rest of Waymo)", fontsize=16)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    hs = [Patch(facecolor=PALETTE["blue_secondary"], edgecolor="black", linewidth=1.5, label="Longitudinal (TTC, DRAC)"),
          Patch(facecolor=PALETTE["neutral"], hatch="//", edgecolor="black", linewidth=1.5, label="Crossing (PET)"),
          Patch(facecolor=PALETTE["neutral"], edgecolor="black", linewidth=1.5, label="Proximity (pedestrian, cyclist, side gap)")]
    legend_panel(fig.add_subplot(gs[0]), hs, [x.get_label() for x in hs], ncols=3, fontsize=14.5, handlelength=1.6,
                 handleheight=1.0, columnspacing=1.6)
    finalize_figure(fig, O / "figW3_sweep", pad=None)
    return g


# ---------------------------------------------------------------------------------------------- W4
def plot_selector_error():
    a = pd.read_csv(R / "attribution.csv")
    a = a[a.miner == MINER].set_index("planner").loc[CAND]
    n_mod = int(a.n_moderate.iloc[0])
    fig = plt.figure(figsize=(12, 5.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.11, 1], hspace=0.3, wspace=0.12)
    w = 0.36
    for i, (var, title) in enumerate([("all", "All candidates"), ("top20", "Each planner limited to its own top 20")]):
        ax = fig.add_subplot(gs[1, i])
        x = np.arange(len(CAND))
        for xi, (p, r) in zip(x, a.iterrows()):
            c, k = r[f"psel_{var}_common"], r[f"psel_{var}_moderate"]
            col = PLANNER_COLORS[p]
            ax.bar(xi - w / 2, c, w, color=to_rgba(col, 0.28), hatch="//", edgecolor="black", linewidth=1.5)
            ax.bar(xi + w / 2, k, w, color=col, edgecolor="black", linewidth=1.5)
            ax.text(xi - w / 2, c + 0.4, f"{c:.1f}", ha="center", va="bottom", fontsize=13)
            ax.text(xi + w / 2, k + 0.4, f"{k:.1f}", ha="center", va="bottom", fontsize=13)
            ax.text(xi, max(c, k) + 3.2, f"{signed(r[f'psel_{var}_diff'])} pts\n[{r[f'psel_{var}_lo']:.1f}, {r[f'psel_{var}_hi']:.1f}]",
                    ha="center", va="bottom", fontsize=13, fontweight="bold", linespacing=1.15)
        ax.set_xticks(x); ax.set_xticklabels(CAND, fontsize=16); ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 28); ax.set_yticks([0, 5, 10, 15, 20, 25])
        if i == 0:
            ax.set_ylabel("Selector error, P(sel*) (%)", fontsize=18)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=17, pad=6)
    hs = [Patch(facecolor=to_rgba("#767676", 0.28), hatch="//", edgecolor="black", linewidth=1.5, label="Ordinary Waymo scenes"),
          Patch(facecolor="#767676", edgecolor="black", linewidth=1.5, label=f"{TAG}moderate critical ({n_mod})".capitalize()),
          Patch(facecolor="none", edgecolor="none", label=r"$\bf{bold}$: change [95% segment-bootstrap CI]")]
    legend_panel(fig.add_subplot(gs[0, :]), hs, [x.get_label() for x in hs], ncols=3, fontsize=14.5, handlelength=1.6,
                 columnspacing=1.4)
    finalize_figure(fig, O / "figW4_selector_error", pad=None)


# ---------------------------------------------------------------------------------------------- W5
def plot_matched():
    panels = [("waymo_hf", "moderate", "Moderate"), ("waymo_hf", "strict", "Strict"),
              ("waymo_hf", "lenient", "Lenient"), ("waymo_hf_speed", "moderate", "Moderate,\n0.3–20 m/s")]
    fig = plt.figure(figsize=(12, 5.9))
    gs = gridspec.GridSpec(2, 4, height_ratios=[0.12, 1], hspace=0.42, wspace=0.10)
    x = np.arange(len(PLANNERS))
    for i, (run, key, title) in enumerate(panels):
        df = pd.read_csv(MV / run / "matched_results.csv")
        d = df[(df.metric == "safe") & (df.set == key)].set_index("planner").loc[PLANNERS]
        ax = fig.add_subplot(gs[1, i])
        for xi, (p, r) in zip(x, d.iterrows()):
            sig = r.hi < 0 or r.lo > 0
            col = PLANNER_COLORS[p]
            ax.bar(xi, r["diff"], 0.76, color=col if sig else to_rgba(col, 0.28), hatch="" if sig else "//",
                   edgecolor="black", linewidth=1.5)
            ax.errorbar(xi, r["diff"], yerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="none", ecolor="black",
                        elinewidth=1.5, capsize=4, capthick=1.5)
            v = r["diff"]
            ax.text(xi, r.lo - 1.2 if v < 0 else r.hi + 1.2, signed(v, 1), ha="center", va="top" if v < 0 else "bottom",
                    fontsize=12)
        ax.axhline(0, color="black", linewidth=1.5)
        ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
        ax.set_ylim(-36, 15); ax.set_yticks([-30, -20, -10, 0, 10])
        if i == 0:
            ax.set_ylabel("Strict safe-scene rate,\ncritical $-$ matched (points)", fontsize=17)
        else:
            ax.set_yticklabels([])
        bold = run == "waymo_hf" and key == "moderate"
        ax.set_title(f"{title}\n{int(d.n_matched.iloc[0])} matched ({int(d.logs.iloc[0])} seg.)", fontsize=15,
                     fontweight="bold" if bold else "normal", pad=8)
        if bold:
            ax.set_facecolor("#F4F7FB")
    extra = [Patch(facecolor=to_rgba("#767676", 0.28), hatch="//", edgecolor="black", linewidth=1.5, label="95% CI crosses 0")]
    planner_legend(fig.add_subplot(gs[0, :]), PLANNERS, extra, ncols=5, fontsize=14.5)
    finalize_figure(fig, O / "figW5_matched_control", pad=None)


# ---------------------------------------------------------------------------------------------- W6
def scene_types():
    w = pd.read_csv(WY / "results/diag/missed_failures_context_wide.csv")
    feas = set(pd.read_csv(WY / "data/criticality/waymo_val_human_feasible.csv").token)
    cur = set(pd.read_csv(WY / "data/criticality/waymo_val_navsim_curated.csv").token)
    w = w[w.token.isin(feas)].copy()
    w["kept"] = w.token.isin(cur)
    len_ = pd.read_csv(WY / "data/criticality/waymo_val_tiers_v2.csv").set_index("token").lenient.astype(bool)
    w["flag"] = w.token.map(len_).fillna(False).astype(bool)
    stop = (w.speed0 < 0.3) & (w.human_disp4s < 1)
    queue = stop & (w.lead_gap < 8) & (w.lead_speed.abs() < 0.5)
    tail = (w.speed0 >= 0.3) & (w.rear_thw < 1)
    fast = w.speed0 > 20
    types = [("Waits in a queue\n(stationary lead < 8 m)", queue), ("Stays stopped,\nother", stop & ~queue),
             ("Follower closer\nthan 1 s", tail & ~fast), ("Faster than\n20 m/s", fast), ("All other\nscenes", ~(stop | tail | fast))]
    rows = []
    for name, m in types:
        s = w[m]
        rows.append(dict(type=name.replace("\n", " "), label=name, n=len(s), segments=s.log_name.nunique(),
                         flagged=100 * s.flag.mean(), kept=100 * s.kept.mean(),
                         **{p: 100 * (1 - s[p].mean()) for p in PLANNERS}))  # wide columns: 1 = strict failure
    return pd.DataFrame(rows), w


def plot_scene_types():
    t, w = scene_types()
    t.to_csv(R / "scene_types.csv", index=False)
    fig = plt.figure(figsize=(12, 5.8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.1, 1], hspace=0.12)
    ax = fig.add_subplot(gs[1])
    x = np.arange(len(t)); bw = 0.19
    for k, p in enumerate(PLANNERS):
        ax.bar(x + (k - 1.5) * bw, t[p], bw, color=PLANNER_COLORS[p], edgecolor="black", linewidth=1.2)
    for xi, r in zip(x, t.itertuples()):
        ax.text(xi, 103, f"{r.n:,} scenes\n{pct(r.flagged)} flagged · {pct(r.kept)} kept",
                ha="center", va="bottom", fontsize=11.5, color=PALETTE["grey_dark"], linespacing=1.1)
    ax.set_xticks(x); ax.set_xticklabels(t.label, fontsize=13.5); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 118); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Strict safe-scene rate (%)", fontsize=17)
    ax.axvspan(-0.5, 3.5, color=PALETTE["red_1"], alpha=0.35, zorder=0)
    planner_legend(fig.add_subplot(gs[0]), PLANNERS, ncols=4, fontsize=14.5)
    finalize_figure(fig, O / "figW6_scene_types", pad=None)
    return t


# ---------------------------------------------------------------------------------------------- W7, W8
CAUSES = ["TTC violation only", "Collision", "Off drivable area"]
HATCH = {"TTC violation only": "", "Collision": "//", "Off drivable area": ".."}


def _cause(why):
    why = str(why)
    return "Collision" if "collision" in why else "Off drivable area" if "off drivable" in why else "TTC violation only"


def plot_causes():
    f = pd.read_csv(R / "failures.csv")
    f["cause"] = f.why.map(_cause)
    tab = pd.crosstab(f.planner, f.cause).reindex(index=PLANNERS, columns=CAUSES, fill_value=0)
    share = tab.div(tab.sum(axis=1), axis=0) * 100
    fig = plt.figure(figsize=(12, 4.6))
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.13, 1], hspace=0.08)
    ax = fig.add_subplot(gs[1])
    y = np.arange(len(PLANNERS))[::-1]
    left = np.zeros(len(PLANNERS))
    for c in CAUSES:
        vals = share[c].values
        ax.barh(y, vals, 0.68, left=left, color=[to_rgba(PLANNER_COLORS[p], 1.0 if c == CAUSES[0] else 0.8) for p in PLANNERS],
                hatch=HATCH[c], edgecolor="black", linewidth=1.8)
        for yi, l, v in zip(y, left, vals):
            if v >= 7:
                gold_label(ax, l + v / 2, yi, pct(v), fontsize=14, ha="center", va="center")
        left += vals
    for yi, p in zip(y, PLANNERS):
        ax.text(101.5, yi, f"{int(tab.loc[p].sum())} failures", va="center", ha="left", fontsize=15)
    ax.set_yticks(y); ax.set_yticklabels(PLANNERS, fontsize=16); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(f"Share of the planner's strict failures on the {TAG}moderate tier, Waymo (%)", fontsize=16)
    hs = [Patch(facecolor="white", hatch=HATCH[c], edgecolor="black", linewidth=1.8, label=c) for c in CAUSES]
    legend_panel(fig.add_subplot(gs[0]), hs, CAUSES, ncols=3, fontsize=15, handlelength=2.2, handleheight=1.2, columnspacing=2.2)
    finalize_figure(fig, O / "figW7_failure_causes", pad=None)
    return tab


def plot_pairs():
    s = pd.read_csv(R / "selection_pairs.csv")
    order = ["same path, executed goes further", "same path, executed goes less far", "same path, ~same distance",
             "different path"]
    labels = ["same path\n+ further", "same path\n+ less far", "same path\n+ same dist.", "different\npath"]
    counts = s.type.value_counts().reindex(order).fillna(0).astype(int)
    n = int(counts.sum())
    fig = plt.figure(figsize=(12, 4.9))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.05], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(order))
    for xi, c, a in zip(x, counts.values, [1.0, 0.55, 0.4, 0.25]):
        ax.bar(xi, c, 0.72, color=to_rgba(PALETTE["blue_secondary"], a), edgecolor="black", linewidth=1.5)
        ax.text(xi, c + 0.8, f"{c}\n({pct(100 * c / n)})", ha="center", va="bottom", fontsize=13.5,
                fontweight="bold" if xi == 0 else "normal", linespacing=1.1)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=12.5); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(counts) * 1.35)
    ax.set_ylabel("Selection failures", fontsize=17)
    ax.set_title(f"a   Executed vs safe candidate ({n})", fontsize=16, loc="left", fontweight="bold")
    ax = fig.add_subplot(gs[1])
    same = s[s.type != "different path"]
    ax.hist(same.dlen.clip(-4, 8), bins=np.arange(-4, 8.5, 0.5), color=PALETTE["blue_secondary"], edgecolor="black", linewidth=1.2)
    ax.axvspan(-0.5, 0.5, color=PALETTE["neutral"], alpha=0.5, zorder=0)
    med = s.dlen.median()
    ax.axvline(med, color=PALETTE["red_strong"], linewidth=2.5, linestyle="--")
    ax.text(med + 0.25, ax.get_ylim()[1] * 0.92, f"median {med:+.1f} m".replace("-", "−"), color=PALETTE["red_strong"],
            fontsize=14, fontweight="bold", va="top")
    ax.set_xlabel("Executed minus safe path length over 4 s (m)", fontsize=16)
    ax.set_ylabel("Same-path failures", fontsize=17)
    ax.set_xticks([-4, -2, 0, 2, 4, 6, 8]); ax.set_xticklabels(["≤−4", "−2", "0", "2", "4", "6", "≥8"])
    ax.set_title(f"b   Extra distance driven ({len(same)})", fontsize=16, loc="left", fontweight="bold")
    finalize_figure(fig, O / "figW8_selection_pairs", pad=None)
    return counts, med


if __name__ == "__main__":
    apply_publication_style(FigureStyle(font_size=16, axes_linewidth=2.5))
    plot_transfer()
    plot_tiers()
    print(plot_sweep().round(2).to_string())
    plot_selector_error()
    plot_matched()
    print(plot_scene_types().round(1).to_string())
    print(plot_causes())
    print(plot_pairs())
