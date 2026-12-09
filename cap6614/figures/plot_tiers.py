"""Result 1: PDMS on the critical tiers (fig2_tiers) and per-criterion sweep (fig3_sweep).

Layout follows figure_ImmunoStruct/plot_bars.py: one bar panel per condition,
x-ticks hidden, methods identified by colour in a dedicated legend panel,
asymmetric error bars with caps. The sweep follows the horizontal ablation bars
of the same script.
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import Patch

from style import (PALETTE, PLANNERS, PLANNER_COLORS, PLANNER_LABELS, V2, OUT, signed,
                   FigureStyle, apply_publication_style, finalize_figure, legend_panel)

SERIES = PLANNERS + ["Human"]


def plot_tiers():
    df = pd.read_csv(V2 / "tiers.csv")
    panels = [("v1 (295)", "v1 hand-tuned", 295), ("strict", "v2 strict", 136),
              ("moderate", "v2 moderate", 302), ("lenient", "v2 lenient", 636)]

    fig = plt.figure(figsize=(12, 5.6))
    gs = gridspec.GridSpec(2, 4, height_ratios=[0.12, 1], hspace=0.32, wspace=0.10)
    x = np.arange(len(SERIES))
    for i, (key, title, n) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i])
        d = df[df.set == key].set_index("planner").loc[SERIES]
        err = np.vstack([d.delta - d.delta_lo, d.delta_hi - d.delta])
        ax.bar(x, d.delta, yerr=err, capsize=4, width=0.78,
               color=[PLANNER_COLORS[p] for p in SERIES], edgecolor="black", linewidth=1.5,
               error_kw=dict(ecolor="black", elinewidth=1.5, capthick=1.5))
        for xi, v, lo, hi in zip(x, d.delta, d.delta_lo, d.delta_hi):
            # value printed just past the end of its interval, away from the bar
            ax.text(xi, lo - 0.35 if v < 0 else hi + 0.35, signed(v), ha="center",
                    va="top" if v < 0 else "bottom", fontsize=12.5)
        ax.axhline(0, color="black", linewidth=1.5)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_ylim(-14, 9)
        ax.set_yticks([-12, -8, -4, 0, 4, 8])
        if i == 0:
            ax.set_ylabel(r"$\Delta$PDMS, critical $-$ rest", fontsize=18)
        else:
            ax.set_yticklabels([])
        bold = key == "moderate"
        ax.set_title(f"{title}\n{n} scenes", fontsize=17,
                     fontweight="bold" if bold else "normal", pad=8)
        if bold:
            ax.set_facecolor("#F4F7FB")

    handles = [Patch(facecolor=PLANNER_COLORS[p], edgecolor="black", linewidth=1.5,
                     label=PLANNER_LABELS.get(p, p)) for p in SERIES]
    legend_panel(fig.add_subplot(gs[0, :]), handles, [h.get_label() for h in handles],
                 ncols=5, fontsize=15, handlelength=1.4, columnspacing=1.6)
    finalize_figure(fig, OUT / "fig2_tiers", pad=None)


def plot_sweep():
    df = pd.read_csv(V2 / "sweep.csv")
    alone = df[(df["mode"] == "alone") & df.planner.isin(PLANNERS)]
    g = alone.groupby(["criterion", "value"]).agg(n=("n", "first"), dpdms=("delta", "mean")).reset_index()
    g = g[g.n >= 5]  # report leaves out TTC < 1.0 s (2 scenes) and DRAC >= 5 (0 scenes)

    order = {"ttc": 0, "drac": 1, "pet": 2, "ped": 3, "bike": 4, "lat_gap": 5}
    g = g.assign(o=g.criterion.map(order)).sort_values(["o", "value"]).reset_index(drop=True)
    fmt = {"ttc": "TTC < {} s", "drac": "DRAC > {} m/s²", "pet": "PET < {} s",
           "ped": "Pedestrian < {} m", "bike": "Cyclist < {} m", "lat_gap": "Side gap < {} m"}
    family = {"ttc": "long", "drac": "long", "pet": "cross", "ped": "prox", "bike": "prox", "lat_gap": "prox"}
    style = {"long": dict(color=PALETTE["blue_secondary"], hatch=""),
             "cross": dict(color=PALETTE["neutral"], hatch="//"),
             "prox": dict(color=PALETTE["neutral"], hatch="")}

    fig = plt.figure(figsize=(12, 7.6))
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.09, 1], hspace=0.04)
    ax = fig.add_subplot(gs[1])
    y = np.arange(len(g))[::-1]
    for yi, (_, r) in zip(y, g.iterrows()):
        st = style[family[r.criterion]]
        ax.barh(yi, r.dpdms, height=0.74, color=st["color"], hatch=st["hatch"],
                edgecolor="black", linewidth=1.5)
        v = 0.0 if abs(r.dpdms) < 0.05 else r.dpdms
        ax.text(v - 0.25 if v < 0 else v + 0.25, yi, signed(v) if v else "0.0",
                va="center", ha="right" if v < 0 else "left", fontsize=13)
        ax.text(2.6, yi, f"{int(r.n)}", va="center", ha="right", fontsize=13,
                color=PALETTE["grey_dark"])
    ax.text(2.6, y[0] + 0.85, "scenes", va="bottom", ha="right", fontsize=13,
            color=PALETTE["grey_dark"])
    labels = [fmt[c].format(f"{v:g}") for c, v in zip(g.criterion, g.value)]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=15)
    ax.axvline(0, color="black", linewidth=1.5)
    ax.set_xlim(-15.5, 2.8)
    ax.set_ylim(-0.6, len(g) - 0.1)
    ax.set_xticks([-15, -10, -5, 0])
    ax.set_xlabel(r"Mean $\Delta$PDMS over the 4 planners (criterion alone vs rest of navtest)", fontsize=16)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [Patch(facecolor=PALETTE["blue_secondary"], edgecolor="black", linewidth=1.5,
                     label="Longitudinal (TTC, DRAC)"),
               Patch(facecolor=PALETTE["neutral"], hatch="//", edgecolor="black", linewidth=1.5,
                     label="Crossing (PET)"),
               Patch(facecolor=PALETTE["neutral"], edgecolor="black", linewidth=1.5,
                     label="Proximity (pedestrian, cyclist, side gap)")]
    legend_panel(fig.add_subplot(gs[0]), handles, [h.get_label() for h in handles],
                 ncols=3, fontsize=15, handlelength=1.6, handleheight=1.0, columnspacing=1.8)
    finalize_figure(fig, OUT / "fig3_sweep", pad=None)


if __name__ == "__main__":
    apply_publication_style(FigureStyle(font_size=16, axes_linewidth=2.5))
    plot_tiers()
    plot_sweep()
