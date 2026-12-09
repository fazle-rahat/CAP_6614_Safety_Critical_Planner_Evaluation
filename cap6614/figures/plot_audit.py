"""Result 5: whole-population checks behind the qualitative audit.

fig8_failure_causes: strict failures by cause, per planner. figure_Brainteaser
  plot_brute_force.py encoding: colour = planner, hatch = subtype, black edges,
  gold in-bar values with a black stroke, hatch legend in its own panel.
fig9_selection_pairs: executed vs best-ranked safe candidate in the 127
  selection failures: (a) path relation, (b) extra distance driven.
"""
import math
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

from style import (PALETTE, PLANNERS, PLANNER_COLORS, QA, OUT,
                   FigureStyle, apply_publication_style, finalize_figure, legend_panel, gold_label)

CAUSES = ["TTC violation only", "Collision", "Off drivable area"]
HATCH = {"TTC violation only": "", "Collision": "//", "Off drivable area": ".."}


def pct(v):
    """Round half up (72.5 -> 73), as the report's tables do."""
    return f"{math.floor(v + 0.5):d}%"


def _cause(why):
    why = str(why)
    if "collision" in why:
        return "Collision"
    if "off drivable" in why:
        return "Off drivable area"
    return "TTC violation only"


def plot_causes():
    f = pd.read_csv(QA / "failures.csv")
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
        a = 1.0 if c == CAUSES[0] else 0.8
        ax.barh(y, vals, 0.68, left=left, color=[to_rgba(PLANNER_COLORS[p], a) for p in PLANNERS],
                hatch=HATCH[c], edgecolor="black", linewidth=1.8)
        for yi, l, v, cnt in zip(y, left, vals, tab[c].values):
            if v >= 7:
                gold_label(ax, l + v / 2, yi, pct(v), fontsize=14, ha="center", va="center")
        left += vals
    for yi, p in zip(y, PLANNERS):
        ax.text(101.5, yi, f"{int(tab.loc[p].sum())} failures", va="center", ha="left", fontsize=15)
    ax.set_yticks(y)
    ax.set_yticklabels(PLANNERS, fontsize=16)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of the planner's strict failures on the v2 moderate tier (%)", fontsize=16)

    handles = [Patch(facecolor="white", hatch=HATCH[c], edgecolor="black", linewidth=1.8, label=c)
               for c in CAUSES]
    legend_panel(fig.add_subplot(gs[0]), handles, CAUSES, ncols=3, fontsize=15,
                 handlelength=2.2, handleheight=1.2, columnspacing=2.2)
    finalize_figure(fig, OUT / "fig8_failure_causes", pad=None)


def plot_pairs():
    s = pd.read_csv(QA / "selection_pairs.csv")
    order = ["same path, executed goes further", "same path, executed goes less far",
             "same path, ~same distance", "different path"]
    labels = ["same path\n+ further", "same path\n+ less far",
              "same path\n+ same dist.", "different\npath"]
    counts = s.type.value_counts().reindex(order).fillna(0).astype(int)
    n = int(counts.sum())

    fig = plt.figure(figsize=(12, 4.9))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.05], wspace=0.28)

    # (a) path relation: ImmunoStruct alpha ladder on one hue, headline bar at full alpha
    ax = fig.add_subplot(gs[0])
    alphas = [1.0, 0.55, 0.4, 0.25]
    x = np.arange(len(order))
    for xi, c, a in zip(x, counts.values, alphas):
        ax.bar(xi, c, 0.72, color=to_rgba(PALETTE["blue_secondary"], a), edgecolor="black", linewidth=1.5)
        ax.text(xi, c + 1.5, f"{c}\n({pct(100 * c / n)})", ha="center", va="bottom", fontsize=13.5,
                fontweight="bold" if xi == 0 else "normal", linespacing=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=14)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Selection failures", fontsize=17)
    ax.set_title(f"a   Executed vs safe candidate ({n})", fontsize=16, loc="left", fontweight="bold")

    # (b) extra distance driven by the executed trajectory, same-path cases
    ax = fig.add_subplot(gs[1])
    same = s[s.type != "different path"]
    d = same.dlen.clip(-4, 8)
    bins = np.arange(-4, 8.5, 0.5)
    ax.hist(d, bins=bins, color=PALETTE["blue_secondary"], edgecolor="black", linewidth=1.2)
    ax.axvspan(-0.5, 0.5, color=PALETTE["neutral"], alpha=0.5, zorder=0)
    med = s.dlen.median()
    ax.axvline(med, color=PALETTE["red_strong"], linewidth=2.5, linestyle="--")
    ax.text(med + 0.25, ax.get_ylim()[1] * 0.92, f"median {med:+.1f} m".replace("-", "−"),
            color=PALETTE["red_strong"], fontsize=14, fontweight="bold", va="top")
    ax.text(-0.6, ax.get_ylim()[1] * 0.80, "±0.5 m:\nsame\ndistance", ha="right", va="top", fontsize=12.5,
            color=PALETTE["grey_dark"])
    ax.set_xlabel("Executed minus safe path length over 4 s (m)", fontsize=16)
    ax.set_ylabel("Same-path failures", fontsize=17)
    ax.set_xticks([-4, -2, 0, 2, 4, 6, 8])
    ax.set_xticklabels(["≤−4", "−2", "0", "2", "4", "6", "≥8"])
    ax.set_title(f"b   Extra distance driven ({len(same)})", fontsize=16, loc="left", fontweight="bold")
    finalize_figure(fig, OUT / "fig9_selection_pairs", pad=None)
    return med, s.path_gap.median()


if __name__ == "__main__":
    apply_publication_style(FigureStyle(font_size=16, axes_linewidth=2.5))
    plot_causes()
    print("median dlen, median path gap:", plot_pairs())
