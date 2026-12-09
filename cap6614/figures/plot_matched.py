"""Result 3 (fig6_matched_control) and Result 4 (fig7_maxyield).

fig6: strict safe-scene rate, critical minus matched common, per conflict family.
  Same ImmunoStruct panel layout as fig2; an interval that crosses zero is drawn
  with the alpha + hatch encoding (design-theory §5) instead of a solid fill.
fig7: Pareto front of the threshold search as a trend line (figure_VIGIL /
  figure_ophthal_review line style), one gold highlight callout (design-theory §3).
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

from style import (PALETTE, PLANNERS, PLANNER_COLORS, MC, V2, OUT, signed,
                   FigureStyle, apply_publication_style, finalize_figure, legend_panel)


def plot_matched():
    df = pd.read_csv(MC / "matched_results.csv")
    df = df[(df.metric == "safe") & df.planner.isin(PLANNERS)]
    panels = [("v2 moderate", "All criteria", True),
              ("family: longitudinal", "Longitudinal\n(TTC, DRAC)", True),
              ("family: crossing", "Crossing\n(PET)", False),
              ("family: proximity", "Proximity\n(ped., cyclist, side gap)", False)]

    fig = plt.figure(figsize=(12, 5.9))
    gs = gridspec.GridSpec(2, 4, height_ratios=[0.12, 1], hspace=0.42, wspace=0.10)
    x = np.arange(len(PLANNERS))
    for i, (key, title, _) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i])
        d = df[df.set.str.startswith(key)].set_index("planner").loc[PLANNERS]
        n_matched = int(d.n_matched.iloc[0])
        for xi, (p, r) in zip(x, d.iterrows()):
            sig = r.hi < 0 or r.lo > 0
            col = PLANNER_COLORS[p]
            ax.bar(xi, r["diff"], 0.76, color=col if sig else to_rgba(col, 0.28),
                   hatch="" if sig else "//", edgecolor="black", linewidth=1.5)
            ax.errorbar(xi, r["diff"], yerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]],
                        fmt="none", ecolor="black", elinewidth=1.5, capsize=4, capthick=1.5)
            v = r["diff"]
            ax.text(xi, r.lo - 1.2 if v < 0 else r.hi + 1.2, signed(v, 0), ha="center",
                    va="top" if v < 0 else "bottom", fontsize=13)
        ax.axhline(0, color="black", linewidth=1.5)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_ylim(-52, 15)
        ax.set_yticks([-50, -40, -30, -20, -10, 0, 10])
        if i == 0:
            ax.set_ylabel("Strict safe-scene rate,\ncritical $-$ matched (points)", fontsize=17)
        else:
            ax.set_yticklabels([])
        bold = key == "family: longitudinal"
        ax.set_title(f"{title}\n{n_matched} matched scenes", fontsize=15.5,
                     fontweight="bold" if bold else "normal", pad=8)
        if bold:
            ax.set_facecolor("#F4F7FB")

    handles = [Patch(facecolor=PLANNER_COLORS[p], edgecolor="black", linewidth=1.5, label=p)
               for p in PLANNERS]
    handles.append(Patch(facecolor=to_rgba("#767676", 0.28), hatch="//", edgecolor="black",
                         linewidth=1.5, label="95% CI crosses 0"))
    legend_panel(fig.add_subplot(gs[0, :]), handles, [h.get_label() for h in handles],
                 ncols=5, fontsize=14.5, handlelength=1.5, columnspacing=1.4)
    finalize_figure(fig, OUT / "fig6_matched_control", pad=None)


def plot_maxyield():
    grid = pd.read_csv(V2 / "maxyield_grid.csv")
    n_front = int(grid.pareto.sum())  # 46, as in the report (includes one empty set)
    front = grid[grid.pareto & (grid.n > 0)].sort_values("n")  # an empty set has no PDMS to plot
    tiers = pd.read_csv(V2 / "tiers.csv")
    four = tiers[tiers.planner.isin(PLANNERS)]
    mod = four[four.set == "moderate"]
    overall = ((mod.n * mod.PDMS + (12146 - mod.n) * mod.PDMS_rest) / 12146).mean()

    sel = grid.sort_values("deficit", ascending=False).iloc[0]
    ttc2 = grid[(grid.ttc == 2.0) & grid[["pet", "drac", "lat_gap", "ped", "bike"]].isna().all(axis=1)].iloc[0]

    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.axhline(overall, color=PALETTE["grey_mid"], linestyle="--", linewidth=2)
    ax.text(1400, overall + 0.25, f"all navtest: {overall:.1f}", ha="right", va="bottom",
            fontsize=14, color=PALETTE["grey_dark"])
    ax.fill_between(front.n, front.PDMS_mean, overall, color=PALETTE["blue_secondary"], alpha=0.10, linewidth=0)
    ax.plot(front.n, front.PDMS_mean, color=PALETTE["blue_secondary"], linewidth=3, marker="o",
            markersize=6, markerfacecolor="white", markeredgewidth=1.8,
            label=f"Pareto front ({n_front} of {len(grid):,} threshold settings)")

    ax.scatter([mod.n.iloc[0]], [mod.PDMS.mean()], s=150, facecolor="white",
               edgecolor="black", linewidth=2, zorder=5, label="v2 moderate tier (planner-independent)")
    for r, txt, xy, gold in [(ttc2, f"TTC < 2.0 s alone\n{int(ttc2.n)} scenes, {ttc2.PDMS_mean:.1f}", (330, 75.2), False),
                             (sel, f"Selected by the deficit rule\n{int(sel.n):,} scenes, {sel.PDMS_mean:.1f}", (880, 80.6), True)]:
        if gold:  # the single highlight callout the house style allows
            ax.scatter([r.n], [r.PDMS_mean], s=300, marker="*", color=PALETTE["highlight"],
                       edgecolor="black", linewidth=1.2, zorder=6)
        else:
            ax.scatter([r.n], [r.PDMS_mean], s=130, marker="D", color=PALETTE["blue_main"],
                       edgecolor="black", linewidth=1.2, zorder=6)
        ax.annotate(txt, xy=(r.n, r.PDMS_mean), xytext=xy, fontsize=14, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", linewidth=1.6, color="black", shrinkB=8),
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))
    ax.annotate(f"v2 moderate: {int(mod.n.iloc[0])} scenes, {mod.PDMS.mean():.1f}",
                xy=(mod.n.iloc[0], mod.PDMS.mean()), xytext=(380, 87.4), fontsize=14,
                arrowprops=dict(arrowstyle="->", linewidth=1.4, color="black"))

    ax.set_xlim(0, 1400)
    ax.set_ylim(np.floor(front.PDMS_mean.min()) - 1, 90.5)
    ax.set_xlabel("Scenes flagged", fontsize=18)
    ax.set_ylabel("Mean PDMS of the 4 planners\non the flagged scenes", fontsize=17)
    ax.legend(loc="lower right", fontsize=14, handlelength=2.2)
    finalize_figure(fig, OUT / "fig7_maxyield", pad=1.2)


if __name__ == "__main__":
    apply_publication_style(FigureStyle(font_size=16, axes_linewidth=2.5))
    plot_matched()
    plot_maxyield()
