"""Result 2: where the pipeline fails.

fig4_selector_error: P(sel*) on common vs critical scenes, paired bars per planner
  (figure_ImmunoStruct comparison bars; the common-scene bar reuses the planner
  colour at low alpha with a hatch, the repo's alpha/hatch ablation encoding).
fig5_safe_rank: rank of the best strictly safe candidate in the 127 selection
  failures, stacked by planner (figure_Brainteaser composition bars).
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

from style import (PALETTE, PLANNER_COLORS, PM, QA, OUT, signed,
                   FigureStyle, apply_publication_style, finalize_figure, legend_panel)

RUNS = {"Drive-JEPA (32)": "Drive-JEPA", "WoTE (top-32 of 256)": "WoTE",
        "DiffusionDrive (20)": "DiffusionDrive"}
SCORED = list(RUNS.values())


def _psel(df, variant):
    d = df[df.variant == variant]
    rows = []
    for run, name in RUNS.items():
        c = d[(d.run == run) & (d.set == "common")].iloc[0]
        k = d[(d.run == run) & (d.set == "v2 moderate")].iloc[0]
        rows.append(dict(planner=name, common=c.p_sel, critical=k.p_sel,
                         diff=k.p_sel_diff, lo=k.p_sel_diff_lo, hi=k.p_sel_diff_hi))
    return pd.DataFrame(rows)


def plot_selector_error():
    t1 = pd.read_csv(PM / "task1_strict_attribution.csv")
    t2 = pd.read_csv(PM / "task2_equal_K.csv")
    panels = [("All candidates", _psel(t1, "all candidates")),
              ("Each planner limited to its own top 20", _psel(t2, "own top-20"))]

    fig = plt.figure(figsize=(12, 5.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.11, 1], hspace=0.3, wspace=0.12)
    w = 0.36
    for i, (title, d) in enumerate(panels):
        ax = fig.add_subplot(gs[1, i])
        x = np.arange(len(d))
        for xi, r in zip(x, d.itertuples()):
            col = PLANNER_COLORS[r.planner]
            ax.bar(xi - w / 2, r.common, w, color=to_rgba(col, 0.28), hatch="//",
                   edgecolor="black", linewidth=1.5)
            ax.bar(xi + w / 2, r.critical, w, color=col, edgecolor="black", linewidth=1.5)
            ax.text(xi - w / 2, r.common + 0.4, f"{r.common:.1f}", ha="center", va="bottom", fontsize=13)
            ax.text(xi + w / 2, r.critical + 0.4, f"{r.critical:.1f}", ha="center", va="bottom", fontsize=13)
            top = max(r.common, r.critical) + 3.2
            ax.text(xi, top, f"{signed(r.diff)} pts\n[{r.lo:.1f}, {r.hi:.1f}]", ha="center",
                    va="bottom", fontsize=13, fontweight="bold", linespacing=1.15)
        ax.set_xticks(x)
        ax.set_xticklabels(d.planner, fontsize=16)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 24)
        ax.set_yticks([0, 5, 10, 15, 20])
        if i == 0:
            ax.set_ylabel("Selector error, P(sel*) (%)", fontsize=18)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=17, pad=6)

    handles = [Patch(facecolor=to_rgba("#767676", 0.28), hatch="//", edgecolor="black", linewidth=1.5,
                     label="Common scenes (11,457)"),
               Patch(facecolor="#767676", edgecolor="black", linewidth=1.5,
                     label="v2 moderate critical (302)"),
               Patch(facecolor="none", edgecolor="none", label=r"$\bf{bold}$: rise [95% log-bootstrap CI]")]
    legend_panel(fig.add_subplot(gs[0, :]), handles, [h.get_label() for h in handles],
                 ncols=3, fontsize=15, handlelength=1.6, columnspacing=1.6)
    finalize_figure(fig, OUT / "fig4_selector_error", pad=None)


def plot_safe_rank():
    f = pd.read_csv(QA / "failures.csv")
    sel = f[f.attribution == "selection"].copy()
    bins = [1, 2, 3, 4, 5, 10, 10_000]
    names = ["2nd", "3rd", "4th", "5th", "6th–10th", "11th or\nlower"]
    sel["bin"] = pd.cut(sel.safe_rank, bins, labels=names)
    tab = pd.crosstab(sel["bin"], sel.planner).reindex(index=names, columns=SCORED, fill_value=0)
    total = tab.sum(axis=1)
    n = int(total.sum())
    top23 = int(total.iloc[:2].sum())

    fig = plt.figure(figsize=(12, 5.6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 0.27], wspace=0.02)
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(names))
    bottom = np.zeros(len(names))
    for p in SCORED:
        ax.bar(x, tab[p].values, 0.72, bottom=bottom, color=PLANNER_COLORS[p],
               edgecolor="black", linewidth=1.5, label=p)
        bottom += tab[p].values
    for xi, t in zip(x, total.values):
        ax.text(xi, t + 0.6, f"{t}", ha="center", va="bottom", fontsize=15, fontweight="bold")

    # bracket over ranks 2-3: the headline
    yb = total.iloc[:2].max() + 5.5
    ax.plot([-0.36, -0.36, 1.36, 1.36], [yb - 1.2, yb, yb, yb - 1.2], color="black", linewidth=1.8)
    ax.text(0.5, yb + 0.6, f"{top23} of {n} ({100 * top23 / n:.0f}%)", ha="center", va="bottom",
            fontsize=16, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=16)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Rank of the best strictly safe candidate in the planner's own ranking", fontsize=17)
    ax.set_ylabel("Selection failures", fontsize=18)
    ax.set_ylim(0, 50)

    handles, labels = ax.get_legend_handles_labels()
    legend_panel(fig.add_subplot(gs[1]), handles, labels, fontsize=15,
                 title=f"{n} selection failures,\nv2 moderate tier", title_fontsize=14,
                 labelspacing=0.8, loc="center left")
    finalize_figure(fig, OUT / "fig5_safe_rank", pad=None)


if __name__ == "__main__":
    apply_publication_style(FigureStyle(font_size=16, axes_linewidth=2.5))
    plot_selector_error()
    plot_safe_rank()
