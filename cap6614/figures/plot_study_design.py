"""Figure 1: overall study design / system architecture.

Modelled on the repo's schematic figures (assets/ImmunoStruct_schematic.png,
figure_VIGIL/plot_concept.py): pastel rounded modules per stream, block arrows
for data flow, a dashed annotation channel, bold panel letters a-d, axis off.
Colours are the PALETTE entries (pastels are palette hues at low alpha); the
planner swatches reuse PLANNER_COLORS so this figure is the key for all charts.

  a  pipeline: logs -> planner-independent scene miner -> tiers;
     logs -> 4 released planners -> NAVSIM scorer (executed + every candidate);
     both -> the five analyses.
  b  failure attribution (strict definition, hindsight oracle).
  c  what a typical selection failure looks like (schematic, not data).
  d  matched-control design.
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from style import (PALETTE, PLANNER_COLORS, QA, OUT,
                   FigureStyle, apply_publication_style, finalize_figure)

# stream colours (ImmunoStruct: one pastel per stream, darker edge/heading)
MINE = dict(fc=PALETTE["green_1"], ec="#4E8A4F", head="#2F6B30")
PLAN = dict(fc=to_rgba(PALETTE["blue_secondary"], 0.16), ec=PALETTE["blue_main"], head=PALETTE["blue_main"])
SCORE = dict(fc=PALETTE["yellow_1"], ec="#B08D1A", head="#7A5F00")
ANAL = dict(fc=to_rgba(PALETTE["violet"], 0.14), ec=PALETTE["violet"], head="#5E2D57")
DATA = dict(fc="#F2F2F2", ec=PALETTE["grey_mid"], head=PALETTE["grey_black"])
BAD = dict(fc=PALETTE["red_1"], ec=PALETTE["red_strong"], head=PALETTE["red_strong"])
GOOD = dict(fc=PALETTE["green_2"], ec="#4E8A4F", head="#2F6B30")

T_SIZE, B_SIZE, S_SIZE = 19, 16, 14.5


def box(ax, x0, y0, x1, y1, st, title=None, body=None, title_dy=None, lw=2.2, pad=0.6, r=1.6,
        body_size=B_SIZE, title_size=T_SIZE, align="center"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle=f"round,pad={pad},rounding_size={r}",
                                fc=st["fc"], ec=st["ec"], lw=lw, zorder=2))
    cx = (x0 + x1) / 2 if align == "center" else x0 + 1.2
    if title and body:
        ty = y1 - (title_dy if title_dy is not None else 2.6)
        ax.text(cx, ty, title, ha=align, va="center", fontsize=title_size, fontweight="bold",
                color=st["head"], zorder=3)
        ax.text(cx, (y0 + ty - 2.2) / 2 + 0.4, body, ha=align, va="center", fontsize=body_size,
                linespacing=1.25, zorder=3)
    elif title:
        ax.text(cx, (y0 + y1) / 2, title, ha=align, va="center", fontsize=title_size,
                fontweight="bold", color=st["head"], linespacing=1.2, zorder=3)


def block_arrow(ax, p0, p1, fc="#9A9A9A", width=0.55, head=1.25, head_len=0.75):
    """ImmunoStruct-style fat flow arrow."""
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"simple,head_length={head_len},head_width={head},tail_width={width}",
                                 mutation_scale=22, shrinkA=0, shrinkB=0, fc=fc, ec="black", lw=1.2, zorder=4))


def thin_arrow(ax, p0, p1, color="black", lw=2.0, style="-|>", ls="-", rad=0.0, ms=18):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=4,
                                 shrinkA=0, shrinkB=0))


def panel_letter(ax, x, y, s):
    ax.text(x, y, s, fontsize=34, fontweight="bold", ha="left", va="top")


def panel_a(ax):
    panel_letter(ax, 0, 129.5, "a")

    # source data, feeds both streams
    box(ax, 3, 77, 24, 119, DATA, "navtest",
        "NAVSIM v1.1\n\n12,146 scenes\n136 driving logs\n\nBoston\nPittsburgh\nLas Vegas\nSingapore",
        title_dy=3.0)

    # stream headings
    ax.text(30, 124.5, "Scene mining: logged tracks only, no planner involved (CPU)", fontsize=T_SIZE,
            fontweight="bold", color=MINE["head"], va="center")
    ax.text(30, 99.2, "Planning and scoring: same scenes, same scorer", fontsize=T_SIZE,
            fontweight="bold", color=PLAN["head"], va="center")

    # --- mining stream
    box(ax, 30, 104, 57, 120, MINE, "Logged tracks",
        "object boxes, velocities\n+ human ego path\n4 s at 2 Hz → 0.1 s")
    box(ax, 63, 104, 90, 120, MINE, "Surrogate safety",
        "TTC · PET · DRAC\npedestrian, cyclist,\nside gaps")
    box(ax, 96, 104, 123, 120, MINE, "Published thresholds",
        "3 tiers, from literature\nfrozen before any\nplanner result")
    # tiers: nested rounded rectangles, area order lenient > moderate > strict
    box(ax, 129, 104, 157, 120, MINE)
    ax.text(143, 118.0, "Critical tiers", ha="center", va="center", fontsize=T_SIZE,
            fontweight="bold", color=MINE["head"], zorder=5)
    for (x0, y0, x1, y1, lab, a, bold) in [(131, 104.6, 155, 115.6, "lenient 636", 0.30, False),
                                           (133, 105.2, 153, 112.6, "moderate 302", 0.55, True),
                                           (135, 105.8, 151, 109.4, "strict 136", 0.95, False)]:
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    fc=to_rgba(PALETTE["green_3"], a), ec=MINE["ec"], lw=1.4, zorder=3))
        ax.text(143, y1 - 1.45, lab, ha="center", va="center", fontsize=S_SIZE, zorder=4,
                fontweight="bold" if bold else "normal")
    for xa, xb in [(57.8, 62.2), (90.8, 95.2), (123.8, 128.2)]:
        block_arrow(ax, (xa, 112), (xb, 112), fc=PALETTE["green_3"])

    # --- planning stream
    box(ax, 30, 75, 50, 95, PLAN, "Sensors",
        "3 front cameras\nLiDAR\nego state\n+ command")
    # planner table
    box(ax, 55, 71, 113, 95, PLAN)
    ax.text(84, 93.0, "4 released planners, no retraining", ha="center", va="center", fontsize=T_SIZE,
            fontweight="bold", color=PLAN["head"], zorder=5)
    ax.text(80.0, 89.6, "candidates", ha="center", va="center", fontsize=S_SIZE, color=PALETTE["grey_dark"], zorder=5)
    ax.text(101.0, 89.6, "selector", ha="center", va="center", fontsize=S_SIZE, color=PALETTE["grey_dark"], zorder=5)
    rows = [("Drive-JEPA", "32", "learned scorer"),
            ("WoTE", "256", "world-model scorer"),
            ("DiffusionDrive", "20 modes", "mode confidence"),
            ("AutoVLA", "1", "none (greedy VLA)"),
            ("Human", "1", "logged reference")]
    for i, (name, k, sel) in enumerate(rows):
        yy = 86.3 - i * 3.45
        ax.add_patch(Rectangle((56.2, yy - 1.1), 2.2, 2.2, fc=PLANNER_COLORS[name], ec="black", lw=1, zorder=5))
        ax.text(59.3, yy, name, ha="left", va="center", fontsize=B_SIZE, zorder=5)
        ax.text(80.0, yy, k, ha="center", va="center", fontsize=B_SIZE, zorder=5)
        ax.text(87.2, yy, "→", ha="center", va="center", fontsize=B_SIZE, zorder=5)
        ax.text(101.0, yy, sel, ha="center", va="center", fontsize=B_SIZE, zorder=5,
                style="italic" if name == "Human" else "normal")
    box(ax, 119, 71, 140, 95, SCORE, "NAVSIM\nPDM scorer", None)
    ax.texts[-1].set_position((129.5, 89.5))
    ax.text(129.5, 79.0, "executed\ntrajectory\n+ every\ncandidate", ha="center", va="center",
            fontsize=B_SIZE, linespacing=1.2, zorder=3)

    block_arrow(ax, (24.8, 112), (29.2, 112), fc=PALETTE["grey_mid"])
    block_arrow(ax, (24.8, 85), (29.2, 85), fc=PALETTE["grey_mid"])
    block_arrow(ax, (50.8, 85), (54.2, 85), fc=to_rgba(PALETTE["blue_secondary"], 0.8))
    block_arrow(ax, (113.8, 83), (118.2, 83), fc=to_rgba(PALETTE["blue_secondary"], 0.8))

    # firewall between the streams (ImmunoStruct's dashed side channel)
    ax.plot([28, 158], [101.6, 101.6], color=PALETTE["red_strong"], lw=2.2, ls=(0, (5, 3)), zorder=1)
    ax.text(151.5, 99.2, "no planner output enters scene selection", ha="right", va="center",
            fontsize=S_SIZE, style="italic", color=PALETTE["red_strong"])

    # --- analyses bus
    names = [("R1", "PDMS by tier\n+ per criterion"), ("R2", "proposal vs\nselection failures"),
             ("R3", "matched control\nby conflict family"), ("R4", "max-yield\nthreshold search"),
             ("R5", "qualitative\naudit, 16 cases")]
    w, gap, x = 29.0, 2.6, 3.0
    for tag, txt in names:
        box(ax, x, 50, x + w, 61, ANAL, None)
        ax.text(x + 1.4, 55.5, tag, ha="left", va="center", fontsize=T_SIZE, fontweight="bold",
                color=ANAL["head"], zorder=3)
        ax.text(x + 7.5, 55.5, txt, ha="left", va="center", fontsize=S_SIZE + 0.5, linespacing=1.15, zorder=3)
        x += w + gap
    ax.plot([17.5, 144.5], [65.5, 65.5], color="black", lw=2.2, zorder=1)
    for xc in [17.5, 49.1, 80.7, 112.3, 143.9]:
        thin_arrow(ax, (xc, 65.5), (xc, 61.9), lw=2.2)
    thin_arrow(ax, (129.5, 70.2), (129.5, 65.5), lw=2.2, style="-")
    ax.text(128.0, 67.9, "scores", ha="right", va="center", fontsize=S_SIZE)
    thin_arrow(ax, (154.5, 103.2), (154.5, 65.5), lw=2.2, style="-")
    ax.plot([144.5, 154.5], [65.5, 65.5], color="black", lw=2.2)
    ax.text(153.5, 80, "scene\nlabels", ha="right", va="center", fontsize=S_SIZE)
    ax.text(3, 66.8, "Analyses: 95% CIs from a log bootstrap (136 logs, 2,000 resamples)",
            fontsize=S_SIZE, va="bottom", color=PALETTE["grey_dark"])


def panel_b(ax, n_sel, n_prop):
    panel_letter(ax, 0, 46.5, "b")
    ax.text(5.5, 44.8, "Failure attribution", fontsize=T_SIZE, fontweight="bold", va="center")
    box(ax, 4, 32.5, 40, 40.5, SCORE, "Executed strictly safe?", "NC = 1, DAC = 1, TTC = 1",
        title_dy=2.4, title_size=B_SIZE + 1, body_size=S_SIZE)
    box(ax, 44, 34.2, 51.5, 38.8, GOOD, "safe", None, title_size=B_SIZE, pad=0.4)
    thin_arrow(ax, (40.7, 36.5), (43.3, 36.5), lw=2)
    ax.text(42.0, 37.4, "yes", fontsize=S_SIZE - 1, ha="center", va="bottom")
    thin_arrow(ax, (22, 31.8), (22, 28.3), lw=2)
    ax.text(23.0, 30.0, "no", fontsize=S_SIZE - 1, va="center")
    box(ax, 4, 19.5, 40, 27.5, SCORE, "Any candidate strictly safe?", "all re-scored in hindsight (oracle)",
        title_dy=2.4, title_size=B_SIZE + 1, body_size=S_SIZE)
    thin_arrow(ax, (12.5, 18.8), (12.5, 13.3), lw=2)
    ax.text(13.5, 16.1, "no", fontsize=S_SIZE - 1, va="center")
    thin_arrow(ax, (33.5, 18.8), (33.5, 13.3), lw=2)
    ax.text(34.5, 16.1, "yes", fontsize=S_SIZE - 1, va="center")
    box(ax, 3, 3, 22, 12.5, BAD, "Proposal\nfailure", None, title_size=B_SIZE + 1)
    box(ax, 25, 3, 44, 12.5, BAD, "Selection\nfailure", None, title_size=B_SIZE + 1)
    # counts from failures.csv: Drive-JEPA, WoTE, DiffusionDrive strict failures, v2 moderate
    tot = n_sel + n_prop
    ax.text(12.5, 1.3, f"{n_prop} of {tot}", ha="center", va="top", fontsize=B_SIZE, fontweight="bold",
            color=BAD["head"])
    ax.text(34.5, 1.3, f"{n_sel} of {tot} ({100 * n_sel / tot:.0f}%)", ha="center", va="top",
            fontsize=B_SIZE, fontweight="bold", color=BAD["head"])


def panel_c(ax):
    panel_letter(ax, 55, 46.5, "c")
    ax.text(60.5, 44.8, "A typical selection failure", fontsize=T_SIZE, fontweight="bold", va="center")
    # lane
    ax.add_patch(Rectangle((72, -1), 20, 42, fc="#EDEDED", ec="none", zorder=0))
    for xl in [72, 92]:
        ax.plot([xl, xl], [-1, 41], color=PALETTE["grey_mid"], lw=2)
    ax.plot([82, 82], [-1, 41], color="white", lw=2.5, ls=(0, (4, 4)))
    # lead vehicle and ego
    ax.add_patch(FancyBboxPatch((78.8, 33), 6.4, 6.5, boxstyle="round,pad=0.1,rounding_size=0.8",
                                fc=to_rgba(PALETTE["blue_secondary"], 0.85), ec="black", lw=1.5, zorder=5))
    ax.text(82.0, 36.25, "lead", ha="center", va="center", fontsize=S_SIZE - 1, color="white",
            fontweight="bold", zorder=6)
    ax.add_patch(FancyBboxPatch((79.6, 1.0), 4.8, 6.5, boxstyle="round,pad=0.1,rounding_size=0.8",
                                fc=PALETTE["grey_dark"], ec="black", lw=1.5, zorder=5))
    ax.text(82.0, 4.25, "ego", ha="center", va="center", fontsize=S_SIZE - 1, color="white",
            fontweight="bold", zorder=6)
    # candidate fan (schematic)
    t = np.linspace(0, 1, 40)
    rng = np.random.default_rng(3)
    for dx, L in zip(rng.uniform(-8, 2.5, 9), rng.uniform(14, 27, 9)):
        ax.plot(82.0 + dx * t ** 2, 8 + L * t, color=PALETTE["neutral"], lw=2.2, zorder=3)
    ax.plot(80.9 + 0 * t, 8 + 18.5 * t, color=PALETTE["blue_main"], lw=3.4, ls=(0, (3, 1.6)), zorder=4)
    ax.plot(82.2 + 0 * t, 8 + 24.4 * t, color=PALETTE["red_strong"], lw=3.4, zorder=4, alpha=0.9)
    ax.plot([82.2], [32.4], marker="o", ms=8, color=PALETTE["red_strong"], zorder=6)
    ax.plot([80.9], [26.5], marker="o", ms=8, color=PALETTE["blue_main"], zorder=6)
    ax.annotate("executed, rank 1\nTTC violation", xy=(82.8, 31.5), xytext=(93.0, 28.2), fontsize=S_SIZE,
                color=PALETTE["red_strong"], fontweight="bold", va="center",
                arrowprops=dict(arrowstyle="-", lw=1.4, color=PALETTE["red_strong"]))
    ax.annotate("strictly safe,\nrank 2–3", xy=(81.5, 25.0), xytext=(93.0, 19.5), fontsize=S_SIZE,
                color=PALETTE["blue_main"], fontweight="bold", va="center",
                arrowprops=dict(arrowstyle="-", lw=1.4, color=PALETTE["blue_main"]))
    ax.text(93.0, 11.5, "other\ncandidates", fontsize=S_SIZE, color=PALETTE["grey_mid"], va="center")
    ax.text(57.5, 39.0, "same path,\ndrives\nfurther", fontsize=B_SIZE, fontweight="bold", va="top",
            linespacing=1.15)
    ax.text(57.5, 25.0, "69% of\nselection\nfailures\n\nmedian\n+1.4 m", fontsize=S_SIZE, va="top",
            linespacing=1.15, color=PALETTE["grey_black"])


def panel_d(ax):
    panel_letter(ax, 110, 46.5, "d")
    ax.text(115.5, 44.8, "Matched control", fontsize=T_SIZE, fontweight="bold", va="center")
    box(ax, 121, 35.5, 149, 41, BAD, "critical scene", None, title_size=B_SIZE + 1)
    xs = [114, 128, 142]
    for x0 in xs:
        box(ax, x0, 24.5, x0 + 10, 29.5, MINE, "control", None, title_size=S_SIZE, pad=0.4)
        thin_arrow(ax, (135, 34.8), (x0 + 5, 30.2), lw=1.8)
    ax.text(135, 22.2, "same city and intersection status", ha="center", fontsize=S_SIZE, va="center")
    ax.text(135, 19.6, "speed, density within 0.25 SD", ha="center", fontsize=S_SIZE, va="center")
    block_arrow(ax, (135, 17.8), (135, 13.4), fc=to_rgba(PALETTE["violet"], 0.6))
    box(ax, 113, 3, 157, 12.2, ANAL, "critical − matched, per planner",
        "291 of 302 matched, |SMD| ≤ 0.01", title_dy=2.4, title_size=B_SIZE + 1, body_size=S_SIZE)


def main():
    apply_publication_style(FigureStyle(font_size=16, axes_linewidth=2.5))
    f = pd.read_csv(QA / "failures.csv")
    n_sel = int((f.attribution == "selection").sum())
    n_prop = int((f.attribution == "proposal").sum())

    fig = plt.figure(figsize=(16, 13.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1, 159)
    ax.set_ylim(-4, 130)
    ax.set_aspect("equal")
    ax.set_axis_off()
    panel_a(ax)
    ax.plot([0, 158], [48.4, 48.4], color=PALETTE["neutral"], lw=1.5)
    panel_b(ax, n_sel, n_prop)
    panel_c(ax)
    panel_d(ax)
    finalize_figure(fig, OUT / "fig1_study_design", pad=None)


if __name__ == "__main__":
    main()
