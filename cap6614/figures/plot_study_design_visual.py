"""A more visual Figure 1 graphical abstract in the figures4papers house style.

The figure preserves the four scientific ideas in the original study-design
figure while replacing text-dense modules with visual metaphors: a log stack,
tracked road users, frozen threshold gauges, candidate trajectory fans, a
scorecard, failure attribution, and matched scene cards.
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import (Arc, Circle, Ellipse, FancyArrowPatch,
                                FancyBboxPatch, Polygon, Rectangle, Wedge)

from style import (PALETTE, PLANNER_COLORS, QA, OUT, FigureStyle,
                   apply_publication_style, finalize_figure)


BLUE = PALETTE["blue_main"]
BLUE2 = PALETTE["blue_secondary"]
GREEN = "#4E8A4F"
GREEN_DARK = "#2F6B30"
RED = PALETTE["red_strong"]
GOLD = "#B08D1A"
PURPLE = PALETTE["violet"]
GREY = PALETTE["grey_mid"]
INK = PALETTE["grey_black"]

STYLES = {
    "data": ("#F2F2F2", GREY),
    "mine": (PALETTE["green_1"], GREEN),
    "plan": (to_rgba(BLUE2, 0.14), BLUE),
    "score": (PALETTE["yellow_1"], GOLD),
    "analysis": (to_rgba(PURPLE, 0.12), PURPLE),
    "bad": (PALETTE["red_1"], RED),
    "good": (PALETTE["green_2"], GREEN),
}


def rounded(ax, xy, wh, kind, radius=1.2, lw=2.2, z=2):
    fc, ec = STYLES[kind]
    p = FancyBboxPatch(xy, *wh, boxstyle=f"round,pad=0.35,rounding_size={radius}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, p0, p1, color=INK, width=2.2, mutation=18, rad=0, z=8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=mutation,
                                 linewidth=width, color=color,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z))


def title(ax, x, y, text, color=INK, size=17, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, fontweight="bold",
            color=color, zorder=10)


def label(ax, x, y, text, color=INK, size=13, ha="center", weight="normal", **kw):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color,
            fontweight=weight, zorder=10, **kw)


def panel_letter(ax, x, y, letter):
    ax.text(x, y, letter, ha="left", va="top", fontsize=31, fontweight="bold", zorder=20)


def database_icon(ax, x, y, scale=1):
    w, h = 7.4*scale, 8.2*scale
    ax.add_patch(Rectangle((x-w/2, y-h/2+1.0*scale), w, h-2*scale,
                           fc="#E8E8E8", ec=GREY, lw=1.8, zorder=4))
    ax.add_patch(Ellipse((x, y+h/2-1*scale), w, 2.1*scale, fc="#F8F8F8", ec=GREY, lw=1.8, zorder=5))
    ax.add_patch(Arc((x, y), w, 2.1*scale, theta1=180, theta2=360, ec=GREY, lw=1.5, zorder=5))
    ax.add_patch(Arc((x, y-h/2+1*scale), w, 2.1*scale, theta1=180, theta2=360, ec=GREY, lw=1.8, zorder=5))


def road_icon(ax, x, y, scale=1):
    ax.add_patch(Rectangle((x-5*scale, y-4.4*scale), 10*scale, 8.8*scale,
                           fc="#E7E7E7", ec=GREY, lw=1.6, zorder=3))
    ax.plot([x, x], [y-4.2*scale, y+4.2*scale], color="white", lw=2.2,
            ls=(0, (3, 2)), zorder=4)
    for dx, dy, c in [(-2.4, -2.2, BLUE2), (2.3, 1.8, RED), (-1.8, 3.0, "#70A65D")]:
        ax.add_patch(FancyBboxPatch((x+(dx-0.9)*scale, y+(dy-1.2)*scale),
                                    1.8*scale, 2.4*scale,
                                    boxstyle=f"round,pad=0.1,rounding_size={0.35*scale}",
                                    fc=c, ec="black", lw=1, zorder=5))
        ax.plot([x+dx*scale, x+dx*scale], [y+(dy-1.5)*scale, y+(dy-3.0)*scale],
                color=c, lw=1.5, alpha=.8, zorder=4)


def snowflake(ax, x, y, r=2.7):
    for a in np.linspace(0, np.pi, 3, endpoint=False):
        dx, dy = r*np.cos(a), r*np.sin(a)
        ax.plot([x-dx, x+dx], [y-dy, y+dy], color=BLUE, lw=1.8, zorder=6)
    ax.add_patch(Circle((x, y), .6, fc="white", ec=BLUE, lw=1.4, zorder=7))


def gauge_icon(ax, x, y, value, color, caption):
    ax.add_patch(Wedge((x, y), 3.3, 0, 180, width=1.0, fc="#E5E5E5", ec="black", lw=1, zorder=4))
    ax.add_patch(Wedge((x, y), 3.3, 180*(1-value), 180, width=1.0, fc=color, ec="black", lw=1, zorder=5))
    a = np.pi*(1-value)
    ax.plot([x, x+2.4*np.cos(a)], [y, y+2.4*np.sin(a)], color="black", lw=1.8, zorder=6)
    ax.add_patch(Circle((x, y), .35, fc="black", zorder=7))
    label(ax, x, y-1.8, caption, size=10.5, weight="bold")


def camera_icon(ax, x, y, scale=1):
    ax.add_patch(FancyBboxPatch((x-3.4*scale, y-2.1*scale), 6.8*scale, 4.2*scale,
                                boxstyle="round,pad=.2,rounding_size=.7",
                                fc=to_rgba(BLUE2, .30), ec=BLUE, lw=1.8, zorder=4))
    ax.add_patch(Circle((x, y), 1.3*scale, fc="white", ec=BLUE, lw=1.7, zorder=5))
    ax.add_patch(Circle((x, y), .55*scale, fc=BLUE2, ec=BLUE, lw=1, zorder=6))
    ax.add_patch(Polygon([[x+3.4*scale, y+1.4*scale], [x+5.2*scale, y+2.2*scale],
                          [x+5.2*scale, y-2.2*scale], [x+3.4*scale, y-1.4*scale]],
                         closed=True, fc=to_rgba(BLUE2, .30), ec=BLUE, lw=1.6, zorder=4))


def trajectory_fan(ax, x, y, scale=1, highlight=RED):
    t = np.linspace(0, 1, 35)
    for dx in [-4, -2.7, -1.2, 1.2, 2.8, 4.2]:
        ax.plot(x+dx*t**2*scale, y+9*t*scale, color=PALETTE["neutral"], lw=2, zorder=4)
    ax.plot(x-.7*t**2*scale, y+7.0*t*scale, color=BLUE, lw=3, ls=(0, (3, 1.6)), zorder=6)
    ax.plot(x+.5*t**2*scale, y+9.1*t*scale, color=highlight, lw=3, zorder=7)
    ax.add_patch(FancyBboxPatch((x-1.6*scale, y-1.0*scale), 3.2*scale, 2.8*scale,
                                boxstyle="round,pad=.1,rounding_size=.45",
                                fc=INK, ec="black", lw=1.2, zorder=8))


def scorecard_icon(ax, x, y):
    ax.add_patch(FancyBboxPatch((x-5, y-5.0), 10, 10,
                                boxstyle="round,pad=.3,rounding_size=1",
                                fc="white", ec=GOLD, lw=2, zorder=4))
    for i, (txt, col) in enumerate([("NC", GREEN), ("DAC", GREEN), ("TTC", RED)]):
        yy = y+2.8-i*2.7
        ax.add_patch(Circle((x-2.9, yy), .7, fc=to_rgba(col, .22), ec=col, lw=1.5, zorder=5))
        if col == GREEN:
            ax.plot([x-3.2, x-2.95, x-2.55], [yy, yy-.3, yy+.35], color=col, lw=1.6, zorder=6)
        else:
            ax.plot([x-3.2, x-2.6], [yy-.3, yy+.3], color=col, lw=1.6, zorder=6)
            ax.plot([x-3.2, x-2.6], [yy+.3, yy-.3], color=col, lw=1.6, zorder=6)
        label(ax, x-.9, yy, txt, ha="left", size=11.5, weight="bold")


def planner_swatch_row(ax, x, y):
    names = ["Drive-JEPA", "WoTE", "DiffusionDrive", "AutoVLA"]
    for i, name in enumerate(names):
        xx = x + (i-1.5)*5.1
        ax.add_patch(Circle((xx, y), .75, fc=PLANNER_COLORS[name], ec="black", lw=1, zorder=7))
        label(ax, xx, y-1.65, ["DJ", "WoTE", "DD", "VLA"][i], size=9.5)


def metric_chip(ax, x, y, text, color, width=9):
    ax.add_patch(FancyBboxPatch((x-width/2, y-1.6), width, 3.2,
                                boxstyle="round,pad=.2,rounding_size=1.2",
                                fc=to_rgba(color, .16), ec=color, lw=1.4, zorder=5))
    label(ax, x, y, text, color=color, size=10.5, weight="bold")


def pipeline_panel(ax):
    panel_letter(ax, 1.0, 99.2, "a")
    title(ax, 7, 96.5, "Planner-independent scene selection", GREEN_DARK, 17, "left")
    label(ax, 7, 93.5, "logged motion defines difficulty before any planner is scored", GREEN_DARK, 11.5, "left")

    # Source card.
    rounded(ax, (3, 67), (19, 22), "data")
    database_icon(ax, 12.5, 80.5, .8)
    title(ax, 12.5, 74.3, "NAVSIM navtest", size=14)
    label(ax, 12.5, 70.3, "12,146 scenes  •  136 logs", size=10.5)

    # Four visual stages.
    cards = [(27, "mine"), (54, "mine"), (81, "plan"), (108, "score")]
    for x, kind in cards:
        rounded(ax, (x, 67), (22, 22), kind)

    road_icon(ax, 38, 80.0, .82)
    title(ax, 38, 71.7, "Mine interactions", GREEN_DARK, 14)
    metric_chip(ax, 32.5, 68.8, "TTC", GREEN, 6)
    metric_chip(ax, 38.0, 68.8, "PET", GREEN, 6)
    metric_chip(ax, 43.5, 68.8, "DRAC", GREEN, 6.5)

    gauge_icon(ax, 59.3, 80.5, .72, RED, "strict")
    gauge_icon(ax, 65.0, 80.5, .50, GOLD, "moderate")
    gauge_icon(ax, 70.7, 80.5, .30, GREEN, "lenient")
    snowflake(ax, 65, 74.2, 2.2)
    title(ax, 65, 70.5, "Freeze thresholds", GREEN_DARK, 14)
    label(ax, 65, 67.9, "published values", GREEN_DARK, 10.5)

    title(ax, 92, 86.4, "Run 4 planners", BLUE, 14)
    camera_icon(ax, 88, 80.8, .72)
    trajectory_fan(ax, 97, 75.2, .72)
    planner_swatch_row(ax, 92, 70.0)

    scorecard_icon(ax, 119, 79.4)
    title(ax, 119, 71.4, "Score every candidate", "#7A5F00", 14)
    label(ax, 119, 68.6, "same NAVSIM scorer", "#7A5F00", 10.5)

    for x0, x1, col in [(22.5, 26.5, GREY), (49.5, 53.5, GREEN),
                        (76.5, 80.5, BLUE), (103.5, 107.5, BLUE)]:
        arrow(ax, (x0, 78), (x1, 78), col, 2.5, 18)

    # Independence firewall.
    ax.plot([24, 130], [92, 92], color=RED, lw=1.8, ls=(0, (5, 3)), zorder=1)
    label(ax, 129, 94.6, "NO PLANNER OUTPUT → SCENE MINING", RED, 10.5, "right", "bold")

    # Results ribbon.
    title(ax, 3, 62.6, "Five views of the same frozen scenes", PURPLE, 14, "left")
    result_cards = [
        ("R1", "Tier gaps", "−1 to −4 PDMS"),
        ("R2", "Failure source", "89% selection"),
        ("R3", "Matched safety", "−7 to −8 points"),
        ("R4", "Threshold search", "1,230 scenes"),
        ("R5", "Visual audit", "16 cases"),
    ]
    for i, (tag, heading, stat) in enumerate(result_cards):
        x = 3 + i*25.4
        rounded(ax, (x, 52), (22.5, 8.2), "analysis", radius=.9, lw=1.8)
        label(ax, x+2, 56.1, tag, PURPLE, 12, "left", "bold")
        label(ax, x+6.1, 57.4, heading, INK, 10.5, "left", "bold")
        label(ax, x+6.1, 54.6, stat, PURPLE, 10.5, "left", "bold")
    arrow(ax, (119, 66.5), (119, 61), PURPLE, 2, 16)


def attribution_panel(ax, n_sel, n_prop):
    panel_letter(ax, 1.0, 47.5, "b")
    title(ax, 6, 45.4, "Where did the failure enter?", size=15, ha="left")

    # Split tree with icons and little text.
    rounded(ax, (4, 34.5), (30, 7.2), "score", radius=.9)
    title(ax, 19, 38.2, "Executed trajectory", "#7A5F00", 13)
    label(ax, 19, 35.7, "NC = DAC = TTC = 1 ?", size=10.5)
    arrow(ax, (19, 34.2), (19, 29.5), INK, 1.8, 15)
    label(ax, 20.3, 31.7, "NO", RED, 9.5, "left", "bold")

    rounded(ax, (4, 23), (30, 6.5), "score", radius=.9)
    title(ax, 19, 26.3, "Any safe candidate?", "#7A5F00", 13)
    label(ax, 19, 23.9, "oracle re-score", size=10)

    arrow(ax, (12, 22.7), (9, 17.7), RED, 1.8, 15, -.12)
    arrow(ax, (26, 22.7), (29, 17.7), RED, 1.8, 15, .12)
    label(ax, 9.8, 20.3, "NO", RED, 9.5, weight="bold")
    label(ax, 28.2, 20.3, "YES", RED, 9.5, weight="bold")

    rounded(ax, (2.5, 7.2), (14, 10), "bad", radius=1)
    trajectory_fan(ax, 9.5, 11.4, .35, RED)
    title(ax, 9.5, 8.4, "Proposal", RED, 12.5)
    label(ax, 9.5, 5.1, f"{n_prop} / {n_sel+n_prop}", RED, 11, weight="bold")

    rounded(ax, (21.5, 7.2), (14, 10), "bad", radius=1)
    ax.add_patch(Circle((28.5, 13.5), 2.2, fc=to_rgba(RED, .16), ec=RED, lw=1.5, zorder=5))
    label(ax, 28.5, 13.5, "#1", RED, 12, weight="bold")
    title(ax, 28.5, 8.4, "Selection", RED, 12.5)
    label(ax, 28.5, 5.1, f"{n_sel} / {n_sel+n_prop}  ({100*n_sel/(n_sel+n_prop):.0f}%)", RED, 11, weight="bold")


def typical_failure_panel(ax):
    panel_letter(ax, 39.5, 47.5, "c")
    title(ax, 44.5, 45.4, "The recurring selection error", size=15, ha="left")

    # Road and cars.
    ax.add_patch(Rectangle((55, 6), 22, 35.5, fc="#E8E8E8", ec=GREY, lw=1.5, zorder=1))
    ax.plot([66, 66], [6, 41.5], color="white", lw=2.6, ls=(0, (4, 3)), zorder=2)
    ax.add_patch(FancyBboxPatch((62.8, 34.3), 6.4, 5.3, boxstyle="round,pad=.1,rounding_size=.65",
                                fc=BLUE2, ec="black", lw=1.4, zorder=8))
    label(ax, 66, 36.9, "lead", "white", 10.5, weight="bold")
    ax.add_patch(FancyBboxPatch((63.4, 7.6), 5.2, 5.2, boxstyle="round,pad=.1,rounding_size=.65",
                                fc=INK, ec="black", lw=1.4, zorder=8))
    label(ax, 66, 10.2, "ego", "white", 10.5, weight="bold")
    t = np.linspace(0, 1, 40)
    for dx in [-7, -4, -2.5, 2.5, 4.5, 7]:
        ax.plot(66+dx*t**2, 13+20*t, color=PALETTE["neutral"], lw=2, zorder=3)
    ax.plot(65.2+0*t, 13+14.5*t, color=BLUE, lw=3.2, ls=(0, (3, 1.5)), zorder=6)
    ax.plot(66.7+0*t, 13+20.5*t, color=RED, lw=3.2, zorder=7)
    ax.add_patch(Circle((66.7, 33.5), .65, fc=RED, zorder=9))
    ax.add_patch(Circle((65.2, 27.5), .65, fc=BLUE, zorder=9))

    arrow(ax, (79, 32.5), (68, 33.5), RED, 1.6, 13)
    label(ax, 80, 34.5, "EXECUTED  #1", RED, 11, "left", "bold")
    label(ax, 80, 31.8, "drives farther → TTC", RED, 10.5, "left")
    arrow(ax, (79, 24.8), (66.2, 27.5), BLUE, 1.6, 13)
    label(ax, 80, 26.7, "SAFE  #2–3", BLUE, 11, "left", "bold")
    label(ax, 80, 24.0, "same path, stops earlier", BLUE, 10.5, "left")

    rounded(ax, (79, 11), (15.5, 8), "analysis", radius=1)
    label(ax, 86.75, 16.4, "69%", PURPLE, 18, weight="bold")
    label(ax, 86.75, 13.0, "same path, farther", INK, 10.5, weight="bold")


def matched_panel(ax):
    panel_letter(ax, 98, 47.5, "d")
    title(ax, 103, 45.4, "Compare like with like", size=15, ha="left")
    rounded(ax, (105, 34), (20, 7), "bad", radius=1)
    road_icon(ax, 110, 37.5, .42)
    title(ax, 118, 37.5, "critical", RED, 12)

    for i, xx in enumerate([101, 112, 123]):
        arrow(ax, (115, 33.7), (xx+4.3, 29.3), GREEN, 1.6, 13, (i-1)*.09)
        rounded(ax, (xx, 23), (8.6, 6), "mine", radius=.8, lw=1.7)
        road_icon(ax, xx+4.3, 26.0, .30)
    label(ax, 115, 20.5, "3 ordinary controls", GREEN_DARK, 11.5, weight="bold")

    metric_chip(ax, 105, 16.7, "city", PURPLE, 7)
    metric_chip(ax, 113, 16.7, "junction", PURPLE, 8)
    metric_chip(ax, 121.5, 16.7, "speed", PURPLE, 7)
    metric_chip(ax, 128.5, 16.7, "density", PURPLE, 7)
    arrow(ax, (115, 14.5), (115, 11.0), PURPLE, 1.8, 15)
    rounded(ax, (101, 5), (28, 6), "analysis", radius=.9)
    title(ax, 115, 8.5, "critical − matched", PURPLE, 12.5)
    label(ax, 115, 6.2, "291 / 302 matched  •  |SMD| ≤ 0.01", size=9.8)


def main():
    apply_publication_style(FigureStyle(font_size=15, axes_linewidth=2.5))
    failures = pd.read_csv(QA / "failures.csv")
    n_sel = int((failures.attribution == "selection").sum())
    n_prop = int((failures.attribution == "proposal").sum())

    fig = plt.figure(figsize=(16, 11.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 132)
    ax.set_ylim(2, 100)
    ax.set_aspect("equal")
    ax.set_axis_off()
    pipeline_panel(ax)
    ax.plot([1, 131], [49.4, 49.4], color=PALETTE["neutral"], lw=1.5)
    attribution_panel(ax, n_sel, n_prop)
    typical_failure_panel(ax)
    matched_panel(ax)
    finalize_figure(fig, OUT / "fig1_study_design_visual", pad=None, dpi=300)


if __name__ == "__main__":
    main()
