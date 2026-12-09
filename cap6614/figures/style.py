"""House style for the v2 report figures.

Implements the contract in figures4papers/scientific-figure-making/references/api.md
(PALETTE, FigureStyle, apply_publication_style, finalize_figure) and the rules in
design-theory.md: Helvetica-class sans font, top/right spines off, frameless
legends, black bar edges, hatch for print-safe subtypes, tight_layout(pad=2),
300 dpi PNG + vector PDF.

Nimbus Sans is the URW metric clone of Helvetica and is what the cluster has,
so it stands in for the repo's `font.family = 'helvetica'`.
"""
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as path_effects

# Result folders written by the analysis scripts (env.sh sets CAP_ROOT / XP_ROOT; defaults follow the repo layout).
_REPO = Path(__file__).resolve().parents[2]
CAP_ROOT = Path(os.environ.get("CAP_ROOT", _REPO / "cap6614"))
XP_ROOT = Path(os.environ.get("XP_ROOT", _REPO / "cross_paradigm"))
V2 = XP_ROOT / "results/v2_eval"
PM = XP_ROOT / "results/proposal_metrics"
MC = XP_ROOT / "results/matched_control"
QA = CAP_ROOT / "results/qualitative_audit"
OUT = Path(__file__).resolve().parent / "figures"

# api.md PALETTE (verbatim) + the neutral greys listed in design-theory.md §3
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "highlight": "#FFD700",
    "teal": "#42949E", "violet": "#9A4D8E",
    "grey_mid": "#767676", "grey_dark": "#4D4D4D", "grey_black": "#272727",
    "yellow_1": "#FFF6CC",  # Brainteaser light gold
}

# One colour per planner, kept identical in every figure (design-theory §4:
# "consistency over embellishment"). Order follows api.md DEFAULT_COLORS.
PLANNERS = ["Drive-JEPA", "WoTE", "DiffusionDrive", "AutoVLA"]
PLANNER_COLORS = {
    "Drive-JEPA": PALETTE["blue_main"],
    "WoTE": PALETTE["red_strong"],
    "DiffusionDrive": PALETTE["teal"],
    "AutoVLA": PALETTE["violet"],
    "Human": PALETTE["neutral"],
}
PLANNER_LABELS = {"Human": "Human (logged)"}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2.5
    use_tex: bool = False
    font_family: tuple = ("Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans", "sans-serif")


def apply_publication_style(style: FigureStyle = None):
    style = style or FigureStyle()
    plt.rcParams.update({
        "font.family": list(style.font_family),
        "font.size": style.font_size,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": style.axes_linewidth,
        "xtick.major.width": style.axes_linewidth * 0.6,
        "ytick.major.width": style.axes_linewidth * 0.6,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "text.usetex": style.use_tex,
        "mathtext.fontset": "custom",
        "mathtext.rm": style.font_family[0],
        "mathtext.bf": style.font_family[0] + ":bold",
    })


def finalize_figure(fig, out_path, formats=("png", "pdf"), dpi=300, close=True, pad=2):
    """tight_layout(pad=2) + save each format; returns saved paths.

    pad=None skips tight_layout (for hand-placed GridSpec layouts) and instead
    saves with bbox_inches='tight' and a small pad_inches, the repo's other
    export path for edge-to-edge composites (design-theory.md §2).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if pad is not None:
        fig.tight_layout(pad=pad)
    else:
        extra = dict(bbox_inches="tight", pad_inches=0.15)
    saved = []
    for fmt in formats:
        p = out_path.with_suffix("." + fmt)
        fig.savefig(p, dpi=dpi, facecolor="white", **extra)
        saved.append(p)
    if close:
        plt.close(fig)
    return saved


def gold_label(ax, x, y, text, fontsize=14, **kw):
    """Brainteaser in-bar annotation: gold text with a black stroke."""
    return ax.text(x, y, text, color=PALETTE["highlight"], fontsize=fontsize,
                   fontweight="bold",
                   path_effects=[path_effects.Stroke(linewidth=3.5, foreground="black"),
                                 path_effects.Normal()], **kw)


def legend_panel(ax, handles, labels, **kw):
    """Dedicated legend axis (common-patterns.md)."""
    ax.set_axis_off()
    kw.setdefault("loc", "center")
    kw.setdefault("frameon", False)
    return ax.legend(handles, labels, **kw)


def signed(v, nd=1):
    """'+1.2' / '−3.4' with a true minus sign, matching matplotlib's tick labels."""
    s = f"{v:+.{nd}f}"
    return s.replace("-", "−")
