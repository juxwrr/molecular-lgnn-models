"""Figure style shared by every figure script.

Matches the reference figure the paper's figures follow (a pgfplots-style plot from npj
Quantum Information): Palatino serif text and maths, a full box frame with inward ticks on
all four sides, light grey horizontal grid lines (at every log tick on log axes), powers-of-ten
labels on log axes that span two decades or more, saturated red / green / blue lines with
black for references, and a thin framed legend.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import (FixedLocator, FuncFormatter, LogFormatterMathtext, LogLocator,  # noqa: E402
                               NullFormatter, NullLocator)

from common import FIGURES  # noqa: E402

FULL, SINGLE = 6.5, 3.2  # inches: 468 pt text width, single panel

# Palatino from the Windows font folder (WSL sees it under /mnt/c); DejaVu Serif otherwise.
for folder in (Path("/mnt/c/Windows/Fonts"), Path("C:/Windows/Fonts")):
    for name in ("pala.ttf", "palai.ttf", "palab.ttf", "palabi.ttf"):
        if (folder / name).exists():
            font_manager.fontManager.addfont(str(folder / name))
SERIF = "Palatino Linotype" if any(f.name == "Palatino Linotype" for f in font_manager.fontManager.ttflist) \
    else "DejaVu Serif"

plt.rcParams.update({
    "font.family": "serif", "font.serif": [SERIF, "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": SERIF, "mathtext.it": f"{SERIF}:italic",
    "mathtext.bf": f"{SERIF}:bold", "mathtext.sf": SERIF,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    # full box, inward ticks on every side
    "axes.linewidth": .7, "axes.edgecolor": "black",
    "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 2, "ytick.minor.size": 2,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.minor.width": .45, "ytick.minor.width": .45,
    "xtick.major.pad": 4, "ytick.major.pad": 4,
    # thin square-cornered legend box
    "legend.frameon": True, "legend.fancybox": False, "legend.framealpha": 1, "legend.edgecolor": "0.35",
    "legend.borderpad": .45, "legend.handlelength": 2.2, "legend.labelspacing": .35,
    "patch.linewidth": .6,
    # horizontal grid lines on every plot, behind the data
    "axes.grid": True, "axes.grid.axis": "y", "axes.grid.which": "both", "axes.axisbelow": True,
    "grid.color": "#D4D4D4", "grid.linewidth": .45,
    "savefig.dpi": 300, "figure.dpi": 100,
    "lines.linewidth": 1.3, "lines.markersize": 4,
})

RED, GREEN, BLUE, MAGENTA = "#F01414", "#14C814", "#1414F0", "#C814C8"
MODEL_STYLE = {
    "M3": dict(color=RED, ls="-", marker="o", label="Angle-aware LGNN"),
    "M6": dict(color=BLUE, ls="-", marker="s", label="GNS"),
    "M2": dict(color=GREEN, ls="-", marker="^", label="Decoupled LNN"),
    "M1": dict(color=MAGENTA, ls=":", marker="x", label="Plain LNN"),
    "DFT": dict(color="black", ls="-", marker=None, label="DFT reference"),
    "ballistic": dict(color="black", ls="--", marker=None, label="Ballistic baseline"),
}
SHORT = {"M1": "Plain\nLNN", "M2": "Decoupled\nLNN", "M3": "Angle-aware\nLGNN", "M6": "GNS"}
ELEMENT_COLOR = {"H": "#BBBBBB", "C": "#444444", "N": "#56B4E9", "O": "#E69F00"}
CONDITION_LABEL = {"main": "Main", "known_t": "Known kinetic energy", "noise_1e-3": "Noise $10^{-3}$ Å"}
GRID = dict(color="#D4D4D4", lw=.45)


def panel_label(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def log_grid(ax, axis="y"):
    """Light grey grid lines across the plot at every tick (major and, on log axes, minor)."""
    ax.grid(True, which="both", axis=axis, **GRID)
    ax.set_axisbelow(True)


def pow10(ax, axis="y"):
    """Log axis labelled 10^n, with minor ticks (and grid lines) at 2-9 x 10^n."""
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(LogLocator(base=10, numticks=12))
    target.set_major_formatter(LogFormatterMathtext())
    target.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=12))
    target.set_minor_formatter(NullFormatter())


def plain_log(ax, ticks, axis="y"):
    """Log axis spanning less than two decades: plain-number labels (0.3, 1, 2)."""
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(FixedLocator(ticks))
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    target.set_minor_locator(NullLocator())
    target.set_minor_formatter(NullFormatter())


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGURES / f"{name}.png")
