"""Figures 1-5 of the Physica Scripta version (Physica_Scripta/figure1.pdf ... figure5.pdf).

Same plots and data as the Physical Review E figures (fig02_rollout.py and pre_figs.py), rebuilt for IOP's
figure guidance (publishingsupport.iopscience.iop.org, Physica Scripta author guidelines, read 2026-12-10):
  * width 15 cm, IOP's size for a large figure, included at scale 1.0 (\\includegraphics[width=\\textwidth]
    in iopjournal.cls, whose text width is 153 mm), so the sizes below are the printed sizes;
  * text 8 pt or larger at that size ("Aim for text sizes of 8 to 12 pt at the final figure size");
  * Times text and maths: fonts "restricted to the standard font families (Times, Helvetica, Courier or Symbol)";
  * vector PDF, IOP's preferred format.
The PRE versions (Palatino, 17.9 cm) are not touched.

Run from WSL (see the WSL thread-limit note):
  OMP_NUM_THREADS=2 python paper_figs/ps_figs.py [rollout parity masses ident seeds]
"""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import style  # noqa: E402

WIDTH_IN = 15 / 2.54
MIN_PT = 8.0
OUT = Path(__file__).resolve().parent.parent / "Physica_Scripta"
NAMES = {"fig02_rollout_error": "figure1", "fig5": "figure2", "fig6": "figure3", "fig9": "figure4", "fig3": "figure5"}

for folder in (Path("/mnt/c/Windows/Fonts"), Path("C:/Windows/Fonts")):
    for name in ("times.ttf", "timesi.ttf", "timesbd.ttf", "timesbi.ttf"):
        if (folder / name).exists():
            font_manager.fontManager.addfont(str(folder / name))
assert any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist), "Times New Roman not found"

style.FULL = WIDTH_IN          # read by fig02_rollout at import
import fig02_rollout  # noqa: E402
import pre_figs  # noqa: E402  (updates rcParams sizes on import)

TIMES = {"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "custom",
         "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic",
         "mathtext.bf": "Times New Roman:bold", "mathtext.sf": "Times New Roman", "pdf.fonttype": 42}
plt.rcParams.update(TIMES)
pre_figs.FULLW = WIDTH_IN
pre_figs.MIN_PT = MIN_PT


def save(fig, name):
    if name == "fig3":
        # Per-seed figure: at 14.8 cm the y labels of the middle and right columns run into the panels to
        # their left. Each row shares one quantity, so only the left column keeps its label.
        x0 = min(ax.get_position().x0 for ax in fig.axes if ax.get_ylabel())
        for ax in fig.axes:
            if ax.get_ylabel() and ax.get_position().x0 > x0 + 1e-3:
                ax.set_ylabel("")
    for t in fig.findobj(Text):
        if t.get_text():
            if "Ac-Ala3-NHMe" in t.get_text():  # subscript the 3, as in figure 1 and the text
                t.set_text(t.get_text().replace("Ac-Ala3-NHMe", "Ac-Ala$_3$-NHMe"))
            t.set_fontname("Times New Roman")
            if t.get_fontsize() < MIN_PT:
                t.set_fontsize(MIN_PT)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{NAMES[name]}.pdf"
    fig.savefig(path, bbox_inches="tight")
    preview = os.environ.get("PS_PREVIEW_DIR")  # optional PNG previews for checking, kept out of the submission
    if preview:
        fig.savefig(Path(preview) / f"{NAMES[name]}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", path, flush=True)


fig02_rollout.save = save
pre_figs.save = save


def rollout():
    """Figure 1, laid out as the PRE rollout figure: framed legend above the panels, bold (a)-(c) labels."""
    import numpy as np
    from common import SYSTEM_LABEL, SYSTEMS
    from data import rollout as load_rollout, runs, select
    from style import MODEL_STYLE, log_grid, pow10

    rows = select(runs(), condition="main", status="completed")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.55))
    steps = np.arange(1, 101)
    for ax, system, letter in zip(axes, SYSTEMS, "abc"):
        ballistic = None
        for model in ("M1", "M2", "M6", "M3"):
            curves = []
            for r in select(rows, system=system, model=model):
                d = load_rollout(r["run"])
                if d is None:
                    continue
                if ballistic is None:
                    ballistic = np.sqrt(d["ballistic_mse"].mean(axis=0))
                curves.append(d["rmse_t"])
            if not curves:
                continue
            c = np.array(curves)
            st = MODEL_STYLE[model]
            ax.plot(steps, c.mean(axis=0), color=st["color"], ls=st["ls"], lw=1.1, label=st["label"])
            ax.fill_between(steps, c.min(axis=0), c.max(axis=0), color=st["color"], alpha=.2, lw=0)
        st = MODEL_STYLE["ballistic"]
        ax.plot(steps, ballistic, color="black", ls="--", lw=.9, label=st["label"])
        for k in (16, 100):
            ax.axvline(k, color="#777777", ls=":", lw=.7)
        ax.text(18, .955, "K = 16", transform=ax.get_xaxis_transform(), fontsize=MIN_PT, color="#555555", va="top")
        ax.set_yscale("log")
        pow10(ax)
        log_grid(ax)
        ax.set_xlim(0, 102)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Prediction step")
        ax.set_title(SYSTEM_LABEL[system].replace("Ala3", "Ala$_3$"))
        pre_figs.label(ax, letter, x=-.2 if letter == "a" else -.14)
    axes[0].set_ylabel("Position RMSE (Å)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(.5, 1.0), frameon=True)
    fig.tight_layout()
    save(fig, "fig02_rollout_error")


JOBS = {"rollout": rollout, "parity": pre_figs.parity, "masses": pre_figs.masses,
        "ident": pre_figs.ident, "seeds": pre_figs.seeds}

# Figure width in cm per job, chosen so the saved (tight) PDF is at most the 153 mm text width and can be
# included at its natural size: the legend and labels add a few millimetres outside the axes.
WIDTH_CM = {"rollout": 15.0, "masses": 14.8, "ident": 14.2, "seeds": 14.8}

if __name__ == "__main__":
    for job in sys.argv[1:] or list(JOBS):
        if job in WIDTH_CM:
            pre_figs.FULLW = WIDTH_CM[job] / 2.54
        JOBS[job]()
