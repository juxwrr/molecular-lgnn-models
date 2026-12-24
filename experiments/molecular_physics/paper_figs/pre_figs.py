"""Figures 3-7 and 9 of the Physical Review E version (pre_paper/figures), restyled to match the rollout
figure (fig2.pdf) and the trajectory figure (fig4.pdf), which stay as they are.

Shared look (style.py): Palatino text and maths, full box with inward ticks, light grey grid, "(a)" panel
labels, a thin framed legend above the panels, and one colour and marker per model across the paper
(plain LNN magenta x, decoupled LNN green triangle, GNS blue square, angle-aware LGNN red circle).

Changes from the PRA figures:
  * every figure is built at its printed size (scale 1.0), so the text is at least MIN_PT = 8.3 pt
    (capitals of 2.0 mm, the APS minimum) without enlarging it afterwards;
  * no rotated tick labels: the models are named in a legend, the conditions on horizontal tick labels;
  * filled markers only (no small open symbols), no hatching;
  * the force-parity density maps use each model's own colour, and the axes are shared (-100..100).

  python paper_figs/pre_figs.py [parity masses seeds variants ident]
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import style  # noqa: E402
from style import GRID, MODEL_STYLE, RED, log_grid, plain_log, pow10  # noqa: E402
from common import SYSTEM_LABEL, SYSTEMS, CONDITIONS  # noqa: E402
from data import mean_sd, rollout, runs, select  # noqa: E402

MIN_PT = 8.3
FULLW = 7.06  # inches: REVTeX reprint text width, so \includegraphics[width=\textwidth] is scale 1.0
OUT = Path(__file__).resolve().parent.parent / "pre_paper" / "figures"
UNIT = "kcal mol$^{-1}$ Å$^{-1}$"

plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "pdf.fonttype": 42,
                     "lines.markersize": 5, "legend.handlelength": 2.0})


def label(ax, letter, x=-.16, y=1.03, inside=False):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            va="top" if inside else "bottom", ha="left")


def save(fig, name):
    for t in fig.findobj(Text):
        if t.get_text() and t.get_fontsize() < MIN_PT:
            t.set_fontsize(MIN_PT)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=600)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf", flush=True)


def handle(model):
    st = MODEL_STYLE[model]
    return Line2D([], [], color=st["color"], marker=st["marker"], ls="none", ms=6.5,
                  mew=1.1 if st["marker"] == "x" else .5, mec="white" if st["marker"] != "x" else st["color"],
                  label=st["label"])


def model_legend(fig, models, y=1.0, ncol=None):
    fig.legend(handles=[handle(m) for m in models], loc="upper center", ncol=ncol or len(models),
               bbox_to_anchor=(.5, y), columnspacing=1.8, handletextpad=.5)


def strip(ax, x, vals, model, rng, spread=.1, bar=None, s=26):
    """Seed values of one model as jittered filled markers, with the mean as a short bar."""
    st, vals = MODEL_STYLE[model], np.asarray(vals, float)
    xs = x + rng.uniform(-spread, spread, len(vals))
    if st["marker"] == "x":
        ax.scatter(xs, vals, s=s * 1.2, color=st["color"], marker="x", linewidths=1.1, zorder=3)
    else:
        ax.scatter(xs, vals, s=s, color=st["color"], marker=st["marker"], edgecolors="white", linewidths=.5,
                   zorder=3)
    if bar:
        ax.hlines(vals.mean(), x - bar, x + bar, color=st["color"], lw=1.6, zorder=2)


def mix(color, f, to=(1, 1, 1)):
    return tuple((1 - f) * c + f * t for c, t in zip(to_rgb(color), to))


# ------------------------------------------------------------------------------------------ Fig. 3 (parity)
def parity():
    rows = select(runs(), condition="main", status="completed")
    models = ("M3", "M2", "M6")
    lim = 100
    fig, axes = plt.subplots(3, 3, figsize=(5.4, 5.55), sharex=True, sharey=True,
                             gridspec_kw=dict(hspace=.07, wspace=.07, left=.115, right=.99, top=.95, bottom=.08))
    for i, model in enumerate(models):
        st = MODEL_STYLE[model]
        cmap = LinearSegmentedColormap.from_list(model, [mix(st["color"], .86), mix(st["color"], .45), st["color"],
                                                         mix(st["color"], .5, (0, 0, 0))])
        for j, system in enumerate(SYSTEMS):
            ax = axes[i, j]
            group = select(rows, system=system, model=model)
            pred, true = [], []
            for r in group:
                d = rollout(r["run"])
                if d is not None:
                    pred.append(d["pred_forces"].ravel())
                    true.append(d["true_forces"].ravel())
            pred, true = np.concatenate(pred), np.concatenate(true)
            ax.hexbin(true, pred, gridsize=48, extent=(-lim, lim, -lim, lim), bins="log", mincnt=1, cmap=cmap,
                      linewidths=0, zorder=1)
            ax.plot([-lim, lim], [-lim, lim], color="black", lw=.8, ls="--", zorder=2)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.set_xticks([-50, 0, 50])
            ax.set_yticks([-50, 0, 50])
            ax.grid(True, axis="both", **GRID)
            cos, _ = mean_sd([r["force_cos"] for r in group])
            mae, _ = mean_sd([r["force_mae"] for r in group])
            outside = np.mean((np.abs(pred) > lim) | (np.abs(true) > lim))
            ax.text(.05, .82, f"cos {cos:.3f}\nMAE {mae:.1f}" + (f"\n{100 * outside:.1f}% off scale" if outside > .001 else ""),
                    transform=ax.transAxes, va="top", fontsize=8.5, linespacing=1.25, zorder=4,
                    bbox=dict(boxstyle="square,pad=.2", fc="white", ec="none", alpha=.8))
            ax.text(.96, .04, st["label"], transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                    color=mix(st["color"], .25, (0, 0, 0)), zorder=4,
                    bbox=dict(boxstyle="square,pad=.2", fc="white", ec="none", alpha=.8))
            label(ax, "abcdefghi"[i * 3 + j], x=.04, y=.97, inside=True)
            if i == 0:
                ax.set_title(SYSTEM_LABEL[system], pad=4)
    fig.supxlabel(f"DFT force ({UNIT})", fontsize=9.5, y=.0)
    fig.supylabel(f"Predicted force ({UNIT})", fontsize=9.5, x=.015)
    save(fig, "fig5")


# ------------------------------------------------------------------------------------------ Fig. 4 (masses)
def masses():
    rows = select(runs(), condition="main", status="completed")
    fig, axes = plt.subplots(1, 3, figsize=(FULLW, 2.55), sharey=True,
                             gridspec_kw=dict(left=.085, right=.995, top=.76, bottom=.12, wspace=.06))
    rng = np.random.default_rng(1)
    for ax, system, letter in zip(axes, SYSTEMS, "abc"):
        elements = [e for e in ("H", "N", "O") if any(r[f"mass_ratio_{e}"] for r in select(rows, system=system))]
        for j, element in enumerate(elements):
            for dx, model in ((-.2, "M2"), (.2, "M3")):
                vals = [r[f"mass_ratio_{element}"] for r in select(rows, system=system, model=model)
                        if r[f"mass_ratio_{element}"]]
                strip(ax, j + dx, vals, model, rng, spread=.06, s=30)
        ax.axhspan(.9, 1.1, color="#E8E8E8", lw=0, zorder=0)
        ax.axhline(1, color="black", lw=.8, zorder=1)
        ax.set_yscale("log")
        plain_log(ax, [.5, 1, 2, 4, 8])
        ax.set_ylim(.45, 10)
        log_grid(ax)
        ax.set_xticks(range(len(elements)), elements)
        ax.set_xlim(-.6, len(elements) - .4)
        ax.set_title(SYSTEM_LABEL[system], pad=4)
        label(ax, letter, x=-.27 if letter == "a" else -.1)
    axes[0].set_ylabel("Learned / true mass")
    model_legend(fig, ("M2", "M3"), y=1.0)
    save(fig, "fig6")


# ------------------------------------------------------------------------------------------ Fig. 6 (per seed)
def seeds():
    rows = select(runs(), condition="main")
    order = ("M1", "M2", "M3", "M6")
    fig, axes = plt.subplots(2, 3, figsize=(FULLW, 4.1),
                             gridspec_kw=dict(left=.085, right=.995, top=.87, bottom=.04, hspace=.16, wspace=.28))
    rng = np.random.default_rng(0)
    for col, system in enumerate(SYSTEMS):
        for row, (key, ylab) in enumerate((("k100_A", "K100 RMSE (Å)"), ("force_cos", "Force cosine"))):
            ax = axes[row, col]
            for i, model in enumerate(order):
                done = [r[key] for r in select(rows, system=system, model=model) if r["status"] == "completed"]
                if done:
                    strip(ax, i, done, model, rng, spread=.12, bar=.3)
            if key == "k100_A":
                ax.set_yscale("log")
                plain_log(ax, [.2, .3, .4, .6, .8, 1, 1.5, 2, 3])
                log_grid(ax)
            else:
                ax.axhline(.9, color="#777777", ls="--", lw=.8, zorder=1)
                ax.set_ylim(-.04, 1.04)
                ax.set_yticks([0, .25, .5, .75, 1])
                if col == 0:
                    ax.text(1.5, .865, "0.90 target", fontsize=8.5, color="#555555", va="top", ha="center")
            ax.set_xticks([])
            ax.set_xlim(-.6, len(order) - .4)
            if col == 0:
                ax.set_ylabel(ylab)
            else:
                ax.set_ylabel(ylab)
            if row == 0:
                ax.set_title(SYSTEM_LABEL[system], pad=4)
            label(ax, "abcdef"[row * 3 + col], x=-.3 if col == 0 else -.28)
    model_legend(fig, order, y=1.0)
    save(fig, "fig3")


# ------------------------------------------------------------------------------------------ Fig. 7 (variants)
def variants():
    rows = select(runs(), system="aspirin")
    conds = ("main", "known_t", "noise_1e-3")
    names = ("Main", "Known $T$", "Noisy data")
    models = ("M1", "M2", "M3")
    off = {"M1": -.27, "M2": 0., "M3": .27}
    fig, axes = plt.subplots(1, 2, figsize=(FULLW, 2.75),
                             gridspec_kw=dict(left=.075, right=.995, top=.78, bottom=.13, wspace=.27))
    rng = np.random.default_rng(2)
    for ax, (key, ylab), letter in zip(axes, (("k100_A", "K100 RMSE (Å)"), ("force_cos", "Force cosine")), "ab"):
        for model in models:
            st, xs, ms = MODEL_STYLE[model], [], []
            for c, cond in enumerate(conds):
                if model not in CONDITIONS[cond]:
                    continue
                done = [r[key] for r in select(rows, condition=cond, model=model) if r["status"] == "completed"]
                if done:
                    strip(ax, c + off[model], done, model, rng, spread=.05, bar=.11)
                    xs.append(c + off[model])
                    ms.append(np.mean(done))
            for k in range(len(xs) - 1):  # join the means of neighbouring conditions only
                if round(xs[k + 1] - xs[k]) == 1:
                    ax.plot(xs[k:k + 2], ms[k:k + 2], color=st["color"], lw=.9, ls=st["ls"], zorder=1)
        ax.set_xticks(range(3), names)
        ax.set_xlim(-.55, 2.55)
        ax.set_ylabel(ylab)
        if key == "k100_A":
            ax.set_yscale("log")
            plain_log(ax, [.2, .3, .5, .7, 1, 1.5])
            log_grid(ax)
        else:
            ax.set_ylim(-.04, 1.04)
            ax.set_yticks([0, .25, .5, .75, 1])
            ax.axhline(.9, color="#777777", ls="--", lw=.8, zorder=1)
        label(ax, letter, x=-.2)
    model_legend(fig, models, y=1.0)
    save(fig, "fig7")


# ------------------------------------------------------------------------------------------ Fig. 5 (controlled)
def ident():
    import ident_stats as S

    LABELS = ["C1", "C2", "O", "H1", "H2", "H3", "H4", "H5", "H(O)"]
    GREY, BLUE, ORANGE = "#444444", "#0072B2", "#D55E00"
    SHOW = [("E0_H_species", "E0, species", GREY, "o"), ("E0_H_atom", "E0, per atom", GREY, "^"),
            ("E1_D_species", "E1 (all D), species", BLUE, "D"), ("E2_OD_species", "E2 (OD), species", ORANGE, "s"),
            ("E2_OD_atom", "E2 (OD), per atom", ORANGE, "v")]
    rows, traj, dft = S.load_runs(), S.trajectories(), S.dft_rows()
    fig = plt.figure(figsize=(FULLW, 5.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1, .8], hspace=.34, wspace=.27,
                          left=.075, right=.995, top=.97, bottom=.08)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    # (a) per-atom mass ratios
    x = np.arange(len(LABELS))
    for k, (cell, lab, col, mk) in enumerate(SHOW):
        R = np.array([r["ratio"] for r in S.sel(rows, cell=cell)])
        off = (k - 2) * .17
        for row in R:
            ax_a.plot(x + off, row, mk, color=col, ms=4.2, mec="white", mew=.35, zorder=3)
        ax_a.plot([], [], mk, color=col, ms=5.5, mec="white", mew=.35, label=lab)
    ax_a.axhspan(.9, 1.1, color="#E8E8E8", zorder=0, lw=0)
    ax_a.axhline(1, color="black", lw=.8, zorder=1)
    ax_a.set_xticks(x, LABELS)
    ax_a.set_xlim(-.6, len(LABELS) - .4)
    ax_a.set_ylim(.28, 1.12)
    ax_a.set_yticks([.4, .6, .8, 1.0])
    ax_a.set_ylabel("Effective inertia / true mass")
    ax_a.legend(loc="lower left", ncol=2, borderpad=.4, handletextpad=.3, columnspacing=1.0, labelspacing=.3,
                handlelength=1.0, bbox_to_anchor=(0, 0))
    label(ax_a, "a", x=-.15)

    # (b) mass error against the momentum-balance residual
    order = ["E0_H_species", "E3_gamma_1e-6", "E3_gamma_1e-5", "E3_gamma_1e-4", "E3_gamma_1e-3"]
    res, mean_lgnn, direct = [], [], []
    for cell in order:
        fit = traj[S.CELLS[cell][0]]["direct_fit_species"]
        r = fit["balance_residual_true_masses"]
        e = [z["max_mass_err"] for z in S.sel(rows, cell=cell)]
        ax_b.plot([r] * len(e), e, "o", color=RED, ms=4.5, mec="white", mew=.4, zorder=3)
        res.append(r)
        mean_lgnn.append(np.mean(e))
        direct.append(max(fit["max_relative_error"], 1e-6))
    ax_b.plot(res, mean_lgnn, "-", color=RED, lw=1.0, zorder=2, label="LGNN, MMFF94")
    ax_b.plot(res, direct, "^--", color="black", lw=1.0, ms=5, zorder=3, label="Frame-by-frame fit")
    # PRE review R5: instrumental-variable fit (figdata/ident/direct_fit_estimators.json, lag 3 frames)
    import json
    est = json.loads((Path(__file__).resolve().parent / "figdata/ident/direct_fit_estimators.json").read_text())
    ivfit = [max(est[S.CELLS[c][0]]["iv"]["3"]["max_relative_error"], 1e-6) for c in order]
    ax_b.plot(res, ivfit, "D:", color="#777777", lw=1.0, ms=4.5, zorder=3, label="Bias-corrected fit")
    dres = {"ethanol": 6.5e-5, "aspirin": 6.9e-5, "ac-ala3": 7.8e-3}  # paper Sec. III D (raw DFT data)
    for k, (name, r) in enumerate(dres.items()):
        e = [max(abs(float(z[f"mass_ratio_{el}"]) - 1) for el in "HNO" if z[f"mass_ratio_{el}"] not in ("", None))
             for z in dft if z["system"] == name]
        ax_b.plot([r] * len(e), e, "s", color=RED, ms=4.5, mec="white", mew=.4, zorder=3,
                  label="LGNN, DFT" if k == 0 else None)
    ax_b.annotate("NVE", (res[0], 2.6e-2), (res[0] * 3, 1.5e-1), fontsize=MIN_PT, color="#555555")
    ax_b.annotate(r"$\gamma = 10^{-3}$ fs$^{-1}$", (res[-1], 1.3e-1), (1e-7, 2.4e-1), fontsize=MIN_PT,
                  color="#555555", va="center", arrowprops=dict(arrowstyle="-", lw=.6, color="#555555"))
    ax_b.axhline(.1, color="#777777", ls=":", lw=.9, zorder=1)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(1e-12, 2)
    ax_b.set_ylim(4e-9, .8)
    ax_b.set_xticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
    ax_b.set_yticks([1e-8, 1e-6, 1e-4, 1e-2])
    pow10(ax_b, "x")
    pow10(ax_b, "y")
    ax_b.set_xticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
    ax_b.set_yticks([1e-8, 1e-6, 1e-4, 1e-2])
    ax_b.grid(False, which="minor")
    ax_b.grid(True, which="major", axis="both", **GRID)
    ax_b.set_xlabel("Momentum-balance residual of the data")
    ax_b.set_ylabel("Largest mass error")
    ax_b.legend(loc="lower right", borderpad=.4, handletextpad=.5, labelspacing=.3, handlelength=2.0)
    label(ax_b, "b", x=-.25)

    # (c) per-atom force error on the shared E0 test frames
    data = {r["run"]: S.regen(r["run"]) for r in rows}
    cells = [("E0_H_species", "E0, species", GREY, GREY), ("E2_OD_species", "E2 (OD), species", ORANGE, ORANGE),
             ("E2_OD_atom", "E2 (OD), per atom", "#F2B98B", ORANGE)]
    w = .26
    for k, (cell, lab, fill, edge) in enumerate(cells):
        per_run = np.array([np.abs(data[r["run"]]["shared_forces"] - data[r["run"]]["shared_true"]).mean(axis=(0, 2))
                            for r in S.sel(rows, cell=cell)])
        ax_c.bar(x + (k - 1) * w, per_run.mean(0), w, color=fill, edgecolor=edge, lw=.8, label=lab, zorder=2)
        for j in range(len(LABELS)):
            ax_c.plot([x[j] + (k - 1) * w] * len(per_run), per_run[:, j], "_", color="black", ms=5, mew=.8, zorder=3)
    ax_c.set_xticks(x, LABELS)
    ax_c.set_xlim(-.6, len(LABELS) - .4)
    ax_c.set_ylabel(f"Force MAE\n({UNIT})")
    ax_c.set_ylim(0, 13.2)
    ax_c.set_yticks([0, 2, 4, 6, 8, 10])
    ax_c.legend(loc="upper center", ncol=3, borderpad=.4, handletextpad=.6, columnspacing=2.0)
    label(ax_c, "c", x=-.075)
    save(fig, "fig9")


TARGETS = {"parity": parity, "masses": masses, "seeds": seeds, "variants": variants, "ident": ident}

if __name__ == "__main__":
    for name in (sys.argv[1:] or TARGETS):
        print("==", name, flush=True)
        TARGETS[name]()
