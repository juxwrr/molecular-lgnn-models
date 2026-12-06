"""Figure 4 (M3, M6) and Supplementary S1 (M2): DFT vs predicted force components, every seed pooled.

Forces are never trained on. LNN forces are dL/dq in the carbon gauge; GNS forces are its predicted
accelerations times the true masses. Cosine and MAE in each panel are the mean over seeds (Table 2).
"""
import numpy as np
import matplotlib.pyplot as plt

from common import SYSTEM_LABEL, SYSTEMS
from data import mean_sd, rollout, runs, select
from style import FULL, MODEL_STYLE, panel_label, save

UNIT = "kcal mol$^{-1}$ Å$^{-1}$"


def panels(models, name, letters, row_h=2.25):
    rows = select(runs(), condition="main", status="completed")
    fig, axes = plt.subplots(len(models), 3, figsize=(FULL, row_h * len(models) + .2), squeeze=False)
    for i, model in enumerate(models):
        for j, system in enumerate(SYSTEMS):
            ax = axes[i, j]
            group = select(rows, system=system, model=model)
            pred, true = [], []
            for r in group:
                d = rollout(r["run"])
                if d is not None:
                    pred.append(d["pred_forces"].ravel())
                    true.append(d["true_forces"].ravel())
            if not pred:
                ax.set_axis_off()
                continue
            pred, true = np.concatenate(pred), np.concatenate(true)
            lim = np.percentile(np.abs(true), 99.5) * 1.1
            ax.hexbin(true, pred, gridsize=55, extent=(-lim, lim, -lim, lim), bins="log", mincnt=1,
                      cmap="Greys" if model != "M3" else "Oranges", linewidths=0)
            ax.plot([-lim, lim], [-lim, lim], color=MODEL_STYLE[model]["color"], lw=.8)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            cos, _ = mean_sd([r["force_cos"] for r in group])
            mae, _ = mean_sd([r["force_mae"] for r in group])
            outside = np.mean(np.abs(pred) > lim)
            ax.text(.04, .96, f"cos {cos:.3f}\nMAE {mae:.1f}" + (f"\n{100 * outside:.1f}% off scale" if outside > .001 else ""),
                    transform=ax.transAxes, va="top", fontsize=6.5)
            ax.text(.96, .04, MODEL_STYLE[model]["label"], transform=ax.transAxes, ha="right",
                    fontsize=7, color=MODEL_STYLE[model]["color"])
            if i == 0:
                ax.set_title(SYSTEM_LABEL[system])
            if i == len(models) - 1:
                ax.set_xlabel(f"DFT force ({UNIT})", fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"Predicted force ({UNIT})", fontsize=7.5)
            panel_label(ax, letters[i * 3 + j], x=-.22, y=1.1)
    fig.tight_layout()
    save(fig, name)


def main():
    panels(("M3", "M6"), "fig04_force_parity", "ABCDEF")
    panels(("M2",), "figS1_force_parity_m2", "ABC")
    # Paper Figure 5: coupled (angle-aware LGNN) vs decoupled LNN vs GNS, merged from Fig. 4 and S1.
    panels(("M3", "M2", "M6"), "fig05_force_parity_coupling", "ABCDEFGHI", row_h=2.05)


if __name__ == "__main__":
    main()
