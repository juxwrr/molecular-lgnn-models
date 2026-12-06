"""Figure 2: rollout position RMSE vs prediction horizon (steps 1-100) on the held-out test windows.

Lines: mean over seeds of each run's RMSE at that step; bands: min-max across seeds. The ballistic
baseline (constant velocity from the same initial state) is dashed grey. M1 is shown from its best
validation checkpoint, like every model.
"""
import numpy as np
import matplotlib.pyplot as plt

from common import SEEDS, SYSTEM_LABEL, SYSTEMS
from data import rollout, runs, select
from style import FULL, MODEL_STYLE, log_grid, panel_label, pow10, save


def main():
    rows = select(runs(), condition="main", status="completed")
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.5))
    steps = np.arange(1, 101)
    summary = {}
    for ax, system, letter in zip(axes, SYSTEMS, "ABC"):
        starts, ballistic = None, None
        for model in ("M1", "M2", "M6", "M3"):
            curves = []
            for r in select(rows, system=system, model=model):
                d = rollout(r["run"])
                if d is None:
                    continue
                if starts is None:
                    starts, ballistic = d["starts"], np.sqrt(d["ballistic_mse"].mean(axis=0))
                assert np.array_equal(starts, d["starts"]), "runs of one molecule must share test windows"
                curves.append(d["rmse_t"])
            if not curves:
                continue
            c = np.array(curves)
            st = MODEL_STYLE[model]
            ax.plot(steps, c.mean(axis=0), color=st["color"], ls=st["ls"], lw=1.1,
                    label=f"{st['label']} ({len(c)})")
            ax.fill_between(steps, c.min(axis=0), c.max(axis=0), color=st["color"], alpha=.2, lw=0)
            summary[(system, model)] = (c.mean(axis=0)[[15, 99]], len(c))
        if ballistic is not None:
            st = MODEL_STYLE["ballistic"]
            ax.plot(steps, ballistic, color=st["color"], ls=st["ls"], lw=.9, label=st["label"])
        for k in (16, 100):
            ax.axvline(k, color="#777777", ls=":", lw=.7)
        ax.text(17.5, .955, "K = 16", transform=ax.get_xaxis_transform(), fontsize=6.5, color="#555555", va="top")
        ax.set_yscale("log")
        pow10(ax)
        log_grid(ax)
        ax.set_xlim(0, 102)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Prediction step")
        ax.set_title(SYSTEM_LABEL[system])
        panel_label(ax, letter, x=-.2 if letter == "A" else -.12)
    axes[0].set_ylabel("Position RMSE (Å)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, [l.split(" (")[0] for l in labels], loc="upper center", ncol=4, fontsize=7,
               bbox_to_anchor=(.5, 1.08))
    fig.tight_layout()
    save(fig, "fig02_rollout_error")
    for (system, model), (vals, n) in summary.items():
        print(f"{system:8s} {model}: step16 {vals[0]:.4f}  step100 {vals[1]:.3f}  ({n} seeds)")


if __name__ == "__main__":
    main()
