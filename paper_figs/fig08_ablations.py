"""Figure 8: aspirin ablations (main vs known_t vs noise 1e-3 A) for M1-M3 (M1 from its best validation checkpoint)."""
import numpy as np
import matplotlib.pyplot as plt

from common import CONDITIONS
from data import runs, select
from style import FULL, MODEL_STYLE, SHORT, CONDITION_LABEL, log_grid, panel_label, plain_log, save

CONDS = ("main", "known_t", "noise_1e-3")


def main():
    rows = select(runs(), system="aspirin")
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.6))
    rng = np.random.default_rng(2)
    for ax, (key, label), letter in zip(axes, (("k100_A", "K100 RMSE (Å)"), ("force_cos", "Force cosine")), "AB"):
        for m, model in enumerate(("M1", "M2", "M3")):
            st = MODEL_STYLE[model]
            means = []
            for c, cond in enumerate(CONDS):
                x0 = m * 4 + c
                if model not in CONDITIONS[cond]:
                    ax.text(x0, .5, "not run", transform=ax.get_xaxis_transform(), ha="center", fontsize=6,
                            color="#999999", rotation=90)
                    means.append(np.nan)
                    continue
                group = select(rows, condition=cond, model=model)
                done = [r[key] for r in group if r["status"] == "completed"]
                if done:
                    ax.scatter(x0 + rng.uniform(-.12, .12, len(done)), done, s=14, color=st["color"],
                               marker=st["marker"], edgecolors="white" if st["marker"] != "x" else None,
                               linewidths=.5, zorder=3)
                    means.append(np.mean(done))
                else:
                    ax.text(x0, .5, f"failed 0/{len(group)}", transform=ax.get_xaxis_transform(), ha="center",
                            va="center", fontsize=6.5, color=st["color"], rotation=90)
                    means.append(np.nan)
            xs = np.arange(3) + m * 4
            ok = np.isfinite(means)
            ax.plot(xs[ok], np.array(means)[ok], color=st["color"], lw=.6, ls=st["ls"], zorder=2)
        ax.set_xticks([m * 4 + c for m in range(3) for c in range(3)],
                      [CONDITION_LABEL[c] for _ in range(3) for c in CONDS], rotation=40, ha="right", fontsize=7)
        for m, model in enumerate(("M1", "M2", "M3")):
            ax.text(m * 4 + 1, 1.02, SHORT[model], transform=ax.get_xaxis_transform(), ha="center", fontsize=7.5,
                    color=MODEL_STYLE[model]["color"])
        ax.set_xlim(-.7, 10.7)
        ax.set_ylabel(label)
        if key == "k100_A":
            ax.set_yscale("log")
            plain_log(ax, [.2, .3, .5, .7, 1, 1.5])
            log_grid(ax)
        else:
            ax.set_ylim(-.02, 1.02)
            ax.axhline(.9, color="#999999", ls="--", lw=.7)
        panel_label(ax, letter, y=1.08)
    fig.tight_layout()
    save(fig, "fig08_ablations")


if __name__ == "__main__":
    main()
