"""Figure 3: seed-level spread of K100 RMSE and force cosine (M1 from its best validation checkpoint)."""
import numpy as np
import matplotlib.pyplot as plt

from common import SYSTEM_LABEL, SYSTEMS
from data import runs, select
from style import FULL, MODEL_STYLE, SHORT, log_grid, panel_label, plain_log, save

ORDER = ("M1", "M2", "M3", "M6")


def main():
    rows = select(runs(), condition="main")
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 4.3))
    rng = np.random.default_rng(0)
    for col, system in enumerate(SYSTEMS):
        for row, (key, label) in enumerate((("k100_A", "K100 RMSE (Å)"), ("force_cos", "Force cosine"))):
            ax = axes[row, col]
            for i, model in enumerate(ORDER):
                group = select(rows, system=system, model=model)
                done = [r[key] for r in group if r["status"] == "completed"]
                st = MODEL_STYLE[model]
                if done:
                    x = i + rng.uniform(-.12, .12, len(done))
                    ax.scatter(x, done, s=14, color=st["color"], marker=st["marker"], zorder=3, linewidths=.6,
                               edgecolors="white" if st["marker"] != "x" else None)
                    ax.hlines(np.mean(done), i - .28, i + .28, color=st["color"], lw=1.2, zorder=2)
                else:
                    ax.text(i, .5, f"failed\n0/{len(group)}", transform=ax.get_xaxis_transform(), ha="center",
                            va="center", fontsize=7, color=st["color"])
            if key == "k100_A":
                ax.set_yscale("log")
                plain_log(ax, [.2, .3, .4, .6, .8, 1, 1.5, 2, 3])
                log_grid(ax)
            else:
                ax.axhline(.9, color="#999999", ls="--", lw=.7)
                ax.set_ylim(-.02, 1.02)
                if col == 0:
                    ax.text(1.0, .885, "0.90 target", fontsize=6.5, color="#777777", va="top", ha="center")
            ax.set_xticks(range(len(ORDER)), [MODEL_STYLE[m]["label"] for m in ORDER], fontsize=6.5, rotation=30,
                          ha="right", rotation_mode="anchor")
            ax.set_xlim(-.6, len(ORDER) - .4)
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(SYSTEM_LABEL[system])
            panel_label(ax, "ABCDEF"[row * 3 + col], x=-.2)
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig03_seed_spread")


if __name__ == "__main__":
    main()
