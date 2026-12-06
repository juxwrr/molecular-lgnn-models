"""Figure 6: learned atomic masses / true masses, M2 vs M3, every seed (carbon fixed by the gauge)."""
import numpy as np
import matplotlib.pyplot as plt

from common import SYSTEM_LABEL, SYSTEMS
from data import runs, select
from style import FULL, MODEL_STYLE, log_grid, panel_label, plain_log, save


def main():
    rows = select(runs(), condition="main", status="completed")
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.4), sharey=True)
    rng = np.random.default_rng(1)
    for ax, system, letter in zip(axes, SYSTEMS, "ABC"):
        elements = [e for e in ("H", "N", "O") if any(r[f"mass_ratio_{e}"] for r in select(rows, system=system))]
        for j, element in enumerate(elements):
            for dx, model in ((-.18, "M2"), (.18, "M3")):
                vals = [r[f"mass_ratio_{element}"] for r in select(rows, system=system, model=model)
                        if r[f"mass_ratio_{element}"]]
                st = MODEL_STYLE[model]
                ax.scatter(j + dx + rng.uniform(-.05, .05, len(vals)), vals, s=14, color=st["color"],
                           marker=st["marker"], edgecolors="white", linewidths=.5, zorder=3,
                           label=st["label"] if (j == 0 and system == "ethanol") else None)
        ax.axhspan(.9, 1.1, color="#E8E8E8", lw=0, zorder=0)
        ax.axhline(1, color="black", lw=.8)
        ax.set_yscale("log")
        plain_log(ax, [.5, 1, 2, 4, 8])
        ax.set_ylim(.45, 10)
        log_grid(ax)
        ax.set_xticks(range(len(elements)), elements)
        ax.set_xlim(-.6, len(elements) - .4)
        ax.set_title(SYSTEM_LABEL[system])
        panel_label(ax, letter, x=-.12 if letter != "A" else -.3)
    axes[0].set_ylabel("Learned / true mass")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=7.5,
               bbox_to_anchor=(.5, 1.07), handletextpad=.2)
    fig.tight_layout()
    save(fig, "fig06_learned_masses")


if __name__ == "__main__":
    main()
