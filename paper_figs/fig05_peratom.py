"""Figure 5: where the force error sits. Per-atom force cosine, M3 bars (mean over seeds, seed range
as error bars) with M6 as open squares, for aspirin and Ac-Ala3-NHMe; C) per-atom cosine against the
atom's number of covalent neighbours (bonds from the reference geometry, covalent radii x 1.25).
Prints the worst atoms for the Results text.
"""
import json

import numpy as np
import matplotlib.pyplot as plt

from common import ELEMENT, folder
from data import rollout, runs, select
from style import ELEMENT_COLOR, FULL, MODEL_STYLE, panel_label, save

RADIUS = {1: .31, 6: .76, 7: .71, 8: .66}


def bonds(system):
    meta = json.loads((folder(system, "main", "M3", 0) / "config.json").read_text())
    q, z = np.asarray(meta["reference_A"]), np.asarray(meta["species"])
    d = np.linalg.norm(q[:, None] - q[None], axis=-1)
    cut = 1.25 * (np.vectorize(RADIUS.get)(z)[:, None] + np.vectorize(RADIUS.get)(z)[None])
    adj = (d < cut) & ~np.eye(len(z), dtype=bool)
    return z, adj


def per_atom(system, model):
    vals = []
    for r in select(runs(), system=system, condition="main", model=model, status="completed"):
        d = rollout(r["run"])
        if d is not None:
            vals.append(np.nanmean(d["cos_atom"], axis=0))
    return np.array(vals)


def main():
    fig = plt.figure(figsize=(FULL, 4.6))
    gs = fig.add_gridspec(2, 3, width_ratios=(1, 2, 1.05))
    ax_a = fig.add_subplot(gs[0, :2])
    ax_b = fig.add_subplot(gs[1, :2])
    ax_c = fig.add_subplot(gs[:, 2])
    for ax, system, letter in ((ax_a, "aspirin", "A"), (ax_b, "ac-ala3", "B")):
        z, adj = bonds(system)
        m3, m6 = per_atom(system, "M3"), per_atom(system, "M6")
        x = np.arange(len(z))
        mean = m3.mean(axis=0)
        ax.bar(x, mean, color=[ELEMENT_COLOR[ELEMENT[e]] for e in z], edgecolor=MODEL_STYLE["M3"]["color"], lw=.6,
               yerr=[mean - m3.min(axis=0), m3.max(axis=0) - mean], error_kw=dict(lw=.5, capsize=0))
        if len(m6):
            ax.scatter(x, m6.mean(axis=0), marker="s", s=10, facecolors="none", edgecolors=MODEL_STYLE["M6"]["color"],
                       linewidths=.7, zorder=3)
        ax.axhline(.9, color="#999999", ls="--", lw=.7)
        ax.set_xticks(x, [f"{ELEMENT[e]}{i + 1}" for i, e in enumerate(z)], rotation=90, fontsize=5.5 if len(z) > 30 else 6.5)
        ax.set_xlim(-.7, len(z) - .3)
        ax.set_ylim(min(0, np.floor(min(mean.min(), m6.mean(axis=0).min() if len(m6) else 1) * 10) / 10), 1.02)
        ax.set_ylabel("Force cosine")
        ax.set_title({"aspirin": "Aspirin", "ac-ala3": "Ac-Ala3-NHMe"}[system], loc="left", fontsize=8)
        panel_label(ax, letter, x=-.09)
        order = np.argsort(mean)
        print(f"{system}: worst M3 atoms", ", ".join(f"{ELEMENT[z[i]]}{i + 1} {mean[i]:.3f} ({adj[i].sum()} bonds, "
                                                     f"bonded to {'+'.join(ELEMENT[z[j]] + str(j + 1) for j in np.where(adj[i])[0])})"
                                                     for i in order[:5]))
        if len(m6):
            o6 = np.argsort(m6.mean(axis=0))
            print(f"{system}: worst M6 atoms", ", ".join(f"{ELEMENT[z[i]]}{i + 1} {m6.mean(axis=0)[i]:.3f}" for i in o6[:5]))
        for e in np.unique(z):
            print(f"  {system} {ELEMENT[e]}: M3 mean {mean[z == e].mean():.3f}"
                  + (f", M6 mean {m6.mean(axis=0)[z == e].mean():.3f}" if len(m6) else ""))
        rng = np.random.default_rng(4)
        nb = adj.sum(axis=1)
        mk = "o" if system == "aspirin" else "^"
        ax_c.scatter(nb + rng.uniform(-.15, .15, len(z)) + (-.1 if system == "aspirin" else .1), mean,
                     c=[ELEMENT_COLOR[ELEMENT[e]] for e in z], marker=mk, s=16, edgecolors=MODEL_STYLE["M3"]["color"],
                     linewidths=.5, label={"aspirin": "Aspirin", "ac-ala3": "Ac-Ala3-NHMe"}[system])
    ax_c.set_xlabel("Covalent neighbours")
    ax_c.set_ylabel("Force cosine, angle-aware LGNN")
    ax_c.set_xticks([1, 2, 3, 4])
    ax_c.axhline(.9, color="#999999", ls="--", lw=.7)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(facecolor=c, edgecolor=MODEL_STYLE["M3"]["color"], label=e) for e, c in ELEMENT_COLOR.items()]
    handles += [Line2D([], [], marker="s", ls="none", markerfacecolor="none", color=MODEL_STYLE["M6"]["color"], label="GNS"),
                Line2D([], [], marker="o", ls="none", color="#777777", label="Aspirin"),
                Line2D([], [], marker="^", ls="none", color="#777777", label="Ac-Ala3-NHMe")]
    ax_c.legend(handles=handles, loc="lower right", fontsize=6)
    panel_label(ax_c, "C", x=-.3)
    fig.tight_layout()
    save(fig, "fig05_per_atom_force")


if __name__ == "__main__":
    main()
