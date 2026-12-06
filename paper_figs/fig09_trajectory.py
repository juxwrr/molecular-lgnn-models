"""Figure 9: one aspirin test window, chosen by rule: the window whose M3 (seed 0) error at step 100
is the median of all 500 windows. A) the heavy-atom bond and B) the heavy-atom angle whose DFT value
varies most in that window, over 100 steps (DFT, M3, M6, seed 0); C) positions at step 100 (DFT vs
M3 and M6) projected on the plane of the molecule's two largest principal axes.
"""
import json

import numpy as np
import matplotlib.pyplot as plt

from common import ELEMENT, folder
from data import rollout
from style import ELEMENT_COLOR, FULL, MODEL_STYLE, panel_label, save

SYSTEM = "aspirin"
RADIUS = {1: .31, 6: .76, 7: .71, 8: .66}


def main():
    m3, m6 = rollout(f"{SYSTEM}/main/M3_s0"), rollout(f"{SYSTEM}/main/M6_s0")
    assert np.array_equal(m3["starts"], m6["starts"])
    err100 = np.sqrt(m3["mse"][:, 99])
    w = int(np.argsort(err100)[len(err100) // 2])
    z = m3["z"]
    true = m3["true_positions"][w]  # (100, N, 3)
    pred = {"M3": m3["positions"][w], "M6": m6["positions"][w]}
    meta = json.loads((folder(SYSTEM, "main", "M3", 0) / "config.json").read_text())
    ref = np.asarray(meta["reference_A"])
    d = np.linalg.norm(ref[:, None] - ref[None], axis=-1)
    rad = np.vectorize(RADIUS.get)(z)
    adj = (d < 1.25 * (rad[:, None] + rad[None])) & ~np.eye(len(z), dtype=bool)
    heavy = z != 1
    pairs = [(i, j) for i in range(len(z)) for j in range(i + 1, len(z)) if adj[i, j]]
    hpairs = [(i, j) for i, j in pairs if heavy[i] and heavy[j]]
    length = lambda x, i, j: np.linalg.norm(x[:, i] - x[:, j], axis=-1)
    bi, bj = max(hpairs, key=lambda p: length(true, *p).std())
    triples = [(i, c, k) for c in range(len(z)) if heavy[c] for i in np.where(adj[c] & heavy)[0]
               for k in np.where(adj[c] & heavy)[0] if i < k]

    def angle(x, i, c, k):
        u, v = x[:, i] - x[:, c], x[:, k] - x[:, c]
        return np.degrees(np.arccos(np.sum(u * v, -1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1)))
    ai, ac, ak = max(triples, key=lambda t: angle(true, *t).std())
    t = np.arange(1, 101) * float(m3["dt"])
    name = lambda i: f"{ELEMENT[z[i]]}{i + 1}"

    fig = plt.figure(figsize=(FULL, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1.35))
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))
    for ax, f, label in ((ax_a, lambda x: length(x, bi, bj), f"{name(bi)}–{name(bj)} bond (Å)"),
                         (ax_b, lambda x: angle(x, ai, ac, ak), f"{name(ai)}–{name(ac)}–{name(ak)} angle (°)")):
        ax.plot(t, f(true), color="black", lw=1.2, label="DFT")
        for model in ("M3", "M6"):
            st = MODEL_STYLE[model]
            ax.plot(t, f(pred[model]), color=st["color"], ls=st["ls"], lw=1, label=st["label"])
        ax.set_xlabel("Time (fs)")
        ax.set_ylabel(label)
    ax_a.legend(fontsize=6, loc="best")
    # C: step-100 positions in the plane of the DFT structure's two largest principal axes
    final = true[-1]
    centre = final.mean(axis=0)
    _, _, vt = np.linalg.svd(final - centre)
    proj = lambda x: (x - centre) @ vt[:2].T
    for model, alpha in (("M6", .9), ("M3", .9)):
        st = MODEL_STYLE[model]
        p = proj(pred[model][-1])
        for i, j in pairs:
            ax_c.plot(p[[i, j], 0], p[[i, j], 1], color=st["color"], ls="--" if model == "M6" else "-", lw=.8, alpha=alpha)
    p = proj(final)
    for i, j in pairs:
        ax_c.plot(p[[i, j], 0], p[[i, j], 1], color="black", lw=1.1)
    ax_c.scatter(p[:, 0], p[:, 1], c=[ELEMENT_COLOR[ELEMENT[e]] for e in z], s=[14 if e == 1 else 26 for e in z],
                 edgecolors="black", linewidths=.4, zorder=3)
    ax_c.set_aspect("equal")
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    ax_c.grid(False)
    ax_c.tick_params(top=False, right=False, bottom=False, left=False)
    for s in ax_c.spines.values():
        s.set_visible(False)
    e3, e6 = (np.sqrt(np.mean(np.sum((pred[m][-1] - final) ** 2, -1))) for m in ("M3", "M6"))
    ax_c.text(.5, -.04, f"step 100 (50 fs): RMSE angle-aware LGNN {e3:.3f} Å, GNS {e6:.2f} Å", transform=ax_c.transAxes,
              ha="center", va="top", fontsize=6.5)
    for ax, letter in zip((ax_a, ax_b, ax_c), "ABC"):
        panel_label(ax, letter, x=-.28 if ax is not ax_c else -.05)
    fig.tight_layout()
    save(fig, "fig09_example_trajectory")
    print(f"window {w} (start frame {int(m3['starts'][w])} of the test block): M3 step-100 error {err100[w]:.3f} Å "
          f"(median of 500); bond {name(bi)}-{name(bj)}, angle {name(ai)}-{name(ac)}-{name(ak)}; "
          f"step-100 RMSE M3 {e3:.3f}, M6 {e6:.3f}")


if __name__ == "__main__":
    main()
