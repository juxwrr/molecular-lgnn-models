"""Figure 10: training cost. M6 needs several times the compute of the Lagrangian models.

A) Controlled benchmark: seconds per optimizer update at K = 1 and K = 16 on one machine,
   one process, matched ~50k parameters (bench_cost.sh).
B) Seconds per update at each curriculum stage, measured in the aspirin training runs timed on that
   same machine (median of consecutive-update gaps; M1 until its training diverged).
The paper does not name or compare hardware, so the old per-run hours-by-hardware panel was dropped
(it is kept in fig10_cost_with_hardware.py.bak).
"""
import numpy as np
import matplotlib.pyplot as plt

from common import SYSTEM_LABEL, SYSTEMS
from data import bench, runs, select
from style import FULL, MODEL_STYLE, SHORT, log_grid, panel_label, plain_log, pow10, save

ORDER = ("M1", "M2", "M3", "M6")


def main():
    rows = runs()
    b = bench()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(FULL, 2.45))

    # A: benchmark
    groups = [("aspirin", 1), ("aspirin", 16), ("ac-ala3", 1), ("ac-ala3", 16)]
    width = .2
    for i, model in enumerate(ORDER):
        st = MODEL_STYLE[model]
        for g, (system, k) in enumerate(groups):
            hit = [x for x in b if x["system"] == system and x["model"] == model and x["K"] == k]
            if not hit:
                continue
            x = g + (i - 1.5) * width
            ax_a.bar(x, hit[0]["step_ms"] / 1000, width * .9, color=st["color"], alpha=.9 if model != "M1" else .5,
                     hatch="///" if model == "M1" else None, edgecolor="white", lw=.3,
                     label=None)
        m3 = {(x["system"], x["K"]): x["step_ms"] for x in b if x["model"] == "M3"}
    for g, (system, k) in enumerate(groups):
        m6 = [x["step_ms"] for x in b if x["system"] == system and x["model"] == "M6" and x["K"] == k]
        if m6 and (system, k) in m3:
            ax_a.text(g + 1.5 * width, m6[0] / 1000 * 1.12, f"{m6[0] / m3[(system, k)]:.1f}×", ha="center",
                      fontsize=6.5, color=MODEL_STYLE["M6"]["color"])
    ax_a.set_xticks(range(len(groups)), [f"{SYSTEM_LABEL[s].split('-')[0] if s != 'ac-ala3' else 'Ac-Ala3'}\nK={k}"
                                         for s, k in groups], fontsize=7)
    ax_a.set_yscale("log")
    log_grid(ax_a)
    ax_a.set_ylabel("Seconds per update")
    ax_a.text(.03, .955, "same machine, one process", transform=ax_a.transAxes, fontsize=6.5, va="top", color="#555555")
    pow10(ax_a)
    log_grid(ax_a)
    ax_a.set_ylim(.03, 9)

    # B: per-stage cost in the aspirin runs timed on the benchmark machine
    ks = (1, 2, 4, 8, 16)
    for model in ORDER:
        st = MODEL_STYLE[model]
        group = [r for r in select(rows, system="aspirin", condition="main", model=model) if r["device"] == "Desktop CPU"]
        med = []
        for k in ks:
            vals = [r[f"s_per_update_K{k}"] for r in group if r[f"s_per_update_K{k}"]]
            med.append(np.median(vals) if vals else np.nan)
        med = np.array(med)
        ok = np.isfinite(med)
        ax_b.plot(np.array(ks)[ok], med[ok], color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.5,
                  label=f"{st['label']} ({len(group)})")
    ax_b.set_xscale("log", base=2)
    ax_b.set_yscale("log")
    ax_b.set_xticks(ks, [str(k) for k in ks])
    pow10(ax_b)
    log_grid(ax_b)
    log_grid(ax_b)
    ax_b.set_xlabel("Curriculum horizon K")
    ax_b.set_ylabel("Seconds per update")
    ax_b.text(.03, .955, "aspirin training runs", transform=ax_b.transAxes, fontsize=6.5, va="top",
              color="#555555")
    ax_b.set_ylim(.018, 9)
    ax_b.legend(loc="lower right", fontsize=5.8, ncol=2, columnspacing=.8, handlelength=1.8)

    for ax, letter in zip((ax_a, ax_b), "AB"):
        panel_label(ax, letter, x=-.14, y=1.04)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig10_training_cost")


if __name__ == "__main__":
    main()
