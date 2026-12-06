"""Figure 7 (aspirin) and Supplementary S2 (ethanol, Ac-Ala3-NHMe): training dynamics, failed runs included.

A) normalised loss (1 = no better than force-free ballistic flight), 200-update rolling median,
   curriculum stages as grey bands, each failed run's last update marked with x.
B) validation K16 RMSE every 1,000 updates, mean over seeds with the min-max range.
"""
import numpy as np
import matplotlib.pyplot as plt

from common import SEEDS, SYSTEM_LABEL
from data import curves, runs, select
from style import FULL, MODEL_STYLE, log_grid, panel_label, plain_log, pow10, save

ORDER = ("M1", "M2", "M3", "M6")
STAGES = ((1, 4000), (4001, 8000), (8001, 12000), (12001, 16000), (16001, 20000))


def rolling_median(x, window=200):
    out = np.full(len(x), np.nan)
    for i in range(0, len(x), 20):
        lo = max(0, i - window // 2)
        seg = x[lo:lo + window]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[i] = np.median(seg)
    keep = np.isfinite(out)
    return keep, out


def bands(ax):
    for i, (a, b) in enumerate(STAGES):
        if i % 2 == 0:
            ax.axvspan(a, b, color="#F2F2F2", zorder=0, lw=0)


def draw(axes, system, letters, legend):
    rows = select(runs(), system=system, condition="main")
    ids = [r["run"] for r in rows]
    cur = curves(set(ids))
    ax_l, ax_v = axes
    for model in ORDER:
        st = MODEL_STYLE[model]
        group = [r for r in rows if r["model"] == model]
        val_steps = np.arange(1000, 20001, 1000)
        val_matrix = []
        for r in group:
            c = cur.get(r["run"])
            if c is None:
                continue
            keep, smooth = rolling_median(c["loss"])
            ax_l.plot(c["step"][keep], smooth[keep], color=st["color"], ls=st["ls"], lw=.7, alpha=.85,
                      label=st["label"] if r is group[0] else None)
            if r["status"] == "failed":
                finite = np.isfinite(smooth)
                ax_l.plot(c["step"][-1], smooth[finite][-1], marker="x", color=st["color"], ms=5, mew=1.2,
                          zorder=4, ls="none")
            row = []
            for s in val_steps:
                hit = np.where((c["step"] == s) & np.isfinite(c["val_A"]))[0]
                row.append(c["val_A"][hit[0]] if len(hit) else np.nan)
            val_matrix.append(row)
        val = np.array(val_matrix)
        if len(val):
            n = np.sum(np.isfinite(val), axis=0)
            ok = n > 0
            with np.errstate(all="ignore"):
                mean = np.nanmean(val[:, ok], axis=0)
            ax_v.plot(val_steps[ok], mean, color=st["color"], ls=st["ls"], marker=st["marker"], ms=2.5,
                      lw=1, label=st["label"])
            ax_v.fill_between(val_steps[ok], np.nanmin(val[:, ok], axis=0), np.nanmax(val[:, ok], axis=0),
                              color=st["color"], alpha=.18, lw=0)
            if model == "M1":
                last = val_steps[ok][-1]
                ax_v.annotate(f"all {len(group)} plain-LNN runs\nfailed by {max(r['last_step'] for r in group):,}",
                              (last, mean[-1]), xytext=(last + 1500, mean[-1] * 1.25), fontsize=6.5,
                              color=st["color"], arrowprops=dict(arrowstyle="-", color=st["color"], lw=.5))
    for ax in (ax_l, ax_v):
        bands(ax)
        ax.set_yscale("log")
        log_grid(ax)
        ax.set_xlim(0, 20000)
        ax.set_xlabel("Update")
    pow10(ax_l)
    log_grid(ax_l)
    plain_log(ax_v, [.02, .03, .05, .1, .2, .3])
    ax_l.axhline(1, color="#999999", ls="--", lw=.7)
    ax_l.text(19800, 1.05, "ballistic", fontsize=6.5, color="#777777", ha="right", va="bottom")
    for k, (a, b) in zip((1, 2, 4, 8, 16), STAGES):
        ax_l.text((a + b) / 2, 1.0, f"K={k}", transform=ax_l.get_xaxis_transform(), ha="center", va="bottom",
                  fontsize=6.5, color="#666666")
    ax_l.set_ylabel("Normalised training loss")
    ax_v.set_ylabel("Validation K16 RMSE (Å)")
    for ax, letter in zip(axes, letters):
        panel_label(ax, letter, y=1.08)
    if legend:
        ax_v.legend(loc="upper right", bbox_to_anchor=(1, .9), fontsize=6.5, handlelength=2.2)
    return ax_l, ax_v


def main():
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.6))
    draw(axes, "aspirin", "AB", legend=True)
    fig.tight_layout()
    save(fig, "fig07_training_aspirin")
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 5.0))
    for i, system in enumerate(("ethanol", "ac-ala3")):
        draw(axes[i], system, ("AB", "CD")[i], legend=i == 0)
        axes[i][0].text(.97, .62, SYSTEM_LABEL[system], transform=axes[i][0].transAxes, ha="right", fontsize=9)
    fig.tight_layout(h_pad=1.5)
    save(fig, "figS2_training_ethanol_ala3")


if __name__ == "__main__":
    main()
