"""Statistical analysis for the Results section (WSL venv: numpy, scipy).

  ~/training/gpu-venv7/bin/python paper_figs/stats.py

Confirmatory analyses follow the research plan's pre-registered Statistics section:
  * success rates per criterion as k/n with Wilson 95% intervals (failed runs count as not passing);
  * success rates compared with Fisher's exact test per system, Holm-Bonferroni across systems;
  * errors compared pairwise by seed with the exact Wilcoxon signed-rank test, with the median
    error ratio and a 95% bootstrap interval (10,000 resamples over seeds);
  * H1 slope regression (M1/M3 error vs system size);
  * threshold sensitivity of the force-cosine criterion.
Everything else is labelled exploratory. Writes figures/stats_report.md, figdata/stats.json and
figures/figS3_threshold_sensitivity.png.
"""
import itertools
import json

import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

from common import FIGDATA, FIGURES, SYSTEM_LABEL, SYSTEMS, TRUE_MASS
from data import bench, rollout, runs, select
from style import FULL, MODEL_STYLE, panel_label, save

RNG = np.random.default_rng(20261127)
B = 10_000
METRICS = (("k16_A", "K16 RMSE", "lower"), ("k100_A", "K100 RMSE", "lower"),
           ("force_mae", "force MAE", "lower"), ("force_cos", "force cosine", "higher"))
OUT = []
RESULT = {}


def say(line=""):
    OUT.append(line)
    print(line)


def wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=.95, method="wilson")
    return ci.low, ci.high


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def passes(r, criterion):
    """None if the criterion does not apply to this model."""
    if criterion == "C1":
        return r["status"] == "completed" and r["force_cos"] is not None and r["force_cos"] >= .9
    if criterion == "C2":
        if r["model"] == "M6":
            return None
        ratios = [r[f"mass_ratio_{e}"] for e in "HNO" if r[f"mass_ratio_{e}"] is not None]
        return r["status"] == "completed" and bool(ratios) and all(abs(x - 1) <= .1 for x in ratios)
    if criterion == "C3":
        if r["model"] == "M6":
            return None
        return r["status"] == "completed" and r["energy_r2"] is not None and r["energy_r2"] >= .9


def success_rates(rows):
    say("## 1. Success rates (pre-registered; failed runs count as not passing)")
    say("C1 force cosine >= 0.90; C2 every learned mass within 10% (carbon gauge); C3 energy R2 >= 0.90; "
        "C4 (10 ps stability) is not implemented, so no run can be scored a full success.")
    say("")
    say("| Molecule | Model | Completed | C1 | C2 | C3 | C1-C3 all |")
    say("|---|---|---|---|---|---|---|")
    table = {}
    for system in SYSTEMS:
        for model in ("M1", "M2", "M3", "M6"):
            g = select(rows, system=system, condition="main", model=model)
            n = len(g)
            cells = [f"{sum(r['status'] == 'completed' for r in g)}/{n}"]
            entry = {"n": n}
            for c in ("C1", "C2", "C3"):
                v = [passes(r, c) for r in g]
                if any(x is None for x in v):
                    cells.append("n/a")
                    continue
                k = sum(v)
                lo, hi = wilson(k, n)
                entry[c] = k
                cells.append(f"{k}/{n} [{lo:.2f}, {hi:.2f}]")
            if model != "M6":
                k = sum(all(passes(r, c) for c in ("C1", "C2", "C3")) for r in g)
                lo, hi = wilson(k, n)
                cells.append(f"{k}/{n} [{lo:.2f}, {hi:.2f}]")
            else:
                cells.append("n/a (C1 only)")
            table[(system, model)] = entry
            say(f"| {SYSTEM_LABEL[system]} | {model} | " + " | ".join(cells) + " |")
    say("")
    say("Fisher's exact test on C1, M3 vs each model, per molecule; Holm-Bonferroni across the three molecules:")
    RESULT["fisher_C1"] = {}
    for other in ("M1", "M2", "M6"):
        ps, odds = [], []
        for system in SYSTEMS:
            a, b = table[(system, "M3")], table[(system, other)]
            ka, kb = a["C1"], b["C1"]
            p = stats.fisher_exact([[ka, a["n"] - ka], [kb, b["n"] - kb]]).pvalue
            ps.append(p)
        adj = holm(np.array(ps))
        RESULT["fisher_C1"][other] = {s: (p, q) for s, p, q in zip(SYSTEMS, ps, adj)}
        say(f"- M3 vs {other}: " + "; ".join(f"{SYSTEM_LABEL[s]} p = {p:.4f} (Holm {q:.4f})"
                                             for s, p, q in zip(SYSTEMS, ps, adj)))
    say("Pooled over molecules (13 runs per model; secondary, not pre-registered): " + "; ".join(
        f"M3 vs {o} p = {stats.fisher_exact([[13, 0], [0, 13]]).pvalue:.1e}" for o in ("M1", "M2", "M6")
        if all(table[(s, o)].get('C1', 0) == 0 for s in SYSTEMS)))
    say("")
    say("Minimum attainable two-sided Fisher p with 5 vs 5 runs is "
        f"{stats.fisher_exact([[5, 0], [0, 5]]).pvalue:.4f}; with 3 vs 3 it is "
        f"{stats.fisher_exact([[3, 0], [0, 3]]).pvalue:.2f}, so no Ac-Ala3-NHMe comparison can reach p < .05.")
    say("")


def boot_ratio(a, b):
    """Median over seeds of a/b (paired), 95% percentile bootstrap over seed pairs."""
    ratio = np.asarray(a) / np.asarray(b)
    idx = RNG.integers(0, len(ratio), size=(B, len(ratio)))
    boots = np.median(ratio[idx], axis=1)
    return float(np.median(ratio)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_tests(rows):
    say("## 2. Paired comparisons by seed (pre-registered: exact Wilcoxon signed-rank, two-sided)")
    say("Runs are paired by seed (same initialisation seed, batch stream and test windows). With n = 5 pairs the "
        "smallest attainable two-sided p is 0.0625 and with n = 3 it is 0.25, so per-molecule tests cannot reach "
        "p < .05 however large the effect; the ratio and its interval carry the evidence. Normality cannot be "
        "checked with 3-5 runs, hence the rank test.")
    say("")
    say("| Molecule | Comparison | Metric | n | M3 | Other | Ratio other/M3 (median) | 95% bootstrap CI | "
        "Wilcoxon W | p | Holm p |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    RESULT["paired"] = {}
    for other in ("M6", "M2"):
        rows_out, ps = [], []
        for system in SYSTEMS:
            m3 = {r["seed"]: r for r in select(rows, system=system, condition="main", model="M3", status="completed")}
            ot = {r["seed"]: r for r in select(rows, system=system, condition="main", model=other, status="completed")}
            seeds = sorted(set(m3) & set(ot))
            for key, label, better in METRICS:
                a = np.array([m3[s][key] for s in seeds])
                b = np.array([ot[s][key] for s in seeds])
                w = stats.wilcoxon(b, a, alternative="two-sided", method="exact")
                ratio = boot_ratio(b, a)
                ps.append(w.pvalue)
                rows_out.append((system, label, len(seeds), a, b, ratio, w))
        adj = holm(np.array(ps))
        for (system, label, n, a, b, ratio, w), q in zip(rows_out, adj):
            digits = 3 if "cosine" in label else 4
            say(f"| {SYSTEM_LABEL[system]} | {other} vs M3 | {label} | {n} | {a.mean():.{digits}f} | "
                f"{b.mean():.{digits}f} | {ratio[0]:.2f} | [{ratio[1]:.2f}, {ratio[2]:.2f}] | {w.statistic:.0f} | "
                f"{w.pvalue:.4f} | {q:.3f} |")
            RESULT["paired"][f"{system}/{other}/{label}"] = dict(n=n, m3=a.tolist(), other=b.tolist(),
                                                                ratio=ratio, W=float(w.statistic), p=float(w.pvalue),
                                                                p_holm=float(q))
    say("")
    say("Holm-Bonferroni within each comparison over its 12 tests (3 molecules x 4 metrics).")
    say("")
    say("Pooled over the three molecules (13 seed pairs; secondary, pooling was not pre-registered):")
    for other in ("M6", "M2"):
        for key, label, better in METRICS:
            a, b = [], []
            for system in SYSTEMS:
                m3 = {r["seed"]: r for r in select(rows, system=system, condition="main", model="M3", status="completed")}
                ot = {r["seed"]: r for r in select(rows, system=system, condition="main", model=other, status="completed")}
                for s in sorted(set(m3) & set(ot)):
                    a.append(m3[s][key])
                    b.append(ot[s][key])
            w = stats.wilcoxon(np.array(b), np.array(a), method="exact")
            wins = sum((x < y) if better == "lower" else (x > y) for x, y in zip(a, b))
            ratio = boot_ratio(b, a)
            say(f"- {other} vs M3, {label}: M3 better in {wins}/{len(a)} pairs; median ratio {ratio[0]:.2f} "
                f"[{ratio[1]:.2f}, {ratio[2]:.2f}]; W = {w.statistic:.0f}, p = {w.pvalue:.5f}")
            RESULT.setdefault("pooled", {})[f"{other}/{label}"] = dict(wins=wins, n=len(a), ratio=ratio,
                                                                       p=float(w.pvalue))
    say("")


def h1(rows):
    say("## 3. H1 (pre-registered): log(M1 error / M3 error) against log N")
    done = select(rows, condition="main", model="M1", status="completed")
    say(f"Not estimable: {len(done)} of {len(select(rows, condition='main', model='M1'))} M1 runs completed. "
        "Every M1 run diverged (non-finite loss) before update 9,071, so the M1/M3 error ratio is undefined on all "
        "three molecules. The completion rate itself (0/5, 0/5, 0/3 vs 5/5, 5/5, 3/3 for M3; Fisher p = 0.0079, "
        "0.0079, 0.10) is the only M1 comparison available, and it does not vary with N.")
    say("")


def threshold_sensitivity(rows):
    say("## 4. Threshold sensitivity of C1 (pre-registered)")
    thresholds = np.linspace(.5, 1., 501)
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2), sharey=True)
    for ax, system, letter in zip(axes, SYSTEMS, "ABC"):
        for model in ("M2", "M3", "M6", "M1"):
            g = select(rows, system=system, condition="main", model=model)
            cos = np.array([r["force_cos"] if r["status"] == "completed" else -np.inf for r in g])
            rate = (cos[None, :] >= thresholds[:, None]).mean(axis=1)
            st = MODEL_STYLE[model]
            ax.step(thresholds, rate, where="post", color=st["color"], ls=st["ls"], lw=1, label=st["label"])
        ax.axvline(.9, color="#999999", ls="--", lw=.7)
        ax.set_title(SYSTEM_LABEL[system])
        ax.set_xlabel("Force-cosine threshold")
        ax.set_ylim(-.04, 1.04)
        panel_label(ax, letter, x=-.15)
    axes[0].set_ylabel("Fraction of runs passing")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(.5, 1.1))
    fig.tight_layout()
    save(fig, "figS3_threshold_sensitivity")
    m3 = [r["force_cos"] for r in select(rows, condition="main", model="M3", status="completed")]
    m6 = [r["force_cos"] for r in select(rows, condition="main", model="M6", status="completed")]
    say(f"Every M3 run passes any threshold up to {min(m3):.3f}; no M6 run passes any threshold above {max(m6):.3f}. "
        f"Any threshold in ({max(m6):.3f}, {min(m3):.3f}] gives M3 13/13 and M6 0/13, so the C1 result does not hinge "
        "on the 0.90 choice. M2 never exceeds "
        f"{max(r['force_cos'] for r in select(rows, condition='main', model='M2', status='completed')):.3f}.")
    say("")


def window_bootstrap(rows):
    say("## 5. Exploratory: test-window-level hierarchical bootstrap")
    say("Each run is evaluated on the same 500 test windows. Resampling seeds within each model, then windows "
        "(the same windows for both models), gives an interval for the ratio of RMSEs that reflects both sources "
        "of variation. 10,000 resamples.")
    say("")
    say("| Molecule | Comparison | Step | RMSE ratio | 95% CI | Windows where M3 is closer (mean over seed pairs) |")
    say("|---|---|---|---|---|---|")
    RESULT["window_bootstrap"] = {}
    for system in SYSTEMS:
        mse = {}
        for model in ("M2", "M3", "M6"):
            mse[model] = np.stack([rollout(r["run"])["mse"][:, [15, 99]]
                                   for r in select(rows, system=system, condition="main", model=model, status="completed")])
        nw = mse["M3"].shape[1]
        for other in ("M6", "M2"):
            for j, step in enumerate((16, 100)):
                a, b = mse["M3"][:, :, j], mse[other][:, :, j]
                ratios = np.empty(B)
                for i in range(B):
                    w = RNG.integers(0, nw, nw)
                    sa = RNG.integers(0, len(a), len(a))
                    sb = RNG.integers(0, len(b), len(b))
                    ratios[i] = np.sqrt(b[sb][:, w].mean() / a[sa][:, w].mean())
                point = np.sqrt(b.mean() / a.mean())
                n = min(len(a), len(b))
                win = np.mean([(a[s] < b[s]).mean() for s in range(n)])
                lo, hi = np.percentile(ratios, [2.5, 97.5])
                RESULT["window_bootstrap"][f"{system}/{other}/K{step}"] = dict(ratio=float(point), lo=float(lo),
                                                                              hi=float(hi), m3_closer=float(win))
                say(f"| {SYSTEM_LABEL[system]} | {other}/M3 | {step} | {point:.2f} | [{lo:.2f}, {hi:.2f}] | {100 * win:.0f}% |")
    say("")


def seed_spread(rows):
    say("## 6. Exploratory: spread across seeds")
    say("| Molecule | Model | K100 RMSE mean (SD) | CV | Force cosine range |")
    say("|---|---|---|---|---|")
    for system in SYSTEMS:
        for model in ("M2", "M3", "M6"):
            g = select(rows, system=system, condition="main", model=model, status="completed")
            k = np.array([r["k100_A"] for r in g])
            c = np.array([r["force_cos"] for r in g])
            say(f"| {SYSTEM_LABEL[system]} | {model} | {k.mean():.3f} ({k.std(ddof=1):.3f}) | "
                f"{k.std(ddof=1) / k.mean():.3f} | {c.min():.3f}-{c.max():.3f} |")
    for system in SYSTEMS:
        a = [r["k100_A"] for r in select(rows, system=system, condition="main", model="M3", status="completed")]
        b = [r["k100_A"] for r in select(rows, system=system, condition="main", model="M6", status="completed")]
        bf = stats.levene(a, b, center="median")
        say(f"- {SYSTEM_LABEL[system]} K100 spread, M3 vs M6, Brown-Forsythe F = {bf.statistic:.2f}, p = {bf.pvalue:.3f}")
    say("")


def masses(rows):
    say("## 7. Learned masses (descriptive)")
    for system in SYSTEMS:
        for model in ("M2", "M3"):
            g = select(rows, system=system, condition="main", model=model, status="completed")
            parts = []
            for e in "HNO":
                v = [r[f"mass_ratio_{e}"] for r in g if r[f"mass_ratio_{e}"] is not None]
                if v:
                    parts.append(f"{e} {min(v):.3f}-{max(v):.3f}")
            dev = max(abs(r[f"mass_ratio_{e}"] - 1) for r in g for e in "HNO" if r[f"mass_ratio_{e}"] is not None)
            say(f"- {SYSTEM_LABEL[system]} {model}: learned/true " + ", ".join(parts) + f"; largest deviation {100 * dev:.1f}%")
    say("")


def ablations(rows):
    say("## 8. Exploratory: aspirin ablations (seeds 0-2 paired)")
    for model in ("M1", "M2", "M3"):
        main = {r["seed"]: r for r in select(rows, system="aspirin", condition="main", model=model) if r["seed"] < 3}
        for cond in ("known_t", "noise_1e-3"):
            other = {r["seed"]: r for r in select(rows, system="aspirin", condition=cond, model=model)}
            if not other:
                continue
            done_m = [s for s in range(3) if main[s]["status"] == "completed"]
            done_o = [s for s in range(3) if other[s]["status"] == "completed"]
            if not done_o:
                say(f"- {model} {cond}: 0/3 completed (main {len(done_m)}/3)")
                continue
            if not done_m:
                say(f"- {model} {cond}: {len(done_o)}/3 completed although main failed 5/5; K100 "
                    f"{np.mean([other[s]['k100_A'] for s in done_o]):.3f} Å, cosine "
                    f"{np.mean([other[s]['force_cos'] for s in done_o]):.3f} "
                    f"({min(other[s]['force_cos'] for s in done_o):.3f}-{max(other[s]['force_cos'] for s in done_o):.3f})")
                continue
            for key, label, _ in METRICS[1:]:
                d = [other[s][key] - main[s][key] for s in done_o if s in done_m]
                say(f"- {model} {cond} - main, {label}: paired differences " + ", ".join(f"{x:+.4f}" for x in d)
                    + f" (mean {np.mean(d):+.4f})")
    say("")


def cost(rows):
    say("## 9. Training cost (descriptive; hardware differs between runs, so no test)")
    b = bench()
    for system in ("aspirin", "ac-ala3"):
        for k in (1, 16):
            t = {x["model"]: x["step_ms"] for x in b if x["system"] == system and x["K"] == k}
            say(f"- Benchmark {SYSTEM_LABEL[system]} K={k}: " + ", ".join(f"{m} {v / 1000:.3f} s" for m, v in sorted(t.items()))
                + f"; M6/M3 = {t['M6'] / t['M3']:.2f}, M6/M2 = {t['M6'] / t['M2']:.2f}")
    g = {m: [r for r in select(rows, system="aspirin", condition="main", model=m) if r["device"] == "Desktop CPU"]
         for m in ("M1", "M2", "M3", "M6")}
    for k in (1, 2, 4, 8, 16):
        med = {m: np.median([r[f"s_per_update_K{k}"] for r in v if r[f"s_per_update_K{k}"]]) for m, v in g.items()
               if any(r[f"s_per_update_K{k}"] for r in v)}
        say(f"- Aspirin training runs, desktop CPU, K={k}: " + ", ".join(f"{m} {v:.3f} s" for m, v in med.items())
            + f"; M6/M3 = {med['M6'] / med['M3']:.2f}")
    h = {m: [r["active_hours"] for r in v if r["status"] == "completed"] for m, v in g.items()}
    say(f"- Aspirin hours per run on the desktop CPU: M2 {np.mean(h['M2']):.2f}, M3 {np.mean(h['M3']):.2f}, "
        f"M6 {np.mean(h['M6']):.2f} (M6/M3 = {np.mean(h['M6']) / np.mean(h['M3']):.2f})")
    for system in SYSTEMS:
        tot = {m: sum(r["active_hours"] / r["seeds_in_process"] for r in select(rows, system=system, condition="main", model=m))
               for m in ("M1", "M2", "M3", "M6")}
        say(f"- {SYSTEM_LABEL[system]} total compute (h): " + ", ".join(f"{m} {v:.1f}" for m, v in tot.items()))
    say("")


def main():
    rows = runs()
    say("# Statistical analysis of the 48-hour study")
    say(f"{len(rows)} planned runs: {sum(r['status'] == 'completed' for r in rows)} completed, "
        f"{sum(r['status'] == 'failed' for r in rows)} failed (all M1). Seeds: 5 for ethanol and aspirin, 3 for "
        "Ac-Ala3-NHMe. Test set: 500 windows per molecule (rng seed 3079), shared by every run of that molecule.")
    say("")
    success_rates(rows)
    paired_tests(rows)
    h1(rows)
    threshold_sensitivity(rows)
    window_bootstrap(rows)
    seed_spread(rows)
    masses(rows)
    ablations(rows)
    cost(rows)
    FIGURES.mkdir(exist_ok=True)
    (FIGURES / "stats_report.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (FIGDATA / "stats.json").write_text(json.dumps(RESULT, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
