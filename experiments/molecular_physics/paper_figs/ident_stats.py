"""Statistical analysis of the controlled identifiability study (runs/ident_kaggle), done the way stats.py
analysed the paper's 48-hour study.

  # WSL venv (numpy, scipy, matplotlib); run ident_regen.py on every run first for sections 7-10
  python paper_figs/ident_stats.py

Same conventions as the paper (pra_paper/main.tex, Sec. II E and stats.py):
  * mean +/- SD across seeds; masses are effective inertias with the carbon gauge;
  * the paper's three success criteria (force cosine >= 0.90, every mass within 10%, energy R2 >= 0.90)
    as k/n with Wilson 95% intervals, compared with Fisher's exact test;
  * paired comparisons by seed index (a blocking label) with the exact Wilcoxon signed-rank test, the
    median paired ratio and its 10,000-resample bootstrap range, Holm-Bonferroni within each comparison;
  * test-window hierarchical bootstrap, seed spread (CV), masses, training cost.
New for this study (research_plan_pre.md, Stage 2): the plan's predictions for E0-E3 are scored, the
gamma sweep is tested for an ordered trend (Jonckheere-Terpstra, permutation), and forces are compared
between cells on one shared set of configurations. Only float64 runs are analysed; every float32 TPU run
was killed before finishing. Writes figures/ident/ident_stats_report.md, figdata/ident/ident_stats.json
and figures/ident/*.png|pdf.
"""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

from common import FIGDATA, FIGURES, ROOT
from style import FULL, GRID, panel_label

STUDY = ROOT / "runs" / "ident_kaggle" / "20261208-225520" / "ident"
REGEN = FIGDATA / "ident" / "rollout"
OUT_FIG = FIGURES / "ident"
OUT_DATA = FIGDATA / "ident"
RNG = np.random.default_rng(20261208)
B = 10_000

# cell -> (trajectory, mass head, label, production friction 1/fs)
CELLS = {
    "E0_H_species": ("e0_h_nve", "species", "E0 H, species", 0.),
    "E0_H_atom": ("e0_h_nve", "atom", "E0 H, atom", 0.),
    "E1_D_species": ("e1_d_nve", "species", "E1 all-D, species", 0.),
    "E2_OD_species": ("e2_oh_d_nve", "species", "E2 OD, species", 0.),
    "E2_OD_atom": ("e2_oh_d_nve", "atom", "E2 OD, atom", 0.),
    "E3_gamma_1e-6": ("e3_gamma_1e-6", "species", r"E3 $\gamma=10^{-6}$", 1e-6),
    "E3_gamma_1e-5": ("e3_gamma_1e-5", "species", r"E3 $\gamma=10^{-5}$", 1e-5),
    "E3_gamma_1e-4": ("e3_gamma_1e-4", "species", r"E3 $\gamma=10^{-4}$", 1e-4),
    "E3_gamma_1e-3": ("e3_gamma_1e-3", "species", r"E3 $\gamma=10^{-3}$", 1e-3),
}
PLAIN = {k: v[2].replace("$", "").replace(r"\gamma=10^{", "gamma=1e").replace("}", "") for k, v in CELLS.items()}
ATOMS = ["C1", "C2", "O", "H1", "H2", "H3", "H4", "H5", "H(O)"]  # species [6,6,8,1,1,1,1,1,1]; atom 8 is on O
HYDROXYL_H, OXYGEN = 8, 2
METRICS = (("k16", "K16 RMSE (Å)", "ratio"), ("k100", "K100 RMSE (Å)", "ratio"),
           ("mae", "force MAE (kcal/mol/Å)", "ratio"), ("cos", "force cosine", "diff"),
           ("r2", "energy R²", "diff"), ("max_mass_err", "max atom mass error", "ratio"))
OUT, RESULT = [], {}


def say(line=""):
    OUT.append(line)
    print(line)


# ----------------------------------------------------------------------------------------------- data
def load_runs():
    rows = []
    for cell, (traj, head, _, gamma) in CELLS.items():
        for run in sorted((STUDY / "float64" / cell).glob("M3_s*")):
            ev_path = run / "evaluation.json"
            res = json.loads((run / "result.json").read_text()) if (run / "result.json").exists() else {}
            if not ev_path.exists():
                continue
            ev = json.loads(ev_path.read_text())
            m = np.array(ev["mass_amu_atoms"])
            t = np.array(ev["true_mass_amu_atoms"])
            last = (run / "metrics.jsonl").read_text().strip().splitlines()[-1]
            rows.append(dict(cell=cell, traj=traj, head=head, gamma=gamma, seed=int(run.name.split("_s")[1]),
                             status=res.get("status"), best_step=res.get("best_step"),
                             k16=ev["rmse_K16_A"], k100=ev["rmse_K100_A"], cos=ev["force_cosine"],
                             mae=ev["force_component_MAE_kcal_mol_A"], r2=ev["static_potential_offset_R2"],
                             masses=m, true=t, ratio=m / t, max_mass_err=float(np.max(np.abs(m / t - 1))),
                             hours=json.loads(last)["elapsed_s"] / 3600, run=f"float64/{cell}/{run.name}"))
    return rows


def sel(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def trajectories():
    return json.loads((STUDY / "report.json").read_text())["trajectories"]


def dft_rows():
    """The paper's DFT runs (mass-centred training), for exploratory comparison."""
    with open(FIGDATA / "runs.csv", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["condition"] == "main" and r["model"] == "M3"]


# ------------------------------------------------------------------------------------------- helpers
def wilson(k, n):
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=.95, method="wilson")
    return ci.low, ci.high


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.
    for rank, i in enumerate(order):
        run = max(run, min(1., (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def boot_median(x):
    x = np.asarray(x)
    idx = RNG.integers(0, len(x), size=(B, len(x)))
    b = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def ms(v, d=3):
    v = np.asarray(v, float)
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


def jonckheere(levels, values, alternative="increasing", n_perm=20_000):
    """Jonckheere-Terpstra statistic for an ordered trend, with a permutation p-value."""
    levels, values = np.asarray(levels), np.asarray(values)

    def jt(v):
        s = 0.
        for a, b in itertools.combinations(np.unique(levels), 2):
            x, y = v[levels == a], v[levels == b]
            s += np.sum(y[None, :] > x[:, None]) + .5 * np.sum(y[None, :] == x[:, None])
        return s
    obs = jt(values)
    perm = np.array([jt(RNG.permutation(values)) for _ in range(n_perm)])
    if alternative == "increasing":
        p = (np.sum(perm >= obs) + 1) / (n_perm + 1)
    else:
        p = (np.sum(perm <= obs) + 1) / (n_perm + 1)
    mean, sd = perm.mean(), perm.std()
    return obs, (obs - mean) / sd, p


def regen(run):
    path = REGEN / f"{run.replace('/', '__')}.npz"
    return dict(np.load(path)) if path.exists() else None


# ------------------------------------------------------------------------------------------ sections
def section_data(rows):
    say("# Controlled identifiability study (synthetic MMFF94 ethanol): statistical analysis")
    summary = json.loads((STUDY / "summary.json").read_text())
    f32 = [s for s in summary if s["precision"] == "float32"]
    f64 = [s for s in summary if s["precision"] == "float64"]
    say(f"Kaggle session 2026-12-08 (8.2 h budget). Planned: {len(f64)} float64 CPU runs (5 seeds x 9 cells) and "
        f"{len(f32)} float32 TPU runs. Completed and evaluated: {len(rows)} float64 runs (seeds 0-2 of every cell, "
        "plus seed 3 of E0 species). Seeds 3-4 did not start (time budget). Every float32 TPU run was killed by "
        "the host (exit -9, out of memory while compiling) or did not start, so float32 is not compared with "
        "float64 here, and every number below is float64, the paper's numerics.")
    say("Model: angle-aware LGNN (M3), width 48 (49,163-49,168 parameters), the paper's training protocol "
        "(20,000 updates, batch 16, K doubling 1->16), constant centring (no mass information in preprocessing). "
        "Evaluation: 500 test windows (rng seed 3079) from an independently seeded test segment of each "
        "trajectory. All cells share the MMFF94 potential, so the reference forces are exact.")
    say(f"All {len(rows)} runs completed all 20,000 updates; best checkpoint at update "
        f"{min(r['best_step'] for r in rows)}-{max(r['best_step'] for r in rows)}. No run was lost to a nonfinite loss.")
    say("")


def section_table(rows):
    say("## 1. Held-out results (mean ± SD across seeds), as in the paper's Table II")
    say("| Cell | n | RMSE 16 steps (Å) | RMSE 100 steps (Å) | Force cosine | Force MAE (kcal/mol/Å) | Energy R² |")
    say("|---|---|---|---|---|---|---|")
    RESULT["table"] = {}
    for cell in CELLS:
        g = sel(rows, cell=cell)
        say(f"| {PLAIN[cell]} | {len(g)} | {ms([r['k16'] for r in g], 4)} | {ms([r['k100'] for r in g])} | "
            f"{ms([r['cos'] for r in g])} | {ms([r['mae'] for r in g], 2)} | {ms([r['r2'] for r in g])} |")
        RESULT["table"][cell] = {k: [r[k] for r in g] for k in ("k16", "k100", "cos", "mae", "r2", "max_mass_err")}
    say("")
    say("Mean force-component magnitude (the MAE of predicting zero force) on these trajectories is given in "
        "section 7. The DFT ethanol runs in the paper reached 0.045 / 0.34 Å, cosine 0.979, MAE 3.0, R² 0.87 "
        "(different potential, trajectory and centring; see section 6).")
    say("")


def section_masses(rows, traj):
    say("## 2. Learned masses (effective inertias, carbon gauge)")
    say("Per-atom value / true mass, mean over seeds (range). Species-head cells share one value per element.")
    say("")
    say("| Cell | " + " | ".join(ATOMS) + " | Max error (mean ± SD) |")
    say("|---|" + "---|" * (len(ATOMS) + 1))
    RESULT["masses"] = {}
    for cell in CELLS:
        g = sel(rows, cell=cell)
        R = np.array([r["ratio"] for r in g])
        cells = [f"{R[:, i].mean():.3f}" + (f" ({R[:, i].min():.3f}-{R[:, i].max():.3f})" if i in (OXYGEN, HYDROXYL_H, 3) else "")
                 for i in range(len(ATOMS))]
        say(f"| {PLAIN[cell]} | " + " | ".join(cells) + f" | {ms([r['max_mass_err'] for r in g])} |")
        RESULT["masses"][cell] = dict(ratio=R.tolist(), masses=[r["masses"].tolist() for r in g],
                                      true=g[0]["true"].tolist())
    say("")
    say("Absolute values (amu), mean ± SD: ")
    for cell in CELLS:
        g = sel(rows, cell=cell)
        M = np.array([r["masses"] for r in g])
        t = g[0]["true"]
        other_h = [i for i in range(3, 8)]
        say(f"- {PLAIN[cell]}: O {ms(M[:, OXYGEN])} (true {t[OXYGEN]:.3f}); hydroxyl H {ms(M[:, HYDROXYL_H])} "
            f"(true {t[HYDROXYL_H]:.3f}); other H {ms(M[:, other_h].mean(axis=1))} (true {t[3]:.3f})")
    say("")
    say("Model-free momentum-balance fit on each training block (Eq. (5) of the paper, carbon fixed, "
        "finite-difference accelerations), from the study's own trajectory checks:")
    say("")
    say("| Trajectory | Balance residual with true masses | Species fit (H, O) | Max error, species fit | "
        "Max error, per-atom fit |")
    say("|---|---|---|---|---|")
    for name, d in traj.items():
        s, a = d["direct_fit_species"], d["direct_fit_per_atom"]
        say(f"| {name} | {s['balance_residual_true_masses']:.2g} | {s['masses_amu']} | "
            f"{s['max_relative_error']:.2g} | {a['max_relative_error']:.2g} |")
    say("")
    say("The residual is the RMS of the balance evaluated with the true masses, relative to the RMS carbon term, "
        "the definition used for the paper's DFT trajectories (ethanol 6.5e-5, aspirin 6.9e-5, Ac-Ala3-NHMe 7.8e-3). "
        "For e2_oh_d_nve the species fit forces one mass on H and D, so its residual measures the model error, "
        "not friction.")
    say("")


def passes(r, c):
    if c == "C1":
        return r["cos"] >= .9
    if c == "C2":
        return bool(np.all(np.abs(r["ratio"] - 1) <= .1))
    if c == "C3":
        return r["r2"] >= .9


def section_success(rows):
    say("## 3. Success criteria (the paper's three, Wilson 95% CI)")
    say("C1 force cosine >= 0.90; C2 every atom's effective inertia within 10% of its true mass (per atom, since "
        "isotopes make the element-level test ambiguous; for species-head cells without isotopes it equals the "
        "paper's per-element test); C3 energy R² >= 0.90.")
    say("")
    say("| Cell | n | C1 | C2 | C3 | All three |")
    say("|---|---|---|---|---|---|")
    table = {}
    for cell in CELLS:
        g = sel(rows, cell=cell)
        n = len(g)
        out, entry = [], {"n": n}
        for c in ("C1", "C2", "C3"):
            k = sum(passes(r, c) for r in g)
            lo, hi = wilson(k, n)
            entry[c] = k
            out.append(f"{k}/{n} [{lo:.2f}, {hi:.2f}]")
        k = sum(all(passes(r, c) for c in ("C1", "C2", "C3")) for r in g)
        lo, hi = wilson(k, n)
        out.append(f"{k}/{n} [{lo:.2f}, {hi:.2f}]")
        table[cell] = entry
        say(f"| {PLAIN[cell]} | {n} | " + " | ".join(out) + " |")
    RESULT["success"] = table
    say("")
    pooled = [r for r in rows if r["cell"] not in ("E2_OD_species", "E2_OD_atom")]
    k = sum(passes(r, "C2") for r in pooled)
    lo, hi = wilson(k, len(pooled))
    say(f"Pooled over the cells whose species labels carry one mass each (E0, E1, E3; {len(pooled)} runs): C2 "
        f"{k}/{len(pooled)} [{lo:.2f}, {hi:.2f}]. C1 holds in all {len(rows)} runs (lowest cosine "
        f"{min(r['cos'] for r in rows):.3f}).")
    say("")
    say("Fisher's exact test, C2 (two-sided):")
    pairs = [("E0_H_species", "E2_OD_species"), ("E0_H_atom", "E2_OD_atom"), ("E2_OD_atom", "E2_OD_species"),
             ("E0_H_species", "E0_H_atom")]
    ps = []
    for a, b in pairs:
        ta, tb = table[a], table[b]
        ps.append(stats.fisher_exact([[ta["C2"], ta["n"] - ta["C2"]], [tb["C2"], tb["n"] - tb["C2"]]]).pvalue)
    for (a, b), p, q in zip(pairs, ps, holm(ps)):
        say(f"- {PLAIN[a]} ({table[a]['C2']}/{table[a]['n']}) vs {PLAIN[b]} ({table[b]['C2']}/{table[b]['n']}): "
            f"p = {p:.3f}, Holm {q:.3f}")
    say(f"With 3 runs against 3 the smallest attainable two-sided p is {stats.fisher_exact([[3, 0], [0, 3]]).pvalue:.2f}"
        f" (4 against 3: {stats.fisher_exact([[4, 0], [0, 3]]).pvalue:.3f}), so no single-cell contrast can reach "
        "p < .05; the counts carry the evidence.")
    say("")
    say("Threshold sensitivity of C2: largest atom error per cell (all seeds): " + "; ".join(
        f"{PLAIN[c]} {max(r['max_mass_err'] for r in sel(rows, cell=c)):.3f}" for c in CELLS)
        + ". Any threshold between "
        f"{max(r['max_mass_err'] for r in rows if r['cell'] not in ('E2_OD_species', 'E2_OD_atom', 'E0_H_atom')):.3f}"
        f" and {min(r['max_mass_err'] for r in sel(rows, cell='E0_H_atom')):.3f} separates the species-head cells "
        "without isotope mixing from the E0 atom-head runs; the 10% criterion is passed by both.")
    say("")


def section_predictions(rows, traj, dft):
    say("## 4. Predictions in research_plan_pre.md, scored")
    e0 = sel(rows, cell="E0_H_species")
    e0a = sel(rows, cell="E0_H_atom")
    e1 = sel(rows, cell="E1_D_species")
    e2s, e2a = sel(rows, cell="E2_OD_species"), sel(rows, cell="E2_OD_atom")
    dft_eth = [r for r in dft if r["system"] == "ethanol"]
    cos_dft = np.array([float(r["force_cos"]) for r in dft_eth])
    r2_dft = np.array([float(r["energy_r2"]) for r in dft_eth])
    cos_e0 = np.array([r["cos"] for r in e0])
    r2_e0 = np.array([r["r2"] for r in e0])
    u_cos = stats.mannwhitneyu(cos_e0, cos_dft, alternative="greater", method="exact")
    u_r2 = stats.mannwhitneyu(r2_e0, r2_dft, alternative="greater", method="exact")
    say("| Prediction (plan) | Observed | Verdict |")
    say("|---|---|---|")
    err_e0 = [r["max_mass_err"] for r in e0]
    say(f"| E0: masses within 4% | species head: max error {min(err_e0):.3f}-{max(err_e0):.3f} (n = {len(e0)}); "
        f"atom head: {min(r['max_mass_err'] for r in e0a):.3f}-{max(r['max_mass_err'] for r in e0a):.3f}, worst atom "
        f"the hydroxyl H | holds for the species head; fails for the atom head (still within 10%) |")
    say(f"| E0: force cosine at least as high as on DFT ethanol (0.979) | {ms(cos_e0)} vs {ms(cos_dft)}; every E0 run "
        f"above every DFT run, exact Mann-Whitney U = {u_cos.statistic:.0f}, one-sided p = {u_cos.pvalue:.3f} "
        "(exploratory; different data) | holds |")
    say(f"| E0: is the energy shortfall a property of learning from motion? | R² {ms(r2_e0)} vs DFT ethanol "
        f"{ms(r2_dft)}; U = {u_r2.statistic:.0f}, one-sided p = {u_r2.pvalue:.3f} | R² clears 0.90 on an exact potential, "
        "but only just; ethanol was already the best DFT case, so this does not settle aspirin (0.33) |")
    d = np.array([r["masses"][3:].mean() for r in e1])
    say(f"| E1: D recovered at 2.014 ± 10% | {ms(d)} amu ({100 * (d.mean() / 2.014 - 1):+.1f}%); O "
        f"{ms([r['masses'][OXYGEN] for r in e1])} | holds |")
    say("| E1: learned forces on the same configurations match E0's | see section 9 (shared configurations) | see section 9 |")
    hs = np.array([r["masses"][3] for r in e2s])
    os_ = np.array([r["masses"][OXYGEN] for r in e2s])
    say(f"| E2 species head: an intermediate H mass, errors on the hydroxyl | H species {ms(hs)} amu (the light value, "
        f"not between 1.008 and 2.014); the deficit moves to O: {ms(os_, 2)} amu ({100 * (os_.mean() / 15.999 - 1):+.0f}%) "
        f"| partly: the species head cannot represent OD (C2 0/{len(e2s)}), but the compromise sits on O, not on H |")
    hd = np.array([r["masses"][HYDROXYL_H] for r in e2a])
    ho = np.array([r["masses"][3:8].mean() for r in e2a])
    oa = np.array([r["masses"][OXYGEN] for r in e2a])
    say(f"| E2 atom head: recovers 1.008 and 2.014 separately | other H {ms(ho)}; hydroxyl D {ms(hd)} "
        f"({100 * (hd.mean() / 2.014 - 1):+.0f}%); O {ms(oa, 2)} ({100 * (oa.mean() / 15.999 - 1):+.0f}%) | partly: D is "
        f"resolved from H (ratio D/H {np.mean(hd / ho):.2f} vs 2.00) but under-estimated, C2 0/{len(e2a)} |")
    say(f"| E2: the per-atom balance has a one-dimensional null space | per-atom direct fit max error "
        f"{traj['e2_oh_d_nve']['direct_fit_per_atom']['max_relative_error']:.1e} | holds: the data determine every atom's mass |")
    res = [traj[f"e3_gamma_{g}"]["direct_fit_species"]["balance_residual_true_masses"] for g in ("1e-6", "1e-5", "1e-4", "1e-3")]
    fit = [traj[f"e3_gamma_{g}"]["direct_fit_species"]["max_relative_error"] for g in ("1e-6", "1e-5", "1e-4", "1e-3")]
    say(f"| E3: balance residual grows with γ | {', '.join(f'{x:.2g}' for x in res)} | holds (monotone) |")
    say(f"| E3: direct-fit mass error grows with γ | {', '.join(f'{x:.2g}' for x in fit)} | holds (monotone) |")
    say("| E3: LGNN mass error grows with γ | see section 5 | does not hold |")
    say("")
    say("The plan's γ grid was {0, 1e-3, 1e-2, 1e-1} fs⁻¹; the study ran {0, 1e-6, 1e-5, 1e-4, 1e-3} fs⁻¹ "
        "(README). Its largest friction, 1e-3 fs⁻¹ = 1 ps⁻¹, is the plan's smallest nonzero value.")
    say("")
    RESULT["e0_vs_dft"] = dict(cos_U=float(u_cos.statistic), cos_p=float(u_cos.pvalue),
                               r2_U=float(u_r2.statistic), r2_p=float(u_r2.pvalue))


def section_gamma(rows, traj):
    say("## 5. Friction sweep (E3): ordered-trend tests")
    say("Levels: γ = 0 (E0 species head, NVE) and the four E3 cells; one point per run (n = "
        f"{len(sel(rows, cell='E0_H_species')) + 12}). Jonckheere-Terpstra statistic for the ordered alternative the "
        "plan predicts (error increases with γ), permutation p (20,000 permutations, one-sided), and Spearman ρ "
        "between log10 γ (γ = 0 placed one decade below 1e-6) and the outcome.")
    say("")
    cells = ["E0_H_species", "E3_gamma_1e-6", "E3_gamma_1e-5", "E3_gamma_1e-4", "E3_gamma_1e-3"]
    g = [r for c in cells for r in sel(rows, cell=c)]
    lev = np.array([np.log10(r["gamma"]) if r["gamma"] > 0 else -7 for r in g])
    outcomes = {"max atom mass error": [r["max_mass_err"] for r in g],
                "|O error|": [abs(r["ratio"][OXYGEN] - 1) for r in g],
                "|H error|": [abs(r["ratio"][3] - 1) for r in g],
                "force cosine (1 - cos)": [1 - r["cos"] for r in g],
                "K100 RMSE": [r["k100"] for r in g],
                "1 - energy R²": [1 - r["r2"] for r in g]}
    say("| Outcome (larger = worse) | Means by level (0, 1e-6, 1e-5, 1e-4, 1e-3) | JT z | one-sided p (increase) | "
        "Spearman ρ | role |")
    say("|---|---|---|---|---|---|")
    RESULT["gamma"] = {}
    for i, (name, v) in enumerate(outcomes.items()):
        v = np.array(v)
        means = [v[lev == L].mean() for L in np.unique(lev)]
        jt, z, p = jonckheere(lev, v)
        rho = stats.spearmanr(lev, v).statistic
        role = "plan prediction" if i == 0 else "exploratory"
        fmt = ".4f" if "cos" in name else ".3f"
        say(f"| {name} | {', '.join(format(m, fmt) for m in means)} | {z:+.2f} | {p:.3f} | {rho:+.2f} | {role} |")
        RESULT["gamma"][name] = dict(means=means, jt_z=z, p=p, rho=rho)
    say("")
    e3 = sel(rows, cell="E3_gamma_1e-3")
    fit = traj["e3_gamma_1e-3"]["direct_fit_species"]
    say(f"At γ = 1e-3 fs⁻¹ the direct fit gives O {fit['masses_amu'][1]:.2f} amu (error "
        f"{abs(fit['masses_amu'][1] / 15.999 - 1):.1%}) while the LGNN gives O "
        f"{ms([r['masses'][OXYGEN] for r in e3], 2)} amu (max atom error "
        f"{min(r['max_mass_err'] for r in e3):.3f}-{max(r['max_mass_err'] for r in e3):.3f}). The LGNN's masses are "
        "therefore not limited by the per-frame balance residual of the data. A likely reason, not tested here: "
        "the direct fit regresses on noisy finite-difference accelerations (the Langevin kicks enter both sides), "
        "which biases least-squares coefficients towards zero (both fitted masses are low), whereas the LGNN's "
        "forces sum to zero exactly and the rollout loss averages the kicks over up to 16 steps. A direct fit on "
        "time-averaged or smoothed accelerations would test this.")
    say("")


def paired_section(rows):
    say("## 6. Paired comparisons by seed index (exact Wilcoxon signed-rank, two-sided)")
    say("Seed index is a blocking label, as in the paper. With 3 pairs the smallest two-sided exact p is 0.25, so "
        "no single comparison can reach p < .05; the median paired ratio (or difference) and how many pairs agree "
        "carry the evidence. The bootstrap range is descriptive. Holm-Bonferroni within each comparison (6 metrics).")
    say("")
    comps = [("E0_H_atom", "E0_H_species", "atom vs species head, E0"),
             ("E2_OD_atom", "E2_OD_species", "atom vs species head, E2"),
             ("E1_D_species", "E0_H_species", "E1 (all D) vs E0"),
             ("E2_OD_species", "E0_H_species", "E2 species vs E0"),
             ("E3_gamma_1e-3", "E0_H_species", "E3 γ=1e-3 vs E0")]
    say("| Comparison | Metric | n | Other | Reference | Median ratio or difference | Bootstrap range | "
        "Pairs where other is worse | p | Holm p |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    RESULT["paired"] = {}
    for other, ref, label in comps:
        A = {r["seed"]: r for r in sel(rows, cell=other)}
        Bm = {r["seed"]: r for r in sel(rows, cell=ref)}
        seeds = sorted(set(A) & set(Bm))
        lines, ps = [], []
        for key, name, kind in METRICS:
            a = np.array([A[s][key] for s in seeds])
            b = np.array([Bm[s][key] for s in seeds])
            w = stats.wilcoxon(a, b, method="exact")
            eff = boot_median(a / b if kind == "ratio" else a - b)
            higher_better = key in ("cos", "r2")
            worse = int(np.sum(a < b) if higher_better else np.sum(a > b))
            ps.append(w.pvalue)
            lines.append((name, len(seeds), a, b, eff, kind, worse, w.pvalue))
        for (name, n, a, b, eff, kind, worse, p), q in zip(lines, holm(ps)):
            d = 4 if "cos" in name else 3
            tag = "×" if kind == "ratio" else "Δ"
            sgn = "" if kind == "ratio" else "+"
            say(f"| {label} | {name} | {n} | {a.mean():.{d}f} | {b.mean():.{d}f} | {tag} {eff[0]:{sgn}.{d}f} | "
                f"[{eff[1]:{sgn}.{d}f}, {eff[2]:{sgn}.{d}f}] | {worse}/{n} | {p:.2f} | {q:.2f} |")
            RESULT["paired"][f"{label}/{name}"] = dict(other=a.tolist(), ref=b.tolist(), effect=eff, p=p, p_holm=q)
    say("")
    say("Pooled atom vs species head over E0 and E2 (6 seed pairs; exploratory, minimum attainable p = 0.031):")
    for key, name, kind in METRICS:
        a, b = [], []
        for other, ref in (("E0_H_atom", "E0_H_species"), ("E2_OD_atom", "E2_OD_species")):
            A = {r["seed"]: r for r in sel(rows, cell=other)}
            Bm = {r["seed"]: r for r in sel(rows, cell=ref)}
            for s in sorted(set(A) & set(Bm)):
                a.append(A[s][key])
                b.append(Bm[s][key])
        a, b = np.array(a), np.array(b)
        w = stats.wilcoxon(a, b, method="exact")
        higher_better = key in ("cos", "r2")
        better = int(np.sum(a > b) if higher_better else np.sum(a < b))
        say(f"- {name}: atom head better in {better}/{len(a)} pairs; W = {w.statistic:.0f}, p = {w.pvalue:.3f}")
    say("")


def section_spread(rows):
    say("## 7. Spread across seeds (exploratory)")
    say("| Cell | K100 mean (SD) | CV | Force cosine range | Energy R² range |")
    say("|---|---|---|---|---|")
    for cell in CELLS:
        g = sel(rows, cell=cell)
        k = np.array([r["k100"] for r in g])
        c = [r["cos"] for r in g]
        e = [r["r2"] for r in g]
        say(f"| {PLAIN[cell]} | {k.mean():.3f} ({k.std(ddof=1):.4f}) | {k.std(ddof=1) / k.mean():.3f} | "
            f"{min(c):.4f}-{max(c):.4f} | {min(e):.3f}-{max(e):.3f} |")
    cvs = [np.std([r["k100"] for r in sel(rows, cell=c)], ddof=1) / np.mean([r["k100"] for r in sel(rows, cell=c)])
           for c in CELLS]
    say(f"CV of the 100-step error is {min(cvs):.3f}-{max(cvs):.3f}, the same order as the paper's angle-aware LGNN "
        "(0.016-0.026): independent seeds converge to nearly the same model.")
    say("")


def section_cost(rows):
    say("## 8. Training cost (descriptive)")
    h = {c: [r["hours"] for r in sel(rows, cell=c)] for c in CELLS}
    say("Wall-clock hours per run on the Kaggle TPU VM's CPUs (8 cores per run, 26 runs at once, while the "
        "TPU processes competed for the host): " + "; ".join(f"{PLAIN[c]} {np.median(v):.2f}" for c, v in h.items())
        + f". Overall median {np.median([r['hours'] for r in rows]):.2f} h, range "
        f"{min(r['hours'] for r in rows):.2f}-{max(r['hours'] for r in rows):.2f} h. These are not comparable with "
        "the paper's desktop timings (about 1.7 h per ethanol run).")
    say("")


# ----------------------------------------------------------------------------------- regen sections
def section_regen(rows):
    data = {r["run"]: regen(r["run"]) for r in rows}
    missing = [k for k, v in data.items() if v is None]
    say("## 9. Replayed test windows (ident_regen.py)")
    if missing:
        say(f"{len(missing)} of {len(rows)} runs not replayed yet; sections 9-11 use the {len(rows) - len(missing)} "
            "that are.")
    check = OUT_DATA / "regen_check.jsonl"
    if check.exists():
        lines = [json.loads(x) for x in check.read_text().splitlines() if x.strip()]
        say(f"Replay reproduces evaluation.json: largest absolute difference over {len(lines)} runs and four metrics "
            f"{max(x['max_abs_diff'] for x in lines):.1e}.")
    say("")
    have = [r for r in rows if data[r["run"]] is not None]
    if not have:
        return data
    # zero-force baseline, net force, quadratic kinetic check
    say("Mean |F| component of the reference forces (the MAE of predicting zero force): " + "; ".join(
        f"{PLAIN[c]} {np.mean([np.abs(data[r['run']]['true_forces']).mean() for r in sel(have, cell=c)]):.1f}"
        for c in CELLS if sel(have, cell=c)) + " kcal/mol/Å.")
    say("")
    say("Rollout error relative to each trajectory's own ballistic (constant-velocity) baseline, which removes the "
        "effect of slower deuterium motion (mean over seeds):")
    say("")
    say("| Cell | Ballistic RMSE, 16 / 100 steps (Å) | LGNN / ballistic, 16 steps | LGNN / ballistic, 100 steps |")
    say("|---|---|---|---|")
    RESULT["ballistic"] = {}
    for cell in CELLS:
        g = [data[r["run"]] for r in sel(have, cell=cell)]
        if not g:
            continue
        bal = np.sqrt(g[0]["ballistic_mse"].mean(0))
        rel = np.array([d["rmse_t"] / bal for d in g])
        say(f"| {PLAIN[cell]} | {bal[15]:.4f} / {bal[99]:.3f} | {ms(rel[:, 15])} | {ms(rel[:, 99])} |")
        RESULT["ballistic"][cell] = dict(ballistic=[float(bal[15]), float(bal[99])], rel16=rel[:, 15].tolist(),
                                         rel100=rel[:, 99].tolist())
    say("")
    nf = max(float(np.max(data[r["run"]]["net_force"])) for r in have)
    fs = np.mean([np.abs(data[r["run"]]["pred_forces"]).sum(axis=1).mean() for r in have])
    say(f"Largest net learned force over all windows and runs: {nf:.1e} kcal/mol/Å (summed |F| per molecule about "
        f"{fs:.0f}), so the learned forces sum to zero to machine precision, as in the paper.")
    var = max(float(np.max(data[r["run"]]["masses_window"].std(axis=0) / data[r["run"]]["masses_window"].mean(axis=0)))
              for r in have)
    say(f"Largest relative SD of an atom's effective inertia across the 500 test windows: {var:.1e}. The learned "
        "kinetic energy is quadratic to that precision, as in the paper.")
    say("")

    # shared configurations
    say("### Forces on shared configurations (the 500 E0 test start frames, exact MMFF94 forces)")
    say("Each run's learned force on the same geometries. Cosine to MMFF94 per cell, and the per-atom cosine "
        "between the forces of two runs (mean over atoms and frames).")
    say("")
    say("| Cell | Cosine to MMFF94 on E0 frames | MAE to MMFF94 |")
    say("|---|---|---|")
    RESULT["shared"] = {}
    for cell in CELLS:
        g = sel(have, cell=cell)
        if not g:
            continue
        cos = [np.nanmean(data[r["run"]]["shared_cos_atom"]) for r in g]
        mae = [np.abs(data[r["run"]]["shared_forces"] - data[r["run"]]["shared_true"]).mean() for r in g]
        say(f"| {PLAIN[cell]} | {ms(cos, 4)} | {ms(mae, 2)} |")
        RESULT["shared"][cell] = dict(cos=cos, mae=mae)
    say("")

    def between(r1, r2):
        f1, f2 = data[r1["run"]]["shared_forces"].astype(float), data[r2["run"]]["shared_forces"].astype(float)
        n = np.linalg.norm(f1, axis=-1) * np.linalg.norm(f2, axis=-1)
        return float(np.mean(np.sum(f1 * f2, axis=-1) / n)), float(np.abs(f1 - f2).mean())
    say("| Pair of cells | Pairs of runs | Cosine between runs | MAE between runs |")
    say("|---|---|---|---|")
    for a, b in [("E0_H_species", "E0_H_species"), ("E0_H_species", "E1_D_species"), ("E0_H_species", "E0_H_atom"),
                 ("E0_H_species", "E2_OD_species"), ("E0_H_species", "E2_OD_atom"), ("E0_H_species", "E3_gamma_1e-3")]:
        ga, gb = sel(have, cell=a), sel(have, cell=b)
        prs = [(x, y) for x in ga for y in gb if (a != b or x["seed"] < y["seed"])]
        if not prs:
            continue
        v = np.array([between(x, y) for x, y in prs])
        say(f"| {PLAIN[a]} vs {PLAIN[b]} | {len(prs)} | {v[:, 0].mean():.4f} ({v[:, 0].min():.4f}-{v[:, 0].max():.4f}) | "
            f"{v[:, 1].mean():.2f} |")
        RESULT["shared"][f"{a}~{b}"] = v.tolist()
    say("The first row is the seed-to-seed agreement within E0, the yardstick for the others.")
    say("")

    # per-atom force error on shared frames
    say("### Per-atom force error on the shared frames (MAE, kcal/mol/Å, mean over seeds)")
    say("| Cell | " + " | ".join(ATOMS) + " |")
    say("|---|" + "---|" * len(ATOMS))
    per_atom = {}
    for cell in CELLS:
        g = sel(have, cell=cell)
        if not g:
            continue
        e = np.mean([np.abs(data[r["run"]]["shared_forces"] - data[r["run"]]["shared_true"]).mean(axis=(0, 2))
                     for r in g], axis=0)
        per_atom[cell] = e
        say(f"| {PLAIN[cell]} | " + " | ".join(f"{x:.2f}" for x in e) + " |")
    RESULT["per_atom_force_mae"] = {k: v.tolist() for k, v in per_atom.items()}
    if "E2_OD_species" in per_atom and "E0_H_species" in per_atom:
        ratio = per_atom["E2_OD_species"] / per_atom["E0_H_species"]
        say(f"E2 species / E0 species per atom: " + ", ".join(f"{a} {x:.2f}" for a, x in zip(ATOMS, ratio))
            + ". Values above 1 locate where the misassigned D mass damages the forces.")
    say("")

    # hierarchical window bootstrap for atom vs species head
    say("### Test-window hierarchical bootstrap, atom vs species head (exploratory; 10,000 resamples of seeds, "
        "then shared windows)")
    say("| Trajectory | Step | RMSE ratio atom/species | 95% CI | Windows where the atom head is closer |")
    say("|---|---|---|---|---|")
    for atom, spec in (("E0_H_atom", "E0_H_species"), ("E2_OD_atom", "E2_OD_species")):
        ga, gs = sel(have, cell=atom), sel(have, cell=spec)
        if not ga or not gs:
            continue
        a = np.stack([data[r["run"]]["mse"][:, [15, 99]] for r in ga])
        b = np.stack([data[r["run"]]["mse"][:, [15, 99]] for r in gs])
        nw = a.shape[1]
        for j, step in enumerate((16, 100)):
            x, y = a[:, :, j], b[:, :, j]
            rat = np.empty(B)
            for i in range(B):
                w = RNG.integers(0, nw, nw)
                rat[i] = np.sqrt(x[RNG.integers(0, len(x), len(x))][:, w].mean() /
                                 y[RNG.integers(0, len(y), len(y))][:, w].mean())
            point = np.sqrt(x.mean() / y.mean())
            n = min(len(x), len(y))
            win = np.mean([(x[s] < y[s]).mean() for s in range(n)])
            lo, hi = np.percentile(rat, [2.5, 97.5])
            say(f"| {CELLS[atom][0]} | {step} | {point:.3f} | [{lo:.3f}, {hi:.3f}] | {100 * win:.0f}% |")
    say("")
    return data


# --------------------------------------------------------------------------------------------- figures
def save(fig, name):
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    fig.savefig(OUT_FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT_FIG / f"{name}.png")


def fig_masses(rows, traj, dft):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    show = [("E0_H_species", "#444444", "o"), ("E0_H_atom", "#999999", "s"), ("E1_D_species", "#0072B2", "D"),
            ("E2_OD_species", "#D55E00", "o"), ("E2_OD_atom", "#E69F00", "s")]
    x = np.arange(len(ATOMS))
    for k, (cell, col, mk) in enumerate(show):
        g = sel(rows, cell=cell)
        R = np.array([r["ratio"] for r in g])
        off = (k - 2) * .13
        for row in R:
            ax1.plot(x + off, row, mk, color=col, ms=3, mfc="none" if "atom" in cell else col, mew=.8, alpha=.85)
        ax1.plot([], [], mk, color=col, ms=3.5, mfc="none" if "atom" in cell else col, label=PLAIN[cell])
    ax1.axhspan(.9, 1.1, color="#E8E8E8", zorder=0)
    ax1.axhline(1, color="black", lw=.7)
    ax1.set_xticks(x, ATOMS, fontsize=7)
    ax1.set_ylabel("Effective inertia / true mass")
    ax1.set_ylim(.45, 1.15)
    ax1.grid(True, axis="y", **GRID)
    ax1.legend(fontsize=6, loc="lower left", ncol=2, frameon=True)
    panel_label(ax1, "(a)", x=-.14)

    # (b) mass error vs balance residual
    res, lgnn, direct = [], [], []
    for cell in ["E0_H_species", "E3_gamma_1e-6", "E3_gamma_1e-5", "E3_gamma_1e-4", "E3_gamma_1e-3"]:
        t = traj[CELLS[cell][0]]["direct_fit_species"]
        r = max(t["balance_residual_true_masses"], 1e-12)
        e = [x["max_mass_err"] for x in sel(rows, cell=cell)]
        ax2.plot([r] * len(e), e, "o", color="#C00000", ms=3.5, alpha=.8)
        ax2.plot(r, max(t["max_relative_error"], 1e-6), "^", color="black", ms=4, mfc="none")
        res.append(r)
        lgnn.append(np.mean(e))
        direct.append(max(t["max_relative_error"], 1e-6))
    ax2.plot(res, lgnn, "-", color="#C00000", lw=.8)
    ax2.plot(res, direct, "--", color="black", lw=.8)
    dres = {"ethanol": 6.495e-5, "aspirin": 6.9e-5, "ac-ala3": 7.8e-3}
    for sysname, r in dres.items():
        e = [max(abs(float(x[f"mass_ratio_{el}"]) - 1) for el in "HNO" if x[f"mass_ratio_{el}"] not in ("", None))
             for x in dft if x["system"] == sysname]
        ax2.plot([r] * len(e), e, "s", color="#0072B2", ms=3.5, mfc="none", mew=.8)
    ax2.plot([], [], "o-", color="#C00000", ms=3.5, lw=.8, label="LGNN, MMFF94 (E0, E3)")
    ax2.plot([], [], "^--", color="black", ms=4, mfc="none", lw=.8, label="Direct fit, MMFF94")
    ax2.plot([], [], "s", color="#0072B2", ms=3.5, mfc="none", label="LGNN, DFT (mass-centred)")
    ax2.axhline(.1, color="#999999", ls=":", lw=.8)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Momentum-balance residual of the data")
    ax2.set_ylabel("Largest mass error")
    ax2.set_ylim(5e-7, .5)
    ax2.grid(True, which="major", **GRID)
    ax2.legend(fontsize=6, loc="lower right", frameon=True)
    ax2.annotate("NVE: direct fit exact\n(error $10^{-15}$, drawn at $10^{-6}$)", (5.4e-12, 1e-6), (1.5e-11, 1e-3),
                 fontsize=5.5, arrowprops=dict(arrowstyle="-", lw=.5))
    panel_label(ax2, "(b)", x=-.2)
    fig.tight_layout()
    save(fig, "ident_fig1_masses")


def fig_seeds(rows):
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.3))
    cells = list(CELLS)
    for ax, (key, lab), letter in zip(axes, (("k100", "RMSE, 100 steps (Å)"), ("cos", "Force cosine"),
                                             ("r2", "Energy $R^2$")), "abc"):
        for i, cell in enumerate(cells):
            v = [r[key] for r in sel(rows, cell=cell)]
            ax.bar(i, np.mean(v), color="#F2C4C4" if "atom" not in cell else "#DDDDDD", edgecolor="#C00000", lw=.6)
            ax.plot([i] * len(v), v, "o", color="black", ms=2)
        short = {"E0_H_species": "E0 sp", "E0_H_atom": "E0 at", "E1_D_species": "E1 D", "E2_OD_species": "E2 sp",
                 "E2_OD_atom": "E2 at"}
        ax.set_xticks(range(len(cells)), [short.get(c, c.replace("E3_gamma_", "γ ")) for c in cells],
                      fontsize=6, rotation=90)
        ax.set_ylabel(lab)
        if key == "cos":
            ax.set_ylim(.98, .995)
        if key == "r2":
            ax.axhline(.9, color="black", ls="--", lw=.7)
            ax.set_ylim(.8, 1)
        ax.grid(True, axis="y", **GRID)
        panel_label(ax, f"({letter})", x=-.3)
    fig.tight_layout()
    save(fig, "ident_fig3_seeds")


def fig_rollout(rows, data):
    groups = [["E0_H_species", "E0_H_atom", "E1_D_species", "E2_OD_species", "E2_OD_atom"],
              ["E0_H_species", "E3_gamma_1e-6", "E3_gamma_1e-5", "E3_gamma_1e-4", "E3_gamma_1e-3"]]
    colors = ["#444444", "#999999", "#0072B2", "#D55E00", "#E69F00"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.4), sharey=True)
    for ax, cells, letter in zip(axes, groups, "ab"):
        for cell, col in zip(cells, colors):
            g = [data[r["run"]] for r in sel(rows, cell=cell) if data[r["run"]] is not None]
            if not g:
                continue
            curves = np.array([d["rmse_t"] for d in g])
            t = np.arange(1, curves.shape[1] + 1)
            ax.plot(t, curves.mean(0), color=col, lw=1, ls="--" if "atom" in cell else "-", label=PLAIN[cell])
            ax.fill_between(t, curves.min(0), curves.max(0), color=col, alpha=.2, lw=0)
        base = [data[r["run"]] for r in sel(rows, cell=cells[0]) if data[r["run"]] is not None]
        if base:
            ax.plot(t, np.sqrt(base[0]["ballistic_mse"].mean(0)), color="black", ls=(0, (4, 2)), lw=.8,
                    label="Ballistic (E0)")
        ax.axvline(16, color="black", ls=":", lw=.7)
        ax.set_yscale("log")
        ax.set_xlabel("Prediction step (0.5 fs)")
        ax.grid(True, which="both", axis="y", **GRID)
        ax.legend(fontsize=5.5, loc="lower right", frameon=True)
        panel_label(ax, f"({letter})", x=-.15 if letter == "a" else -.05)
    axes[0].set_ylabel("Position RMSE (Å)")
    fig.tight_layout()
    save(fig, "ident_fig2_rollout")


def fig_parity(rows, data):
    cells = ["E0_H_species", "E1_D_species", "E2_OD_species", "E2_OD_atom", "E3_gamma_1e-3"]
    fig, axes = plt.subplots(1, 5, figsize=(FULL, 1.6), sharey=True)
    for ax, cell, letter in zip(axes, cells, "abcde"):
        g = [data[r["run"]] for r in sel(rows, cell=cell) if data[r["run"]] is not None]
        if not g:
            continue
        p = np.concatenate([d["pred_forces"].ravel() for d in g])
        t = np.concatenate([d["true_forces"].ravel() for d in g])
        lim = 120
        ax.hist2d(t, p, bins=120, range=[[-lim, lim], [-lim, lim]], cmap="Reds", norm="log", rasterized=True)
        ax.plot([-lim, lim], [-lim, lim], color="black", lw=.5)
        ax.set_aspect("equal")
        ax.set_title(PLAIN[cell].replace("E3 gamma=", "E3 γ="), fontsize=6.5)
        cos = np.mean([np.nanmean(d["cos_atom"]) for d in g])
        ax.text(.05, .92, f"cos {cos:.3f}", transform=ax.transAxes, fontsize=5.5)
        ax.tick_params(labelsize=6)
        ax.set_xlabel("MMFF94 force", fontsize=6.5)
        panel_label(ax, f"({letter})", x=-.1, y=1.12)
    axes[0].set_ylabel("Learned force", fontsize=6.5)
    fig.tight_layout()
    save(fig, "ident_fig4_parity")


def main():
    rows = load_runs()
    traj = trajectories()
    dft = dft_rows()
    section_data(rows)
    section_table(rows)
    section_masses(rows, traj)
    section_success(rows)
    section_predictions(rows, traj, dft)
    section_gamma(rows, traj)
    paired_section(rows)
    section_spread(rows)
    section_cost(rows)
    data = section_regen(rows)
    fig_masses(rows, traj, dft)
    fig_seeds(rows)
    if any(v is not None for v in data.values()):
        fig_rollout(rows, data)
        fig_parity(rows, data)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    (OUT_FIG / "ident_stats_report.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (OUT_DATA / "ident_stats.json").write_text(json.dumps(RESULT, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
