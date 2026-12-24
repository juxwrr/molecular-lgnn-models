"""Every run, mean, SD and seed-paired differences with t intervals (PLAN.md, analysis rules). python summarise.py -> summary.json, summary.txt
The trained model is the unit. Differences are variant - reference; log ratios for RMSE and MAE, shown as percent."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[1]; T95, T90, PI = 4.302653, 2.919986, 4.302653*(4/3)**.5  # t quantiles with 2 degrees of freedom; prediction factor for n = 3
TRUE = {"1": 1.008, "7": 14.007, "8": 15.999}; C = R/"runs/constant_centering"; I = R/"runs/ident_kaggle/20261208-225520/ident/float64"
REF = {"ethanol": C/"ethanol/M3_s{}", "aspirin": C/"aspirin/M3_s{}", "ala3": R/"runs/md22_oci/md22/M3_s{}"}
SETS = {"ethanol": ["forces", "noangle", "dist13", "stride2", "stride4", "stride8", "long", "extfield"], "aspirin": ["wall", "forces"], "ala3": ["wall", "forces"], "mmff_aspirin_E0": ["base"], "mmff_aspirin_E1": ["base"]}
MARGIN = dict(cosine=.005, r2=.02, mae=.05, rmse16_pm=.05, rmse100_pm=.05, m1_err_pct=1., m7_err_pct=1., m8_err_pct=1.); LOG = {"mae", "rmse16_pm", "rmse100_pm"}
sd_e = json.loads((H/"reference_energy.json").read_text()) if (H/"reference_energy.json").exists() else {}; out = {}; txt = []
def say(*a): print(*a); txt.append(" ".join(str(x) for x in a))
def load(d, s, k):
    if not (d/"evaluation.json").exists() or not (d/"evaluation.json").stat().st_size: return None
    e = json.loads((d/"evaluation.json").read_text()); r = json.loads((d/"result.json").read_text()); t = {**TRUE, **({"1": 2.014} if s.endswith("E1") else {})}; r2 = e["static_potential_offset_R2"]
    assert e["windows"] == 500 and all(np.isfinite(e[x]) for x in ("rmse_K16_A", "rmse_K100_A", "force_cosine", "static_potential_offset_R2")), d
    known = "forces_s" in d.name  # true masses are given, so mass errors say nothing
    return dict(seed=k, mae=e["force_component_MAE_kcal_mol_A"]*41.84, cosine=e["force_cosine"], r2=r2, energy_rmse_kJ=float(sd_e[s]["energy_sd_kJ_mol"]*max(1-r2, 0)**.5) if s in sd_e else None, rmse16_pm=e["rmse_K16_A"]*100, rmse100_pm=e["rmse_K100_A"]*100,
                **{f"m{z}_err_pct": 100*(e["mass_amu"][z]/t[z]-1) for z in t if z in e["mass_amu"] and not known}, m1_amu=e["mass_amu"]["1"], status=r["status"], best_step=r["best_step"])
def paired(x, y, k):
    d = np.array([np.log(b/a) if k in LOG else b-a for a, b in zip(x, y)]); m = d.mean(); h = d.std(ddof=1)/3**.5; g = MARGIN[k]; lo, hi = (np.log(1-g), np.log(1+g)) if k in LOG else (-g, g)
    ex = abs(m) > T95*h; big = m < lo or m > hi; same = len(set(np.sign(d))) == 1
    lab = "clear" if ex and same and big else "small" if ex and not big else "equivalent" if m-T90*h > lo and m+T90*h < hi else "unresolved"
    f = (lambda v: float(100*(np.exp(v)-1))) if k in LOG else float
    return dict(unit="percent change" if k in LOG else "difference", mean=f(m), ci95=[f(m-T95*h), f(m+T95*h)], each=[f(v) for v in d], label=lab)
def show(name, rows):
    ks = [k for k in rows[0] if k not in ("seed", "status", "best_step") and rows[0][k] is not None]; A = {k: np.array([r[k] for r in rows]) for k in ks}
    say(f"\n{name}  n={len(rows)}  best steps {[r['best_step'] for r in rows]}" + ("" if all(r["status"] == "completed" for r in rows) else f"  STATUS {[r['status'] for r in rows]}"))
    for k in ks: say(f"   {k:14}", " ".join(f"{v:9.4f}" for v in A[k]), f"  mean {A[k].mean():.4f}" + (f"  SD {A[k].std(ddof=1):.4f}" if len(rows) > 1 else ""))
    return {k: dict(mean=float(A[k].mean()), sd=float(A[k].std(ddof=1)) if len(rows) > 1 else None) for k in ks}
G = {}
for s, vs in SETS.items():
    if s in REF: G[s] = [load(Path(str(REF[s]).format(k)), s, k) for k in range(3)]; out[f"{s}/reference"] = dict(runs=G[s], stats=show(f"{s}/reference", G[s]))
    for v in vs:
        rows = [r for r in (load(H/s/f"{v}_s{k}", s, k) for k in range(3)) if r]
        if not rows: continue
        o = out[f"{s}/{v}"] = dict(runs=rows, stats=show(f"{s}/{v}", rows)); g = G.get(s)
        if v == "long": o["prediction"] = {}
        if g and len(rows) == 3:
            o["paired"] = {k: paired([r[k] for r in g], [r[k] for r in rows], k) for k in MARGIN if k in rows[0]}
            for k, p in o["paired"].items(): say(f"      vs reference {k:12} {p['mean']:+.4g} [{p['ci95'][0]:+.4g}, {p['ci95'][1]:+.4g}] {p['unit']}: {p['label']}")
        if v == "long":
            for k in MARGIN:
                if k not in rows[0]: continue
                a = np.array([r[k] for r in g]); lo, hi = a.mean()-PI*a.std(ddof=1), a.mean()+PI*a.std(ddof=1); x = rows[0][k]; o["prediction"][k] = dict(value=x, seed0=g[0][k], interval=[float(lo), float(hi)], outside=bool(x < lo or x > hi)); say(f"      long {k:12} {x:.4f}  seed 0 at 20 000 updates {g[0][k]:.4f}  95% prediction [{lo:.4f}, {hi:.4f}]  outside: {x < lo or x > hi}")
fd = json.loads((R/"runs/coarse_forces/fd_ethanol.json").read_text())
for v, dt in (("reference", "0.5"), ("stride2", "1.0"), ("stride4", "2.0"), ("stride8", "4.0")):  # model against finite differences at the same spacing
    o = out.get(f"ethanol/{v}")
    if o:
        r = np.log([x["mae"]/fd[dt]["MAE_kJ_mol_nm"] for x in o["runs"]]); m = r.mean(); h = r.std(ddof=1)/len(r)**.5*T95 if len(r) == 3 else np.nan
        o["mae_over_fd"] = dict(spacing_fs=float(dt), fd=fd[dt], ratio=float(np.exp(m)), ci95=[float(np.exp(m-h)), float(np.exp(m+h))]); say(f"\nspacing {dt} fs: model MAE / finite-difference MAE = {np.exp(m):.3f} [{np.exp(m-h):.3f}, {np.exp(m+h):.3f}]; all seeds meet cosine .90 and masses within 10%: {all(x['cosine'] >= .9 and abs(x['m1_err_pct']) < 10 and abs(x['m8_err_pct']) < 10 for x in o['runs'])}")
a, b = (out.get(f"mmff_aspirin_{x}/base", {}).get("runs", []) for x in ("E0", "E1"))
if len(a) == len(b) == 3:
    r = np.log([y["m1_amu"]/x["m1_amu"] for x, y in zip(a, b)]); m, h = r.mean(), T95*r.std(ddof=1)/3**.5; out["isotope_ratio"] = dict(each=np.exp(r).tolist(), mean=float(np.exp(m)), ci95=[float(np.exp(m-h)), float(np.exp(m+h))], true=2.014/1.008); say("\nH mass ratio E1/E0", out["isotope_ratio"])
(H/"summary.json").write_text(json.dumps(out, indent=1)); (H/"summary.txt").write_text("\n".join(txt)+"\n", encoding="utf-8")
