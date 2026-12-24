"""Contacts, broken bonds, kinetic energy, spectra, torsions and drift for the simulations of the revision runs, with the definitions of runs/physical_observables
(observables.py, collapse.py). Windows of the wall models are compared with the post hoc wall in runs/physical_observables. WSL: python observables.py SYSTEM -> observables_SYSTEM.json"""
import sys, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[1]; O = R/"runs/physical_observables"; sys.path.insert(0, str(O))
from observables import vdos, smooth, ov, dih, tors, bl, hist, cen, REF, CFG, MASS
from collapse import pairs, closest
s = sys.argv[1]; meta = json.loads((R/"runs"/CFG[s]/"config.json").read_text()); a, b = meta["split"][-1]; dt = meta["dt_fs"]
with np.load(REF[s]) as d: full = d["R"][:b]; z = (d["z"] if d["z"].ndim == 1 else d["z"][0]).astype(int)
raw = full[a:]; m = np.array([MASS[i] for i in z]); out = {}; k1 = round(1000/dt)
kin = lambda x: (m[:, None]*np.gradient(np.asarray(x, float), dt, axis=0)**2).sum((1, 2))
F = {"posthoc_wall": sorted(O.glob(f"traj/{s}wall_M3_s*.npz")) if s != "ethanol" else [], "original": sorted(O.glob(f"traj/{s}_M3_s*.npz"))}
for v in ("wall", "forces", "forces+wall"): F[v] = sorted(H.glob(f"traj/{s}_{v}_s*.npz"))
B = np.load(next(g for f in F.values() for g in f))["bonds"]; Q = tors(z, B); P = pairs(len(z), B); lo = closest(full, P, z).min(); thr = lo-.3; f, ref = vdos([raw], m, dt); K0 = kin(raw).mean(); tr = [hist(dih(raw, q)) for q in Q]; L0 = bl(raw, B).mean(0)
N = len(z); PI_ = np.triu_indices(N, 1); edges = np.arange(0, 20.0001, .05)  # h(r): all pair distances, normalised to 1; error = integral |h_model - h_ref| dr (0 to 2)
def hr(x):
    c = 0
    for i in range(0, len(x), 2000): y = np.asarray(x[i:i+2000], float); c = c+np.histogram(np.linalg.norm(y[:, PI_[0]]-y[:, PI_[1]], axis=-1), edges)[0]
    return c/c.sum()
h0 = hr(raw[::10]); half = len(raw)//2; noise = dict(hr_halves=float(np.abs(hr(raw[:half:10])-hr(raw[half::10])).sum()), kinetic_blocks=[float(x) for x in kin(raw)[:len(raw)//k1*k1].reshape(-1, k1).mean(1)/K0])
for v, files in F.items():
    if v == "original" and s != "ethanol": continue
    rows = []
    for g in files:
        d = np.load(g); X = d["R"]; ok = np.isnan(d["fail_ps"]); c = closest(X, P, z); bad = ~(c >= thr); t = [float((q.argmax()+1)*dt/1000) if q.any() else None for q in bad]
        r = dict(run=g.stem, masses={int(e): float(d["masses"][z == e].mean()) for e in set(z.tolist())}, contacts=int(bad.any(1).sum()), contact_ps=t, broken=int((~ok).sum()), n=len(X), contact_free_ps=float(np.mean([20. if q is None else q for q in t])), intact_ps=float(np.nanmean(np.where(ok, 20., d["fail_ps"]))))
        if ok.any():
            Y = X[ok]; E = d["energy"][ok]; _, q = vdos(list(Y), m, dt); Z = Y.reshape(-1, *Y.shape[2:])
            r.update(kinetic_ratio=float(np.mean([kin(x).mean() for x in Y])/K0), overlap=ov(smooth(q), smooth(ref)), XH=cen(f, q, 2500, 4000), torsion=float(np.mean([ov(hist(dih(Z, u)), h) for u, h in zip(Q, tr)])),
                     drift_kJ=float(np.abs(E[:, -k1:].mean(1)-E[:, :k1].mean(1)).max()*4.184), closest_median_A=float(np.median(c[ok].min(1))), hr_error=float(np.abs(hr(Z[::10])-h0).sum()), kinetic_blocks=[float(v) for v in np.mean([kin(x)[:len(x)//k1*k1].reshape(-1, k1).mean(1) for x in Y], 0)/K0], kinetic_dev=float(abs(np.mean([kin(x).mean() for x in Y])/K0-1)), bond_max_shift_pm=float(100*np.abs(bl(Z, B).mean(0)-L0).max()))
        rows.append(r)
    if rows:
        ms = lambda k: [float(np.mean([r[k] for r in rows if k in r])), float(np.std([r[k] for r in rows if k in r], ddof=1)) if sum(k in r for r in rows) > 1 else None] if any(k in r for r in rows) else None
        out[v] = dict(runs=rows, contacts=f"{sum(r['contacts'] for r in rows)}/{sum(r['n'] for r in rows)}", broken=sum(r["broken"] for r in rows), **{k: ms(k) for k in ("kinetic_ratio", "overlap", "XH", "torsion", "drift_kJ", "closest_median_A", "contact_free_ps", "intact_ps", "hr_error", "kinetic_dev")}, drift_max=max((r["drift_kJ"] for r in rows if "drift_kJ" in r), default=None))
        print(s, v, {k: x for k, x in out[v].items() if k != "runs"}, flush=True)
A, W = ({r["run"][-1]: r for r in out.get(k, dict(runs=[]))["runs"]} for k in ("posthoc_wall", "wall"))
if all(k in A and k in W for k in "012"):  # seed-paired, wall during training minus wall added afterwards; 95% t interval, 2 degrees of freedom
    out["paired_wall_minus_posthoc"] = {}
    for q in ("kinetic_dev", "kinetic_ratio", "overlap", "torsion", "hr_error", "drift_kJ", "contact_free_ps"):
        if all(q in A[k] and q in W[k] for k in "012"): D = np.array([W[k][q]-A[k][q] for k in "012"]); e = 4.302653*D.std(ddof=1)/3**.5; out["paired_wall_minus_posthoc"][q] = dict(each=D.tolist(), mean=float(D.mean()), ci95=[float(D.mean()-e), float(D.mean()+e)]); print("paired", q, out["paired_wall_minus_posthoc"][q])
out["reference"] = dict(noise, closest_A=float(lo), threshold_A=float(thr), XH=cen(f, ref, 2500, 4000)); (H/f"observables_{s}.json").write_text(json.dumps(out, indent=1))
