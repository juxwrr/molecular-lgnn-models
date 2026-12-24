"""Added 2026-12-23 AFTER seeing the energy R2 of ala3 wall s0 (exploratory, not in PLAN.md): how much of the energy error comes from the wall term itself?
On the 500 test start frames: R2 and RMSE of the learned potential without the wall, with it, and the wall energy and its worst pairs.
WSL: python wall_energy.py SYSTEM wall SEED   or   python wall_energy.py SYSTEM posthoc SEED RUN_DIR"""
import sys, json
from pathlib import Path
import numpy as np
from variants import ml, DATA, H, K_WALL, far_pairs, pair_minimum
s, v, k = sys.argv[1:4]; run = Path(sys.argv[4]) if len(sys.argv) > 4 else H/s/f"{v}_s{k}"
meta = json.loads((run/"config.json").read_text()); ml.enable_jax("float64"); jax, jnp = ml.jax, ml.jnp
raw, z = ml.load_positions(DATA[s][0]); mt = ml.file_masses(DATA[s][0], z); a0, b0 = meta["split"][0]
c = ml.Config(**{"graph_version": 1, **meta["architecture"]}); mod = ml.MolecularModel(c, z, np.asarray(meta["reference_A"]), meta["velocity_scales"], meta.get("feature_stats"), mt); p = ml.load_weights(run/"best.npz", c, len(z))
a, b = meta["split"][-1]; te = raw[a:b]-np.asarray(meta.get("offset_A", 0.)); i = ml.random_starts(np.random.default_rng(3079), te, 100, 500, 2); q = te[i]
with np.load(DATA[s][0]) as d: E = np.asarray(d["E"]).reshape(-1)[i+a].astype(float)*4.184
e = json.loads((run/"evaluation.json").read_text()) if (run/"evaluation.json").exists() else {}
P = far_pairs(z, np.asarray(meta["reference_A"])); dm = pair_minimum(raw[a0:b0], P)
al = float(np.asarray(mod.base_mass(p, "kin_mass", mod.mass_input, jnp))[int(np.argmax(np.asarray(z) == 6))])/ml.MASSES[1]
V = np.asarray(jax.jit(jax.vmap(lambda x: mod.graph(p, x, jnp)))(q))/(al*ml.KCAL)*4.184
D = np.linalg.norm(q[:, P[:, 0]]-q[:, P[:, 1]], axis=-1); pen = np.maximum(dm-D, 0.); W = .5*K_WALL*(pen**2).sum(1)*4.184
def sc(x): r = (x-x.mean())-(E-E.mean()); return dict(R2=float(1-(r**2).sum()/((E-E.mean())**2).sum()), rmse_kJ=float(np.sqrt((r**2).mean())))
w = np.argsort(-(pen**2).mean(0))[:5]
o = dict(run=str(run.name), alpha=al, alpha_eval=e.get("carbon_gauge"), R2_eval=e.get("static_potential_offset_R2"), learned_only=sc(V), with_wall=sc(V+W), energy_sd_kJ=float(E.std()), wall_sd_kJ=float(W.std()), wall_mean_kJ=float(W.mean()), wall_max_kJ=float(W.max()), frames_with_wall=float((W > 0).mean()), frames_wall_over_4kJ=float((W > 4.184).mean()), max_penetration_A=float(pen.max()),
         corr_wall_reference=float(np.corrcoef(W, E)[0, 1]), corr_wall_learned=float(np.corrcoef(W, V)[0, 1]), worst_pairs=[dict(pair=P[j].tolist(), z=[int(z[P[j][0]]), int(z[P[j][1]])], dmin_A=float(dm[j]), frames=float((pen[:, j] > 0).mean()), max_A=float(pen[:, j].max())) for j in w])
(H/"wall_energy").mkdir(exist_ok=True); (H/f"wall_energy/{s}_{v}_s{k}.json").write_text(json.dumps(o, indent=1)); print(s, v, k, json.dumps(o))
