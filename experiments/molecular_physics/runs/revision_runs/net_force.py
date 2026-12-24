"""Is the learned force translation invariant? On the 500 test start frames: |sum_i F_i| / sum_i |F_i| (measure used for the decoupled LNN), the RMS net-force component against the RMS DFT force component,
and for extfield the spread of the external term over the frames (a constant term has no effect). WSL: python net_force.py SYSTEM VARIANT SEED [RUN_DIR] -> net_force/SYSTEM_VARIANT_sSEED.json"""
import sys, json
from pathlib import Path
import numpy as np
from variants import ml, patch, DATA, H
s, v, k = sys.argv[1:4]; run = Path(sys.argv[4]) if len(sys.argv) > 4 else H/s/f"{v}_s{k}"
if v in ("extfield", "noangle", "dist13"): patch(v)
meta = json.loads((run/"config.json").read_text()); ml.enable_jax("float64"); jax, jnp = ml.jax, ml.jnp; raw, z = ml.load_positions(DATA[s][0]); mt = ml.file_masses(DATA[s][0], z)
c = ml.Config(**{"graph_version": 1, **meta["architecture"]}); mod = ml.MolecularModel(c, z, np.asarray(meta["reference_A"]), meta["velocity_scales"], meta.get("feature_stats"), mt); p = ml.load_weights(run/"best.npz", c, len(z))
a, b = meta["split"][-1]; te = raw[a:b]-np.asarray(meta["offset_A"]); i = ml.random_starts(np.random.default_rng(3079), te, 100, 500, 2); q = te[i]
with np.load(DATA[s][0]) as d: D = np.asarray(d["F"][i+a], float)
e = json.loads((run/"evaluation.json").read_text()); al = e["carbon_gauge"]*ml.KCAL  # learned units -> kcal/mol/A
F = -np.asarray(jax.jit(jax.vmap(jax.grad(lambda x: mod.graph(p, x, jnp))))(q))/al; N = F.sum(1); r = np.linalg.norm(N, axis=-1)/np.linalg.norm(F, axis=-1).sum(1)
o = dict(ratio_mean=float(r.mean()), ratio_max=float(r.max()), net_rms_kJ_mol_nm=float(np.sqrt((N**2).mean())*41.84), dft_force_rms_kJ_mol_nm=float(np.sqrt((D**2).mean())*41.84), masses=e["mass_amu"])
if v == "extfield":
    g = lambda x: ml.KCAL*jnp.sum(ml.net(p["extfield"], jnp.concatenate((x, jnp.asarray(mod.types)), axis=-1), jnp)); o["external_term_sd_kJ_mol"] = float(np.asarray(jax.jit(jax.vmap(g))(q)).std()/al*4.184)
    t = np.array([.1, 0, 0]); V = jax.jit(jax.vmap(lambda x: mod.graph(p, x, jnp))); o["energy_change_on_0.1_A_shift_kJ_mol_rms"] = float(np.sqrt(((np.asarray(V(q+t))-np.asarray(V(q)))**2).mean())/al*4.184)
(H/"net_force").mkdir(exist_ok=True); (H/f"net_force/{run.name if len(sys.argv) > 4 else f'{s}_{v}_s{k}'}.json").write_text(json.dumps(o, indent=1)); print(s, v, k, o)
