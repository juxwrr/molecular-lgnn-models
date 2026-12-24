"""Added 2026-12-23 after the energy result of the force-trained aspirin models (exploratory, not in PLAN.md). Hypothesis: a position error grows as F t^2/2m, so the position loss weights force errors by
1/m^2 and the forces on heavy atoms are learned less well; force training weights all atoms equally. Force error by element on the 500 test start frames, position-trained v force-trained models.
WSL: python element_errors.py SYSTEM -> element_errors_SYSTEM.json"""
import sys, json
from pathlib import Path
import numpy as np
from variants import ml, DATA, H
s = sys.argv[1]; ml.enable_jax("float64"); jax, jnp = ml.jax, ml.jnp; raw, z = ml.load_positions(DATA[s][0]); mt = ml.file_masses(DATA[s][0], z); out = {}
ref = (lambda k: H.parent/f"md22_oci/md22/M3_s{k}") if s == "ala3" else (lambda k: H.parent/f"constant_centering/{s}/M3_s{k}")
with np.load(DATA[s][0]) as d: FF = d["F"]
for name, f in dict(positions=ref, forces=lambda k: H/s/f"forces_s{k}").items():
    for k in range(3):
        run = f(k); meta = json.loads((run/"config.json").read_text()); c = ml.Config(**{"graph_version": 1, **meta["architecture"]}); mod = ml.MolecularModel(c, z, np.asarray(meta["reference_A"]), meta["velocity_scales"], meta.get("feature_stats"), mt); p = ml.load_weights(run/"best.npz", c, len(z))
        a, b = meta["split"][-1]; i = ml.random_starts(np.random.default_rng(3079), raw[a:b], 100, 500, 2)+a; q = raw[i]-raw[a:b].mean((0, 1)); D = np.asarray(FF[i], float)*41.84
        al = json.loads((run/"evaluation.json").read_text())["carbon_gauge"]*ml.KCAL; F = -np.asarray(jax.jit(jax.vmap(jax.grad(lambda x: mod.graph(p, x, jnp))))(q))/al*41.84
        out[f"{name}_s{k}"] = dict(MAE=float(np.abs(F-D).mean()), **{f"{n}_{int(e)}": float(v) for e in np.unique(z) for n, v in (("MAE", np.abs(F-D)[:, z == e].mean()), ("relRMSE", np.sqrt(((F-D)[:, z == e]**2).mean()/(D[:, z == e]**2).mean())), ("R2", 1-((F-D)[:, z == e]**2).sum()/((D[:, z == e]-D[:, z == e].mean())**2).sum()))})
(H/f"element_errors_{s}.json").write_text(json.dumps(out, indent=1))
for n in ("positions", "forces"): print(s, n, {q: round(float(np.mean([out[f"{n}_s{k}"][q] for k in range(3)])), 3) for q in out["forces_s0"]})
