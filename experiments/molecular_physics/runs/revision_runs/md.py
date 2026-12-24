"""8 x 20 ps simulations with a revision-run model (same protocol as runs/physical_observables/md.py). WSL: python md.py SYSTEM VARIANT SEED [addwall] [ps]
Writes traj/SYSTEM_VARIANT[+wall]_sSEED.npz. Models trained with the wall always keep it; "addwall" adds it to a model trained without it."""
import sys, json, time
from pathlib import Path
import numpy as np
from variants import ml, patch, DATA, H, R, far_pairs
sys.path.insert(0, str(R/"runs/physical_observables"))
s, var, k = sys.argv[1:4]; add = "addwall" in sys.argv; ps = float(sys.argv[-1]) if sys.argv[-1].replace(".", "").isdigit() and len(sys.argv) > 4 else 20.; t0 = time.time()
run = H/s/f"{var}_s{k}"; meta = json.loads((run/"config.json").read_text()); ml.enable_jax("float64"); jax, jnp = ml.jax, ml.jnp
raw, z = ml.load_positions(DATA[s][0]); mt = ml.file_masses(DATA[s][0], z); ref = np.asarray(meta["reference_A"]); train = raw[:meta["split"][0][1]]
c = ml.Config(**{"graph_version": 1, **meta["architecture"]})
if var in ("noangle", "dist13"): patch(var)
if var == "wall" or add: patch("wall", train, z)
if add and c.known_t: ml.MolecularModel.base_mass = lambda self, p, head, t, xp: ml.MASSES[ml.species(z)]  # known masses: alpha = 1
mod = ml.MolecularModel(c, z, ref, meta["velocity_scales"], meta.get("feature_stats"), mt); p = ml.load_weights(run/"best.npz", c, len(z))
a, b = meta["split"][-1]; dt = meta["dt_fs"]; te = raw[a:b]-np.asarray(meta["offset_A"]); S = np.linspace(4, len(te)-6, 8).astype(int); q0, v0, _ = ml.windows(te, S, 1, dt, 4)
d = np.linalg.norm(ref[:, None]-ref[None], axis=-1); r = ml.RADII[ml.species(z)]; B = np.argwhere(np.triu(d < 1.2*(r[:, None]+r[None]), 1)); L0 = d[B[:, 0], B[:, 1]]
M = np.asarray(jnp.diagonal(mod.mass_matrix(p, q0[0], v0[0]), axis1=-2, axis2=-1)).mean(-1); al = M[z == 6].mean()/ml.MASSES[1]; v0 = v0-(M[:, None]*v0).sum(1, keepdims=True)/M.sum()
vg = jax.value_and_grad(lambda x: mod.graph(p, x, jnp)); sub = round(dt/.25); h = dt/sub; mi = 1/M[:, None]
def frame(c, _):
    def one(c, _):
        r, v, g = c; v = v-.5*h*g*mi; r = r+h*v; e, g = vg(r); v = v-.5*h*g*mi; return (r, v, g), e
    c, e = jax.lax.scan(one, c, None, length=sub); return c, (c[0], (e[-1]+.5*jnp.sum(M[:, None]*c[1]**2))/(ml.KCAL*al))
C = 1000; go = jax.jit(jax.vmap(lambda c: jax.lax.scan(frame, c, None, length=C))); c = (jnp.asarray(q0), jnp.asarray(v0), jax.vmap(jax.grad(lambda x: mod.graph(p, x, jnp)))(jnp.asarray(q0)))
X, En = [], []; fail = np.full(8, np.nan)
for i in range(0, round(ps*1000/dt), C):
    c, (x, e) = go(c); x = np.asarray(x); X.append(x.astype(np.float32)); En.append(np.asarray(e)); bad = ~(np.abs(np.linalg.norm(x[:, :, B[:, 0]]-x[:, :, B[:, 1]], axis=-1)-L0).max(-1) <= .5)
    for j in range(8):
        if np.isnan(fail[j]) and bad[j].any(): fail[j] = (i+bad[j].argmax()+1)*dt/1000
    if not np.isnan(fail).any(): break
(H/"traj").mkdir(exist_ok=True); tag = f"{s}_{var}{'+wall' if add else ''}_s{k}"
np.savez(H/f"traj/{tag}.npz", z=z, starts=S, fail_ps=fail, ps=ps, dt=dt, masses=M/al, bonds=B, energy=np.concatenate(En, 1), R=np.concatenate(X, 1)); print(tag, "fail_ps", fail, "seconds", round(time.time()-t0, 1), flush=True)
