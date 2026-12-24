"""WSL: python train.py SYSTEM VARIANT SEED [--steps N --out DIR]   Trains, then evaluates on the 500 test windows. Resumes from the last 1000-step checkpoint."""
import argparse, contextlib, hashlib, io, json, math, time
from pathlib import Path
from dataclasses import asdict
import numpy as np
from variants import ml, patch, DATA, H, STEPS
a = argparse.ArgumentParser(); a.add_argument("system"); a.add_argument("variant"); a.add_argument("seed", type=int); a.add_argument("--steps", type=int); a.add_argument("--out"); a.add_argument("--val-every", type=int, default=1000); a.add_argument("--phase", choices=("train", "eval", "both"), default="both"); a = a.parse_args(); a.steps = a.steps or STEPS.get(a.variant, 20000)
path, family, batch = DATA[a.system]; out = Path(a.out) if a.out else H/a.system/f"{a.variant}_s{a.seed}"; out.parent.mkdir(parents=True, exist_ok=True)
raw, z = ml.load_positions(path); n_train = ml.bounds(len(raw), 1000)[0][1]
patch(a.variant, raw[:n_train] if a.variant == "wall" else None, z)


def train_forces():
    """Same potential network and optimiser; loss = squared DFT force error of single training frames, relative to the mean squared force."""
    if (out/"result.json").exists(): return
    ml.enable_jax("float64"); jax, jnp, optax = ml.jax, ml.jnp, ml.optax
    q = raw; split = ml.bounds(len(q), 1000); tr, va = slice(*split[0]), slice(*split[1]); m = ml.file_masses(path, z); dt = .5 if family == "MD17" else 1.
    with np.load(path) as d: F = np.asarray(d["F"], float)
    off = q[tr].mean(axis=(0, 1)); X = q[tr]-off; ref = q[0]-off; Ftr = F[tr]
    c = ml.Config("M3", 48, depth=4, rounds=3, known_t=True, scaled_heads=True, feature_norm=True, nonbonded=True)
    stats = ml.geometry_stats(X[np.linspace(0, len(X)-1, min(4096, len(X)), dtype=int)], z, ref); scale = ml.velocity_scales(X, z, dt, m, remove_com=False)
    model = ml.MolecularModel(c, z, ref, scale, stats, m); p = jax.tree_util.tree_map(jnp.asarray, ml.initialize(c, len(z), a.seed)); ema = p; norm = float((Ftr**2).mean())
    sched = optax.warmup_cosine_decay_schedule(0., .001, min(1000, a.steps//10), a.steps, end_value=1e-5); opt = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(sched, weight_decay=1e-6)); st = opt.init(p)
    force = lambda p, r: -jax.grad(lambda x: model.graph(p, x, jnp))(r)/ml.KCAL
    L = lambda p, r, f: jnp.mean((jax.vmap(lambda x: force(p, x))(r)-f)**2)/norm
    @jax.jit
    def up(p, st, ema, n, r, f):
        l, g = jax.value_and_grad(L)(p, r, f); u, st = opt.update(g, st, p); p = optax.apply_updates(p, u); d = jnp.minimum(.999, (1.+n)/(10.+n))
        return p, st, jax.tree_util.tree_map(lambda x, y: d*x+(1-d)*y, ema, p), l
    ev = jax.jit(L); rng = np.random.default_rng(a.seed); vi = np.sort(np.random.default_rng(1207).integers(*split[1], size=1024)); best = (math.inf, 0); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    ml.write_json(out/"config.json", {"architecture": asdict(c), "species": z.tolist(), "velocity_scales": scale.tolist(), "reference_A": ref.tolist(), "split": split, "train_end": split[0][1], "dt_fs": dt, "feature_stats": stats,
        "velocity_stencil": 4, "ema": .999, "precision": "float64", "centering": "constant", "offset_A": off.tolist(), "true_masses_amu": m.tolist(), "parameters": ml.count(c, len(z)), "steps": a.steps, "batch": batch,
        "args": {"variant": "forces", "seed": a.seed}, "jax": jax.__version__, "device": str(jax.devices()[0])})
    with (out/"metrics.jsonl").open("w") as log:
        for s in range(1, a.steps+1):
            i = rng.integers(0, len(X), size=batch); p, st, ema, l = up(p, st, ema, float(s-1), X[i], Ftr[i])
            if s % a.val_every == 0 or s == a.steps:
                v = float(np.mean([float(ev(ema, q[k]-off, F[k])) for k in np.split(vi, 16)])); assert math.isfinite(v)
                if v < best[0]: best = (v, s); ml.save_weights(out/"best.npz", ema)
                log.write(json.dumps({"step": s, "loss": float(l), "validation_relative_force_mse": v, "elapsed_s": time.time()-t0})+"\n"); log.flush(); print(s, float(l), v, flush=True)
    ml.write_json(out/"result.json", {"status": "completed", "last_step": a.steps, "best_step": best[1], "best_validation_relative_force_mse": best[0]})


def args_for(*extra):
    import sys
    got = {}
    keep_t, keep_e, keep_v = ml.train, ml.evaluate, sys.argv
    ml.train = lambda x: got.setdefault("a", x); ml.evaluate = lambda x: got.setdefault("a", x); sys.argv = ["molecular_lgnn.py", *extra]
    try: ml.main()
    finally: ml.train, ml.evaluate, sys.argv = keep_t, keep_e, keep_v
    return got["a"]


if a.phase == "eval": pass
elif a.variant == "forces": train_forces()
else:
    if out.exists() and not (out/"checkpoint.json").exists() and not (out/"result.json").exists(): out.rename(out.with_name(f"{out.name}.interrupted{int(time.time())}"))  # stopped before its first checkpoint
    ml.train(args_for("train", path, str(out), "--model", "M3", "--family", family, "--width", "48", "--batch", str(batch), "--steps", str(a.steps), "--seed", str(a.seed), "--precision", "float64", "--centering", "constant", "--resume", "--val-every", str(a.val_every)))
if a.phase != "eval": (out/"variant.json").write_text(json.dumps({"variant": a.variant, "variants_sha256": hashlib.sha256((H/"variants.py").read_bytes()).hexdigest()}))
if a.phase == "train": raise SystemExit
if a.variant.startswith("stride"):  # evaluate from full-resolution windows, like every other model
    import importlib; ml = importlib.reload(ml); ml.enable_jax("float64")
buf = io.StringIO()
with contextlib.redirect_stdout(buf): ml.evaluate(args_for("evaluate", path, str(out), "--windows", "500"))
t = buf.getvalue(); (out/"evaluation.json").write_text(t); e = json.loads(t); print("EVAL", out.name, {k: e.get(k) for k in ("rmse_K16_A", "rmse_K100_A", "mass_amu", "force_cosine", "force_component_MAE_kcal_mol_A", "static_potential_offset_R2")}, flush=True)
