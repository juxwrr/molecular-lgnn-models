"""Train several seeds of one model in one process, vectorized over seeds.

One training run uses about a quarter of the RX 7900 XT, and under WSL two
training processes slow each other about fivefold. This trains S seeds in a
single process instead: jax.vmap runs every seed's update in one GPU call.

Each seed keeps everything a separate run would have: its own initialization,
optimizer state, weight average, and NumPy batch stream (default_rng(seed),
drawn in the same order as molecular_lgnn.train). Each seed writes the usual
run folder (config.json, metrics.jsonl, best.npz, result.json), so
`molecular_lgnn.py evaluate` and the progress page read it unchanged. A seed
that fails or stops early is finalized at that step; the others carry on.

  python multi_seed.py DATA "runs/x/M6_s{seed}" --seeds 0 1 2 --model M6 --family MD17 [train options]

Every option of `molecular_lgnn.py train` is accepted (except --seed and --mlflow).

Measured on the RX 7900 XT (M6, aspirin, K=16): 2.94 s per update for one run
alone; 2.15 s per seed with 2 seeds; 1.20 s per seed with 4. Memory peaks at K=8,
about 3.8 GB per seed, so 3 seeds fit comfortably in 20 GB. Seeds match separate
runs to rounding (1e-15 relative for M2 on CPU; M6 trajectories drift apart from
the 1e-9 level, as two GPU runs of one seed would).
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from dataclasses import asdict

import numpy as np

# ROCm XLA (gfx1100) builds a multi-output Triton fusion for the seed-batched
# shapes that asks for 128 KB of shared memory, twice the 64 KB the GPU has, and
# the update fails to run. Turning only that fusion off fixes it and keeps
# memory unchanged (measured: 3.8 GB per seed at K=8). Set before JAX loads.
FLAG = "--xla_gpu_unsupported_enable_triton_multi_output_fusion=false"
if FLAG.split("=")[0] not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + FLAG).strip()

import molecular_lgnn as ml  # noqa: E402


def parse(argv):
    """Split off --seeds and the folder pattern; let molecular_lgnn's own parser
    validate everything else, exactly as for a single-seed run."""
    head = argparse.ArgumentParser(add_help=False)
    head.add_argument("--seeds", type=int, nargs="+", required=True)
    known, rest = head.parse_known_args(argv)
    if len(set(known.seeds)) != len(known.seeds) or min(known.seeds) < 0:
        sys.exit("--seeds must be distinct and nonnegative")
    if "--seed" in rest or "--mlflow" in rest:
        sys.exit("Use --seeds; --seed and --mlflow are not supported here")
    data, pattern, *options = rest
    if "{seed}" not in pattern:
        sys.exit("The output folder pattern must contain {seed}")
    captured = []
    real_train, real_argv = ml.train, sys.argv
    ml.train = captured.append
    try:
        sys.argv = ["molecular_lgnn.py", "train", data, pattern, *options]
        ml.main()
    finally:
        ml.train, sys.argv = real_train, real_argv
    return captured[0], known.seeds, pattern


def train_many(args, seeds, pattern):
    ml.enable_jax()
    jax, jnp, optax = ml.jax, ml.jnp, ml.optax
    rounds = args.rounds if args.rounds is not None else (10 if args.model == "M6" else 3)
    option = lambda name, default: getattr(args, name, default)
    stencil = option("velocity_stencil", 4)
    ema_decay = option("ema", .999)
    patience = option("patience", 10000)
    ckw = dict(depth=args.depth, rounds=rounds, known_t=args.known_t, drag=args.drag,
               ridge=args.ridge, radial_basis=args.radial_basis,
               scaled_heads=args.model != "M6" and not option("legacy_heads", False),
               feature_norm=args.model == "M3" and not option("no_feature_norm", False)
                            and not args.radial_basis,
               nonbonded=args.model == "M3" and not option("no_nonbonded", False),
               convex_kinetic=args.model in ("M2", "M3") and not args.known_t
                              and not option("no_convex_kinetic", False))
    if args.model == "M6" and (args.known_t or args.drag):
        raise ValueError("M6 has no kinetic energy or Rayleigh head.")
    q, z = ml.load_positions(args.data)
    split = ml.bounds(len(q), args.gap)
    train_end = split[0][1]
    if args.train_frames is not None:
        if not 19 <= args.train_frames <= train_end:
            raise ValueError("--train-frames does not fit in the training block.")
        train_end = args.train_frames
    training = q[:train_end]
    val = ml.center(q[slice(*split[1])], z)
    if max(ml.displacement(training), ml.displacement(val)) > .3:
        raise ValueError("Likely unordered frames. Run audit and verify trajectory provenance.")
    dt = ml.timestep(args)
    scale = ml.velocity_scales(training, z, dt)
    ref = ml.center(q[0], z)
    if args.noise:
        training = training.copy()
        noise_rng = np.random.default_rng(args.noise_seed)
        for start in range(0, len(training), 1024):
            block = training[start:start+1024]
            block += noise_rng.normal(0, args.noise, size=block.shape)
    training = ml.center(training, z)
    del q
    c = ml.matched_config(args.model, len(z), args.width, **ckw)
    sample = training[np.linspace(0, len(training)-1, min(4096, len(training)), dtype=int)]
    stats = ml.geometry_stats(sample, z, ref) if c.feature_norm else None
    baseline = None if option("raw_loss", False) else ml.ballistic_baseline(training, dt, stencil)
    model = ml.MolecularModel(c, z, ref, scale, stats)
    S = len(seeds)
    stack = lambda trees: jax.tree_util.tree_map(lambda *x: jnp.stack(x), *trees)
    pick = lambda tree, i: jax.tree_util.tree_map(lambda x: x[i], tree)
    p = stack([jax.tree_util.tree_map(jnp.asarray, ml.initialize(c, len(z), s)) for s in seeds])
    ema = p
    steps = args.steps or (200000 if args.family == "MD17" else 100000)
    batch = args.batch or (32 if args.family == "MD17" else 8)
    warmup = min(1000, max(1, steps//10))
    schedule = optax.warmup_cosine_decay_schedule(0., args.lr, warmup, max(warmup+1, steps), end_value=1e-5)
    optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(schedule, weight_decay=1e-6))
    state = jax.vmap(optimizer.init)(p)
    rngs = [np.random.default_rng(s) for s in seeds]
    margin = stencil//2
    val_starts = ml.random_starts(np.random.default_rng(1207), val, 16, args.val_windows, margin)
    raw_loss = ml.loss_fn(model, dt, 16)
    valid = jax.jit(jax.vmap(lambda params, *a: raw_loss(params, *a)[1], in_axes=(0, None, None, None)))

    def make_step(k):
        objective = ml.loss_fn(model, dt, k, baseline)

        def update(params, os, average, count_, q0, v0, target):
            (loss, raw), g = jax.value_and_grad(objective, has_aux=True)(params, q0, v0, target)
            updates, os = optimizer.update(g, os, params)
            params = optax.apply_updates(params, updates)
            decay = jnp.minimum(ema_decay, (1.+count_)/(10.+count_))
            average = jax.tree_util.tree_map(lambda a, x: decay*a+(1.-decay)*x, average, params)
            return params, os, average, loss, raw, optax.global_norm(g)
        return jax.jit(jax.vmap(update, in_axes=(0, 0, 0, None, 0, 0, 0)))
    updates = {k: make_step(k) for k in (1, 2, 4, 8, 16)}

    outs = [Path(pattern.format(seed=s)) for s in seeds]
    for out in outs:
        out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve()
    for s, out in zip(seeds, outs):
        cfg = {"architecture": asdict(c), "species": z.tolist(), "velocity_scales": scale.tolist(),
               "reference_A": ref.tolist(), "split": split, "train_end": train_end, "dt_fs": dt,
               "feature_stats": stats, "velocity_stencil": stencil, "ema": ema_decay,
               "ballistic_baseline_A2": None if baseline is None else baseline.tolist(),
               "parameters": ml.count(c, len(z)), "steps": steps, "batch": batch,
               "args": {**vars(args), "seed": s, "out": str(out)},
               "source_sha256": hashlib.sha256(Path(ml.__file__).read_bytes()).hexdigest(),
               "multi_seed": {"seeds": seeds, "source_sha256": hashlib.sha256(here.read_bytes()).hexdigest()},
               "git_commit": ml.git_commit(), "jax": jax.__version__, "device": str(jax.devices()[0])}
        ml.write_json(out/"config.json", cfg)

    start_time = time.monotonic()
    best, best_step = [math.inf]*S, [0]*S
    status, last = ["completed"]*S, [0]*S
    active = [True]*S
    final_stage = None
    logs = [(out/"metrics.jsonl").open("x", encoding="utf-8") for out in outs]

    def finish(i, step):
        last[i] = step
        active[i] = False
        logs[i].close()
        ml.write_json(outs[i]/"result.json", dict(
            status=status[i], last_step=step, best_step=best_step[i],
            best_validation_rmse_A=best[i] if np.isfinite(best[i]) else None))
    try:
        for step in range(1, steps+1):
            k = (1, 2, 4, 8, 16)[min(4, 5*(step-1)//steps)]
            if k == 16 and final_stage is None:
                final_stage = step
            q0s, v0s, targets = [], [], []
            for rng in rngs:  # same draws, in the same order, as molecular_lgnn.train
                starts = ml.random_starts(rng, training, k, batch, margin)
                q0, v0, target = ml.windows(training, starts, k, dt, stencil)
                if c.model == "M1":
                    rot = ml.random_rotation(rng)
                    q0, v0, target = q0@rot, v0@rot, target@rot
                if c.model == "M6":
                    increment = ml.center(rng.normal(0., 3e-4, size=v0.shape), z)
                    q0, v0 = q0+dt*increment, v0+increment
                q0s.append(q0)
                v0s.append(v0)
                targets.append(target)
            p, state, ema, objective, loss, grad = updates[k](p, state, ema, float(step-1), np.stack(q0s),
                                                              np.stack(v0s), np.stack(targets))
            objective, loss, grad = np.asarray(objective), np.asarray(loss), np.asarray(grad)
            validate = step % args.val_every == 0 or step == steps
            rmses = None
            elapsed = time.monotonic()-start_time
            for i in range(S):
                if not active[i]:
                    continue
                record = {"step": step, "K": k, "loss_A2": float(loss[i]), "loss_normalized": float(objective[i]),
                          "gradient_norm": float(grad[i]), "elapsed_s": elapsed}
                if not np.isfinite([objective[i], loss[i], grad[i]]).all() or loss[i] > 1.:
                    status[i] = "failed_training"
                if step % 1000 == 0 and status[i] == "completed":
                    record["hessian_condition"] = ml.condition(model, pick(ema, i), jnp.asarray(q0s[i][0]),
                                                               jnp.asarray(v0s[i][0]))
                    memory = jax.devices()[0].memory_stats() or {}
                    record["peak_device_bytes"] = memory.get("peak_bytes_in_use")
                if validate and status[i] == "completed":
                    if rmses is None:  # one vectorized pass over the shared validation windows
                        sums = np.zeros(S)
                        for chunk in range(0, len(val_starts), batch):
                            ix = val_starts[chunk:chunk+batch]
                            sums += len(ix)*np.asarray(valid(ema, *ml.windows(val, ix, 16, dt, stencil)))
                        rmses = np.sqrt(sums/len(val_starts))
                    rmse = float(rmses[i])
                    record["validation_K16_rmse_A"] = rmse
                    if not math.isfinite(rmse) or rmse > 1.:
                        status[i] = "failed_validation"
                    elif rmse < best[i]:
                        best[i], best_step[i] = rmse, step
                        ml.save_weights(outs[i]/"best.npz", pick(ema, i))
                    elif final_stage is not None and step-max(best_step[i], final_stage) >= patience:
                        status[i] = "early_stopped"
                record["nonfinite"] = any(isinstance(x, float) and not math.isfinite(x) for x in record.values())
                clean = {key: None if isinstance(x, float) and not math.isfinite(x) else x
                         for key, x in record.items()}
                logs[i].write(json.dumps(clean, allow_nan=False)+"\n")
                if step % args.val_every == 0 or status[i] != "completed" or step == steps:
                    logs[i].flush()
                    print(f"seed {seeds[i]}", clean, flush=True)
                if status[i] != "completed" or step == steps:
                    finish(i, step)
            if not any(active):
                break
    finally:
        for log in logs:
            if not log.closed:
                log.close()


if __name__ == "__main__":
    train_many(*parse(sys.argv[1:]))
