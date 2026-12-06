"""Time one optimizer update per model on this machine's default JAX device.

Run it wherever you plan to train (Windows CPU, WSL ROCm GPU, a Kaggle VM) to
size a training budget. Uses the revised architecture (R1-R10) at a matched
parameter count and real windows from the trajectory.

  python benchmark.py md17_aspirin.npz --params 50000 --batch 16
"""
import argparse
import json
import time

import numpy as np

import molecular_lgnn as ml


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("data")
    cli.add_argument("--family", choices=("MD17", "MD22"), default="MD17")
    cli.add_argument("--models", nargs="+", choices=ml.MODELS, default=list(ml.MODELS))
    cli.add_argument("--params", type=int, nargs="+", default=[13000])
    cli.add_argument("--batch", type=int, nargs="+", default=[16])
    cli.add_argument("--horizons", type=int, nargs="+", default=[1, 16])
    cli.add_argument("--repeats", type=int, default=10)
    args = cli.parse_args()
    ml.enable_jax()
    jax, jnp, optax = ml.jax, ml.jnp, ml.optax
    q, z = ml.load_positions(args.data)
    dt = .5 if args.family == "MD17" else 1.
    train_end = ml.bounds(len(q), 1000)[0][1]
    training = ml.center(q[:min(train_end, 50000)], z)
    del q
    scale = ml.velocity_scales(training, z, dt)
    ref = training[0]
    stats = ml.geometry_stats(training[::50], z, ref)
    baseline = ml.ballistic_baseline(training, dt, 4)
    rng = np.random.default_rng(0)
    device = str(jax.devices()[0])
    for model_id in args.models:
        for target in args.params:
            options = dict(scaled_heads=model_id != "M6", feature_norm=model_id == "M3",
                           nonbonded=model_id == "M3", convex_kinetic=model_id in ("M2", "M3"))
            c = ml.matched_config(model_id, len(z), target_parameters=target, **options)
            model = ml.MolecularModel(c, z, ref, scale, stats)
            p = jax.tree_util.tree_map(jnp.asarray, ml.initialize(c, len(z), 0))
            optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(1e-4))
            state = optimizer.init(p)
            for k in args.horizons:
                objective = ml.loss_fn(model, dt, k, baseline)

                @jax.jit
                def update(params, os, q0, v0, target_):
                    (loss, _), g = jax.value_and_grad(objective, has_aux=True)(params, q0, v0, target_)
                    updates, os = optimizer.update(g, os, params)
                    return optax.apply_updates(params, updates), os, loss

                for batch in args.batch:
                    windows = [ml.windows(training, ml.random_starts(rng, training, k, batch, 2), k, dt, 4)
                               for _ in range(args.repeats + 1)]
                    start = time.perf_counter()
                    out = update(p, state, *windows[0])
                    jax.block_until_ready(out)
                    compile_s = time.perf_counter() - start
                    start = time.perf_counter()
                    for w in windows[1:]:
                        out = update(p, state, *w)
                    jax.block_until_ready(out)
                    step_ms = 1000 * (time.perf_counter() - start) / args.repeats
                    print(json.dumps(dict(device=device, model=model_id, atoms=len(z), width=c.width,
                                          parameters=ml.count(c, len(z)), K=k, batch=batch,
                                          step_ms=round(step_ms, 2), compile_s=round(compile_s, 1))),
                          flush=True)


if __name__ == "__main__":
    main()
