"""Regeneration pass (results_figures_plan.md, step 2): replay held-out test windows from saved weights.

  # WSL, one run per process; run_regen.py drives it over every completed main run
  ~/training/gpu-venv7/bin/python paper_figs/regen.py aspirin/main/M3_s0

Reloads best.npz and replays exactly what molecular_lgnn.evaluate() replayed: the same
500 test windows (rng seed 3079), the same 100-step rollouts and the same force and gauge
code, but keeps what evaluation.json drops: the error at every step of every window, the
per-atom forces, and (seed 0 only) the predicted trajectories. Weights are never changed.
Writes figdata/rollout/<system>__<condition>__<run>.npz. Runs trained in float32 (MD22 M6)
are replayed in float32 with the code they were trained with (kaggle/molecular_lgnn.py).
"""
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import FIGDATA, ROOT, folder, slug  # noqa: E402

WSL_DATA = {"ethanol": "/home/lnn/data/md17_ethanol.npz", "aspirin": "/home/lnn/data/md17_aspirin.npz",
            "ac-ala3": "/home/lnn/data/md22_Ac-Ala3-NHMe.npz"}
WINDOWS, HORIZON, SEED = 500, 100, 3079


def main(run_id, failed=False):
    """failed=True: a run that stopped when its loss went non-finite. Its best.npz (the best validation
    checkpoint before the failure) is replayed the same way; there is no evaluation.json to check
    against, and the output goes to figdata/rollout_failed so the figures are unchanged."""
    system, condition, rest = run_id.split("/")
    model_id, seed = rest.split("_s")
    run = folder(system, condition, model_id, int(seed))
    meta = json.loads((run / "config.json").read_text())
    precision = meta.get("args", {}).get("precision", meta.get("precision", "float64"))
    sys.path.insert(0, str(ROOT / "kaggle" if precision == "float32" else ROOT))
    import molecular_lgnn as ml
    if precision == "float32":
        ml.enable_jax("float32")
    else:
        ml.enable_jax()
    jax, jnp = ml.jax, ml.jnp

    # --- the same setup as molecular_lgnn.evaluate() ---
    c = ml.Config(**{"graph_version": 1, **meta["architecture"]})
    raw, z = ml.load_positions(WSL_DATA[system])
    split = meta["split"]
    if list(z) != meta["species"] or len(raw) != split[-1][1] or not np.allclose(
            ml.center(raw[0], z), meta["reference_A"], atol=1e-6):
        raise ValueError("Evaluation trajectory differs from the training system.")
    ref = np.asarray(meta["reference_A"])
    dt = meta["dt_fs"]
    a, b = split[-1]
    test = ml.center(raw[a:b], z)
    del raw
    model = ml.MolecularModel(c, z, ref, meta["velocity_scales"], meta.get("feature_stats"))
    p = ml.load_weights(run / "best.npz", c, len(meta["species"]))
    stencil = meta.get("velocity_stencil", 2)
    starts = ml.random_starts(np.random.default_rng(SEED), test, HORIZON, WINDOWS, stencil // 2)
    q0, v0, _ = ml.windows(test, starts, 1, dt, stencil)

    began = time.time()
    predict = jax.jit(lambda r, w: model.rollout(p, r, w, dt, HORIZON)[0])
    positions = np.array([np.asarray(predict(r, w)) for r, w in zip(q0, v0)])  # (W, 100, N, 3)
    true = test[starts[:, None] + np.arange(1, HORIZON + 1)]
    mse = np.mean(np.sum((positions - true) ** 2, axis=-1), axis=-1)  # (W, 100), A^2, mean over atoms
    flight = q0[:, None] + dt * np.arange(1, HORIZON + 1)[None, :, None, None] * v0[:, None]
    ballistic = np.mean(np.sum((flight - true) ** 2, axis=-1), axis=-1)

    with np.load(WSL_DATA[system], allow_pickle=False) as archive:
        truth_f = archive["F"][starts + a]
    extra = {}
    if c.model == "M6":
        acc = jax.jit(lambda r, w: model.acceleration(p, r, w))
        pred_f = np.array([np.asarray(acc(r, w)) for r, w in zip(q0, v0)]) * model.mass[:, None] / ml.KCAL
    else:
        def observables(r, w):
            L = lambda x, u: model.lagrangian(p, x, u, jnp)
            h = model.mass_matrix(p, r, w)
            diag = jnp.diagonal(h, axis1=-2, axis2=-1).reshape(-1, 3)
            return jax.grad(L, 0)(r, w), diag.mean(axis=-1)
        obs = jax.jit(observables)
        forces, masses = (np.asarray(x) for x in zip(*(obs(r, w) for r, w in zip(q0, v0))))
        alpha = masses[:, z == 6].mean() / ml.MASSES[1]
        pred_f = forces / (ml.KCAL * alpha)
        extra["carbon_gauge"] = alpha
    norms = np.linalg.norm(pred_f, axis=-1) * np.linalg.norm(truth_f, axis=-1)
    cos_atom = np.where(norms > 1e-15, np.sum(pred_f * truth_f, axis=-1) / np.maximum(norms, 1e-300), np.nan)

    rmse = np.sqrt(mse.mean(axis=0))
    report = {"rmse_K16_A": float(rmse[15]), "rmse_K100_A": float(rmse[99]),
              "force_cosine": float(np.nanmean(cos_atom)),
              "force_component_MAE_kcal_mol_A": float(np.mean(np.abs(pred_f - truth_f)))}
    saved = {} if failed else json.loads((run / "evaluation.json").read_text())
    check = {k: (report[k], saved.get(k, np.nan), abs(report[k] - saved.get(k, np.nan))) for k in report}
    out = FIGDATA / ("rollout_failed" if failed else "rollout")
    out.mkdir(parents=True, exist_ok=True)
    arrays = dict(z=z, starts=starts, test_offset=a, dt=dt, mse=mse, ballistic_mse=ballistic,
                  pred_forces=pred_f.astype(np.float32), true_forces=truth_f.astype(np.float32),
                  cos_atom=cos_atom, rmse_t=rmse, **extra)
    if int(seed) == 0 and condition == "main" and not failed:
        arrays.update(positions=positions.astype(np.float32), true_positions=true.astype(np.float32))
    np.savez_compressed(out / f"{slug(run_id)}.npz", **arrays)
    line = dict(run=run_id, precision=precision, seconds=round(time.time() - began, 1),
                **{f"{k}_regen": v[0] for k, v in check.items()}, **{f"{k}_saved": v[1] for k, v in check.items()},
                max_abs_diff=max(v[2] for v in check.values()))
    with (FIGDATA / ("regen_failed.jsonl" if failed else "regen_check.jsonl")).open("a") as f:
        f.write(json.dumps(line) + "\n")
    print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], failed="--failed" in sys.argv[2:])
