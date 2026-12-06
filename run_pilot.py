"""Desktop pilot: every model and seed on one trajectory, then held-out evaluation.

Widths are matched to the parameter count of the revised M3 at --m3-width, so
the default reproduces the earlier pilot's budget (M3 width 24, batch 4,
10,000 updates, three seeds, four workers) with the revised code. Finished runs
are skipped, so the command can be restarted. Arguments after -- go to every
train command, for example: -- --lr 0.0003

  python run_pilot.py md17_ethanol.npz runs/ethanol_revised_pilot
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import molecular_lgnn as ml

HERE = Path(__file__).resolve().parent


def matched_widths(n_atoms, m3_width, models):
    target = ml.count(ml.revised_config("M3", m3_width), n_atoms)
    widths = {}
    for model in models:
        c = ml.matched_config(model, n_atoms, target_parameters=target,
                              scaled_heads=model != "M6", feature_norm=model == "M3",
                              nonbonded=model == "M3", convex_kinetic=model in ("M2", "M3"))
        widths[model] = (c.width, ml.count(c, n_atoms))
    return widths


def job(args, model, width, seed, extra):
    name = f"{model}_s{seed}"
    run = Path(args.out) / name
    logs = Path(args.out) / "logs"
    record = {"model": model, "seed": seed, "width": width}
    if not (run / "result.json").exists():
        if run.exists():
            record["status"] = "incomplete run directory; delete it to retrain"
            return record
        command = [sys.executable, str(HERE / "molecular_lgnn.py"), "train", args.data, str(run),
                   "--model", model, "--family", args.family, "--seed", str(seed),
                   "--width", str(width), "--batch", str(args.batch), "--steps", str(args.steps),
                   *extra]
        with (logs / f"{name}.train.log").open("w", encoding="utf-8") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        if code:
            record["status"] = f"train exited with code {code}"
            return record
    record.update(json.loads((run / "result.json").read_text()))
    evaluation = run / "evaluation.json"
    if not evaluation.exists() and not record["status"].startswith("failed"):
        command = [sys.executable, str(HERE / "molecular_lgnn.py"), "evaluate", args.data, str(run),
                   "--windows", str(args.windows)]
        done = subprocess.run(command, capture_output=True, text=True)
        (logs / f"{name}.evaluate.log").write_text(done.stdout + done.stderr, encoding="utf-8")
        if done.returncode == 0:
            evaluation.write_text(done.stdout, encoding="utf-8")
    if evaluation.exists():
        record["evaluation"] = json.loads(evaluation.read_text())
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("data")
    cli.add_argument("out")
    cli.add_argument("--family", choices=("MD17", "MD22"), default="MD17")
    cli.add_argument("--models", nargs="+", choices=ml.MODELS, default=list(ml.MODELS))
    cli.add_argument("--seeds", type=int, default=3)
    cli.add_argument("--steps", type=int, default=10000)
    cli.add_argument("--batch", type=int, default=4)
    cli.add_argument("--m3-width", type=int, default=24)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--windows", type=int, default=500, help="Held-out evaluation windows")
    args, extra = cli.parse_known_args()
    extra = [x for x in extra if x != "--"]
    with np.load(args.data, allow_pickle=False) as data:
        z = data["z"]
    n_atoms = z.shape[-1]
    widths = matched_widths(n_atoms, args.m3_width, args.models)
    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    plan = {"data": str(Path(args.data).resolve()), "atoms": int(n_atoms), "extra_train_args": extra,
            "widths_and_parameters": widths, **{k: v for k, v in vars(args).items() if k != "data"}}
    (out / "pilot.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    for model, (width, params) in widths.items():
        print(f"{model}: width {width}, {params:,} parameters", flush=True)
    jobs = [(model, widths[model][0], seed) for seed in range(args.seeds) for model in args.models]
    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(job, args, model, width, seed, extra) for model, width, seed in jobs]
        for future in futures:
            rows.append(future.result())
            row = rows[-1]
            ev = row.get("evaluation", {})
            print(f"{row['model']} seed {row['seed']}: {row.get('status')}, "
                  f"val K16 {row.get('best_validation_rmse_A')}, test K16 {ev.get('rmse_K16_A')}, "
                  f"force cosine {ev.get('force_cosine')}", flush=True)
            (out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
