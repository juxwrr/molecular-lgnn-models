"""Run a model x seed study on one trajectory, resumably, then evaluate each run.

Built for time-limited cloud sessions (Kaggle): every run checkpoints every
1,000 steps, a restarted launcher resumes unfinished runs and skips finished
ones, and --time-limit-hours stops launching new runs and stops running ones
cleanly before the session ends. Widths are matched to --params parameters.

  python run_study.py /kaggle/input/md22/md22_Ac-Ala3-NHMe.npz /kaggle/working/ala3 \
      --family MD22 --params 50000 --steps 20000 --seeds 0 1 2 --workers 8

Arguments after -- go to every train command, e.g. -- --known-t
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np

import molecular_lgnn as ml

HERE = Path(__file__).resolve().parent
STOP = threading.Event()
SLOTS = queue.Queue()  # one device slot per concurrent worker


def matched_widths(n_atoms, target, models):
    widths = {}
    for model in models:
        c = ml.matched_config(model, n_atoms, target_parameters=target,
                              scaled_heads=model != "M6", feature_norm=model == "M3",
                              nonbonded=model == "M3", convex_kinetic=model in ("M2", "M3"))
        widths[model] = (c.width, ml.count(c, n_atoms))
    return widths


def chip_env(slot):
    """Environment that gives one process only TPU chip `slot` (single-host TPU VMs).
    Without it, the first JAX process takes every chip and the next one fails."""
    return dict(TPU_VISIBLE_CHIPS=str(slot), TPU_CHIPS_PER_PROCESS_BOUNDS="1,1,1",
                TPU_PROCESS_BOUNDS="1,1,1", TPU_PROCESS_PORT=str(8476 + slot),
                TPU_PROCESS_ADDRESSES=f"localhost:{8476 + slot}", CLOUD_TPU_TASK_ID="0")


def device_env(args, slot):
    env = dict(os.environ)
    if args.platform:
        env["JAX_PLATFORMS"] = args.platform
    if args.tpu_core_per_worker:
        env.update(chip_env(slot))
    return env


def run_logged(command, log_path, env):
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        while process.poll() is None:
            if STOP.wait(5):
                # The run keeps its last checkpoint; --resume continues from it.
                if os.name == "nt":
                    process.terminate()
                else:
                    process.send_signal(signal.SIGINT)
                try:
                    process.wait(60)
                except subprocess.TimeoutExpired:
                    process.kill()
                return None
        return process.returncode


def job(args, model, width, seed, extra):
    slot = SLOTS.get()
    try:
        return run_job(args, model, width, seed, extra, slot)
    finally:
        SLOTS.put(slot)


def run_job(args, model, width, seed, extra, slot):
    name = f"{model}_s{seed}"
    run = Path(args.out) / name
    logs = Path(args.out) / "logs"
    record = {"model": model, "seed": seed, "width": width}
    if STOP.is_set():
        record["status"] = "not started (time limit)"
        return record
    env = device_env(args, slot)
    command = [sys.executable, str(HERE / "molecular_lgnn.py"), "train", args.data, str(run),
               "--model", model, "--family", args.family, "--seed", str(seed),
               "--width", str(width), "--batch", str(args.batch), "--steps", str(args.steps),
               "--precision", args.precision, "--resume", *extra]
    attempt = 0
    while not (run / "result.json").exists():
        code = run_logged(command, logs / f"{name}.train.log", env)
        if code is None:
            record["status"] = "paused at a checkpoint (time limit); rerun to resume"
            return record
        if code < 0 and attempt < args.kill_retries and not STOP.is_set():
            # Killed from outside (e.g. -9, out of memory): continue from the last
            # checkpoint, or start over if the run died before writing one.
            attempt += 1
            if not (run / "checkpoint.json").exists():
                shutil.rmtree(run, ignore_errors=True)
            print(f"{time.strftime('%H:%M')} {name}: train exited with code {code}; "
                  f"restarting from its last checkpoint (retry {attempt})", flush=True)
            continue
        if code:
            record["status"] = f"train exited with code {code}"
            return record
    record.update(json.loads((run / "result.json").read_text()))
    evaluation = run / "evaluation.json"
    if not evaluation.exists() and not record["status"].startswith("failed") and not STOP.is_set():
        command = [sys.executable, str(HERE / "molecular_lgnn.py"), "evaluate", args.data, str(run),
                   "--windows", str(args.windows)]
        with ml.compile_turn():  # evaluation compiles long rollouts; not alongside another compile
            done = subprocess.run(command, capture_output=True, text=True, env=env)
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
    cli.add_argument("--family", choices=("MD17", "MD22"), required=True)
    cli.add_argument("--models", nargs="+", choices=ml.MODELS, default=list(ml.MODELS))
    cli.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    cli.add_argument("--params", type=int, default=50000, help="Matched parameter count per model")
    cli.add_argument("--steps", type=int, default=20000)
    cli.add_argument("--batch", type=int, default=16)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--windows", type=int, default=500, help="Held-out evaluation windows")
    cli.add_argument("--precision", choices=("float32", "float64"), default="float64")
    cli.add_argument("--platform", choices=("cpu", "gpu", "cuda", "rocm", "tpu"),
                     help="Sets JAX_PLATFORMS for every run; default lets JAX choose")
    cli.add_argument("--tpu-core-per-worker", action="store_true",
                     help="Experimental: one TPU chip per worker process")
    cli.add_argument("--time-limit-hours", type=float,
                     help="Stop cleanly after this long (leave ~30 min of a Kaggle session spare)")
    cli.add_argument("--kill-retries", type=int, default=2,
                     help="Restart a run killed from outside (e.g. out of memory) from its last checkpoint")
    args, extra = cli.parse_known_args()
    extra = [x for x in extra if x != "--"]
    with np.load(args.data, allow_pickle=False) as data:
        n_atoms = data["z"].shape[-1]
    widths = matched_widths(n_atoms, args.params, args.models)
    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    plan = {"data": str(Path(args.data).resolve()), "atoms": int(n_atoms), "extra_train_args": extra,
            "widths_and_parameters": widths, **{k: v for k, v in vars(args).items() if k != "data"}}
    (out / "study.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    for model, (width, params) in widths.items():
        print(f"{model}: width {width}, {params:,} parameters", flush=True)
    if args.time_limit_hours:
        timer = threading.Timer(args.time_limit_hours * 3600, STOP.set)
        timer.daemon = True
        timer.start()
    jobs = [(model, widths[model][0], seed) for seed in args.seeds for model in args.models]
    for slot in range(args.workers):
        SLOTS.put(slot)
    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(job, args, model, width, seed, extra) for model, width, seed in jobs]
        for future in futures:
            row = future.result()
            rows.append(row)
            ev = row.get("evaluation", {})
            print(f"{time.strftime('%H:%M')} {row['model']} seed {row['seed']}: {row.get('status')}, "
                  f"val K16 {row.get('best_validation_rmse_A')}, test K16 {ev.get('rmse_K16_A')}, "
                  f"force cosine {ev.get('force_cosine')}", flush=True)
            (out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
