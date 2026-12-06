"""MD22 Ac-Ala3-NHMe leg on one Oracle Cloud CPU VM (float64, the desktop's numerics).

Trains M1, M2 and M3 for seeds 0-2 (M6 stays on the Kaggle TPU) as separate
runs in SLOTS core slots, longest first; evaluates each run when it finishes,
writes out/md22/DONE, and with --poweroff shuts the VM down so its cores stop
billing. Seeds are not grouped here: on CPU, three seeds in one process cost the
same per seed as one (measured: M3 K=16, 2.55 vs 2.45 s per seed on 8 vCPUs)
and need three times the memory, which this 16 GB VM does not have.

  nohup venv/bin/python code/run_md22.py --poweroff > out/logs/runner.log 2>&1 &
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HOME = Path.home()
CODE = HOME / "code"
DATA = HOME / "data" / "md22_Ac-Ala3-NHMe.npz"
OUT = HOME / "out" / "md22"
LOGS = HOME / "out" / "logs"
PARAMS, STEPS, BATCH = 50000, 20000, 8
JOBS = [(m, s) for m in ("M3", "M2", "M1") for s in (0, 1, 2)]  # longest first
SLOTS = 6


def widths():
    sys.path.insert(0, str(CODE))
    import numpy as np
    import molecular_lgnn as ml
    with np.load(DATA, allow_pickle=False) as f:
        n = f["z"].shape[-1]
    return n, {m: ml.matched_config(m, n, target_parameters=PARAMS, scaled_heads=True, feature_norm=m == "M3",
                                    nonbonded=m == "M3", convex_kinetic=m in ("M2", "M3")).width
               for m in ("M1", "M2", "M3")}


def stamp():
    return time.strftime("%a %H:%M")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--poweroff", action="store_true")
    cli.add_argument("--steps", type=int, default=STEPS)
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    cores = sorted(os.sched_getaffinity(0))
    per = max(1, len(cores) // SLOTS)
    slots = [",".join(map(str, cores[i * per:(i + 1) * per])) for i in range(SLOTS)]
    n, width = widths()
    print(f"{stamp()} {n} atoms, {len(cores)} vCPUs in {SLOTS} slots of {per}, widths {width}", flush=True)
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    py = sys.executable
    queue = [j for j in JOBS if not (OUT / f"{j[0]}_s{j[1]}" / "result.json").exists()]
    free, running = list(range(SLOTS)), {}

    def finish(slot, model, seed, started):
        run = OUT / f"{model}_s{seed}"
        result = json.loads((run / "result.json").read_text()) if (run / "result.json").exists() else {}
        print(f"{stamp()} {run.name}: {result.get('status', 'no result')} after {(time.time() - started) / 3600:.2f} h, "
              f"best val {result.get('best_validation_rmse_A')}", flush=True)
        if result and not result["status"].startswith("failed"):
            ev = subprocess.run(["taskset", "-c", slots[slot], py, str(CODE / "molecular_lgnn.py"), "evaluate",
                                 str(DATA), str(run), "--windows", "500"],
                                capture_output=True, text=True, env=env, cwd=CODE)
            (LOGS / f"{run.name}.evaluate.log").write_text(ev.stdout + ev.stderr)
            if ev.returncode == 0:
                (run / "evaluation.json").write_text(ev.stdout)
                print(f"{stamp()} {run.name}: evaluated", flush=True)

    while queue or running:
        while queue and free:
            model, seed = queue.pop(0)
            slot = free.pop(0)
            run = OUT / f"{model}_s{seed}"
            subprocess.run(["rm", "-rf", str(run)])  # an unfinished run restarts from scratch
            command = ["taskset", "-c", slots[slot], py, str(CODE / "molecular_lgnn.py"), "train", str(DATA), str(run),
                       "--model", model, "--family", "MD22", "--seed", str(seed), "--width", str(width[model]),
                       "--batch", str(BATCH), "--steps", str(args.steps)]
            log = open(LOGS / f"{run.name}.train.log", "w")
            running[slot] = (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=CODE),
                             model, seed, time.time())
            print(f"{stamp()} {run.name} started on vCPUs {slots[slot]}", flush=True)
        for slot, (process, model, seed, started) in list(running.items()):
            if process.poll() is not None:
                del running[slot]
                finish(slot, model, seed, started)
                free.append(slot)
        time.sleep(20)
    (OUT / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    print(f"{stamp()} all MD22 runs finished", flush=True)
    if args.poweroff:
        subprocess.run(["sudo", "poweroff"])


if __name__ == "__main__":
    main()
