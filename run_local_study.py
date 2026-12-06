"""Shrunk study for one desktop: Windows CPU workers plus a WSL ROCm GPU launcher.

Every launcher reads the same prioritized job list and claims jobs atomically
through files in <out>/claims, so CPU and GPU launchers can run side by side.
Each launcher prefers the models it runs fastest (GPU: M6, M1, M2; CPU: M3).
Phase 1 is the main comparison; phases 2-3 run only while time remains.

Windows (CPU):
  python run_local_study.py runs/local_study --device cpu --workers 3 ^
      --ethanol %USERPROFILE%/Downloads/md17_ethanol.npz ^
      --aspirin %USERPROFILE%/Downloads/md17_aspirin_dl/md17_aspirin.npz
WSL (GPU), same folder through /mnt/c:
  ~/training/gpu-venv7/bin/python run_local_study.py runs/local_study --device gpu --workers 1 \
      --ethanol /mnt/c/Users/<you>/Downloads/md17_ethanol.npz --aspirin /mnt/c/.../md17_aspirin.npz
  Keep one GPU worker. Under WSL, two training processes on the RX 7900 XT slowed
  each other about fivefold (measured 1.15 -> ~6 s/step), so one at a time is faster.
Results table at any time:
  python run_local_study.py runs/local_study --summarize
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time

import numpy as np

import molecular_lgnn as ml

HERE = Path(__file__).resolve().parent

# Shrunk protocol (see the research plan, "Shrunk desktop protocol").
PARAMS = 50000      # matched parameters per model (plan: 0.5-1M)
STEPS = 20000       # updates per run (plan: 200k on MD17)
BATCH = 16          # windows per update (plan: 32)
WINDOWS = 500       # held-out evaluation windows (plan: 500)
TRUE_MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}

PREFERENCE = {"gpu": ("M6", "M1", "M2", "M3"), "cpu": ("M3", "M1", "M2", "M6")}
# GPU memory per seed in a grouped process (multi_seed.py) at its peak stage, K=8,
# for aspirin (the larger molecule), from XLA's compiled memory plan on the RX 7900 XT.
SEED_GB = {"M1": 0.67, "M2": 1.32, "M3": 1.85, "M6": 3.76}


def protocol():
    """(phase, system, tag, model, seed, extra train args), in priority order."""
    jobs = []
    for seed in range(5):
        for system in ("ethanol", "aspirin"):
            for model in ("M1", "M2", "M3"):
                jobs.append((1, system, "main", model, seed, []))
            if seed < 3:
                jobs.append((1, system, "main", "M6", seed, []))
    for seed in range(3):
        for model in ("M1", "M3"):
            jobs.append((2, "aspirin", "known_t", model, seed, ["--known-t"]))
        for model in ("M1", "M2", "M3"):
            jobs.append((2, "aspirin", "noise_1e-3", model, seed, ["--noise", "0.001"]))
    for seed in (3, 4):
        for system in ("ethanol", "aspirin"):
            jobs.append((3, system, "main", "M6", seed, []))
    return jobs


def run_dir(out, job):
    _, system, tag, model, seed, _ = job
    return Path(out) / system / tag / f"{model}_s{seed}"


def claim(out, job, device):
    """Atomically claim a job; returns False if another launcher has it."""
    path = Path(out) / "claims" / ("__".join(run_dir(out, job).relative_to(out).parts) + ".claim")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        json.dump(dict(device=device, host=socket.gethostname(), pid=os.getpid(), started=time.time()), f)
    return True


def alive(info):
    """Whether the launcher that wrote a claim is still running on this host."""
    if info.get("host") != socket.gethostname() or not info.get("pid"):
        return False
    if os.name == "nt":  # os.kill would terminate the process on Windows
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, info["pid"])  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(info["pid"], 0)
    except (OSError, SystemError):
        return False
    return True


def release_stale(out, device):
    """At startup, drop this device's unfinished claims and partial run folders,
    except those of another launcher still running here (a second GPU launcher)."""
    for path in (Path(out) / "claims").glob("*.claim"):
        info = json.loads(path.read_text() or "{}")
        run = Path(out).joinpath(*path.stem.split("__"))
        if info.get("device") == device and not (run / "result.json").exists() and not alive(info):
            shutil.rmtree(run, ignore_errors=True)
            path.unlink()
            print(f"Restarting unfinished run {run}", flush=True)


def execute(args, group, width, data):
    """Train one job, or several that differ only in seed (vectorized in one
    process by multi_seed.py), then evaluate each run."""
    job = group[0]
    _, system, tag, model, seed, extra = job
    logs = Path(args.out) / "logs"
    family = "MD17"
    options = ["--model", model, "--family", family, "--width", str(width), "--batch", str(BATCH),
               "--steps", str(args.steps), *extra]
    if len(group) == 1:
        run = run_dir(args.out, job)
        name = "__".join(run.relative_to(args.out).parts)
        command = [sys.executable, str(HERE / "molecular_lgnn.py"), "train", data, str(run),
                   "--seed", str(seed), *options]
    else:
        seeds = [j[4] for j in group]
        pattern = str(Path(args.out) / system / tag / f"{model}_s{{seed}}")
        name = f"{system}__{tag}__{model}_s{'+'.join(map(str, seeds))}"
        command = [sys.executable, str(HERE / "multi_seed.py"), data, pattern,
                   "--seeds", *map(str, seeds), *options]
    # JAX reserves 75% of GPU memory per process by default, so a second GPU run
    # cannot start (under WSL it oversubscribes and hangs). These runs need well
    # under 1 GB each, so allocate on demand instead.
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"} if args.device == "gpu" else None
    started = time.time()
    with (logs / f"{name}.train.log").open("w", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    hours = (time.time()-started)/3600
    reports = []
    for j in group:
        run = run_dir(args.out, j)
        each = "__".join(run.relative_to(args.out).parts)
        if not (run / "result.json").exists():
            reports.append(f"{each}: train exited with code {code}")
            continue
        result = json.loads((run / "result.json").read_text())
        if not result["status"].startswith("failed"):
            done = subprocess.run([sys.executable, str(HERE / "molecular_lgnn.py"), "evaluate", data, str(run),
                                   "--windows", str(args.windows)], capture_output=True, text=True, env=env)
            (logs / f"{each}.evaluate.log").write_text(done.stdout + done.stderr, encoding="utf-8")
            if done.returncode == 0:
                (run / "evaluation.json").write_text(done.stdout, encoding="utf-8")
        reports.append(f"{each}: {result['status']} in {hours:.2f} h on {args.device}")
    return "; ".join(reports)


def launch(args):
    data = {"ethanol": args.ethanol, "aspirin": args.aspirin}
    widths = {}
    for system, path in data.items():
        with np.load(path, allow_pickle=False) as f:
            n = f["z"].shape[-1]
        for model in ml.MODELS:
            for known_t in (False, True):
                c = ml.matched_config(model, n, target_parameters=PARAMS, scaled_heads=model != "M6",
                                      feature_norm=model == "M3", nonbonded=model == "M3",
                                      convex_kinetic=model in ("M2", "M3") and not known_t, known_t=known_t)
                widths[system, model, known_t] = c.width
    out = Path(args.out)
    for sub in ("claims", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(dict(
        params=PARAMS, steps=STEPS, batch=BATCH, windows=WINDOWS, jobs=protocol(),
        widths={f"{s}/{m}/known_t={k}": w for (s, m, k), w in widths.items()}), indent=2), encoding="utf-8")
    release_stale(out, args.device)
    deadline = time.time() + args.claim_hours * 3600
    order = {m: i for i, m in enumerate(PREFERENCE[args.device])}
    # Phase, then seed, then device preference: a time cut leaves complete seeds across models.
    # --first moves named runs ahead (to start the longest ones early when other machines share the queue).
    first = lambda j: f"{j[1]}/{j[2]}/{j[3]}_s{j[4]}" not in args.first
    jobs = sorted(protocol(), key=lambda j: (first(j), j[0], j[4], order[j[3]]))[:args.max_jobs]
    lock = threading.Lock()

    def worker(slot):
        while time.time() < deadline:
            while (out / "PAUSED").exists():  # study_control.py pause
                time.sleep(20)
            with lock:
                job = next((j for j in jobs if not (run_dir(out, j) / "result.json").exists()
                            and claim(out, j, args.device)), None)
                group = [job]
                # Add other seeds of the same system, variant and model, in queue order.
                limit = 1 if job is None else min(args.seeds_per_process,
                                                  max(1, int(args.group_memory_gb // SEED_GB[job[3]])))
                for j in jobs:
                    if job is None or len(group) >= limit:
                        break
                    if job[3] in args.group_models and (j[1:4], j[5]) == (job[1:4], job[5]) \
                            and j[4] != job[4] and not (run_dir(out, j) / "result.json").exists() \
                            and claim(out, j, args.device):
                        group.append(j)
            if job is None:
                return
            width = widths[job[1], job[3], "--known-t" in job[5]]
            print(time.strftime("%a %H:%M"), execute(args, group, width, data[job[1]]), flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(worker, range(args.workers)))
    print("No more jobs to claim for", args.device, flush=True)


def summarize(args):
    rows = []
    for result in sorted(Path(args.out).glob("*/*/*/result.json")):
        run = result.parent
        system, tag, name = run.relative_to(args.out).parts
        model = name.split("_s")[0]
        r = json.loads(result.read_text())
        ev = json.loads((run / "evaluation.json").read_text()) if (run / "evaluation.json").exists() else {}
        masses = ev.get("mass_amu") or {}
        mass_ok = all(abs(v / TRUE_MASS[int(k)] - 1) <= .1 for k, v in masses.items()) if masses else None
        cos = ev.get("force_cosine")
        energy = ev.get("static_potential_offset_R2")
        rows.append(dict(system=system, tag=tag, model=model, run=name, status=r["status"],
                         val=r["best_validation_rmse_A"], k16=ev.get("rmse_K16_A"), k100=ev.get("rmse_K100_A"),
                         cos=cos, mae=ev.get("force_component_MAE_kcal_mol_A"), energy=energy,
                         c1=None if cos is None else cos >= .9, c2=mass_ok,
                         c3=None if energy is None else energy >= .9))
    (Path(args.out) / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    groups = {}
    for row in rows:
        groups.setdefault((row["system"], row["tag"], row["model"]), []).append(row)
    fmt = lambda xs: "-" if not xs else f"{np.mean(xs):.3f}" + (f"±{np.std(xs):.3f}" if len(xs) > 1 else "")
    print("system   tag         model runs failed  test_K16      force_cos     energy_R2     c1  c2  c3")
    for (system, tag, model), group in sorted(groups.items()):
        ok = [g for g in group if not g["status"].startswith("failed")]
        val = lambda key: [g[key] for g in ok if g[key] is not None and math.isfinite(g[key])]
        count = lambda key: sum(bool(g[key]) for g in ok)
        print(f"{system:8} {tag:11} {model:5} {len(group):4} {len(group)-len(ok):6}  {fmt(val('k16')):13} "
              f"{fmt(val('cos')):13} {fmt(val('energy')):13} {count('c1'):3} {count('c2'):3} {count('c3'):3}")
    print("c1-c3: runs meeting force cosine >= 0.90, all masses within 10%, static energy R2 >= 0.90."
          " Criterion 4 (10 ps stability) is not measured yet.")


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("out")
    cli.add_argument("--device", choices=("cpu", "gpu"))
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--ethanol")
    cli.add_argument("--aspirin")
    cli.add_argument("--claim-hours", type=float, default=44.,
                     help="Stop claiming new jobs after this long; running jobs finish")
    cli.add_argument("--summarize", action="store_true")
    cli.add_argument("--steps", type=int, default=STEPS, help="Override for quick tests only")
    cli.add_argument("--windows", type=int, default=WINDOWS, help="Override for quick tests only")
    cli.add_argument("--max-jobs", type=int, help="Only the first N jobs (quick tests)")
    cli.add_argument("--seeds-per-process", type=int, default=1,
                     help="Train up to N seeds of one model together in one process (multi_seed.py); "
                          "uses the GPU far better than separate processes")
    cli.add_argument("--group-models", nargs="+", default=list(SEED_GB),
                     help="Models whose seeds may share a process")
    cli.add_argument("--group-memory-gb", type=float, default=12.,
                     help="GPU memory budget per grouped process; caps seeds per process via SEED_GB")
    cli.add_argument("--first", nargs="+", default=[],
                     help="Runs (system/tag/model_sSEED) to claim before the usual order, e.g. the longest ones")
    args = cli.parse_args()
    if args.summarize:
        summarize(args)
    else:
        if not (args.device and args.ethanol and args.aspirin):
            cli.error("--device, --ethanol and --aspirin are required to launch")
        launch(args)


if __name__ == "__main__":
    main()
