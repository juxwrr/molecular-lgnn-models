"""Run regen.py over every completed main-condition run, a few processes at a time (WSL).

  ~/training/gpu-venv7/bin/python paper_figs/run_regen.py --workers 4 [--only aspirin/main/M3_s0 ...]

Each worker is pinned to its own block of cores. Runs whose output already exists are skipped.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import queue
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import FIGDATA, slug  # noqa: E402


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--only", nargs="*")
    cli.add_argument("--failed", action="store_true", help="replay the failed main runs' best checkpoints instead")
    args = cli.parse_args()
    rows = list(csv.DictReader(open(FIGDATA / "runs.csv", encoding="utf-8")))
    status = "failed" if args.failed else "completed"
    todo = args.only or [r["run"] for r in rows if r["condition"] == "main" and r["status"] == status]
    outdir = FIGDATA / ("rollout_failed" if args.failed else "rollout")
    # Slowest first (M6, the largest molecule), so the pool ends together.
    todo.sort(key=lambda r: (r.split("/")[2][:2] != "M6", r.split("/")[0] != "ac-ala3"))
    todo = [r for r in todo if not (outdir / f"{slug(r)}.npz").exists()]
    cores = os.cpu_count()
    block = max(1, cores // args.workers)
    slots = queue.Queue()
    for i in range(args.workers):
        slots.put(f"{i * block}-{(i + 1) * block - 1}")
    logs = FIGDATA / "regen_logs"
    logs.mkdir(parents=True, exist_ok=True)

    def one(run):
        cpus = slots.get()
        try:
            with open(logs / f"{slug(run)}.log", "w") as log:
                code = subprocess.call(["taskset", "-c", cpus, sys.executable, str(HERE / "regen.py"), run] + (["--failed"] if args.failed else []),
                                       stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, "JAX_PLATFORMS": "cpu"})
            print(f"{run}: exit {code}", flush=True)
        finally:
            slots.put(cpus)

    print(f"{len(todo)} runs, {args.workers} workers x {block} cores", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, todo))


if __name__ == "__main__":
    main()
