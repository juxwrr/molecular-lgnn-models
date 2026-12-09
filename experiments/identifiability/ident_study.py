"""Controlled identifiability tests on synthetic MMFF94 ethanol, sized for one 9-hour Kaggle TPU session.

Stage 2 of ../research_plan_pre.md. Seven trajectories with a known potential (synthetic_md.py):

  E0  ordinary ethanol, NVE                     -> baseline; energy R^2 without DFT noise
  E1  every H replaced by D, NVE                -> D recovered as inertia (2.014 amu)
  E2  only the hydroxyl H replaced by D, NVE    -> one species label, two masses: the per-species
                                                   mass head cannot represent it, the per-atom head can
  E3  per-atom Langevin friction 1e-6 ... 1e-3/fs -> momentum conservation broken by a known amount

Every cell trains the angle-aware LGNN (M3) with --centering constant, so no mass information
enters through the preprocessing. Work is split across the TPU VM:

  CPU pool  float64 (the paper's numerics): seeds 0-2 of every cell first, then seeds 3-4.
  TPU pool  float32, one run per chip: seed 0 of every cell, then seed 1, as a check of float32.

Jobs start in priority order while the predicted duration fits the time budget. At the limit,
running jobs stop at their last checkpoint (every 1000 steps); rerunning resumes them and skips
finished ones. After every job, summary.json and report.json / report.md are rewritten.

  python ident_study.py /kaggle/working/ident --hours 8.2
  python ident_study.py out --hours 0.3 --steps 200 --windows 20 --tpu off --cpu-workers 3 \\
      --core-seeds 0 --extra-seeds --cells E0_H_species E2_OD_atom      # quick local test
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import molecular_lgnn as ml  # noqa: E402
import run_study  # noqa: E402  (chip_env, matched_widths, run_logged and its STOP event)

STOP = run_study.STOP
TRAJECTORIES = {
    "e0_h_nve": ["--isotopes", "none"],
    "e1_d_nve": ["--isotopes", "all-H"],
    "e2_oh_d_nve": ["--isotopes", "OH"],
    "e3_gamma_1e-6": ["--gamma", "1e-6"],
    "e3_gamma_1e-5": ["--gamma", "1e-5"],
    "e3_gamma_1e-4": ["--gamma", "1e-4"],
    "e3_gamma_1e-3": ["--gamma", "1e-3"],
}
# SHA-256 of R from the local validation run (RDKit 2026.09.3, numpy 2.5.3, seed 0). A mismatch
# only means a different RDKit/numpy build; the trajectory is still valid and its own report counts.
EXPECTED_R_SHA256 = {
    "e0_h_nve": "685e4d7ff33b3d8b8d86802a37d97462810bb47cc5d526b3b85f78e89adbb3f8",
    "e1_d_nve": "8f15251db9de77ab13f2b5a070692fc43f332db69f76e25391702c61f63371b7",
    "e2_oh_d_nve": "3662d4caba0ec83ce94402d517a26adf675cc7a55b3464011960738d5a730f18",
    "e3_gamma_1e-6": "7aa6082e95276eafd2deb509a48fae79131b09b3e407cbf86787125b58586fb9",
    "e3_gamma_1e-5": "30fed4a8d8f46bc6807d92930b83d1eae4b3a0008f53575f116d5d69d42f778a",
    "e3_gamma_1e-4": "fb109f650a89c86c53024343c2a2b6c4d698c2fa432ef369e4e0560158f42755",
    "e3_gamma_1e-3": "ef3ee05db762c6be8ccf5bec18dd494a62609c96091459c00122c2de3d383066",
}
CELLS = {  # cell: (trajectory, extra train arguments)
    "E0_H_species": ("e0_h_nve", []),
    "E0_H_atom": ("e0_h_nve", ["--mass-head", "atom"]),
    "E1_D_species": ("e1_d_nve", []),
    "E2_OD_species": ("e2_oh_d_nve", []),
    "E2_OD_atom": ("e2_oh_d_nve", ["--mass-head", "atom"]),
    "E3_gamma_1e-6": ("e3_gamma_1e-6", []),
    "E3_gamma_1e-5": ("e3_gamma_1e-5", []),
    "E3_gamma_1e-4": ("e3_gamma_1e-4", []),
    "E3_gamma_1e-3": ("e3_gamma_1e-3", []),
}
HYDROXYL_H = 8  # atom index of the O-H hydrogen in synthetic_md.ETHANOL_Z
START = time.time()


def log(message):
    print(f"{time.strftime('%H:%M:%S')} [{(time.time() - START) / 3600:5.2f} h] {message}", flush=True)


def r_hash(path):
    with np.load(path, allow_pickle=False) as d:
        return hashlib.sha256(np.ascontiguousarray(d["R"]).tobytes()).hexdigest()


def generate(data_dir, input_dir=None):
    """Use the prebuilt trajectories in input_dir (read-only, e.g. an attached Kaggle dataset) when
    present; otherwise write them to data_dir (about 15 s each, run in parallel)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    running = {}
    paths = {}
    for name in TRAJECTORIES:
        prebuilt = Path(input_dir) / f"{name}.npz" if input_dir else None
        paths[name] = data_dir / f"{name}.npz"
        if prebuilt and prebuilt.exists():
            try:
                good = r_hash(prebuilt) == EXPECTED_R_SHA256[name]
            except Exception as error:  # damaged file
                log(f"{prebuilt} cannot be read ({error})")
                good = False
            if good:
                paths[name] = prebuilt
            else:
                log(f"{prebuilt} is not the validated trajectory; generating {name} instead")
    for name, extra in TRAJECTORIES.items():
        path = paths[name]
        if not path.exists():
            command = [sys.executable, str(HERE / "synthetic_md.py"), str(path.with_suffix(".partial.npz")),
                       "--seed", "0", *extra]
            running[name] = (subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                              text=True), path)
    for name, (process, path) in running.items():
        _, err = process.communicate()
        if process.returncode:
            sys.exit(f"Trajectory {name} failed:\n{err[-2000:]}")
        path.with_suffix(".partial.npz").replace(path)
    info = {}
    for name in TRAJECTORIES:
        path = paths[name]
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
        digest = r_hash(path)
        info[name] = {"path": str(path), "R_sha256": digest,
                      "matches_local_validation": digest == EXPECTED_R_SHA256[name],
                      "rdkit": meta["rdkit"], "validation": meta["validation"]}
        v = meta["validation"]
        log(f"{name}: species fit {v['momentum_fit_species']['masses_amu']}, balance residual "
            f"{v['momentum_fit_species']['balance_residual_true_masses']:.2g}, "
            f"{'same as' if info[name]['matches_local_validation'] else 'DIFFERENT from'} the local trajectory")
    return info


def tpu_chips():
    """Number of TPU chips usable one per process (0 when there is no TPU or that fails)."""
    code = "import jax; d = jax.devices(); print('PROBE', jax.default_backend(), len(d))"
    try:
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                              env={**os.environ, "JAX_PLATFORMS": "tpu"})
    except subprocess.TimeoutExpired:
        return 0
    line = next((x for x in done.stdout.splitlines() if x.startswith("PROBE")), "")
    if line.split()[1:2] != ["tpu"]:
        log("No usable TPU: " + (done.stderr[-300:].strip() or line))
        return 0
    n = int(line.split()[2])
    probe = "import jax; print('PROBE', jax.default_backend(), jax.device_count())"
    processes = [subprocess.Popen([sys.executable, "-c", probe], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, env={**os.environ, "JAX_PLATFORMS": "tpu", **run_study.chip_env(i)})
                 for i in range(n)]
    ok = True
    for process in processes:
        try:
            out, _ = process.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            process.kill()
            out = ""
        ok &= any(x.split()[1:] == ["tpu", "1"] for x in out.splitlines() if x.startswith("PROBE"))
    log(f"TPU: {n} chips, one process per chip {'works' if ok else 'failed'}")
    return n if ok else 0


def meminfo_gb(field):
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("inf")


def mem_available_gb():
    return meminfo_gb("MemAvailable")


def usable_cpus():
    """CPU ids this process may run on (a container can allow fewer than os.cpu_count())."""
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:
        return list(range(os.cpu_count() or 1))


def pinning_works(cpus):
    if not shutil.which("taskset"):
        return False
    try:
        return subprocess.run(["taskset", "-c", str(cpus[-1]), "true"], capture_output=True,
                              timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def check_continuity(out, info):
    """A resumed study must keep training on the trajectories it started with. If one changed
    (regenerated by another RDKit/numpy build), its unfinished runs restart from scratch."""
    path = out / "trajectories.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    for name, entry in info.items():
        if name in old and old[name] != entry["R_sha256"]:
            log(f"WARNING: {name} differs from the trajectory this study started with; "
                "its unfinished runs restart from scratch")
            for cell, (trajectory, _) in CELLS.items():
                if trajectory == name:
                    for run in out.glob(f"float*/{cell}/M3_s*"):
                        if not (run / "evaluation.json").exists():
                            shutil.rmtree(run)
    path.write_text(json.dumps({n: e["R_sha256"] for n, e in info.items()}, indent=2), encoding="utf-8")


class Study:
    def __init__(self, args, info, width):
        self.args, self.info, self.width = args, info, width
        self.lock = threading.Lock()
        self.tpu_eval = threading.Lock()  # TPU evaluations compile long rollouts; one at a time
        self.queues = {"cpu": [], "tpu": []}
        self.durations = {"cpu": [], "tpu": []}
        self.records = {}
        cells = [c for c in CELLS if not args.cells or c in args.cells]
        for priority, seeds in enumerate((args.core_seeds, args.extra_seeds)):
            for seed in seeds:
                for cell in cells:
                    self.queues["cpu"].append(self.job(cell, seed, "cpu", priority))
        for seed in args.tpu_seeds:
            for cell in cells:
                self.queues["tpu"].append(self.job(cell, seed, "tpu", 0))

    def job(self, cell, seed, device, priority):
        precision = "float64" if device == "cpu" else "float32"
        return {"cell": cell, "seed": seed, "device": device, "precision": precision, "priority": priority,
                "trajectory": CELLS[cell][0], "run": str(Path(self.args.out) / precision / cell / f"M3_s{seed}")}

    def predicted_s(self, job):
        done = self.durations[job["device"]]
        full = float(np.median(done)) if done else self.args.prior_hours * 3600
        checkpoint = Path(job["run"]) / "checkpoint.json"
        if checkpoint.exists():  # a paused run only needs its remaining steps
            full *= 1 - json.loads(checkpoint.read_text())["step"] / self.args.steps
        return full

    def next_job(self, device):
        with self.lock:
            while self.queues[device]:
                job = self.queues[device].pop(0)
                key = f"{job['precision']}/{job['cell']}/s{job['seed']}"
                if (Path(job["run"]) / "evaluation.json").exists():
                    self.records[key] = self.finish(job, "completed earlier")
                    continue
                left = self.args.hours * 3600 - (time.time() - START)
                if self.predicted_s(job) > left:
                    self.records[key] = {**job, "status": "not started (time budget)"}
                    continue
                return job
        return None

    def env(self, device, slot):
        env = dict(os.environ)
        if device == "cpu":
            env.update(JAX_PLATFORMS="cpu", LGNN_PRECISION="float64")
        else:
            env.update(JAX_PLATFORMS="tpu", LGNN_PRECISION="float32",
                       LGNN_COMPILE_LOCK=str(Path(self.args.out) / "tpu_compile.lock"), **run_study.chip_env(slot))
        return env

    def pin(self, device, slot):
        """taskset prefix: TPU workers share the reserved cores, each CPU worker gets its own."""
        a, cpus = self.args, self.cpus
        if not a.cores_per_worker:
            return []
        if device == "tpu":
            chosen = cpus[:a.reserve_cores]
        else:
            first = a.reserve_cores + slot * a.cores_per_worker
            chosen = cpus[first:first + a.cores_per_worker]
        return ["taskset", "-c", ",".join(map(str, chosen))] if chosen else []

    def worker(self, device, slot):
        while not STOP.is_set():
            job = self.next_job(device)
            if job is None:
                return
            while mem_available_gb() < self.args.min_free_gb and not STOP.is_set():
                time.sleep(30)
            if STOP.is_set():
                self.store(job, {**job, "status": "not started (time limit)"})
                return
            self.store(job, self.run(job, slot))

    def run(self, job, slot):
        a, run = self.args, Path(job["run"])
        run.parent.mkdir(parents=True, exist_ok=True)
        if run.exists() and not (run / "checkpoint.json").exists() and not (run / "result.json").exists():
            shutil.rmtree(run)  # stopped before its first checkpoint: start it again
        data = self.info[job["trajectory"]]["path"]
        env, pin = self.env(job["device"], slot), self.pin(job["device"], slot)
        logs = Path(a.out) / "logs"
        logs.mkdir(exist_ok=True)
        name = f"{job['precision']}_{job['cell']}_s{job['seed']}"
        command = [*pin, sys.executable, str(HERE / "molecular_lgnn.py"), "train", data, str(run),
                   "--model", "M3", "--family", "MD17", "--seed", str(job["seed"]), "--width", str(self.width),
                   "--batch", str(a.batch), "--steps", str(a.steps), "--precision", job["precision"],
                   "--centering", "constant", "--resume", *CELLS[job["cell"]][1]]
        log(f"start {name} on {job['device']} slot {slot}")
        began = time.time()
        for attempt in range(a.kill_retries + 1):
            code = run_study.run_logged(command, logs / f"{name}.train.log", env)
            if code is None or code >= 0 or STOP.is_set() or attempt == a.kill_retries:
                break
            # Killed from outside (most likely out of memory): continue from the last checkpoint,
            # or start over if it died before writing one.
            if not (run / "checkpoint.json").exists() and not (run / "result.json").exists():
                shutil.rmtree(run, ignore_errors=True)
            log(f"{name} was killed (exit {code}); restarting from its last checkpoint")
            while mem_available_gb() < a.min_free_gb and not STOP.is_set():
                time.sleep(30)
        if code is None:
            log(f"paused {name} at its last checkpoint (time limit)")
            return {**job, "status": "paused at a checkpoint (time limit); rerun to resume"}
        if code or not (run / "result.json").exists():
            log(f"FAILED {name}: train exited with code {code}")
            return {**job, "status": f"train exited with code {code}"}
        trained = time.time() - began
        result = json.loads((run / "result.json").read_text())
        if not result.get("status", "").startswith("failed"):
            evaluate = [*pin, sys.executable, str(HERE / "molecular_lgnn.py"), "evaluate", data, str(run),
                        "--windows", str(a.windows)]
            gate = self.tpu_eval if job["device"] == "tpu" else threading.Lock()
            with gate:
                done = subprocess.run(evaluate, capture_output=True, text=True, env=env)
            (logs / f"{name}.evaluate.log").write_text(done.stdout + done.stderr, encoding="utf-8")
            if done.returncode == 0:
                (run / "evaluation.json").write_text(done.stdout, encoding="utf-8")
        with self.lock:
            self.durations[job["device"]].append(time.time() - began)
        record = self.finish(job, "completed" if (run / "evaluation.json").exists()
                             else f"trained ({result.get('status')}); not evaluated")
        record["train_hours"] = round(trained / 3600, 3)
        ev = record.get("evaluation", {})
        log(f"done {name} in {(time.time() - began) / 3600:.2f} h: force cosine {ev.get('force_cosine')}, "
            f"masses {ev.get('mass_amu')}")
        return record

    def finish(self, job, status):
        run = Path(job["run"])
        record = {**job, "status": status}
        if (run / "result.json").exists():
            record["result"] = json.loads((run / "result.json").read_text())
        if (run / "evaluation.json").exists():
            record["evaluation"] = json.loads((run / "evaluation.json").read_text())
        return record

    def store(self, job, record):
        with self.lock:
            self.records[f"{job['precision']}/{job['cell']}/s{job['seed']}"] = record
            out = Path(self.args.out)
            rows = sorted(self.records.values(), key=lambda r: (r["precision"], r["cell"], r["seed"]))
            (out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            report = make_report(rows, self.info)
            (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            (out / "report.md").write_text(report_markdown(report), encoding="utf-8")


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return [float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else None]


def make_report(rows, info):
    report = {"trajectories": {k: {"R_sha256_matches_local": v["matches_local_validation"],
                                   "direct_fit_species": v["validation"]["momentum_fit_species"],
                                   "direct_fit_per_atom": v["validation"]["momentum_fit_per_atom"]}
                               for k, v in info.items()}, "cells": {}}
    for precision in ("float64", "float32"):
        for cell in CELLS:
            done = [r["evaluation"] for r in rows if r["precision"] == precision and r["cell"] == cell
                    and "evaluation" in r]
            if not done:
                continue
            true = np.asarray(done[0]["true_mass_amu_atoms"])
            atoms = np.asarray([e["mass_amu_atoms"] for e in done])
            ratio = atoms / true
            h_other = [i for i in range(len(true)) if true[i] < 3 and i != HYDROXYL_H]
            report["cells"][f"{precision}/{cell}"] = {
                "runs": len(done),
                "seeds": sorted(r["seed"] for r in rows if r["precision"] == precision and r["cell"] == cell
                                and "evaluation" in r),
                "mass_amu_by_element": {z: mean_sd([e["mass_amu"][z] for e in done]) for z in done[0]["mass_amu"]},
                "hydroxyl_H_mass_amu": mean_sd(list(atoms[:, HYDROXYL_H])),
                "hydroxyl_H_true_amu": float(true[HYDROXYL_H]),
                "other_H_mass_amu": mean_sd(list(atoms[:, h_other].mean(axis=1))),
                "other_H_true_amu": float(true[h_other].mean()),
                "max_atom_mass_error": mean_sd(list(np.abs(ratio - 1).max(axis=1))),
                "runs_all_atoms_within_10pct": int(np.sum(np.abs(ratio - 1).max(axis=1) <= .10)),
                "force_cosine": mean_sd([e["force_cosine"] for e in done]),
                "force_MAE_kcal_mol_A": mean_sd([e["force_component_MAE_kcal_mol_A"] for e in done]),
                "energy_R2": mean_sd([e.get("static_potential_offset_R2") for e in done]),
                "rmse_K16_A": mean_sd([e["rmse_K16_A"] for e in done]),
                "rmse_K100_A": mean_sd([e["rmse_K100_A"] for e in done]),
            }
    report["unfinished"] = [f"{r['precision']}/{r['cell']}/s{r['seed']}: {r['status']}" for r in rows
                            if "evaluation" not in r]
    return report


def report_markdown(report):
    fmt = lambda x, d=3: "—" if x is None else (f"{x[0]:.{d}f}" + ("" if x[1] is None else f" ± {x[1]:.{d}f}"))
    lines = ["# Controlled identifiability tests (synthetic MMFF94 ethanol)", "",
             "Masses are effective inertias with carbon fixed at 12.011 amu; mean ± SD over seeds.", "",
             "| Cell | Runs | O (amu) | O–H hydrogen (amu, true) | Other H (amu, true) | Max atom mass error | "
             "All atoms within 10% | Force cosine | Energy R² | RMSE 100 steps (Å) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in report["cells"].items():
        lines.append(f"| {key} | {c['runs']} | {fmt(c['mass_amu_by_element'].get('8'))} | "
                     f"{fmt(c['hydroxyl_H_mass_amu'])} ({c['hydroxyl_H_true_amu']}) | "
                     f"{fmt(c['other_H_mass_amu'])} ({c['other_H_true_amu']}) | {fmt(c['max_atom_mass_error'])} | "
                     f"{c['runs_all_atoms_within_10pct']}/{c['runs']} | {fmt(c['force_cosine'])} | "
                     f"{fmt(c['energy_R2'])} | {fmt(c['rmse_K100_A'])} |")
    lines += ["", "## Model-free momentum-balance fit on each training block", "",
              "| Trajectory | Balance residual (true masses) | Species fit (H, O) | Max error, species fit | "
              "Max error, per-atom fit |", "|---|---|---|---|---|"]
    for name, t in report["trajectories"].items():
        s, a = t["direct_fit_species"], t["direct_fit_per_atom"]
        lines.append(f"| {name} | {s['balance_residual_true_masses']:.2g} | {s['masses_amu']} | "
                     f"{s['max_relative_error']:.2g} | {a['max_relative_error']:.2g} |")
    if report["unfinished"]:
        lines += ["", "## Not finished", ""] + [f"- {x}" for x in report["unfinished"]]
    return "\n".join(lines) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("out")
    cli.add_argument("--data-dir", help="Folder for generated trajectories (default OUT/data)")
    cli.add_argument("--input-dir", help="Read-only folder with prebuilt trajectories, used when present")
    cli.add_argument("--kill-retries", type=int, default=2, help="Restarts of a run killed from outside")
    cli.add_argument("--hours", type=float, default=8.2, help="Time budget from start; leave ~30 min of the session")
    cli.add_argument("--steps", type=int, default=20000)
    cli.add_argument("--batch", type=int, default=16)
    cli.add_argument("--windows", type=int, default=500)
    cli.add_argument("--params", type=int, default=50000)
    cli.add_argument("--core-seeds", type=int, nargs="*", default=[0, 1, 2])
    cli.add_argument("--extra-seeds", type=int, nargs="*", default=[3, 4])
    cli.add_argument("--tpu-seeds", type=int, nargs="*", default=[0, 1])
    cli.add_argument("--cells", nargs="*", choices=list(CELLS), help="Subset of cells (default all)")
    cli.add_argument("--tpu", choices=("auto", "off"), default="auto")
    cli.add_argument("--cpu-workers", type=int, help="Default: (cores - reserve) // cores-per-worker")
    cli.add_argument("--cores-per-worker", type=int, default=8, help="CPU cores pinned per float64 run; 0 = no pinning")
    cli.add_argument("--reserve-cores", type=int, default=16, help="Cores left for the TPU runs and the system")
    cli.add_argument("--min-free-gb", type=float, default=4., help="Wait to start a run below this free memory")
    cli.add_argument("--prior-hours", type=float, default=4., help="Assumed run time before any run has finished")
    args = cli.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = generate(Path(args.data_dir) if args.data_dir else out / "data", args.input_dir)
    check_continuity(out, info)
    with np.load(info["e0_h_nve"]["path"], allow_pickle=False) as d:
        n_atoms = len(d["z"])
    width, params = run_study.matched_widths(n_atoms, args.params, ["M3"])["M3"]
    cpus = usable_cpus()
    cores = len(cpus)
    chips = tpu_chips() if args.tpu == "auto" else 0
    if not chips:
        args.reserve_cores = 0
    if args.cpu_workers is None:
        by_cores = (cores - args.reserve_cores) // max(1, args.cores_per_worker)
        # About 2.5 GB per float64 run at its peak (measured); keep room for the TPU runs.
        by_memory = int((meminfo_gb("MemTotal") - 8 - 4 * chips) // 3) if meminfo_gb("MemTotal") < 1e9 else by_cores
        args.cpu_workers = max(1, min(by_cores, by_memory))
    if args.cores_per_worker and (args.reserve_cores + args.cpu_workers * args.cores_per_worker > cores
                                  or not pinning_works(cpus)):
        log("Cannot pin every worker to its own cores; running without pinning")
        args.cores_per_worker = 0
    study = Study(args, info, width)
    study.cpus = cpus
    if not chips:
        study.queues["tpu"].clear()
    (out / "study.json").write_text(json.dumps({**vars(args), "width": width, "parameters": params, "cores": cores,
                                                "memory_gb": meminfo_gb("MemTotal"), "tpu_chips": chips,
                                                "cells": CELLS}, indent=2), encoding="utf-8")
    log(f"M3 width {width} ({params:,} parameters); {cores} cores, {chips} TPU chips; "
        f"{len(study.queues['cpu'])} float64 jobs on {args.cpu_workers} CPU workers, "
        f"{len(study.queues['tpu'])} float32 jobs on {chips} chips; budget {args.hours} h")
    timer = threading.Timer(max(0., args.hours * 3600 - (time.time() - START)), STOP.set)
    timer.daemon = True
    timer.start()
    threads = [threading.Thread(target=study.worker, args=("cpu", i)) for i in range(args.cpu_workers)]
    threads += [threading.Thread(target=study.worker, args=("tpu", i)) for i in range(chips)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with study.lock:  # jobs never reached (budget ran out while others were running)
        for device in study.queues:
            for job in study.queues[device]:
                study.records.setdefault(f"{job['precision']}/{job['cell']}/s{job['seed']}",
                                         {**job, "status": "not started (time limit)"})
            study.queues[device].clear()
    any_job = next(iter(study.records.values()), None)
    if any_job:
        study.store(any_job, study.records[f"{any_job['precision']}/{any_job['cell']}/s{any_job['seed']}"])
    log("finished; report in " + str(out / "report.md"))
    print((out / "report.md").read_text(encoding="utf-8") if (out / "report.md").exists() else "No report.")


if __name__ == "__main__":
    main()
