"""Kaggle notebook: Ac-Ala3-NHMe (MD22) leg of the shrunk coupling study.

Runs as a Kaggle script with the code dataset attached and internet on.
  1. Copies the code and installs optax without letting pip replace the
     image's TPU build of JAX. Downloads the trajectory and runs the self-tests.
  2. Checks the TPU: how many chips JAX sees, and whether one process per chip
     works, so up to 8 runs can train at once.
  3. Main study on the TPU in float32 (TPUs have no float64 hardware): M6, one
     run per chip. M1-M3 on MD22 run on an Oracle Cloud CPU VM in float64
     (oci_cloud/run_md22.py), so only M6 runs here.
  4. Optionally (CROSS_CHECK), seed 0 on the VM's CPUs in float64, the desktop
     study's numerics, to check float32 against float64.
Version 9 reruns seeds 0 and 2 only. In version 8, seed 1 finished, while seeds 0
and 2 were killed (exit -9) as all three compiled their K=2 step at once. Runs
now take turns compiling (LGNN_COMPILE_LOCK), a killed run restarts from its last
checkpoint, and memory.log records the VM's memory every minute. The float64
cross-check (which agreed with float32 through step 4000 and cannot reach
step 20000 in one session) and the benchmarks (15 min of TPU compiling) are off.
Without a TPU it falls back to the CPU-only plan (all runs in float64 on CPUs).
Everything lands in /kaggle/working. To continue in a later session, attach this
notebook's output as an input; unfinished runs resume from their checkpoints.
"""
import glob
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

START = time.time()
SESSION_HOURS = 8.5  # TPU sessions end at 9 hours; CPU-only sessions at 12 (raised below)
PARAMS, STEPS, BATCH, SEEDS = 50000, 20000, 8, ["0", "2"]  # seed 1 finished in version 8
MODELS = ["M6"]  # M1-M3 of this leg run on Oracle Cloud (oci_cloud/run_md22.py)
CROSS_CHECK = False  # seed 0 on the CPUs in float64 alongside the TPU runs
BENCHMARK = False  # step-time benchmarks before the study (the TPU one compiles for ~15 min)
URL = "http://www.quantum-machine.org/gdml/data/npz/md22_Ac-Ala3-NHMe.npz"
WORK = Path("/kaggle/working")
RUN_DIRS = ("ala3_tpu_float32", "ala3_cpu_float64", "ala3")


def sh(command, env=None, **kw):
    print("$", " ".join(command), flush=True)
    return subprocess.run(command, env={**os.environ, **(env or {})}, **kw)


def remaining_hours():
    return SESSION_HOURS - (time.time() - START) / 3600


def installed(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def tpu_machine():
    return bool(glob.glob("/dev/accel*") or glob.glob("/dev/vfio/[0-9]*") or os.environ.get("TPU_NAME")
                or os.environ.get("TPU_ACCELERATOR_TYPE"))


def install_optax():
    """A bare `pip install optax` can upgrade jax/jaxlib to CPU-only wheels that
    no longer match the image's libtpu, and JAX then silently runs on the CPU.
    Pin everything already installed, so pip adds only what is missing."""
    if installed("jax") is None:
        if tpu_machine():
            sh([sys.executable, "-m", "pip", "install", "-q", "jax[tpu]", "-f",
                "https://storage.googleapis.com/jax-releases/libtpu_releases.html"], check=True)
        else:
            sh([sys.executable, "-m", "pip", "install", "-q", "jax"], check=True)
    names = ("jax", "jaxlib", "libtpu", "libtpu-nightly", "numpy", "scipy", "ml_dtypes")
    pins = [f"{name}=={installed(name)}" for name in names if installed(name)]
    constraints = WORK / "constraints.txt"
    constraints.write_text("\n".join(pins) + "\n")
    print("Keeping", ", ".join(pins), flush=True)
    sh([sys.executable, "-m", "pip", "install", "-q", "optax", "-c", str(constraints)], check=True)


def probe(env):
    """(backend, device count, device kind) as a fresh process sees them."""
    code = "import jax; d = jax.devices(); print('PROBE', jax.default_backend(), len(d), d[0].device_kind)"
    done = sh([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    line = next((l for l in done.stdout.splitlines() if l.startswith("PROBE")), None)
    if line is None:
        print(done.stderr[-1500:], flush=True)
        return None, 0, None
    _, backend, count, kind = line.split(" ", 3)
    return backend, int(count), kind


def per_chip_works(n_chips):
    """Start one probe per chip at once; each must see exactly its own chip."""
    from run_study import chip_env
    code = "import jax; print('PROBE', jax.default_backend(), jax.device_count())"
    processes = [subprocess.Popen([sys.executable, "-c", code], env={**os.environ, "JAX_PLATFORMS": "tpu",
                                                                     **chip_env(slot)},
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for slot in range(n_chips)]
    ok = True
    for slot, process in enumerate(processes):
        try:
            out, err = process.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            process.kill()
            out, err = "", "timed out"
        line = next((l for l in out.splitlines() if l.startswith("PROBE")), "")
        print(f"chip {slot}: {line or err[-300:]}", flush=True)
        ok &= line.split()[1:] == ["tpu", "1"]
    return ok


def log_memory(path, every=60):
    """Append the VM's memory use (free -m) every minute, to explain any kills."""
    def loop():
        while True:
            done = subprocess.run(["free", "-m"], capture_output=True, text=True)
            line = next((l for l in done.stdout.splitlines() if l.startswith("Mem:")), "")
            with open(path, "a") as log:
                log.write(f"{time.strftime('%H:%M:%S')} {line}\n")
            time.sleep(every)
    threading.Thread(target=loop, daemon=True).start()


log_memory(WORK / "memory.log")
source = Path(glob.glob("/kaggle/input/**/run_study.py", recursive=True)[0]).parent
code = WORK / "code"
shutil.copytree(source, code, dirs_exist_ok=True)
os.chdir(code)
sys.path.insert(0, str(code))
install_optax()

data = WORK / "md22_Ac-Ala3-NHMe.npz"
attached = glob.glob("/kaggle/input/**/md22_Ac-Ala3-NHMe.npz", recursive=True)
if attached:
    data = Path(attached[0])
    print("Using attached trajectory", data, flush=True)
elif not data.exists():
    print("Downloading", URL, flush=True)
    try:
        urllib.request.urlretrieve(URL, data)
    except OSError as error:
        sys.exit(f"Download failed ({error}). Turn on Internet in the notebook settings "
                 "(Kaggle requires a phone-verified account), or attach a dataset holding "
                 "md22_Ac-Ala3-NHMe.npz.")

# Resume: copy run folders from an attached earlier output of this notebook.
for name in RUN_DIRS:
    earlier = glob.glob(f"/kaggle/input/**/{name}/study.json", recursive=True)
    if earlier and not (WORK / name).exists():
        shutil.copytree(Path(earlier[0]).parent, WORK / name)
        print("Resuming from", Path(earlier[0]).parent, flush=True)

cpu = {"JAX_PLATFORMS": "cpu"}
sh([sys.executable, "molecular_lgnn.py", "smoke"], env=cpu, check=True)
cores = os.cpu_count() or 4
backend, n_chips, kind = probe({})
print(f"CPU cores: {cores}. JAX default backend: {backend}, {n_chips} x {kind}", flush=True)
has_tpu = backend == "tpu"
if tpu_machine() and not has_tpu:
    print("WARNING: this VM has a TPU but JAX cannot use it; running the CPU-only plan.", flush=True)

per_chip = has_tpu and n_chips > 1 and per_chip_works(n_chips)
print("One process per TPU chip:", "works" if per_chip else "not used", flush=True)
if not has_tpu:
    SESSION_HOURS = 11.5

bench = [sys.executable, "benchmark.py", str(data), "--family", "MD22", "--params", str(PARAMS),
         "--batch", str(BATCH), "--horizons", "16", "--repeats", "3", "--models", *MODELS]
if BENCHMARK:
    sh(bench, env=cpu)
if BENCHMARK and has_tpu:
    from run_study import chip_env
    sh(bench, env={"JAX_PLATFORMS": "tpu", "LGNN_PRECISION": "float32", **(chip_env(0) if per_chip else {})})
os.environ["LGNN_COMPILE_LOCK"] = str(WORK / "compile.lock")  # runs take turns compiling

hours = f"{remaining_hours() - 0.25:.2f}"
common = ["--family", "MD22", "--params", str(PARAMS), "--steps", str(STEPS), "--batch", str(BATCH),
          "--time-limit-hours", hours]
study = [sys.executable, "run_study.py", str(data)]
if has_tpu:
    jobs = [[*study, str(WORK / "ala3_tpu_float32"), *common, "--models", *MODELS, "--seeds", *SEEDS,
             "--platform", "tpu", "--precision", "float32",
             *(["--workers", str(n_chips), "--tpu-core-per-worker"] if per_chip else ["--workers", "1"])]]
    if CROSS_CHECK:
        jobs.append([*study, str(WORK / "ala3_cpu_float64"), *common, "--models", *MODELS, "--seeds", "0",
                     "--platform", "cpu", "--precision", "float64", "--workers", str(max(1, min(4, cores // 16)))])
else:
    jobs = [[*study, str(WORK / "ala3"), *common, "--models", *MODELS, "--seeds", *SEEDS,
             "--platform", "cpu", "--precision", "float64", "--workers", str(max(2, cores // 4))]]
running = []
for command in jobs:
    print("$", " ".join(command), flush=True)
    running.append(subprocess.Popen(command))
for process in running:
    process.wait()

for name in RUN_DIRS:
    summary = WORK / name / "summary.json"
    if summary.exists():
        print(f"== {name}")
        for row in json.loads(summary.read_text()):
            ev = row.get("evaluation", {})
            print(row["model"], row["seed"], row.get("status"), "val", row.get("best_validation_rmse_A"),
                  "test K16", ev.get("rmse_K16_A"), "cos", ev.get("force_cosine"),
                  "masses", ev.get("mass_amu"), "energy R2", ev.get("static_potential_offset_R2"))
print(f"Notebook finished after {(time.time() - START) / 3600:.2f} h", flush=True)
