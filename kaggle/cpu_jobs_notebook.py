"""Kaggle CPU notebook: runs a few of the desktop study's waiting runs (template).

kaggle/push_cpu_jobs.py fills in JOBS and the desktop's molecular_lgnn.py (CODE)
and pushes this as a private CPU-only script with internet on. Each run is the
exact desktop job: molecular_lgnn.py train <md17 data> <run> --seed S --model M
--family MD17 --width W --batch 16 --steps 20000 plus the job's extra arguments,
then evaluate --windows 500, in float64 on the CPU with the desktop's pinned
JAX/optax/NumPy/SciPy versions (installed into a Python 3.12 environment by uv).

The runs share the session's cores (taskset). A Kaggle CPU session ends at 12 h
and a run cannot resume, so at step 8000 (about a tenth of a run's time on the
desktop) each run's total time is predicted; a run that would not finish with
its evaluation inside the session is stopped and marked skipped, and the desktop
takes it back. Results land in /kaggle/working/runs/<system>/<tag>/<model>_s<seed>.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

START = time.time()
SESSION_HOURS = 11.6  # Kaggle stops CPU sessions at 12 h; leaves time to save the output
EVAL_HOURS = 0.4      # held-out evaluation after training (500 windows)
FRACTION_AT_8000 = 0.09  # lowest share of a run's time spent by step 8000 on the desktop (0.09-0.125)
STEPS, BATCH, WINDOWS = 20000, 16, 500
JOBS = json.loads(r'''__JOBS__''')
CODE = "__CODE_B64__"
CODE_SHA256 = "__CODE_SHA256__"
DATA_SHA256 = {"aspirin": "af4ce531bf8cf07610c0bd876cb5b321f3c301d2365720967d98d45e1db1f748",
               "ethanol": "cfb7dbace0401f375556d2cc4802217bb5fa13db991d090f0a78c5277dcdbd8a"}
URL = "http://www.quantum-machine.org/gdml/data/npz/md17_{}.npz"
WORK, TMP = Path("/kaggle/working"), Path("/tmp/lgnn")
PINS = ["jax==0.12.1", "jaxlib==0.12.1", "optax==0.2.9", "numpy==2.5.5", "scipy==1.18.1"]


def hours():
    return (time.time() - START) / 3600


def log(*args):
    print(f"[{hours():5.2f} h]", *args, flush=True)


def sh(command, **kw):
    log("$", " ".join(map(str, command)))
    return subprocess.run(command, **kw)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    """Python 3.12 venv with the desktop's pinned versions (uv fetches the interpreter)."""
    venv = TMP / "venv"
    sh([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    sh([sys.executable, "-m", "uv", "venv", "-q", "-p", "3.12", str(venv)], check=True)
    py = str(venv / "bin" / "python")
    sh([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", py, *PINS], check=True)
    versions = subprocess.run([py, "-c", "import jax, jaxlib, optax, numpy, scipy, sys; print(sys.version.split()[0], "
                               "jax.__version__, jaxlib.__version__, optax.__version__, numpy.__version__, "
                               "scipy.__version__)"], capture_output=True, text=True).stdout.strip()
    log("environment:", versions)
    return py, versions


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    out = WORK / "runs"
    logs = WORK / "logs"
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)
    code = TMP / "molecular_lgnn.py"
    code.write_bytes(base64.b64decode(CODE))
    assert sha256(code) == CODE_SHA256, "molecular_lgnn.py does not match the desktop copy"
    py, versions = environment()
    data = {}
    for system in sorted({j["system"] for j in JOBS}):
        path = TMP / f"md17_{system}.npz"
        for attempt in range(5):
            if sh(["curl", "-sSfL", "-o", str(path), URL.format(system)]).returncode == 0:
                break
            time.sleep(30)
        assert sha256(path) == DATA_SHA256[system], f"md17_{system}.npz does not match the desktop copy"
        data[system] = str(path)
    cores = sorted(os.sched_getaffinity(0))
    per = max(1, len(cores) // len(JOBS))
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    running, report = {}, {"cores": len(cores), "environment": versions, "runs": {}}
    for i, job in enumerate(JOBS):
        pin = ",".join(map(str, cores[i * per:(i + 1) * per] or cores))
        run = out / job["run"]
        run.parent.mkdir(parents=True, exist_ok=True)
        command = ["taskset", "-c", pin, py, str(code), "train", data[job["system"]], str(run),
                   "--seed", str(job["seed"]), "--model", job["model"], "--family", "MD17",
                   "--width", str(job["width"]), "--batch", str(BATCH), "--steps", str(STEPS), *job["extra"]]
        handle = open(logs / f"{job['run'].replace('/', '__')}.train.log", "w")
        running[job["run"]] = (subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=env), job, pin,
                               time.time())
        log(job["run"], "started on cores", pin)
    checked = set()
    while running:
        time.sleep(30)
        for name, (process, job, pin, started) in list(running.items()):
            run = out / name
            metrics = run / "metrics.jsonl"
            if name not in checked and metrics.exists():
                last = {}
                for line in reversed(metrics.read_text().strip().splitlines()):
                    try:
                        last = json.loads(line)
                        break
                    except json.JSONDecodeError:  # a line still being written
                        continue
                if last.get("step", 0) >= 8000:
                    checked.add(name)
                    predicted = last["elapsed_s"] / 3600 / FRACTION_AT_8000
                    finish = (started - START) / 3600 + predicted + EVAL_HOURS
                    log(f"{name}: step {last['step']} after {last['elapsed_s'] / 3600:.2f} h; "
                        f"predicted {predicted:.1f} h to train, done at {finish:.1f} h of the session")
                    if finish > SESSION_HOURS:
                        process.kill()
                        process.wait()
                        (run / "skipped.json").write_text(json.dumps(dict(
                            reason="predicted not to finish inside the 12 h Kaggle session",
                            predicted_train_hours=predicted, step=last["step"])))
                        report["runs"][name] = f"skipped (predicted {predicted:.1f} h)"
                        log(name, "stopped: it would not finish inside the session")
                        del running[name]
                        continue
            if process.poll() is None:
                continue
            del running[name]
            result = json.loads((run / "result.json").read_text()) if (run / "result.json").exists() else {}
            log(name, result.get("status", f"no result (exit {process.returncode})"),
                f"after {(time.time() - started) / 3600:.2f} h")
            report["runs"][name] = result.get("status", "no result")
            if result and not result["status"].startswith("failed"):
                ev = sh(["taskset", "-c", pin, py, str(code), "evaluate", data[job["system"]], str(run),
                         "--windows", str(WINDOWS)], capture_output=True, text=True, env=env)
                (logs / f"{name.replace('/', '__')}.evaluate.log").write_text(ev.stdout + ev.stderr)
                if ev.returncode == 0:
                    (run / "evaluation.json").write_text(ev.stdout)
                    log(name, "evaluated")
    report["hours"] = round(hours(), 2)
    (WORK / "summary.json").write_text(json.dumps(report, indent=1))
    log("done:", report["runs"])


main()
