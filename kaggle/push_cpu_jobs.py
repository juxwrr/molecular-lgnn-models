"""Hand some of the desktop study's waiting runs to Kaggle CPU sessions.

  python kaggle/push_cpu_jobs.py push <name> RUN [RUN...]   # claim the runs, push a private CPU notebook
  python kaggle/push_cpu_jobs.py watch <name> [<name>...]   # poll; when a notebook ends, fetch its runs
  python kaggle/push_cpu_jobs.py fetch <name>               # download one notebook's output now

Each notebook (kaggle/cpu_jobs_notebook.py, filled in here with the runs and the
desktop's molecular_lgnn.py) runs the exact desktop jobs. The runs are claimed in
runs/local_study/claims with device "kaggle cpu", so the desktop launchers skip
them. When a notebook ends, its output is downloaded to runs/kaggle_cpu/<name>/,
finished run folders are copied into runs/local_study, and the claims of runs it
skipped or did not finish are released so the desktop launchers take them back.
Uses the Kaggle CLI's own login (it never reads the token).
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = ROOT / "runs" / "local_study"
FETCHED = ROOT / "runs" / "kaggle_cpu"
USER = "cucumberwater"
KAGGLE = Path(sys.executable).parent / "kaggle.exe"
DEVICE = "kaggle cpu"


def kaggle(*args):
    done = subprocess.run([str(KAGGLE), *args], capture_output=True, text=True)
    return done.returncode, (done.stdout + done.stderr).strip()


def jobs_for(names):
    sys.path.insert(0, str(ROOT))
    from run_local_study import protocol
    widths = json.loads((STUDY / "protocol.json").read_text())["widths"]
    table = {f"{s}/{t}/{m}_s{seed}": (s, t, m, seed, extra) for _, s, t, m, seed, extra in protocol()}
    return [dict(run=n, system=table[n][0], tag=table[n][1], model=table[n][2], seed=table[n][3], extra=table[n][4],
                 width=widths[f"{table[n][0]}/{table[n][2]}/known_t={'--known-t' in table[n][4]}"]) for n in names]


def claim_path(run):
    return STUDY / "claims" / (run.replace("/", "__") + ".claim")


def status(name):
    code, text = kaggle("kernels", "status", f"{USER}/{name}")
    state = text.split("KernelWorkerStatus.")[-1].strip('".') if "KernelWorkerStatus" in text else "UNKNOWN"
    (FETCHED / name).mkdir(parents=True, exist_ok=True)
    (FETCHED / name / "status.json").write_text(json.dumps(dict(status=state, checked=time.time())))
    return state


def push(name, runs):
    jobs = []
    for job in jobs_for(runs):
        if (STUDY / job["run"] / "result.json").exists():
            continue
        try:  # atomic, as the desktop launchers claim
            fd = os.open(claim_path(job["run"]), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            print("already claimed, skipped:", job["run"])
            continue
        with os.fdopen(fd, "w") as f:
            json.dump(dict(device=DEVICE, host="kaggle", kernel=name, pid=None, started=time.time(), queued=True), f)
        jobs.append(job)
    if not jobs:
        sys.exit("nothing to push")
    code = (ROOT / "molecular_lgnn.py").read_bytes()
    source = (HERE / "cpu_jobs_notebook.py").read_text(encoding="utf-8")
    source = (source.replace("__JOBS__", json.dumps(jobs)).replace("__CODE_B64__", base64.b64encode(code).decode())
              .replace("__CODE_SHA256__", hashlib.sha256(code).hexdigest()))
    stage = HERE / "_upload_cpu" / name
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    (stage / "notebook.py").write_text(source, encoding="utf-8")
    (stage / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{name}", "title": name, "code_file": "notebook.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, indent=2))
    code, text = kaggle("kernels", "push", "-p", str(stage))
    print(text)
    if code or "successfully pushed" not in text:
        for job in jobs:
            claim_path(job["run"]).unlink(missing_ok=True)
        sys.exit("push failed; claims released")
    print("claimed for Kaggle notebook", name, [j["run"] for j in jobs])
    status(name)


def fetch(name):
    dest = FETCHED / name / "output"
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    code, text = kaggle("kernels", "output", f"{USER}/{name}", "-p", str(dest))
    print(text[-500:])
    jobs = json.loads(((HERE / "_upload_cpu" / name / "notebook.py").read_text(encoding="utf-8")
                       .split("JOBS = json.loads(r'''")[1].split("''')")[0]))
    for job in jobs:
        src, dst = dest / "runs" / job["run"], STUDY / job["run"]
        if (src / "result.json").exists() and not (dst / "result.json").exists():
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)
            print("copied", job["run"], json.loads((src / "result.json").read_text())["status"],
                  "evaluated" if (src / "evaluation.json").exists() else "not evaluated")
        elif not (dst / "result.json").exists():
            claim_path(job["run"]).unlink(missing_ok=True)
            shutil.rmtree(dst, ignore_errors=True)
            why = "skipped" if (src / "skipped.json").exists() else "not finished"
            print(f"released {job['run']} ({why}) back to the desktop")
    for log in (dest / "logs").glob("*.log"):
        shutil.copy2(log, STUDY / "logs" / f"kaggle_{log.name}")


def watch(names):
    pending = set(names)
    while pending:
        for name in sorted(pending):
            state = status(name)
            if state in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
                print(time.strftime("%a %H:%M"), name, state, flush=True)
                fetch(name)
                pending.discard(name)
        if pending:
            time.sleep(600)


if __name__ == "__main__":
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "push":
        push(rest[0], rest[1:])
    elif command == "fetch":
        fetch(rest[0])
    else:
        watch(rest)
