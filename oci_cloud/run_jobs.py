"""Run desktop-study jobs on the Oracle MD22 VM as its own runs wind down.

Started by oci_cloud/desktop_jobs.py. Reads ~/jobs.json (rereads it, so jobs can
be added while it runs) and trains each job exactly as run_local_study.py does on
the desktop, then evaluates it on 500 held-out windows. Run folders go to
~/out/runs/<system>/<tag>/<model>_s<seed>, the desktop's layout.

It shares the VM with run_md22.py: a job starts only once every MD22 run has
started (--after), and only in a slot of CORES cores that no molecular_lgnn
process has been pinned to for a minute, so the two never share cores. With
--poweroff it writes ~/out/DONE when its jobs are finished, waits for MD22's
DONE (--also-wait) and five more minutes so oci_cloud/sync.py copies the
results, then re-enables poweroff (desktop_jobs.py masks it so run_md22.py
cannot stop the VM early) and shuts the VM down.

  nohup venv/bin/python code/run_jobs.py --poweroff --after out/md22/M1_s0 out/md22/M1_s1 out/md22/M1_s2 \
      --also-wait out/md22/DONE > out/logs/jobs_runner.log 2>&1 &
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HOME = Path.home()
CODE, DATA, OUT, LOGS = HOME / "code", HOME / "data", HOME / "out" / "runs", HOME / "out" / "logs"
JOBS = HOME / "jobs.json"
STEPS, BATCH, WINDOWS = 20000, 16, 500  # run_local_study.py's STEPS, BATCH, WINDOWS
CORES = 4
CALM_PASSES = 3  # a slot must look free this many passes (20 s apart) in a row


def stamp():
    return time.strftime("%a %H:%M")


def pinned_cores():
    """Cores used by any molecular_lgnn process on the VM (all are started under taskset)."""
    busy = set()
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if b"molecular_lgnn.py" in Path(f"/proc/{pid}/cmdline").read_bytes():
                busy |= os.sched_getaffinity(int(pid))
        except (OSError, ProcessLookupError):
            continue
    return busy


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--poweroff", action="store_true")
    cli.add_argument("--after", nargs="*", default=[], help="paths (under ~) that must exist before any job starts")
    cli.add_argument("--also-wait", help="file (under ~) that must exist before the VM is powered off")
    args = cli.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    cores = sorted(os.sched_getaffinity(0))
    slots = [set(cores[i:i + CORES]) for i in range(0, len(cores) - CORES + 1, CORES)]
    print(f"{stamp()} {len(cores)} cores, {len(slots)} slots of {CORES}; waiting for {args.after}", flush=True)
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    py = sys.executable
    started_runs, running, calm = set(), {}, [0] * len(slots)

    def data(job):
        return str(DATA / f"md17_{job['system']}.npz")

    def pin(slot):
        return ",".join(map(str, sorted(slots[slot])))

    def finish(slot, job, started):
        run = OUT / job["run"]
        name = job["run"].replace("/", "__")
        result = json.loads((run / "result.json").read_text()) if (run / "result.json").exists() else {}
        print(f"{stamp()} {job['run']}: {result.get('status', 'no result')} after {(time.time() - started) / 3600:.2f} h",
              flush=True)
        if result and not result["status"].startswith("failed"):
            ev = subprocess.run(["taskset", "-c", pin(slot), py, str(CODE / "molecular_lgnn.py"), "evaluate",
                                 data(job), str(run), "--windows", str(WINDOWS)],
                                capture_output=True, text=True, env=env, cwd=CODE)
            (LOGS / f"{name}.evaluate.log").write_text(ev.stdout + ev.stderr)
            if ev.returncode == 0:
                (run / "evaluation.json").write_text(ev.stdout)
                print(f"{stamp()} {job['run']}: evaluated", flush=True)

    while True:
        jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
        queue = [j for j in jobs if j["run"] not in started_runs and not (OUT / j["run"] / "result.json").exists()]
        if not queue and not running:
            break
        if all((HOME / p).exists() for p in args.after):
            busy = pinned_cores()
            for slot in range(len(slots)):
                calm[slot] = calm[slot] + 1 if not slots[slot] & busy and slot not in running else 0
            for slot in range(len(slots)):
                if not queue or calm[slot] < CALM_PASSES:
                    continue
                job = queue.pop(0)
                started_runs.add(job["run"])
                run = OUT / job["run"]
                subprocess.run(["rm", "-rf", str(run)])  # an unfinished run restarts from scratch
                run.parent.mkdir(parents=True, exist_ok=True)
                command = ["taskset", "-c", pin(slot), py, str(CODE / "molecular_lgnn.py"), "train", data(job),
                           str(run), "--seed", str(job["seed"]), "--model", job["model"], "--family", "MD17",
                           "--width", str(job["width"]), "--batch", str(BATCH), "--steps", str(STEPS), *job["extra"]]
                log = open(LOGS / f"{job['run'].replace('/', '__')}.train.log", "w")
                running[slot] = (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=CODE),
                                 job, time.time())
                calm[slot] = 0
                print(f"{stamp()} {job['run']} started on cores {pin(slot)}", flush=True)
        for slot, (process, job, started) in list(running.items()):
            if process.poll() is not None:
                del running[slot]
                finish(slot, job, started)
        time.sleep(20)
    (HOME / "out" / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    print(f"{stamp()} all jobs finished", flush=True)
    if args.poweroff:
        while args.also_wait and not (HOME / args.also_wait).exists():
            time.sleep(60)
        time.sleep(300)  # oci_cloud/sync.py pulls every 2 minutes once MD22 is done
        subprocess.run(["sudo", "systemctl", "unmask", "poweroff.target"])
        print(f"{stamp()} powering off", flush=True)
        subprocess.run(["sudo", "poweroff"])


if __name__ == "__main__":
    main()
