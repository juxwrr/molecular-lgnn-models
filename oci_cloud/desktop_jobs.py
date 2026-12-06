"""Hand some of the desktop study's waiting runs to the Oracle MD22 VM.

The trial account cannot launch a second VM (every shape, Ampere included, is
refused with "resource creation limit reached"), but lgnn-md22's slots go idle
as its own runs finish. This claims desktop runs for it and queues them for
oci_cloud/run_jobs.py there, which starts each in a free slot. Each run is the
exact desktop job (molecular_lgnn.py train ... --family MD17 --width W --batch 16
--steps 20000 plus the job's extra arguments, then evaluate --windows 500) and
fills the same run folder; oci_cloud/sync.py copies the folders back into
runs/local_study. Claims carry device "oracle cpu", so the desktop launchers skip
these runs and never release them (their startup cleanup only releases their own
device's claims).

  python oci_cloud/desktop_jobs.py add aspirin/main/M2_s3 aspirin/noise_1e-3/M2_s0 ...
  python oci_cloud/desktop_jobs.py release RUN ...   # give unstarted runs back to the desktop
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = ROOT / "runs" / "local_study"
KEY = Path.home() / ".ssh" / "oci_lgnn"
SSH = ["ssh", "-i", str(KEY), "-o", "ConnectTimeout=20", "-o", "BatchMode=yes"]
SCP = ["scp", "-i", str(KEY), "-o", "BatchMode=yes"]
DEVICE, HOST = "oracle cpu", "lgnn-md22"
START = ("cd ~ && mkdir -p out/logs && sudo systemctl mask poweroff.target >/dev/null 2>&1; "
         "pgrep -f '^venv/bin/python code/run_jobs' >/dev/null || nohup venv/bin/python code/run_jobs.py --poweroff "
         "--after out/md22/M1_s0 out/md22/M1_s1 out/md22/M1_s2 --also-wait out/md22/DONE "
         "> out/logs/jobs_runner.log 2>&1 < /dev/null & sleep 3; systemctl is-enabled poweroff.target; "
         "tail -3 out/logs/jobs_runner.log")


def vm_ip():
    return next(iter(json.loads((HERE / "state.json").read_text())["vms"].values()))["ip"]


def jobs_for(names):
    """Desktop job definitions (system, tag, model, seed, extra, width) for run names."""
    sys.path.insert(0, str(ROOT))
    from run_local_study import protocol
    widths = json.loads((STUDY / "protocol.json").read_text())["widths"]
    table = {f"{s}/{t}/{m}_s{seed}": (s, t, m, seed, extra) for _, s, t, m, seed, extra in protocol()}
    return [dict(run=n, system=table[n][0], tag=table[n][1], model=table[n][2], seed=table[n][3], extra=table[n][4],
                 width=widths[f"{table[n][0]}/{table[n][2]}/known_t={'--known-t' in table[n][4]}"]) for n in names]


def claim_path(run):
    return STUDY / "claims" / (run.replace("/", "__") + ".claim")


def add(names):
    ip = vm_ip()
    jobs = []
    for job in jobs_for(names):
        if (STUDY / job["run"] / "result.json").exists():
            continue
        try:  # atomic, as the desktop launchers claim
            fd = os.open(claim_path(job["run"]), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            print("already claimed, skipped:", job["run"])
            continue
        with os.fdopen(fd, "w") as f:
            json.dump(dict(device=DEVICE, host=HOST, pid=None, started=time.time(), queued=True), f)
        jobs.append(job)
    current = subprocess.run([*SSH, f"ubuntu@{ip}", "cat jobs.json 2>/dev/null"], capture_output=True, text=True).stdout
    merged = (json.loads(current) if current.strip() else []) + jobs
    merged.sort(key=lambda j: ("M6", "M3", "M2", "M1").index(j["model"]))  # longest first; the runner skips started runs
    local = HERE / "jobs_md22_vm.json"
    local.write_text(json.dumps(merged, indent=1))
    subprocess.run([*SCP, str(HERE / "run_jobs.py"), f"ubuntu@{ip}:code/run_jobs.py"], check=True)
    subprocess.run([*SCP, str(local), f"ubuntu@{ip}:jobs.json.new"], check=True)
    subprocess.run([*SSH, f"ubuntu@{ip}", "mv jobs.json.new jobs.json && " + START], check=True)
    print("claimed for the Oracle VM:", [j["run"] for j in jobs])


def release(names):
    """Drop the claim and the queued job, for runs the VM has not started."""
    ip = vm_ip()
    local = HERE / "jobs_md22_vm.json"
    merged = [j for j in json.loads(local.read_text()) if j["run"] not in names]
    local.write_text(json.dumps(merged, indent=1))
    subprocess.run([*SCP, str(local), f"ubuntu@{ip}:jobs.json.new"], check=True)
    subprocess.run([*SSH, f"ubuntu@{ip}", "mv jobs.json.new jobs.json"], check=True)
    for name in names:
        if not (STUDY / name / "metrics.jsonl").exists():
            claim_path(name).unlink(missing_ok=True)
            print("released:", name)
        else:
            print("already started on the VM, kept:", name)


if __name__ == "__main__":
    {"add": add, "release": release}[sys.argv[1]](sys.argv[2:])
