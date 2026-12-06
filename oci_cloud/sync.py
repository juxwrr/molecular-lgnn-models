"""Copy the MD22 runs back from the Oracle VM, and terminate it when they are done.

  python oci_cloud/sync.py            # pull every 15 minutes until DONE, then terminate
  python oci_cloud/sync.py --once     # one pull

Results land in runs/md22_oci/ (md22/<model>_s<seed>/ and logs/). Desktop-study
runs handed to the VM (oci_cloud/desktop_jobs.py) land in their usual folders,
runs/local_study/<system>/<tag>/<model>_s<seed>/. The VM powers itself off after
its last evaluation (when desktop runs were handed to it, only after those too);
this then makes a final copy and terminates it (boot volume deleted), so nothing
keeps billing.
"""
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
DEST = HERE.parent / "runs" / "md22_oci"
STUDY = HERE.parent / "runs" / "local_study"
KEY = Path.home() / ".ssh" / "oci_lgnn"
SSH = ["ssh", "-i", str(KEY), "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=20",
       "-o", "BatchMode=yes"]


def vm():
    state = json.loads((HERE / "state.json").read_text())
    return next(iter(state["vms"].values()))


def pull(ip):
    done = subprocess.run([*SSH, f"ubuntu@{ip}", "cd out && tar czf - md22 logs $(ls -d runs 2>/dev/null)"],
                          capture_output=True)
    if not done.stdout:
        return False
    DEST.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(done.stdout), mode="r:gz") as tar:
        members = tar.getmembers()
        tar.extractall(DEST, members=[m for m in members if m.name.split("/")[0] in ("md22", "logs")],
                       filter="data")
        desktop = []
        for m in members:  # runs/<system>/<tag>/<model>_s<seed>/... -> the desktop study's run folders
            if m.name.startswith("runs/"):
                m.name = m.name[len("runs/"):]
                desktop.append(m)
        tar.extractall(STUDY, members=desktop, filter="data")
    return True


def summary():
    lines = []
    for run in sorted((DEST / "md22").glob("M*_s*")):
        metrics = run / "metrics.jsonl"
        last = metrics.read_text().strip().splitlines()[-1] if metrics.exists() and metrics.stat().st_size else "{}"
        step = json.loads(last).get("step")
        status = json.loads((run / "result.json").read_text())["status"] if (run / "result.json").exists() else "running"
        lines.append(f"{run.name} {status} step {step}")
    return "; ".join(lines)


def main():
    import oci
    config = oci.config.from_file()
    compute = oci.core.ComputeClient(config)
    while True:
        info = vm()
        state = compute.get_instance(info["id"]).data.lifecycle_state
        ok = state == "RUNNING" and pull(info["ip"])
        print(time.strftime("%a %H:%M"), state, "pulled" if ok else "no pull", summary(), flush=True)
        finished = (DEST / "md22" / "DONE").exists()
        if "--once" in sys.argv:
            return
        if finished and state in ("STOPPED", "STOPPING", "RUNNING"):
            if state == "RUNNING":
                time.sleep(120)  # let it power off after the final copy
                continue
            compute.terminate_instance(info["id"], preserve_boot_volume=False)
            print(time.strftime("%a %H:%M"), "all runs copied; VM terminated", flush=True)
            return
        time.sleep(900)


if __name__ == "__main__":
    main()
