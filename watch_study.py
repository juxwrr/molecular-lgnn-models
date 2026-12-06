"""Watch every part of the study and exit with a report when something needs attention.

  python watch_study.py [--every 300] [--max-hours 12]

Checks, every --every seconds:
  * all runs (desktop, Oracle VM copy, Kaggle): a run that completes (reported once its
    evaluation is in, or 30 minutes after training ends) or fails;
  * desktop: a running run whose metrics log has not changed for STALL_HOURS (1 h), and the
    CPU (Windows) and GPU (WSL) launchers still being alive while work remains;
  * Oracle VM: its state, out-of-memory kills, and runs that ended without a result;
  * Kaggle: the notebook's status (written to runs/md22_kaggle/status.json).
Refreshes runs/local_study/progress/*.json on every pass. Prints the events and
exits as soon as there are any (so whoever started it is woken), or after
--max-hours. Remembers what it already reported in runs/watch_state.json.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "local_study"
STATE = HERE / "runs" / "watch_state.json"
KAGGLE_STATUS = HERE / "runs" / "md22_kaggle" / "status.json"
KAGGLE_CLI = Path(sys.executable).parent / "kaggle.exe"
KERNEL = "cucumberwater/lgnn-coupling-md22"
SSH = ["ssh", "-i", str(Path.home() / ".ssh" / "oci_lgnn"), "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
STALL_HOURS = 1  # desktop logs reach disk every few minutes even at K=16 (8 KB buffer, flushed every 1000 steps)


def sh(command, timeout=120):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def kaggle_status():
    line = sh([str(KAGGLE_CLI), "kernels", "status", KERNEL]).strip().splitlines()
    status = line[-1].split("KernelWorkerStatus.")[-1].strip('".') if line and "KernelWorkerStatus" in line[-1] else "UNKNOWN"
    old = json.loads(KAGGLE_STATUS.read_text()) if KAGGLE_STATUS.exists() else {}
    KAGGLE_STATUS.parent.mkdir(parents=True, exist_ok=True)
    KAGGLE_STATUS.write_text(json.dumps({**old, "status": status, "checked": time.strftime("%Y-%m-%dT%H:%M:%S%z")}))
    return status


def oracle():
    """(VM state, list of problems seen on the VM)."""
    state_file = HERE / "oci_cloud" / "state.json"
    if not state_file.exists():
        return None, []
    vms = json.loads(state_file.read_text()).get("vms", {})
    if not vms:
        return "TERMINATED", []
    vm = next(iter(vms.values()))
    try:
        import oci
        config = oci.config.from_file()
        lifecycle = oci.core.ComputeClient(config).get_instance(vm["id"]).data.lifecycle_state
    except Exception as error:  # network hiccup: report as unknown, not as an event
        return f"UNKNOWN ({type(error).__name__})", []
    problems = []
    if lifecycle == "RUNNING":
        out = sh([*SSH, f"ubuntu@{vm['ip']}", "sudo dmesg | grep -ci 'killed process'; cat out/logs/*runner.log | grep -c 'no result'"])
        counts = [int(x) for x in out.split() if x.isdigit()]
        if counts and counts[0]:
            problems.append(f"{counts[0]} out-of-memory kill(s) on the Oracle VM")
        if len(counts) > 1 and counts[1]:
            problems.append(f"{counts[1]} Oracle run(s) ended without a result (see out/logs/*runner.log)")
    return lifecycle, problems


def launchers():
    cpu = "run_local_study.py" in sh(["powershell.exe", "-NoProfile", "-Command",
                                      "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\").CommandLine"])
    gpu = bool(sh(["wsl.exe", "-d", "LNN-GPU", "--", "pgrep", "-f", "run_local_study.py runs/local_study --device gpu"]).strip())
    return cpu, gpu


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--every", type=int, default=300)
    cli.add_argument("--max-hours", type=float, default=12)
    args = cli.parse_args()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    seen = state.setdefault("statuses", {})
    reported = set(state.setdefault("reported", []))
    notes = state.setdefault("notes", [])  # expected outcomes, printed with the next real event
    deadline = time.time() + args.max_hours * 3600
    while time.time() < deadline:
        events = []
        kaggle = kaggle_status()
        if kaggle != "UNKNOWN":  # a failed status call is not news
            if kaggle != state.get("kaggle") and "kaggle" in state:
                events.append(f"Kaggle notebook: {state.get('kaggle')} -> {kaggle}")
            state["kaggle"] = kaggle
        vm_state, problems = oracle()
        if vm_state and not str(vm_state).startswith("UNKNOWN"):
            if vm_state != state.get("oracle") and "oracle" in state:
                events.append(f"Oracle VM: {state.get('oracle')} -> {vm_state}")
            state["oracle"] = vm_state
        events += [p for p in problems if p not in reported]
        reported.update(problems)
        subprocess.run([sys.executable, str(HERE / "study_progress.py"), str(OUT)], capture_output=True, cwd=HERE)
        rows = json.loads((OUT / "progress" / "runs.json").read_text(encoding="utf-8"))["rows"]
        now = time.time()
        awaiting = state.setdefault("awaiting_eval", {})
        for r in rows:
            if r["status"] == "completed" and r["test_k16_A"] is None:
                # Evaluation runs right after training; report once its metrics are in (or after 30 min).
                if now - awaiting.setdefault(r["run"], now) < 1800:
                    continue
            awaiting.pop(r["run"], None)
            old = seen.get(r["run"])
            if r["status"] in ("completed", "failed") and old not in ("completed", "failed", None):
                extra = f", test K16 {r['test_k16_A']} A, force cos {r['force_cos']}" if r["status"] == "completed" else ""
                line = f"{r['run']} ({r['device']}): {r['status']}{extra}"
                if r["model"] == "M1" and r["status"] == "failed":
                    notes.append(line + " (M1 diverging; only the known_t M1 runs, with the kinetic term fixed, have trained stably)")  # reported with the next event
                else:
                    events.append(line)
            seen[r["run"]] = r["status"]
        for r in rows:
            if r["status"] != "running" or r["device"] not in ("cpu", "gpu") or (OUT / "PAUSED").exists():
                continue  # (a paused study's logs stop on purpose: study_control.py pause)
            metrics = OUT / r["run"] / "metrics.jsonl"
            key = f"stall:{r['run']}"
            if metrics.exists() and now - metrics.stat().st_mtime > STALL_HOURS * 3600 and key not in reported:
                events.append(f"{r['run']} ({r['device']}): no log update for {STALL_HOURS}+ hours")
                reported.add(key)
        waiting = any(r["status"] == "queued" and r["device"] in (None, "cpu", "gpu") for r in rows)
        cpu, gpu = launchers()
        for name, alive in (("CPU", cpu), ("GPU", gpu)):
            key = f"launcher:{name}"
            if not alive and waiting and key not in reported:
                events.append(f"Desktop {name} launcher is not running while desktop runs are still waiting")
                reported.add(key)
            if alive:
                reported.discard(key)
        state["reported"] = sorted(reported)
        STATE.write_text(json.dumps(state, indent=1))
        if events:
            print(time.strftime("%a %H:%M"), "events:")
            for e in events + notes:
                print(" -", e)
            state["notes"] = []
            STATE.write_text(json.dumps(state, indent=1))
            counts = {s: sum(r["status"] == s for r in rows) for s in ("completed", "failed", "running", "queued")}
            print(" totals:", counts, "| Kaggle", kaggle, "| Oracle", vm_state)
            return
        time.sleep(args.every)
    print("No events within", args.max_hours, "hours")


if __name__ == "__main__":
    main()
