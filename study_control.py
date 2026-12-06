"""Pause or resume every training and evaluation process of the local study.

  python study_control.py pause     # freeze all runs (Windows CPU and WSL GPU)
  python study_control.py resume    # continue them exactly where they stopped
  python study_control.py status

Pausing suspends the processes (Windows: NtSuspendProcess; WSL: SIGSTOP), so no
progress is lost and nothing restarts. Launchers stay blocked on their paused job,
so they claim nothing new; launchers started after this change also check the
PAUSED file before claiming. Paused time counts toward each run's elapsed_s and
toward the launchers' claim deadline. GPU memory stays held while paused.
"""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
MARKER = HERE / "runs" / "local_study" / "PAUSED"
DISTRO = "LNN-GPU"
PATTERN = r"molecular_lgnn\.py (train|evaluate)|multi_seed\.py"


def windows_processes():
    """(pid, command line) of this study's Python training/evaluation processes on Windows."""
    script = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
              "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", script],
                         capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        pid, _, command = line.partition("\t")
        if ("molecular_lgnn.py\" train" in command or "molecular_lgnn.py train" in command
                or "molecular_lgnn.py\" evaluate" in command or "molecular_lgnn.py evaluate" in command
                or "multi_seed.py" in command) and pid.strip().isdigit():
            found.append((int(pid), command))
    return found


def windows_signal(pid, resume):
    ntdll, kernel32 = ctypes.windll.ntdll, ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x0800, False, pid)  # PROCESS_SUSPEND_RESUME
    if not handle:
        return False
    status = (ntdll.NtResumeProcess if resume else ntdll.NtSuspendProcess)(handle)
    kernel32.CloseHandle(handle)
    return status == 0


def wsl(command):
    try:
        done = subprocess.run(["wsl.exe", "-d", DISTRO, "--", "bash", "-c", command],
                              capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout


def wsl_processes():
    out = wsl(f"pgrep -a -f '{PATTERN}' | grep -v pgrep")
    return [line for line in out.splitlines() if line.strip()]


def act(resume, skip=()):
    """Suspend or resume; returns the Windows pids touched. Windows suspension
    nests (each suspend needs its own resume), so pausing never suspends a pid
    twice, and resuming repeats until the count is surely zero (a resume of a
    running process does nothing)."""
    verb = "Resumed" if resume else "Paused"
    touched = []
    for pid, command in windows_processes():
        if pid in skip:
            continue
        ok = all([windows_signal(pid, resume) for _ in range(8 if resume else 1)])
        touched.append(pid)
        print(f"{verb if ok else 'Could not touch'} Windows pid {pid}: {command[-90:]}")
    for line in wsl_processes():
        print(f"{verb} WSL {line[:110]}")
    wsl(f"pkill -{'CONT' if resume else 'STOP'} -f '{PATTERN}'")
    return touched


def status():
    paused = json.loads(MARKER.read_text()) if MARKER.exists() else None
    # No "$" in commands sent through wsl.exe: it can be expanded before bash sees it.
    states = wsl(f"pgrep -f '{PATTERN}' | xargs -r -n1 ps -o stat= -p").split()
    print(json.dumps({"paused": paused is not None, "since": paused and paused["since"],
                      "windows_processes": len(windows_processes()), "wsl_processes": len(states),
                      "wsl_stopped": sum(s.startswith("T") for s in states)}))


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("pause", "resume", "status"):
        sys.exit(__doc__)
    if sys.argv[1] == "status":
        return status()
    if sys.argv[1] == "pause":
        MARKER.write_text(json.dumps({"since": time.strftime("%Y-%m-%dT%H:%M:%S%z")}))
        first = act(resume=False)
        time.sleep(3)
        act(resume=False, skip=first)  # catch a job a launcher started in the same moment
    else:
        act(resume=True)
        if MARKER.exists():
            MARKER.unlink()
    status()


if __name__ == "__main__":
    main()
