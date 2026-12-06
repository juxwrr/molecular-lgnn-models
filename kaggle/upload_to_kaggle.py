"""Upload this folder to Kaggle as a private dataset and start the notebook.

Needs the Kaggle CLI (pip install kaggle six) and your API token where the CLI
looks for it: ~/.kaggle/access_token (new-style token) or ~/.kaggle/kaggle.json.
This script never reads the key; it reads only the username from kaggle.json, or
takes --user.

  python upload_to_kaggle.py --user <name>                      # TPU v5e-8 session
  python upload_to_kaggle.py --user <name> --accelerator NvidiaTeslaT4
  python upload_to_kaggle.py --user <name> --status
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
DATASET, KERNEL = "lgnn-coupling-code", "lgnn-coupling-md22"
CODE_FILES = ("molecular_lgnn.py", "run_study.py", "benchmark.py", "m1_plain_lnn.py", "m2_decoupled_lnn.py",
              "m3_lgnn_angles.py", "m4_gns.py", "README.md")


def username(given):
    if given or os.environ.get("KAGGLE_USERNAME"):
        return given or os.environ["KAGGLE_USERNAME"]
    path = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if not path.exists():
        sys.exit("Pass --user <your Kaggle username> (an access_token file has no username in it).")
    return json.loads(path.read_text())["username"]


def kaggle_cli():
    """The CLI installed beside this Python (e.g. in a venv), else the one on PATH."""
    for name in ("kaggle.exe", "kaggle"):
        candidate = Path(sys.executable).parent / name
        if candidate.exists():
            return str(candidate)
    found = shutil.which("kaggle")
    if not found:
        sys.exit("Kaggle CLI not found: pip install kaggle six")
    return found


def kaggle(*args, check=True):
    print("$ kaggle", " ".join(args), flush=True)
    done = subprocess.run([kaggle_cli(), *args], capture_output=True, text=True)
    print(done.stdout.strip(), done.stderr.strip(), flush=True)
    if check and done.returncode:
        sys.exit(f"kaggle {args[0]} {args[1]} failed")
    return done


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--user", help="Kaggle username (needed with an access_token file)")
    cli.add_argument("--accelerator", default="TpuV5E8",
                     help="Kaggle accelerator, e.g. TpuV5E8, NvidiaTeslaT4, or none for CPU only")
    cli.add_argument("--status", action="store_true", help="Only show the notebook's run status")
    args = cli.parse_args()
    user = username(args.user)
    tpu = args.accelerator.lower().startswith("tpu")
    gpu = args.accelerator.lower().startswith("nvidia")
    if args.status:
        kaggle("kernels", "status", f"{user}/{KERNEL}")
        return
    stage = HERE / "_upload"
    shutil.rmtree(stage, ignore_errors=True)
    code, kernel = stage / "code", stage / "kernel"
    code.mkdir(parents=True)
    kernel.mkdir()
    for name in CODE_FILES:
        shutil.copy2(HERE / name, code / name)
    (code / "dataset-metadata.json").write_text(json.dumps({
        "title": "LGNN coupling code", "id": f"{user}/{DATASET}",
        "licenses": [{"name": "unknown"}]}, indent=2))
    exists = kaggle("datasets", "status", f"{user}/{DATASET}", check=False).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(code), "-m", "Update code")
    else:
        kaggle("datasets", "create", "-p", str(code))  # private unless --public is given
    for _ in range(60):
        status = kaggle("datasets", "status", f"{user}/{DATASET}", check=False).stdout.strip().lower()
        if "ready" in status:
            break
        time.sleep(10)
    else:
        sys.exit("The dataset did not become ready within 10 minutes; rerun later.")
    shutil.copy2(HERE / "kaggle_notebook.py", kernel / "kaggle_notebook.py")
    meta = {"id": f"{user}/{KERNEL}", "title": "LGNN coupling MD22", "code_file": "kaggle_notebook.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": gpu, "enable_tpu": tpu,
            "enable_internet": True, "dataset_sources": [f"{user}/{DATASET}"],
            # Use the current environment for the chosen hardware, not the image an
            # earlier version pinned (a CPU image pinned on a TPU run can stall it).
            "docker_image_pinning_type": "latest",
            "competition_sources": [], "kernel_sources": []}
    (kernel / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    push = ["kernels", "push", "-p", str(kernel)]
    if tpu or gpu:
        push += ["--accelerator", args.accelerator]
    kaggle(*push)  # pushing starts a run of the notebook
    print(f"Notebook: https://www.kaggle.com/code/{user}/{KERNEL}")


if __name__ == "__main__":
    main()
