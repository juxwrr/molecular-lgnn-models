"""MD22 Ac-Ala3-NHMe M6 seeds 0 and 2 on Oracle Cloud CPU VMs (float32, like seed 1).

Seed 1 finished on the Kaggle TPU (version 8). Seeds 0 and 2 run here with the
same code (kaggle/molecular_lgnn.py and kaggle/run_study.py, float32), one
12-OCPU E5 VM per seed when the account allows two, else both on one VM with
half the cores each.

  python oci_cloud/md22_m6.py up       # launch the VMs; records them in oci_cloud/state.json
  python oci_cloud/md22_m6.py start    # upload the code, self-test, start the runs
  python oci_cloud/md22_m6.py sync     # copy back every 10 min; terminate the VMs when done
  python oci_cloud/md22_m6.py down     # terminate the VMs now

Results land in runs/md22_oracle_m6/s<seed>/M6_s<seed>/. Reads ~/.oci/config
(never the key itself).
"""
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import oci

from provision import CLOUD_INIT, SSH_PUB, clients, load, save, ubuntu_image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEST = ROOT / "runs" / "md22_oracle_m6"
SEEDS = (0, 2)
SHAPE, OCPUS, MEMORY_GB = "VM.Standard.E5.Flex", 12, (24, 16)
NAMES = ("lgnn-m6-a", "lgnn-m6-b")
CODE = [ROOT / "kaggle" / n for n in ("molecular_lgnn.py", "run_study.py", "m1_plain_lnn.py", "m2_decoupled_lnn.py",
                                      "m3_lgnn_angles.py", "m4_gns.py")]
KEY = Path.home() / ".ssh" / "oci_lgnn"
SSH = ["ssh", "-i", str(KEY), "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=20",
       "-o", "BatchMode=yes"]
RUNNER = r"""#!/bin/bash
# Train M6 for each seed given ("seed:cores" pairs) with the Kaggle copy in float32,
# evaluate (run_study.py does both), mark DONE, then power off after 30 minutes
# so the desktop can make its final copy.
cd ~/code
for pair in "$@"; do
  seed=${pair%%:*}; cores=${pair#*:}
  ( JAX_PLATFORMS=cpu taskset -c $cores ../venv/bin/python run_study.py ~/data/md22_Ac-Ala3-NHMe.npz ~/out/s$seed \
      --family MD22 --params 50000 --steps 20000 --batch 8 --models M6 --seeds $seed \
      --platform cpu --precision float32 --workers 1 > ~/out/logs/s$seed.runner.log 2>&1
    touch ~/out/s$seed/DONE ) &
done
wait
sleep 1800
sudo poweroff
"""


def stamp():
    return time.strftime("%a %H:%M")


def ssh(ip, command, **kw):
    return subprocess.run([*SSH, f"ubuntu@{ip}", command], capture_output=True, text=True, **kw)


def launch(compute, state, tenancy, name, ad, image, user_data):
    for memory in MEMORY_GB:
        details = oci.core.models.LaunchInstanceDetails(
            compartment_id=tenancy, availability_domain=ad, display_name=name, shape=SHAPE,
            shape_config=oci.core.models.LaunchInstanceShapeConfigDetails(ocpus=OCPUS, memory_in_gbs=memory),
            source_details=oci.core.models.InstanceSourceViaImageDetails(image_id=image.id, boot_volume_size_in_gbs=50),
            create_vnic_details=oci.core.models.CreateVnicDetails(subnet_id=state["subnet"], assign_public_ip=True),
            metadata={"ssh_authorized_keys": SSH_PUB.read_text().strip(), "user_data": user_data})
        try:
            inst = compute.launch_instance(details).data
            print(f"{stamp()} {name}: launched {SHAPE} {OCPUS} OCPU {memory} GB in {ad}", flush=True)
            return inst
        except oci.exceptions.ServiceError as e:
            print(f"{stamp()} {name} in {ad} with {memory} GB: {e.code} {e.message[:120]}", flush=True)
    return None


def up():
    config, net, compute, identity = clients()
    tenancy = config["tenancy"]
    state = load()
    old = {n: v for n, v in state.get("vms", {}).items() if n not in NAMES}
    for n, v in old.items():  # drop VMs that no longer exist (the earlier MD22 VM)
        if compute.get_instance(v["id"]).data.lifecycle_state == "TERMINATED":
            state["vms"].pop(n)
    state.setdefault("vms", {})
    ads = [a.name for a in identity.list_availability_domains(tenancy).data]
    image = ubuntu_image(compute, tenancy, SHAPE)
    user_data = base64.b64encode(CLOUD_INIT.encode()).decode()
    for i, name in enumerate(NAMES):
        if name in state["vms"]:
            continue
        inst = None
        for attempt in range(4):  # the second VM may exceed the trial's limits: give up quickly
            for ad in ads[i:] + ads[:i]:
                inst = launch(compute, state, tenancy, name, ad, image, user_data)
                if inst:
                    break
            if inst or i:
                break
            time.sleep(120)
        if inst is None:
            print(f"{stamp()} {name}: not launched", flush=True)
            continue
        state["vms"][name] = {"id": inst.id, "shape": SHAPE, "ocpus": OCPUS, "ad": inst.availability_domain,
                              "image": image.display_name}
        save(state)
    for name, vm in state["vms"].items():
        inst = oci.wait_until(compute, compute.get_instance(vm["id"]), "lifecycle_state", "RUNNING",
                              max_wait_seconds=900).data
        vnic = compute.list_vnic_attachments(tenancy, instance_id=inst.id).data[0]
        vm["ip"] = net.get_vnic(vnic.vnic_id).data.public_ip
        print(f"{stamp()} {name}: RUNNING at {vm['ip']}", flush=True)
    save(state)


def plan(vms):
    """VM name -> list of "seed:cores" pairs (cores as taskset lists)."""
    names = [n for n in NAMES if n in vms]
    if len(names) >= 2:
        return {names[0]: [f"{SEEDS[0]}:0-{2 * OCPUS - 1}"], names[1]: [f"{SEEDS[1]}:0-{2 * OCPUS - 1}"]}
    half = OCPUS  # 2 vCPUs per OCPU: seed 0 on the first half, seed 2 on the second
    return {names[0]: [f"{SEEDS[0]}:0-{half - 1}", f"{SEEDS[1]}:{half}-{2 * half - 1}"]}


def start():
    vms = load()["vms"]
    for name, pairs in plan(vms).items():
        ip = vms[name]["ip"]
        while ssh(ip, "true").returncode:
            print(f"{stamp()} {name}: waiting for SSH", flush=True)
            time.sleep(20)
        while ssh(ip, "test -f READY -o -f DATA_MISMATCH").returncode:
            print(f"{stamp()} {name}: waiting for setup (pip + data)", flush=True)
            time.sleep(30)
        print(ssh(ip, "cat data_check.txt; ls -la data; nproc; free -g | head -2").stdout, flush=True)
        subprocess.run(["scp", "-i", str(KEY), "-o", "BatchMode=yes", *map(str, CODE), f"ubuntu@{ip}:code/"], check=True)
        (HERE / "_run_m6.sh").write_text(RUNNER, newline="\n")
        subprocess.run(["scp", "-i", str(KEY), "-o", "BatchMode=yes", str(HERE / "_run_m6.sh"),
                        f"ubuntu@{ip}:run_m6.sh"], check=True)
        print(ssh(ip, "cd code && JAX_PLATFORMS=cpu ../venv/bin/python molecular_lgnn.py smoke 2>&1 | tail -3").stdout,
              flush=True)
        out = ssh(ip, f"mkdir -p out/logs && chmod +x run_m6.sh && nohup ./run_m6.sh {' '.join(pairs)} "
                      f"> out/logs/run_m6.log 2>&1 < /dev/null & sleep 60; tail -n 3 out/logs/s*.runner.log")
        print(f"{stamp()} {name}: started {pairs}\n{out.stdout}", flush=True)


def pull(ip):
    done = subprocess.run([*SSH, f"ubuntu@{ip}", "cd out && tar czf - $(ls -d s* logs 2>/dev/null)"],
                          capture_output=True)
    if not done.stdout:
        return False
    DEST.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(done.stdout), mode="r:gz") as tar:
        tar.extractall(DEST, filter="data")
    return True


def summary():
    lines = []
    for seed in SEEDS:
        run = DEST / f"s{seed}" / f"M6_s{seed}"
        metrics = run / "metrics.jsonl"
        last = metrics.read_text().strip().splitlines()[-1] if metrics.exists() and metrics.stat().st_size else "{}"
        last = json.loads(last)
        status = json.loads((run / "result.json").read_text())["status"] if (run / "result.json").exists() else "running"
        lines.append(f"s{seed} {status} step {last.get('step')} ({last.get('elapsed_s', 0) / 3600:.1f} h)")
    return "; ".join(lines)


def sync():
    config, _, compute, _ = clients()
    while True:
        vms = load()["vms"]
        states = {}
        for name in [n for n in NAMES if n in vms]:
            states[name] = compute.get_instance(vms[name]["id"]).data.lifecycle_state
            if states[name] == "RUNNING":
                pull(vms[name]["ip"])
        print(stamp(), states, summary(), flush=True)
        if all((DEST / f"s{seed}" / "DONE").exists() for seed in SEEDS):
            down()
            print(stamp(), "all runs copied; VMs terminated", flush=True)
            return
        time.sleep(600)


def down():
    config, _, compute, _ = clients()
    state = load()
    for name in [n for n in NAMES if n in state.get("vms", {})]:
        compute.terminate_instance(state["vms"][name]["id"], preserve_boot_volume=False)
        print(stamp(), name, "terminating", flush=True)
        state["vms"].pop(name)
    save(state)


if __name__ == "__main__":
    {"up": up, "start": start, "sync": sync, "down": down}[sys.argv[1]]()
