"""Where every run of the study lives, shared by collect.py, regen.py and the figure scripts.

A run id is "<system>/<condition>/<model>_s<seed>", the same ids the progress page uses.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGDATA = Path(__file__).resolve().parent / "figdata"
FIGURES = Path(__file__).resolve().parent / "figures"

SYSTEMS = ("ethanol", "aspirin", "ac-ala3")
SYSTEM_LABEL = {"ethanol": "Ethanol", "aspirin": "Aspirin", "ac-ala3": "Ac-Ala3-NHMe"}
MODELS = ("M1", "M2", "M3", "M6")
SEEDS = {"ethanol": range(5), "aspirin": range(5), "ac-ala3": range(3)}
CONDITIONS = {"main": ("M1", "M2", "M3", "M6"), "known_t": ("M1", "M3"), "noise_1e-3": ("M1", "M2", "M3")}
TRUE_MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}
ELEMENT = {1: "H", 6: "C", 7: "N", 8: "O"}

# Trajectories. Windows paths for collect.py; regen.py runs in WSL and maps C:/ to /mnt/c/.
HOME = Path(os.environ.get("USERPROFILE", "C:/Users/super"))
DATA = {"ethanol": "C:/Users/super/Downloads/md17_ethanol.npz",
        "aspirin": "C:/Users/super/Downloads/md17_aspirin_dl/md17_aspirin.npz",
        "ac-ala3": str(ROOT / "runs" / "md22_kaggle" / "output_v8" / "md22_Ac-Ala3-NHMe.npz")}


def run_ids():
    """Every planned run: (run id, system, condition, model, seed)."""
    out = []
    for system in SYSTEMS:
        for condition, models in CONDITIONS.items():
            if condition != "main" and system != "aspirin":
                continue
            for model in models:
                seeds = range(3) if condition != "main" else SEEDS[system]
                for seed in seeds:
                    out.append((f"{system}/{condition}/{model}_s{seed}", system, condition, model, seed))
    return out


def folder(system, condition, model, seed):
    if system != "ac-ala3":
        return ROOT / "runs" / "local_study" / system / condition / f"{model}_s{seed}"
    if model != "M6":
        return ROOT / "runs" / "md22_oci" / "md22" / f"{model}_s{seed}"
    if seed == 1:
        return ROOT / "runs" / "md22_kaggle" / "ala3_tpu_float32" / "M6_s1"
    return ROOT / "runs" / "md22_oracle_m6" / f"s{seed}" / f"M6_s{seed}"


def device(system, condition, model, seed):
    """Where the run trained, from the claim files and the study's records."""
    if system == "ac-ala3":
        return "Kaggle TPU" if (model == "M6" and seed == 1) else "Oracle CPU"
    claim = ROOT / "runs" / "local_study" / "claims" / f"{system}__{condition}__{model}_s{seed}.claim"
    info = json.loads(claim.read_text() or "{}") if claim.exists() else {}
    return {"cpu": "Desktop CPU", "gpu": "Desktop GPU", "oracle cpu": "Oracle CPU",
            "kaggle cpu": "Kaggle CPU"}.get(info.get("device"), str(info.get("device")))


def slug(run_id):
    return run_id.replace("/", "__")
