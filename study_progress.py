"""Snapshot the study's progress for the progress pages.

  python study_progress.py runs/local_study

Writes <out>/progress/runs.json (one row per planned run) and
<out>/progress/curves.json (loss curves, thinned to about 100 points per run).
Covers the desktop runs (ethanol, aspirin; a few handed to the Oracle VM by
oci_cloud/desktop_jobs.py, device "oracle cpu", or to Kaggle CPU notebooks by
kaggle/push_cpu_jobs.py, device "kaggle cpu"), the MD22 Ac-Ala3-NHMe M1-M3 runs on
the Oracle Cloud VM (copied back to runs/md22_oci by oci_cloud/sync.py), and the
MD22 M6 runs: seed 1 on the Kaggle TPU (status in runs/md22_kaggle/status.json,
results once the notebook's output is downloaded there), seeds 0 and 2 on an Oracle
VM (copied back to runs/md22_oracle_m6 by oci_cloud/md22_m6.py sync). Reads only
files; safe while training.
"""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import time

from run_local_study import STEPS, TRUE_MASS, protocol

HERE = Path(__file__).resolve().parent
MD22_OCI = HERE / "runs" / "md22_oci" / "md22"
MD22_KAGGLE = HERE / "runs" / "md22_kaggle"
MD22_ORACLE_M6 = HERE / "runs" / "md22_oracle_m6"  # M6 seeds 0 and 2 (oci_cloud/md22_m6.py)
MD22_M6_ORACLE_SEEDS = (0, 2)
KAGGLE_CPU = HERE / "runs" / "kaggle_cpu"  # status of the Kaggle CPU notebooks running desktop runs
MD22_SEEDS = (0, 1, 2)


def tail_record(path):
    """Last complete JSON line of a metrics file, without reading it all."""
    with path.open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 4096))
        lines = f.read().decode("utf-8", "replace").splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {}


def finite(x, digits=4):
    """Rounded to what the page prints, so its figures match the data exactly."""
    return round(x, digits) if isinstance(x, (int, float)) and math.isfinite(x) else None


def curve(path, name, points=100):
    rows = []
    with path.open(encoding="utf-8") as f:
        records = []
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    every = max(1, len(records) // points)
    for i, r in enumerate(records):
        if (i % every == 0 or i == len(records) - 1) and finite(r.get("loss_normalized")):
            rows.append(dict(run=name, step=r["step"], horizon=r["K"], loss=round(r["loss_normalized"], 4)))
    return rows


def blank(name, order, phase, system, condition, model, seed, status="queued", device=None):
    return dict(run=name, order=order, phase=phase, system=system, condition=condition, model=model, seed=seed,
                status=status, device=device, step=None, steps=STEPS, horizon=None, loss=None, hours=None,
                best_val_A=None, test_k16_A=None, force_cos=None, energy_r2=None, mass_h=None, mass_o=None,
                c1=None, c2=None, c3=None)


def fill(row, folder, curves, running_if_logging=False):
    """Progress and held-out metrics from a run folder (metrics.jsonl, result.json, evaluation.json)."""
    metrics = folder / "metrics.jsonl"
    if metrics.exists() and metrics.stat().st_size:
        # Training flushes this log every 1000 steps, so the step can lag by up to 1000.
        last = tail_record(metrics)
        row.update(step=last.get("step"), horizon=last.get("K"), loss=finite(last.get("loss_normalized")))
        if running_if_logging:
            row.update(status="running", hours=round(last.get("elapsed_s", 0) / 3600, 2))
        curves += curve(metrics, row["run"])
    if (folder / "result.json").exists():
        result = json.loads((folder / "result.json").read_text())
        failed = result["status"].startswith("failed")
        last = tail_record(metrics) if metrics.exists() else {}
        row.update(status="failed" if failed else "completed", best_val_A=finite(result.get("best_validation_rmse_A")),
                   hours=round(last.get("elapsed_s", 0) / 3600, 2) if last else None)
        ev = json.loads((folder / "evaluation.json").read_text()) if (folder / "evaluation.json").exists() else {}
        if ev and not failed:
            masses = ev.get("mass_amu") or {}
            row.update(test_k16_A=finite(ev.get("rmse_K16_A")), force_cos=finite(ev.get("force_cosine"), 3),
                       energy_r2=finite(ev.get("static_potential_offset_R2"), 3),
                       mass_h=finite(masses.get("1"), 2), mass_o=finite(masses.get("8"), 2))
            if finite(ev.get("force_cosine"), 9) is not None:
                row["c1"] = ev["force_cosine"] >= .9
            if masses:
                row["c2"] = all(abs(v / TRUE_MASS[int(k)] - 1) <= .1 for k, v in masses.items())
            if finite(ev.get("static_potential_offset_R2"), 9) is not None:
                row["c3"] = ev["static_potential_offset_R2"] >= .9


def md22_rows(start, curves):
    """MD22 Ac-Ala3-NHMe: M1-M3 on the Oracle VM (float64), M6 on the Kaggle TPU (float32)."""
    rows = []
    order = start
    kaggle = json.loads((MD22_KAGGLE / "status.json").read_text()) if (MD22_KAGGLE / "status.json").exists() else {}
    kaggle_state = str(kaggle.get("status", "")).upper()
    for model in ("M1", "M2", "M3", "M6"):
        for seed in MD22_SEEDS:
            order += 1
            name = f"ac-ala3/main/{model}_s{seed}"
            if model == "M6" and seed in MD22_M6_ORACLE_SEEDS:
                # Killed on the Kaggle TPU in version 8; rerun on an Oracle VM in float32
                # (oci_cloud/md22_m6.py, copied back to runs/md22_oracle_m6).
                row = blank(name, order, 1, "ac-ala3", "main", model, seed, device="oracle cpu")
                fill(row, MD22_ORACLE_M6 / f"s{seed}" / f"{model}_s{seed}", curves, running_if_logging=True)
            elif model == "M6":
                row = blank(name, order, 1, "ac-ala3", "main", model, seed, device="kaggle tpu")
                if "RUNNING" in kaggle_state:
                    row["status"] = "running"
                fill(row, MD22_KAGGLE / "ala3_tpu_float32" / f"{model}_s{seed}", curves)
            else:
                row = blank(name, order, 1, "ac-ala3", "main", model, seed, device="oracle cpu")
                fill(row, MD22_OCI / f"{model}_s{seed}", curves, running_if_logging=True)
            rows.append(row)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", nargs="?", default="runs/local_study")
    out = Path(cli.parse_args().out)
    now = time.time()
    runs, curves = [], []
    for order, (phase, system, tag, model, seed, _) in enumerate(protocol()):
        folder = out / system / tag / f"{model}_s{seed}"
        name = f"{system}/{tag}/{model}_s{seed}"
        claim = out / "claims" / f"{system}__{tag}__{model}_s{seed}.claim"
        info = json.loads(claim.read_text() or "{}") if claim.exists() else {}
        row = blank(name, order + 1, phase, system, tag, model, seed, device=info.get("device"))
        if info.get("queued"):  # handed to the Oracle VM (oci_cloud/desktop_jobs.py) or a Kaggle CPU notebook
            fill(row, folder, curves, running_if_logging=True)  # (kaggle/push_cpu_jobs.py); waits there for a slot
            status = KAGGLE_CPU / str(info.get("kernel")) / "status.json"
            if row["status"] == "queued" and status.exists() and json.loads(status.read_text())["status"] == "RUNNING":
                row.update(status="running", hours=round((now - info["started"]) / 3600, 2))
            runs.append(row)
            continue
        if info:
            row["status"] = "running"
            row["hours"] = round((now - info["started"]) / 3600, 2)
        fill(row, folder, curves)
        runs.append(row)
    runs += md22_rows(len(runs), curves)
    target = out / "progress"
    target.mkdir(exist_ok=True)
    stamp = datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds")
    meta = [{"label": "Snapshot", "value": stamp},
            {"label": "Input", "value": f"{out.as_posix()} run folders and claims; runs/md22_oci (Oracle VM copy); "
                                        "runs/md22_kaggle (Kaggle status and output)"},
            {"label": "study_progress.py", "value": Path(__file__).read_text(encoding="utf-8"), "type": "code", "lang": "python"}]
    for name, rows in (("runs.json", runs), ("curves.json", curves)):
        (target / name).write_text(json.dumps(dict(rows=rows, meta=meta)), encoding="utf-8")
    counts = {s: sum(r["status"] == s for r in runs) for s in ("completed", "failed", "running", "queued")}
    print(stamp, counts, f"{len(curves)} curve points")


if __name__ == "__main__":
    main()
