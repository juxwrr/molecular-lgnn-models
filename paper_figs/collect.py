"""evaluation.json, result.json and metrics.jsonl of every run -> figdata/*.csv.

  python paper_figs/collect.py

runs.csv    one row per planned run (failed runs included): status, device, steps reached,
            held-out metrics, learned masses, training time.
curves.csv  per-update loss and the validation RMSE every 1,000 updates, every run.
Reads only; never touches weights.
"""
import csv
import json
import math
import statistics

from common import FIGDATA, TRUE_MASS, device, folder, run_ids

PAUSE_S = 1800  # a longer gap between consecutive updates is a pause; TPU compiles (~15 min) stay in
SHARED = {"ethanol/main/M6": (2, 3, 4), "aspirin/main/M6": (3, 4)}  # seeds trained together (multi_seed.py)


def records(path):
    out = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def finite(x):
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


def timing(rows):
    """Active training hours (pauses and restarts removed) and median seconds per update at each K."""
    active, per_k = 0., {}
    for a, b in zip(rows, rows[1:]):
        gap = b.get("elapsed_s", 0) - a.get("elapsed_s", 0)
        steps = b["step"] - a["step"]
        if steps <= 0 or gap <= 0 or gap > PAUSE_S * steps:
            continue  # a restart (clock reset) or a pause
        active += gap
        if steps == 1:
            per_k.setdefault(b["K"], []).append(gap)
    return active / 3600, {k: statistics.median(v) for k, v in per_k.items()}


def main():
    FIGDATA.mkdir(parents=True, exist_ok=True)
    runs, curves = [], []
    for run_id, system, condition, model, seed in run_ids():
        path = folder(system, condition, model, seed)
        metrics = records(path / "metrics.jsonl")
        result = json.loads((path / "result.json").read_text()) if (path / "result.json").exists() else {}
        ev = json.loads((path / "evaluation.json").read_text()) if (path / "evaluation.json").exists() else {}
        config = json.loads((path / "config.json").read_text()) if (path / "config.json").exists() else {}
        status = result.get("status", "missing")
        hours, per_k = timing(metrics)
        last_finite = next((r for r in reversed(metrics) if not r.get("nonfinite")), {})
        masses = ev.get("mass_amu") or {}
        row = dict(run=run_id, system=system, condition=condition, model=model, seed=seed,
                   status="failed" if status.startswith("failed") else status, status_detail=status,
                   device=device(system, condition, model, seed),
                   precision=config.get("args", {}).get("precision", "float64"),
                   parameters=config.get("parameters"), batch=config.get("batch"),
                   last_step=result.get("last_step"), best_step=result.get("best_step"),
                   best_val_A=finite(result.get("best_validation_rmse_A")),
                   failed_at_K=metrics[-1]["K"] if metrics and status.startswith("failed") else None,
                   last_finite_loss=finite(last_finite.get("loss_normalized")),
                   last_hessian_condition=finite(next((r.get("hessian_condition") for r in reversed(metrics)
                                                       if finite(r.get("hessian_condition"))), None)),
                   seeds_in_process=len(SHARED.get(run_id.rsplit("_s", 1)[0], ())) if seed in
                   SHARED.get(run_id.rsplit("_s", 1)[0], ()) else 1,
                   wall_hours=round(metrics[-1].get("elapsed_s", 0) / 3600, 3) if metrics else None,
                   active_hours=round(hours, 3),
                   **{f"s_per_update_K{k}": round(per_k[k], 4) if k in per_k else None for k in (1, 2, 4, 8, 16)},
                   k16_A=finite(ev.get("rmse_K16_A")), k100_A=finite(ev.get("rmse_K100_A")),
                   force_cos=finite(ev.get("force_cosine")), force_mae=finite(ev.get("force_component_MAE_kcal_mol_A")),
                   energy_r2=finite(ev.get("static_potential_offset_R2")),
                   total_energy_r2=finite(ev.get("total_energy_offset_R2")),
                   **{f"mass_{el}": finite(masses.get(str(z))) for z, el in ((1, "H"), (7, "N"), (8, "O"))},
                   **{f"mass_ratio_{el}": (finite(masses.get(str(z))) / TRUE_MASS[z]
                                           if finite(masses.get(str(z))) else None)
                      for z, el in ((1, "H"), (7, "N"), (8, "O"))})
        runs.append(row)
        for r in metrics:
            curves.append(dict(run=run_id, step=r["step"], K=r["K"], loss=finite(r.get("loss_normalized")),
                               val_A=finite(r.get("validation_K16_rmse_A")), nonfinite=bool(r.get("nonfinite")),
                               hessian_condition=finite(r.get("hessian_condition"))))
    for name, rows in (("runs.csv", runs), ("curves.csv", curves)):
        with (FIGDATA / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    counts = {}
    for r in runs:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"{len(runs)} runs {counts}; {len(curves)} curve rows -> {FIGDATA}")


if __name__ == "__main__":
    main()
