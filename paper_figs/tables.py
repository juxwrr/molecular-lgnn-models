"""Table 2 (main results), Table 3 (failed runs) and Table 4 (training cost) -> figures/*.md and *.csv.

Means and SDs are over the seeds that completed. Failed runs (all plain LNNs) are reported in Table 2
from their best validation checkpoint before failure, replayed on the same test windows
(regen.py --failed -> figdata/regen_failed.jsonl), and marked with a dagger.
"""
import csv
import json

import numpy as np

from common import FIGDATA, FIGURES, MODELS, SEEDS, SYSTEM_LABEL, SYSTEMS
from data import bench, mean_sd, runs, select

NAMES = {"M1": "Plain LNN", "M2": "Decoupled LNN", "M3": "Angle-aware LGNN", "M6": "GNS"}


def fmt(m, s, digits):
    return "–" if m is None else f"{m:.{digits}f} ± {s:.{digits}f}"


def write(name, header, rows):
    FIGURES.mkdir(parents=True, exist_ok=True)
    with open(FIGURES / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    (FIGURES / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), "\n")


def main():
    rows = runs()
    main_rows = select(rows, condition="main")
    failed_eval = {}
    log = FIGDATA / "regen_failed.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            d = json.loads(line)
            failed_eval[d["run"]] = d

    # Table 2: main results
    out = []
    for system in SYSTEMS:
        for model in MODELS:
            group = select(main_rows, system=system, model=model)
            done = [r for r in group if r["status"] == "completed"]
            n = f"{len(done)}/{len(group)}"
            if not done:
                rep = [failed_eval.get(r["run"]) for r in group]
                rep = [x for x in rep if x]
                if len(rep) != len(group):
                    raise SystemExit(f"run regen.py --failed for every failed {system} {model} run first")
                get = lambda k: mean_sd([x[k] for x in rep])
                out.append([SYSTEM_LABEL[system], NAMES[model] + " †",
                            fmt(*get("rmse_K16_A_regen"), 4), fmt(*get("rmse_K100_A_regen"), 3),
                            fmt(*get("force_cosine_regen"), 3), fmt(*get("force_component_MAE_kcal_mol_A_regen"), 2), n])
                continue
            out.append([SYSTEM_LABEL[system], NAMES[model],
                        fmt(*mean_sd([r["k16_A"] for r in done]), 4), fmt(*mean_sd([r["k100_A"] for r in done]), 3),
                        fmt(*mean_sd([r["force_cos"] for r in done]), 3), fmt(*mean_sd([r["force_mae"] for r in done]), 2),
                        n])
    write("table2_main_results", ["Molecule", "Model", "K16 RMSE (Å)", "K100 RMSE (Å)", "Force cosine",
                                  "Force MAE (kcal/mol/Å)", "Completed"], out)

    # Table 3: every failed run
    failed = [r for r in rows if r["status"] == "failed"]
    out = []
    for system in SYSTEMS:
        for condition in ("main", "noise_1e-3"):
            group = select(failed, system=system, condition=condition)
            if not group:
                continue
            steps = [r["last_step"] for r in group]
            out.append([SYSTEM_LABEL[system], {"main": "Main", "noise_1e-3": "Noise 1e-3 Å"}[condition],
                        NAMES[group[0]["model"]], f"{len(group)}/{len(select(rows, system=system, condition=condition, model=group[0]['model']))}",
                        f"{min(steps):,}–{max(steps):,}", "K = " + "/".join(sorted({str(r['failed_at_K']) for r in group})),
                        f"{min(r['last_finite_loss'] for r in group):.2f}–{max(r['last_finite_loss'] for r in group):.2f}",
                        f"{min(r['best_val_A'] for r in group):.3f}–{max(r['best_val_A'] for r in group):.3f}",
                        f"{sum(r['active_hours'] for r in group):.1f}"])
    write("table3_failed_runs", ["Molecule", "Condition", "Model", "Failed", "Update reached", "Stage",
                                 "Last finite loss (ballistic = 1)", "Best validation K16 (Å)", "Compute used (h)"], out)

    # Table 4: training cost
    b = bench()
    out = []
    for system in SYSTEMS:
        for model in MODELS:
            group = select(main_rows, system=system, model=model)
            if not group:
                continue
            done = [r for r in group if r["status"] == "completed"]
            by_hw = {}
            for r in group:
                by_hw.setdefault((r["device"], r["seeds_in_process"]), []).append(r)
            parts = []
            for (hw, shared_n), rs in sorted(by_hw.items()):
                ok = [r["active_hours"] / r["seeds_in_process"] for r in rs if r["status"] == "completed"]
                if ok:
                    shared = f" per seed, {shared_n} seeds in one process" if shared_n > 1 else ""
                    parts.append(f"{hw}: {np.median(ok):.1f} h ({len(ok)}){shared}")
                else:
                    parts.append(f"{hw}: failed after {np.median([r['active_hours'] for r in rs]):.2f} h ({len(rs)})")
            bk = {x["K"]: x["step_ms"] / 1000 for x in b if x.get("system") == system and x["model"] == model}
            out.append([SYSTEM_LABEL[system], NAMES[model], f"{group[0]['parameters']:,}" if group[0]["parameters"] else "–",
                        f"{bk[1]:.3f}" if 1 in bk else "–", f"{bk[16]:.2f}" if 16 in bk else "–",
                        "; ".join(parts), f"{sum(r['active_hours'] / r['seeds_in_process'] for r in group):.1f}"])
    write("table4_training_cost", ["Molecule", "Model", "Parameters", "s/update K=1 (benchmark)",
                                   "s/update K=16 (benchmark)", "Training time per run, median (runs)",
                                   "Total compute (h)"], out)


if __name__ == "__main__":
    main()
