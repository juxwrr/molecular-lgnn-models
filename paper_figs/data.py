"""Read figdata/*.csv (written by collect.py) into plain Python structures."""
import csv
import json

import numpy as np

from common import FIGDATA, slug

NUMERIC = {"seed", "parameters", "batch", "last_step", "best_step", "failed_at_K", "seeds_in_process"}


def _value(key, text):
    if text in ("", "None"):
        return None
    if key in NUMERIC:
        return int(float(text))
    try:
        return float(text)
    except ValueError:
        return text


REPLAY_KEYS = {"k16_A": "rmse_K16_A_regen", "k100_A": "rmse_K100_A_regen",
               "force_cos": "force_cosine_regen", "force_mae": "force_component_MAE_kcal_mol_A_regen"}


def runs():
    """Every planned run. A run whose training loss diverged (every plain-LNN run that stopped early) is
    reported like any other run: its best validation checkpoint, replayed on the same test windows by
    regen.py --failed, gives its metrics, and its status reads "completed" with diverged=True."""
    with open(FIGDATA / "runs.csv", encoding="utf-8") as f:
        rows = [{k: _value(k, v) for k, v in row.items()} for row in csv.DictReader(f)]
    log = FIGDATA / "regen_failed.jsonl"
    replay = {}
    if log.exists():
        for line in log.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                replay[d["run"]] = d
    for r in rows:
        r["diverged"] = r["status"] == "failed"
        if r["diverged"] and r["run"] in replay:
            for key, src in REPLAY_KEYS.items():
                r[key] = replay[r["run"]][src]
            r["status"] = "completed"
    return rows


def select(rows, **match):
    return [r for r in rows if all(r[k] == v for k, v in match.items())]


def curves(run_ids=None):
    """run id -> dict of numpy arrays (step, K, loss, val_A, nonfinite)."""
    out = {}
    with open(FIGDATA / "curves.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if run_ids is not None and row["run"] not in run_ids:
                continue
            d = out.setdefault(row["run"], {"step": [], "K": [], "loss": [], "val_A": [], "nonfinite": []})
            d["step"].append(int(row["step"]))
            d["K"].append(int(row["K"]))
            d["loss"].append(float(row["loss"]) if row["loss"] not in ("", "None") else np.nan)
            d["val_A"].append(float(row["val_A"]) if row["val_A"] not in ("", "None") else np.nan)
            d["nonfinite"].append(row["nonfinite"] == "True")
    return {k: {n: np.asarray(v) for n, v in d.items()} for k, d in out.items()}


def rollout(run_id):
    for sub in ("rollout", "rollout_failed"):
        path = FIGDATA / sub / f"{slug(run_id)}.npz"
        if path.exists():
            return dict(np.load(path))
    return None


def bench():
    path = FIGDATA / "bench_cost.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def mean_sd(values):
    v = [x for x in values if x is not None]
    if not v:
        return None, None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.)
