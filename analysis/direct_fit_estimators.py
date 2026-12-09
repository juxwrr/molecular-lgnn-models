"""Model-free estimators of the relative masses from the momentum balance (PRE review item R5).

The paper's direct fit regresses -m_C A_C(t) on the species sums A_s(t) of finite-difference
accelerations, frame by frame. Under Langevin friction the random force enters the regressors
as well as the residual (errors in variables), which biases the fitted masses toward zero.
This script compares that fit with two model-free alternatives on the same training blocks:

  window   accelerations averaged over a window of w frames, i.e. the lag-w second difference
           (R(t+w) - 2R(t) + R(t-w)) / (w dt)^2, which averages the random kicks;
  iv       instrumental variables: the regressors A_s(t) are instrumented by A_s(t+k), the same
           sums k frames later. With k >= 3 the instruments share no random kick with the
           finite-difference accelerations at t, while the vibrational motion keeps them correlated.

Pass the synthetic trajectory directory and a path for the JSON report.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import molecular_lgnn as ml  # noqa: E402

CELLS = {"e0_h_nve": 0.0, "e3_gamma_1e-6": 1e-6, "e3_gamma_1e-5": 1e-5,
         "e3_gamma_1e-4": 1e-4, "e3_gamma_1e-3": 1e-3}
GAP = 1000
MC = 12.011
WINDOWS = (1, 2, 4, 8, 16, 32)
IV_LAGS = (3, 5, 10)


def species_sums(R, z, w, dt):
    """Lag-w second differences summed over each species; rows t = w .. n-w-1, flattened over xyz."""
    a = (R[2 * w:] - 2 * R[w:-w] + R[:-2 * w]) / (w * dt) ** 2
    groups = [np.flatnonzero(z == e) for e in sorted(set(int(x) for x in z))]
    elems = [int(z[g[0]]) for g in groups]
    return {e: a[:, g].sum(axis=1) for e, g in zip(elems, groups)}  # (frames, 3)


def fit(sums, z, m, lag=None):
    elems = sorted(sums)
    free = [e for e in elems if e != 6]
    truth = np.array([m[z == e][0] for e in free])
    if lag is None:
        A = np.stack([sums[e].reshape(-1) for e in free], 1)
        b = -MC * sums[6].reshape(-1)
        est = np.linalg.lstsq(A, b, rcond=None)[0]
    else:
        A = np.stack([sums[e][:-lag].reshape(-1) for e in free], 1)
        Z = np.stack([sums[e][lag:].reshape(-1) for e in free], 1)
        b = -MC * sums[6][:-lag].reshape(-1)
        est = np.linalg.solve(Z.T @ A, Z.T @ b)
    rel = est / truth - 1
    return {"masses_amu": [float(x) for x in est], "true_amu": [float(x) for x in truth],
            "elements": free, "max_relative_error": float(np.max(np.abs(rel)))}


def main():
    parser = argparse.ArgumentParser(description="Compare model-free mass estimators on synthetic ethanol.")
    parser.add_argument("trajectories", type=Path, help="Directory containing the E0 and E3 trajectory NPZ files")
    parser.add_argument("output", type=Path, help="Path for the JSON report")
    args = parser.parse_args()
    out = {}
    for cell, gamma in CELLS.items():
        with np.load(args.trajectories / f"{cell}.npz", allow_pickle=False) as d:
            R, z, m = d["R"], d["z"], d["m"]
            meta = json.loads(str(d["meta"]))
        dt = meta["dt_fs"]
        train = slice(*ml.bounds(len(R), GAP)[0])
        Rt = R[train]
        res = {"gamma": gamma, "window": {}, "iv": {}}
        for w in WINDOWS:
            res["window"][str(w)] = fit(species_sums(Rt, z, w, dt), z, m)
        base = species_sums(Rt, z, 1, dt)
        for k in IV_LAGS:
            res["iv"][str(k)] = fit(base, z, m, lag=k)
        out[cell] = res
        print(cell, {"frame": res["window"]["1"]["max_relative_error"],
                     **{f"w{w}": res["window"][str(w)]["max_relative_error"] for w in WINDOWS[1:]},
                     **{f"iv{k}": res["iv"][str(k)]["max_relative_error"] for k in IV_LAGS}}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
