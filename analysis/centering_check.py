"""Compare centering methods and equipartition on the original trajectories.
Check (1) whether true-mass COM centering imposes the momentum balance, and
(2) what equipartition says about the masses. Training blocks only (first 70% after gaps)."""
import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import molecular_lgnn as ml  # noqa: E402

TRUE = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}


def fit(q, z, dt):
    a = (q[2:] - 2 * q[1:-1] + q[:-2]) / dt**2
    els = sorted(set(int(x) for x in z))
    sums = {e: a[:, z == e].sum(axis=1).reshape(-1) for e in els}
    others = [e for e in els if e != 6]
    A = np.stack([sums[e] for e in others], 1)
    b = -TRUE[6] * sums[6]
    m = np.linalg.lstsq(A, b, rcond=None)[0]
    true_res = A @ np.array([TRUE[e] for e in others]) - b
    return ({e: round(float(v), 4) for e, v in zip(others, m)},
            float(np.sqrt(np.mean(true_res**2)) / np.sqrt(np.mean(b**2))))


def center_with(q, w):
    return q - (q * w[:, None]).sum(axis=-2, keepdims=True) / w.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ethanol", type=Path, required=True, help="Original MD17 ethanol NPZ")
    parser.add_argument("--aspirin", type=Path, required=True, help="Original MD17 aspirin NPZ")
    parser.add_argument("--ac-ala3", type=Path, required=True, help="Original MD22 Ac-Ala3-NHMe NPZ")
    args = parser.parse_args()
    data = {"ethanol": (args.ethanol, .5), "aspirin": (args.aspirin, .5), "ac-ala3": (args.ac_ala3, 1.)}
    for name, (path, dt) in data.items():
        q, z = ml.load_positions(path)
        split = ml.bounds(len(q), 1000)
        q = q[:split[0][1]].astype(np.float64)
        mtrue = np.array([TRUE[int(x)] for x in z])
        print(f"\n== {name}: {len(q)} training frames")
        for label, qq in [("raw", q), ("true-mass centered (as trained)", center_with(q, mtrue)),
                          ("equal-weight centered", center_with(q, np.ones(len(z)))),
                          ("constant offset", q - q.mean(axis=(0, 1)))]:
            m, res = fit(qq, z, dt)
            print(f"  momentum fit [{label}]: {m}  balance residual w/ true masses {res:.2e}")
        # equipartition: m_s <v^2>_s should be equal (kT) in a canonical ensemble
        v = (q[:-4] - 8 * q[1:-3] + 8 * q[3:-1] - q[4:]) / (12 * dt)
        v = v - (v * mtrue[:, None]).sum(1, keepdims=True) / mtrue.sum()
        v2 = {e: float(np.mean(v[:, z == e] ** 2)) for e in sorted(set(int(x) for x in z))}
        kT = {e: TRUE[e] * v2[e] / 4.184e-4 for e in v2}  # kcal/mol per component
        equi = {e: round(TRUE[6] * v2[6] / v2[e], 3) for e in v2 if e != 6}
        print(f"  m<v^2> per component (kcal/mol): { {e: round(x, 3) for e, x in kT.items()} }"
              f"  [kT at 500 K = 0.994]")
        print(f"  equipartition masses (C fixed): {equi}")


if __name__ == "__main__":
    main()
