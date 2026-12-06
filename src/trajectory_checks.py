"""Model-free checks on the raw MD17 trajectories, reported in the PRL Letter and its SM (Sec. S-thermostat).

  python src/trajectory_checks.py md17_ethanol.npz md17_aspirin.npz

1. Momentum conservation: centre-of-mass speed with the true masses.
2. Mass ratios from momentum conservation alone: least squares on sum_s m_s A_s(t) = 0 with
   A_s(t) the summed finite-difference acceleration of species s, carbon fixed at 12.011 amu,
   on the training block (first 70%), on its first 200 frames, and at 1-fs spacing.
3. Thermostat: per frame, fit F_DFT - m a = xi(t) m v and report how much of the residual it explains.
4. Trajectory-implied forces m a on the 500 test-window start frames of Table I (needs the
   rollout files supplied through --rollout-dir), compared with the DFT forces.
Finite differences: a = (q[t+1] - 2 q[t] + q[t-1]) / dt^2, v = (q[t+1] - q[t-1]) / (2 dt), dt = 0.5 fs.
"""
import argparse
from pathlib import Path

import numpy as np

MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}
CONV = 2390.0573  # 1 amu A fs^-2 in kcal mol^-1 A^-1
DT = 0.5


def cosine(a, b):
    return float(((a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)).mean())


def mass_ratios(a, z):
    species = sorted(set(int(x) for x in z))
    cols = np.stack([a[:, z == s, :].sum(1).ravel() for s in species], 1)
    c = species.index(6)
    rest = [i for i in range(len(species)) if i != c]
    sol, *_ = np.linalg.lstsq(cols[:, rest], -MASS[6] * cols[:, c], rcond=None)
    return {species[i]: s / MASS[species[i]] for i, s in zip(rest, sol)}


def check(path, rollout_dir=None):
    d = np.load(path)
    q, z, F = d["R"].astype(np.float64), d["z"], d["F"].astype(np.float64)
    z = z[0] if z.ndim == 2 else z
    m = np.array([MASS[int(x)] for x in z])
    n, ntr = len(q), int(0.7 * len(q))
    name = Path(path).stem
    com = (q * m[:, None]).sum(1) / m.sum()
    print(f"{name}: {n} frames; COM speed rms {np.sqrt((np.diff(com, axis=0) ** 2).sum(1).mean()) / DT:.2e} A/fs")

    a = (q[2:ntr] - 2 * q[1:ntr - 1] + q[:ntr - 2]) / DT ** 2
    q2 = q[:ntr:2]
    a2 = (q2[2:] - 2 * q2[1:-1] + q2[:-2]) / (2 * DT) ** 2
    for label, acc in [("training block", a), ("first 200 frames", a[:200]), ("1-fs spacing", a2)]:
        r = mass_ratios(acc, z)
        print(f"  mass ratios ({label}): " + ", ".join(f"Z={s} {v:.5f}" for s, v in r.items()))

    idx = np.arange(int(0.8 * n) + 2, n - 2, 7)
    acc = (q[idx + 1] - 2 * q[idx] + q[idx - 1]) / DT ** 2
    vel = (q[idx + 1] - q[idx - 1]) / (2 * DT)
    ma, mv = CONV * m[None, :, None] * acc, CONV * m[None, :, None] * vel
    res = F[idx] - ma
    xi = (res * mv).sum((1, 2)) / (mv * mv).sum((1, 2))
    fitted = ma + xi[:, None, None] * mv
    print(f"  thermostat: xi rms {np.sqrt((xi ** 2).mean()):.3f} /fs; MAE |F - (ma + xi mv)| "
          f"{np.abs(fitted - F[idx]).mean():.3f}; cos(ma, F) {cosine(ma, F[idx]):.3f}")

    if rollout_dir is None:
        return
    rollout = rollout_dir / f"{name.replace('md17_', '')}__main__M3_s0.npz"
    if rollout.exists():
        r = np.load(rollout)
        st = r["starts"] + int(r["test_offset"])
        assert np.allclose(F[st], r["true_forces"], atol=1e-3)
        acc = (q[st + 1] - 2 * q[st] + q[st - 1]) / DT ** 2
        ma = CONV * m[None, :, None] * acc
        print(f"  Table I frames: m a vs DFT cos {cosine(ma, F[st]):.3f}, MAE {np.abs(ma - F[st]).mean():.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run model-free checks on original MD17 trajectories.")
    parser.add_argument("trajectories", nargs="+", type=Path, help="Time-ordered MD17 NPZ files")
    parser.add_argument("--rollout-dir", type=Path, help="Directory containing the M3 seed-0 rollout NPZ files")
    args = parser.parse_args()
    for path in args.trajectories:
        check(path, args.rollout_dir)
