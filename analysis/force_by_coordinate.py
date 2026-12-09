"""Force error resolved along internal coordinates (PRE review item R7).

Tests the soft-mode explanation of Sec. III E: the force cosine is dominated by stiff bond
stretches, while torsions carry small forces that the learned potential may get wrong.

For every test start frame of a saved rollout, the DFT and the
predicted Cartesian forces are projected onto the unit gradient direction of each internal
coordinate: bonds (covalent graph of the first frame, as in the model), bond angles, and proper
torsions along every bond chain i-j-k-l. g_k = F . grad(xi_k) / |grad(xi_k)| is the force component
along the displacement that changes xi_k fastest. The directions are not orthogonal, so the classes
overlap; each class is still a well-defined set of directions in configuration space.

Per class and model: rms DFT component, rms error, relative rms error and R^2 (pooled over frames,
coordinates and seeds). Pass the original trajectories, saved rollout directory, and JSON output.
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = {"ethanol": 5, "aspirin": 5, "ac-ala3": 3}
RADII = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}
MODELS = {"M3": "Angle-aware LGNN", "M6": "GNS"}


def graph(z, x):
    n = len(z)
    r = np.array([RADII[int(e)] for e in z])
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    bonded = (d < 1.2 * (r[:, None] + r[None])) & ~np.eye(n, dtype=bool)
    bonds = [(i, j) for i in range(n) for j in range(i + 1, n) if bonded[i, j]]
    nb = [np.flatnonzero(bonded[i]) for i in range(n)]
    angles = [(i, j, k) for j in range(n) for a, i in enumerate(nb[j]) for k in nb[j][a + 1:]]
    torsions = [(i, j, k, l) for j, k in bonds for i in nb[j] if i != k for l in nb[k] if l != j and l != i]
    return bonds, angles, torsions


def bond_val(x, idx):
    return np.linalg.norm(x[:, idx[:, 0]] - x[:, idx[:, 1]], axis=-1)


def angle_val(x, idx):
    u = x[:, idx[:, 0]] - x[:, idx[:, 1]]
    v = x[:, idx[:, 2]] - x[:, idx[:, 1]]
    c = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.arccos(np.clip(c, -1, 1))


def torsion_val(x, idx):
    b0 = x[:, idx[:, 0]] - x[:, idx[:, 1]]
    b1 = x[:, idx[:, 2]] - x[:, idx[:, 1]]
    b2 = x[:, idx[:, 3]] - x[:, idx[:, 2]]
    b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1n, -1, keepdims=True) * b1n
    w = b2 - np.sum(b2 * b1n, -1, keepdims=True) * b1n
    return np.arctan2(np.sum(np.cross(b1n, v) * w, -1), np.sum(v * w, -1))


def directions(x, idx, fn, h=1e-5):
    """Unit gradient of each coordinate, (frames, coords, atoms, 3), by central differences."""
    f, n = x.shape[0], x.shape[1]
    grad = np.zeros((f, len(idx), n, 3))
    for slot in range(idx.shape[1]):
        atoms = idx[:, slot]
        for d in range(3):
            # coordinate c gets its own copy of the frames with only atom atoms[c] displaced
            e = np.zeros((len(idx), n, 3))
            e[np.arange(len(idx)), atoms, d] = h
            plus = fn(x[:, None] + e[None], idx, per_coord=True)
            minus = fn(x[:, None] - e[None], idx, per_coord=True)
            diff = (plus - minus) / (2 * h)
            if fn is torsion_coord:
                diff = (diff + np.pi / h) % (2 * np.pi / h) - np.pi / h  # unwrap the +-pi jump
            grad[:, np.arange(len(idx)), atoms, d] += diff
    norm = np.linalg.norm(grad.reshape(f, len(idx), -1), axis=-1)
    return grad / np.maximum(norm, 1e-12)[..., None, None], norm


def per_coord(fn):
    def g(xc, idx, per_coord=True):
        # xc: (frames, coords, atoms, 3); coordinate c uses its own perturbed copy
        f, k = xc.shape[:2]
        out = np.empty((f, k))
        for c in range(k):
            out[:, c] = fn(xc[:, c], idx[c:c + 1])[:, 0]
        return out
    return g


bond_coord = per_coord(bond_val)
angle_coord = per_coord(angle_val)
torsion_coord = per_coord(torsion_val)


def stats(pred, true):
    err = pred - true
    return {"rms_dft": float(np.sqrt(np.mean(true ** 2))), "rms_error": float(np.sqrt(np.mean(err ** 2))),
            "relative_rms_error": float(np.sqrt(np.mean(err ** 2) / np.mean(true ** 2))),
            "R2": float(1 - np.sum(err ** 2) / np.sum((true - true.mean()) ** 2)), "n": int(true.size)}


def main():
    parser = argparse.ArgumentParser(description="Measure held-out force errors along internal coordinates.")
    parser.add_argument("--ethanol", type=Path, required=True, help="Original MD17 ethanol NPZ")
    parser.add_argument("--aspirin", type=Path, required=True, help="Original MD17 aspirin NPZ")
    parser.add_argument("--ac-ala3", type=Path, required=True, help="Original MD22 Ac-Ala3-NHMe NPZ")
    parser.add_argument("--rollout-dir", type=Path, required=True, help="Directory of per-seed M3 and M6 rollouts")
    parser.add_argument("--output", type=Path, required=True, help="Path for the JSON report")
    args = parser.parse_args()
    data = {"ethanol": args.ethanol, "aspirin": args.aspirin, "ac-ala3": args.ac_ala3}
    report = {}
    for system, path in data.items():
        with np.load(path, allow_pickle=False) as arch:
            R = arch["R"]
            z = arch["z"]
        first = np.load(args.rollout_dir / f"{system}__main__M3_s0.npz")
        frames = R[first["starts"] + int(first["test_offset"])].astype(np.float64)
        bonds, angles, torsions = graph(z, R[0])
        classes = {"bond": (np.array(bonds), bond_coord), "angle": (np.array(angles), angle_coord),
                   "torsion": (np.array(torsions), torsion_coord)}
        dirs = {}
        for name, (idx, fn) in classes.items():
            u, norm = directions(frames, idx, fn)
            keep = norm > 1e-3  # drop near-degenerate torsions (collinear atoms)
            dirs[name] = (u, keep)
        entry = {"counts": {k: int(len(v[0])) for k, v in classes.items()}, "models": {}}
        for model, label in MODELS.items():
            res = {}
            for name, (u, keep) in dirs.items():
                P, T = [], []
                for s in range(SEEDS[system]):
                    d = np.load(args.rollout_dir / f"{system}__main__{model}_s{s}.npz")
                    assert np.array_equal(d["starts"], first["starts"])
                    pf = d["pred_forces"].astype(np.float64)
                    tf = d["true_forces"].astype(np.float64)
                    gp = np.einsum("fkad,fad->fk", u, pf)[keep]
                    gt = np.einsum("fkad,fad->fk", u, tf)[keep]
                    P.append(gp)
                    T.append(gt)
                res[name] = stats(np.concatenate(P), np.concatenate(T))
            pf = np.concatenate([np.load(args.rollout_dir / f"{system}__main__{model}_s{s}.npz")["pred_forces"].ravel()
                                 for s in range(SEEDS[system])]).astype(np.float64)
            tf = np.concatenate([np.load(args.rollout_dir / f"{system}__main__{model}_s{s}.npz")["true_forces"].ravel()
                                 for s in range(SEEDS[system])]).astype(np.float64)
            res["cartesian"] = stats(pf, tf)
            entry["models"][label] = res
            print(system, label, {k: (round(v["rms_dft"], 2), round(v["relative_rms_error"], 3), round(v["R2"], 3))
                                  for k, v in res.items()}, flush=True)
        report[system] = entry
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
