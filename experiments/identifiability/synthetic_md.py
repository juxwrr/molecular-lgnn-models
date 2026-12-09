"""Synthetic ethanol trajectories with a known potential, for the controlled identifiability tests.

The potential is MMFF94 (RDKit), so forces, energies and masses are known exactly. Each
trajectory is saved in the MD17 layout (R, z, F, E) that molecular_lgnn.py reads, plus the
true per-atom masses `m` and a JSON `meta` string. Atomic numbers stay 1/6/8 when hydrogen is
replaced by deuterium: the models then see H and D as the same species, and only the masses
in `m` differ.

  python synthetic_md.py out/e0_h_nve.npz --isotopes none --seed 0
  python synthetic_md.py out/e1_d_nve.npz --isotopes all-H --seed 0
  python synthetic_md.py out/e2_od_nve.npz --isotopes OH --seed 0
  python synthetic_md.py out/e3_g1e-3.npz --gamma 1e-3 --seed 0
  python synthetic_md.py --check out/e0_h_nve.npz       # validation report only

Dynamics: BAOAB Langevin splitting with per-atom friction gamma (1/fs). With gamma = 0 it is
velocity Verlet, which conserves the total momentum because MMFF94 forces sum to zero.
Per-atom friction and noise do not conserve momentum, which is what experiment E3 varies.
Units: angstrom, fs, amu; forces in kcal/mol/A and energies in kcal/mol, as in MD17.

The file holds two independent trajectories. Frames up to the end of the validation block
(molecular_lgnn.bounds with the default 1000-frame gap) come from one run; the gap and the
test block come from a second run with its own seed and equilibration. The test block is
therefore an independent trajectory, and no training or test window crosses the junction.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdDetermineBonds
from rdkit.Geometry import Point3D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import molecular_lgnn as ml  # noqa: E402  (no JAX import at module level)

KCAL = ml.KCAL                   # (amu A^2/fs^2) per kcal/mol
KB = 0.0019872043                # kcal/mol/K
MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}
DEUTERIUM = 2.014
# First frame of MD17 ethanol (angstrom); atom order C, C, O, then H.
ETHANOL_Z = np.array([6, 6, 8, 1, 1, 1, 1, 1, 1])
ETHANOL_R0 = np.array([[0.0072, -0.5687, 0.], [-1.2854, 0.2499, 0.], [1.1304, 0.3147, 0.],
                       [0.0392, -1.1972, 0.89], [0.0392, -1.1972, -0.89], [-1.3175, 0.8784, 0.89],
                       [-1.3175, 0.8784, -0.89], [-2.1422, -0.4239, 0.], [1.9857, -0.1365, 0.]])


def molecule(z, xyz):
    """Same construction as paper_figs/classical_ff.py: bonds perceived from one frame."""
    rw = Chem.RWMol()
    for zi in z:
        rw.AddAtom(Chem.Atom(int(zi)))
    conf = Chem.Conformer(len(z))
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, Point3D(*map(float, p)))
    mol = rw.GetMol()
    mol.AddConformer(conf, assignId=True)
    rdDetermineBonds.DetermineBonds(mol, charge=0)
    Chem.SanitizeMol(mol)
    return mol


def isotope_masses(mol, z, spec):
    m = np.array([MASS[int(x)] for x in z])
    if spec == "none":
        return m
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            continue
        partner = atom.GetNeighbors()[0].GetAtomicNum()
        if spec == "all-H" or (spec == "OH" and partner == 8):
            m[atom.GetIdx()] = DEUTERIUM
    if np.all(m == np.array([MASS[int(x)] for x in z])):
        raise ValueError(f"--isotopes {spec} changed no atom")
    return m


class Simulation:
    def __init__(self, mol, m, temperature, dt_frame, substeps):
        props = AllChem.MMFFGetMoleculeProperties(mol)
        if props is None:
            raise ValueError("MMFF94 has no parameters for this molecule")
        self.ff = AllChem.MMFFGetMoleculeForceField(mol, props)
        self.m = m[:, None]
        self.kT = KB * temperature * KCAL  # amu A^2/fs^2
        self.h = dt_frame / substeps
        self.substeps = substeps

    def evaluate(self, x):
        """(forces, energy). RDKit's MMFF CalcGrad(pos) reuses terms cached by the last
        CalcEnergy call: called alone it returns wrong gradients (errors up to ~100
        kcal/mol/A after the first call; checked against finite differences, RDKit
        2026.09.3). Calling CalcEnergy at the same positions first makes it exact."""
        pos = x.ravel().tolist()
        e = self.ff.CalcEnergy(pos)
        return -np.asarray(self.ff.CalcGrad(pos)).reshape(-1, 3), e

    def maxwell(self, rng):
        v = rng.normal(size=self.m.shape[:1] + (3,)) * np.sqrt(self.kT / self.m)
        return v - (self.m * v).sum(0) / self.m.sum()  # zero total momentum

    def frames(self, x, v, n, gamma, rng, record=True):
        """n frames of `substeps` BAOAB steps each. Yields (x, v, F, E) after every frame."""
        h, m = self.h, self.m
        c1 = np.exp(-gamma * h)
        kick = np.sqrt((1 - c1 * c1) * self.kT / m)
        f, e = self.evaluate(x)
        for _ in range(n):
            for _ in range(self.substeps):
                v = v + .5 * h * KCAL * f / m
                x = x + .5 * h * v
                if gamma > 0:
                    v = c1 * v + kick * rng.normal(size=v.shape)
                x = x + .5 * h * v
                f, e = self.evaluate(x)
                v = v + .5 * h * KCAL * f / m
            if record:
                yield x, v, f, e
        if not record:
            yield x, v, f, e

    def run(self, x0, n, gamma, seed, equilibrate_fs, gamma_eq):
        rng = np.random.default_rng(seed)
        v = self.maxwell(rng)
        # Equilibrate with a strong thermostat, then start production from that state.
        eq_frames = int(round(equilibrate_fs / (self.h * self.substeps)))
        x, v, _, _ = next(self.frames(x0.copy(), v, eq_frames, gamma_eq, rng, record=False))
        if gamma == 0:
            v = v - (self.m * v).sum(0) / self.m.sum()  # NVE production at zero momentum
        R = np.empty((n,) + x.shape)
        V = np.empty_like(R)
        F = np.empty_like(R)
        E = np.empty(n)
        for i, (x, v, f, e) in enumerate(self.frames(x, v, n, gamma, rng)):
            R[i], V[i], F[i], E[i] = x, v, f, e
        return R, V, F, E


def momentum_fit(R, z, m, dt, per_atom=False):
    """Least-squares masses from sum_i m_i a_i(t) = 0 with the first carbon (or all carbons)
    fixed at its true mass; finite-difference accelerations, no model."""
    a = (R[2:] - 2 * R[1:-1] + R[:-2]) / dt**2
    if per_atom:
        groups = [[i] for i in range(len(z))]
    else:
        groups = [list(np.flatnonzero(z == e)) for e in sorted(set(int(x) for x in z))]
    fixed = next(g for g in groups if z[g[0]] == 6)
    sums = [a[:, g].sum(axis=1).reshape(-1) for g in groups]
    free = [k for k, g in enumerate(groups) if g is not fixed]
    A = np.stack([sums[k] for k in free], 1)
    b = -MASS[6] * sums[groups.index(fixed)]
    fit = np.linalg.lstsq(A, b, rcond=None)[0]
    truth = np.array([m[groups[k][0]] for k in free])
    true_res = A @ truth - b
    return {"masses_amu": [round(float(x), 5) for x in fit],
            "true_amu": [float(x) for x in truth],
            "groups": [[int(i) for i in groups[k]] for k in free],
            "max_relative_error": float(np.max(np.abs(fit / truth - 1))),
            "balance_residual_true_masses": float(np.sqrt(np.mean(true_res**2)) / np.sqrt(np.mean(b**2)))}


def report(R, V, F, E, z, m, meta):
    dt = meta["dt_fs"]
    split = ml.bounds(len(R), meta["gap"])
    train = slice(*split[0])
    out = {"frames": len(R), "split": split}
    kin = .5 * (m[:, None] * V**2).sum(axis=(1, 2)) / KCAL
    for name, part in (("segment_1", slice(0, meta["junction"])), ("segment_2", slice(meta["junction"], len(R)))):
        total = kin[part] + E[part]
        out[f"{name}_total_energy_drift_kcal_mol"] = float(total[-1] - total[0])
        out[f"{name}_total_energy_std_kcal_mol"] = float(total.std())
        out[f"{name}_kinetic_std_kcal_mol"] = float(kin[part].std())
    per_dof = {}
    for label, sel in (("C", z == 6), ("O", z == 8), ("H", (z == 1) & (m < 1.5)), ("D", (z == 1) & (m > 1.5))):
        if sel.any():
            per_dof[label] = float((m[sel][None, :, None] * V[train][:, sel] ** 2).mean() / KCAL)
    out["kinetic_per_component_kcal_mol"] = per_dof
    out["kT_kcal_mol"] = KB * meta["temperature_K"]
    out["net_force_max_kcal_mol_A"] = float(np.abs(F.sum(axis=1)).max())
    out["momentum_fit_species"] = momentum_fit(R[train], z, m, dt)
    out["momentum_fit_per_atom"] = momentum_fit(R[train], z, m, dt, per_atom=True)
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("out", help="Output .npz (or, with --check, an existing one)")
    cli.add_argument("--check", action="store_true", help="Only print the validation report of an existing file")
    cli.add_argument("--isotopes", choices=("none", "all-H", "OH"), default="none")
    cli.add_argument("--gamma", type=float, default=0., help="Production friction per atom, 1/fs (0 = NVE)")
    cli.add_argument("--seed", type=int, default=0, help="Seed of the training run; the test run uses seed + 1000")
    cli.add_argument("--frames", type=int, default=252000)
    cli.add_argument("--gap", type=int, default=1000, help="Must match molecular_lgnn train --gap")
    cli.add_argument("--temperature", type=float, default=500.)
    cli.add_argument("--dt", type=float, default=.5, help="Frame spacing, fs (MD17 uses 0.5)")
    cli.add_argument("--substeps", type=int, default=2, help="Integration steps per frame")
    cli.add_argument("--equilibrate-fs", type=float, default=20000.)
    cli.add_argument("--gamma-eq", type=float, default=.01, help="Equilibration friction, 1/fs")
    args = cli.parse_args()
    if args.check:
        with np.load(args.out, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
            R, F, E, z, m = d["R"], d["F"], d["E"].reshape(-1), d["z"], d["m"]
        sim = Simulation(molecule(z, ETHANOL_R0), m, meta["temperature_K"], meta["dt_fs"], meta["substeps"])
        V = np.gradient(R, meta["dt_fs"], axis=0)  # velocities are not stored; central differences
        print(json.dumps(report(R, V, F, E, z, m, meta), indent=2))
        return
    began = time.time()
    z = ETHANOL_Z
    mol = molecule(z, ETHANOL_R0)
    assert [a.GetAtomicNum() for a in mol.GetAtoms()] == z.tolist()
    m = isotope_masses(mol, z, args.isotopes)
    sim = Simulation(mol, m, args.temperature, args.dt, args.substeps)
    junction = ml.bounds(args.frames, args.gap)[1][1]  # end of the validation block
    parts = [sim.run(ETHANOL_R0, junction, args.gamma, args.seed, args.equilibrate_fs, args.gamma_eq),
             sim.run(ETHANOL_R0, args.frames - junction, args.gamma, args.seed + 1000,
                     args.equilibrate_fs, args.gamma_eq)]
    R, V, F, E = (np.concatenate(x) for x in zip(*parts))
    meta = {"generator": "synthetic_md.py", "potential": "MMFF94", "rdkit": rdBase.rdkitVersion,
            "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)), "isotopes": args.isotopes,
            "gamma_per_fs": args.gamma, "temperature_K": args.temperature, "dt_fs": args.dt,
            "substeps": args.substeps, "seed": args.seed, "test_seed": args.seed + 1000,
            "equilibrate_fs": args.equilibrate_fs, "gamma_eq_per_fs": args.gamma_eq,
            "frames": args.frames, "gap": args.gap, "junction": int(junction)}
    meta["validation"] = report(R, V, F, E, z, m, meta)
    meta["seconds"] = round(time.time() - began, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, R=R, z=z, F=F, E=E[:, None], m=m, meta=np.array(json.dumps(meta)))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
