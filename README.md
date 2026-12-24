# Molecular LGNN Models

Train molecular dynamics models from sequences of atom positions and evaluate the forces and relative masses they recover. The project compares four models on MD17 and MD22 and uses controlled ethanol simulations to test when trajectories determine atomic masses.

| Model | Entry point |
| --- | --- |
| M1 · Dense Lagrangian neural network | [m1_plain_lnn.py](src/m1_plain_lnn.py) |
| M2 · Atomwise Lagrangian neural network | [m2_decoupled_lnn.py](src/m2_decoupled_lnn.py) |
| M3 · Lagrangian graph neural network with bond angles | [m3_lgnn_angles.py](src/m3_lgnn_angles.py) |
| M6 · Graph Network Simulator | [m4_gns.py](src/m4_gns.py) |

## Quick start

Use Python 3.11+. Put the original, time-ordered ethanol NPZ from [sGDML](https://www.sgdml.org/#datasets) in the repository root as `md17_ethanol.npz`.

```sh
python -m pip install "numpy>=1.26" "jax>=0.4.38" "optax>=0.2.4"
python src/molecular_lgnn.py geometry
python src/molecular_lgnn.py evaluate md17_ethanol.npz checkpoints/ethanol/m3-seed-0
```

To train your own checkpoint, run `python src/molecular_lgnn.py train md17_ethanol.npz runs/ethanol-m3 --family MD17 --model M3`. See [the study runner](src/run_local_study.py) for the multi-seed MD17 comparison.

## Molecular dynamics experiments

The [additional experiments](experiments/molecular_physics) include a five-frame mass estimator, thermostat and finite-difference checks, isotope controls, force-supervised training, ablations, and long simulations. Start with the three trajectory analyses to test the physics without training a network.

## Checkpoints and analysis

- **M3, seed 0.** [Ethanol](checkpoints/ethanol/m3-seed-0), [aspirin](checkpoints/aspirin/m3-seed-0), and [Ac-Ala3-NHMe](checkpoints/ac-ala3-nhme/m3-seed-0). Each folder has weights, run metadata, and the evaluation on 500 held-out windows.
- **Per-atom M3, seed 0.** [Hydroxyl-deuterated ethanol](checkpoints/ethanol-od/m3-atom-seed-0) uses one learned mass per atom. [The identifiability experiment](experiments/identifiability) includes the model and RDKit trajectory generator. Use its `molecular_lgnn.py` to evaluate this checkpoint against the matching `e2_oh_d_nve.npz` trajectory.
- **Analysis.** [Saved results](analysis/results) cover the controlled mass-recovery tests, direct mass estimators, and force errors along bonds, angles, and torsions. See [analysis inputs](analysis/README.md) to reproduce them.

The graph architecture draws on [Bhattoo, Ranu, and Krishnan’s LGNN](https://github.com/M3RG-IITD/LGNN).
