# Molecular LGNN Models

Research code for comparing four models of molecular dynamics trained on atom positions from MD17 and MD22 trajectories. The study tests how modeling interactions between atoms affects trajectory prediction and whether a Lagrangian model can recover forces and relative atomic masses from motion. Reference forces are used for evaluation.

| ID | Model |
| --- | --- |
| [`M1`](src/m1_plain_lnn.py) | Plain Lagrangian neural network |
| [`M2`](src/m2_decoupled_lnn.py) | Atomwise Lagrangian neural network |
| [`M3`](src/m3_lgnn_angles.py) | Lagrangian graph neural network with bond-angle features |
| [`M6`](src/m4_gns.py) | Graph Network Simulator that predicts accelerations |

## Quick start

Use Python 3.11 or newer. Download the original, time-ordered ethanol NPZ from the [sGDML MD17 dataset](https://www.sgdml.org/#datasets) and place it in the project root as `md17_ethanol.npz`.

```sh
python -m pip install "numpy>=1.26" "jax>=0.4.38" "optax>=0.2.4"
python src/molecular_lgnn.py geometry
python src/molecular_lgnn.py train md17_ethanol.npz runs/ethanol-m3 --family MD17 --model M3
python src/molecular_lgnn.py evaluate md17_ethanol.npz runs/ethanol-m3
```

Training saves the best validation checkpoint as `best.npz`. Evaluation prints held-out rollout errors and force metrics as JSON.

Use [`src/run_local_study.py`](src/run_local_study.py) to run the multi-seed ethanol and aspirin comparison and its ablations. Run `python src/run_local_study.py --help` for dataset paths, device options, and result summaries.

Run `python src/trajectory_checks.py md17_ethanol.npz md17_aspirin.npz` for the model-free MD17 diagnostics. Add `--rollout-dir PATH` to compare trajectory-implied forces with reference forces on the saved M3 test windows.

## Pretrained checkpoints

The main M3 run at seed 0 is available for [ethanol](checkpoints/ethanol/m3-seed-0), [aspirin](checkpoints/aspirin/m3-seed-0), and [Ac-Ala3-NHMe](checkpoints/ac-ala3-nhme/m3-seed-0). Each folder includes the trained weights, run metadata, and `evaluation.json` for 500 held-out windows.

```sh
python src/molecular_lgnn.py evaluate md17_ethanol.npz checkpoints/ethanol/m3-seed-0
```

The graph architecture draws on [Bhattoo, Ranu, and Krishnan’s LGNN](https://github.com/M3RG-IITD/LGNN).
