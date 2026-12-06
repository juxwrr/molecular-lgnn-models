# Molecular LGNN Models

Research code for comparing four models of molecular dynamics trained on atom positions from MD17 and MD22 trajectories. The study tests how modeling interactions between atoms affects trajectory prediction and whether a Lagrangian model can recover forces and relative atomic masses from motion. Reference forces are used for evaluation.

| ID | Model |
| --- | --- |
| `M1` | Plain Lagrangian neural network |
| `M2` | Atomwise Lagrangian neural network |
| `M3` | Lagrangian graph neural network with bond-angle features |
| `M6` | Graph Network Simulator that predicts accelerations |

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

The graph architecture draws on [Bhattoo, Ranu, and Krishnan’s LGNN](https://github.com/M3RG-IITD/LGNN).
