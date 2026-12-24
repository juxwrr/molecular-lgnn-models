# Molecular dynamics experiments

These scripts extend the [identifiability implementation](../identifiability) with position-only mass estimates, force baselines, controls on training and long simulations. Use Python 3.11+ in this directory. Set LGNN_DATA to the absolute directory containing the original time-ordered NPZ files from [sGDML](https://www.sgdml.org/#datasets). The default is data/ in the working directory.

| System | Input |
| --- | --- |
| ethanol | md17_ethanol.npz |
| aspirin | md17_aspirin.npz |
| ala3 | md22_Ac-Ala3-NHMe.npz |

## Start with a trajectory

These three analyses need NumPy and the corresponding original trajectory. Keep the original coordinate frame. Recentring each frame changes the static mass estimate.

```sh
cd experiments/molecular_physics
export LGNN_DATA=/absolute/path/to/trajectories
python -m pip install "numpy>=1.26"
python runs/static_mass_fit/static_fit.py ethanol
python runs/coarse_forces/fd_stride.py ethanol
python runs/constant_centering/analysis/thermostat_check.py ethanol
```

Each command writes JSON beside its script. For MD17 ethanol the five-frame fit gives a maximum relative mass error of about 0.0050% across 200 draws. The force baseline uses known masses and compares second differences with reference forces. At 0.5 fs its mean absolute error is about 149.835 kJ/mol/nm.

## Training and simulation

Install the training dependencies from the [main README](../../README.md). SciPy supports statistics and harmonic analysis, RDKit generates controlled trajectories, and Matplotlib renders figures. Use a JAX build compatible with your hardware. Full training and long simulations can be expensive.

```sh
python -m pip install scipy rdkit matplotlib
mkdir -p runs/revision_runs/traj runs/revision_runs/trajectories runs/physical_observables/traj Molecular_Physics
python runs/revision_runs/train.py --help
python runs/revision_runs/train.py ethanol forces 0
python runs/revision_runs/md.py ethanol forces 0
```

Training writes to runs/revision_runs/SYSTEM/VARIANT_sSEED by default. Use a fresh output directory for each distinct configuration. The training script resumes existing checkpoints. The simulation command reads the default run directory.

| Control | Variants |
| --- | --- |
| Position loss with constant shift / direct force loss | base, forces |
| Angular features | noangle, dist13 |
| Sampling interval | stride2, stride4, stride8 |
| Longer training / absolute position term / repulsion | long, extfield, wall |

To generate ordinary and fully deuterated MMFF94 aspirin trajectories, run runs/revision_runs/synthetic_aspirin.py once with E0 and once with E1. The corresponding system names for training are mmff_aspirin_E0 and mmff_aspirin_E1.

For the separate constant-shift reference runs, repeat the following example with seeds 0–2 for ethanol and aspirin.

```sh
run=runs/constant_centering/ethanol/M3_s0
python ../identifiability/molecular_lgnn.py train "$LGNN_DATA/md17_ethanol.npz" "$run" --model M3 --family MD17 --width 48 --batch 16 --steps 20000 --seed 0 --precision float64 --centering constant --resume
python ../identifiability/molecular_lgnn.py evaluate "$LGNN_DATA/md17_ethanol.npz" "$run" --windows 500 > "$run/evaluation.json"
```

## Scope of the archive

This release adds research code. The original representative checkpoints remain in the repository. The full multi-seed runs, trajectory files, cached figure data and new model weights are excluded. Aggregate analyses require those inputs. The scripts preserve the study's run-directory conventions. See locate() in runs/physical_observables/md.py, REF and SETS in runs/revision_runs/summarise.py, and paper_figs/common.py for the expected layout. Run make_tables.py from runs/revision_runs after generating summary.json.

Plotting requires the original intermediate arrays and run summaries. The script output numbers follow the development order. Use this mapping for the shortened manuscript.

| Plot | Script and argument in paper_figs/ | Output | Manuscript |
| --- | --- | --- | --- |
| Mass ratios | mp_figs.py masses | figure3 | 1 |
| Controlled tests | mp_figs.py ident | figure4 | 2 |
| Force parity | mp_figs.py parity | figure2 | 3 |
| Observables | mp_observables_fig.py | figure5 | 4 |
| Sampling interval | mp_spacing_fig.py | figure6 | S1 |
| Rollout | mp_figs.py rollout | figure1 | S2 |
| Seeds | mp_figs.py seeds | figure7 | S3 |
