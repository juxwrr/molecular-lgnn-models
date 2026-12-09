# Controlled identifiability study

The E0–E3 experiments vary isotopic masses, mass-head resolution, and Langevin friction in synthetic ethanol. The experimental M3 supports `--mass-head atom` and `--centering constant`. The main MD17 and MD22 models live in [`src/`](../../src/).

Install RDKit in the Python environment used for the [main project](../../README.md). Run these commands from the repository root to generate the hydroxyl-deuterated trajectory and evaluate the [seed-0 checkpoint](../../checkpoints/ethanol-od/m3-atom-seed-0).

```sh
python -m pip install rdkit
python experiments/identifiability/synthetic_md.py e2_oh_d_nve.npz --isotopes OH
python experiments/identifiability/molecular_lgnn.py evaluate e2_oh_d_nve.npz checkpoints/ethanol-od/m3-atom-seed-0
```

The saved run used RDKit 2026.09.3 and NumPy 2.5.3. Generator output can vary by build. Run `python experiments/identifiability/ident_study.py --help` for the full experiment and scheduling options.
