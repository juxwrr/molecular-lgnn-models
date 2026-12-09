# Analysis inputs

These scripts use NumPy and run from the repository root. Use `--help` for the path arguments.

| Script | Inputs |
| --- | --- |
| [centering_check.py](centering_check.py) | Original, time-ordered ethanol, aspirin, and Ac-Ala3-NHMe NPZ files |
| [direct_fit_estimators.py](direct_fit_estimators.py) | Synthetic E0 and E3 ethanol NPZ files from the [identifiability study](../experiments/identifiability/ident_study.py) |
| [force_by_coordinate.py](force_by_coordinate.py) | Original trajectories and per-seed M3 and M6 archives named `<system>__main__<model>_s<seed>.npz`, with `starts`, `test_offset`, `pred_forces`, and `true_forces` |

The force analysis pools seeds 0–4 for ethanol and aspirin and seeds 0–2 for Ac-Ala3-NHMe. Its system keys are `ethanol`, `aspirin`, and `ac-ala3`.
