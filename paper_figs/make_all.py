"""Build every table and figure from figdata (run collect.py and run_regen.py first). WSL venv:

  ~/training/gpu-venv7/bin/python paper_figs/make_all.py
"""
import importlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

for name in ("tables", "fig02_rollout", "fig03_seeds", "fig04_parity", "fig05_peratom", "fig06_masses",
             "fig07_training", "fig08_ablations", "fig09_trajectory", "fig10_cost"):
    print(f"== {name}", flush=True)
    importlib.import_module(name).main()
