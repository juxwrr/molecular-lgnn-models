"""MMFF94 aspirin trajectories in the layout of ../identifiability/synthetic_md.py, starting from the first MD17 aspirin frame.  python synthetic_aspirin.py E0|E1"""
import os
_data = os.environ.get("LGNN_DATA", "data")
import sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1].parent/"identifiability")); import synthetic_md as sm
with np.load(f"{_data}/md17_aspirin.npz") as d: sm.ETHANOL_Z = d["z"].astype(int); sm.ETHANOL_R0 = np.asarray(d["R"][0], float)
sys.argv = ["synthetic_md.py", str(H/f"trajectories/mmff_aspirin_{sys.argv[1]}.npz"), "--isotopes", {"E0": "none", "E1": "all-H"}[sys.argv[1]], "--seed", "0"]; sm.main()
