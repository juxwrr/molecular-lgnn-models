"""SD of the reference energy and RMS reference force over the 500 test start frames, to turn energy R2 into kJ/mol. WSL: python reference_energy.py SYSTEM... -> reference_energy.json"""
import sys, json
import numpy as np
from variants import ml, DATA, H
f = H/"reference_energy.json"; o = json.loads(f.read_text()) if f.exists() else {}
for s in sys.argv[1:]:
    with np.load(DATA[s][0]) as d:
        a, b = ml.bounds(len(d["R"]), 1000)[2]; i = ml.random_starts(np.random.default_rng(3079), d["R"][a:b], 100, 500, 2)+a; E = np.asarray(d["E"], float).reshape(-1)[i]; F = np.asarray(d["F"], float)[i]
    o[s] = dict(energy_sd_kJ_mol=float(E.std()*4.184), force_rms_kJ_mol_nm=float(np.sqrt((F**2).mean())*41.84)); print(s, o[s], flush=True)
f.write_text(json.dumps(o, indent=1))
