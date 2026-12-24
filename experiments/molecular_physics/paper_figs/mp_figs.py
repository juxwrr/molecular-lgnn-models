"""Figures 1-4 and 7 of the Molecular Physics version in SI units (pm, kJ mol^-1 nm^-1). Same plots and data as
ps_figs.py; only units, tick positions and labels differ, so the plotting functions are reused with those
strings replaced. The other versions' figures are not touched.
  WSL: OMP_NUM_THREADS=2 python paper_figs/mp_figs.py [rollout parity masses ident seeds]"""
import inspect, sys
from pathlib import Path
import ps_figs, pre_figs
ps_figs.OUT = Path(__file__).resolve().parent.parent / "Molecular_Physics"
ps_figs.NAMES["fig3"] = "figure7"  # figure6 is reserved for the spacing plot

def convert(module, name, swaps):
    src = inspect.getsource(getattr(module, name))
    for old, new in swaps:
        assert src.count(old) == 1, (name, old, src.count(old))
        src = src.replace(old, new)
    exec(src, module.__dict__)
    return module.__dict__[name]

F = "kJ mol$^{-1}$ nm$^{-1}$"   # 1 kcal mol^-1 A^-1 = 41.84 kJ mol^-1 nm^-1
JOBS = {
 "rollout": convert(ps_figs, "rollout", [("np.sqrt(d[\"ballistic_mse\"].mean(axis=0))", "100 * np.sqrt(d[\"ballistic_mse\"].mean(axis=0))"),
     ("curves.append(d[\"rmse_t\"])", "curves.append(100 * d[\"rmse_t\"])"), ("Position RMSE (Å)", "Position RMSE (pm)")]),
 "parity": convert(pre_figs, "parity", [("lim = 100\n", "lim = 4.2\n"), ("pred.append(d[\"pred_forces\"].ravel())", "pred.append(.04184 * d[\"pred_forces\"].ravel())"),
     ("true.append(d[\"true_forces\"].ravel())", "true.append(.04184 * d[\"true_forces\"].ravel())"), ("set_xticks([-50, 0, 50])", "set_xticks([-2, 0, 2])"),
     ("set_yticks([-50, 0, 50])", "set_yticks([-2, 0, 2])"), ("MAE {mae:.1f}", "MAE {41.84 * mae:.0f}"),
     ("DFT force ({UNIT})", "DFT force (10$^3$ " + F.replace("{", "{{").replace("}", "}}") + ")"), ("Predicted force ({UNIT})", "Predicted force (10$^3$ " + F.replace("{", "{{").replace("}", "}}") + ")")]),
 "masses": pre_figs.masses,
 "ident": convert(pre_figs, "ident", [("per_run = np.array([np.abs(", "per_run = 41.84 * np.array([np.abs("), ("Force MAE\\n({UNIT})", "Force MAE\\n(" + F.replace("{", "{{").replace("}", "}}") + ")"),
     ("set_ylim(0, 13.2)", "set_ylim(0, 550)"), ("set_yticks([0, 2, 4, 6, 8, 10])", "set_yticks([0, 100, 200, 300, 400])")]),
 "seeds": convert(pre_figs, "seeds", [("K100 RMSE (Å)", "K100 RMSE (pm)"), ("done = [r[key] for r", "done = [r[key] * (100 if key == \"k100_A\" else 1) for r"),
     ("[.2, .3, .4, .6, .8, 1, 1.5, 2, 3]", "[20, 30, 40, 60, 80, 100, 150, 200, 300]")])}
if __name__ == "__main__":
    for job in sys.argv[1:] or list(JOBS):
        if job in ps_figs.WIDTH_CM: pre_figs.FULLW = ps_figs.WIDTH_CM[job] / 2.54
        JOBS[job]()
