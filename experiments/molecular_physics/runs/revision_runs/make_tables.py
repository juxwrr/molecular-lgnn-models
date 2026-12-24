"""Tables of the additional runs for the manuscript, from summary.json. Windows: python make_tables.py -> tables.json (LaTeX strings). Missing runs are marked PENDING."""
import json
import numpy as np
S = json.load(open("summary.json")); f = lambda x, n: f"{x:.{n}f}".replace("-", "$-$")
def pm(v, n, w=0):
    v = [x for x in v if x is not None]
    if not v: return "---"
    m = f"{np.mean(v):.{n}f}"; pad = "\\phantom{"+"0"*max(0, w-len(m.lstrip("-").split(".")[0]))+"}" if w > len(m.lstrip("-").split(".")[0]) else ""
    return pad+m.replace("-", "$-$")+(f" $\\pm$ {np.std(v, ddof=1):.{n}f}" if len(v) > 1 else "")
SETS = [("Ethanol", [("ethanol/reference", "Reference"), ("ethanol/forces", "Trained on forces"), ("ethanol/noangle", "No angle term"), ("ethanol/dist13", "1--3 distance term"), ("ethanol/stride2", "1~fs spacing"), ("ethanol/stride4", "2~fs spacing"), ("ethanol/stride8", "4~fs spacing"), ("ethanol/long", "100\\,000 updates"), ("ethanol/extfield", "Position term")]),
        ("Aspirin", [("aspirin/reference", "Reference"), ("aspirin/forces", "Trained on forces"), ("aspirin/wall", "Trained with wall")]),
        ("\\ala", [("ala3/reference", "Reference$^{\\rm a}$"), ("ala3/forces", "Trained on forces"), ("ala3/wall", "Trained with wall$^{\\rm b}$")]),
        ("Aspirin, MMFF94", [("mmff_aspirin_E0/base", "Ordinary (E0)"), ("mmff_aspirin_E1/base", "All D (E1)")])]
def build():
    N = lambda k: 1 if k.endswith("long") else 3
    get = lambda k, q: [r.get(q) for r in S[k]["runs"]] if k in S else []
    main, seeds, paired, pend = [], [], [], []
    for mol, rows in SETS:
        main.append(f"\\textit{{{mol}}} & & & & & & & \\\\"); seeds.append(f"\\textit{{{mol}}} & & & & & \\\\"); any_p = False
        for k, name in rows:
            n = len(get(k, "mae")); p = n < N(k)
            if p: pend.append(f"{k} {n}/{N(k)}")
            fm = lambda q, n: "---" if k.endswith("forces") else pm(get(k, q), n)
            main.append(" & ".join([name, pm(get(k, "rmse16_pm"), 2, 2), pm(get(k, "rmse100_pm"), 1), pm(get(k, "cosine"), 3), pm(get(k, "mae"), 1), pm(get(k, "r2"), 2), fm("m1_err_pct", 1), fm("m8_err_pct", 1)])+(" % PENDING" if p else "")+" \\\\" if not p else " & ".join([name]+["PENDING"]*7)+" \\\\")
            lst = lambda q, n: "---" if (k.endswith("forces") and q[0] == "m" and q != "mae") else ", ".join(f(x, n) for x in get(k, q) if x is not None)
            seeds.append(" & ".join([name, lst("mae", 1), lst("cosine", 4), lst("r2", 3), lst("m1_err_pct", 1), lst("m8_err_pct", 1)])+" \\\\")
    json.dump(dict(main="\n".join(main), seeds="\n".join(seeds), pending=pend), open("tables.json", "w"), indent=1); print("\n".join(main)); print(); print("\n".join(seeds)); print("PENDING:", pend)


if __name__ == "__main__": build()
