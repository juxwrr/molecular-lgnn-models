from observables import REF,CFG,R,H; from collapse import pairs,closest; import json,numpy as np
s="ala3"; sp=json.loads((R/"runs"/CFG[s]/"config.json").read_text())["split"]; raw=np.load(REF[s])["R"][sp[-1][0]:sp[-1][1]]; F=lambda t:[np.load(g) for g in sorted(H.glob(f"traj/{t}_M3_s*.npz"))]
A,B=F("ala3"),F("ala3wall"); P=pairs(42,A[0]["bonds"]); z=A[0]["z"]; S=A[0]["starts"]; n=300
np.savez(H/"closest_ala3.npz",t_ps=np.arange(1,n+1)/1000,original=np.concatenate([closest(d["R"][:,:n],P,z) for d in A]),wall=np.concatenate([closest(d["R"][:,:n],P,z) for d in B]),ref=np.array([closest(raw[i+1:i+1+n],P,z) for i in S if i+n<len(raw)]))
