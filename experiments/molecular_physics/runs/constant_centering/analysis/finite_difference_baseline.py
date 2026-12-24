"""Model-free baseline: force = true mass x central second difference of the published positions, on the
same 500 test start frames as the models. WSL: python finite_difference_baseline.py"""
import os
_data = os.environ.get("LGNN_DATA", "data")
import json
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent;R=H.parents[2];M={1:1.008,6:12.011,7:14.007,8:15.999};K=4.184e-4
W={"ethanol":(f"{_data}/md17_ethanol.npz",.5,"ethanol"),"aspirin":(f"{_data}/md17_aspirin.npz",.5,"aspirin"),"ac-ala3":(f"{_data}/md22_Ac-Ala3-NHMe.npz",1.,"ac-ala3"),
   "E0 test":(None,.5,None)}
def score(F,T):
    c=(F*T).sum(-1)/(np.linalg.norm(F,axis=-1)*np.linalg.norm(T,axis=-1)); return dict(cos=float(c.mean()),mae=float(np.abs(F-T).mean()),rel=float(np.sqrt(((F-T)**2).mean()/(T**2).mean())))
def go(s):
    p,dt,r=W[s]; o={}
    if p is None:
        c=[f for f in (R/"runs/ident_kaggle/trajectories").glob("*.npz")]; f=next((x for x in c if "e0" in x.name and "test" in x.name),R/"runs/ident_kaggle/trajectories/e0_h_nve.npz"); d=np.load(f);X=d["R"];F=d["F"];z=d["z"].astype(int);t=np.random.default_rng(0).integers(201010,len(X)-10,500);o["file"]=f.name;w=None
    else:
        d=np.load(p);X=d["R"];F=d["F"];z=d["z"].astype(int);w=np.load(R/"paper_figs/figdata/rollout"/f"{r}__main__M3_s0.npz");t=w["starts"]+int(w["test_offset"])
        assert np.allclose(F[t],w["true_forces"],atol=1e-2)
    m=np.array([M[k] for k in z])[None,:,None];T=F[t]; g=lambda k:np.asarray(X[t+k],float)
    o["2nd order"]=score(m*(g(1)-2*g(0)+g(-1))/dt**2/K,T); o["4th order"]=score(m*(-g(2)+16*g(1)-30*g(0)+16*g(-1)-g(-2))/(12*dt**2)/K,T)
    if w is not None:o["LGNN seeds"]=[score(np.load(R/"paper_figs/figdata/rollout"/f"{r}__main__M3_s{i}.npz")["pred_forces"].astype(float),T) for i in range(3)]
    n=slice(1000,41000);Y=np.asarray(X[999:41001],float);e=m*(Y[2:]-2*Y[1:-1]+Y[:-2])/dt**2/K-F[n]
    o["residual autocorr lag 1,2,3,10"]=[float((e[k:]*e[:-k]).mean()/(e**2).mean()) for k in(1,2,3,10)]
    o["residual rms by element"]={int(k):float(np.sqrt((e[:,z==k]**2).mean())) for k in set(z)};o["DFT rms by element"]={int(k):float(np.sqrt((F[n][:,z==k]**2).mean())) for k in set(z)}
    return s,o
with ThreadPoolExecutor(4) as x: out=dict(x.map(go,W))
print(json.dumps(out,indent=1));(H/"finite_difference_baseline.json").write_text(json.dumps(out,indent=1))
