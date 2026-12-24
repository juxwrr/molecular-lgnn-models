"""Model-free forces at coarser frame spacing: true mass x central second difference of every w-th frame, against the published DFT forces
on the 500 test start frames used for every model. WSL: python fd_stride.py ethanol|aspirin|ala3"""
import os
_data = os.environ.get("LGNN_DATA", "data")
import sys,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; R=H.parents[1]; sys.path.insert(0,str(R.parent/"identifiability")); import molecular_lgnn as ml
s=sys.argv[1]; f,dt=dict(ethanol=("md17_ethanol",.5),aspirin=("md17_aspirin",.5),ala3=("md22_Ac-Ala3-NHMe",1.))[s]
with np.load(f"{_data}/{f}.npz") as d: X=np.asarray(d["R"],float); F=np.asarray(d["F"],float); z=(d["z"] if d["z"].ndim==1 else d["z"][0]).astype(int)
a,b=ml.bounds(len(X),1000)[2]; i=a+ml.random_starts(np.random.default_rng(3079),X[a:b],100,500,2); m=ml.MASSES[ml.species(z)][:,None]; out={}
for w in (1,2,3,4,6,8,10,20):
    j=i[(i-w>=0)&(i+w<len(X))]; P=m*(X[j+w]-2*X[j]+X[j-w])/(w*dt)**2/ml.KCAL; T=F[j]
    c=((P*T).sum(-1)/(np.linalg.norm(P,axis=-1)*np.linalg.norm(T,axis=-1)+1e-30)).mean(); out[w*dt]=dict(cosine=float(c),MAE_kJ_mol_nm=float(np.abs(P-T).mean()*41.84),rel_rmse=float(np.sqrt(((P-T)**2).mean()/(T**2).mean())))
print(s,{k:[round(x,3) for x in v.values()] for k,v in out.items()}); (H/f"fd_{s}.json").write_text(json.dumps(out,indent=1))
