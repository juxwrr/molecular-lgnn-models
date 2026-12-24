"""Static centre-of-mass fit: relative masses from positions only, with no time order, velocity, acceleration, force or network.

If the centre of mass is fixed, sum_s m_s S_s(t) = c for every frame t, where S_s is the summed position of the atoms of species s and c a constant vector.
With m_C = 12.011 fixed this is linear least squares for the other masses and c. Frames are used in random order.
A second version adds a term linear in time (a uniformly moving centre of mass), which needs the frame times but still no dynamics.
WSL: python static_fit.py NAME   (ethanol aspirin ala3 e0_h_nve e1_d_nve e3_gamma_1e-6 ...) -> NAME.json"""
import os
_data = os.environ.get("LGNN_DATA", "data")
import sys,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; R=H.parents[1]; M={1:1.008,6:12.011,7:14.007,8:15.999}; MC=12.011
OLD={1:1.00794*12.011/12.0107,7:14.0067*12.011/12.0107,8:15.9994*12.011/12.0107}  # older standard weights, carbon rescaled to 12.011
name=sys.argv[1]; dft={"ethanol":("md17_ethanol",.5),"aspirin":("md17_aspirin",.5),"ala3":("md22_Ac-Ala3-NHMe",1.)}
path=Path(f"{_data}/{dft[name][0]}.npz") if name in dft else R/f"runs/revision_runs/trajectories/{name}.npz"
with np.load(path) as d:
    X=np.asarray(d["R"],float); z=(d["z"] if d["z"].ndim==1 else d["z"][0]).astype(int); m=np.asarray(d["m"],float) if "m" in d.files else np.array([M[i] for i in z])
dt=dft[name][1] if name in dft else .5
n=int(.7*(len(X)-2000)); X=X[:n]; el=[k for k in sorted(set(z.tolist())) if k!=6]; true=np.array([m[z==k].mean() for k in el])
S={k:X[:,z==k].sum(1) for k in set(z.tolist())}; com=(X*m[:,None]).sum(1)/m.sum()
def fit(i,linear=False):
    t=(i-i.mean())/n; B=[np.ones(len(i))]+([t] if linear else [])
    Q,_=np.linalg.qr(np.stack(B,1)); pr=lambda y:(y-Q@(Q.T@y)).ravel()
    A=np.stack([pr(S[k][i]) for k in el],1); return np.linalg.lstsq(A,-MC*pr(S[6][i]),rcond=None)[0]
rng=np.random.default_rng(0); err=lambda w,t=true:(100*(np.asarray(w)/t-1)).tolist()
out=dict(name=name,training_frames=n,elements=el,true_Da=true.tolist(),com_rms_motion_pm=float(100*np.sqrt(((com-com.mean(0))**2).sum(1).mean())),com_max_motion_pm=float(100*np.linalg.norm(com-com.mean(0),axis=1).max()))
full=fit(np.arange(n)); out["all_frames"]=dict(masses_Da=full.tolist(),error_pct=err(full),error_with_linear_drift_pct=err(fit(np.arange(n),True)))
if name in dft: out["all_frames"]["error_vs_older_weights_pct"]=err(full,np.array([OLD[k] for k in el]))
for q in (5,10,20,100,1000):
    E=np.array([err(fit(rng.permutation(n)[:q])) for _ in range(200)]); L=np.array([err(fit(rng.permutation(n)[:q],True)) for _ in range(200)]) if q>5 else None
    out[f"random_{q}"]=dict(draws=200,largest_error_pct_median=float(np.median(np.abs(E).max(1))),largest_error_pct_max=float(np.abs(E).max()),linear_drift_median=None if L is None else float(np.median(np.abs(L).max(1))),linear_drift_max=None if L is None else float(np.abs(L).max()))
# the same frames after each has been centred on its unweighted mean position (as after a structural alignment)
Y=X-X.mean(1,keepdims=True); S={k:Y[:,z==k].sum(1) for k in S}; w=fit(np.arange(n)); out["after_equal_weight_centring_Da"]=w.tolist()
(H/f"{name}.json").write_text(json.dumps(out,indent=1)); print(json.dumps(out))
