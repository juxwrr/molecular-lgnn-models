"""Do the published frames obey m_i a_i = F_i + c(t) m_i v_i (global thermostat) with the true masses?
Training blocks as published (no centring by us). F = published DFT forces. WSL: python thermostat_check.py ethanol|aspirin|ala3"""
import os
_data = os.environ.get("LGNN_DATA", "data")
import sys,json
from pathlib import Path
import numpy as np
M={1:1.008,6:12.011,7:14.007,8:15.999};K=4.184e-4
s=sys.argv[1];f,dt,n={"ethanol":("md17_ethanol",.5,387164),"aspirin":("md17_aspirin",.5,146833),"ala3":("md22_Ac-Ala3-NHMe",1.,58176)}[s]
d=np.load(f"{_data}/{f}.npz");X=np.asarray(d["R"][:n],float);F=np.asarray(d["F"][:n],float)*K;z=d["z"].astype(int);els=sorted(set(z.tolist()))
a=(X[2:]-2*X[1:-1]+X[:-2])/dt**2;v=(X[2:]-X[:-2])/(2*dt);F=F[1:-1]
def fitc(m):  # least squares per frame, weights 1/m
    mm=m[None,:,None];return ((mm*a-F)*v).sum((1,2))/(mm*v*v).sum((1,2))
rms=lambda x:float(np.sqrt((x**2).mean()))
mt=np.array([M[k] for k in z]);c=fitc(mt);r0=mt[None,:,None]*a-F;r1=r0-c[:,None,None]*mt[None,:,None]*v
o=dict(system=s,frames=n,rel_resid_no_thermostat=rms(r0)/rms(F),rel_resid_with_c=rms(r1)/rms(F),explained=1-float((r1**2).sum()/(r0**2).sum()),c_mean=float(c.mean()),c_sd=float(c.std()))
# masses per element from the per-atom equation, c(t) unknown, start: every atom 5 amu; total momentum balance never used
m=np.full(len(z),5.)
for it in range(3000):
    c=fitc(m);b=a-c[:,None,None]*v;new=m.copy()
    for k in els:
        i=z==k;new[i]=(F[:,i]*b[:,i]).sum()/(b[:,i]**2).sum()
    if np.abs(new-m).max()<1e-9:break
    m=new
o["fit_iterations"]=it;o["masses_from_eom"]={k:float(m[z==k][0]) for k in els};o["error_pct"]={k:100*(o["masses_from_eom"][k]/M[k]-1) for k in els}
C=rms(12.011*a[:,z==6].sum(1));o["net_DFT_force_over_carbon"]=rms(F.sum(1))/C;o["net_ma_over_carbon"]=rms((mt[None,:,None]*a).sum(1))/C
o["common_accel_left_over_rms_accel"]=rms(r1.sum(1)/mt.sum())/rms(a)
# masses the balance would give if the centre of mass had followed the published net force
B=a+(F.sum(1)/mt.sum())[:,None,:]-0;oth=[k for k in els if k!=6];Q=np.stack([B[:,z==k].sum(1).ravel() for k in oth],1);w=np.linalg.lstsq(Q,-12.011*B[:,z==6].sum(1).ravel(),rcond=None)[0]
o["balance_error_pct_if_not_recentred"]={k:float(100*(x/M[k]-1)) for k,x in zip(oth,w)}
print(json.dumps(o));(Path(__file__).resolve().parent/f"thermostat_check_{s}.json").write_text(json.dumps(o,indent=1))
