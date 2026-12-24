"""Post hoc (added after seeing kinetic-energy ratios >1): closest approach of atoms three or more bonds apart, and temperature with time."""
import json,numpy as np
from observables import REF,CFG,R,H
from observables import MASS
def pairs(n,B):
    d=np.full((n,n),99);d[range(n),range(n)]=0
    for a,b in B:d[a,b]=d[b,a]=1
    for k in range(n):d=np.minimum(d,d[:,k:k+1]+d[k:k+1])
    return np.argwhere(np.triu(d>=3,1))
def closest(X,P,z):
    o=np.empty(X.shape[:-2]); f=X.reshape(-1,*X.shape[-2:]); r=np.empty(len(f))
    for i in range(0,len(f),4000): r[i:i+4000]=np.linalg.norm(f[i:i+4000,P[:,0]]-f[i:i+4000,P[:,1]],axis=-1).min(1)
    return r.reshape(o.shape)
if __name__=="__main__":
    out={}
    for s in("ethanol","aspirin","ala3","E0","E1","E0toD","aspirinwall","ala3wall"):
        tg="E1" if s=="E0toD" else s.removesuffix("wall"); meta=json.loads((R/"runs"/CFG[tg]/"config.json").read_text()); sp=meta["split"]
        with np.load(REF[tg]) as d: raw=d["R"][:sp[-1][1]]; z=d["z"].astype(int); m=d["m"] if "m" in d.files else np.array([MASS[i] for i in z])
        F=sorted(H.glob(f"traj/{s}_M3_s*.npz")); P=pairs(len(z),np.load(F[0])["bonds"]); lo=closest(raw,P,z); dt=meta["dt_fs"]; thr=lo.min()-.3
        T=[];K=[]
        for g in F:
            X=np.load(g)["R"]; c=closest(X,P,z); bad=~(c>=thr); T.append([(b.argmax()+1)*dt/1000 if b.any() else None for b in bad])
            v=np.gradient(X.astype(float),dt,axis=1); k=(m[:,None]*v**2).sum((2,3)); n=round(1000/dt); K.append(k[:,:k.shape[1]//n*n].reshape(8,-1,n).mean(-1))
            pre=[k[j,:(k.shape[1] if T[-1][j] is None else round(T[-1][j]*1000/dt)-1)] for j in range(8)]; T[-1]=[T[-1],float(np.concatenate(pre).mean())]
        vr=np.gradient(raw[sp[-1][0]:],dt,axis=0); kr=(m[:,None]*vr**2).sum((1,2)).mean()
        t=[x[0] for x in T]; out[s]=dict(ref_min_A=float(lo.min()),threshold_A=float(thr),collapse_ps=t,K_before=[x[1]/kr for x in T]); al=[x for r in t for x in r]
        print(s,"ref closest",lo.min().round(2),"thr",thr.round(2),"collapsed",sum(x is not None for x in al),"/",len(al),"times",sorted(x for x in al if x is not None),"K before",np.round(out[s]["K_before"],3),"K ratio by ps",np.round(np.median(np.concatenate(K),0)/kr,2)[::3],flush=True)
    json.dump(out,open(H/"collapse.json","w"),indent=1)
