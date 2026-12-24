"""Spectra, structure, stability and energy drift. WSL or Windows: python observables.py -> observables.json, spectra.npz"""
import os
_data = os.environ.get("LGNN_DATA", "data")
import json,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; R=H.parents[1]; W=sys.platform=="win32"
T=R/"runs/ident_kaggle/trajectories"; D=Path(f"{_data}")
REF={"ethanol":D/"md17_ethanol.npz","aspirin":D/"md17_aspirin.npz","ala3":D/"md22_Ac-Ala3-NHMe.npz","E0":T/"e0_h_nve.npz","E1":T/"e1_d_nve.npz"}
CFG={"ethanol":"local_study/ethanol/main/M3_s0","aspirin":"local_study/aspirin/main/M3_s0","ala3":"md22_oci/md22/M3_s0","E0":"ident_kaggle/20261208-225520/ident/float64/E0_H_species/M3_s0","E1":"ident_kaggle/20261208-225520/ident/float64/E1_D_species/M3_s0"}
MASS={1:1.008,6:12.011,7:14.007,8:15.999}; C=2.99792458e-5
def vdos(X,m,dt):  # X list of (T,N,3)
    n=round(4000/dt); w=np.hanning(n)[:,None,None]; s=0; c=0
    for x in X:
        v=np.gradient(np.asarray(x,float),dt,axis=0)[1:-1]; v=v-(m[:,None]*v).sum(1,keepdims=True)/m.sum()
        for i in range(0,len(v)-n+1,n//2): s=s+(np.abs(np.fft.rfft(v[i:i+n]*w,axis=0))**2*m[:,None]).sum((1,2)); c+=1
    f=np.fft.rfftfreq(n,dt)/C; k=f<=4000; s=s[k]/c; return f[k],s/s.sum()
smooth=lambda s,k=5:np.convolve(s,np.hanning(k+2)[1:-1]/np.hanning(k+2)[1:-1].sum(),"same")
ov=lambda p,q:float(np.minimum(p/p.sum(),q/q.sum()).sum())
def dih(x,q):
    a,b,c,d=(x[:,i] for i in q); u,v,w=b-a,c-b,d-c; n1,n2=np.cross(u,v),np.cross(v,w)
    return np.degrees(np.arctan2((np.cross(n1,n2)*v).sum(-1)/np.linalg.norm(v,axis=-1),(n1*n2).sum(-1)))
def tors(z,B):
    nb={i:set() for i in range(len(z))}
    for a,b in B: nb[a].add(b); nb[b].add(a)
    o=[]
    for a,b in B:  # one torsion per rotatable or ring bond between heavy atoms; heavy ends preferred, O-H allowed
        if z[a]==1 or z[b]==1: continue
        P=sorted(nb[a]-{b},key=lambda i:(-z[i],i)); Q=sorted(nb[b]-{a},key=lambda i:(-z[i],i))
        if P and Q and (z[P[0]]>1) and (z[Q[0]]>1 or z[b]==8 or z[b]==7): o.append((P[0],a,b,Q[0]))
        elif P and Q and z[Q[0]]>1 and z[a]==8: o.append((P[0],a,b,Q[0]))
    return o
bl=lambda x,B:np.linalg.norm(x[:,B[:,0]]-x[:,B[:,1]],axis=-1)
hist=lambda t:np.histogram(t,np.arange(-180,181,10))[0]+0.
def cen(f,s,lo,hi): k=(f>=lo)&(f<=hi); return float((f[k]*s[k]).sum()/s[k].sum())
def main():
    out={};sp={}
    for s in ("ethanol","aspirin","ala3","E0","E1","E0toD","aspirinwall","ala3wall"):
        tgt="E1" if s=="E0toD" else s.removesuffix("wall"); meta=json.loads((R/"runs"/CFG[tgt]/"config.json").read_text()); a,b=meta["split"][-1]; dt=meta["dt_fs"]
        with np.load(REF[tgt]) as d: raw=d["R"][a:b]; z=d["z"].astype(int); m=d["m"] if "m" in d.files else np.array([MASS[i] for i in z])
        F=sorted(H.glob(f"traj/{s}_M3_s*.npz")); win=(1800,2900) if tgt=="E1" else (2500,4000)
        B=np.load(F[0])["bonds"]; Q=tors(z,B); el={1:"D" if tgt=="E1" else "H",6:"C",7:"N",8:"O"}
        ty=["-".join(sorted((el[z[i]],el[z[j]]))) for i,j in B]; h=len(raw)//2
        f,ref=vdos([raw],m,dt); r1,r2=vdos([raw[:h]],m,dt)[1],vdos([raw[h:]],m,dt)[1]; Lr=bl(raw,B); tr=[dih(raw,q) for q in Q]
        o=out[s]={"ref":dict(ps=len(raw)*dt/1000,vdos_half_overlap=ov(smooth(r1),smooth(r2)),XH=cen(f,ref,*win),torsion_half_overlap=float(np.mean([ov(hist(t[:h]),hist(t[h:])) for t in tr])),bonds={t:[float(Lr[:,[i for i,x in enumerate(ty) if x==t]].mean()*100),float(np.mean([Lr[:,i].std() for i,x in enumerate(ty) if x==t])*100)] for t in sorted(set(ty))}),"torsions":[[int(i) for i in q] for q in Q],"runs":{}}
        sp[s+"_f"]=f; sp[s+"_ref"]=ref; S=[]; TH=[]
        for g in F:
            d=np.load(g); X=d["R"]; ok=np.isnan(d["fail_ps"]); E=d["energy"]; k=round(1000/dt); X=X[ok]
            if not ok.any(): continue
            _,q=vdos(list(X),m,dt); S.append(q); Y=X.reshape(-1,*X.shape[2:]); L=bl(Y,B); t=[hist(dih(Y,u)) for u in Q]; TH.append(t)
            kin=lambda x:(m[:,None]*np.gradient(np.asarray(x,float),dt,axis=0)**2).sum((1,2)).mean()
            o["runs"][g.stem[-2:]]=dict(unstable=int((~ok).sum()),overlap=ov(smooth(q),smooth(ref)),XH=cen(f,q,*win),drift_kJ=float(np.abs(E[ok][:,-k:].mean(1)-E[ok][:,:k].mean(1)).max()*4.184),
              torsion=float(np.mean([ov(a_,hist(b_)) for a_,b_ in zip(t,tr)])),torsion_each=[ov(a_,hist(b_)) for a_,b_ in zip(t,tr)],kinetic_ratio=float(np.mean([kin(x) for x in X])/kin(raw)),
              bonds={u:[float(L[:,[i for i,x in enumerate(ty) if x==u]].mean()*100),float(np.mean([L[:,i].std() for i,x in enumerate(ty) if x==u])*100)] for u in sorted(set(ty))})
        sp[s+"_model"]=np.array(S); sp[s+"_tors_ref"]=np.array([hist(t) for t in tr]); sp[s+"_tors_model"]=np.array(TH)
        ms=lambda k:"%.3f ± %.3f"%(np.mean([v[k] for v in o["runs"].values()]),np.std([v[k] for v in o["runs"].values()],ddof=1))
        print(s,len(F),"runs, unstable",sum(v["unstable"] for v in o["runs"].values()),"| VDOS",ms("overlap"),"noise",round(o["ref"]["vdos_half_overlap"],3),"| XH",ms("XH"),"ref",round(o["ref"]["XH"],1),"| tors",ms("torsion"),"noise",round(o["ref"]["torsion_half_overlap"],3),"| drift max",max(v["drift_kJ"] for v in o["runs"].values()),"| K ratio",ms("kinetic_ratio"))
        for u,v in o["ref"]["bonds"].items(): print("   ",u,np.round(v,2),"model",np.round(np.mean([r["bonds"][u] for r in o["runs"].values()],0),2))
        del raw
    json.dump(out,open(H/"observables.json","w"),indent=1); np.savez_compressed(H/"spectra.npz",**sp)
if __name__=="__main__": main()
