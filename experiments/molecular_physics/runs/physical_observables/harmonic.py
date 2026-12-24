"""Harmonic frequencies of MMFF94 ethanol (trans minimum): learned Lagrangian vs exact. WSL: python harmonic.py"""
import json,numpy as np
from md import *
import synthetic_md as sm
from scipy.optimize import minimize
CM=1e15/(2*np.pi*2.99792458e10); z=sm.ETHANOL_Z; mol=sm.molecule(z,sm.ETHANOL_R0); sim=sm.Simulation(mol,sm.isotope_masses(mol,z,"none"),500.,.5,2)
f=lambda x:(lambda F,E:(E,-F.ravel()))(*sim.evaluate(x.reshape(-1,3)))
r=minimize(f,sm.ETHANOL_R0.ravel(),jac=True,method="BFGS",options=dict(gtol=1e-7,maxiter=5000)); X=r.x
def fd(g,x,h=1e-4):
    H=np.array([(g(x+h*e)-g(x-h*e))/(2*h) for e in np.eye(len(x))]); return (H+H.T)/2
def freq(H,m,U=False):
    s=np.repeat(m,3)**-.5; w,u=np.linalg.eigh(H*s[:,None]*s[None]); q=np.sign(w)*np.sqrt(abs(w))*CM; return (q,u) if U else q
HX=fd(lambda x:f(x)[1],X)*ml.KCAL; m0=sim.m[:,0]; mD=sm.isotope_masses(mol,z,"all-H"); mOD=sm.isotope_masses(mol,z,"OH")
ex={"H":freq(HX,m0),"D":freq(HX,mD),"OD":freq(HX,mOD)}; dih=lambda x,a,b,c,d:(lambda p:np.degrees(np.arctan2(np.dot(np.cross(np.cross(p[0],p[1]),np.cross(p[1],p[2])),p[1]/np.linalg.norm(p[1])),np.dot(np.cross(p[0],p[1]),np.cross(p[1],p[2])))))(np.diff(x.reshape(-1,3)[[a,b,c,d]],axis=0))
out={"exact":{k:v.tolist() for k,v in ex.items()},"gmax":float(abs(r.jac).max()),"dihedral_CCOH":float(dih(X,1,0,2,8)),"runs":{}}
print("exact H",ex["H"].round(1),out["dihedral_CCOH"]); jax=None
for s,ks,tgt in(("E0",range(4),"H"),("E1",range(3),"D")):
    for k in ks:
        run,meta,raw,_,mt,mod,p,ref=load(s,"M3",str(k)); del raw; jax,jnp=ml.jax,ml.jnp; off=np.asarray(meta["offset_A"])
        M=np.asarray(jnp.diagonal(mod.mass_matrix(p,ref,np.zeros_like(ref)+1e-4),axis1=-2,axis2=-1)).mean(-1); al=M[z==6].mean()/12.011
        V=jax.jit(jax.value_and_grad(lambda x:mod.graph(p,x.reshape(-1,3),jnp)/(al*ml.KCAL))); hs=jax.jit(jax.hessian(lambda x:mod.graph(p,x.reshape(-1,3),jnp)/al))
        q=minimize(lambda x:tuple(np.asarray(a,float) for a in V(x)),X-np.tile(off,9),jac=True,method="BFGS",options=dict(gtol=1e-6,maxiter=5000)); HL=np.asarray(hs(q.x)); m=M/al
        def st(w,e): d=w[6:]-e[6:]; return dict(MAE=float(abs(d).mean()),max=float(abs(d).max()),mean=float(d.mean()),rel=float((abs(d)/e[6:]).mean()),freq=w.tolist())
        o={"gmax":float(abs(q.jac).max()),"dihedral":float(dih(q.x,1,0,2,8)),"own":st(freq(HL,m),ex[tgt]),"own_true_mass":st(freq(HL,mt),ex[tgt])}
        if s=="E0": o["transfer_D"]=st(freq(HL,np.where(z==1,m*2.014/1.008,m)),ex["D"]); o["transfer_OD"]=st(freq(HL,np.where(np.arange(9)==8,m*2.014/1.008,m)),ex["OD"])
        out["runs"][f"{s}_s{k}"]=o; print(s,k,"g",o["gmax"],"dih",round(o["dihedral"],1),{a:(round(b["MAE"],1),round(b["max"],1),round(b["rel"]*100,2)) for a,b in o.items() if isinstance(b,dict)},"zero modes",np.round(o["own"]["freq"][:7],2),flush=True)
json.dump(out,open(H/"harmonic.json","w"),indent=1)
