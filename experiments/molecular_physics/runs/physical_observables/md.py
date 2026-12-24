"""Long simulation with a trained model. WSL: python md.py SYSTEM MODEL SEED [ps]   (SYSTEM: ethanol aspirin ala3 E0 E1 E0toD)"""
import os
_data = os.environ.get("LGNN_DATA", "data")
import sys,json,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; R=H.parents[1]; sys.path.insert(0,str(R.parent/"identifiability"))
import molecular_lgnn as ml
def locate(s,m,k):
    D=f"{_data}/"
    if s in("ethanol","aspirin"): return R/f"runs/local_study/{s}/main/{m}_s{k}",D+f"md17_{s}.npz"
    if s=="ala3":  # same folders as paper_figs/common.py
        q={"M6":{"0":"md22_oracle_m6/s0/M6_s0","1":"md22_kaggle/ala3_tpu_float32/M6_s1","2":"md22_oracle_m6/s2/M6_s2"}[k]}.get(m) if m=="M6" else f"md22_oci/md22/{m}_s{k}"
        return R/"runs"/q,D+"md22_Ac-Ala3-NHMe.npz"
    T=R/"runs/ident_kaggle/trajectories"; c={"E0":"E0_H_species","E0toD":"E0_H_species","E1":"E1_D_species"}[s]
    return R/f"runs/ident_kaggle/20261208-225520/ident/float64/{c}/{m}_s{k}",T/("e1_d_nve.npz" if s=="E1" else "e0_h_nve.npz")
def load(s,m,k):
    run,path=locate(s,m,k); meta=json.loads((run/"config.json").read_text()); ml.enable_jax("float64")
    raw,z=ml.load_positions(str(path)); mt=ml.file_masses(str(path),z)
    assert list(z)==meta["species"]
    c=ml.Config(**{"graph_version":1,**meta["architecture"]}); ref=np.asarray(meta["reference_A"])
    mod=ml.MolecularModel(c,z,ref,meta["velocity_scales"],meta.get("feature_stats"),mt)
    return run,meta,raw,z,mt,mod,ml.load_weights(run/"best.npz",c,len(z)),ref
def bonds(z,ref):
    d=np.linalg.norm(ref[:,None]-ref[None],axis=-1); r={1:.31,6:.76,7:.71,8:.66}; q=np.array([r[int(x)] for x in z])
    return np.argwhere(np.triu(d<1.2*(q[:,None]+q[None]),1))
if __name__=="__main__":
    s,m,k=sys.argv[1:4]; WALL=s.endswith("wall"); tag=s; s=s.removesuffix("wall"); ps=float(sys.argv[4]) if len(sys.argv)>4 else 20.; t0=time.time()
    run,meta,raw,z,mt,mod,p,ref=load(s,m,k); jax,jnp=ml.jax,ml.jnp
    a,b=meta["split"][-1]; dt=meta["dt_fs"]; st=meta.get("velocity_stencil",2)
    te=raw[a:b]
    te=te-np.asarray(meta["offset_A"]) if meta.get("offset_A") is not None else ml.center(te,z,mt)
    S=np.linspace(st,len(te)-st-2,8).astype(int); q0,v0,_=ml.windows(te,S,1,dt,st)
    B=bonds(z,ref); L0=np.linalg.norm(ref[B[:,0]]-ref[B[:,1]],axis=-1)
    if m=="M3":
        M=np.asarray(jnp.diagonal(mod.mass_matrix(p,q0[0],v0[0]),axis1=-2,axis2=-1)).mean(-1); al=M[z==6].mean()/ml.MASSES[1]
        if s=="E0toD": M=np.where(z==1,M*2.014/1.008,M); v0=v0*np.where(z==1,(1.008/2.014)**.5,1.)[None,:,None]
        v0=v0-(M[:,None]*v0).sum(1,keepdims=True)/M.sum()
        wall=0.
        if WALL:
            from collapse import pairs
            Pw=pairs(len(z),B); tr=raw[:meta["split"][0][1]]; dm=np.min([np.linalg.norm(tr[i:i+4000,Pw[:,0]]-tr[i:i+4000,Pw[:,1]],axis=-1).min(0) for i in range(0,len(tr),4000)],0)
            wall=lambda r:.5*300*ml.KCAL*al*jnp.sum(jnp.maximum(dm-jnp.sqrt(((r[Pw[:,0]]-r[Pw[:,1]])**2).sum(-1)),0.)**2)
        V=(lambda r:mod.graph(p,r,jnp)+wall(r)) if WALL else (lambda r:mod.graph(p,r,jnp)); vg=jax.value_and_grad(V); sub=round(dt/.25); h=dt/sub; mi=1/M[:,None]
        def frame(c,_):
            def one(c,_):
                r,v,g=c; v=v-.5*h*g*mi; r=r+h*v; e,g=vg(r); v=v-.5*h*g*mi; return (r,v,g),e
            c,e=jax.lax.scan(one,c,None,length=sub); return c,(c[0],(e[-1]+.5*jnp.sum(M[:,None]*c[1]**2))/(ml.KCAL*al))
        c=(jnp.asarray(q0),jnp.asarray(v0),jax.vmap(jax.grad(V))(jnp.asarray(q0)))
    else:
        acc=lambda r,w:mod.acceleration(p,r,w); M=mt
        def frame(c,_):
            r,w=c; a1=acc(r,w);v2=w+.5*dt*a1;a2=acc(r+.5*dt*w,v2);v3=w+.5*dt*a2;a3=acc(r+.5*dt*v2,v3);v4=w+dt*a3;a4=acc(r+dt*v3,v4)
            c=(r+dt/6*(w+2*v2+2*v3+v4),w+dt/6*(a1+2*a2+2*a3+a4)); return c,(c[0],0.)
        c=(jnp.asarray(q0),jnp.asarray(v0))
    N=round(ps*1000/dt); C=1000; go=jax.jit(jax.vmap(lambda c:jax.lax.scan(frame,c,None,length=C)))
    X,En=[],[]; fail=np.full(8,np.nan)
    for i in range(0,N,C):
        c,(x,e)=go(c); x=np.asarray(x); X.append(x.astype(np.float32)); En.append(np.asarray(e))
        d=np.abs(np.linalg.norm(x[:,:,B[:,0]]-x[:,:,B[:,1]],axis=-1)-L0).max(-1); bad=~(d<=.5)
        for j in range(8):
            if np.isnan(fail[j]) and bad[j].any(): fail[j]=(i+bad[j].argmax()+1)*dt/1000
        if not np.isnan(fail).any(): break
        if i==0: print("first chunk",round(time.time()-t0,1),"s",flush=True)
    keep=m=="M3"
    np.savez(H/f"traj/{tag}_{m}_s{k}.npz",z=z,starts=S,fail_ps=fail,ps=ps,dt=dt,masses=M/(al if keep else 1),bonds=B,energy=np.concatenate(En,1) if keep else 0,R=np.concatenate(X,1) if keep else 0)
    print(tag,m,k,"fail_ps",fail,"seconds",round(time.time()-t0,1),flush=True)
