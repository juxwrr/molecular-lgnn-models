"""Fraction of the paper's 500 test windows in which the original LGNN reaches an unphysical contact; and window RMSE with and without the wall."""
import sys
from md import *
from collapse import pairs,closest
s,ks=sys.argv[1],sys.argv[2].split(","); out={}
for k in ks:
    run,meta,raw,z,mt,mod,p,ref=load(s,"M3",k); jax,jnp=ml.jax,ml.jnp; a,b=meta["split"][-1]; dt=meta["dt_fs"]; st=meta.get("velocity_stencil",2); B=bonds(z,ref); P=pairs(len(z),B)
    te=ml.center(raw[a:b],z,mt); W=ml.random_starts(np.random.default_rng(3079),te,100,500,st//2); q,v,_=ml.windows(te,W,1,dt,st); thr=closest(raw[:b],P,z).min()-.3
    tr=raw[:meta["split"][0][1]]; dm=np.min([np.linalg.norm(tr[i:i+4000,P[:,0]]-tr[i:i+4000,P[:,1]],axis=-1).min(0) for i in range(0,len(tr),4000)],0); del raw,tr
    M=np.asarray(jnp.diagonal(mod.mass_matrix(p,q[0],v[0]),axis1=-2,axis2=-1)).mean(-1); al=M[z==6].mean()/12.011; mi=1/M[:,None]; h=.25; sub=round(dt/h); T=te[W[:,None]+np.arange(1,101)]; r_={}
    for name,kk in(("original",0.),("wall",300.)):
        V=lambda r:mod.graph(p,r,jnp)+.5*kk*ml.KCAL*al*jnp.sum(jnp.maximum(dm-jnp.sqrt(((r[P[:,0]]-r[P[:,1]])**2).sum(-1)),0.)**2); g=jax.grad(V)
        def fr(c,_):
            def one(c,_): r,v,f=c; v=v-.5*h*f*mi; r=r+h*v; f=g(r); return (r,v-.5*h*f*mi,f),None
            c,_=jax.lax.scan(one,c,None,length=sub); return c,c[0]
        go=jax.jit(lambda q,v:jax.lax.map(lambda c:jax.lax.scan(fr,(c[0],c[1],g(c[0])),None,length=100)[1],(q,v),batch_size=50)); y=np.asarray(go(q,v)); c=closest(y,P,z)
        e=np.sqrt(((y-T)**2).sum(-1).mean((0,2))); r_[name]=dict(contact=[float((c[:,:i].min(1)<thr).mean()) for i in(16,50,100)],rmse=[float(e[15]),float(e[99])])
    out[k]=r_; print(s,k,r_,"saved",json.loads((run/"evaluation.json").read_text())["rmse_K100_A"],flush=True)
    json.dump(out,open(H/f"windows_contact_{s}_{'_'.join(ks)}.json","w"))
