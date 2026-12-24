import sys,json,numpy as np
from md import *
s,k=sys.argv[1:3]; run,meta,raw,z,mt,mod,p,ref=load(s,"M6",k); jax,jnp=ml.jax,ml.jnp
a,b=meta["split"][-1]; dt=meta["dt_fs"]; st=meta.get("velocity_stencil",2); te=ml.center(raw[a:b],z,mt)
S=ml.random_starts(np.random.default_rng(3079),te,100,500,st//2)[:60]; q0,v0,_=ml.windows(te,S,1,dt,st)
x=np.asarray(jax.jit(jax.vmap(lambda r,w:mod.rollout(p,r,w,dt,100)[0]))(q0,v0)); t=te[S[:,None]+np.arange(1,101)]
e=np.sqrt(((x-t)**2).sum(-1).mean((0,2))); B=bonds(z,ref); L=lambda y:np.linalg.norm(y[:,:,B[:,0]]-y[:,:,B[:,1]],axis=-1); L0=np.linalg.norm(ref[B[:,0]]-ref[B[:,1]],axis=-1)
bad=(np.abs(L(x)-L0).max(-1)>.5); f=np.where(bad.any(1),bad.argmax(1)+1.,np.nan)*dt; ev=json.loads((run/"evaluation.json").read_text())
print(s,k,run.name,"rmse16/100 here",e[15].round(4),e[99].round(4),"saved",round(ev["rmse_K16_A"],4),round(ev["rmse_K100_A"],4),"| broken by 100 steps",bad.any(1).mean().round(2),"median fail fs",np.nanmedian(f),"| max true bond dev A",np.abs(L(t)-L0).max().round(3))
