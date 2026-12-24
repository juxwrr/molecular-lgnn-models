import sys
from md import *
from collapse import pairs,closest
s,k=sys.argv[1:3]; run,meta,raw,z,mt,mod,p,ref=load(s,"M3",k); jax,jnp=ml.jax,ml.jnp
a,b=meta["split"][-1]; dt=meta["dt_fs"]; st=meta.get("velocity_stencil",2); te=ml.center(raw[a:b],z,mt); del raw
d=np.load(H/f"traj/{s}_M3_s{k}.npz"); S=d["starts"]; n=100
S=S[:7]
q0,v0,_=ml.windows(te,S,1,dt,st); go=jax.jit(jax.vmap(lambda r,w:mod.rollout(p,r,w,dt,200)[0])); x=np.asarray(go(q0,v0)); t=te[S[:,None]+np.arange(1,201)]
e=lambda y,i:np.sqrt(((y[:,i]-t[:,i])**2).sum(-1).mean()); X=d["R"][:7,:200]; ev=json.loads((run/"evaluation.json").read_text())
P=pairs(len(z),d["bonds"]);
print(s,k,"paper rollout vs mine max diff A at 100 steps",np.abs(x[:,99]-X[:,99]).max().round(4),"rmse100 rollout",e(x,99).round(3),"mine",e(X,99).round(3),"saved(500 win)",round(ev["rmse_K100_A"],3))
print("  closest approach by step 25,50,100,150,200: rollout",[closest(x[:,i:i+1],P,z).min().round(2) for i in(24,49,99,149,199)],"true",[closest(t[:,i:i+1],P,z).min().round(2) for i in(24,49,99,149,199)])
W=ml.random_starts(np.random.default_rng(3079),te,100,500,st//2)[:120]; q,v,_=ml.windows(te,W,1,dt,st); y=np.asarray(jax.jit(jax.vmap(lambda r,w:mod.rollout(p,r,w,dt,100)[0]))(q,v)); c=closest(y,P,z); tt=te[W[:,None]+np.arange(1,101)]
print("  of 120 paper test windows, fraction with an unphysical contact (<ref min-0.3) by step 16/50/100:",[(c[:,:i].min(1)<closest(te[::3],P,z).min()-.3).mean().round(2) for i in(16,50,100)],"rmse100",np.sqrt(((y-tt)**2).sum(-1).mean((0,2)))[99].round(3))
r=np.linalg.norm(X[:,:,P[:,0]]-X[:,:,P[:,1]],axis=-1); j=[np.unravel_index(r[i].argmin(),r[i].shape)[1] for i in range(7)]; print("  colliding pairs",[tuple(z[P[q]]) for q in j],"energy drift kJ in first 200",np.abs(d["energy"][:7,:200]-d["energy"][:7,:1]).max()*4.184)
# potential along a rigid pull of the first colliding pair
i0=j[0]; u,w=P[i0]; g=jax.jit(lambda r:mod.graph(p,r,jnp)); al=float(np.asarray(jnp.diagonal(mod.mass_matrix(p,q0[0],v0[0]),axis1=-2,axis2=-1)).mean(-1)[z==6].mean()/12.011)*ml.KCAL
xx=X[0]; dd=np.linalg.norm(xx[:,u]-xx[:,w],axis=-1); V=np.array([float(g(f)) for f in xx[::10].astype(float)])/al*4.184; print("  pair",z[[u,w]],"distance",dd[::10].round(2),"V kJ",(V-V[0]).round(0))
