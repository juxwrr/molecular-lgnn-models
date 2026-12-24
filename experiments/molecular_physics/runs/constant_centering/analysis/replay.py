"""Replay the 500 test windows of one constant-centring run (as paper_figs/regen.py does for the main runs).
  WSL: python replay.py ethanol 0"""
import os
_data = os.environ.get("LGNN_DATA", "data")
import json,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; ROOT=H.parents[2]; sys.path.insert(0,str(ROOT.parent/"identifiability"))
import molecular_lgnn as ml
s,k=sys.argv[1:]; run=H.parent/s/f"M3_s{k}"; meta=json.loads((run/"config.json").read_text())
ml.enable_jax("float64"); jax,jnp=ml.jax,ml.jnp
path=f"{_data}/md17_{s}.npz"; raw,z=ml.load_positions(path); a,b=meta["split"][-1]; dt=meta["dt_fs"]
assert list(z)==meta["species"] and len(raw)==b
test=raw[a:b]-np.asarray(meta["offset_A"]); m=ml.file_masses(path,z)
model=ml.MolecularModel(ml.Config(**{"graph_version":1,**meta["architecture"]}),z,np.asarray(meta["reference_A"]),meta["velocity_scales"],meta.get("feature_stats"),m)
p=ml.load_weights(run/"best.npz",model.c if hasattr(model,"c") else ml.Config(**{"graph_version":1,**meta["architecture"]}),len(z))
st=meta["velocity_stencil"]; starts=ml.random_starts(np.random.default_rng(3079),test,100,500,st//2); q0,v0,_=ml.windows(test,starts,1,dt,st)
f=jax.jit(lambda r,w:model.rollout(p,r,w,dt,100)[0]); pos=np.array([np.asarray(f(r,w)) for r,w in zip(q0,v0)])
true=test[starts[:,None]+np.arange(1,101)]; mse=((pos-true)**2).sum(-1).mean(-1)
def ob(r,w):
    h=model.mass_matrix(p,r,w); return jax.grad(lambda x:model.lagrangian(p,x,w,jnp))(r),jnp.diagonal(h,axis1=-2,axis2=-1).reshape(-1,3).mean(-1)
F,M=(np.asarray(x) for x in zip(*(jax.jit(ob)(r,w) for r,w in zip(q0,v0)))) if False else (lambda g:(np.asarray(x) for x in zip(*(g(r,w) for r,w in zip(q0,v0)))))(jax.jit(ob))
al=M[:,z==6].mean()/ml.MASSES[1]; F=F/(ml.KCAL*al); T=np.load(path)["F"][starts+a]
cos=(F*T).sum(-1)/(np.linalg.norm(F,axis=-1)*np.linalg.norm(T,axis=-1)); e=json.loads((run/"evaluation.json").read_text()); r=np.sqrt(mse.mean(0))
print(s,k,"max |replay - saved|",max(abs(r[15]-e["rmse_K16_A"]),abs(r[99]-e["rmse_K100_A"]),abs(cos.mean()-e["force_cosine"]),abs(np.abs(F-T).mean()-e["force_component_MAE_kcal_mol_A"])),"net force max",np.abs(F.sum(1)).max(),flush=True)
np.savez_compressed(H/"windows"/f"{s}_s{k}.npz",z=z,starts=starts,mse=mse,pred_forces=F,true_forces=T,cos_atom=cos,masses=M/al)
