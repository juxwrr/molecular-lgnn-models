"""Figure 6 of the Molecular Physics version: (a) force error and (b) mass error of the angle-aware LGNN against the spacing of the frames it was trained on, with the finite-difference force at the same spacing;
(c) force error by element for aspirin models trained on positions and on forces.  Data: runs/revision_runs, runs/coarse_forces.
WSL: OMP_NUM_THREADS=2 python paper_figs/mp_spacing_fig.py [OUT_DIR]   (the per-seed figure becomes figure7)"""
import json, sys
from pathlib import Path
import numpy as np
import ps_figs, pre_figs
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent.parent; D=R/"runs/revision_runs"
ps_figs.OUT=Path(sys.argv[1]) if len(sys.argv)>1 else R/"Molecular_Physics"; ps_figs.NAMES["spacing"]="figure6"
RED,BLUE,GREY="#E31A1C","#0072B2","#333333"
ev=lambda p:json.loads((p/"evaluation.json").read_text())
runs={.5:[R/f"runs/constant_centering/ethanol/M3_s{k}" for k in range(3)],**{w/2:[D/f"ethanol/stride{w}_s{k}" for k in range(3)] for w in (2,4,8)}}
E={x:[ev(p) for p in v if (p/"evaluation.json").exists()] for x,v in runs.items()}; print({x:len(v) for x,v in E.items()})
fd=json.loads((R/"runs/coarse_forces/fd_ethanol.json").read_text()); xs=[.5,1,2,4]
fig,ax=plt.subplots(1,3,figsize=(ps_figs.WIDTH_IN,2.35),gridspec_kw=dict(left=.085,right=.995,top=.87,bottom=.2,wspace=.42))
def xaxis(a):
    a.set_xscale("log",base=2); a.set_xticks(xs); a.set_xticklabels(["0.5","1","2","4"]); a.set_xlim(.4,5); a.set_xlabel("Frame spacing (fs)")
a=ax[0]; f=[fd[f"{x:.1f}"]["MAE_kJ_mol_nm"] for x in xs]; a.plot(xs,f,"^-",color=GREY,ms=4.5,lw=1.1,label="Finite difference")
M=lambda x:[e["force_component_MAE_kcal_mol_A"]*41.84 for e in E[x]]
a.plot(xs,[np.mean(M(x)) for x in xs],"-",color=RED,lw=1.1); [a.plot([x]*len(M(x)),M(x),"o",color=RED,ms=4.5,mec="white",mew=.4,label="LGNN" if x==.5 else None) for x in xs]
xaxis(a); a.set_ylim(0,320); a.set_yticks([0,100,200,300]); a.set_ylabel("Force MAE (kJ mol$^{-1}$ nm$^{-1}$)",labelpad=2); a.set_title("Ethanol, forces",pad=4); a.legend(loc="lower right",frameon=False,fontsize=8,handlelength=1.4,borderaxespad=.2)
a=ax[1]; a.axhspan(-10,10,color="#EDEDED",lw=0); a.axhline(0,color="black",lw=.8)
for z,c,mk,n,t,d in (("1",BLUE,"o","H",1.008,.955),("8",RED,"s","O",15.999,1.045)):
    P=lambda x:[100*(e["mass_amu"][z]/t-1) for e in E[x]]
    a.plot([x*d for x in xs],[np.mean(P(x)) for x in xs],"-",color=c,lw=.9); [a.plot([x*d]*len(P(x)),P(x),mk,color=c,ms=4.2,mec="white",mew=.4,label=n if x==.5 else None) for x in xs]
xaxis(a); a.set_ylim(-12,12); a.set_yticks([-10,-5,0,5,10]); a.set_ylabel("Mass error (%)",labelpad=0); a.set_title("Ethanol, masses",pad=4); a.legend(loc="lower right",bbox_to_anchor=(1,.1),frameon=False,fontsize=8,handletextpad=.1,ncol=2,columnspacing=.8,borderaxespad=.2)
a=ax[2]; J=json.loads((D/"element_errors_aspirin.json").read_text())
for n,c,h,t,d in (("positions",RED,None,"Positions",-.2),("forces",BLUE,"////","Forces",.2)):
    V=np.array([[J[f"{n}_s{k}"][f"MAE_{z}"] for z in (1,6,8)] for k in range(3)]); a.bar(np.arange(3)+d,V.mean(0),.36,color=c,alpha=.85,hatch=h,edgecolor="white",lw=.6,label=t); a.plot(np.tile(np.arange(3)+d,(3,1)).ravel(),V.ravel(),"_",color="black",ms=5,mew=.8)
a.set_xticks(range(3)); a.set_xticklabels(["H","C","O"]); a.set_ylim(0,420); a.set_yticks([0,100,200,300]); a.set_ylabel("Force MAE (kJ mol$^{-1}$ nm$^{-1}$)",labelpad=2); a.set_title("Aspirin, trained on",pad=4); a.legend(loc="upper left",frameon=False,fontsize=8,ncol=2,handlelength=1.2,columnspacing=.9,borderaxespad=.2)
for a,l in zip(ax,"abc"): pre_figs.label(a,l,x=-.24)
ps_figs.save(fig,"spacing")
