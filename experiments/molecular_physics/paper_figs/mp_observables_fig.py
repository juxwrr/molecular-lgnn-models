"""Figure 5 of the Molecular Physics version: vibrational spectra, torsions and harmonic frequencies from the learned
Lagrangians (data: runs/physical_observables).  WSL: OMP_NUM_THREADS=2 python paper_figs/mp_observables_fig.py"""
import json
from pathlib import Path
import numpy as np
import ps_figs, pre_figs
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent.parent; D=R/"runs/physical_observables"
ps_figs.OUT=R/"Molecular_Physics"; ps_figs.NAMES["obs"]="figure5"
S=np.load(D/"spectra.npz"); H=json.loads((D/"harmonic.json").read_text()); RED,BLUE="#E31A1C","#0072B2"
k=np.hanning(7)[1:-1]; k/=k.sum(); sm=lambda y:np.convolve(y,k,"same")
fig,ax=plt.subplots(2,3,figsize=(ps_figs.WIDTH_IN,4.5),gridspec_kw=dict(left=.085,right=.995,top=.89,bottom=.09,hspace=.5,wspace=.36)); ax=ax.ravel()
def spec(a,s,ref,title,col=RED,rl="Reference"):
    f=S[ref+"_f"]; r=sm(S[ref+"_ref"]); M=np.array([sm(x) for x in S[s+"_model"]]); n=max(r[f>300].max(),M.mean(0)[f>300].max())
    a.fill_between(f,r/n,color="#C8C8C8",lw=0,label=rl); a.plot(f,r/n,color="#555555",lw=.6)
    a.fill_between(f,M.min(0)/n,M.max(0)/n,color=col,alpha=.3,lw=0); a.plot(f,M.mean(0)/n,color=col,lw=.9)
    a.set_xlim(0,4000); a.set_xticks([0,1000,2000,3000,4000]); a.set_ylim(0,1.12); a.set_yticks([0,.5,1]); a.set_title(title,pad=4); a.set_xlabel("Wavenumber (cm$^{-1}$)")
for a,s,t in zip(ax,("ethanol","aspirin","ala3"),("Ethanol","Aspirin, with wall","Ac-Ala3-NHMe, with wall")): spec(a,s if s=="ethanol" else s+"wall",s,t)
spec(ax[3],"E0toD","E1","Ethanol, D from H",BLUE)
ax[0].set_ylabel("Density of states (arb.)"); ax[3].set_ylabel("Density of states (arb.)")
C=np.load(D/"closest_ala3.npz"); a=ax[4]; x=C["t_ps"]*1000
for q,c in (("ref","#777777"),("original",RED),("wall","#1F9E89")):
    Y=C[q]*100; a.fill_between(x,Y.min(0),Y.max(0),color=c,alpha=.25,lw=0); a.plot(x,np.median(Y,0),color=c,lw=1.1)
a.set_xlim(0,300); a.set_xticks([0,100,200,300]); a.set_ylim(0,260); a.set_title("Ac-Ala3-NHMe contacts",pad=4); a.set_xlabel("Time (fs)"); a.set_ylabel("Closest contact (pm)",labelpad=2)
a.text(292,218,"Reference",color="#555555",ha="right",va="bottom"); a.text(292,156,"With wall",color="#157A69",ha="right",va="bottom"); a.text(8,28,"No wall",color=RED,ha="left",va="bottom")
a=ax[5]; eH,eD=(np.array(H["exact"][q])[6:] for q in "HD"); a.axhline(0,color="black",lw=.8)
for (e,key,c,mk,lab) in ((eH,"own",RED,"o","H"),(eD,"transfer_D",BLUE,"D","D from H")):
    V=np.array([np.array(H["runs"][f"E0_s{q}"][key]["freq"])[6:]-e for q in range(4)])
    a.plot(np.tile(e,(4,1)).ravel(),V.ravel(),mk,ms=3.2,mfc=c,mec="none",alpha=.75,label=lab)
a.set_xlim(0,4000); a.set_xticks([0,1000,2000,3000,4000]); a.set_xlabel("Exact wavenumber (cm$^{-1}$)"); a.set_ylabel("Error (cm$^{-1}$)",labelpad=-3); a.set_title("Harmonic modes",pad=4); a.legend(loc="lower right",frameon=False,fontsize=8,handletextpad=.1)
for a,l in zip(ax,"abcdef"): pre_figs.label(a,l,x=-.2)
h=[plt.Rectangle((0,0),1,1,color="#C8C8C8"),plt.Line2D([],[],color=RED,lw=1.4),plt.Line2D([],[],color=BLUE,lw=1.4)]
fig.legend(h,["Reference trajectory","Angle-aware LGNN","Angle-aware LGNN, H mass doubled after training"],loc="upper center",ncol=3,fontsize=8.5,frameon=True,fancybox=False,edgecolor="black",bbox_to_anchor=(.54,1.0))
ps_figs.save(fig,"obs")
