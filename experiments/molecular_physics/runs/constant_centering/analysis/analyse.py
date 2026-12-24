"""Statistics for PLAN.md. WSL: python analyse.py  -> prints and writes results.json"""
import json,itertools
from pathlib import Path
import numpy as np, scipy
from scipy import stats
H=Path(__file__).resolve().parent; R=H.parents[1]; T={"1":1.008,"8":15.999}; S=("ethanol","aspirin"); out={}
def ev(s,new,i): return json.loads(((R/"constant_centering"/s if new else R/"local_study"/s/"main")/f"M3_s{i}"/"evaluation.json").read_text())
get={"mass H":lambda e:e["mass_amu"]["1"],"mass O":lambda e:e["mass_amu"]["8"],"force cosine":lambda e:e["force_cosine"],
 "force MAE":lambda e:e["force_component_MAE_kcal_mol_A"],"RMSE 16":lambda e:e["rmse_K16_A"],"RMSE 100":lambda e:e["rmse_K100_A"],"energy R2":lambda e:e["static_potential_offset_R2"]}
margin={"mass H":.01,"mass O":.01,"force cosine":.005,"force MAE":.05,"RMSE 16":.05,"RMSE 100":.05,"energy R2":.02}; absd={"force cosine","energy R2"}
def holm(p):
    p=np.asarray(p);o=np.argsort(p);a=np.empty(len(p));r=0
    for k,i in enumerate(o): r=max(r,min(1,(len(p)-k)*p[i]));a[i]=r
    return a
rows=[]
for s in S:
    for n,g in get.items():
        x=np.array([g(ev(s,0,i)) for i in range(3)]);y=np.array([g(ev(s,1,i)) for i in range(3)])
        d=y-x if n in absd else np.log(y/x); lo,hi=(-margin[n],margin[n]) if n in absd else (np.log(1-margin[n]),np.log(1+margin[n]))
        m,se=d.mean(),d.std(ddof=1)/3**.5; t=stats.t(2)
        p=max(t.sf((m-lo)/se),t.cdf((m-hi)/se)); f=(lambda v:v) if n in absd else (lambda v:100*(np.exp(v)-1))
        ci=lambda q:[float(f(m-t.ppf(q)*se)),float(f(m+t.ppf(q)*se))]
        flips=[abs((d*np.array(q)).mean())>=abs(m)-1e-15 for q in itertools.product((1,-1),repeat=3)]
        rows.append(dict(system=s,outcome=n,old=x.tolist(),new=y.tolist(),old_mean=x.mean(),new_mean=y.mean(),old_sd=x.std(ddof=1),new_sd=y.std(ddof=1),
          pair=[float(f(v)) for v in d],diff=float(f(m)),ci90=ci(.95),ci95=ci(.975),p_tost=float(p),t=float(m/se),p_diff=float(2*t.sf(abs(m/se))),p_exact=float(np.mean(flips)),
          sd_pair_over_seed_sd=float(d.std(ddof=1)/((x if n in absd else np.log(x)).std(ddof=1)))))
for fam in (("mass H","mass O"),tuple(k for k in get if not k.startswith("mass"))):
    I=[r for r in rows if r["outcome"] in fam]
    for r,a,b in zip(I,holm([r["p_tost"] for r in I]),holm([r["p_diff"] for r in I])): r["p_tost_holm"],r["p_diff_holm"]=float(a),float(b)
print("scipy",scipy.__version__,"numpy",np.__version__)
for r in rows: print(f"{r['system']:8}{r['outcome']:13} old {r['old_mean']:.4f}({r['old_sd']:.4f}) new {r['new_mean']:.4f}({r['new_sd']:.4f}) pairs {np.round(r['pair'],3)} diff {r['diff']:+.3f} 90% [{r['ci90'][0]:+.3f},{r['ci90'][1]:+.3f}] 95% [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] TOST p {r['p_tost']:.4f} holm {r['p_tost_holm']:.4f} | t(2)={r['t']:+.2f} p {r['p_diff']:.3f} holm {r['p_diff_holm']:.3f} exact {r['p_exact']:.2f} | pairSD/seedSD {r['sd_pair_over_seed_sd']:.2f}")
out["paired"]=rows; acc=[]
print("\nsigned mass error, %")
for s in S:
    for k in T:
        for new,ns in ((0,3),(1,3),(0,5)):
            e=np.array([100*(ev(s,new,i)["mass_amu"][k]/T[k]-1) for i in range(ns)]);q=stats.ttest_1samp(e,0);c=q.confidence_interval()
            acc.append(dict(system=s,z=k,new=bool(new),n=ns,err=e.tolist(),mean=e.mean(),ci=[c.low,c.high],t=float(q.statistic),p=float(q.pvalue)));print(s,"H" if k=="1" else "O","new" if new else "old","n",ns,e.round(2),f"mean {e.mean():+.2f} 95% [{c.low:+.2f},{c.high:+.2f}] t={q.statistic:.1f} p={q.pvalue:.4f}")
w=stats.binomtest(6,6).proportion_ci(method="wilson");print("10% criterion 6/6 Wilson",round(w.low,2),round(w.high,2));out["accuracy"]=acc
print("\nwindows (exploratory)"); rng=np.random.default_rng(20261222); out["windows"]=[]
for s in S:
    O=[np.load(R.parent/"paper_figs/figdata/rollout"/f"{s}__main__M3_s{i}.npz") for i in range(3)];N=[np.load(H/"windows"/f"{s}_s{i}.npz") for i in range(3)]
    assert all((a["starts"]==N[0]["starts"]).all() for a in O+N) and all(np.allclose(a["true_forces"],N[0]["true_forces"],atol=1e-3) for a in O+N)
    st=N[0]["starts"];o=np.argsort(st);bl=np.array_split(o,25)
    for K in (16,100):
        L=np.array([.5*np.log(n["mse"][:,K-1]/a["mse"][:,K-1]) for a,n in zip(O,N)]);m=L.mean(0);x=m[o]
        B=[m[np.concatenate([bl[j] for j in rng.integers(0,25,25)])].mean() for _ in range(10000)];c=100*(np.exp(np.percentile(B,[2.5,97.5]))-1)
        r=dict(system=s,K=K,ratio_pct=100*(np.exp(m.mean())-1),ci=c.tolist(),per_seed=(100*(np.exp(L.mean(1))-1)).tolist(),worse_fraction=float((m>0).mean()),abs_pct_median=float(np.median(100*np.abs(np.exp(L)-1))),abs_pct_p95=float(np.percentile(100*np.abs(np.exp(L)-1),95)),lag1=float(np.corrcoef(x[:-1],x[1:])[0,1]));out["windows"].append(r);print({k:(np.round(v,3).tolist() if not isinstance(v,(str,int)) else v) for k,v in r.items()})
    rel=lambda a,b:float(np.sqrt(((a["pred_forces"]-b["pred_forces"])**2).mean()/(N[0]["true_forces"]**2).mean()))
    P=[rel(O[i],N[i]) for i in range(3)];Q=[rel(O[i],O[j]) for i,j in ((0,1),(0,2),(1,2))];E=[rel(dict(pred_forces=a["true_forces"]),a) for a in O+N]
    out[f"forces_{s}"]=dict(same_seed_old_new=P,seed_seed_old=Q,vs_dft=E);print(s,"RMS force difference / DFT rms: same seed old-new",np.round(P,4),"seed-seed old",np.round(Q,4),"error vs DFT",np.round(E,3))
(H/"results.json").write_text(json.dumps(out,indent=1,default=float))
