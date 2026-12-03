"""Stage2-spec-9: FTIR shared/residual decomposition, strict unseen-polymer CV.

This is a *diagnostic*, not proof of actual mesoscale structure. Shared axes
are spectral directions associated with pretrained polymer embeddings; the
orthogonal residual retains other spectral variation. All mappings, PCA,
and cross-covariance axes are fitted on OUTER TRAIN polymers only.

PowerShell:
python 2_spec_9_shared_residual_audit.py --target CO2 --seeds 40 42 123 2025 2026 --iterations 400 --bootstrap 2000

Put this file in polybench2026 root. Original data/weights stay untouched.
Output ONLY a PNG + a JSON under stage2_spec_9_outputs.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


MODELS={
    "B0_FTIR":"FTIR+CB",
    "B1_FTIR_MORGAN":"FTIR+Morgan",
    "B2_FTIR_POLYMER":"FTIR+Polymer",
    "S0_SHARED_ONLY":"Shared only",
    "R0_RESIDUAL_ONLY":"Residual only",
    "S1_SHARED_RESIDUAL":"Shared+Residual",
    "S2_SHARED_RESIDUAL_POLY":"Shared+Residual+Poly",
    "S3_SHARED_RESIDUAL_MORGAN":"Shared+Residual+Morgan",
    "S4_SHARED_RESIDUAL_MAP":"Shared+Residual+Mapped",
    "C0_RANDOM_SUBSPACE":"Random subspace",
    "C1_SHUFFLED_TEACHER":"Shuffled teacher",
}


def load_stage3(root):
    path=root/"2_spec_3_polymer_rep_fusion.py"
    if not path.is_file():raise FileNotFoundError(f"Existing Stage3 script missing: {path}")
    spec=importlib.util.spec_from_file_location("spec9_stage3",path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def metric(y,p):
    return {"R2":float(r2_score(y,p)),"MAE":float(mean_absolute_error(y,p)),
            "RMSE":float(np.sqrt(mean_squared_error(y,p)))}


def pca_pair(a,b,dim,name):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError(f"Nonfinite {name}")
    n=min(int(dim),a.shape[1],len(a)-1)
    p=PCA(n_components=n,svd_solver="randomized",random_state=3407,iterated_power=7).fit(a)
    return p.transform(a),p.transform(b)


def train_cb(a,b,y,iterations):
    model=CatBoostRegressor(depth=6,iterations=iterations,learning_rate=.05,
                            l2_leaf_reg=5,random_seed=42,loss_function="RMSE",
                            verbose=False,allow_writing_files=False,thread_count=4)
    model.fit(a,y)
    return model.predict(b)


def centroid(x,z,groups):
    u=np.unique(groups)
    return (np.stack([x[groups==g].mean(0) for g in u]),
            np.stack([z[groups==g].mean(0) for g in u]),u)


def shared_axes(x,z,groups,dim,seed,mode):
    """Top left singular vectors of polymer-centroid cross-covariance.

    Orthogonality is w.r.t. spectral PCA coordinate system, not chemistry.
    Permutation control shuffles polymer teacher vectors only on TRAIN.
    """
    xc,zc,_=centroid(x,z,groups)
    xc=xc-xc.mean(0);zc=zc-zc.mean(0)
    if mode=="permuted":
        rng=np.random.default_rng(seed)
        zc=zc[rng.permutation(len(zc))]
    if mode=="random":
        rng=np.random.default_rng(seed)
        q,_=np.linalg.qr(rng.normal(size=(x.shape[1],min(dim,x.shape[1]))))
        return q[:,:min(dim,x.shape[1])]
    covariance=xc.T@zc/max(1,len(xc)-1)
    u,s,vt=np.linalg.svd(covariance,full_matrices=False)
    k=min(dim,len(s),x.shape[1]);q=u[:,:k]
    return q


def decomposed(xtrain,xtest,q,residual_dim):
    st=xtrain@q;se=xtest@q
    rt=xtrain-st@q.T;re=xtest-se@q.T
    # Residual PCA is also fitted ONLY on OUTER TRAIN; no test information.
    rrtr,rrte=pca_pair(rt,re,residual_dim,"residual")
    return st,se,rrtr,rrte,rt,re


def group_inner(groups,seed,n_folds):
    u=np.unique(groups)
    for a,b in KFold(n_splits=n_folds,shuffle=True,random_state=seed).split(u):
        train=np.flatnonzero(np.isin(groups,u[a]));valid=np.flatnonzero(np.isin(groups,u[b]))
        if set(groups[train]) & set(groups[valid]):raise AssertionError("Group overlap")
        yield train,valid


def crossfit_ridge(xtrain,xtest,ztrain,groups,seed,alpha,n_folds):
    """OOF mapped polymer features for downstream train + full-train for test."""
    oof=np.full_like(ztrain,np.nan,dtype=float)
    def mapper(x,z,g):
        xc,zc,_=centroid(x,z,g)
        scaler_x=StandardScaler().fit(xc)
        scaler_z=StandardScaler().fit(zc)
        r=Ridge(alpha=alpha).fit(scaler_x.transform(xc),scaler_z.transform(zc))
        return lambda xnew: scaler_z.inverse_transform(r.predict(scaler_x.transform(xnew)))
    for a,b in group_inner(groups,seed,n_folds):
        pred=mapper(xtrain[a],ztrain[a],groups[a]);oof[b]=pred(xtrain[b])
    if not np.isfinite(oof).all():raise RuntimeError("Nonfinite inner OOF alignment")
    held=mapper(xtrain,ztrain,groups)(xtest)
    return oof,held


def run_cv(stage3,X,Z,FP,y,groups,args):
    runs,predictions,folds,diagnostics=[],{},[],[]
    q10=float(np.quantile(y,.1))
    for seed in args.seeds:
        outputs={name:np.full(len(y),np.nan) for name in MODELS}
        for fold,(tr,te) in enumerate(stage3.splits(groups,seed)):
            if set(groups[tr]) & set(groups[te]):raise AssertionError("Outer group overlap")
            spectral_pca=PCA(n_components=.95,svd_solver="full").fit(X[tr])
            xtr,xte=spectral_pca.transform(X[tr]),spectral_pca.transform(X[te])
            ztr,zte=pca_pair(Z[tr],Z[te],args.rep_dim,"Polymer")
            ftr,fte=pca_pair(FP[tr],FP[te],args.rep_dim,"Morgan")
            mapper_train,mapper_test=crossfit_ridge(xtr,xte,ztr,groups[tr],
                                                     seed+fold*97,args.ridge_alpha,args.inner_folds)
            # The ONLY fitted structure-sensitive shared axes use TRAIN polymer identities.
            q=shared_axes(xtr,ztr,groups[tr],args.shared_dim,seed*100+fold,"real")
            qs=shared_axes(xtr,ztr,groups[tr],args.shared_dim,seed*100+fold+10000,"permuted")
            qr=shared_axes(xtr,ztr,groups[tr],args.shared_dim,seed*100+fold+20000,"random")
            st,se,rt,re,rt_full,re_full=decomposed(xtr,xte,q,args.residual_dim)
            sst,sse,srt,sre,_,_=decomposed(xtr,xte,qs,args.residual_dim)
            rst,rse,rrt,rre,_,_=decomposed(xtr,xte,qr,args.residual_dim)
            # Training-only standardization avoids feature-scale dominance.
            def scaled_pair(a,b):
                scale=StandardScaler().fit(a)
                return scale.transform(a),scale.transform(b)
            st,se=scaled_pair(st,se);rt,re=scaled_pair(rt,re)
            sst,sse=scaled_pair(sst,sse);srt,sre=scaled_pair(srt,sre)
            rst,rse=scaled_pair(rst,rse);rrt,rre=scaled_pair(rrt,rre)
            mats={
                "B0_FTIR":(xtr,xte),
                "B1_FTIR_MORGAN":(np.column_stack((xtr,ftr)),np.column_stack((xte,fte))),
                "B2_FTIR_POLYMER":(np.column_stack((xtr,ztr)),np.column_stack((xte,zte))),
                "S0_SHARED_ONLY":(st,se),
                "R0_RESIDUAL_ONLY":(rt,re),
                "S1_SHARED_RESIDUAL":(np.column_stack((st,rt)),np.column_stack((se,re))),
                "S2_SHARED_RESIDUAL_POLY":(np.column_stack((st,rt,ztr)),np.column_stack((se,re,zte))),
                "S3_SHARED_RESIDUAL_MORGAN":(np.column_stack((st,rt,ftr)),np.column_stack((se,re,fte))),
                "S4_SHARED_RESIDUAL_MAP":(np.column_stack((st,rt,mapper_train)),
                                           np.column_stack((se,re,mapper_test))),
                "C0_RANDOM_SUBSPACE":(np.column_stack((rst,rrt)),np.column_stack((rse,rre))),
                "C1_SHUFFLED_TEACHER":(np.column_stack((sst,srt)),np.column_stack((sse,sre))),
            }
            for name,(a,b) in mats.items():
                outputs[name][te]=train_cb(a,b,y[tr],args.iterations)
            # Variance decomposition and train-only physical-association diagnostics.
            full_energy=float(np.mean(np.sum((xtr-xtr.mean(0))**2,axis=1)))
            shared_energy=float(np.mean(np.sum((xtr@q-(xtr@q).mean(0))**2,axis=1)))
            diag={"seed":int(seed),"fold":int(fold),"shared_dim":q.shape[1],
                  "residual_dim":rt.shape[1],"spectral_dim":xtr.shape[1],
                  "shared_fraction_of_centered_train_FTIR_variance":shared_energy/max(full_energy,1e-12),
                  "reconstruction_error_before_residual_PCA":float(np.max(np.abs(xtr-((xtr@q)@q.T+rt_full))))}
            diagnostics.append(diag)
            folds.append({"seed":int(seed),"fold":int(fold),"n_train":len(tr),"n_test":len(te),
                          "n_train_polymers":int(np.unique(groups[tr]).size),
                          "n_test_polymers":int(np.unique(groups[te]).size),"group_overlap":0,
                          "shared_dim":q.shape[1],"residual_dim":rt.shape[1]})
        for name,p in outputs.items():
            if not np.isfinite(p).all():raise RuntimeError(f"Missing OOF {seed}/{name}")
            err=np.abs(y-p)
            macro=float(pd.DataFrame({"id":groups,"err":err}).groupby("id").err.mean().mean())
            runs.append({"seed":int(seed),"model":name,**metric(y,p),
                         "polymer_macro_MAE":macro,"lowest_10pct_MAE":float(err[y<=q10].mean())})
        predictions[int(seed)]=outputs
    return runs,predictions,folds,diagnostics


def bootstrap(y,groups,predictions,seeds,repeats,seed):
    polymers=np.unique(groups)
    mean_errors={}
    for name in MODELS:
        values=[]
        for s in seeds:
            err=np.abs(y-predictions[int(s)][name])
            values.append(pd.Series(err).groupby(groups).mean().reindex(polymers).to_numpy())
        mean_errors[name]=np.mean(values,axis=0)
    pairs=[
        ("shared_residual_vs_shared","S1_SHARED_RESIDUAL","S0_SHARED_ONLY"),
        ("shared_residual_vs_residual","S1_SHARED_RESIDUAL","R0_RESIDUAL_ONLY"),
        ("shared_residual_vs_full_ftir","S1_SHARED_RESIDUAL","B0_FTIR"),
        ("shared_residual_vs_random_subspace","S1_SHARED_RESIDUAL","C0_RANDOM_SUBSPACE"),
        ("shared_residual_vs_shuffled_teacher","S1_SHARED_RESIDUAL","C1_SHUFFLED_TEACHER"),
        ("shared_residual_morgan_vs_ftir_morgan","S3_SHARED_RESIDUAL_MORGAN","B1_FTIR_MORGAN"),
        ("shared_residual_poly_vs_direct_poly","S2_SHARED_RESIDUAL_POLY","B2_FTIR_POLYMER"),
        ("mapped_addition_vs_shared_residual","S4_SHARED_RESIDUAL_MAP","S1_SHARED_RESIDUAL"),
    ]
    idx=np.random.default_rng(seed).integers(0,len(polymers),size=(repeats,len(polymers)))
    result={}
    for name,candidate,reference in pairs:
        diff=mean_errors[reference]-mean_errors[candidate]
        vals=diff[idx].mean(1)
        result[name]={"candidate":candidate,"reference":reference,
                      "macro_MAE_improvement":float(diff.mean()),
                      "ci95":[float(v) for v in np.quantile(vals,[.025,.975])],
                      "bootstrap_fraction_positive":float(np.mean(vals>0)),
                      "n_polymer_clusters":len(polymers)}
    return result


def plot(path,report,predictions,y):
    plt.rcParams.update({"font.size":10,"axes.titlesize":11})
    fig,ax=plt.subplots(2,3,figsize=(19,10),constrained_layout=True)
    keys=list(MODELS);names=list(MODELS.values());c=plt.get_cmap("tab20")
    for a,m,title in ((ax[0,0],"R2","A. Unseen-polymer R²"),
                      (ax[0,1],"MAE","B. Unseen-polymer MAE"),
                      (ax[1,0],"polymer_macro_MAE","D. Equal-weight polymer MAE")):
        means=[report["summary"][k][m]["mean"] for k in keys]
        sd=[report["summary"][k][m]["sd"] for k in keys]
        a.bar(range(len(keys)),means,color=[c(i) for i in range(len(keys))],alpha=.85)
        a.errorbar(range(len(keys)),means,yerr=sd,fmt="none",color="black",capsize=3)
        a.set(xticks=range(len(keys)),xticklabels=names,title=title)
        a.tick_params(axis="x",rotation=38,labelsize=7.5)
    selected=["shared_residual_vs_shared","shared_residual_vs_full_ftir",
              "shared_residual_vs_random_subspace","shared_residual_vs_shuffled_teacher",
              "shared_residual_morgan_vs_ftir_morgan"]
    labels=["S+R vs Shared","S+R vs FTIR","S+R vs Random",
            "S+R vs Shuffled","S+R+Morgan vs FTIR+Morgan"]
    b=report["paired_bootstrap"]
    values=[b[k]["macro_MAE_improvement"] for k in selected]
    lower=[v-b[k]["ci95"][0] for k,v in zip(selected,values)]
    upper=[b[k]["ci95"][1]-v for k,v in zip(selected,values)]
    a=ax[0,2]
    a.errorbar(range(len(selected)),values,yerr=[lower,upper],fmt="o",capsize=4,color="teal")
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xticks=range(len(selected)),xticklabels=labels,
          ylabel="Macro-MAE gain (positive = better)",title="C. Polymer-level paired bootstrap (95% CI)")
    a.tick_params(axis="x",rotation=24,labelsize=8)
    a=ax[1,1]
    keys2=["B0_FTIR","S0_SHARED_ONLY","R0_RESIDUAL_ONLY","S1_SHARED_RESIDUAL",
           "S3_SHARED_RESIDUAL_MORGAN","C0_RANDOM_SUBSPACE"]
    vals=[report["summary"][k]["lowest_10pct_MAE"]["mean"] for k in keys2]
    a.bar(range(len(vals)),vals,color=[c(i) for i in range(len(vals))],alpha=.85)
    a.set(xticks=range(len(vals)),xticklabels=[MODELS[k] for k in keys2],
          title="E. Lowest 10% permeability MAE",ylabel="MAE log10")
    a.tick_params(axis="x",rotation=32,labelsize=8)
    a=ax[1,2];seed=report["seeds"][0]
    for k,color in (("B0_FTIR","tab:blue"),("B1_FTIR_MORGAN","tab:green"),
                    ("S1_SHARED_RESIDUAL","tab:orange"),("S3_SHARED_RESIDUAL_MORGAN","tab:purple")):
        p=predictions[int(seed)][k]
        a.scatter(y,p-y,s=10,alpha=.25,color=color,label=MODELS[k])
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xlabel="Observed log10 permeability",ylabel="OOF residual (pred-actual)",
          title=f"F. Residual comparison (seed {seed})")
    a.legend(fontsize=8)
    fig.suptitle(f"2_spec_9 | Shared + spectral residual audit | {report['target']} | "
                 f"{report['n_polymers']} groups | {len(report['seeds'])} seeds",fontsize=15)
    fig.savefig(path,dpi=200);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",choices=["CO2","H2","N2","O2","CH4","He"],default="CO2")
    p.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    p.add_argument("--iterations",type=int,default=400)
    p.add_argument("--shared-dim",type=int,default=8)
    p.add_argument("--residual-dim",type=int,default=16)
    p.add_argument("--rep-dim",type=int,default=16)
    p.add_argument("--ridge-alpha",type=float,default=10.)
    p.add_argument("--inner-folds",type=int,default=4)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--bootstrap-seed",type=int,default=20261110)
    p.add_argument("--input-dir",default=None)
    p.add_argument("--checkpoint",default=None)
    p.add_argument("--output-dir",default=None)
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    p.add_argument("--batch-size",type=int,default=64)
    args=p.parse_args()
    if len(set(args.seeds))<2 or len(set(args.seeds))!=len(args.seeds):p.error("Use at least two distinct seeds")
    if min(args.iterations,args.shared_dim,args.residual_dim,args.rep_dim,args.inner_folds)<1:
        p.error("Dimensions/iterations/inner-folds must be positive")
    if args.bootstrap<100:p.error("bootstrap must be >=100")
    root=Path(__file__).resolve().parent;stage3=load_stage3(root)
    base=stage3.find_dataset(root,args.input_dir)
    ckpt=Path(args.checkpoint).expanduser().resolve() if args.checkpoint else root/"weight/1r_a_polymer_encoder.pt"
    if not ckpt.is_file():raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/"stage2_spec_9_outputs"
    meta=stage3.prepare_table(base,args.target)
    before=len(meta)
    meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    X=stage3.spectral_matrix(base,meta)
    Z,teacher_audit=stage3.tensor_embeddings(root,meta,ckpt,args.device,args.batch_size,"indexed")
    FP,invalid_fp=stage3.morgan_matrix(meta)
    y=np.log10(meta[stage3.TARGETS[args.target]].to_numpy(dtype=float))
    groups=meta.Item.to_numpy(dtype=int)
    runs,predictions,folds,diagnostics=run_cv(stage3,X,Z,FP,y,groups,args)
    paired=bootstrap(y,groups,predictions,args.seeds,args.bootstrap,args.bootstrap_seed)
    summary={}
    for name in MODELS:
        subset=[r for r in runs if r["model"]==name]
        summary[name]={field:{"mean":float(np.mean([r[field] for r in subset])),
                              "sd":float(np.std([r[field] for r in subset],ddof=1))}
                       for field in ("R2","MAE","RMSE","polymer_macro_MAE","lowest_10pct_MAE")}
    report={"stage":"2_spec_9_shared_residual_audit","target":args.target,
            "n_spectra":len(meta),"n_polymers":int(meta.Item.nunique()),
            "excluded_missing_smiles":before-len(meta),"data_root":str(base),
            "checkpoint":str(ckpt),"teacher_audit":teacher_audit,
            "seeds":args.seeds,"iterations":args.iterations,"shared_dim_requested":args.shared_dim,
            "residual_dim_requested":args.residual_dim,"rep_dim":args.rep_dim,
            "inner_folds":args.inner_folds,"ridge_alpha":args.ridge_alpha,
            "bootstrap_n":args.bootstrap,"bootstrap_seed":args.bootstrap_seed,
            "models":MODELS,"runs":runs,"summary":summary,"folds":folds,
            "decomposition_diagnostics":diagnostics,"paired_bootstrap":paired,
            "invalid_morgan_polymer_ids":invalid_fp,
            "protocol":"Outer 5-fold by polymer per seed; spectral PCA, teacher PCA, covariance-aligned shared axes and residual PCA train-only; group-centroid cross-covariance; shuffled-teacher and random-subspace controls; inner group-crossfit ridge mapping for downstream train features",
            "warnings":[
                "The shared spectral subspace captures cross-covariance with pretrained polymer embeddings; it does NOT establish physical mesoscale identity.",
                "Shared and residual are mathematically orthogonal before residual compression, but not necessarily statistically independent or causally separable.",
                "Shared+residual transformation changes dimensions/inductive bias; random and shuffled controls are essential.",
                "This study tests a small fixed representation family; repeated test-set-guided architecture tuning would bias estimates.",
                "The sampled structures are a lexical SMILES proxy for Stage1 WPSMILES; polymer overlap with pretraining remains unaudited.",
                "All reported uncertainty is conditional on fitted models/splits; CI is polymer-cluster bootstrap of paired OOF errors."],
            "environment":{"python":platform.python_version(),"torch":torch.__version__}}
    out.mkdir(parents=True,exist_ok=True)
    stem=f"2_spec_9_{args.target.lower()}_shared_residual_audit"
    jsonpath,pngpath=out/(stem+".json"),out/(stem+".png")
    jsonpath.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    plot(pngpath,report,predictions,y)
    print(json.dumps({"json":str(jsonpath),"png":str(pngpath),
                      "R2":{k:round(v["R2"]["mean"],3) for k,v in summary.items()}},ensure_ascii=False))


if __name__=="__main__":main()
