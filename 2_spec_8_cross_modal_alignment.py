"""Stage2-spec-8 | FTIR PCA -> pretrained polymer embedding -> CO2 permeability.

Read existing Bath spectra and frozen Stage1R-A weights; do not move files.
Output ONLY PNG+JSON in independent stage2_spec_8_outputs folder.

PowerShell:
python 2_spec_8_cross_modal_alignment.py --target CO2 --seeds 40 42 123 2025 2026 --iterations 400 --mlp-epochs 100 --bootstrap 2000

Critical protocol: outer polymer GroupKFold; train representations used by
CatBoost are INNER group-cross-fitted mapping predictions. Held-out polymer
teacher representations are used ONLY for alignment diagnostics, never fit.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from catboost import CatBoostRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler


MODELS={
    "B0_FTIR":"FTIR+CB",
    "B1_POLYMER":"Polymer+CB",
    "B2_FTIR_POLYMER":"FTIR+Polymer",
    "B3_FTIR_MORGAN":"FTIR+Morgan",
    "A0_RIDGE_ONLY":"Ridge-map only",
    "A1_PLS_ONLY":"PLS-map only",
    "A2_MLP_ONLY":"MLP-map only",
    "A3_FTIR_RIDGE":"FTIR+Ridge-map",
    "A4_FTIR_MLP":"FTIR+MLP-map",
    "C0_FTIR_SHUFFLED":"FTIR+Shuffled-map",
}
ALIGNERS=("ridge","pls","mlp","shuffled")


def load_stage3(root):
    f=root/"2_spec_3_polymer_rep_fusion.py"
    if not f.is_file():raise FileNotFoundError(f"Missing existing Stage3 file: {f}")
    spec=importlib.util.spec_from_file_location("spec8_stage3",f)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)


def metric(y,p):
    return {"R2":float(r2_score(y,p)),"MAE":float(mean_absolute_error(y,p)),
            "RMSE":float(np.sqrt(mean_squared_error(y,p)))}


def pca_features(train,test,dim,label):
    train,test=np.asarray(train,float),np.asarray(test,float)
    if not np.isfinite(train).all() or not np.isfinite(test).all():raise ValueError(f"Nonfinite {label}")
    n=min(dim,train.shape[1],len(train)-1)
    transform=PCA(n_components=n,svd_solver="randomized",random_state=3407,iterated_power=7).fit(train)
    return transform.transform(train),transform.transform(test)


def train_cb(a,b,y,iterations):
    cb=CatBoostRegressor(depth=6,iterations=iterations,learning_rate=.05,l2_leaf_reg=5,
                         random_seed=42,loss_function="RMSE",verbose=False,
                         allow_writing_files=False,thread_count=4)
    cb.fit(a,y)
    return cb.predict(b)


class Mapper(nn.Module):
    def __init__(self,din,dout):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(din,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),
                               nn.Linear(32,dout))
    def forward(self,x):return self.net(x)


def centroid_table(x,z,groups):
    """One pair per unique TRAIN polymer; many FTIR replicates do not dominate."""
    unique=np.unique(groups)
    return (np.stack([x[groups==g].mean(axis=0) for g in unique]),
            np.stack([z[groups==g].mean(axis=0) for g in unique]),unique)


def fit_mapper(kind,x,z,groups,args,seed,device,shuffle_teacher=False):
    """Fit on polymer centroids, not CO2. Caller supplies training groups only."""
    x0,z0,g0=centroid_table(x,z,groups)
    if shuffle_teacher:
        rng=np.random.default_rng(seed+911)
        z0=z0[rng.permutation(len(z0))]
    xscale=StandardScaler().fit(x0)
    yscale=StandardScaler().fit(z0)
    xx=xscale.transform(x0);zz=yscale.transform(z0)
    if kind=="ridge" or kind=="shuffled":
        model=Ridge(alpha=args.ridge_alpha).fit(xx,zz)
    elif kind=="pls":
        n=min(args.pls_components,len(x0)-1,xx.shape[1],zz.shape[1])
        model=PLSRegression(n_components=n,scale=False).fit(xx,zz)
    elif kind=="mlp":
        set_seed(seed)
        model=Mapper(xx.shape[1],zz.shape[1]).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=args.mlp_lr,weight_decay=args.mlp_weight_decay)
        xt=torch.as_tensor(xx,dtype=torch.float32,device=device)
        yt=torch.as_tensor(zz,dtype=torch.float32,device=device)
        model.train()
        for _ in range(args.mlp_epochs):
            opt.zero_grad(set_to_none=True)
            pred=model(xt)
            loss=nn.functional.mse_loss(pred,yt)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite MLP alignment loss")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        model.eval()
    else:raise ValueError(f"Unknown aligner {kind}")

    def predict(query):
        q=xscale.transform(query)
        if kind=="mlp":
            with torch.no_grad():
                v=model(torch.tensor(q,dtype=torch.float32,device=device)).cpu().numpy()
        else:v=model.predict(q)
        return yscale.inverse_transform(np.asarray(v).reshape(len(q),-1))
    return predict


def group_splits(groups,seed,n_splits):
    unique=np.unique(groups)
    if len(unique)<n_splits:raise ValueError("Too few unique groups for inner folds")
    for train_group_idx,valid_group_idx in KFold(n_splits=n_splits,shuffle=True,random_state=seed).split(unique):
        train=np.flatnonzero(np.isin(groups,unique[train_group_idx]))
        valid=np.flatnonzero(np.isin(groups,unique[valid_group_idx]))
        if set(groups[train]) & set(groups[valid]):raise AssertionError("Inner group leakage")
        yield train,valid


def alignment_predictions(xtr,xte,ztr,groups_train,args,outer_seed,fold,device):
    """OOF mapped representations for downstream TRAIN; full-fit for TEST."""
    train_predictions={kind:np.full_like(ztr,np.nan,dtype=float) for kind in ALIGNERS}
    test_predictions={}
    for kind in ALIGNERS:
        for j,(subtrain,subvalid) in enumerate(group_splits(groups_train,outer_seed+fold*37,args.inner_folds)):
            predictor=fit_mapper(kind,xtr[subtrain],ztr[subtrain],groups_train[subtrain],
                                 args,outer_seed*10000+fold*100+j,device,
                                 shuffle_teacher=(kind=="shuffled"))
            train_predictions[kind][subvalid]=predictor(xtr[subvalid])
        if not np.isfinite(train_predictions[kind]).all():
            raise RuntimeError(f"Nonfinite inner OOF embeddings {kind}")
        predictor=fit_mapper(kind,xtr,ztr,groups_train,args,outer_seed*10000+fold*100+77,
                             device,shuffle_teacher=(kind=="shuffled"))
        test_predictions[kind]=predictor(xte)
    return train_predictions,test_predictions


def alignment_scores(actual,pred):
    actual=np.asarray(actual,float);pred=np.asarray(pred,float)
    cosine=np.sum(actual*pred,axis=1)/(np.linalg.norm(actual,axis=1)*np.linalg.norm(pred,axis=1)+1e-9)
    return {"MAE":float(np.mean(np.abs(actual-pred))),
            "cosine_mean":float(np.mean(cosine)),
            "multioutput_variance_weighted_R2":float(r2_score(actual,pred,multioutput="variance_weighted"))}


def run_cv(stage3,X,Z,fp,y,groups,args,device):
    runs,all_preds,folds,align_rows=[],{},[],[]
    q10=float(np.quantile(y,.1))
    for seed in args.seeds:
        preds={key:np.full(len(y),np.nan) for key in MODELS}
        for fold,(tr,te) in enumerate(stage3.splits(groups,seed)):
            if set(groups[tr]) & set(groups[te]):raise AssertionError("Outer group leakage")
            # Full spectral PCA fit on OUTER TRAIN, never on held-out polymers.
            ps=PCA(n_components=.95,svd_solver="full").fit(X[tr])
            xtr,xte=ps.transform(X[tr]),ps.transform(X[te])
            ztr,zte=pca_features(Z[tr],Z[te],args.rep_dim,"Polymer embedding")
            ftr,fte=pca_features(fp[tr],fp[te],args.rep_dim,"Morgan")
            # No CO2 labels enter any alignment mapping.
            mapped_train,mapped_test=alignment_predictions(xtr,xte,ztr,groups[tr],args,seed,fold,device)
            for kind in ALIGNERS:
                # Evaluate polymer-mean similarity, not pseudo-independent spectra.
                gtest=np.unique(groups[te])
                true_poly=np.stack([zte[groups[te]==g].mean(0) for g in gtest])
                pred_poly=np.stack([mapped_test[kind][groups[te]==g].mean(0) for g in gtest])
                align_rows.append({"seed":int(seed),"fold":int(fold),"aligner":kind,
                                   "n_test_polymers":len(gtest),**alignment_scores(true_poly,pred_poly)})
            mats={
                "B0_FTIR":(xtr,xte),
                "B1_POLYMER":(ztr,zte),
                "B2_FTIR_POLYMER":(np.column_stack((xtr,ztr)),np.column_stack((xte,zte))),
                "B3_FTIR_MORGAN":(np.column_stack((xtr,ftr)),np.column_stack((xte,fte))),
                "A0_RIDGE_ONLY":(mapped_train["ridge"],mapped_test["ridge"]),
                "A1_PLS_ONLY":(mapped_train["pls"],mapped_test["pls"]),
                "A2_MLP_ONLY":(mapped_train["mlp"],mapped_test["mlp"]),
                "A3_FTIR_RIDGE":(np.column_stack((xtr,mapped_train["ridge"])),
                                  np.column_stack((xte,mapped_test["ridge"]))),
                "A4_FTIR_MLP":(np.column_stack((xtr,mapped_train["mlp"])),
                                np.column_stack((xte,mapped_test["mlp"]))),
                "C0_FTIR_SHUFFLED":(np.column_stack((xtr,mapped_train["shuffled"])),
                                     np.column_stack((xte,mapped_test["shuffled"]))),
            }
            for name,(a,b) in mats.items():
                preds[name][te]=train_cb(a,b,y[tr],args.iterations)
            folds.append({"seed":int(seed),"fold":int(fold),"n_train":len(tr),"n_test":len(te),
                          "train_polymers":int(np.unique(groups[tr]).size),
                          "test_polymers":int(np.unique(groups[te]).size),
                          "group_overlap":0,"spectral_PCA_dim":xtr.shape[1],
                          "polymer_PCA_dim":ztr.shape[1],"inner_alignment_folds":args.inner_folds})
        for model,p in preds.items():
            if not np.isfinite(p).all():raise RuntimeError(f"Missing OOF {model}, seed={seed}")
            errs=np.abs(y-p)
            macro=float(pd.DataFrame({"id":groups,"e":errs}).groupby("id").e.mean().mean())
            runs.append({"seed":int(seed),"model":model,**metric(y,p),
                         "polymer_macro_MAE":macro,"lowest_10pct_MAE":float(errs[y<=q10].mean())})
        all_preds[int(seed)]=preds
    return runs,all_preds,folds,align_rows


def paired_bootstrap(y,groups,predictions,seeds,repeats,seed):
    polymers=np.unique(groups)
    errors={}
    for name in MODELS:
        each=[]
        for s in seeds:
            err=np.abs(y-predictions[int(s)][name])
            each.append(pd.Series(err).groupby(groups).mean().reindex(polymers).to_numpy())
        errors[name]=np.mean(each,axis=0)
    comparisons=[
        ("ridge_only_vs_polymer","A0_RIDGE_ONLY","B1_POLYMER"),
        ("pls_only_vs_polymer","A1_PLS_ONLY","B1_POLYMER"),
        ("mlp_only_vs_polymer","A2_MLP_ONLY","B1_POLYMER"),
        ("ftir_ridge_vs_ftir","A3_FTIR_RIDGE","B0_FTIR"),
        ("ftir_mlp_vs_ftir","A4_FTIR_MLP","B0_FTIR"),
        ("ftir_ridge_vs_shuffled","A3_FTIR_RIDGE","C0_FTIR_SHUFFLED"),
        ("ftir_ridge_vs_morgan","A3_FTIR_RIDGE","B3_FTIR_MORGAN"),
        ("ftir_ridge_vs_direct_fusion","A3_FTIR_RIDGE","B2_FTIR_POLYMER"),
    ]
    idx=np.random.default_rng(seed).integers(0,len(polymers),size=(repeats,len(polymers)))
    out={}
    for key,candidate,reference in comparisons:
        diff=errors[reference]-errors[candidate]
        dist=diff[idx].mean(1)
        out[key]={"candidate":candidate,"reference":reference,
                  "macro_MAE_improvement":float(diff.mean()),
                  "ci95":[float(v) for v in np.quantile(dist,[.025,.975])],
                  "bootstrap_fraction_positive":float((dist>0).mean()),
                  "n_polymer_clusters":len(polymers)}
    return out


def plot(path,report,predictions,y):
    plt.rcParams.update({"font.size":10,"axes.titlesize":11})
    fig,ax=plt.subplots(2,3,figsize=(18,10),constrained_layout=True)
    keys=list(MODELS);names=list(MODELS.values());c=plt.get_cmap("tab10")
    for a,metric_name,title in ((ax[0,0],"R2","A. Unseen-polymer R²"),
                                (ax[0,1],"MAE","B. Unseen-polymer MAE"),
                                (ax[1,0],"polymer_macro_MAE","D. Equal-weight polymer MAE")):
        v=[report["summary"][k][metric_name]["mean"] for k in keys]
        e=[report["summary"][k][metric_name]["sd"] for k in keys]
        a.bar(range(len(keys)),v,color=[c(i) for i in range(len(keys))],alpha=.83)
        a.errorbar(range(len(keys)),v,yerr=e,color="black",fmt="none",capsize=3)
        a.set(xticks=range(len(keys)),xticklabels=names,title=title)
        a.tick_params(axis="x",rotation=37,labelsize=8)
    bs=report["paired_bootstrap"]
    selected=["ftir_ridge_vs_ftir","ftir_mlp_vs_ftir","ftir_ridge_vs_shuffled",
              "ftir_ridge_vs_morgan","ftir_ridge_vs_direct_fusion"]
    labels=["Ridge-map vs FTIR","MLP-map vs FTIR","Ridge vs shuffled",
            "Ridge vs Morgan","Ridge vs direct fusion"]
    v=[bs[k]["macro_MAE_improvement"] for k in selected]
    lo=[z-bs[k]["ci95"][0] for k,z in zip(selected,v)]
    hi=[bs[k]["ci95"][1]-z for k,z in zip(selected,v)]
    a=ax[0,2]
    a.errorbar(range(len(selected)),v,yerr=[lo,hi],fmt="o",capsize=4,color="teal")
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xticks=range(len(selected)),xticklabels=labels,title="C. Paired polymer bootstrap (95% CI)",
          ylabel="Macro-MAE improvement (positive = better)")
    a.tick_params(axis="x",rotation=26,labelsize=8)
    a=ax[1,1]
    ar=report["alignment_summary"]
    names_align=["ridge","pls","mlp","shuffled"]
    cs=[ar[k]["cosine_mean"]["mean"] for k in names_align]
    ce=[ar[k]["cosine_mean"]["sd"] for k in names_align]
    a.bar(range(len(cs)),cs,color=[c(i) for i in range(len(cs))],alpha=.8)
    a.errorbar(range(len(cs)),cs,yerr=ce,fmt="none",color="black",capsize=3)
    a.set(xticks=range(len(cs)),xticklabels=names_align,title="E. Held-out polymer embedding cosine",ylabel="Cosine similarity")
    a.axhline(0,color="black",lw=.8)
    a=ax[1,2];s=report["seeds"][0]
    for k,color in (("B0_FTIR","tab:blue"),("B3_FTIR_MORGAN","tab:green"),
                    ("A3_FTIR_RIDGE","tab:orange"),("A4_FTIR_MLP","tab:purple")):
        p=predictions[int(s)][k]
        a.scatter(y,p-y,s=10,alpha=.25,label=MODELS[k],color=color)
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xlabel="Observed log10 permeability",ylabel="OOF residual (pred-actual)",
          title=f"F. Residuals (seed {s})")
    a.legend(fontsize=8)
    fig.suptitle(f"2_spec_8 | FTIR→Polymer alignment | {report['target']} | "
                 f"{report['n_polymers']} groups | {len(report['seeds'])} seeds",fontsize=15)
    fig.savefig(path,dpi=200);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",default="CO2",choices=["CO2","H2","N2","O2","CH4","He"])
    p.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    p.add_argument("--iterations",type=int,default=400)
    p.add_argument("--rep-dim",type=int,default=16)
    p.add_argument("--inner-folds",type=int,default=4)
    p.add_argument("--ridge-alpha",type=float,default=10.)
    p.add_argument("--pls-components",type=int,default=8)
    p.add_argument("--mlp-epochs",type=int,default=100)
    p.add_argument("--mlp-lr",type=float,default=1e-3)
    p.add_argument("--mlp-weight-decay",type=float,default=.05)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--bootstrap-seed",type=int,default=20261110)
    p.add_argument("--input-dir",default=None)
    p.add_argument("--checkpoint",default=None)
    p.add_argument("--output-dir",default=None)
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if len(set(args.seeds))<2 or len(set(args.seeds))!=len(args.seeds):p.error("Supply >=2 different seeds")
    if min(args.iterations,args.rep_dim,args.inner_folds,args.pls_components,args.mlp_epochs,args.threads)<1:
        p.error("Iterations, dimensions, folds, epochs, threads must be positive")
    if args.bootstrap<100:p.error("bootstrap must be >=100")
    torch.set_num_threads(args.threads)
    dev="cuda" if args.device=="auto" and torch.cuda.is_available() else "cpu" if args.device=="auto" else args.device
    if dev=="cuda" and not torch.cuda.is_available():raise RuntimeError("Requested CUDA unavailable")
    root=Path(__file__).resolve().parent;stage3=load_stage3(root)
    base=stage3.find_dataset(root,args.input_dir)
    ckpt=Path(args.checkpoint).expanduser().resolve() if args.checkpoint else root/"weight/1r_a_polymer_encoder.pt"
    if not ckpt.is_file():raise FileNotFoundError(f"Missing pretrained checkpoint: {ckpt}")
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/"stage2_spec_8_outputs"
    meta=stage3.prepare_table(base,args.target)
    n_before=len(meta)
    meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    X=stage3.spectral_matrix(base,meta)
    Z,teacher_audit=stage3.tensor_embeddings(root,meta,ckpt,dev,args.batch_size,"indexed")
    fp,invalid_fp=stage3.morgan_matrix(meta)
    y=np.log10(meta[stage3.TARGETS[args.target]].to_numpy(dtype=float))
    groups=meta.Item.to_numpy(dtype=int)
    runs,predictions,folds,alignment=run_cv(stage3,X,Z,fp,y,groups,args,dev)
    bs=paired_bootstrap(y,groups,predictions,args.seeds,args.bootstrap,args.bootstrap_seed)
    summary={}
    for name in MODELS:
        subset=[r for r in runs if r["model"]==name]
        summary[name]={field:{"mean":float(np.mean([r[field] for r in subset])),
                              "sd":float(np.std([r[field] for r in subset],ddof=1))}
                       for field in ("R2","MAE","RMSE","polymer_macro_MAE","lowest_10pct_MAE")}
    alignment_summary={}
    for kind in ALIGNERS:
        subset=[r for r in alignment if r["aligner"]==kind]
        alignment_summary[kind]={field:{"mean":float(np.mean([r[field] for r in subset])),
                                        "sd":float(np.std([r[field] for r in subset],ddof=1))}
                                  for field in ("MAE","cosine_mean","multioutput_variance_weighted_R2")}
    report={"stage":"2_spec_8_cross_modal_alignment","target":args.target,
            "n_spectra":len(meta),"n_polymers":int(meta.Item.nunique()),
            "n_excluded_missing_smiles":n_before-len(meta),"data_root":str(base),
            "checkpoint":str(ckpt),"teacher_audit":teacher_audit,
            "seeds":args.seeds,"catboost_iterations":args.iterations,"rep_dim":args.rep_dim,
            "inner_group_folds":args.inner_folds,"ridge_alpha":args.ridge_alpha,
            "pls_components":args.pls_components,"mlp_epochs":args.mlp_epochs,
            "mlp_lr":args.mlp_lr,"mlp_weight_decay":args.mlp_weight_decay,
            "bootstrap_n":args.bootstrap,"bootstrap_seed":args.bootstrap_seed,
            "invalid_morgan_polymer_ids":invalid_fp,"models":MODELS,
            "summary":summary,"runs":runs,"folds":folds,"alignment_runs":alignment,
            "alignment_summary":alignment_summary,"paired_bootstrap":bs,
            "protocol":"Outer 5-fold grouped by polymer; fold-local spectral/teacher PCA. Inner grouped cross-fitting generates train mapping features. Full outer-train mapper predicts held-out polymers. Downstream CatBoost sees no held-out targets or fitted test embedding teacher.",
            "warnings":[
                "FTIR->Polymer alignment uses no CO2 labels; CO2 supervises downstream CatBoost only.",
                "Aligner MLP uses only polymer centroids and fixed epochs; avoids replicate-weight imbalance and inner-label early stopping.",
                "Test-polymer true teacher embeddings used solely for diagnostic alignment scores; baseline direct fusion uses these available test SMILES at inference by design.",
                "The predicted embedding is NOT a demonstrated mesoscale representation; teacher was trained on polymer properties and WPSMILES.",
                "This is a paired unseen-polymer benchmark, not an external validation of hyperparameter/model selection.",
                "Stage1 pretraining overlap with Bath polymers has not been excluded.",
                "PLS/Ridge and MLP map a low-dimensional PCA projection, not raw 128d teacher vectors.",
                "Paired polymer bootstrap conditions on fitted OOF predictions, not retraining uncertainty."],
            "environment":{"python":platform.python_version(),"torch":torch.__version__,"device":dev}}
    out.mkdir(parents=True,exist_ok=True)
    stem=f"2_spec_8_{args.target.lower()}_cross_modal_alignment"
    json_path,png_path=out/(stem+".json"),out/(stem+".png")
    json_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    plot(png_path,report,predictions,y)
    print(json.dumps({"json":str(json_path),"png":str(png_path),
                      "R2":{k:round(v["R2"]["mean"],3) for k,v in summary.items()}},ensure_ascii=False))


if __name__=="__main__":main()
