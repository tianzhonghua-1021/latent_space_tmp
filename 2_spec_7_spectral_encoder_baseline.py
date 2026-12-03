"""Stage2-spec-7: grouped-CV light spectral encoder benchmark (CPU/GPU).

Place in polybench2026 root. Reads Stage3's dataset locations and frozen
Stage1R-A checkpoint. Saves ONE PNG + ONE JSON into stage2_spec_7_outputs.

PowerShell:
python 2_spec_7_spectral_encoder_baseline.py --target CO2 --seeds 40 42 123 2025 2026 --iterations 400 --epochs 100 --patience 15
"""
from __future__ import annotations

import argparse
import copy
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
from torch.utils.data import DataLoader, TensorDataset
from catboost import CatBoostRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


MODELS={
    "B0_PCA_CATBOOST":"FTIR-PCA+CB",
    "B1_PLS_RIDGE":"FTIR-PLS+Ridge",
    "B2_FTIR_MORGAN":"FTIR+Morgan",
    "B3_FTIR_POLYMER":"FTIR+Polymer",
    "N0_MLP":"MLP spectrum",
    "N1_CNN":"1D-CNN spectrum",
    "N2_MLP_POLYMER":"MLP+Polymer",
    "N3_CNN_POLYMER":"CNN+Polymer",
}


def load_stage3(root):
    file=root/"2_spec_3_polymer_rep_fusion.py"
    if not file.is_file():raise FileNotFoundError(f"Required existing script missing: {file}")
    spec=importlib.util.spec_from_file_location("stage3_spectral_encoder",file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def pca_pair(a,b,dim,tag):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError(f"Nonfinite values: {tag}")
    n=min(dim,a.shape[1],len(a)-1)
    transform=PCA(n_components=n,svd_solver="randomized",random_state=3407,iterated_power=7).fit(a)
    return transform.transform(a),transform.transform(b)


def metrics(y,p):
    return {"R2":float(r2_score(y,p)),"MAE":float(mean_absolute_error(y,p)),
            "RMSE":float(np.sqrt(mean_squared_error(y,p)))}


def fit_cb(a,b,y,iterations):
    cb=CatBoostRegressor(depth=6,iterations=iterations,learning_rate=.05,
                         l2_leaf_reg=5,random_seed=42,loss_function="RMSE",
                         verbose=False,allow_writing_files=False,thread_count=4)
    cb.fit(a,y)
    return cb.predict(b)


class SpectralMLP(nn.Module):
    """PCA spectral input; Polymer embedding is an optional frozen-input channel."""
    def __init__(self,dim,poly_dim=0,dropout=.25):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(dim+poly_dim,64),nn.GELU(),nn.Dropout(dropout),
                                   nn.Linear(64,32),nn.GELU(),nn.Dropout(dropout),nn.Linear(32,1))
    def forward(self,x,z=None):
        if z is not None:x=torch.cat((x,z),dim=1)
        return self.network(x).flatten()


class SpectralCNN(nn.Module):
    """Small convolutional spectral encoder with adaptive pooling."""
    def __init__(self,poly_dim=0,dropout=.25):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv1d(1,16,9,padding=4,stride=2),nn.GELU(),nn.MaxPool1d(2),
            nn.Conv1d(16,32,7,padding=3,stride=2),nn.GELU(),nn.MaxPool1d(2),
            nn.Conv1d(32,32,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(8),nn.Flatten(),
            nn.Linear(32*8,32),nn.GELU())
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(32+poly_dim,32),nn.GELU(),
                                nn.Dropout(dropout),nn.Linear(32,1))
    def forward(self,x,z=None):
        h=self.encoder(x.unsqueeze(1))
        if z is not None:h=torch.cat((h,z),dim=1)
        return self.head(h).flatten()


def group_inner_split(groups,seed,val_fraction):
    index=np.arange(len(groups))
    gs=GroupShuffleSplit(n_splits=1,test_size=val_fraction,random_state=seed)
    train,valid=next(gs.split(index,groups=groups))
    if set(groups[train]) & set(groups[valid]):raise AssertionError("Inner validation group leakage")
    return train,valid


def fit_neural(kind,train_x,test_x,train_z,test_z,ytrain,groups_train,
               epochs,patience,batch_size,lr,weight_decay,val_fraction,
               device,seed):
    """Inner polymer-group validation is used only for early stopping.

    Outer test labels are never used for training, validation, scaling,
    architecture choice, or stopping. The outer-train group validation subset
    is not reused for gradient updates after selecting the checkpoint.
    """
    seed_everything(seed)
    itr,iva=group_inner_split(groups_train,seed,val_fraction)
    # y scaling based only on inner TRAIN, so validation labels do not tune it.
    center=float(np.mean(ytrain[itr]));scale=max(float(np.std(ytrain[itr])),1e-6)
    yscaled=((ytrain-center)/scale).astype(np.float32)
    xt=torch.tensor(np.asarray(train_x,dtype=np.float32),dtype=torch.float32)
    xv=torch.tensor(np.asarray(test_x,dtype=np.float32),dtype=torch.float32)
    if train_z is None:
        zt=torch.zeros((len(train_x),0),dtype=torch.float32)
        zv=torch.zeros((len(test_x),0),dtype=torch.float32)
        poly_dim=0
    else:
        zt=torch.tensor(np.asarray(train_z,dtype=np.float32),dtype=torch.float32)
        zv=torch.tensor(np.asarray(test_z,dtype=np.float32),dtype=torch.float32)
        poly_dim=zt.shape[1]
    model=(SpectralMLP(xt.shape[1],poly_dim) if kind=="mlp" else SpectralCNN(poly_dim)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    trainset=TensorDataset(xt[itr],zt[itr],torch.tensor(yscaled[itr]))
    loader=DataLoader(trainset,batch_size=batch_size,shuffle=True,
                      generator=torch.Generator().manual_seed(seed))
    eval_x,eval_z=xt[iva].to(device),zt[iva].to(device)
    valid_target=torch.tensor(yscaled[iva],device=device)
    best=float("inf");best_state=None;best_epoch=0;wait=0
    for epoch in range(1,epochs+1):
        model.train()
        for xb,zb,yb in loader:
            xb,zb,yb=xb.to(device),zb.to(device),yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred=model(xb,zb if poly_dim else None)
            loss=nn.functional.mse_loss(pred,yb)
            if not torch.isfinite(loss):raise RuntimeError(f"Nonfinite neural loss {kind}")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        model.eval()
        with torch.no_grad():
            val_loss=float(nn.functional.mse_loss(model(eval_x,eval_z if poly_dim else None),valid_target).item())
        if val_loss < best-1e-4:
            best,best_state,best_epoch,wait=val_loss,copy.deepcopy(model.state_dict()),epoch,0
        else:
            wait+=1
            if wait>=patience:break
    model.load_state_dict(best_state);model.eval()
    blocks=[]
    with torch.no_grad():
        for start in range(0,len(xv),batch_size):
            tx=xv[start:start+batch_size].to(device)
            tz=zv[start:start+batch_size].to(device)
            blocks.append(model(tx,tz if poly_dim else None).cpu().numpy())
    preds=np.concatenate(blocks)*scale+center
    return preds.astype(float),{"best_epoch":best_epoch,"inner_valid_normalized_mse":best,
                                "train_groups":int(np.unique(groups_train[itr]).size),
                                "valid_groups":int(np.unique(groups_train[iva]).size),
                                "train_rows":len(itr),"valid_rows":len(iva)}


def run_cv(stage3,X,Z,fp,y,groups,args,device):
    runs,predictions,fold_info=[],{},[]
    q10=float(np.quantile(y,.1))
    for seed in args.seeds:
        pred={k:np.full(len(y),np.nan) for k in MODELS}
        for fold,(tr,te) in enumerate(stage3.splits(groups,seed)):
            if set(groups[tr]) & set(groups[te]):raise AssertionError("Outer polymer leakage")
            pca=PCA(n_components=.95,svd_solver="full").fit(X[tr])
            xtr,xte=pca.transform(X[tr]),pca.transform(X[te])
            ztr,zte=pca_pair(Z[tr],Z[te],args.rep_dim,"Stage1 embedding")
            ftr,fte=pca_pair(fp[tr],fp[te],args.rep_dim,"Morgan")
            # PCA+CB and Morgan fusion use identical Stage5 settings.
            pred["B0_PCA_CATBOOST"][te]=fit_cb(xtr,xte,y[tr],args.iterations)
            pred["B2_FTIR_MORGAN"][te]=fit_cb(np.column_stack((xtr,ftr)),
                                                np.column_stack((xte,fte)),y[tr],args.iterations)
            pred["B3_FTIR_POLYMER"][te]=fit_cb(np.column_stack((xtr,ztr)),
                                                 np.column_stack((xte,zte)),y[tr],args.iterations)
            pls_n=min(args.pls_components,len(tr)-1,X.shape[1])
            pls=PLSRegression(n_components=pls_n,scale=True).fit(X[tr],y[tr])
            # PLS fit includes supervised dimensionality reduction; only train labels are used.
            pred["B1_PLS_RIDGE"][te]=pls.predict(X[te]).reshape(-1)

            # Neural spectral MLP uses fold-local PCA(32) + TRAIN-only standardization.
            xmtr,xmte=pca_pair(X[tr],X[te],args.mlp_pca_dim,"MLP spectrum")
            xm_scale=StandardScaler().fit(xmtr)
            xmtr,xmte=xm_scale.transform(xmtr),xm_scale.transform(xmte)
            zscale=StandardScaler().fit(ztr)
            ztr_nn,zte_nn=zscale.transform(ztr),zscale.transform(zte)
            # CNN uses direct (interpolated) spectrum sampled uniformly to 512 bins.
            # Same grid for every sample; normalization fitted on OUTER TRAIN only.
            width=min(args.cnn_bins,X.shape[1])
            column_ids=np.linspace(0,X.shape[1]-1,width).round().astype(int)
            xc_tr,xc_te=X[tr][:,column_ids],X[te][:,column_ids]
            xc_scale=StandardScaler().fit(xc_tr)
            xc_tr=np.clip(xc_scale.transform(xc_tr),-10,10)
            xc_te=np.clip(xc_scale.transform(xc_te),-10,10)
            fold_item={"seed":int(seed),"fold":int(fold),"train_rows":len(tr),"test_rows":len(te),
                       "train_groups":int(np.unique(groups[tr]).size),"test_groups":int(np.unique(groups[te]).size),
                       "outer_group_overlap":0,"pca95_dim":xtr.shape[1],
                       "mlp_dim":xmtr.shape[1],"cnn_bins":width,"neural":{}}
            configs=[("N0_MLP","mlp",xmtr,xmte,None,None),
                     ("N1_CNN","cnn",xc_tr,xc_te,None,None),
                     ("N2_MLP_POLYMER","mlp",xmtr,xmte,ztr_nn,zte_nn),
                     ("N3_CNN_POLYMER","cnn",xc_tr,xc_te,ztr_nn,zte_nn)]
            for n,(name,kind,a,b,za,zb) in enumerate(configs):
                p,details=fit_neural(kind,a,b,za,zb,y[tr],groups[tr],args.epochs,args.patience,
                                     args.batch_size,args.lr,args.weight_decay,args.inner_val_fraction,
                                     device,seed*1000+fold*10+n)
                pred[name][te]=p
                fold_item["neural"][name]=details
            fold_info.append(fold_item)
        for name,p in pred.items():
            if not np.isfinite(p).all():raise RuntimeError(f"Missing OOF prediction {name}, seed={seed}")
            err=np.abs(y-p)
            macro=float(pd.DataFrame({"polymer":groups,"error":err}).groupby("polymer").error.mean().mean())
            runs.append({"seed":int(seed),"model":name,**metrics(y,p),
                         "polymer_macro_MAE":macro,"lowest_10pct_MAE":float(err[y<=q10].mean())})
        predictions[int(seed)]=pred
    return runs,predictions,fold_info


def bootstrap(y,groups,predictions,seeds,n_boot,bs_seed):
    polymers=np.unique(groups)
    errs={}
    for name in MODELS:
        each=[]
        for seed in seeds:
            e=np.abs(y-predictions[int(seed)][name])
            each.append(pd.Series(e).groupby(groups).mean().reindex(polymers).to_numpy())
        errs[name]=np.mean(each,axis=0)
    comparisons=[
        ("MLP_vs_PCA_CB","N0_MLP","B0_PCA_CATBOOST"),
        ("CNN_vs_PCA_CB","N1_CNN","B0_PCA_CATBOOST"),
        ("MLP_fusion_vs_MLP","N2_MLP_POLYMER","N0_MLP"),
        ("CNN_fusion_vs_CNN","N3_CNN_POLYMER","N1_CNN"),
        ("MLP_fusion_vs_FTIR_Morgan","N2_MLP_POLYMER","B2_FTIR_MORGAN"),
        ("CNN_fusion_vs_FTIR_Morgan","N3_CNN_POLYMER","B2_FTIR_MORGAN"),
    ]
    rng=np.random.default_rng(bs_seed)
    indices=rng.integers(0,len(polymers),size=(n_boot,len(polymers)))
    result={}
    for key,candidate,reference in comparisons:
        delta=errs[reference]-errs[candidate]
        sampled=delta[indices].mean(axis=1)
        result[key]={"candidate":candidate,"reference":reference,
                     "macro_MAE_improvement":float(delta.mean()),
                     "ci95":[float(v) for v in np.quantile(sampled,[.025,.975])],
                     "bootstrap_fraction_positive":float((sampled>0).mean()),
                     "n_polymer_clusters":len(polymers)}
    return result


def plot(path,report,predictions,y):
    plt.rcParams.update({"font.size":10,"axes.titlesize":11})
    fig,ax=plt.subplots(2,3,figsize=(17,9.5),constrained_layout=True)
    keys=list(MODELS);names=list(MODELS.values())
    for a,metric,title in ((ax[0,0],"R2","A. Unseen-polymer R²"),
                           (ax[0,1],"MAE","B. Unseen-polymer MAE"),
                           (ax[1,0],"polymer_macro_MAE","D. Equal-weight polymer MAE")):
        means=[report["summary"][k][metric]["mean"] for k in keys]
        stds=[report["summary"][k][metric]["sd"] for k in keys]
        a.bar(range(len(keys)),means,color=[plt.get_cmap("tab10")(i) for i in range(len(keys))],alpha=.83)
        a.errorbar(range(len(keys)),means,yerr=stds,fmt="none",color="black",capsize=3)
        a.set(xticks=range(len(keys)),xticklabels=names,title=title)
        a.tick_params(axis="x",rotation=35,labelsize=8)
    b=report["paired_bootstrap"]
    selected=["MLP_vs_PCA_CB","CNN_vs_PCA_CB","MLP_fusion_vs_MLP",
              "CNN_fusion_vs_CNN","MLP_fusion_vs_FTIR_Morgan","CNN_fusion_vs_FTIR_Morgan"]
    labs=["MLP−PCA+CB","CNN−PCA+CB","MLP+Poly−MLP",
          "CNN+Poly−CNN","MLP+Poly−Morgan","CNN+Poly−Morgan"]
    vals=[b[k]["macro_MAE_improvement"] for k in selected]
    lows=[v-b[k]["ci95"][0] for v,k in zip(vals,selected)]
    highs=[b[k]["ci95"][1]-v for v,k in zip(vals,selected)]
    a=ax[0,2]
    a.errorbar(range(len(selected)),vals,yerr=[lows,highs],fmt="o",color="teal",capsize=4)
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xticks=range(len(selected)),xticklabels=labs,title="C. Group-paired bootstrap (95% CI)",
          ylabel="Macro-MAE improvement (positive = better)")
    a.tick_params(axis="x",rotation=32,labelsize=8)
    a=ax[1,1]
    vals=[report["summary"][k]["lowest_10pct_MAE"]["mean"] for k in keys]
    a.bar(range(len(keys)),vals,color=[plt.get_cmap("tab10")(i) for i in range(len(keys))],alpha=.83)
    a.set(xticks=range(len(keys)),xticklabels=names,title="E. Lowest 10% permeability MAE",ylabel="MAE log10")
    a.tick_params(axis="x",rotation=35,labelsize=8)
    a=ax[1,2];seed=report["seeds"][0]
    for key,color in (("B2_FTIR_MORGAN","tab:green"),("N0_MLP","tab:orange"),
                      ("N1_CNN","tab:blue"),("N3_CNN_POLYMER","tab:purple")):
        p=predictions[int(seed)][key]
        a.scatter(y,p-y,s=10,alpha=.25,label=MODELS[key],color=color)
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xlabel="Actual log10 permeability",ylabel="OOF residual (pred-actual)",
          title=f"F. Residuals (seed {seed})")
    a.legend(fontsize=7)
    fig.suptitle(f"2_spec_7 | Spectral Encoder Baseline | {report['target']} | "
                 f"{report['n_polymers']} groups | {len(report['seeds'])} seeds",fontsize=15)
    fig.savefig(path,dpi=200);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",choices=["CO2","H2","N2","O2","CH4","He"],default="CO2")
    p.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    p.add_argument("--iterations",type=int,default=400)
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--patience",type=int,default=15)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--rep-dim",type=int,default=16)
    p.add_argument("--mlp-pca-dim",type=int,default=32)
    p.add_argument("--pls-components",type=int,default=12)
    p.add_argument("--cnn-bins",type=int,default=512)
    p.add_argument("--inner-val-fraction",type=float,default=.20)
    p.add_argument("--lr",type=float,default=8e-4)
    p.add_argument("--weight-decay",type=float,default=.01)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--bootstrap-seed",type=int,default=20261110)
    p.add_argument("--input-dir",default=None)
    p.add_argument("--checkpoint",default=None)
    p.add_argument("--output-dir",default=None)
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if len(set(args.seeds))<2 or len(set(args.seeds))!=len(args.seeds):p.error("At least two unique seeds required")
    if min(args.iterations,args.epochs,args.patience,args.rep_dim,args.pls_components,args.mlp_pca_dim,args.cnn_bins)<1:
        p.error("All model dimensions and counts must be positive")
    if not .05<=args.inner_val_fraction<=.4:p.error("inner-val-fraction must be in [.05,.4]")
    if args.bootstrap<100:p.error("bootstrap must be >= 100")
    torch.set_num_threads(args.threads)
    device="cuda" if args.device=="auto" and torch.cuda.is_available() else "cpu" if args.device=="auto" else args.device
    if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable")

    root=Path(__file__).resolve().parent
    stage3=load_stage3(root)
    base=stage3.find_dataset(root,args.input_dir)
    ckpt=Path(args.checkpoint).expanduser().resolve() if args.checkpoint else root/"weight/1r_a_polymer_encoder.pt"
    if not ckpt.is_file():raise FileNotFoundError(f"Stage1 checkpoint missing: {ckpt}")
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/"stage2_spec_7_outputs"
    meta=stage3.prepare_table(base,args.target)
    n_before=len(meta)
    meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    X=stage3.spectral_matrix(base,meta)
    Z,encoder_audit=stage3.tensor_embeddings(root,meta,ckpt,device,args.batch_size,"indexed")
    fp,invalid_fp=stage3.morgan_matrix(meta)
    y=np.log10(meta[stage3.TARGETS[args.target]].to_numpy(dtype=float))
    groups=meta.Item.to_numpy(dtype=int)
    runs,predictions,folds=run_cv(stage3,X,Z,fp,y,groups,args,device)
    paired=bootstrap(y,groups,predictions,args.seeds,args.bootstrap,args.bootstrap_seed)
    summary={}
    for name in MODELS:
        subset=[r for r in runs if r["model"]==name]
        summary[name]={k:{"mean":float(np.mean([r[k] for r in subset])),
                          "sd":float(np.std([r[k] for r in subset],ddof=1))}
                       for k in ("R2","MAE","RMSE","polymer_macro_MAE","lowest_10pct_MAE")}
    report={"stage":"2_spec_7_spectral_encoder_baseline","target":args.target,
            "data_root":str(base),"checkpoint":str(ckpt),"n_spectra":len(meta),
            "n_polymers":int(meta.Item.nunique()),"n_excluded_missing_smiles":n_before-len(meta),
            "seeds":args.seeds,"catboost_iterations":args.iterations,
            "neural_epochs_max":args.epochs,"neural_patience":args.patience,
            "neural_lr":args.lr,"weight_decay":args.weight_decay,"batch_size":args.batch_size,
            "inner_val_fraction":args.inner_val_fraction,"spectral_mlp_pca_dim":args.mlp_pca_dim,
            "spectral_cnn_bins":args.cnn_bins,"polymer_pca_dim":args.rep_dim,
            "pls_components":args.pls_components,"bootstrap_n":args.bootstrap,"bootstrap_seed":args.bootstrap_seed,
            "encoder_audit":encoder_audit,"invalid_morgan_polymer_ids":invalid_fp,
            "models":MODELS,"runs":runs,"summary":summary,"folds":folds,"paired_bootstrap":paired,
            "protocol":"5-fold held-out-polymer outer CV per seed; inner train-only group validation for neural early stopping; no outer-test labels used in fitting/scaling/stopping; all preprocessing fitted on outer train only; frozen Stage1 embedding",
            "warnings":[
                "CNN and MLP learn CO2-regression representations; this is supervised spectral encoder BASELINE, not independent self-supervised pretraining.",
                "Outer-train scalers/PCA include the inner validation features without labels; inner validation remains label-disjoint from gradient training.",
                "Neural models train on inner-training subset without refitting after early stopping; compare with full-outer-train CatBoost cautiously.",
                "Spectral bins are linearly resampled by Stage3, then uniformly downsampled to cnn-bins; verify spectral axis/orientation before physical peak interpretation.",
                "Polymer SMILES are only a lexical proxy for pretrained WPSMILES; semantics of chain attachments have not been fully verified.",
                "Bootstrap CIs condition on existing OOF predictions and do not include retraining variability or selection across repeated experiments.",
                "Repeated spectra are correlated within polymer and may overweight high-replicate polymers in per-row training; polymer-macro MAE handles evaluation only."],
            "environment":{"python":platform.python_version(),"torch":torch.__version__,"device":device}}
    out.mkdir(parents=True,exist_ok=True)
    stem=f"2_spec_7_{args.target.lower()}_spectral_encoder_baseline"
    json_path,png_path=out/(stem+".json"),out/(stem+".png")
    json_path.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    plot(png_path,report,predictions,y)
    print(json.dumps({"png":str(png_path),"json":str(json_path),
                      "R2":{k:round(v["R2"]["mean"],3) for k,v in summary.items()}},ensure_ascii=False))


if __name__=="__main__":main()
