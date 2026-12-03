"""Stage 2 spec-13 | Random vs unseen-polymer group-split audit.

Four identical feature/model pipelines under two split protocols:
  ONEHOT-FTIR-CatBoost, FTIR-Transformer-CatBoost,
  FusionEncoder-CatBoost, FTIR-Morgan-CatBoost.

IMPORTANT: "onehot" defaults to polymer identity one-hot, NOT family.
Use --onehot-mode family --family-column NAME to reproduce an available
polymer-family metadata design instead. A test-unseen polymer maps to an
all-zero one-hot vector in strict group-CV. The original paper's entire
pipeline (such as global PCA/applicability-domain trimming) is not cloned;
this isolates the split strategy with fold-local PCA for both protocols.

Requires 2_spec_3_polymer_rep_fusion.py and
2_spec_11_matmcl_inspired_fusion_encoder.py beside this script.

Outputs exactly one JSON + one PNG.
PowerShell:
python 2_spec_13_split_protocol_comparison.py --target CO2 --seeds 40 42 123 2025 2026 --device cpu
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
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder,StandardScaler


MODELS={
    "M0_ONEHOT_FTIR":"OneHot + FTIR + CatBoost",
    "M1_FTIR_TRANSFORMER":"FTIR + Transformer + CatBoost",
    "M2_FUSION":"Fusion Encoder + CatBoost",
    "M3_FTIR_MORGAN":"FTIR + Morgan + CatBoost",
}
PROTOCOLS={"random":"Random KFold","strict":"Polymer GroupKFold"}


def import_module(path,name):
    if not path.is_file():
        raise FileNotFoundError(f"Required script is missing: {path}")
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def split_indices(base,groups,seed,protocol,n_splits=5):
    if protocol=="strict":
        yield from base.splits(groups,seed)
    else:
        yield from KFold(n_splits=n_splits,shuffle=True,random_state=seed).split(groups)


def scale_fold(train,test):
    scaler=StandardScaler().fit(train)
    return scaler.transform(train).astype(np.float32),scaler.transform(test).astype(np.float32)


def pca_fold(train,test,dim,seed):
    d=min(int(dim),len(train)-1,train.shape[1])
    if d<1:
        raise ValueError("PCA dimension is zero")
    pca=PCA(n_components=d,random_state=seed,svd_solver="randomized")
    return (*scale_fold(pca.fit_transform(train),pca.transform(test)),d)


def fit_onehot(train,test):
    # handle_unknown='ignore' makes unseen polymer IDs all-zero, without
    # leaking the held-out vocabulary into a fitted encoder.
    try:
        enc=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32)
    except TypeError:
        enc=OneHotEncoder(handle_unknown="ignore",sparse=False,dtype=np.float32)
    a=enc.fit_transform(np.asarray(train).reshape(-1,1))
    b=enc.transform(np.asarray(test).reshape(-1,1))
    unknown=int(np.sum(b.sum(axis=1)==0))
    return a.astype(np.float32),b.astype(np.float32),unknown,int(a.shape[1])


def scores(y,p,g):
    macro=pd.DataFrame({"g":g,"err":np.abs(y-p)}).groupby("g")["err"].mean()
    return {"R2":float(r2_score(y,p)),
            "MAE":float(mean_absolute_error(y,p)),
            "RMSE":float(np.sqrt(mean_squared_error(y,p))),
            "polymer_macro_MAE":float(macro.mean())}


def aggregate(rows,metrics,fields):
    out={}
    for row in rows:
        out.setdefault(tuple(row[k] for k in fields),[]).append(row)
    answer=[]
    for key,subset in sorted(out.items(),key=lambda item:str(item[0])):
        result=dict(zip(fields,key))
        for metric in metrics:
            values=np.asarray([r[metric] for r in subset],float)
            result[metric]={"mean":float(values.mean()),
               "sd":float(values.std(ddof=1)) if len(values)>1 else 0.,
               "n":len(values)}
        answer.append(result)
    return answer


def run_catboost(a,b,y,seed,args):
    cb=CatBoostRegressor(iterations=args.iterations,depth=args.depth,
        learning_rate=args.cb_learning_rate,l2_leaf_reg=args.l2,
        loss_function="RMSE",thread_count=args.threads,random_seed=seed,
        allow_writing_files=False,verbose=False)
    cb.fit(a,y)
    return np.asarray(cb.predict(b),float)


def draw_figure(path,report,y,preds):
    plt.rcParams.update({"font.size":9,"axes.titlesize":11})
    fig,ax=plt.subplots(2,3,figsize=(19.5,10.5),constrained_layout=True)
    all_models=list(MODELS)
    pos=np.arange(len(all_models))
    colors={"random":"#4c78a8","strict":"#e15759"}
    results={(row["protocol"],row["model"]):row for row in report["full_summary"]}
    for plot,field,title in [(ax[0,0],"R2","A. Grouped-vs-random R2"),
                              (ax[0,1],"MAE","B. Grouped-vs-random MAE"),
                              (ax[0,2],"RMSE","C. Grouped-vs-random RMSE")]:
        for protocol,offset in [("random",-.2),("strict",.2)]:
            mean=[results[(protocol,m)][field]["mean"] for m in all_models]
            sd=[results[(protocol,m)][field]["sd"] for m in all_models]
            plot.bar(pos+offset,mean,width=.38,color=colors[protocol],label=PROTOCOLS[protocol])
            plot.errorbar(pos+offset,mean,yerr=sd,color="black",fmt="none",capsize=2)
        plot.set(title=title,xticks=pos,xticklabels=[MODELS[m].split(" + CatBoost")[0] for m in all_models])
        plot.tick_params(axis="x",rotation=22,labelsize=8)
        if field=="R2":plot.axhline(0,color="black",ls="--",lw=.8)
        plot.legend(fontsize=8)
    seed=report["seeds"][0]
    lo=float(y.min())-.3
    hi=float(y.max())+.3
    for i,(protocol,title) in enumerate([("random","D. Random KFold predictions vs actual"),
                                          ("strict","E. Strict GroupKFold predictions vs actual")]):
        a=ax[1,i]
        for m in all_models:
            a.scatter(y,preds[protocol][seed][m],s=10,alpha=.22,label=MODELS[m])
        a.plot([lo,hi],[lo,hi],color="black",ls="--",lw=1,label="Ideal")
        a.set(title=f"{title} (seed {seed})",xlabel="Actual log10 permeability",
              ylabel="Predicted log10 permeability",xlim=(lo,hi),ylim=(lo,hi))
        a.legend(fontsize=6.7,ncol=1,loc="upper left")
    a=ax[1,2]
    for j,m in enumerate(all_models):
        random=results[("random",m)]
        strict=results[("strict",m)]
        a.scatter(random["R2"]["mean"]-strict["R2"]["mean"],
                  strict["MAE"]["mean"],s=75,label=MODELS[m])
        a.annotate(f"M{j}",(random["R2"]["mean"]-strict["R2"]["mean"],
                            strict["MAE"]["mean"]),xytext=(4,4),
                   textcoords="offset points",fontsize=8)
    a.set(xlabel="R2 optimism (Random - Strict)",ylabel="Strict MAE",
          title="F. Split-induced optimism")
    a.axvline(0,color="gray",ls="--",lw=.8)
    a.legend(fontsize=7)
    fig.suptitle(f"2_spec_13 | Split-protocol audit | {report['target']} | "
                 f"{report['n_polymers']} polymers | {len(report['seeds'])} seeds",fontsize=15)
    fig.savefig(path,dpi=200)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",choices=["CO2","H2","N2","O2","CH4","He"],default="CO2")
    p.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    p.add_argument("--iterations",type=int,default=400)
    p.add_argument("--depth",type=int,default=6)
    p.add_argument("--cb-learning-rate",type=float,default=.05)
    p.add_argument("--learning-rate",type=float,default=3e-4,
                   help="Neural contrastive pretraining learning rate")
    p.add_argument("--l2",type=float,default=5.)
    p.add_argument("--epochs",type=int,default=120)
    p.add_argument("--ftir-dim",type=int,default=24)
    p.add_argument("--poly-dim",type=int,default=32)
    p.add_argument("--latent-dim",type=int,default=32)
    p.add_argument("--hidden-dim",type=int,default=96)
    p.add_argument("--groups-per-batch",type=int,default=16)
    p.add_argument("--spectra-per-polymer",type=int,default=3)
    p.add_argument("--temperature",type=float,default=.1)
    p.add_argument("--dropout",type=float,default=.1)
    p.add_argument("--weight-decay",type=float,default=.01)
    p.add_argument("--w-pf",type=float,default=1.)
    p.add_argument("--w-sf",type=float,default=1.)
    p.add_argument("--w-ps",type=float,default=1.)
    p.add_argument("--log-every",type=int,default=20)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    p.add_argument("--onehot-mode",choices=["polymer","family"],default="polymer")
    p.add_argument("--family-column",default=None)
    p.add_argument("--checkpoint",default=None)
    p.add_argument("--input-dir",default=None)
    p.add_argument("--output-dir",default=None)
    args=p.parse_args()
    if len(args.seeds)<2 or len(set(args.seeds))!=len(args.seeds):
        p.error("Provide at least two different seeds")
    if min(args.iterations,args.depth,args.epochs,args.ftir_dim,args.poly_dim,
           args.latent_dim,args.hidden_dim,args.groups_per_batch,
           args.spectra_per_polymer,args.log_every,args.threads,args.batch_size)<1:
        p.error("Positive integer settings required")
    if args.groups_per_batch<2 or args.temperature<=0:
        p.error("Need groups-per-batch >= 2 and positive temperature")
    if min(args.w_pf,args.w_sf,args.w_ps)<0 or sum([args.w_pf,args.w_sf,args.w_ps])<=0:
        p.error("Positive total weight and nonnegative pair weights required")
    root=Path(__file__).resolve().parent
    base=import_module(root/"2_spec_3_polymer_rep_fusion.py","s13_stage3")
    fusion=import_module(root/"2_spec_11_matmcl_inspired_fusion_encoder.py","s13_fusion")
    source=base.find_dataset(root,args.input_dir)
    checkpoint=(Path(args.checkpoint).expanduser().resolve() if args.checkpoint
                else root/"weight/1r_a_polymer_encoder.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Stage1 weights missing: {checkpoint}")
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    meta=base.prepare_table(source,args.target)
    original=len(meta)
    meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    x=np.asarray(base.spectral_matrix(source,meta),float)
    z,audit=base.tensor_embeddings(root,meta,checkpoint,device,args.batch_size,"indexed")
    z=np.asarray(z,float)
    fp,invalid=base.morgan_matrix(meta)
    fp=np.asarray(fp,float)
    y=np.log10(meta[base.TARGETS[args.target]].to_numpy(dtype=float))
    groups=meta.Item.to_numpy(dtype=int)
    if args.onehot_mode=="family":
        candidates=[args.family_column] if args.family_column else [
            "Polymer Family","Polymer_Family","polymer_family","Family","family",
            "Polymer Type","Polymer_Type","polymer_type","Class","class"]
        column=next((c for c in candidates if c in meta.columns),None)
        if column is None:
            raise ValueError(f"Family one-hot requested, but no column found. Available: {list(meta.columns)}. Pass --family-column.")
        onehot_values=meta[column].fillna("Unknown").astype(str).to_numpy()
    else:
        column="Item"
        onehot_values=groups.astype(str)
    if not all(np.isfinite(a).all() for a in (x,z,fp,y)):
        raise ValueError("Nonfinite data")
    preds={mode:{seed:{m:np.full(len(y),np.nan) for m in MODELS}
                 for seed in args.seeds} for mode in PROTOCOLS}
    rows=[];split_audit=[];histories=[]
    for protocol in PROTOCOLS:
        for seed in args.seeds:
            for fold,(tr,te) in enumerate(split_indices(base,groups,seed,protocol)):
                if protocol=="strict" and np.intersect1d(groups[tr],groups[te]).size:
                    raise AssertionError("Strict grouped split leaked polymer IDs")
                a,b,dx=pca_fold(x[tr],x[te],args.ftir_dim,seed+fold)
                poly_tr,poly_te=scale_fold(z[tr],z[te])
                morgan_tr,morgan_te=fp[tr].astype(np.float32),fp[te].astype(np.float32)
                one_tr,one_te,unknown,n_onehot=fit_onehot(onehot_values[tr],onehot_values[te])
                pctr,pcte,dp=pca_fold(z[tr],z[te],args.poly_dim,seed+fold)
                train_seed=seed*10007+fold*103
                net,hist=fusion.train_encoders(pctr,a,groups[tr],args,train_seed,device,False)
                histories.append({"protocol":protocol,"seed":seed,"fold":fold,**hist})
                _,_,fusion_tr=fusion.representations(net,pctr,a,device,args.batch_size)
                _,_,fusion_te=fusion.representations(net,pcte,b,device,args.batch_size)
                matrices={
                    "M0_ONEHOT_FTIR":(np.column_stack([one_tr,a]),np.column_stack([one_te,b])),
                    "M1_FTIR_TRANSFORMER":(np.column_stack([a,poly_tr]),np.column_stack([b,poly_te])),
                    "M2_FUSION":(fusion_tr,fusion_te),
                    "M3_FTIR_MORGAN":(np.column_stack([a,morgan_tr]),np.column_stack([b,morgan_te]))}
                split_audit.append({"protocol":protocol,"seed":seed,"fold":fold,
                  "train_rows":len(tr),"test_rows":len(te),
                  "train_polymers":len(np.unique(groups[tr])),
                  "test_polymers":len(np.unique(groups[te])),
                  "shared_polymer_ids":len(np.intersect1d(np.unique(groups[tr]),np.unique(groups[te]))),
                  "unknown_test_onehot_rows":unknown,"onehot_dim":n_onehot,
                  "FTIR_PCA_dim":dx,"Polymer_PCA_dim_for_fusion":dp})
                for model,(train_features,test_features) in matrices.items():
                    prediction=run_catboost(train_features,test_features,y[tr],train_seed,args)
                    preds[protocol][seed][model][te]=prediction
                    rows.append({"protocol":protocol,"seed":seed,"fold":fold,"model":model,
                                 **scores(y[te],prediction,groups[te])})
    for protocol in PROTOCOLS:
        for seed in args.seeds:
            for m,pr in preds[protocol][seed].items():
                if not np.isfinite(pr).all():
                    raise RuntimeError(f"Incomplete OOF predictions: {protocol}/{seed}/{m}")
    full=[{"protocol":protocol,"seed":seed,"model":m,
           **scores(y,pr,groups)} for protocol,pack in preds.items()
           for seed,models in pack.items() for m,pr in models.items()]
    summary=aggregate(full,["R2","MAE","RMSE","polymer_macro_MAE"],["protocol","model"])
    if len(summary)!=len(PROTOCOLS)*len(MODELS):
        raise RuntimeError("Summary model count mismatch")
    report={"stage":"2_spec_13_split_protocol_comparison","target":args.target,
        "n_spectra":len(y),"n_polymers":len(np.unique(groups)),
        "excluded_missing_smiles":original-len(meta),"data_path":str(source),
        "checkpoint":str(checkpoint),"teacher_audit":audit,"invalid_morgan":invalid,
        "models":MODELS,"protocols":PROTOCOLS,"seeds":args.seeds,
        "onehot_mode":args.onehot_mode,"onehot_column":column,
        "full_summary":summary,"full_runs":full,"fold_runs":rows,
        "split_audit":split_audit,"pretrain_histories":histories,
        "settings":{"iterations":args.iterations,"epochs":args.epochs,
           "depth":args.depth,"cb_learning_rate":args.cb_learning_rate,
           "contrast_learning_rate":args.learning_rate,"l2":args.l2,
           "ftir_dim":args.ftir_dim,"poly_dim":args.poly_dim,"latent_dim":args.latent_dim,
           "spectra_per_polymer":args.spectra_per_polymer,"groups_per_batch":args.groups_per_batch,
           "device":device},
        "warnings":[
          "Random KFold is intentionally non-strict: the same polymer can appear in train and test.",
          "Both protocols use fold-local PCA/scalers; this is a split audit, NOT an exact global-PCA reproduction of the paper.",
          "Polymer identity one-hot and polymer-family one-hot are distinct. Default is identity; set --onehot-mode family if paper family metadata is desired.",
          "In strict CV an unseen polymer identity one-hot is all-zero; inspect unknown_test_onehot_rows.",
          "Fusion training uses only train-fold spectra; multiple spectra of the same polymer are positives. Test spectra are available to all four models.",
          "Stage1 model pretraining polymer overlap has not been audited.",
          "R2 increases under random split do not establish unseen-polymer generalization."],
        "environment":{"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__}}
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/"stage2_spec_13_outputs"
    out.mkdir(parents=True,exist_ok=True)
    stem=f"2_spec_13_{args.target.lower()}_split_protocol_comparison"
    js=out/(stem+".json");png=out/(stem+".png")
    js.write_text(json.dumps(report,indent=2,ensure_ascii=False,
        default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding="utf-8")
    draw_figure(png,report,y,preds)
    print(json.dumps({"png":str(png),"json":str(js),"summary":{
        f'{r["protocol"]}/{r["model"]}':round(r["R2"]["mean"],3) for r in summary}},ensure_ascii=False))


if __name__=="__main__":main()
