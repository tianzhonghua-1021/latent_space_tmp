"""Stage 2 spec-12 | Four-level polymer / FTIR / fusion baseline benchmark.

Uses the SAME loader and Stage1 checkpoint as 2_spec_10, and reuses the
multi-spectrum contrastive trainer from 2_spec_11_matmcl_inspired_fusion_encoder.py.
Evaluation: repeated 5-fold grouped-by-polymer CV, identical CatBoost
configuration, identical outer train/test splits, no test-label leakage.

Four baseline levels:
  L1 chemical: Morgan only
  L2 pretrained: Stage1 Transformer only, Stage1 + Morgan
  L3 raw multimodal: FTIR alone, FTIR + Morgan, FTIR + Stage1,
     FTIR + Stage1 + Morgan
  L4 learned fusion: CL Polymer only, CL Fusion, CL Fusion + Morgan,
     shuffled-FTIR contrastive control

Outputs exactly ONE JSON and ONE 2x3 PNG. PowerShell:
python 2_spec_12_hierarchical_baseline_benchmark.py --target CO2 --seeds 40 42 123 2025 2026 --iterations 400 --epochs 120 --device cpu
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
from sklearn.preprocessing import StandardScaler


MODELS={
    "M0_MORGAN":("L1","Morgan","polymer-only"),
    "M1_STAGE1":("L2","Stage1","polymer-only"),
    "M2_STAGE1_MORGAN":("L2","Stage1 + Morgan","polymer-only"),
    "M3_FTIR":("L3","FTIR","FTIR-required"),
    "M4_FTIR_MORGAN":("L3","FTIR + Morgan","FTIR-required"),
    "M5_FTIR_STAGE1":("L3","FTIR + Stage1","FTIR-required"),
    "M6_FTIR_ALL":("L3","FTIR + Stage1 + Morgan","FTIR-required"),
    "M7_CL_POLY":("L4","CL Polymer","polymer-only"),
    "M8_CL_FUSION":("L4","CL Fusion","FTIR-required"),
    "M9_CL_FUSION_MORGAN":("L4","CL Fusion + Morgan","FTIR-required"),
    "M10_CL_SHUFFLED":("L4","Shuffled Fusion","FTIR-required"),
}
COLORS={"L1":"#4c78a8","L2":"#59a14f","L3":"#f28e2b","L4":"#b279a2"}


def import_py(path,name):
    if not path.is_file():
        raise FileNotFoundError(f"Required project script not found: {path}")
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scale_fit(train,test):
    sc=StandardScaler().fit(train)
    return sc.transform(train).astype(np.float32),sc.transform(test).astype(np.float32)


def spectral_pca(train,test,d,seed):
    n=min(int(d),len(train)-1,train.shape[1])
    model=PCA(n_components=n,svd_solver="randomized",random_state=seed)
    return (*scale_fit(model.fit_transform(train),model.transform(test)),n)


def metric(y,p,g):
    macro=pd.DataFrame({"g":g,"e":np.abs(y-p)}).groupby("g")["e"].mean()
    return {"R2":float(r2_score(y,p)),"MAE":float(mean_absolute_error(y,p)),
            "RMSE":float(np.sqrt(mean_squared_error(y,p))),
            "polymer_macro_MAE":float(macro.mean())}


def summary(rows,field,keys):
    groups={}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    out=[]
    for key,entries in sorted(groups.items(),key=lambda kv:str(kv[0])):
        rec=dict(zip(keys,key))
        for metric_name in field:
            values=np.asarray([v[metric_name] for v in entries],float)
            rec[metric_name]={"mean":float(values.mean()),
                "sd":float(values.std(ddof=1)) if len(values)>1 else 0.,
                "n":int(len(values))}
        out.append(rec)
    return out


def train_cb(xtr,xte,y,seed,args):
    cb=CatBoostRegressor(iterations=args.iterations,depth=args.depth,
        learning_rate=args.cb_lr,l2_leaf_reg=args.l2,
        random_seed=seed,thread_count=args.threads,
        loss_function="RMSE",verbose=False,allow_writing_files=False)
    cb.fit(xtr,y)
    return np.asarray(cb.predict(xte),float)


def bootstrap(y,groups,pred,seeds,iterations,seed):
    unique=np.unique(groups)
    error={}
    for model in MODELS:
        each=[]
        for s in seeds:
            e=pd.Series(np.abs(y-pred[s][model])).groupby(groups).mean().reindex(unique)
            each.append(e.to_numpy())
        error[model]=np.mean(each,axis=0)
    pairs={
      "stage1_vs_morgan":("M1_STAGE1","M0_MORGAN"),
      "stage1_morgan_vs_morgan":("M2_STAGE1_MORGAN","M0_MORGAN"),
      "ftir_stage1_vs_ftir_morgan":("M5_FTIR_STAGE1","M4_FTIR_MORGAN"),
      "ftir_all_vs_ftir_morgan":("M6_FTIR_ALL","M4_FTIR_MORGAN"),
      "fusion_vs_ftir_stage1":("M8_CL_FUSION","M5_FTIR_STAGE1"),
      "fusion_morgan_vs_ftir_morgan":("M9_CL_FUSION_MORGAN","M4_FTIR_MORGAN"),
      "fusion_vs_shuffled":("M8_CL_FUSION","M10_CL_SHUFFLED"),
      "cl_poly_vs_stage1":("M7_CL_POLY","M1_STAGE1")}
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(unique),size=(iterations,len(unique)))
    result={}
    for title,(a,b) in pairs.items():
        diff=error[b]-error[a]
        samples=diff[draws].mean(axis=1)
        result[title]={"candidate":a,"reference":b,
          "macro_MAE_improvement":float(diff.mean()),
          "ci95":np.quantile(samples,[.025,.975]).tolist(),
          "bootstrap_fraction_positive":float(np.mean(samples>0))}
    return result


def graph(out,report,y,pred):
    plt.rcParams.update({"font.size":9,"axes.titlesize":11})
    fig,ax=plt.subplots(2,3,figsize=(20,11),constrained_layout=True)
    models=list(MODELS)
    lookup={r["model"]:r for r in report["full_summary"]}
    palette=[COLORS[MODELS[k][0]] for k in models]
    for a,k,title in [(ax[0,0],"R2","A. Unseen-polymer R2"),
                      (ax[0,1],"MAE","B. Unseen-polymer MAE")]:
        values=[lookup[m][k]["mean"] for m in models]
        err=[lookup[m][k]["sd"] for m in models]
        a.bar(range(len(models)),values,color=palette)
        a.errorbar(range(len(models)),values,yerr=err,
                   color="black",fmt="none",capsize=2)
        a.set(xticks=range(len(models)),xticklabels=[MODELS[m][1] for m in models],title=title)
        a.tick_params(axis="x",rotation=35,labelsize=7)
        if k=="R2":a.axhline(0,color="black",ls="--",lw=.8)
    a=ax[0,2]
    seed=report["seeds"][0]
    for i,m in enumerate(models):
        a.scatter(y,pred[seed][m],s=11,alpha=.23,label=MODELS[m][1],color=palette[i])
    values=np.r_[y,*[pred[seed][m] for m in models]]
    lo,hi=float(values.min())-.2,float(values.max())+.2
    a.plot([lo,hi],[lo,hi],"k--",lw=1,label="Ideal")
    a.set(xlim=(lo,hi),ylim=(lo,hi),xlabel="Actual log10 permeability",
          ylabel="Predicted log10 permeability",title=f"C. Predictions vs actual (OOF seed {seed})")
    a.legend(fontsize=6.4,ncol=2,loc="upper left")
    a=ax[1,0]
    for i,m in enumerate(models):
        a.scatter(y,pred[seed][m]-y,s=8,alpha=.20,color=palette[i],label=MODELS[m][1])
    a.axhline(0,color="black",ls="--",lw=.8)
    a.set(xlabel="Actual log10 permeability",ylabel="Prediction residual",
          title="D. OOF residuals")
    a.legend(fontsize=6.4,ncol=2)
    a=ax[1,1]
    checks=report["paired_bootstrap"]
    names=list(checks)
    means=[checks[k]["macro_MAE_improvement"] for k in names]
    lower=[v-checks[k]["ci95"][0] for k,v in zip(names,means)]
    upper=[checks[k]["ci95"][1]-v for k,v in zip(names,means)]
    a.errorbar(range(len(names)),means,yerr=[lower,upper],fmt="o",capsize=3,color="teal")
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xticks=range(len(names)),xticklabels=[k.replace("_"," ") for k in names],
          ylabel="Macro-MAE improvement (+better)",title="E. Paired polymer bootstrap")
    a.tick_params(axis="x",rotation=30,labelsize=6.8)
    a=ax[1,2]
    for cls in ("polymer-only","FTIR-required"):
        ms=[m for m in models if MODELS[m][2]==cls]
        a.scatter([lookup[m]["MAE"]["mean"] for m in ms],
                  [lookup[m]["R2"]["mean"] for m in ms],
                  marker="o" if cls=="polymer-only" else "s",s=55,label=cls)
        for m in ms:
            a.annotate(m.split("_")[0],(lookup[m]["MAE"]["mean"],lookup[m]["R2"]["mean"]),
                       xytext=(4,3),textcoords="offset points",fontsize=8)
    a.set(xlabel="MAE",ylabel="R2",title="F. Inference modality budget")
    a.legend(fontsize=8)
    fig.suptitle(f"2_spec_12 | Four-level baseline benchmark | {report['target']} | "
        f"{report['n_polymers']} polymers | {len(report['seeds'])} seeds",fontsize=15)
    fig.savefig(out,dpi=200)
    plt.close(fig)


def run(args):
    root=Path(__file__).resolve().parent
    base=import_py(root/"2_spec_3_polymer_rep_fusion.py","stage12_base")
    fusion=import_py(root/"2_spec_11_matmcl_inspired_fusion_encoder.py","stage12_fusion")
    source=base.find_dataset(root,args.input_dir)
    checkpoint=Path(args.checkpoint).expanduser().resolve() if args.checkpoint else root/"weight/1r_a_polymer_encoder.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Stage1 checkpoint missing: {checkpoint}")
    device="cuda" if args.device=="auto" and torch.cuda.is_available() else (
           "cpu" if args.device=="auto" else args.device)
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    table=base.prepare_table(source,args.target)
    initial=len(table)
    table=table.loc[table.SMILES.notna() & table.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    ftir=np.asarray(base.spectral_matrix(source,table),float)
    polymer,audit=base.tensor_embeddings(root,table,checkpoint,device,args.batch_size,"indexed")
    polymer=np.asarray(polymer,float)
    morgan,invalid=base.morgan_matrix(table)
    morgan=np.asarray(morgan,float)
    y=np.log10(table[base.TARGETS[args.target]].to_numpy(dtype=float))
    groups=table.Item.to_numpy(dtype=int)
    if not all(np.isfinite(v).all() for v in (ftir,polymer,morgan,y)):
        raise ValueError("Nonfinite inputs or labels")
    predicts={s:{m:np.full(len(y),np.nan) for m in MODELS} for s in args.seeds}
    fold_rows=[];histories=[];fold_meta=[]
    for seed in args.seeds:
        for fold,(tr,te) in enumerate(base.splits(groups,seed)):
            if np.intersect1d(np.unique(groups[tr]),np.unique(groups[te])).size:
                raise AssertionError("Polymer leakage in grouped split")
            xtr,xte,xd=spectral_pca(ftir[tr],ftir[te],args.ftir_dim,seed+fold)
            # Keep original Stage1 128D and Morgan fingerprints for the
            # baseline models: no arbitrary dimensionality advantage for CL.
            ptr,pte=scale_fit(polymer[tr],polymer[te])
            mtr,mte=morgan[tr].astype(np.float32),morgan[te].astype(np.float32)
            # The learned encoder receives reduced, fold-local representations
            # for stable CPU contrastive training, but direct baselines keep raw.
            pctr,pcte,pd=spectral_pca(polymer[tr],polymer[te],args.poly_dim,seed+fold)
            nn_seed=seed*10007+fold*103
            model,hist=fusion.train_encoders(pctr,xtr,groups[tr],args,nn_seed,device,False)
            shuffled,shist=fusion.train_encoders(pctr,xtr,groups[tr],args,nn_seed+991,device,True)
            histories.extend([{"seed":seed,"fold":fold,"kind":"real",**hist},
                              {"seed":seed,"fold":fold,"kind":"shuffled",**shist}])
            zp_tr,_,zf_tr=fusion.representations(model,pctr,xtr,device,args.batch_size)
            zp_te,_,zf_te=fusion.representations(model,pcte,xte,device,args.batch_size)
            _,_,sh_tr=fusion.representations(shuffled,pctr,xtr,device,args.batch_size)
            _,_,sh_te=fusion.representations(shuffled,pcte,xte,device,args.batch_size)
            mat={
              "M0_MORGAN":(mtr,mte),
              "M1_STAGE1":(ptr,pte),
              "M2_STAGE1_MORGAN":(np.column_stack((ptr,mtr)),np.column_stack((pte,mte))),
              "M3_FTIR":(xtr,xte),
              "M4_FTIR_MORGAN":(np.column_stack((xtr,mtr)),np.column_stack((xte,mte))),
              "M5_FTIR_STAGE1":(np.column_stack((xtr,ptr)),np.column_stack((xte,pte))),
              "M6_FTIR_ALL":(np.column_stack((xtr,ptr,mtr)),np.column_stack((xte,pte,mte))),
              "M7_CL_POLY":(zp_tr,zp_te),
              "M8_CL_FUSION":(zf_tr,zf_te),
              "M9_CL_FUSION_MORGAN":(np.column_stack((zf_tr,mtr)),np.column_stack((zf_te,mte))),
              "M10_CL_SHUFFLED":(sh_tr,sh_te)}
            fold_meta.append({"seed":seed,"fold":fold,"train_rows":len(tr),"test_rows":len(te),
                "train_polymers":len(np.unique(groups[tr])),"test_polymers":len(np.unique(groups[te])),
                "FTIR_PCA_dim":xd,"CL_Polymer_PCA_dim":pd,
                "baseline_Stage1_dim":ptr.shape[1],"baseline_Morgan_dim":mtr.shape[1]})
            for name,(a,b) in mat.items():
                # Identical learner hyperparameters across all feature subsets.
                pred=train_cb(a,b,y[tr],nn_seed,args)
                predicts[seed][name][te]=pred
                fold_rows.append({"seed":seed,"fold":fold,"model":name,
                                  **metric(y[te],pred,groups[te])})
    if any(not np.isfinite(a).all() for pack in predicts.values() for a in pack.values()):
        raise RuntimeError("OOF predictions incomplete")
    full=[{"seed":seed,"model":m,**metric(y,p,groups)}
          for seed,by_model in predicts.items() for m,p in by_model.items()]
    full_summary=summary(full,["R2","MAE","RMSE","polymer_macro_MAE"],["model"])
    if {r["model"] for r in full_summary}!=set(MODELS):
        raise RuntimeError("Model summary mismatch")
    report={"stage":"2_spec_12_hierarchical_baseline_benchmark",
        "target":args.target,"n_spectra":len(y),"n_polymers":len(np.unique(groups)),
        "excluded_missing_SMILES":initial-len(table),"source":str(source),
        "checkpoint":str(checkpoint),"teacher_audit":audit,"invalid_morgan":invalid,
        "models":{k:{"level":v[0],"label":v[1],"inference":v[2]} for k,v in MODELS.items()},
        "seeds":args.seeds,"full_summary":full_summary,"full_runs":full,
        "fold_runs":fold_rows,"fold_metadata":fold_meta,"contrastive_histories":histories,
        "paired_bootstrap":bootstrap(y,groups,predicts,args.seeds,args.bootstrap,args.bootstrap_seed),
        "settings":{"epochs":args.epochs,"iterations":args.iterations,"depth":args.depth,
                    "cb_lr":args.cb_lr,"l2":args.l2,"ftir_dim":args.ftir_dim,
                    "poly_dim":args.poly_dim,"latent_dim":args.latent_dim,
                    "spectra_per_polymer":args.spectra_per_polymer,
                    "groups_per_batch":args.groups_per_batch,"device":device},
        "protocol":"Fixed seeds and polymer-group 5fold outer CV, fold-local PCA/pretraining, pretrained Stage1 Transformer frozen; CatBoost fixed hyperparameters for ALL feature sets, no outer-test labels in fitting.",
        "warnings":["Different inference modality budgets are shown separately; multimodal models use measured test FTIR.",
                    "Stage1 and Morgan baselines retain raw descriptor dimensions, while CL polymer input uses train-only PCA.",
                    "Stage1 checkpoint polymer pretraining overlap not independently audited.",
                    "Multi-positive contrastive loss is unsupervised with respect to gas labels.",
                    "Repeated CV and bootstrap intervals are descriptive, not independent repeated experiments."],
        "environment":{"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__}}
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/"stage2_spec_12_outputs"
    out.mkdir(parents=True,exist_ok=True)
    stem=f"2_spec_12_{args.target.lower()}_hierarchical_baseline_benchmark"
    js=out/(stem+".json");png=out/(stem+".png")
    js.write_text(json.dumps(report,indent=2,ensure_ascii=False,
        default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding="utf-8")
    graph(png,report,y,predicts)
    print(json.dumps({"json":str(js),"png":str(png),
        "R2":{r["model"]:round(r["R2"]["mean"],3) for r in full_summary}},ensure_ascii=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target",choices=["CO2","H2","N2","O2","CH4","He"],default="CO2")
    ap.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    ap.add_argument("--iterations",type=int,default=400)
    ap.add_argument("--epochs",type=int,default=120)
    ap.add_argument("--ftir-dim",type=int,default=24)
    ap.add_argument("--poly-dim",type=int,default=32)
    ap.add_argument("--hidden-dim",type=int,default=96)
    ap.add_argument("--latent-dim",type=int,default=32)
    ap.add_argument("--groups-per-batch",type=int,default=16)
    ap.add_argument("--spectra-per-polymer",type=int,default=3)
    ap.add_argument("--temperature",type=float,default=.1)
    ap.add_argument("--dropout",type=float,default=.1)
    ap.add_argument("--learning-rate",type=float,default=3e-4)
    ap.add_argument("--weight-decay",type=float,default=.01)
    ap.add_argument("--w-pf",type=float,default=1.)
    ap.add_argument("--w-sf",type=float,default=1.)
    ap.add_argument("--w-ps",type=float,default=1.)
    ap.add_argument("--depth",type=int,default=6)
    ap.add_argument("--cb-lr",type=float,default=.05)
    ap.add_argument("--l2",type=float,default=5.)
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--bootstrap",type=int,default=2000)
    ap.add_argument("--bootstrap-seed",type=int,default=20261111)
    ap.add_argument("--batch-size",type=int,default=64)
    ap.add_argument("--log-every",type=int,default=20)
    ap.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    ap.add_argument("--checkpoint",default=None)
    ap.add_argument("--input-dir",default=None)
    ap.add_argument("--output-dir",default=None)
    args=ap.parse_args()
    if len(args.seeds)<2 or len(args.seeds)!=len(set(args.seeds)):
        ap.error("At least two distinct seeds required")
    if min(args.iterations,args.epochs,args.ftir_dim,args.poly_dim,args.hidden_dim,
           args.latent_dim,args.groups_per_batch,args.spectra_per_polymer,
           args.depth,args.threads,args.bootstrap,args.batch_size,args.log_every)<1:
        ap.error("Positive integer parameters required")
    if args.groups_per_batch<2 or args.bootstrap<100 or args.temperature<=0:
        ap.error("groups-per-batch >=2, bootstrap >=100, temperature >0")
    if min(args.w_pf,args.w_sf,args.w_ps)<0 or sum([args.w_pf,args.w_sf,args.w_ps])<=0:
        ap.error("Contrastive loss weights must be nonnegative with positive sum")
    run(args)


if __name__=="__main__":main()
