"""Parallel contribution audit for PEDOT Stage3 M0-M7 + matched ablations.

Reuses Stage3 Spec2 pretrained checkpoint loading, feature constructors, 5x5
CV, and GP/SVR hyperparameters. Adds controls for pretrained Stage2D vs frozen
random weights, fused vs bypassed branch, Stage1 real vs random SMILES maps.

One PNG + one JSON. CPU default. No weight files are modified.

PowerShell:
python a_sepc_contribution.py --seeds 40 42 123 2025 2026 --device cpu --bootstrap 2000
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import random
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import KFold
from sklearn.exceptions import ConvergenceWarning


EXTRA={
    "C0_RANDOM_STAGE1_GP":"Process + random solvent-map → GP",
    "C1_RANDOM_D2_GP":"Process + frozen random D2 → GP",
    "C2_BYPASS_FUSION_GP":"Process + adapter only → GP",
    "C3_RANDOM_STAGE12_GP":"Process + random solvent-map + pretrained D2 → GP",
    "C4_RANDOM_D2_STAGE1_GP":"Process + Stage1 + random D2 → GP"}
PAIRS={
    "Stage1 addition (GP)":("M2_STAGE1_GP","M0_PROCESS_GP"),
    "Stage1 addition (SVR)":("M3_STAGE1_SVR","M1_PROCESS_SVR"),
    "Stage2D addition (GP)":("M4_STAGE2_GP","M0_PROCESS_GP"),
    "Stage2D addition (SVR)":("M5_STAGE2_SVR","M1_PROCESS_SVR"),
    "Stage1 on top of Stage2D (GP)":("M6_STAGE12_GP","M4_STAGE2_GP"),
    "Stage1 on top of Stage2D (SVR)":("M7_STAGE12_SVR","M5_STAGE2_SVR"),
    "Stage1 real vs random (GP)":("M2_STAGE1_GP","C0_RANDOM_STAGE1_GP"),
    "Stage2D pretrained vs random (GP)":("M4_STAGE2_GP","C1_RANDOM_D2_GP"),
    "Stage2D pretrained vs adapter only":("M4_STAGE2_GP","C2_BYPASS_FUSION_GP"),
    "Stage1+Stage2D real vs random solvent":("M6_STAGE12_GP","C3_RANDOM_STAGE12_GP"),
    "Stage1+Stage2D pretrained vs random D2":("M6_STAGE12_GP","C4_RANDOM_D2_STAGE1_GP")}


def load_s32(path):
    if not path.is_file():raise FileNotFoundError(f"Required Stage3 Spec2 script missing: {path}")
    spec=importlib.util.spec_from_file_location("a_sepc_reference",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def random_stage2(source,seed):
    """Same exact network shapes, but frozen polymer/fusion layers reinitialized."""
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    clone=copy.deepcopy(source)
    for sub in (clone.polymer,clone.fuse):
        for layer in sub.modules():
            if hasattr(layer,"reset_parameters"):
                layer.reset_parameters()
        for weight in sub.parameters():weight.requires_grad_(False)
    clone.eval()
    return clone


class ZeroFusion(nn.Module):
    """Adapter-only control: frozen fusion output exactly zero, bypass branch."""
    def forward(self,x):
        return x.new_zeros((x.shape[0],128))


def bypass_source(source):
    model=copy.deepcopy(source)
    model.fuse=ZeroFusion()
    for sub in (model.polymer,model.fuse):
        for weight in sub.parameters():weight.requires_grad_(False)
    model.eval()
    return model


def stats(vals):
    a=np.asarray(vals,float)
    return {"mean":float(a.mean()),"sd":float(a.std(ddof=1)) if len(a)>1 else 0.,
            "n":int(len(a))}


def paired_contributions(scores,seed_list,models):
    out={}
    for title,(a,b) in PAIRS.items():
        deltas={}
        for metric in ("R2","MAE","RMSE"):
            d=np.asarray([scores[seed][a][metric]-scores[seed][b][metric]
                          for seed in seed_list])
            deltas[metric]={**stats(d),"per_seed":dict(zip(map(str,seed_list),d.tolist())),
                "wins":int(np.sum(d>0 if metric=="R2" else d<0))}
        out[title]={"model_a":a,"model_b":b,"delta_a_minus_b":deltas}
    return out


def paired_bootstrap(y,preds,seed,model_a,model_b,bootstrap):
    """Within one seed, row-paired bootstrap; diagnostic, not independent studies."""
    from sklearn.metrics import mean_absolute_error, r2_score
    a=preds[seed][model_a];b=preds[seed][model_b]
    rng=np.random.default_rng(seed+1711)
    mae=[];r2=[]
    for _ in range(bootstrap):
        idx=rng.integers(0,len(y),len(y))
        mae.append(mean_absolute_error(y[idx],a[idx])-mean_absolute_error(y[idx],b[idx]))
        if np.var(y[idx])>1e-10:
            r2.append(r2_score(y[idx],a[idx])-r2_score(y[idx],b[idx]))
    return {"MAE_difference_95CI":np.quantile(mae,[.025,.975]).tolist(),
            "R2_difference_95CI":np.quantile(r2,[.025,.975]).tolist(),
            "note":"Row-paired bootstrap within one seed; multiple seeds share rows."}


def plot(path,report,y,preds):
    names=report["model_names"]
    keys=list(names)
    fig,axs=plt.subplots(3,3,figsize=(20.5,15.7),constrained_layout=True)
    palette=plt.get_cmap("tab20")
    for axis,field,title in zip(axs[0],["R2","MAE","RMSE"],
              ["A. Complete model R2","B. Complete model MAE","C. Complete model RMSE"]):
        means=[report["summary"][k][field]["mean"] for k in keys]
        sd=[report["summary"][k][field]["sd"] for k in keys]
        axis.bar(range(len(keys)),means,color=[palette(i) for i in range(len(keys))],
                 yerr=sd,capsize=2)
        axis.set(xticks=range(len(keys)),xticklabels=[k.split("_")[0] for k in keys],title=title)
        axis.tick_params(axis="x",rotation=45,labelsize=7)
        if field=="R2":axis.axhline(0,ls="--",lw=.8,color="gray")

    pair_names=list(PAIRS)
    for axis,field,title in zip(axs[1,:2],["R2","MAE"],
              ["D. Paired contribution ΔR2","E. Paired contribution ΔMAE"]):
        values=[report["paired_contributions"][k]["delta_a_minus_b"][field]["mean"]
                for k in pair_names]
        err=[report["paired_contributions"][k]["delta_a_minus_b"][field]["sd"]
             for k in pair_names]
        ii=np.arange(len(pair_names))
        axis.barh(ii,values,xerr=err,color=["#4c78a8" if v>=0 else "#e15759" for v in values],
                  capsize=2,alpha=.85)
        axis.axvline(0,color="black",ls="--",lw=.8)
        axis.set(yticks=ii,yticklabels=pair_names,title=title)
        axis.invert_yaxis();axis.tick_params(axis="y",labelsize=7)
    axis=axs[1,2]
    base=report["summary"]["M0_PROCESS_GP"]
    for j,k in enumerate(keys):
        s=report["summary"][k]
        axis.scatter(s["MAE"]["mean"],s["R2"]["mean"],s=65,
                     color=palette(j),label=k.split("_")[0])
        axis.annotate(k.split("_")[0],(s["MAE"]["mean"],s["R2"]["mean"]),
                      xytext=(4,4),textcoords="offset points",fontsize=7)
    axis.axhline(base["R2"]["mean"],ls="--",lw=.7,color="gray")
    axis.axvline(base["MAE"]["mean"],ls="--",lw=.7,color="gray")
    axis.set(title="F. R2–MAE relative to M0",xlabel="MAE ↓",ylabel="R2 ↑")

    axis=axs[2,0]
    if preds is not None:
        lo=float(min(y.min(),min(v.min() for v in preds.values())))-.3
        hi=float(max(y.max(),max(v.max() for v in preds.values())))+.3
        for name in ["M0_PROCESS_GP","M4_STAGE2_GP","C1_RANDOM_D2_GP","C2_BYPASS_FUSION_GP"]:
            axis.scatter(y,preds[name],s=19,alpha=.5,label=name)
        axis.plot([lo,hi],[lo,hi],"k--",lw=1)
        axis.set(title=f"G. OOF parity, seed {report['seeds'][0]}",xlabel="True log10 σ",
                 ylabel="Predicted log10 σ",xlim=(lo,hi),ylim=(lo,hi))
        axis.legend(fontsize=7)
    else:
        axis.text(.5,.5,"Not stored in previous JSON\nRerun to retain OOF predictions",
                  ha="center",va="center",transform=axis.transAxes)
        axis.set(title="G. OOF predictions unavailable in legacy JSON")
    axis=axs[2,1]
    if preds is not None:
        for name in ["M0_PROCESS_GP","M4_STAGE2_GP","C1_RANDOM_D2_GP","C2_BYPASS_FUSION_GP"]:
            axis.scatter(y,preds[name]-y,s=17,alpha=.45,label=name)
        axis.axhline(0,color="black",ls="--",lw=.8)
        axis.set(title="H. OOF residual audit",xlabel="True log10 σ",
                 ylabel="Predicted − true")
        axis.legend(fontsize=7)
    else:
        axis.text(.5,.5,"Residuals unavailable in legacy JSON",
                  ha="center",va="center",transform=axis.transAxes)
        axis.set(title="H. OOF residuals unavailable")
    axis=axs[2,2]
    box_keys=["M0_PROCESS_GP","M4_STAGE2_GP","C1_RANDOM_D2_GP",
              "C2_BYPASS_FUSION_GP","M6_STAGE12_GP"]
    data=[[r["R2"] for r in report["full_runs"] if r["model"]==m] for m in box_keys]
    tick_names=[m.split("_")[0] for m in box_keys]
    # Matplotlib >=3.9 uses tick_labels; older versions used labels.
    try:
        axis.boxplot(data,tick_labels=tick_names,showmeans=True)
    except TypeError:
        axis.boxplot(data,labels=tick_names,showmeans=True)
    axis.set(title="I. Across-seed OOF R2 variability",ylabel="R2")
    axis.axhline(0,color="gray",ls="--",lw=.8)
    fig.suptitle(f"a_sepc_contribution | Stage1 + Stage2D component audit | "
                 f"n={len(y)} | 5 seeds × 5-fold | CPU",fontsize=15)
    fig.savefig(path,dpi=190);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default=None)
    p.add_argument("--stage1-checkpoint",default=None)
    p.add_argument("--stage2-checkpoint",default=None)
    p.add_argument("--output-dir",default=None)
    p.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--device",choices=["cpu"],default="cpu")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--patience",type=int,default=15)
    p.add_argument("--adapter-lr",type=float,default=5e-4)
    p.add_argument("--weight-decay",type=float,default=.03)
    p.add_argument("--stage1-dim",type=int,default=8)
    p.add_argument("--stage2-dim",type=int,default=8)
    p.add_argument("--gp-restarts",type=int,default=1)
    p.add_argument("--svr-c",type=float,default=10.)
    p.add_argument("--svr-epsilon",type=float,default=.1)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--show-gp-warnings",action="store_true",
                   help="Print all GP convergence warnings (still counted in JSON)")
    p.add_argument("--plot-only",action="store_true",
                   help="Rebuild PNG from an existing JSON without retraining; legacy JSON lacks OOF panels G/H")
    args=p.parse_args()
    if len(args.seeds)!=5 or len(set(args.seeds))!=5 or args.folds!=5:
        p.error("Use five unique seeds and 5-fold CV")
    root=Path(__file__).resolve().parent
    s=load_s32(root/"3_spec_2_stagewise_pretraining_transfer.py")
    if args.plot_only:
        folder=(Path(args.output_dir).expanduser().resolve() if args.output_dir else
                root/"a_sepc_contribution_outputs")
        js=folder/"a_sepc_contribution.json";png=folder/"a_sepc_contribution.png"
        if not js.is_file():raise FileNotFoundError(f"Existing finished JSON not found: {js}")
        old=json.loads(js.read_text(encoding="utf-8"))
        stored=old.get("first_seed_oof_predictions")
        if stored is None:
            print("[NOTE] Legacy JSON has no row-level OOF predictions; panels G/H will be placeholders.")
        plot(png,old,np.asarray(old.get("first_seed_actual_y",[]),float),
             {k:np.asarray(v) for k,v in stored.items()} if stored else None)
        print(json.dumps({"json":str(js),"png":str(png),"plot_only":True}))
        return
    csv=Path(args.data).expanduser().resolve() if args.data else root/"PEDOT_PSS_dataset.csv"
    stage1=(Path(args.stage1_checkpoint).expanduser().resolve() if args.stage1_checkpoint
            else root/"weight/1r_a_polymer_encoder.pt")
    stage2_path=s.checkpoint_path(root,args.stage2_checkpoint)
    for f in (csv,stage1,stage2_path):
        if not f.is_file():raise FileNotFoundError(f)
    torch.set_num_threads(args.threads)
    frame,raw,mix,ids,y=s.load_data(csv)
    helper=s.import_file(root/"2_spec_3_polymer_rep_fusion.py","asepc_stage1")
    loader=s.import_file(root/"3_1_pedot_frozen_transfer.py","asepc_stage2")
    loader.ROOT=root
    blob,d2=loader.load_stage2(stage2_path,torch.device("cpu"))
    solvent,teacher_audit=s.get_solvent_embeddings(helper,root,stage1,"cpu",args.batch_size)
    z=s.solvent_representation(raw,mix,solvent)
    expected=int(blob["model_config"]["polymer_dim"])
    if z.shape[1]+2!=expected:
        raise ValueError("Stage1 molecular width incompatible with Stage2D polymer input")
    reference=blob.get("preprocessing",{}).get("BCPs",{}).get("polymer_embedding")
    if not reference:raise KeyError("BCP polymer scaler missing in Stage2D checkpoint")
    center=np.asarray(reference["mean"],float);scale=np.asarray(reference["scale"],float)
    if len(center)!=z.shape[1] or len(scale)!=z.shape[1] or np.any(scale<=0):
        raise ValueError("Incompatible Stage2D BCP normalization")
    constant=np.zeros((len(y),expected),np.float32)
    variable=np.column_stack(((z-center)/scale,np.ones((len(y),2)))).astype(np.float32)
    # Control is a deterministic random relabeling of the five solvent vectors.
    # This preserves dimensionality/magnitude and mixing formulas.
    shuffled=solvent[np.random.default_rng(917).permutation(5)]
    zrandom=s.solvent_representation(raw,mix,shuffled)
    variable_random=np.column_stack(((zrandom-center)/scale,
                                     np.ones((len(y),2)))).astype(np.float32)
    if not np.isfinite(variable_random).all():raise ValueError("Invalid random solvent control")
    for weight in d2.parameters():weight.requires_grad_(False)
    d2.eval()
    bypass=bypass_source(d2)
    model_names={**s.MODELS,**EXTRA}
    out_preds={seed:{key:np.full(len(y),np.nan) for key in model_names}
               for seed in args.seeds}
    runs=[];fold_scores=[];histories=[];gp_warning_counts={}
    for seed in args.seeds:
        for fold,(tr,te) in enumerate(KFold(n_splits=5,shuffle=True,random_state=seed).split(y)):
            fit_seed=seed*10007+fold*103
            xtr,xte=s.preprocess_train_test(raw,mix,ids,tr,te)
            s1tr,s1te=s.lowrank_embedding(z,tr,te,args.stage1_dim,fit_seed)
            rand_tr,rand_te=s.lowrank_embedding(zrandom,tr,te,args.stage1_dim,fit_seed)
            # Exactly the Stage3 Spec2 paths for M0-M7.
            f2tr,f2te,info2=s.train_frozen_stage2(d2,xtr,xte,
                constant[tr],constant[te],y[tr],fit_seed,args)
            f12tr,f12te,info12=s.train_frozen_stage2(d2,xtr,xte,
                variable[tr],variable[te],y[tr],fit_seed+1,args)
            # Matched controls: same model width, same train/val fold, same
            # supervised adapter budget. Random seed depends only on train fold.
            random_d2=random_stage2(d2,fit_seed+77)
            frtr,frte,infor=s.train_frozen_stage2(random_d2,xtr,xte,
                constant[tr],constant[te],y[tr],fit_seed,args)
            fbtr,fbte,infob=s.train_frozen_stage2(bypass,xtr,xte,
                constant[tr],constant[te],y[tr],fit_seed,args)
            fshuffle_tr,fshuffle_te,info_shuffle=s.train_frozen_stage2(d2,xtr,xte,
                variable_random[tr],variable_random[te],y[tr],fit_seed+1,args)
            fr12tr,fr12te,info_r12=s.train_frozen_stage2(random_d2,xtr,xte,
                variable[tr],variable[te],y[tr],fit_seed+1,args)
            train_test={
                "M0_PROCESS_GP":(xtr,xte),"M1_PROCESS_SVR":(xtr,xte),
                "M2_STAGE1_GP":(np.column_stack([xtr,s1tr]),np.column_stack([xte,s1te])),
                "M3_STAGE1_SVR":(np.column_stack([xtr,s1tr]),np.column_stack([xte,s1te])),
                "M4_STAGE2_GP":(np.column_stack([xtr,f2tr]),np.column_stack([xte,f2te])),
                "M5_STAGE2_SVR":(np.column_stack([xtr,f2tr]),np.column_stack([xte,f2te])),
                "M6_STAGE12_GP":(np.column_stack([xtr,s1tr,f12tr]),np.column_stack([xte,s1te,f12te])),
                "M7_STAGE12_SVR":(np.column_stack([xtr,s1tr,f12tr]),np.column_stack([xte,s1te,f12te])),
                "C0_RANDOM_STAGE1_GP":(np.column_stack([xtr,rand_tr]),np.column_stack([xte,rand_te])),
                "C1_RANDOM_D2_GP":(np.column_stack([xtr,frtr]),np.column_stack([xte,frte])),
                "C2_BYPASS_FUSION_GP":(np.column_stack([xtr,fbtr]),np.column_stack([xte,fbte])),
                "C3_RANDOM_STAGE12_GP":(np.column_stack([xtr,rand_tr,fshuffle_tr]),
                                           np.column_stack([xte,rand_te,fshuffle_te])),
                "C4_RANDOM_D2_STAGE1_GP":(np.column_stack([xtr,s1tr,fr12tr]),
                                            np.column_stack([xte,s1te,fr12te]))}
            for name,(a,b) in train_test.items():
                algorithm="SVR" if name.endswith("SVR") else "GP"
                # Convergence-to-bound warnings are not exceptions. Capture
                # them per fit and retain totals rather than flooding console.
                with warnings.catch_warnings(record=True) as observed:
                    warnings.simplefilter("always",ConvergenceWarning)
                    pred=s.fit_regressor(algorithm,a,b,y[tr],fit_seed,args)
                for w in observed:
                    message=str(w.message)
                    kind=("GP noise near lower bound" if "noise_level" in message else
                          "GP amplitude near upper bound" if "constant_value" in message else
                          f"{w.category.__name__}: {message[:150]}")
                    gp_warning_counts[kind]=gp_warning_counts.get(kind,0)+1
                    if args.show_gp_warnings:
                        warnings.warn(message,w.category)
                out_preds[seed][name][te]=pred
                fold_scores.append({"seed":seed,"fold":fold,"model":name,**s.metric(y[te],pred)})
            histories.append({"seed":seed,"fold":fold,"n_train":len(tr),"n_test":len(te),
                "real_D2":info2,"real_Stage1_D2":info12,"random_D2":infor,
                "bypass_D2":infob,"shuffled_solvent_D2":info_shuffle,
                "random_D2_plus_Stage1":info_r12})

    for seed,pack in out_preds.items():
        for key,pred in pack.items():
            if not np.isfinite(pred).all():raise RuntimeError(f"Missing OOF predictions: {seed}/{key}")
            runs.append({"seed":seed,"model":key,**s.metric(y,pred)})
    summary={key:{metric:stats([r[metric] for r in runs if r["model"]==key])
                   for metric in ("R2","MAE","RMSE")}
             for key in model_names}
    metric_by_seed={seed:{k:next(r for r in runs if r["seed"]==seed and r["model"]==k)
                          for k in model_names} for seed in args.seeds}
    contrib=paired_contributions(metric_by_seed,args.seeds,model_names)
    boot={title:paired_bootstrap(y,out_preds,args.seeds[0],a,b,args.bootstrap)
          for title,(a,b) in PAIRS.items()}
    report={"stage":"a_sepc_contribution","n_rows":len(y),"seeds":args.seeds,
        "data":str(csv),"stage1_checkpoint":str(stage1),"stage2_checkpoint":str(stage2_path),
        "stage2_model_mode":blob.get("model_mode"),"stage1_audit":teacher_audit,
        "model_names":model_names,"summary":summary,"full_runs":runs,
        "fold_runs":fold_scores,"adapter_histories":histories,
        "gp_convergence_warning_summary":gp_warning_counts,
        "first_seed_actual_y":y.tolist(),
        "first_seed_oof_predictions":{k:v.tolist() for k,v in out_preds[args.seeds[0]].items()},
        "paired_contributions":contrib,"first_seed_row_bootstrap":boot,
        "settings":vars(args),"warnings":[
            "M0-M7 replicate Stage3 Spec2 settings and common folds; results should agree within deterministic library behavior.",
            "Stage1 uses out-of-domain small-solvent embeddings, not fixed PEDOT/PSS polymer backbone encoding.",
            "C0/C3 random controls PERMUTE solvent-to-embedding assignments; they are not new randomly initialized transformer checkpoints.",
            "C1/C4 truly reinitialize frozen Stage2D polymer and fusion submodules at matching shapes. They retain supervised train-fold process adapters.",
            "C2 bypasses fusion; parameter capacity differs, so it is an architectural ablation, not a matched-capacity pretrained-weight test.",
            "All Stage2D adapters are supervised with train-fold conductivity; improvement cannot be ascribed to unsupervised latent transfer without comparisons.",
            "Paired seed differences share the same 75 rows. Row-bootstrap CI from the first seed does not account for model refit uncertainty.",
            "Only shuffled 5-fold interpolation is evaluated; no leave-one-solvent-mixture-out or external-validation claim."]}
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/"a_sepc_contribution_outputs"
    out.mkdir(parents=True,exist_ok=True)
    json_path=out/"a_sepc_contribution.json";png_path=out/"a_sepc_contribution.png"
    json_path.write_text(json.dumps(report,ensure_ascii=False,indent=2,
        default=lambda x:x.item() if isinstance(x,np.generic) else
        x.tolist() if isinstance(x,np.ndarray) else str(x)),encoding="utf-8")
    plot(png_path,report,y,out_preds[args.seeds[0]])
    print(json.dumps({"json":str(json_path),"png":str(png_path),
       "R2":{k:round(v["R2"]["mean"],3) for k,v in summary.items()}},ensure_ascii=False))


if __name__=="__main__":main()
