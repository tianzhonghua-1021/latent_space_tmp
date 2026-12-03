#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 3.2 | PEDOT:PSS transfer optimization (NO weight exports).

Nested training-only model selection; repeated outer K-fold and leave-one-post-
solvent-category-out. All networks use the same fixed Stage2D.1 fusion weights
unless explicitly marked random or partially unfrozen.

Methods: SVR_TUNED, GP_TUNED, RF_REFERENCE, PROCESS_MLP,
         FROZEN_RANDOM, FROZEN_STAGE2, BOTTLENECK_16, BOTTLENECK_32,
         PARTIAL_FINETUNE, SVR_PLUS_FROZEN_RESIDUAL.

Requires 3_1_pedot_frozen_transfer.py plus its sibling dependencies.
Output: exactly ONE JSON and ONE 3x3 PNG; NO new model weights saved.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold, GroupKFold, train_test_split
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parent


def import_parent():
    path = ROOT / "3_1_pedot_frozen_transfer.py"
    if not path.exists():
        raise FileNotFoundError(f"Place 3_1_pedot_frozen_transfer.py in {ROOT}")
    spec = importlib.util.spec_from_file_location("stage3_1_reuse", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s31 = import_parent()
METHODS = ("SVR_TUNED", "GP_TUNED", "RF_REFERENCE", "PROCESS_MLP",
           "FROZEN_RANDOM", "FROZEN_STAGE2", "BOTTLENECK_16",
           "BOTTLENECK_32", "PARTIAL_FINETUNE", "SVR_PLUS_FROZEN_RESIDUAL")
NETWORKS = METHODS[3:9]


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path(r"D:\TJU\Automatic experiment\DIRL-BO\PEDOT_PSS_dataset.csv"))
    p.add_argument("--stage2-checkpoint",type=Path,required=True)
    p.add_argument("--stage1-checkpoint",type=Path)
    p.add_argument("--pedot-psmiles",type=str)
    p.add_argument("--pss-psmiles",type=str)
    p.add_argument("--output",type=Path,default=ROOT/"stage3_2_outputs")
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--splits",type=int,default=5)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--epochs",type=int,default=120)
    p.add_argument("--patience",type=int,default=15)
    p.add_argument("--loss",choices=["huber","mse"],default="mse")
    p.add_argument("--selection-metric",choices=["mae","rmse"],default="rmse")
    p.add_argument("--disable-group-test",action="store_true")
    p.add_argument("--quick",action="store_true",help="2 outer folds, 2 epochs; pipeline check")
    return p.parse_args()


class TransferNet(nn.Module):
    """Trainable PEDOT process adapter/head + optionally frozen Stage2 fusion."""
    def __init__(self,input_dim,source,mode,seed):
        super().__init__()
        s31.seed_all(seed)
        self.mode=mode
        bottleneck=16 if mode=="BOTTLENECK_16" else 32 if mode=="BOTTLENECK_32" else None
        if bottleneck:
            self.process=nn.Sequential(nn.Linear(input_dim,bottleneck),nn.GELU(),
                                       nn.Linear(bottleneck,128),nn.LayerNorm(128),nn.GELU())
        else:
            self.process=nn.Sequential(nn.Linear(input_dim,128),nn.LayerNorm(128),nn.GELU(),
                                       nn.Linear(128,128),nn.GELU())
        self.head=nn.Sequential(nn.GELU(),nn.Dropout(.12),nn.Linear(128,1))
        if mode!="PROCESS_MLP":
            import copy
            self.polymer=copy.deepcopy(source.polymer)
            self.fuse=copy.deepcopy(source.fuse)
            if mode=="FROZEN_RANDOM":
                for module in (self.polymer,self.fuse):
                    for layer in module.modules():
                        if hasattr(layer,"reset_parameters"):layer.reset_parameters()
            for block in (self.polymer,self.fuse):
                block.eval()
                for p in block.parameters():p.requires_grad_(False)
            if mode=="PARTIAL_FINETUNE":
                # Release only final fusion affine + LayerNorm, not the entire
                # shared network. This is a true partial weight update.
                for idx in (3,4):
                    for p in self.fuse[idx].parameters():p.requires_grad_(True)
        else:
            self.polymer=None
            self.fuse=None

    def train(self,mode=True):
        super().train(mode)
        if self.polymer is not None:
            self.polymer.eval()
            self.fuse.eval()  # preserve pretrained dropout behavior
        return self

    def forward(self,x,polymer_vector):
        proc=self.process(x)
        if self.polymer is None:
            z=proc
        else:
            z=self.fuse(torch.cat([proc,self.polymer(polymer_vector)],dim=1))+proc
        return self.head(z)[:,0]


def fit_network(mode,x_train,y_train,x_test,stage2,polymer,args,seed,device):
    """Inner train/validation early stop; never look at outer-test targets."""
    s31.seed_all(seed)
    ids_train,ids_val=train_test_split(np.arange(len(y_train)),test_size=.22,random_state=seed)
    center=float(np.mean(y_train[ids_train]))
    scale=float(max(np.std(y_train[ids_train]),1e-6))
    X=torch.tensor(x_train,dtype=torch.float32,device=device)
    T=torch.tensor(x_test,dtype=torch.float32,device=device)
    Y=torch.tensor((y_train-center)/scale,dtype=torch.float32,device=device)
    P=torch.tensor(polymer,dtype=torch.float32,device=device)[None,:]
    net=TransferNet(x_train.shape[1],stage2,mode,seed).to(device)
    base_params=[p for p in list(net.process.parameters())+list(net.head.parameters()) if p.requires_grad]
    param_groups=[{"params":base_params,"lr":4e-4}]
    if mode=="PARTIAL_FINETUNE":
        param_groups.append({"params":[p for p in net.fuse.parameters() if p.requires_grad],"lr":2e-5})
    opt=torch.optim.AdamW(param_groups,weight_decay=.04)
    best,weights,best_epoch,stale=np.inf,None,0,0
    trace=[]
    for epoch in range(1,3 if args.quick else args.epochs+1):
        net.train()
        batches=np.array_split(np.random.permutation(ids_train),max(1,(len(ids_train)+23)//24))
        for ids in batches:
            opt.zero_grad()
            pred=net(X[ids],P.expand(len(ids),-1))
            loss=(nn.functional.mse_loss(pred,Y[ids]) if args.loss=="mse" else
                  nn.functional.smooth_l1_loss(pred,Y[ids]))
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v=net(X[ids_val],P.expand(len(ids_val),-1))
            if args.selection_metric=="rmse":
                score=float(torch.sqrt(torch.mean((v-Y[ids_val])**2)).item())
            else:
                score=float(torch.mean(torch.abs(v-Y[ids_val])).item())
        trace.append({"epoch":epoch,"val_objective":score})
        if score<best-1e-7:
            best,stale,best_epoch=score,0,epoch
            weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        else:
            stale+=1
            if stale>=args.patience:break
    net.load_state_dict(weights,strict=True)
    net.eval()
    with torch.no_grad():
        prediction=net(T,P.expand(len(T),-1)).cpu().numpy()*scale+center
    return prediction,{"best_epoch":best_epoch,"inner_val_objective":float(best),
                       "train_rows":len(ids_train),"inner_val_rows":len(ids_val),
                       "train_loss":args.loss,"val_metric":args.selection_metric}


def pick_estimator(name,x,y,args,seed):
    """All hyperparameter selection entirely inside the OUTER training data."""
    cv=KFold(n_splits=3,shuffle=True,random_state=seed)
    metric="neg_mean_absolute_error" if args.selection_metric=="mae" else "neg_root_mean_squared_error"
    if name=="SVR_TUNED":
        param={"C":[1.,10.,30.],"epsilon":[.05,.2],"gamma":["scale",.05]}
        search=GridSearchCV(SVR(kernel="rbf"),param,cv=cv,scoring=metric,n_jobs=1,refit=True)
        search.fit(x,y)
        return search.best_estimator_,{"best_params":search.best_params_,"best_inner_score":float(search.best_score_)}
    if name=="GP_TUNED":
        # Kernel candidates tested by training-only inner CV; no outer-test tuning.
        candidates=[]
        for length in (.5,1.5,4.):
            for noise in (.03,.2):
                kernel=ConstantKernel(1.0,constant_value_bounds="fixed")*Matern(
                    length_scale=length,length_scale_bounds="fixed",nu=1.5)+WhiteKernel(
                    noise_level=noise,noise_level_bounds="fixed")
                candidates.append((length,noise,GaussianProcessRegressor(
                    kernel=kernel,normalize_y=True,optimizer=None,random_state=seed)))
        best,chosen,params=-np.inf,None,None
        from sklearn.model_selection import cross_val_score
        for length,noise,model in candidates:
            trial=float(np.mean(cross_val_score(model,x,y,cv=cv,scoring=metric,n_jobs=1)))
            if trial>best:
                best,chosen,params=trial,model,{"length_scale":length,"noise_level":noise}
        chosen.fit(x,y)
        return chosen,{"best_params":params,"best_inner_score":best}
    raise ValueError(name)


def oof_svr_predictions(x,y,selected_svr,seed):
    """Construct true out-of-fold base predictions for residual labels."""
    cv=KFold(n_splits=3,shuffle=True,random_state=seed+505)
    oof=np.full(len(y),np.nan,dtype=float)
    for tr,va in cv.split(x):
        base=clone(selected_svr)
        base.fit(x[tr],y[tr])
        oof[va]=base.predict(x[va])
    if not np.all(np.isfinite(oof)):
        raise AssertionError("Incomplete residual OOF predictions")
    return oof


def outer_folds(data,args):
    if args.quick:
        iterator=RepeatedKFold(n_splits=5,n_repeats=1,random_state=args.seed).split(data)
        for i,(tr,te) in enumerate(iterator):
            if i==2:break
            yield "repeated_cv",i,tr,te,None
        return
    for i,(tr,te) in enumerate(RepeatedKFold(n_splits=args.splits,n_repeats=args.repeats,
                                              random_state=args.seed).split(data)):
        yield "repeated_cv",i,tr,te,None
    if not args.disable_group_test:
        group=data[s31.CATEGORICAL[0]].astype(str).to_numpy()
        for i,(tr,te) in enumerate(GroupKFold(n_splits=len(np.unique(group))).split(data,groups=group)):
            yield "leave_postsolvent_out",i,tr,te,sorted(set(group[te]))


def scoring(truth,pred):
    t=np.asarray(truth,dtype=float)
    p=np.asarray(pred,dtype=float)
    return {"n":len(t),"r2_log10":float(r2_score(t,p)) if len(t)>1 else None,
            "rmse_log10":float(np.sqrt(mean_squared_error(t,p))),
            "mae_log10":float(mean_absolute_error(t,p)),
            "mae_s_cm":float(mean_absolute_error(10**t,10**np.clip(p,-15,10)))}


def summarize(folds):
    out={}
    for family in sorted(set(f["family"] for f in folds)):
        subset=[f for f in folds if f["family"]==family]
        out[family]={}
        for method in METHODS:
            pieces=[f["metrics"][method] for f in subset]
            details={}
            for metric in ("r2_log10","rmse_log10","mae_log10","mae_s_cm"):
                values=np.asarray([p[metric] for p in pieces],dtype=float)
                details[metric]={"mean":float(values.mean()),
                                 "std":float(values.std(ddof=1)) if len(values)>1 else None}
            # Pooled out-of-fold metrics avoid the tiny-denominator problem
            # of averaging group-wise R2 across small solvent categories.
            y_all=np.concatenate([np.asarray(f["y_true_log10"]) for f in subset])
            p_all=np.concatenate([np.asarray(f["predictions_log10"][method]) for f in subset])
            details["pooled_oof"] = scoring(y_all,p_all)
            out[family][method]=details
    return out


def run(data,y,args,source,polymer,device):
    output=[]
    for family,index,tr,te,held in outer_folds(data,args):
        preprocess=s31.make_pipeline()
        Xtr=np.asarray(preprocess.fit_transform(data.iloc[tr]),dtype=np.float32)
        Xte=np.asarray(preprocess.transform(data.iloc[te]),dtype=np.float32)
        Xtr=np.nan_to_num(Xtr,nan=0.0,posinf=0.0,neginf=0.0)
        Xte=np.nan_to_num(Xte,nan=0.0,posinf=0.0,neginf=0.0)
        yt=y[tr]
        entry={"family":family,"fold":index,"train_indices":tr.tolist(),"test_indices":te.tolist(),
               "heldout_postsolvents":held,"y_true_log10":y[te].tolist(),
               "metrics":{},"predictions_log10":{},"selection":{}}

        for model in ("SVR_TUNED","GP_TUNED"):
            fit,config=pick_estimator(model,Xtr,yt,args,args.seed+index)
            pred=fit.predict(Xte)
            entry["selection"][model]=config
            entry["predictions_log10"][model]=np.asarray(pred).tolist()
            entry["metrics"][model]=scoring(y[te],pred)
            if model=="SVR_TUNED":
                tuned_svr=fit
                base_test=np.asarray(pred,dtype=float)
        rf=RandomForestRegressor(n_estimators=200,min_samples_leaf=2,
                                 random_state=args.seed+index,n_jobs=1).fit(Xtr,yt)
        rfp=rf.predict(Xte)
        entry["predictions_log10"]["RF_REFERENCE"]=rfp.tolist()
        entry["metrics"]["RF_REFERENCE"]=scoring(y[te],rfp)

        for k,model in enumerate(NETWORKS):
            pred,selection=fit_network(model,Xtr,yt,Xte,source,polymer,args,
                                       args.seed+index*83+k,device)
            entry["selection"][model]=selection
            entry["predictions_log10"][model]=pred.tolist()
            entry["metrics"][model]=scoring(y[te],pred)

        # Cross-fitted residual target: the target for row i uses a base SVR
        # that did not fit y_i. The residual network never sees outer test y.
        oof_base=oof_svr_predictions(Xtr,yt,tuned_svr,args.seed+index)
        residuals=yt-oof_base
        correction,resid_selection=fit_network("FROZEN_STAGE2",Xtr,residuals,Xte,
                                                source,polymer,args,args.seed+index*83+91,device)
        combined=base_test+correction
        entry["selection"]["SVR_PLUS_FROZEN_RESIDUAL"]={"base":entry["selection"]["SVR_TUNED"],
                                                         "residual_network":resid_selection,
                                                         "base_oof_rmse":float(np.sqrt(np.mean(residuals**2)))}
        entry["predictions_log10"]["SVR_PLUS_FROZEN_RESIDUAL"]=combined.tolist()
        entry["metrics"]["SVR_PLUS_FROZEN_RESIDUAL"]=scoring(y[te],combined)
        output.append(entry)
        if args.quick or index%5==0:
            print(f"[{family} {index}] n={len(te)} "
                  f"SVR={entry['metrics']['SVR_TUNED']['r2_log10']:.3f} "
                  f"Stage2={entry['metrics']['FROZEN_STAGE2']['r2_log10']:.3f} "
                  f"Residual={entry['metrics']['SVR_PLUS_FROZEN_RESIDUAL']['r2_log10']:.3f}",flush=True)
    return output,summarize(output)


def plot(folds,summary,figure):
    fig,ax=plt.subplots(3,3,figsize=(20,14),constrained_layout=True)
    fig.suptitle("Stage 3.2 | PEDOT:PSS transfer optimization",fontsize=19)
    labels=["SVR","GP","RF","MLP","RndFusion","Frozen","Bottle16","Bottle32","Partial","Residual"]
    palette=["#929faf"]*3+["#d9a367","#a889bd","#409c96","#88b2c4","#6d8fc4","#be7b8a","#6f9b71"]
    cv=summary.get("repeated_cv",{})
    leave=summary.get("leave_postsolvent_out",{})
    def bars(axis,data,metric,title,pooled=False):
        arr=[data[m]["pooled_oof"][metric] if pooled else data[m][metric]["mean"] for m in METHODS]
        axis.bar(range(len(arr)),arr,color=palette)
        axis.set_xticks(range(len(arr)),labels,rotation=35,ha="right",fontsize=8)
        axis.axhline(0,color="#444",lw=.8)
        axis.set_title(title)
    bars(ax[0,0],cv,"r2_log10","A | Repeated CV R² log10")
    bars(ax[0,1],cv,"rmse_log10","B | Repeated CV RMSE log10 ↓")
    bars(ax[0,2],cv,"mae_log10","C | Repeated CV MAE log10 ↓")
    if leave:
        bars(ax[1,0],leave,"r2_log10","D | Leave-solvent-out pooled R²",pooled=True)
        bars(ax[1,1],leave,"mae_log10","E | Leave-solvent-out pooled MAE",pooled=True)
    else:
        for axis in ax[1,:2]:
            axis.text(.5,.5,"Not run in quick mode",ha="center",transform=axis.transAxes)
            axis.set_title("Leave-solvent-out skipped")
    fold_cv=[f for f in folds if f["family"]=="repeated_cv"]
    ax[1,2].boxplot([[f["metrics"][m]["r2_log10"] for f in fold_cv] for m in METHODS],showfliers=True)
    ax[1,2].set_xticks(range(1,len(labels)+1),labels,rotation=35,fontsize=8)
    ax[1,2].axhline(0,color="#444",lw=.8)
    ax[1,2].set_title("F | Fold R² distribution")
    for axis,method,title in ((ax[2,0],"SVR_TUNED","G | Tuned SVR parity"),
                              (ax[2,1],"FROZEN_STAGE2","H | Frozen Stage2 parity"),
                              (ax[2,2],"SVR_PLUS_FROZEN_RESIDUAL","I | Residual parity")):
        # Restrict to first 5 folds; each record appears once within a repeat.
        first=fold_cv[:5]
        yy=np.concatenate([f["y_true_log10"] for f in first])
        pp=np.concatenate([f["predictions_log10"][method] for f in first])
        axis.scatter(yy,pp,s=21,alpha=.65,color="#439b95")
        lim=[float(min(yy.min(),pp.min())),float(max(yy.max(),pp.max()))]
        axis.plot(lim,lim,"--",color="#555",lw=1)
        axis.set_xlabel("True log10(S/cm)")
        axis.set_ylabel("Predicted log10(S/cm)")
        axis.set_title(title)
    for axis in ax.ravel():axis.grid(axis="y",alpha=.14)
    fig.savefig(figure,dpi=165,bbox_inches="tight")
    plt.close(fig)


def main():
    args=cli()
    if args.splits<3 or args.repeats<1:raise ValueError("splits >=3 and repeats >=1 required")
    torch.set_num_threads(max(1,args.threads))
    s31.seed_all(args.seed)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else
                        "cpu" if args.device=="auto" else args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    data,y,y_raw,excluded=s31.read_data(args.data)
    blob,source=s31.load_stage2(args.stage2_checkpoint,device)
    polymer,polymer_meta=s31.polymer_vector(args,blob,device)
    print(f"[DATA] rows={len(data)} target=log10 conductivity; 7 process variables")
    print(f"[SOURCE] Stage2 D2 frozen; polymer input={polymer_meta['mode']}")
    folds,summary=run(data,y,args,source,polymer,device)
    output=args.output.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    path_json=output/"3_2_pedot_transfer_optimization.json"
    path_png=output/"3_2_pedot_transfer_optimization.png"
    payload={"stage":"3.2","created_utc":datetime.now(timezone.utc).isoformat(),
             "data":{"path":str(args.data),"sha256":s31.sha256(args.data),"n":len(data),
                     "excluded":excluded,"target":"log10 average conductivity S/cm",
                     "numerical":s31.NUMERIC,"categorical":s31.CATEGORICAL},
             "stage2":{"path":str(args.stage2_checkpoint),"sha256":s31.sha256(args.stage2_checkpoint),
                       "frozen_source_fusion":True,"partial_mode_last_fusion_affine_unfrozen":True,
                       "polymer_input":polymer_meta,"new_weights_saved":False},
             "protocol":{"outer_repeats":1 if args.quick else args.repeats,
                         "outer_splits":5 if args.quick else args.splits,
                         "seed":args.seed,"quick":args.quick,"epochs":2 if args.quick else args.epochs,
                         "patience":args.patience,"loss":args.loss,"selection_metric":args.selection_metric,
                         "SVR_GP_selection":"3-fold CV within each outer training fold only",
                         "neural_early_stopping":"held-out 22% of each outer training fold only",
                         "residual_training":"3-fold out-of-fold base predictions within outer training fold",
                         "target_transform":"log10 conductivity for all models"},
             "summary":summary,"folds":folds,
             "limitations":["With no explicit verified PSMILES, polymer embedding remains a constant train-mean placeholder.",
                            "Fixed polymer chemistry is not identifiable within 75 PEDOT:PSS rows.",
                            "Only the final Stage2 fusion affine/normalization is unfrozen for PARTIAL_FINETUNE.",
                            "Residual OOF targets are honest at each row, but downstream residual early stopping is not fully nested to the OOF base-generation procedure.",
                            "Leave-category-out R² for tiny groups is unstable; pooled OOF R² is primary.",
                            "Repeat-CV test-fold scores are correlated; the mean/std are descriptive, not confidence intervals.",
                            "Optimization of raw conductivity MAE would require a separate target/loss study.",
                            "No new weights are saved; trained adapters and models are discarded after predictions."],
             "outputs":{"json":path_json.name,"png":path_png.name}}
    # Persist JSON before plotting so Matplotlib errors cannot erase training results.
    path_json.write_text(json.dumps(s31.json_safe(payload),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(f"[SAVED] {path_json}",flush=True)
    plot(folds,summary,path_png)
    print(f"[DONE] {path_png}",flush=True)


if __name__=="__main__":main()
