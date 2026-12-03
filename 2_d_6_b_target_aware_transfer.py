#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2D.6-B: target-aware source training -> process-only PEDOT fine-tuning.

No PEDOT PSMILES is invented. EDOT/SSA SMILES are optional provenance only.
Stage2 learns a common 128D trunk from separate source process/polymer adapters;
Stage3 learns a NEW PEDOT process adapter (no polymer input) and transfers the
common trunk. This is deliberately a NEW architecture, NOT a direct load of
previous D2.1/D2.4 weights: those have no transferable shared process trunk.

All preprocessing is train-fold-only; outer test labels are only used once for
reporting. Source weighting never accesses conductivity/coverage labels.
No model weights saved. Outputs JSON and 3x3 PNG.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import RepeatedKFold, train_test_split, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import importlib.util

def module(name,path):
    s=importlib.util.spec_from_file_location(name,HERE/path)
    if s is None or s.loader is None:raise RuntimeError(f"Cannot load {path}")
    m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m)
    return m

d6a=module("stage2d6a", "2_d_6_a_target_source_similarity.py")
d1=d6a.d1;c2=d6a.c2
NAMES=("BCPs","SelfAssembly","SpinDB")
METHODS=("SVR","GP","Scratch","Equal","Process","ProcessRel",
         "OnlyBCPs","OnlySelfAssembly","OnlySpinDB")
PEDOT_NUM=("DMSO concentration (Vol%)","EG concentration (Vol%)",
           "Coating speed (mm/sec)","Coating temperature (Celsius)",
           "Post coating speed (mm/sec)","Post coating temperature (Celsius)")
PEDOT_CAT="Post-processing solvent No."

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",type=Path,required=True)
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--stage1-checkpoint",type=Path,required=True)
    p.add_argument("--stage2d6a-json",type=Path,default=None,
                   help="Optional Stage2D6A audit JSON for source-only structural reliability")
    p.add_argument("--bcp",type=Path)
    p.add_argument("--self-assembly",type=Path)
    p.add_argument("--spindb",type=Path)
    p.add_argument("--bcp-sheet",default="diblock")
    p.add_argument("--bcp-header",type=int,default=1)
    p.add_argument("--min-class",type=int,default=50)
    p.add_argument("--allow-provisional-psmiles",action="store_true")
    p.add_argument("--output",type=Path,default=HERE/"stage2d_6_b_outputs")
    p.add_argument("--device",choices=("cpu","cuda","auto"),default="cpu")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--splits",type=int,default=5)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--stage2-epochs",type=int,default=35)
    p.add_argument("--stage3-epochs",type=int,default=160)
    p.add_argument("--patience",type=int,default=22)
    p.add_argument("--batch-size",type=int,default=96)
    p.add_argument("--stage2-lr",type=float,default=.0007)
    p.add_argument("--stage3-lr",type=float,default=.001)
    p.add_argument("--fine-tune",choices=("last","full"),default="last",
                   help="last: train target adapter and last shared block; full: train shared trunk")
    p.add_argument("--edot-smiles",default=None,help="Provenance only, NOT model input")
    p.add_argument("--ssa-smiles",default=None,help="Provenance only, NOT model input")
    p.add_argument("--quick",action="store_true",help="One outer fold, short epochs")
    return p.parse_args()

def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def read_pedot(path):
    f=pd.read_csv(path)
    missing=[c for c in (*PEDOT_NUM,PEDOT_CAT,"Average conductivity (S/cm)") if c not in f]
    if missing:raise ValueError(f"Missing PEDOT columns: {missing}")
    num=f.loc[:,PEDOT_NUM].apply(pd.to_numeric,errors="coerce")
    category=f[PEDOT_CAT].astype("string").fillna("unknown").astype(str)
    x=num.copy();x[PEDOT_CAT]=category
    conductivity=pd.to_numeric(f["Average conductivity (S/cm)"],errors="coerce")
    keep=conductivity.notna()&(conductivity>0)
    if keep.sum()<20:raise ValueError("Insufficient positive conductivity rows")
    return x.loc[keep].reset_index(drop=True),np.log10(conductivity.loc[keep].to_numpy(float)),int((~keep).sum())

def feature_pipeline():
    # Fixed category vocabulary across folds is NOT required; handle unknown on test.
    num=Pipeline([("impute",SimpleImputer(strategy="median",add_indicator=False)),
                  ("scale",StandardScaler())])
    try:onehot=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
    except TypeError:onehot=OneHotEncoder(handle_unknown="ignore",sparse=False)
    return ColumnTransformer([("num",num,list(PEDOT_NUM)),("cat",onehot,[PEDOT_CAT])],
                             remainder="drop",sparse_threshold=0)

def source_data(args,device):
    frames,paths=c2.prepare_data(args)
    model,vocab,config=c2.stage1_model(args.stage1_checkpoint,device)
    bm,_,nm,tokens,units,issues=c2.structure_catalog(frames,vocab,config)
    emb=c2.encode_catalog(model,tokens,device)
    tasks=d1.prepare_tasks(args,frames,bm,nm,emb)
    return frames,paths,tasks,{"units":len(units),"issues":len(issues)}

class SourceTransfer(nn.Module):
    """Genuine common trunk, with task-specific source adapters."""
    def __init__(self,tasks):
        super().__init__()
        self.source_proc=nn.ModuleDict({n:nn.Sequential(nn.Linear(tasks[n]["process"].shape[1],96),
                nn.LayerNorm(96),nn.GELU(),nn.Linear(96,128)) for n in NAMES})
        dim=tasks[NAMES[0]]["polymer"].shape[1]
        self.source_poly=nn.Sequential(nn.Linear(dim,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,128))
        self.combine=nn.Sequential(nn.Linear(256,128),nn.GELU())
        self.trunk=nn.Sequential(nn.Linear(128,128),nn.LayerNorm(128),nn.GELU(),
                                 nn.Linear(128,128),nn.LayerNorm(128),nn.GELU())
        self.heads=nn.ModuleDict({n:nn.Linear(128,tasks[n]["outputs"]) for n in NAMES})

    def forward(self,n,p,z):
        a=self.source_proc[n](p)
        b=self.source_poly(z)
        return self.heads[n](self.trunk(self.combine(torch.cat([a,b],dim=1))+a))

def pretrain(tasks,weights,args,device,seed):
    set_seed(seed)
    net=SourceTransfer(tasks).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=args.stage2_lr,weight_decay=.015)
    class_weights={n:d1.class_weight(tasks[n],device) for n in NAMES}
    active=[n for n in NAMES if weights[n]>0]
    best=float("inf");best_state=None;stale=0;history=[]
    max_epochs=2 if args.quick else args.stage2_epochs
    for epoch in range(max_epochs):
        net.train();order={n:np.random.permutation(tasks[n]["split"]["train"]) for n in active}
        steps=max(1,max((len(v)+args.batch_size-1)//args.batch_size for v in order.values()))
        for step in range(steps):
            opt.zero_grad();total=None
            for n in active:
                ix=order[n];start=(step*args.batch_size)%len(ix)
                batch=ix[np.arange(start,start+min(args.batch_size,len(ix)))%len(ix)]
                t=tasks[n]
                y=t["target"][batch].to(device)
                logits=net(n,t["process"][batch].to(device),t["polymer"][batch].to(device))
                loss=d1.task_loss(logits,y,t,class_weights[n])
                total=loss*weights[n] if total is None else total+loss*weights[n]
            total.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        net.eval();vals={}
        with torch.no_grad():
            for n in active:
                t=tasks[n];idx=t["split"]["val"];parts=[]
                for block in np.array_split(idx,max(1,(len(idx)+255)//256)):
                    prediction=net(n,t["process"][block].to(device),t["polymer"][block].to(device))
                    value=d1.task_loss(prediction,t["target"][block].to(device),t,class_weights[n])
                    parts.append((len(block),float(value)))
                vals[n]=sum(a*b for a,b in parts)/max(sum(a for a,_ in parts),1)
        score=sum(weights[n]*vals[n] for n in active)
        history.append(float(score))
        if score<best-1e-5:
            best=score;best_state=copy.deepcopy(net.state_dict());stale=0
        else:stale+=1
        if stale>=max(5,args.patience//2):break
    net.load_state_dict(best_state)
    return {k:v.detach().cpu().clone() for k,v in net.trunk.state_dict().items()},history

class TargetModel(nn.Module):
    """PEDOT input is *only* 6 numeric + one categorical process variable."""
    def __init__(self,dim):
        super().__init__()
        self.adapter=nn.Sequential(nn.Linear(dim,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,128))
        self.trunk=nn.Sequential(nn.Linear(128,128),nn.LayerNorm(128),nn.GELU(),
                                 nn.Linear(128,128),nn.LayerNorm(128),nn.GELU())
        self.head=nn.Linear(128,1)
    def forward(self,x):return self.head(self.trunk(self.adapter(x)))[:,0]

def target_fit(x,y,trunk_state,args,device,seed):
    set_seed(seed)
    indices=np.arange(len(y));ii,jj=train_test_split(indices,test_size=.22,random_state=seed)
    model=TargetModel(x.shape[1]).to(device)
    if trunk_state is not None:model.trunk.load_state_dict(trunk_state,strict=True)
    if args.fine_tune=="last" and trunk_state is not None:
        # Frozen first block, adapted last block; preserves pretrained knowledge.
        for p in list(model.trunk[0].parameters())+list(model.trunk[1].parameters()):p.requires_grad=False
    optim=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.stage3_lr,
                            weight_decay=.02)
    xt=torch.as_tensor(x,dtype=torch.float32,device=device)
    yy=torch.as_tensor(y,dtype=torch.float32,device=device)
    mid=float(np.mean(y[ii]));scale=max(float(np.std(y[ii])),1e-5)
    best=float("inf");best_state=None;stale=0;curve=[]
    epochs=3 if args.quick else args.stage3_epochs
    for epoch in range(epochs):
        model.train();rng=np.random.default_rng(seed+epoch)
        for batch in np.array_split(rng.permutation(ii),max(1,int(np.ceil(len(ii)/32)))):
            optim.zero_grad();loss=nn.functional.smooth_l1_loss(model(xt[batch]),(yy[batch]-mid)/scale)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);optim.step()
        model.eval()
        with torch.no_grad():
            val=float(nn.functional.mse_loss(model(xt[jj]),(yy[jj]-mid)/scale))
        curve.append(val)
        if val<best-1e-5:
            best=val;best_state=copy.deepcopy(model.state_dict());stale=0
        else:stale+=1
        if stale>=min(args.patience,epochs):break
    model.load_state_dict(best_state);model.eval()
    return model,mid,scale,curve

def metric(y,p):
    return {"r2":float(r2_score(y,p)),"rmse":float(np.sqrt(mean_squared_error(y,p))),
            "mae":float(mean_absolute_error(y,p))}

def source_weights(target_train,frames,tasks,source_reliability=None):
    # Source reliability is fixed, label-free; temperature mapping uses ONLY
    # target outer-train process rows and verified Celsius source columns.
    semw=d6a.get_category_weights(None)
    semantic,_,temp=d6a.semantics(semw,target_train)
    # Stage2D6A source reliability is source-only (no PEDOT labels or test data).
    # Without its JSON use coverage alone, explicitly recording the downgrade.
    reliability=(dict(source_reliability) if source_reliability is not None else
                 {n:float(tasks[n]["coverage"]["A"]) for n in NAMES})
    refs={"BCPs":None,
          "SelfAssembly":pd.to_numeric(frames["SelfAssembly"]["BCP_Annealing_Temperature_C"],errors="coerce").to_numpy(float),
          "SpinDB":pd.to_numeric(frames["SpinDB"]["temperature_c"],errors="coerce").to_numpy(float)}
    overlap={n:d6a.overlap_temperature(refs[n],temp) if refs[n] is not None
             else {"available":False} for n in NAMES}
    scored={n:.85*semantic[n]+.15*overlap[n]["target_coverage"]
            if overlap[n]["available"] else semantic[n] for n in NAMES}
    def soft(v):return d6a.softmax_weights(v,.5)
    process=soft(scored)
    combination=soft({n:.7*scored[n]+.3*reliability[n] for n in NAMES})
    equal={n:1/3 for n in NAMES}
    policies={"Equal":equal,"Process":process,"ProcessRel":combination}
    for n in NAMES:policies["Only"+n]={k:float(k==n) for k in NAMES}
    return policies,{"semantics":semantic,"process_range_overlap":overlap,
                     "source_reliability":reliability,
                     "source_reliability_provenance":"Stage2D6A source-only audit" if source_reliability else "block A coverage proxy"}

def prepare_source(args,device):
    frames,paths,tasks,audit=source_data(args,device)
    return frames,paths,tasks,audit

def plot(records,summary,weights,source_curves,out):
    fig,ax=plt.subplots(3,3,figsize=(19,14.5),constrained_layout=True)
    fig.suptitle("Stage 2D.6-B | Target-aware source pretraining -> process-only PEDOT",fontsize=19)
    order=list(METHODS)
    for axis,key,title,better in [(ax[0,0],"r2","A | CV R² log10 ↑",True),
                                   (ax[0,1],"rmse","B | CV RMSE log10 ↓",False),
                                   (ax[0,2],"mae","C | CV MAE log10 ↓",False)]:
        vals=[summary[n][key]["mean"] for n in order]
        axis.bar(range(len(order)),vals,color=["#95a1ad"]*3+["#469e97"]*6)
        axis.set_xticks(range(len(order)),order,rotation=38,ha="right",fontsize=9)
        axis.axhline(0,color="grey",lw=.7);axis.set_title(title)
    for axis,key,title in [(ax[1,0],"r2","D | Fold R² distribution"),
                            (ax[1,1],"rmse","E | Fold RMSE distribution")]:
        vals=[[r["metrics"][n][key] for r in records] for n in order]
        axis.boxplot(vals,showfliers=True)
        axis.set_xticks(range(1,len(order)+1),order,rotation=38,ha="right");axis.set_title(title)
    axis=ax[1,2];base=np.array([r["metrics"]["Scratch"]["r2"] for r in records])
    delta=np.array([np.mean([r["metrics"][n]["r2"] for r in records]) for n in order[3:]])-base.mean()
    axis.bar(order[3:],delta,color="#d09a59");axis.axhline(0,color="black",lw=.8)
    axis.tick_params(axis="x",labelrotation=33);axis.set_title("F | Mean ΔR² vs scratch")
    axis=ax[2,0];w=np.array([[r["weights"]["ProcessRel"][n] for n in NAMES] for r in records])
    im=axis.imshow(w.T,aspect="auto",cmap="YlGnBu",vmin=0,vmax=1)
    axis.set_yticks(range(3),NAMES);axis.set_xlabel("Outer fold");axis.set_title("G | Train-fold target-aware weights")
    axis=ax[2,1]
    for n in ("Equal","Process","ProcessRel","OnlyBCPs","OnlySelfAssembly","OnlySpinDB"):
        v=source_curves.get(n,[])
        if v:axis.plot(np.arange(1,len(v)+1),v,label=n)
    axis.set_title("H | Stage2 source validation objective");axis.set_xlabel("Epoch")
    axis.legend(fontsize=7,ncol=2)
    axis=ax[2,2]
    for name in ("SVR","GP","Scratch","Equal","ProcessRel"):
        pairs=[(v,p) for r in records for v,p in zip(r["true"],r["predictions"][name])]
        if pairs:
            true,pred=np.array(pairs).T
            axis.scatter(true,pred,s=17,alpha=.28,label=name)
    lim=[min(min(r["true"]) for r in records),max(max(r["true"]) for r in records)]
    axis.plot(lim,lim,"k--",lw=.8);axis.set_xlabel("True log10(S/cm)")
    axis.set_ylabel("Predicted");axis.set_title("I | Repeated-CV parity")
    axis.legend(fontsize=7)
    for a in ax.flat:a.grid(alpha=.15)
    fig.savefig(out,dpi=155,bbox_inches="tight");plt.close(fig)

def main():
    args=arguments()
    if not args.allow_provisional_psmiles:
        raise SystemExit("Required for source datasets: --allow-provisional-psmiles")
    if args.threads<1 or args.splits<2 or args.repeats<1:raise ValueError("Invalid threads/CV configuration")
    torch.set_num_threads(args.threads)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else
                        "cpu" if args.device=="auto" else args.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise ValueError("CUDA unavailable")
    out=args.output.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    x,y,discarded=read_pedot(args.target)
    print(f"[PEDOT] rows={len(y)} discarded={discarded}; polymer input=NONE",flush=True)
    frames,paths,tasks,audit=prepare_source(args,device)
    source_reliability=None
    if args.stage2d6a_json is not None:
        a=json.loads(args.stage2d6a_json.read_text(encoding="utf-8"))
        source_reliability={n:float(a["source_reliability_scores"][n]["score"]) for n in NAMES}
        if str(a.get("run",{}).get("stage1_sha256"))!=str(c2.file_sha(args.stage1_checkpoint)):
            raise ValueError("Stage2D6A JSON was built from a different Stage1 checkpoint")
    folds=list(RepeatedKFold(n_splits=args.splits,n_repeats=args.repeats,
                             random_state=args.seed).split(x))
    if args.quick:folds=folds[:1]
    print(f"[FOLDS] {len(folds)}; policies=6; model weights are not saved",flush=True)
    # Only Stage2 source data (fixed) and target training process metadata
    # influence pretraining. Identical weights/policy may be reused in memory.
    cache={};history={};records=[]
    for fold,(train,test) in enumerate(folds):
        policies,proof=source_weights(x.iloc[train],frames,tasks,source_reliability)
        train_seed=args.seed+fold*47
        prep=feature_pipeline();tr=prep.fit_transform(x.iloc[train]);te=prep.transform(x.iloc[test])
        tr=np.asarray(tr,np.float32);te=np.asarray(te,np.float32)
        yp={};details={}
        for name in METHODS:
            if name=="SVR":
                sv=SVR(C=10.,epsilon=.15,gamma="scale");sv.fit(tr,y[train]);yp[name]=sv.predict(te)
            elif name=="GP":
                kernel=ConstantKernel(1.,(1e-2,1e2))*Matern(length_scale=1.,nu=1.5)+WhiteKernel(.1)
                gp=GaussianProcessRegressor(kernel=kernel,normalize_y=True,random_state=train_seed,n_restarts_optimizer=0)
                gp.fit(tr,y[train]);yp[name]=gp.predict(te)
            else:
                state=None
                if name!="Scratch":
                    key=(name,tuple(round(policies[name][n],7) for n in NAMES))
                    if key not in cache:
                        print(f"[STAGE2] policy={name} weights={policies[name]}",flush=True)
                        state,curve=pretrain(tasks,policies[name],args,device,args.seed+len(cache)*29+100)
                        cache[key]=state;history.setdefault(name,curve)
                    state=cache[key]
                model,mu,sigma,curve=target_fit(tr,y[train],state,args,device,train_seed)
                with torch.no_grad():
                    p=model(torch.tensor(te,dtype=torch.float32,device=device)).cpu().numpy()
                yp[name]=p*sigma+mu
                details[name]={"best_inner_val_loss":min(curve),"epochs":len(curve)}
        measurements={k:metric(y[test],p) for k,p in yp.items()}
        records.append({"fold":fold,"train_indices":train.tolist(),"test_indices":test.tolist(),
                        "weights":policies,"weight_evidence":proof,"metrics":measurements,
                        "true":y[test].tolist(),"predictions":{k:v.tolist() for k,v in yp.items()},
                        "target_fit":details})
        leaders=sorted(((n,measurements[n]["r2"]) for n in METHODS),key=lambda t:-t[1])[:3]
        print(f"[FOLD {fold+1}/{len(folds)}] top R²: {[(n,round(v,3)) for n,v in leaders]}",flush=True)
    summary={}
    for n in METHODS:
        summary[n]={}
        for k in ("r2","rmse","mae"):
            scores=np.array([r["metrics"][n][k] for r in records],float)
            summary[n][k]={"mean":float(scores.mean()),"sd":float(scores.std(ddof=1)) if len(scores)>1 else None,
                           "values":scores.tolist()}
    # Pooled OOF metric is a descriptive diagnostic, not a replacement for
    # per-fold group analysis or independent prospective validation.
    for n in METHODS:
        truth=np.array([v for r in records for v in r["true"]])
        predictions=np.array([v for r in records for v in r["predictions"][n]])
        summary[n]["pooled_oof"]=metric(truth,predictions)
    p_json=out/"2_d_6_b_target_aware_transfer.json"
    p_png=out/"2_d_6_b_target_aware_transfer.png"
    report={"stage":"2D.6-B","created_utc":datetime.now(timezone.utc).isoformat(),
            "objective":"PEDOT conductivity log10(S/cm)","n_rows":len(y),"discarded":discarded,
            "source_paths":{k:str(v) for k,v in paths.items()},
            "checkpoint":str(args.stage1_checkpoint),"source_structure_audit":audit,
            "PEDOT_polymer_input":"NONE; process-only target adapter",
            "edot_ssa_provenance":{"EDOT_SMILES":args.edot_smiles,"SSA_SMILES":args.ssa_smiles,
                                   "consumed_by_model":False},
            "architecture":"Source-specific process adapters + Stage1-derived polymer branch + shared trunk; target process-only adapter + transferred trunk",
            "important_difference":"New common trunk; not directly weight-compatible with Stage2D.1/D.4 checkpoints",
            "evaluation":{"split":"RepeatedKFold", "n_splits":args.splits,"repeats":args.repeats,
                          "quick":args.quick,"fine_tune":args.fine_tune,
                          "inner_validation":"22% of each outer training fold, random by seed",
                          "target_labels_used_for_source_weights":False,
                          "weights_fit_only_on_outer_train_process_rows":True},
            "methods":list(METHODS),"summary":summary,"folds":records,"source_histories":history,
            "cautions":["The sources differ in labels and process physics; semantically similar does not mean transferable",
                        "Source representation reliability uses structure coverage, not predictive target performance",
                        "Random CV can share post-solvent identities across train/test; test leave-solvent-out separately",
                        "Stage2 pretraining uses group held-out validation; PEDOT inner validation remains row-wise",
                        "Same PEDOT chemistry is fixed and not represented; transferred trunk is process-pattern prior"]}
    p_json.write_text(json.dumps(c2.jsonable(report),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    plot(records,summary,None,history,p_png)
    print(f"[DONE] {p_json}\n       {p_png}\n       No new PT checkpoints",flush=True)

if __name__=="__main__":main()
