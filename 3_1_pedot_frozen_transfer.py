#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 3.1 | PEDOT:PSS process-only conductivity transfer benchmark.

Uses a FROZEN Stage 2D.1 shared fusion checkpoint. The existing Stage2 polymer
projector and fusion layers never update; a NEW PEDOT-specific process input
adapter and regression head are trained within each CV training fold. NO new
weights are saved. Includes matched frozen-random-fusion and process-MLP
controls alongside Dummy/Ridge/SVR/RF/GP.

IMPORTANT: PEDOT:PSS is a FIXED polymer system across all rows. By default the
polymer vector uses the *BCP training-mean* Stage2 normalized representation
and missingness flags [0,0] (no claim to encode actual PEDOT/PSS chemistry).
Optionally provide verified --pedot-psmiles and --pss-psmiles together AND the
original --stage1-checkpoint to use actual repeat-unit candidate embeddings.
This still cannot establish polymer-transfer benefits within one fixed system.

Outputs exactly ONE JSON and ONE multi-panel PNG; NEVER saves model weights.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
from datetime import datetime, timezone
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold, GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
NUMERIC = ["DMSO concentration (Vol%)", "EG concentration (Vol%)",
           "Coating speed (mm/sec)", "Coating temperature (Celsius)",
           "Post coating speed (mm/sec)", "Post coating temperature (Celsius)"]
CATEGORICAL = ["Post-processing solvent No."]
TARGET = "Average conductivity (S/cm)"
METHODS = ["Dummy", "Ridge", "SVR_RBF", "RandomForest", "GP_Matern",
           "Process_MLP", "FrozenRandomFusion", "FrozenStage2D1"]


def import_local(filename, identifier):
    path = ROOT / filename
    if not path.exists():
        raise FileNotFoundError(f"Companion Python script is required: {path}")
    spec = importlib.util.spec_from_file_location(identifier, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(r"D:\TJU\Automatic experiment\DIRL-BO\PEDOT_PSS_dataset.csv"))
    p.add_argument("--stage2-checkpoint", type=Path, required=True,
                   help="Stage2 D2_SHARED_FUSION_multitask_encoder.pt")
    p.add_argument("--stage1-checkpoint", type=Path)
    p.add_argument("--pedot-psmiles", type=str, default=None)
    p.add_argument("--pss-psmiles", type=str, default=None)
    p.add_argument("--output", type=Path, default=ROOT / "stage3_1_outputs")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--quick", action="store_true", help="2 folds, 2 epochs, pipeline check")
    p.add_argument("--disable-group-test", action="store_true",
                   help="Skip leave-one-post-solvent-category-out evaluation")
    return p.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(data):
    if isinstance(data, dict): return {str(k): json_safe(v) for k,v in data.items()}
    if isinstance(data, (tuple, list)): return [json_safe(v) for v in data]
    if isinstance(data, np.ndarray): return json_safe(data.tolist())
    if isinstance(data, (np.integer,)): return int(data)
    if isinstance(data, (np.floating,)): return json_safe(float(data))
    if isinstance(data, (np.bool_,)): return bool(data)
    if isinstance(data, float) and not np.isfinite(data): return None
    return data


def seed_all(value):
    random.seed(int(value))
    np.random.seed(int(value))
    torch.manual_seed(int(value))


def read_data(path):
    data = pd.read_csv(path, encoding="utf-8-sig")
    fields = [*NUMERIC, *CATEGORICAL, TARGET]
    missing = [name for name in fields if name not in data]
    if missing: raise ValueError(f"Data is missing required columns: {missing}")
    for col in [*NUMERIC,TARGET]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data[CATEGORICAL[0]] = data[CATEGORICAL[0]].astype("string").fillna("<MISSING>")
    valid = np.isfinite(data[TARGET]) & (data[TARGET] > 0)
    discarded = int((~valid).sum())
    data = data.loc[valid].reset_index(drop=True)
    if len(data) < 20: raise ValueError("Insufficient valid conductivity observations")
    y_raw = data[TARGET].to_numpy(dtype=float, copy=True)
    return data, np.log10(y_raw), y_raw, discarded


def make_pipeline():
    numerical = Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())])
    cats = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num",numerical,NUMERIC),("cat",cats,CATEGORICAL)],sparse_threshold=0)


def baseline_models(seed):
    from sklearn.svm import SVR
    return {"Dummy": DummyRegressor(strategy="mean"),
            "Ridge": Ridge(alpha=5.0),
            "SVR_RBF": SVR(C=5.0, epsilon=.2, gamma="scale"),
            "RandomForest": RandomForestRegressor(n_estimators=220,min_samples_leaf=2,
                                                   random_state=seed,n_jobs=1),
            "GP_Matern": GaussianProcessRegressor(
                kernel=ConstantKernel(1.0, constant_value_bounds="fixed")*
                       Matern(length_scale=2.0,length_scale_bounds="fixed",nu=1.5)+
                       WhiteKernel(noise_level=.1,noise_level_bounds="fixed"),
                normalize_y=True,optimizer=None,random_state=seed)}


def load_stage2(ckpt, device):
    # Module import only: no dataset loading/training occurs.
    module = import_local("2_d_1_mesoscale_encoder.py", "stage3_d1")
    blob = torch.load(ckpt, map_location="cpu", weights_only=True)
    if blob.get("model_mode") != "D2_SHARED_FUSION":
        raise ValueError("Expected D2_SHARED_FUSION checkpoint; received " + str(blob.get("model_mode")))
    cfg = blob["model_config"]
    fused = module.MesoscaleModel(**{k:cfg[k] for k in
                                    ("process_dims","polymer_dim","outputs","fusion","shared")})
    fused.load_state_dict(blob["model_state"], strict=True)
    fused.to(device).eval()
    for param in fused.parameters(): param.requires_grad_(False)
    return blob, fused


def polymer_vector(args, blob, device):
    n = int(blob["model_config"]["polymer_dim"])
    if n < 3: raise RuntimeError("Unexpected Stage2 polymer input dimension")
    if bool(args.pedot_psmiles) != bool(args.pss_psmiles):
        raise ValueError("Specify BOTH --pedot-psmiles and --pss-psmiles, or neither")
    if args.pedot_psmiles is None:
        return np.zeros(n,dtype=np.float32), {"mode":"train_mean_placeholder",
                 "source":"All normalized polymer embedding channels set to training mean (0); flags=0,0",
                 "actual_pedot_pss_chemistry_encoded":False}
    if args.stage1_checkpoint is None:
        raise ValueError("Explicit PSMILES requires --stage1-checkpoint")
    c2 = import_local("2_c_2_frozen_transfer.py", "stage3_c2")
    stage1, vocab, cfg = c2.stage1_model(args.stage1_checkpoint, device)
    vectors = []
    for unit in (args.pedot_psmiles,args.pss_psmiles):
        tokens, issue = c2.token_for_unit(unit,vocab,cfg["max_len"])
        if issue is not None:
            raise ValueError(f"PSMILES cannot be tokenized with Stage1 checkpoint: {issue}")
        vectors.append(c2.encode_catalog(stage1,tokens[None,:],device)[0])
    raw = np.concatenate([vectors[0], vectors[1], np.abs(vectors[0]-vectors[1])])
    reference = blob["preprocessing"].get("BCPs",{}).get("polymer_embedding")
    if not reference:
        raise KeyError("D2 checkpoint lacks BCP polymer embedding preprocessing reference")
    mean = np.asarray(reference["mean"],dtype=np.float32)
    scale = np.asarray(reference["scale"],dtype=np.float32)
    if len(raw)+2 != n or len(raw)!=len(mean):
        raise ValueError("Stage1 embedding shape incompatible with Stage2 D2 reference scaler")
    standardized = (raw-mean)/scale
    return np.r_[standardized,[1.,1.]].astype(np.float32), {
        "mode":"explicit_unverified_repeat_units","actual_pedot_pss_chemistry_encoded":True,
        "note":"Site-marked candidates supplied by user; not validated doped-polymer/full-repeat-chain equivalence",
        "stage1_checkpoint_sha256":sha256(args.stage1_checkpoint),
        "pedot_candidate":args.pedot_psmiles,"pss_candidate":args.pss_psmiles,
        "reference_scaler":"Stage2D1 BCPs polymer_embedding"}


class TransferNetwork(nn.Module):
    def __init__(self, input_dim, frozen_source, polymer_dim, mode):
        super().__init__()
        self.mode = mode
        self.process = nn.Sequential(nn.Linear(input_dim,128), nn.LayerNorm(128), nn.GELU(),
                                     nn.Linear(128,128), nn.GELU())
        self.head = nn.Sequential(nn.GELU(),nn.Dropout(.1),nn.Linear(128,1))
        if mode == "Process_MLP":
            self.polymer = None
            self.fuse = None
        else:
            self.polymer = copy.deepcopy(frozen_source.polymer)
            self.fuse = copy.deepcopy(frozen_source.fuse)
            if mode == "FrozenRandomFusion":
                for sub in (self.polymer,self.fuse):
                    for layer in sub.modules():
                        if hasattr(layer,"reset_parameters"): layer.reset_parameters()
            self.polymer.eval()
            self.fuse.eval()
            for module in (self.polymer,self.fuse):
                for weight in module.parameters(): weight.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.polymer is not None:
            self.polymer.eval()
            self.fuse.eval()  # frozen Dropout must also stay disabled
        return self

    def forward(self, x, polymer):
        p = self.process(x)
        if self.polymer is None:
            z = p
        else:
            z = self.fuse(torch.cat([p,self.polymer(polymer)],1))+p
        return self.head(z)[:,0]


def train_transfer(mode, x_train, y_train, x_test, args, stage2, polymer_array, seed, device):
    # Internal early-stop split comes ONLY from the outer training fold.
    seed_all(seed)
    tr, val = train_test_split(np.arange(len(y_train)),test_size=.2,random_state=seed)
    center = float(np.mean(y_train[tr]))
    scale = float(max(np.std(y_train[tr]), 1e-6))
    torch_x = torch.tensor(x_train,dtype=torch.float32,device=device)
    test_x = torch.tensor(x_test,dtype=torch.float32,device=device)
    labels = torch.tensor((y_train-center)/scale,dtype=torch.float32,device=device)
    pp = torch.tensor(polymer_array,dtype=torch.float32,device=device).unsqueeze(0)
    model = TransferNetwork(x_train.shape[1],stage2,len(polymer_array),mode).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-4,weight_decay=.03)
    best_loss, best_state, stale, best_epoch = np.inf,None,0,0
    for epoch in range(1, (2 if args.quick else args.epochs)+1):
        model.train()
        ids = np.random.permutation(tr)
        for batch in np.array_split(ids,max(1,(len(ids)+31)//32)):
            optimizer.zero_grad()
            raw = model(torch_x[batch],pp.expand(len(batch),-1))
            loss = nn.functional.smooth_l1_loss(raw,labels[batch])
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = nn.functional.smooth_l1_loss(
                model(torch_x[val],pp.expand(len(val),-1)),labels[val]).item()
        if val_loss < best_loss - 1e-7:
            best_loss,stale,best_epoch=val_loss,0,epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
            if stale>=args.patience: break
    model.load_state_dict(best_state,strict=True)
    model.eval()
    with torch.no_grad():
        pred = model(test_x,pp.expand(len(test_x),-1)).cpu().numpy()*scale+center
    return pred,{"best_epoch":best_epoch,"inner_val_loss":float(best_loss),"training_rows":len(tr),"validation_rows":len(val)}


def scores(actual_log,pred_log):
    a=np.asarray(actual_log,dtype=float)
    p=np.asarray(pred_log,dtype=float)
    return {"n":len(a),"r2_log10":float(r2_score(a,p)) if len(a)>1 else None,
            "mae_log10":float(mean_absolute_error(a,p)),
            "rmse_log10":float(np.sqrt(mean_squared_error(a,p))),
            "mae_conductivity_s_cm":float(mean_absolute_error(10**a,10**np.clip(p,-15,10)))}


def folds_for(data,args):
    if args.quick:
        rk=RepeatedKFold(n_splits=5,n_repeats=1,random_state=args.seed)
        for i,(a,b) in enumerate(rk.split(data)):
            if i>=2:break
            yield "repeated_cv",i,a,b,None
    else:
        rk=RepeatedKFold(n_splits=args.splits,n_repeats=args.repeats,random_state=args.seed)
        for i,(a,b) in enumerate(rk.split(data)):
            yield "repeated_cv",i,a,b,None
        if not args.disable_group_test:
            groups=data[CATEGORICAL[0]].astype(str).to_numpy()
            for i,(a,b) in enumerate(GroupKFold(n_splits=len(np.unique(groups))).split(data,groups=groups)):
                yield "leave_postsolvent_out",i,a,b,list(np.unique(groups[b]))


def evaluate(data,y,args,stage2,polymer,device):
    methods={m:[] for m in METHODS}
    all_folds=[]
    for family,i,train,test,held in folds_for(data,args):
        # Fit BOTH numeric scaling and solvent category vocabulary using TRAIN only.
        transform=make_pipeline()
        xtr=np.asarray(transform.fit_transform(data.iloc[train]),dtype=np.float32)
        xte=np.asarray(transform.transform(data.iloc[test]),dtype=np.float32)
        xtr=np.nan_to_num(xtr,nan=0,posinf=0,neginf=0)
        xte=np.nan_to_num(xte,nan=0,posinf=0,neginf=0)
        rec={"family":family,"fold":i,"train_rows":len(train),"test_rows":len(test),
             "train_indices":train.tolist(),"test_indices":test.tolist(),
             "heldout_postsolvents":held,"metrics":{},"training":{}}
        for model_name,model in baseline_models(args.seed+i).items():
            model.fit(xtr,y[train])
            prediction=np.asarray(model.predict(xte),dtype=float)
            rec["metrics"][model_name]=scores(y[test],prediction)
            methods[model_name].append((family,i,rec["metrics"][model_name]))
            if family=="repeated_cv":
                rec.setdefault("predictions_log10",{})[model_name]=prediction.tolist()
        for j,mode in enumerate(METHODS[5:]):
            prediction,info=train_transfer(mode,xtr,y[train],xte,args,stage2,polymer,
                                           seed=args.seed+i*53+j,device=device)
            rec["metrics"][mode]=scores(y[test],prediction)
            rec["training"][mode]=info
            methods[mode].append((family,i,rec["metrics"][mode]))
            if family=="repeated_cv":
                rec.setdefault("predictions_log10",{})[mode]=prediction.tolist()
        all_folds.append(rec)
        if i==0 or args.quick or i%5==4:
            print(f"[{family} {i}] n={len(test)} best logR2="+
                  str(sorted([(m,rec['metrics'][m]['r2_log10']) for m in METHODS],
                             key=lambda z:z[1],reverse=True)[:2]),flush=True)
    summary={}
    for m,rows in methods.items():
        for family in sorted({q[0] for q in rows}):
            chunks=[q[2] for q in rows if q[0]==family]
            summary.setdefault(family,{})[m]={k:{"mean":float(np.mean([r[k] for r in chunks])),
                                                    "std":float(np.std([r[k] for r in chunks],ddof=1)) if len(chunks)>1 else None}
                                              for k in ("r2_log10","mae_log10","rmse_log10","mae_conductivity_s_cm")}
    return all_folds,summary


def plot(folds,summary,data,y,path):
    fig,ax=plt.subplots(3,3,figsize=(19,14),constrained_layout=True)
    fig.suptitle("Stage 3.1 | PEDOT:PSS frozen Stage2 fusion transfer",fontsize=19)
    order=METHODS
    labels=["Dummy","Ridge","SVR","RF","GP","MLP","Random\nfusion","Stage2\nfusion"]
    cv=summary.get("repeated_cv",{})
    group=summary.get("leave_postsolvent_out",{})
    def bars(axis,info,metric,title):
        vals=[info.get(m,{}).get(metric,{}).get("mean",np.nan) for m in order]
        axis.bar(range(len(vals)),vals,color=["#a4adb9"]*5+["#d59c60","#b48db5","#419d94"])
        axis.set_xticks(range(len(vals)),labels,rotation=20,ha="right",fontsize=8)
        axis.axhline(0,c="#666",lw=.8)
        axis.set_title(title)
    bars(ax[0,0],cv,"r2_log10","A | Repeated CV test R² log10")
    bars(ax[0,1],cv,"mae_log10","B | Repeated CV MAE log10 ↓")
    bars(ax[0,2],cv,"mae_conductivity_s_cm","C | Repeated CV MAE conductivity ↓")
    if group:
        bars(ax[1,0],group,"r2_log10","D | Leave-solvent-out R² log10")
        bars(ax[1,1],group,"mae_log10","E | Leave-solvent-out MAE log10 ↓")
    else:
        for axis,title in ((ax[1,0],"D | Leave-solvent-out skipped"),(ax[1,1],"E | Leave-solvent-out skipped")):
            axis.text(.5,.5,"Quick test / disabled",transform=axis.transAxes,ha="center")
            axis.set_title(title)
    folds_cv=[f for f in folds if f["family"]=="repeated_cv"]
    ax[1,2].boxplot([[f["metrics"][m]["r2_log10"] for f in folds_cv] for m in order],
                    showfliers=True)
    ax[1,2].set_xticks(range(1,len(labels)+1),
                       [x.replace("\n"," ") for x in labels],rotation=35,fontsize=7)
    ax[1,2].axhline(0,color="#666",lw=.8)
    ax[1,2].set_title("F | Distribution of fold R² log10")
    # First repeat out-of-fold parity: exactly one held-out prediction per row.
    first=folds_cv[:min(5,len(folds_cv))]
    for axis,method,title in ((ax[2,0],"Ridge","G | Ridge parity"),
                              (ax[2,1],"GP_Matern","H | GP parity"),
                              (ax[2,2],"FrozenStage2D1","I | Frozen Stage2 parity")):
        tt=np.concatenate([y[np.asarray(f["test_indices"],dtype=int)] for f in first])
        pp=np.concatenate([np.asarray(f["predictions_log10"][method],dtype=float) for f in first])
        axis.scatter(tt,pp,alpha=.65,s=22,color="#509f96")
        lim=[float(min(tt.min(),pp.min())),float(max(tt.max(),pp.max()))]
        axis.plot(lim,lim,ls="--",c="#555",lw=1)
        axis.set_xlabel("True log10 conductivity")
        axis.set_ylabel("Predicted log10 conductivity")
        axis.set_title(title)
    for axis in ax.ravel():axis.grid(axis="y",alpha=.16)
    fig.savefig(path,dpi=165,bbox_inches="tight")
    plt.close(fig)


def main():
    args=cli()
    if args.splits<3 or args.repeats<1:raise ValueError("Use >=3 folds and >=1 repeats")
    torch.set_num_threads(max(1,args.threads))
    seed_all(args.seed)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available() else
                        "cpu" if args.device=="auto" else args.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA not available")
    data,y,y_raw,discarded=read_data(args.data)
    stage2_blob,stage2=load_stage2(args.stage2_checkpoint,device)
    poly,poly_meta=polymer_vector(args,stage2_blob,device)
    print(f"[DATA] n={len(data)} discarded={discarded}, X={len(NUMERIC)} numeric + 1 category; target=log10(S/cm)")
    print(f"[MODEL] frozen D2 checkpoint={args.stage2_checkpoint}; polymer mode={poly_meta['mode']}")
    records,summary=evaluate(data,y,args,stage2,poly,device)
    output=args.output.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    png=output/"3_1_pedot_frozen_transfer.png"
    js=output/"3_1_pedot_frozen_transfer.json"
    payload={"stage":"3.1","created_utc":datetime.now(timezone.utc).isoformat(),
             "data":{"path":str(args.data),"sha256":sha256(args.data),"rows":len(data),
                     "excluded_nonpositive_or_missing_target":discarded,
                     "features":{"continuous":NUMERIC,"categorical":CATEGORICAL},
                     "target":TARGET,"target_transform":"log10 positive conductivity",
                     "target_min":float(y_raw.min()),"target_max":float(y_raw.max()),
                     "postsolvent_group_counts":data[CATEGORICAL[0]].value_counts().to_dict()},
             "stage2":{"path":str(args.stage2_checkpoint),"sha256":sha256(args.stage2_checkpoint),
                       "checkpoint_mode":stage2_blob["model_mode"],
                       "stage2_fusion_frozen":True,"polymer_input":poly_meta,
                       "new_pedot_process_adapter_and_head_trainable":True,
                       "new_weights_saved":False},
             "configuration":{"seed":args.seed,"repeats":args.repeats,"n_splits":args.splits,
                              "epochs":2 if args.quick else args.epochs,"patience":args.patience,
                              "device":str(device),"quick":args.quick},
             "folds":records,"summary":summary,
             "limitations":["A single fixed PEDOT:PSS polymer identity cannot identify chemistry-dependent transfer benefits.",
                            "Without explicit validated PSMILES the polymer vector is a constant reference placeholder; this tests frozen fusion reuse, not actual PEDOT/PSS structural encoding.",
                            "Even with explicit PSMILES, fixed polymer identity means Stage1 chemical information cannot be independently identified within this dataset.",
                            "The Stage2 process adapter input dimension differs from this dataset; a newly initialized PEDOT adapter and head are trained on outer-train-only folds.",
                            "FrozenRandomFusion is a matched architectural control and still learns its own process adapter and head.",
                            "Repeated K-fold estimates interpolation only; leave-solvent-out tests an additional category shift.",
                            "No model, adapter, checkpoint, or weights are saved."]}
    js.write_text(json.dumps(json_safe(payload),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(f"[SAVED] {js} (before plotting)",flush=True)
    plot(records,summary,data,y,png)
    print(f"[DONE] {js}\n[DONE] {png}")


if __name__=="__main__":main()
