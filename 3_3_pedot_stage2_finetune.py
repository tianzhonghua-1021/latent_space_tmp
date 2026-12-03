#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage3.3 | Actual Stage2D4 expert transfer to process-only PEDOT:PSS.

Loads trained Stage2D4 CollaborativeMoE experts (strict checkpoint validation).
PEDOT has NO PSMILES: target uses a new process adapter, new gate, and an
explicit zero-filled *missing modality slot* (not a chemical representation).
Modes: Scratch, Frozen, Partial, Full; baseline GP/SVR. Report low (<1) vs
high (>=1) log10 conductivity regions, train-neighbor distances and errors.

Train-only preprocessing and inner model selection; no trained weights saved.
Outputs ONE JSON and ONE 3x3 PNG. Requires sibling Stage2D3/2/1 scripts.
"""
from __future__ import annotations
import argparse,copy,hashlib,importlib.util,json,random,sys
from pathlib import Path
from datetime import datetime,timezone
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from sklearn.model_selection import RepeatedKFold,train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel
from sklearn.neighbors import NearestNeighbors

HERE=Path(__file__).resolve().parent
def load_module(name,filename):
    path=HERE/filename
    if not path.is_file():raise FileNotFoundError(f"Missing companion script: {path}")
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod
    spec.loader.exec_module(mod);return mod
d3=load_module("stage3_3_d3","2_d_3_cross_task_collaboration.py")

NUM=["DMSO concentration (Vol%)","EG concentration (Vol%)","Coating speed (mm/sec)",
     "Coating temperature (Celsius)","Post coating speed (mm/sec)",
     "Post coating temperature (Celsius)"]
CAT="Post-processing solvent No."
TARGET="Average conductivity (S/cm)"
MODES=("SVR","GP","Scratch","Frozen","Partial","Full")
COLORS={"SVR":"#758eaa","GP":"#9aa8b8","Scratch":"#da985a",
        "Frozen":"#b58ca9","Partial":"#50a197","Full":"#5685ad"}

def args_cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--stage2-checkpoint",type=Path,required=True,
                   help="D2.4 checkpoint (.pt), e.g. stage2d_4_outputs/*.pt")
    p.add_argument("--output",type=Path,default=HERE/"stage3_3_outputs")
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--splits",type=int,default=5)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--epochs",type=int,default=160)
    p.add_argument("--patience",type=int,default=20)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--threshold",type=float,default=1.,help="Low region: log10(sigma)<threshold")
    p.add_argument("--quick",action="store_true",help="One CV fold and 3 epochs, smoke test only")
    return p.parse_args()

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def read_data(path):
    df=pd.read_csv(path,low_memory=False)
    required=[*NUM,CAT,TARGET]
    if any(k not in df for k in required):
        raise KeyError(f"Missing columns: {[k for k in required if k not in df]}")
    numeric=df[NUM].apply(pd.to_numeric,errors="coerce")
    # Preserve category semantics, never treat solvent No. as a continuous scale.
    x=numeric.copy()
    x[CAT]=df[CAT].astype("string").fillna("unknown").astype(str)
    conductivity=pd.to_numeric(df[TARGET],errors="coerce")
    keep=conductivity.notna()&(conductivity>0)
    x=x.loc[keep].reset_index(drop=True)
    y=np.log10(conductivity.loc[keep].to_numpy(dtype=float))
    return x,y,{"original_rows":len(df),"retained_rows":len(y),
                "discarded_nonpositive_or_missing":int((~keep).sum()),
                "n_low":int((y<1).sum()),"n_high":int((y>=1).sum())}

def prep():
    try:ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
    except TypeError:ohe=OneHotEncoder(handle_unknown="ignore",sparse=False)
    numeric=Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    return ColumnTransformer([("num",numeric,NUM),("cat",ohe,[CAT])],sparse_threshold=0)

def load_stage2(path):
    try:ck=torch.load(path,map_location="cpu",weights_only=True)
    except TypeError:ck=torch.load(path,map_location="cpu")
    if ck.get("model_class")!="CollaborativeMoE" or ck.get("stage")!="2D.4":
        raise RuntimeError("Checkpoint is not a Stage2D4 CollaborativeMoE model")
    config=ck["model_config"]
    model=d3.CollaborativeMoE(**{k:config[k] for k in
                  ("process_dims","polymer_dim","outputs","private_scale","experts")})
    model.load_state_dict(ck["model_state"],strict=True)
    if len(model.experts)<1:raise RuntimeError("Stage2 checkpoint has no pretrained experts")
    return model,ck

class ProcessOnlyTransfer(nn.Module):
    """Only PEDOT process data enters; no pseudo-polymer vectors are inferred.

    Stage2D4 experts accept [128D source-process, 128D source-polymer].
    We transfer expert weights and explicitly MASK the latter channel to 0.
    This is a domain-adaptation experiment, not equivalent to true multimodal
    inference. Target gate, adapter and readout are new on every CV fold.
    """
    def __init__(self,dim,stage2=None):
        super().__init__()
        self.adapter=nn.Sequential(nn.Linear(dim,128),nn.LayerNorm(128),nn.GELU(),
                                   nn.Linear(128,128),nn.GELU())
        if stage2 is None:
            self.experts=nn.ModuleList([nn.Sequential(
                nn.Linear(256,192),nn.GELU(),nn.Dropout(.15),
                nn.Linear(192,128),nn.LayerNorm(128)) for _ in range(3)])
        else:self.experts=copy.deepcopy(stage2.experts)
        self.gate=nn.Sequential(nn.Linear(128,64),nn.GELU(),
                                nn.Linear(64,len(self.experts)))
        self.head=nn.Sequential(nn.GELU(),nn.Dropout(.1),nn.Linear(128,1))
        self.register_buffer("missing_polymer_channel",torch.zeros(1,128))

    def forward(self,x):
        z=self.adapter(x)
        masked=self.missing_polymer_channel.expand(len(x),-1)
        combo=torch.cat([z,masked],dim=1)
        expert=torch.stack([ex(combo) for ex in self.experts],dim=1)
        weights=torch.softmax(self.gate(z),dim=-1)
        fused=(expert*weights.unsqueeze(-1)).sum(dim=1)+z
        return self.head(fused)[:,0]

def train_nn(x,y,mode,source,args,device,seed):
    seed_all(seed)
    n=len(y)
    it,iv=train_test_split(np.arange(n),test_size=.23,random_state=seed)
    # For Scratch, equal expert architecture/count with random expert weights.
    model=ProcessOnlyTransfer(x.shape[1],source if mode!="Scratch" else None).to(device)
    if mode=="Frozen":
        for p in model.experts.parameters():p.requires_grad=False
    if mode=="Partial":
        for expert in model.experts:
            for p in expert.parameters():p.requires_grad=False
            # Only last Linear + LayerNorm unfreezed.
            for layer in (expert[3],expert[4]):
                for p in layer.parameters():p.requires_grad=True
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=args.lr,weight_decay=.02)
    xt=torch.as_tensor(x,dtype=torch.float32,device=device)
    mu=float(y[it].mean());sigma=max(float(y[it].std()),1e-5)
    yt=torch.as_tensor((y-mu)/sigma,dtype=torch.float32,device=device)
    best=float("inf");state=None;pat=0;history=[]
    epochs=3 if args.quick else args.epochs
    for ep in range(epochs):
        model.train();permutation=np.random.default_rng(seed+ep).permutation(it)
        for ids in np.array_split(permutation,max(1,int(np.ceil(len(permutation)/24)))):
            optimizer.zero_grad()
            pred=model(xt[ids]);loss=nn.functional.smooth_l1_loss(pred,yt[ids])
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
        model.eval()
        with torch.no_grad():v=float(nn.functional.mse_loss(model(xt[iv]),yt[iv]).item())
        history.append(v)
        if v<best-1e-6:
            best=v;state=copy.deepcopy(model.state_dict());pat=0
        else:pat+=1
        if pat>=args.patience:break
    model.load_state_dict(state);model.eval()
    return model,mu,sigma,history

def metrics(y,p):
    if len(y)==0:return {"n":0,"r2":None,"rmse":None,"mae":None,"bias":None}
    return {"n":len(y),"r2":float(r2_score(y,p)) if len(y)>=2 else None,
            "rmse":float(np.sqrt(mean_squared_error(y,p))),
            "mae":float(mean_absolute_error(y,p)),"bias":float(np.mean(p-y))}

def analyze_region(y,p,threshold):
    lo=y<threshold
    return {"all":metrics(y,p),"low":metrics(y[lo],p[lo]),
            "high":metrics(y[~lo],p[~lo])}

def create_plot(df,y,records,summary,threshold,path):
    fig,ax=plt.subplots(3,3,figsize=(19.5,15),constrained_layout=True)
    fig.suptitle("Stage 3.3 | D2.4 fine-tuning & low-conductivity failure audit",fontsize=20)
    names=list(MODES);colors=[COLORS[n] for n in names]
    for a,key,title in ((ax[0,0],"r2","A | Repeated-CV R² log10 ↑"),
                         (ax[0,1],"rmse","B | Repeated-CV RMSE log10 ↓")):
        a.bar(names,[summary[n]["fold_mean"][key] for n in names],color=colors)
        a.tick_params(axis="x",labelrotation=20);a.set_title(title)
    low=int((y<threshold).sum());high=len(y)-low
    ax[0,2].bar([f"Low (<{threshold:g})",f"High (≥{threshold:g})"],[low,high],
                color=["#c98b72","#5aa098"])
    ax[0,2].set_title("C | Dataset support: low vs high")
    ax[1,0].hist(y,bins=min(18,max(6,len(y)//4)),color="#7a9cb5",edgecolor="white")
    ax[1,0].axvline(threshold,color="#c36c51",lw=2,ls="--")
    ax[1,0].set_xlabel("Observed log10 conductivity (S/cm)")
    ax[1,0].set_title("D | Conductivity distribution")
    width=.36;pos=np.arange(len(names))
    ax[1,1].bar(pos-width/2,[summary[n]["pooled"]["low"]["mae"] for n in names],
                width,color="#c98b72",label="Low")
    ax[1,1].bar(pos+width/2,[summary[n]["pooled"]["high"]["mae"] for n in names],
                width,color="#5aa098",label="High")
    ax[1,1].set_xticks(pos,names,rotation=20);ax[1,1].legend()
    ax[1,1].set_title("E | Pooled OOF MAE by conductivity region")
    ax[1,2].bar(pos-width/2,[summary[n]["pooled"]["low"]["bias"] for n in names],
                width,color="#c98b72",label="Low")
    ax[1,2].bar(pos+width/2,[summary[n]["pooled"]["high"]["bias"] for n in names],
                width,color="#5aa098",label="High")
    ax[1,2].axhline(0,color="black",lw=.8);ax[1,2].set_xticks(pos,names,rotation=20)
    ax[1,2].set_title("F | Signed bias: prediction − actual")
    # Repeated CV predictions, distinguished by region.
    a=ax[2,0]
    for name in ("GP","Frozen","Partial","Full"):
        pairs=[(yy,pp) for r in records for yy,pp in zip(r["true"],r["prediction"][name])
               if yy<threshold]
        if pairs:
            truth,pred=np.array(pairs).T
            a.scatter(truth,pred,s=18,alpha=.35,color=COLORS[name],label=name)
    lo_lim=float(min(y.min(),-1));hi_lim=float(max(y.max(),4))
    a.plot([lo_lim,hi_lim],[lo_lim,hi_lim],"k--",lw=.8)
    a.set_xlabel("Actual log10 conductivity");a.set_ylabel("Predicted")
    a.legend(fontsize=8);a.set_title("G | Low-conductivity parity only")
    a=ax[2,1]
    distances=np.array([d for r in records for d in r["distance_to_train"]])
    yy=np.array([v for r in records for v in r["true"]])
    errors=np.array([abs(v-p) for r in records for v,p in zip(r["true"],r["prediction"]["Partial"])])
    scatter=a.scatter(distances,errors,c=(yy<threshold),cmap="coolwarm",s=19,alpha=.5)
    a.set_xlabel("Nearest outer-train process distance")
    a.set_ylabel("|Partial error| log10");a.set_title("H | Error vs nearest-train distance")
    a=ax[2,2]
    # Distribution shift via distance to nearest train sample, region-wise.
    low_dist=distances[yy<threshold];high_dist=distances[yy>=threshold]
    a.boxplot([low_dist,high_dist],showfliers=True)
    a.set_xticks([1,2],["Low","High"]);a.set_ylabel("Scaled process-space distance")
    a.set_title("I | Train-neighbor coverage by region")
    for axis in ax.flat:axis.grid(axis="y",alpha=.15)
    fig.savefig(path,dpi=160,bbox_inches="tight");plt.close(fig)

def main():
    a=args_cli();torch.set_num_threads(a.threads)
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available()
                        else "cpu" if a.device=="auto" else a.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    if a.splits<2 or a.repeats<1 or a.patience<1:raise ValueError("Invalid CV settings")
    x,y,meta=read_data(a.data)
    source,ck=load_stage2(a.stage2_checkpoint)
    print(f"[DATA] {meta}; threshold log10={a.threshold:g}")
    print(f"[MODEL] Stage2D4 {ck['strategy']} seed={ck['seed']} target={ck['target']} "
          f"experts={len(source.experts)}; target polymer modality=ABSENT",flush=True)
    folds=list(RepeatedKFold(n_splits=a.splits,n_repeats=a.repeats,
                            random_state=a.seed).split(x))
    if a.quick:folds=folds[:1]
    records=[]
    for fold,(tr,te) in enumerate(folds):
        transform=prep()
        xx=np.asarray(transform.fit_transform(x.iloc[tr]),dtype=np.float32)
        tt=np.asarray(transform.transform(x.iloc[te]),dtype=np.float32)
        nearest=NearestNeighbors(n_neighbors=1).fit(xx)
        distance=nearest.kneighbors(tt,return_distance=True)[0][:,0]
        pred={};fitinfo={}
        for name in MODES:
            if name=="SVR":
                m=SVR(C=10,epsilon=.15,gamma="scale").fit(xx,y[tr])
                pred[name]=m.predict(tt)
            elif name=="GP":
                kernel=ConstantKernel(1.,(1e-2,1e2))*Matern(length_scale=1.,nu=1.5)+WhiteKernel(.1)
                m=GaussianProcessRegressor(kernel=kernel,normalize_y=True,
                    random_state=a.seed+fold,n_restarts_optimizer=0).fit(xx,y[tr])
                pred[name]=m.predict(tt)
            else:
                m,mid,scale,curve=train_nn(xx,y[tr],name,source,a,device,a.seed+fold*101)
                with torch.no_grad():
                    pred[name]=m(torch.as_tensor(tt,dtype=torch.float32,device=device)).cpu().numpy()*scale+mid
                fitinfo[name]={"epochs":len(curve),"best_inner_mse":float(min(curve))}
        measurements={name:analyze_region(y[te],pred[name],a.threshold) for name in MODES}
        records.append({"fold":fold,"train_idx":tr.tolist(),"test_idx":te.tolist(),
                        "true":y[te].tolist(),"prediction":{k:v.tolist() for k,v in pred.items()},
                        "distance_to_train":distance.tolist(),"metrics":measurements,
                        "training":fitinfo})
        lead=sorted([(k,measurements[k]["all"]["r2"]) for k in MODES],key=lambda z:-z[1])[:3]
        print(f"[FOLD {fold+1}/{len(folds)}] top R²: {[(n,round(v,3)) for n,v in lead]}",flush=True)
    summary={}
    for name in MODES:
        pooled_true=np.array([v for r in records for v in r["true"]])
        pooled_pred=np.array([v for r in records for v in r["prediction"][name]])
        fold_mean={}
        for k in ("r2","rmse","mae"):
            vals=np.array([r["metrics"][name]["all"][k] for r in records],float)
            fold_mean[k]=float(vals.mean())
        summary[name]={"fold_mean":fold_mean,"pooled":analyze_region(pooled_true,pooled_pred,a.threshold),
                       "fold_metrics":[r["metrics"][name] for r in records]}
    output=a.output.expanduser().resolve();output.mkdir(parents=True,exist_ok=True)
    jsonpath=output/"3_3_pedot_stage2_finetune.json";pngpath=output/"3_3_pedot_stage2_finetune.png"
    report={"stage":"3.3","utc":datetime.now(timezone.utc).isoformat(),
            "input":{"data":str(a.data),"sha256":sha(a.data),**meta},
            "stage2":{"checkpoint":str(a.stage2_checkpoint),"sha256":sha(a.stage2_checkpoint),
                      "strategy":ck["strategy"],"trained_on":ck.get("trained_on"),
                      "target":ck.get("target"),"seed":ck.get("seed"),
                      "verified_shared_expert_parameters_loaded":True},
            "target_architecture":"New PEDOT process adapter+gate/head, Stage2 pretrained shared experts; polymer channel explicitly masked",
            "missing_modality_warning":"Zero slot is a missing input mask, NOT a PEDOT/PSS PSMILES embedding",
            "evaluation":{"split":"RepeatedKFold","folds":a.splits,"repeats":a.repeats,
                          "quick":a.quick,"threshold_log10":a.threshold,
                          "outer_preprocessing_train_only":True,"inner_validation_train_only":True},
            "summary":summary,"records":records,
            "cautions":["Region statistics use repeated-CV predictions; observations are not independent across repeats",
                        "Low-region diagnosis is descriptive, not a causal explanation",
                        "Random-fold CV does not test held-out solvent extrapolation",
                        "No PEDOT polymer chemistry is supplied to encoder; target uses process only",
                        "Pretrained fusion experts receive a masked polymer slot and may experience domain shift"]}
    jsonpath.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    create_plot(x,y,records,summary,a.threshold,pngpath)
    print(f"[DONE] JSON={jsonpath}\n       PNG={pngpath}\n       No .pt saved",flush=True)

if __name__=="__main__":main()
