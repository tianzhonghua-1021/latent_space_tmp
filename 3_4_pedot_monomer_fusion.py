#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 3.4 | EDOT + 4-styrenesulfonic acid monomer-SMILES fusion.

Uses only small-molecule SMILES (NOT polymer PSMILES); encodes two monomers as
RDKit Morgan fingerprints and conditions the PEDOT process adapter of pretrained
Stage2D4 shared experts. All 75 rows have identical chemistry, so chemical
benefit CANNOT be identified from within-dataset variation; random-constant
and zero-vector controls are mandatory. Outputs JSON and 3x3 PNG, no new .pt.

Depends on sibling 3_3_pedot_stage2_finetune.py and Stage2D3 scripts.
"""
from __future__ import annotations
import argparse,copy,json,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import RepeatedKFold,train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import importlib.util
spec=importlib.util.spec_from_file_location("pedot_s33",HERE/"3_3_pedot_stage2_finetune.py")
s33=importlib.util.module_from_spec(spec);sys.modules["pedot_s33"]=s33;spec.loader.exec_module(s33)

# PubChem CID 4421864, 75905; monomers, NOT PSMILES of PEDOT or PSS.
EDOT="C1COC2=CSC=C2O1"
SSA="C=CC1=CC=C(C=C1)S(=O)(=O)O"
MODES=("SVR","GP","ProcessOnly","RealMonomers","RandomConstant","ZeroConstant")

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--stage2-checkpoint",type=Path,required=True)
    p.add_argument("--edot-smiles",default=EDOT)
    p.add_argument("--ssa-smiles",default=SSA)
    p.add_argument("--output",type=Path,default=HERE/"stage3_4_outputs")
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--splits",type=int,default=5)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--epochs",type=int,default=160)
    p.add_argument("--patience",type=int,default=20)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--threshold",type=float,default=1.0)
    p.add_argument("--fine-tune",choices=("frozen","partial","full"),default="partial")
    p.add_argument("--quick",action="store_true")
    return p.parse_args()

def fingerprint(smiles):
    molecule=Chem.MolFromSmiles(smiles)
    if molecule is None:raise ValueError(f"Invalid monomer SMILES: {smiles}")
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=128)
    return np.asarray(generator.GetFingerprintAsNumPy(molecule),dtype=np.float32),Chem.MolToSmiles(molecule)

class MonomerConditioned(nn.Module):
    """Stage2 experts: transfer 256->128 weights; new process+monomer adapters.

    Monomer channel has same shape as source polymer projector output, but is
    NOT asserted to have its original learned semantics. Identical monomer
    pair on every row is a constant covariate; include random-constant control.
    """
    def __init__(self,nprocess,source,fp,conditioned=True):
        super().__init__()
        self.process=nn.Sequential(nn.Linear(nprocess,128),nn.LayerNorm(128),nn.GELU(),
                                   nn.Linear(128,128),nn.GELU())
        self.monomer=nn.Sequential(nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),
                                   nn.Linear(128,128))
        self.experts=copy.deepcopy(source.experts)
        self.gate=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,len(self.experts)))
        self.head=nn.Sequential(nn.GELU(),nn.Dropout(.1),nn.Linear(128,1))
        self.conditioned=conditioned
        self.register_buffer("fixed_fingerprint",torch.as_tensor(fp,dtype=torch.float32).reshape(1,-1))

    def forward(self,x):
        p=self.process(x)
        if self.conditioned:
            c=self.monomer(self.fixed_fingerprint).expand(len(x),-1)
        else:
            c=torch.zeros_like(p)
        feature=torch.cat([p,c],dim=1)
        experts=torch.stack([e(feature) for e in self.experts],dim=1)
        gate=torch.softmax(self.gate(p),dim=1)
        z=p+(experts*gate.unsqueeze(-1)).sum(dim=1)
        return self.head(z)[:,0]

def fit_model(x,y,source,mode,fp,args,device,seed):
    s33.seed_all(seed)
    idx,val=train_test_split(np.arange(len(y)),test_size=.23,random_state=seed)
    net=MonomerConditioned(x.shape[1],source,fp,conditioned=mode!="ProcessOnly").to(device)
    if mode=="ProcessOnly":
        # The unused monomer adapter does not participate in this control.
        for p in net.monomer.parameters():p.requires_grad=False
    if args.fine_tune in ("frozen","partial"):
        for p in net.experts.parameters():p.requires_grad=False
    if args.fine_tune=="partial":
        for expert in net.experts:
            for layer in (expert[3],expert[4]):
                for p in layer.parameters():p.requires_grad=True
    optimizer=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                lr=args.lr,weight_decay=.02)
    xx=torch.as_tensor(x,dtype=torch.float32,device=device)
    mu=float(y[idx].mean());scale=max(float(y[idx].std()),1e-5)
    yy=torch.as_tensor((y-mu)/scale,dtype=torch.float32,device=device)
    best=float("inf");best_state=None;stale=0;hist=[]
    for epoch in range(3 if args.quick else args.epochs):
        net.train()
        order=np.random.default_rng(seed+epoch).permutation(idx)
        for batch in np.array_split(order,max(1,int(np.ceil(len(order)/24)))):
            optimizer.zero_grad()
            loss=nn.functional.smooth_l1_loss(net(xx[batch]),yy[batch])
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);optimizer.step()
        net.eval()
        with torch.no_grad():v=float(nn.functional.mse_loss(net(xx[val]),yy[val]).item())
        hist.append(v)
        if v<best-1e-6:
            best=v;best_state=copy.deepcopy(net.state_dict());stale=0
        else:stale+=1
        if stale>=args.patience:break
    net.load_state_dict(best_state);net.eval()
    return net,mu,scale,hist

def panel_plot(y,records,summary,threshold,path):
    fig,ax=plt.subplots(3,3,figsize=(19.5,15),constrained_layout=True)
    fig.suptitle("Stage 3.4 | EDOT + SSA constant-monomer fusion controls",fontsize=19)
    colors=["#8295a8","#9aaab7","#d19a5b","#409b96","#b78eae","#77a1b9"]
    for a,k,title in [(ax[0,0],"r2","A | CV R² log10 ↑"),
                      (ax[0,1],"rmse","B | CV RMSE log10 ↓"),
                      (ax[0,2],"mae","C | CV MAE log10 ↓")]:
        a.bar(MODES,[summary[m]["fold_mean"][k] for m in MODES],color=colors)
        a.tick_params(axis="x",labelrotation=22);a.set_title(title)
    a=ax[1,0]
    a.bar(["Low","High"],[int((y<threshold).sum()),int((y>=threshold).sum())],
          color=["#c98b72","#5aa098"]);a.set_title("D | Sample support")
    a=ax[1,1];xx=np.arange(len(MODES));w=.37
    a.bar(xx-w/2,[summary[m]["pooled"]["low"]["mae"] for m in MODES],w,
          label="Low",color="#c98b72")
    a.bar(xx+w/2,[summary[m]["pooled"]["high"]["mae"] for m in MODES],w,
          label="High",color="#5aa098")
    a.set_xticks(xx,MODES,rotation=22);a.legend();a.set_title("E | Region MAE")
    a=ax[1,2]
    a.bar(xx-w/2,[summary[m]["pooled"]["low"]["bias"] for m in MODES],w,
          label="Low",color="#c98b72")
    a.bar(xx+w/2,[summary[m]["pooled"]["high"]["bias"] for m in MODES],w,
          label="High",color="#5aa098")
    a.axhline(0,color="black",lw=.7);a.set_xticks(xx,MODES,rotation=22)
    a.set_title("F | Signed regional bias")
    a=ax[2,0]
    for m,color in (("ProcessOnly",colors[2]),("RealMonomers",colors[3]),
                    ("RandomConstant",colors[4])):
        q=np.array([(v,p) for r in records for v,p in zip(r["true"],r["predictions"][m])
                    if v<threshold],float)
        if len(q):a.scatter(q[:,0],q[:,1],s=18,alpha=.45,label=m,color=color)
    lim=(float(min(y.min(),-2)),float(max(y.max(),4)))
    a.plot(lim,lim,"k--",lw=.8);a.legend(fontsize=8)
    a.set_title("G | Low-conductivity parity");a.set_xlabel("True log10");a.set_ylabel("Predicted")
    a=ax[2,1]
    for method in ("RealMonomers","RandomConstant","ZeroConstant"):
        diffs=[r["metrics"][method]["all"]["r2"]-
               r["metrics"]["ProcessOnly"]["all"]["r2"] for r in records]
        a.plot(range(len(diffs)),diffs,"o-",label=method,alpha=.8)
    a.axhline(0,color="black",lw=.8);a.set_xlabel("CV fold");a.set_ylabel("Δ R²")
    a.legend(fontsize=8);a.set_title("H | Paired gain vs no-monomer")
    a=ax[2,2]
    truth=np.asarray([v for r in records for v in r["true"]]);dist=np.asarray(
        [v for r in records for v in r["nearest_train"]]);pred=np.asarray(
        [v for r in records for v in r["predictions"]["RealMonomers"]])
    a.scatter(dist,np.abs(pred-truth),c=(truth<threshold),cmap="coolwarm",s=18,alpha=.5)
    a.set_title("I | Real-monomer error vs process distance")
    a.set_xlabel("Nearest train distance");a.set_ylabel("Absolute log error")
    for z in ax.flat:z.grid(axis="y",alpha=.15)
    fig.savefig(path,dpi=160,bbox_inches="tight");plt.close(fig)

def main():
    a=cli();torch.set_num_threads(a.threads)
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available()
                        else "cpu" if a.device=="auto" else a.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    edot,ce=fingerprint(a.edot_smiles)
    ssa,cs=fingerprint(a.ssa_smiles)
    real=np.concatenate([edot,ssa]).astype(np.float32)
    random_vector=np.random.default_rng(20261108).integers(0,2,size=256).astype(np.float32)
    zero=np.zeros(256,dtype=np.float32)
    fingerprints={"ProcessOnly":zero,"RealMonomers":real,
                  "RandomConstant":random_vector,"ZeroConstant":zero}
    x,y,meta=s33.read_data(a.data)
    source,ck=s33.load_stage2(a.stage2_checkpoint)
    print(f"[MONOMER] EDOT={ce}\n[MONOMER] SSA={cs}",flush=True)
    print(f"[INPUT] fixed monomer pair per row, Stage2D4={ck['strategy']}; no polymer PSMILES",flush=True)
    folds=list(RepeatedKFold(n_splits=a.splits,n_repeats=a.repeats,random_state=a.seed).split(x))
    if a.quick:folds=folds[:1]
    records=[]
    for fold,(train,test) in enumerate(folds):
        transformer=s33.prep()
        xx=np.asarray(transformer.fit_transform(x.iloc[train]),np.float32)
        zz=np.asarray(transformer.transform(x.iloc[test]),np.float32)
        near=NearestNeighbors(n_neighbors=1).fit(xx).kneighbors(zz)[0][:,0]
        pred={};history={}
        for mode in MODES:
            if mode=="SVR":
                model=SVR(C=10.,epsilon=.15,gamma="scale").fit(xx,y[train]);pred[mode]=model.predict(zz)
            elif mode=="GP":
                kernel=ConstantKernel(1.,(1e-2,1e2))*Matern(length_scale=1.,nu=1.5)+WhiteKernel(.1)
                model=GaussianProcessRegressor(kernel=kernel,normalize_y=True,
                     random_state=a.seed+fold,n_restarts_optimizer=0).fit(xx,y[train])
                pred[mode]=model.predict(zz)
            else:
                model,center,scale,curve=fit_model(xx,y[train],source,mode,fingerprints[mode],
                                                   a,device,a.seed+fold*101)
                with torch.no_grad():
                    pred[mode]=model(torch.as_tensor(zz,device=device)).cpu().numpy()*scale+center
                history[mode]={"epochs":len(curve),"best_inner_mse":min(curve)}
        measurements={m:s33.analyze_region(y[test],pred[m],a.threshold) for m in MODES}
        records.append({"fold":fold,"train_idx":train.tolist(),"test_idx":test.tolist(),
                        "true":y[test].tolist(),"predictions":{m:pred[m].tolist() for m in MODES},
                        "nearest_train":near.tolist(),"metrics":measurements,"training":history})
        lead=sorted([(m,measurements[m]["all"]["r2"]) for m in MODES],key=lambda p:-p[1])[:3]
        print(f"[FOLD {fold+1}/{len(folds)}] R² leaders: {[(k,round(v,3)) for k,v in lead]}",flush=True)
    summary={}
    for m in MODES:
        actual=np.asarray([v for r in records for v in r["true"]])
        predicted=np.asarray([v for r in records for v in r["predictions"][m]])
        summary[m]={"fold_mean":{k:float(np.mean([r["metrics"][m]["all"][k] for r in records]))
                                  for k in ("r2","rmse","mae")},
                    "pooled":s33.analyze_region(actual,predicted,a.threshold)}
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    png=out/"3_4_pedot_monomer_fusion.png";js=out/"3_4_pedot_monomer_fusion.json"
    report={"stage":"3.4","time_utc":datetime.now(timezone.utc).isoformat(),
        "input":{"path":str(a.data),"sha256":s33.sha(a.data),**meta},
        "Stage2D4":{"checkpoint":str(a.stage2_checkpoint),"sha256":s33.sha(a.stage2_checkpoint),
                    "strategy":ck["strategy"],"model_class":ck["model_class"]},
        "monomers":{"EDOT_SMILES":a.edot_smiles,"SSA_4_SMILES":a.ssa_smiles,
                    "EDOT_canonical":ce,"SSA_canonical":cs,
                    "fingerprint":"RDKit Morgan radius=2, 128 bits/monomer",
                    "constant_across_every_PEDOT_row":True,"is_polymer_psmiles":False},
        "model":"Stage2D4 pretrained MoE experts, new target process adapter/gate/head; optional constant monomer channel",
        "random_control_seed":20261108,"fine_tune":a.fine_tune,
        "evaluation":{"split":"RepeatedKFold","n_splits":a.splits,"n_repeats":a.repeats,
                      "quick":a.quick,"low_threshold_log10":a.threshold,
                      "outer_preprocessing_train_only":True,"inner_selection_train_only":True},
        "summary":summary,"folds":records,
        "interpretation_guardrails":["The same two monomers occur in every row, so chemical specificity is not statistically identifiable within this dataset",
        "RealMonomers vs RandomConstant isolates dependence on fixed fingerprint values, not transferable chemistry",
        "Fingerprints are monomer structures, not repeat-unit polymer SMILES or oxidized/doped state",
        "Low conductivity subset is small; differences may be unstable across splits",
        "No saved model weights"]}
    js.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    panel_plot(y,records,summary,a.threshold,png)
    print(f"[DONE] JSON={js}\n       PNG={png}\n       No model checkpoint saved",flush=True)

if __name__=="__main__":main()
