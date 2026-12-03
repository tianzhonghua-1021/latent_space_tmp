"""Stage 2 spec-11 (revised): MatMCL-style polymer/FTIR/fusion encoders.

Uses the SAME dataset loader + Stage1 checkpoint as 2_spec_10. The frozen
Stage1 WPSMILES Transformer supplies polymer embeddings, while trainable
polymer adapter, spectrum encoder and fusion encoder share a latent space.
Every training polymer contributes MULTIPLE measured FTIR spectra; all
spectra of the same polymer count as positives in multi-positive InfoNCE.

CatBoost is the downstream property regressor, NOT the contrastive learner.
Every PCA, scaler, neural fit and CatBoost fit is outer-TRAIN-only. Grouped
5-fold CV (repeated seeds). Two outputs ONLY: one PNG + one JSON.

PowerShell:
python 2_spec_11_matmcl_inspired_fusion_encoder.py --target CO2 --seeds 40 42 123 2025 2026 --epochs 120 --iterations 400 --device cpu

Place beside 2_spec_3_polymer_rep_fusion.py and weight/1r_a_polymer_encoder.pt.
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
from torch.nn import functional as F
from catboost import CatBoostRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


MODELS = {
    "M0_FTIR": ("FTIR", "FTIR available"),
    "M1_MORGAN": ("Morgan", "Polymer only"),
    "M2_STAGE1": ("Stage1", "Polymer only"),
    "M3_FTIR_MORGAN": ("FTIR + Morgan", "FTIR available"),
    "M4_FTIR_STAGE1": ("FTIR + Stage1", "FTIR available"),
    "M5_CL_POLY": ("CL Polymer", "Polymer only"),
    "M6_CL_SPEC": ("CL Spectrum", "FTIR available"),
    "M7_CL_FUSION": ("CL Fusion", "FTIR available"),
    "M8_CL_FUSION_MORGAN": ("CL Fusion + Morgan", "FTIR available"),
    "M9_SHUFFLED_FUSION": ("Shuffled Fusion", "FTIR available"),
}


def stage3_loader(root):
    path=root/"2_spec_3_polymer_rep_fusion.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing shared loader: {path}")
    spec=importlib.util.spec_from_file_location("spec11_fusion_stage3",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32-1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False


def standard_pair(tr,te):
    scaler=StandardScaler().fit(tr)
    return scaler.transform(tr).astype(np.float32),scaler.transform(te).astype(np.float32)


def train_pca_pair(xtr,xte,dim,seed):
    d=min(dim,len(xtr)-1,xtr.shape[1])
    if d<1:
        raise ValueError("Insufficient training samples for PCA")
    pca=PCA(n_components=d,svd_solver="randomized",random_state=seed)
    return standard_pair(pca.fit_transform(xtr),pca.transform(xte)), d


class FusionEncoders(nn.Module):
    """Three trainable heads operating on a frozen pretrained Transformer embedding."""
    def __init__(self,p_dim,s_dim,hidden,latent,dropout):
        super().__init__()
        def branch(d):
            return nn.Sequential(nn.Linear(d,hidden),nn.LayerNorm(hidden),nn.GELU(),
                                 nn.Dropout(dropout),nn.Linear(hidden,latent))
        self.polymer_encoder=branch(p_dim)
        self.spectrum_encoder=branch(s_dim)
        self.fusion_encoder=nn.Sequential(
            nn.Linear(2*latent,hidden),nn.LayerNorm(hidden),nn.GELU(),
            nn.Dropout(dropout),nn.Linear(hidden,latent))
        self.proj_poly=nn.Linear(latent,latent)
        self.proj_spec=nn.Linear(latent,latent)
        self.proj_fuse=nn.Linear(latent,latent)

    def forward(self,poly,spectrum):
        hp=self.polymer_encoder(poly)
        hs=self.spectrum_encoder(spectrum)
        hf=self.fusion_encoder(torch.cat((hp,hs),dim=1))
        return (F.normalize(self.proj_poly(hp),dim=-1),
                F.normalize(self.proj_spec(hs),dim=-1),
                F.normalize(self.proj_fuse(hf),dim=-1))


def multi_positive_nce(a,b,ids,tau):
    """Supervised by polymer ID, NOT gas labels. All same-polymer pairs positive.

    Row-normalized log-sum-exp handles 2+ spectra/polymer without classing
    genuine replicas as negatives. Symmetric directions ensure both encoders
    are trained; normalizing by #positives removes replica-count advantage.
    """
    scores=(a@b.T)/tau
    positive=(ids[:,None]==ids[None,:])
    def direction(logits,mask):
        masked=logits.masked_fill(~mask,torch.finfo(logits.dtype).min)
        return (torch.logsumexp(logits,dim=1) -
                torch.logsumexp(masked,dim=1) +
                torch.log(mask.sum(dim=1).float())).mean()
    return .5*(direction(scores,positive)+direction(scores.T,positive.T))


def train_encoders(poly,spec,groups,args,seed,device,shuffle=False):
    seed_all(seed)
    unique=np.unique(groups)
    if len(unique)<3:
        raise ValueError("Need at least three training polymers")
    group_rows={g:np.flatnonzero(groups==g) for g in unique}
    # Shuffled control: permute entire polymer-to-spectrum identity, preserving
    # all original within-polymer replicate structure and property-free labels.
    if shuffle:
        remap=dict(zip(unique,np.random.default_rng(seed+17).permutation(unique)))
        spec_use=np.empty_like(spec)
        for g in unique:
            dst=group_rows[g];src=group_rows[remap[g]]
            take=np.random.default_rng(seed+int(g)*97).choice(src,len(dst),replace=True)
            spec_use[dst]=spec[take]
    else:
        spec_use=spec
    net=FusionEncoders(poly.shape[1],spec.shape[1],args.hidden_dim,
                       args.latent_dim,args.dropout).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=args.learning_rate,
                          weight_decay=args.weight_decay)
    x=torch.as_tensor(poly,dtype=torch.float32,device=device)
    s=torch.as_tensor(spec_use,dtype=torch.float32,device=device)
    group_tensor=torch.as_tensor(pd.factorize(groups)[0],dtype=torch.long,device=device)
    rng=np.random.default_rng(seed+71)
    history=[]
    for epoch in range(args.epochs):
        net.train()
        shuffled=rng.permutation(unique)
        losses=[]
        for start in range(0,len(shuffled),args.groups_per_batch):
            subset=shuffled[start:start+args.groups_per_batch]
            if len(subset)<2:
                continue
            selected=[]
            for group in subset:
                candidates=group_rows[group]
                count=min(args.spectra_per_polymer,len(candidates))
                selected.extend(rng.choice(candidates,size=count,replace=False).tolist())
            ii=np.asarray(selected,dtype=int)
            zp,zs,zf=net(x[ii],s[ii])
            gids=group_tensor[ii]
            lp=multi_positive_nce(zp,zf,gids,args.temperature)
            ls=multi_positive_nce(zs,zf,gids,args.temperature)
            ld=multi_positive_nce(zp,zs,gids,args.temperature)
            loss=(args.w_pf*lp+args.w_sf*ls+args.w_ps*ld)/(
                args.w_pf+args.w_sf+args.w_ps)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite contrastive loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        if losses and (epoch==0 or (epoch+1)%args.log_every==0 or epoch+1==args.epochs):
            history.append({"epoch":epoch+1,"loss":float(np.mean(losses))})
    net.eval()
    return net,{"shuffle":shuffle,"n_training_polymers":len(unique),
                "replicates_min":min(len(v) for v in group_rows.values()),
                "replicates_max":max(len(v) for v in group_rows.values()),
                "loss_trace":history}


@torch.no_grad()
def representations(net,poly,spec,device,batch):
    result=[[],[],[]]
    for start in range(0,len(poly),batch):
        x=torch.as_tensor(poly[start:start+batch],dtype=torch.float32,device=device)
        s=torch.as_tensor(spec[start:start+batch],dtype=torch.float32,device=device)
        output=net(x,s)
        for result_list,rep in zip(result,output):
            result_list.append(rep.detach().cpu().numpy())
    return tuple(np.concatenate(part,axis=0) for part in result)


def catboost_predict(tr,te,y,seed,iterations,threads):
    model=CatBoostRegressor(iterations=iterations,depth=6,learning_rate=.05,
                            l2_leaf_reg=5,loss_function="RMSE",random_seed=seed,
                            thread_count=threads,verbose=False,
                            allow_writing_files=False)
    model.fit(tr,y)
    return np.asarray(model.predict(te),dtype=float)


def metric(y,p,g):
    macro=pd.DataFrame({"group":g,"err":np.abs(y-p)}).groupby("group")["err"].mean()
    return {"R2":float(r2_score(y,p)),
            "MAE":float(mean_absolute_error(y,p)),
            "RMSE":float(np.sqrt(mean_squared_error(y,p))),
            "polymer_macro_MAE":float(macro.mean())}


def aggregate(rows,columns,keys):
    grouped={}
    for r in rows:
        k=tuple(r[c] for c in keys)
        grouped.setdefault(k,[]).append(r)
    out=[]
    for key,values in sorted(grouped.items(),key=lambda kv:str(kv[0])):
        item=dict(zip(keys,key))
        for col in columns:
            a=np.asarray([r[col] for r in values],dtype=float)
            item[col]={"mean":float(a.mean()),"sd":float(a.std(ddof=1)) if len(a)>1 else 0.,
                       "n":len(a)}
        out.append(item)
    return out


def bootstrap(y,g,pred,seeds,n,seed):
    ids=np.unique(g)
    errors={}
    for model in MODELS:
        by_seed=[]
        for s in seeds:
            by_seed.append(pd.Series(np.abs(y-pred[s][model])).groupby(g).mean().reindex(ids).to_numpy())
        errors[model]=np.mean(by_seed,axis=0)
    rng=np.random.default_rng(seed)
    draw=rng.integers(0,len(ids),(n,len(ids)))
    pairs={"fusion_vs_ftir_stage1":("M7_CL_FUSION","M4_FTIR_STAGE1"),
           "fusion_vs_ftir_morgan":("M7_CL_FUSION","M3_FTIR_MORGAN"),
           "fusion_morgan_vs_ftir_morgan":("M8_CL_FUSION_MORGAN","M3_FTIR_MORGAN"),
           "fusion_vs_shuffled":("M7_CL_FUSION","M9_SHUFFLED_FUSION"),
           "cl_poly_vs_stage1":("M5_CL_POLY","M2_STAGE1")}
    out={}
    for title,(a,b) in pairs.items():
        diff=errors[b]-errors[a]
        sampled=diff[draw].mean(axis=1)
        out[title]={"candidate":a,"reference":b,"macro_MAE_gain":float(diff.mean()),
                    "ci95":np.quantile(sampled,[.025,.975]).tolist(),
                    "bootstrap_fraction_positive":float(np.mean(sampled>0))}
    return out


def make_figure(path,report,y,pred):
    plt.rcParams.update({"font.size":9,"axes.titlesize":11,"savefig.facecolor":"white"})
    fig,axs=plt.subplots(2,3,figsize=(20,11),constrained_layout=True)
    order=list(MODELS)
    colors=plt.get_cmap("tab10")
    lookup={r["model"]:r for r in report["full_summary"]}
    for ax,col,title in [(axs[0,0],"R2","A. Strict grouped-CV R2"),
                         (axs[0,1],"MAE","B. Strict grouped-CV MAE")]:
        values=[lookup[k][col]["mean"] for k in order]
        errs=[lookup[k][col]["sd"] for k in order]
        ax.bar(range(len(order)),values,color=[colors(i) for i in range(len(order))])
        ax.errorbar(range(len(order)),values,yerr=errs,fmt="none",ecolor="black",capsize=2)
        ax.set(xticks=range(len(order)),xticklabels=[MODELS[k][0] for k in order],title=title)
        ax.tick_params(axis="x",rotation=33,labelsize=7)
        if col=="R2":ax.axhline(0,color="black",ls="--",lw=.8)
    ax=axs[0,2]
    candidates=["M0_FTIR","M4_FTIR_STAGE1","M3_FTIR_MORGAN", "M7_CL_FUSION",
                "M8_CL_FUSION_MORGAN","M9_SHUFFLED_FUSION"]
    s=report["seeds"][0]
    allvals=np.r_[y,*[pred[s][k] for k in candidates]]
    lim=(float(allvals.min())-.2,float(allvals.max())+.2)
    for idx,k in enumerate(candidates):
        ax.scatter(y,pred[s][k],alpha=.28,s=13,label=MODELS[k][0],color=colors(idx))
    ax.plot(lim,lim,"k--",lw=1,label="Ideal y = x")
    ax.set(xlim=lim,ylim=lim,xlabel="Actual log10 CO2 permeability",
           ylabel="Predicted log10 CO2 permeability",
           title=f"C. Predictions vs actual (OOF seed {s})")
    ax.legend(fontsize=7,loc="upper left",frameon=True,ncol=1)
    ax=axs[1,0]
    use=["M1_MORGAN","M2_STAGE1","M3_FTIR_MORGAN","M4_FTIR_STAGE1",
         "M7_CL_FUSION","M8_CL_FUSION_MORGAN"]
    for i,k in enumerate(use):
        a=pred[s][k]
        ax.scatter(y,a-y,s=12,alpha=.27,label=MODELS[k][0],color=colors(i))
    ax.axhline(0,color="black",ls="--",lw=.8)
    ax.set(xlabel="Actual log10 CO2 permeability",ylabel="Prediction residual",
           title="D. Prediction residuals")
    ax.legend(fontsize=7,ncol=2)
    ax=axs[1,1]
    pairs=report["paired_bootstrap"]
    names=list(pairs)
    gain=[pairs[k]["macro_MAE_gain"] for k in names]
    lower=[v-pairs[k]["ci95"][0] for v,k in zip(gain,names)]
    upper=[pairs[k]["ci95"][1]-v for v,k in zip(gain,names)]
    ax.errorbar(range(len(names)),gain,yerr=[lower,upper],fmt="o",capsize=3,color="teal")
    ax.axhline(0,color="black",ls="--",lw=1)
    ax.set(xticks=range(len(names)),xticklabels=[k.replace("_"," ") for k in names],
           title="E. Polymer-level paired bootstrap (95% CI)",
           ylabel="Macro-MAE improvement (positive is better)")
    ax.tick_params(axis="x",rotation=25,labelsize=7)
    ax=axs[1,2]
    modes=["Polymer only","FTIR available"]
    for j,mode in enumerate(modes):
        ks=[k for k in order if MODELS[k][1]==mode]
        ax.scatter([lookup[k]["MAE"]["mean"] for k in ks],
                   [lookup[k]["R2"]["mean"] for k in ks],
                   s=65,marker=("o" if j==0 else "s"),label=mode)
        for k in ks:
            ax.annotate(k.split("_")[0],(lookup[k]["MAE"]["mean"],lookup[k]["R2"]["mean"]),
                        xytext=(4,3),textcoords="offset points",fontsize=8)
    ax.axhline(0,color="gray",ls="--",lw=.8)
    ax.set(xlabel="MAE (lower better)",ylabel="R2 (higher better)",
           title="F. Accuracy vs available inference modalities")
    ax.legend(fontsize=8)
    fig.suptitle(f"2_spec_11 revised | MatMCL multi-FTIR fusion + CatBoost | "
                 f"{report['target']} | {report['n_polymers']} polymers | "
                 f"{len(report['seeds'])} seeds",fontsize=15)
    fig.savefig(path,dpi=200)
    plt.close(fig)


def run(args):
    root=Path(__file__).resolve().parent
    stage3=stage3_loader(root)
    source=stage3.find_dataset(root,args.input_dir)
    checkpoint=(Path(args.checkpoint).expanduser().resolve() if args.checkpoint
                else root/"weight/1r_a_polymer_encoder.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing Stage1 checkpoint: {checkpoint}")
    device="cuda" if args.device=="auto" and torch.cuda.is_available() else (
        "cpu" if args.device=="auto" else args.device)
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    meta=stage3.prepare_table(source,args.target)
    original_n=len(meta)
    meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    spectra=np.asarray(stage3.spectral_matrix(source,meta),dtype=float)
    embeddings,teacher_audit=stage3.tensor_embeddings(
        root,meta,checkpoint,device,args.batch_size,"indexed")
    embeddings=np.asarray(embeddings,dtype=float)
    morgan,invalid=stage3.morgan_matrix(meta)
    morgan=np.asarray(morgan,dtype=float)
    y=np.log10(meta[stage3.TARGETS[args.target]].to_numpy(dtype=float))
    groups=meta.Item.to_numpy(dtype=int)
    if not all(np.isfinite(a).all() for a in (spectra,embeddings,morgan,y)):
        raise ValueError("Nonfinite data in input matrices or targets")
    prediction={seed:{name:np.full(len(y),np.nan) for name in MODELS} for seed in args.seeds}
    rows=[];fold_records=[];train_histories=[]
    for seed in args.seeds:
        for fold,(tr,te) in enumerate(stage3.splits(groups,seed)):
            if np.intersect1d(np.unique(groups[tr]),np.unique(groups[te])).size:
                raise AssertionError("Polymer group leakage in Stage3 splits")
            (xtr,xte),dx=train_pca_pair(spectra[tr],spectra[te],args.ftir_dim,seed+fold)
            (ptr,pte),dp=train_pca_pair(embeddings[tr],embeddings[te],args.poly_dim,seed+fold)
            (mtr,mte),dm=train_pca_pair(morgan[tr],morgan[te],args.morgan_dim,seed+fold)
            fold_seed=seed*10007+fold*101
            net,hist=train_encoders(ptr,xtr,groups[tr],args,fold_seed,device,False)
            shuffled,shist=train_encoders(ptr,xtr,groups[tr],args,fold_seed+991,device,True)
            train_histories.extend([{"seed":seed,"fold":fold,"type":"real",**hist},
                                    {"seed":seed,"fold":fold,"type":"shuffled",**shist}])
            zp_tr,zs_tr,zf_tr=representations(net,ptr,xtr,device,args.batch_size)
            zp_te,zs_te,zf_te=representations(net,pte,xte,device,args.batch_size)
            _,_,sf_tr=representations(shuffled,ptr,xtr,device,args.batch_size)
            _,_,sf_te=representations(shuffled,pte,xte,device,args.batch_size)
            features={
              "M0_FTIR":(xtr,xte),"M1_MORGAN":(mtr,mte),
              "M2_STAGE1":(ptr,pte),
              "M3_FTIR_MORGAN":(np.column_stack((xtr,mtr)),np.column_stack((xte,mte))),
              "M4_FTIR_STAGE1":(np.column_stack((xtr,ptr)),np.column_stack((xte,pte))),
              "M5_CL_POLY":(zp_tr,zp_te),"M6_CL_SPEC":(zs_tr,zs_te),
              "M7_CL_FUSION":(zf_tr,zf_te),
              "M8_CL_FUSION_MORGAN":(np.column_stack((zf_tr,mtr)),np.column_stack((zf_te,mte))),
              "M9_SHUFFLED_FUSION":(sf_tr,sf_te),
            }
            fold_records.append({"seed":seed,"fold":fold,"train_spectra":len(tr),
                "test_spectra":len(te),"train_polymers":int(len(np.unique(groups[tr]))),
                "test_polymers":int(len(np.unique(groups[te]))),
                "FTIR_dim":dx,"Stage1_dim":dp,"Morgan_dim":dm})
            for name,(a,b) in features.items():
                # Downstream model inputs standardized from outer TRAIN only.
                a,b=standard_pair(a,b)
                p=catboost_predict(a,b,y[tr],fold_seed,args.iterations,args.threads)
                prediction[seed][name][te]=p
                rows.append({"seed":seed,"fold":fold,"model":name,
                             **metric(y[te],p,groups[te])})
    if any(not np.isfinite(a).all() for pack in prediction.values() for a in pack.values()):
        raise RuntimeError("Incomplete grouped OOF prediction coverage")
    full=[{"seed":seed,"model":name,**metric(y,p,groups)}
          for seed,by_model in prediction.items() for name,p in by_model.items()]
    summary=aggregate(full,["R2","MAE","RMSE","polymer_macro_MAE"],["model"])
    if {x["model"] for x in summary}!=set(MODELS):
        raise RuntimeError("Missing model in summary; see run metadata")
    report={"stage":"2_spec_11_matmcl_inspired_fusion_encoder",
        "target":args.target,"n_spectra":len(y),"n_polymers":len(np.unique(groups)),
        "excluded_missing_smiles":original_n-len(meta),"data_path":str(source),
        "checkpoint":str(checkpoint),"teacher_audit":teacher_audit,
        "invalid_morgan_ids":invalid,"models":{k:{"label":v[0],"inference":v[1]} for k,v in MODELS.items()},
        "seeds":args.seeds,"full_summary":summary,"full_label_runs":full,
        "fold_metric_runs":rows,"fold_metadata":fold_records,"pretrain_histories":train_histories,
        "paired_bootstrap":bootstrap(y,groups,prediction,args.seeds,args.bootstrap,args.bootstrap_seed),
        "settings":{"epochs":args.epochs,"iterations":args.iterations,
            "poly_dim":args.poly_dim,"ftir_dim":args.ftir_dim,"morgan_dim":args.morgan_dim,
            "latent_dim":args.latent_dim,"hidden_dim":args.hidden_dim,
            "groups_per_batch":args.groups_per_batch,
            "spectra_per_polymer":args.spectra_per_polymer,"temperature":args.temperature,
            "weights":{"poly_fusion":args.w_pf,"spectrum_fusion":args.w_sf,
                       "poly_spectrum":args.w_ps},"device":device},
        "protocol":"5-fold group-CV by polymer; train-fold-only PCA/scalers; group-balanced multi-positive InfoNCE uses multiple measured FTIR per polymer; fused latent shared by three heads. CatBoost on frozen learned representations; repeated CV predictions only outer-test.",
        "warnings":[
          "Stage1 Transformer backbone weights are loaded and frozen; trainable polymer adapter is optimized jointly with spectrum/fusion encoders.",
          "M0/M3/M4/M6/M7/M8/M9 use REAL FTIR at inference; M1/M2/M5 use polymer-only inputs. Do not compare as equivalent information budgets.",
          "The three latent vectors have a shared dimension and alignment objective but use separate projection heads.",
          "Multiple measured spectra from the same polymer form positives; no spectral centroids used in contrastive fitting.",
          "Pretraining requires no CO2 labels; CatBoost uses outer-TRAIN CO2 labels.",
          "Stage1 checkpoint may have pretraining polymer overlap, not independently audited.",
          "Repeated CV and polymer bootstrap uncertainty are descriptive and conditional on fixed hyperparameters."],
        "environment":{"python":platform.python_version(),"torch":torch.__version__,
                       "numpy":np.__version__}}
    out=(Path(args.output_dir).expanduser().resolve() if args.output_dir
         else root/"stage2_spec_11_fusion_outputs")
    out.mkdir(parents=True,exist_ok=True)
    stem=f"2_spec_11_{args.target.lower()}_matmcl_fusion_encoder"
    path_png=out/(stem+".png");path_json=out/(stem+".json")
    # Both results are saved even when plotting fails, so training need not be
    # repeated merely because of a figure-formatting error.
    path_json.write_text(json.dumps(report,indent=2,ensure_ascii=False,
        default=lambda obj:obj.item() if isinstance(obj,np.generic) else str(obj)),encoding="utf-8")
    make_figure(path_png,report,y,prediction)
    print(json.dumps({"png":str(path_png),"json":str(path_json),
      "R2":{r["model"]:round(r["R2"]["mean"],3) for r in summary}},ensure_ascii=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target",choices=["CO2","H2","N2","O2","CH4","He"],default="CO2")
    ap.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    ap.add_argument("--epochs",type=int,default=120)
    ap.add_argument("--iterations",type=int,default=400)
    ap.add_argument("--ftir-dim",type=int,default=24)
    ap.add_argument("--poly-dim",type=int,default=32)
    ap.add_argument("--morgan-dim",type=int,default=16)
    ap.add_argument("--hidden-dim",type=int,default=96)
    ap.add_argument("--latent-dim",type=int,default=32)
    ap.add_argument("--dropout",type=float,default=.1)
    ap.add_argument("--groups-per-batch",type=int,default=16)
    ap.add_argument("--spectra-per-polymer",type=int,default=3)
    ap.add_argument("--temperature",type=float,default=.1)
    ap.add_argument("--learning-rate",type=float,default=3e-4)
    ap.add_argument("--weight-decay",type=float,default=.01)
    ap.add_argument("--w-pf",type=float,default=1.)
    ap.add_argument("--w-sf",type=float,default=1.)
    ap.add_argument("--w-ps",type=float,default=1.)
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--bootstrap",type=int,default=2000)
    ap.add_argument("--bootstrap-seed",type=int,default=20261111)
    ap.add_argument("--log-every",type=int,default=20)
    ap.add_argument("--input-dir",default=None)
    ap.add_argument("--checkpoint",default=None)
    ap.add_argument("--output-dir",default=None)
    ap.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    ap.add_argument("--batch-size",type=int,default=64)
    args=ap.parse_args()
    if len(args.seeds)<2 or len(set(args.seeds))!=len(args.seeds):
        ap.error("Provide at least two distinct CV seeds")
    integer=[args.epochs,args.iterations,args.ftir_dim,args.poly_dim,args.morgan_dim,
             args.hidden_dim,args.latent_dim,args.groups_per_batch,args.spectra_per_polymer,
             args.threads,args.log_every,args.bootstrap,args.batch_size]
    if min(integer)<1 or args.groups_per_batch<2 or args.bootstrap<100:
        ap.error("Positive settings; groups-per-batch >= 2; bootstrap >=100")
    if args.temperature<=0 or min(args.w_pf,args.w_sf,args.w_ps)<0 or (
        args.w_pf+args.w_sf+args.w_ps)<=0:
        ap.error("Positive tau and nonnegative weights with positive sum required")
    run(args)


if __name__=="__main__":
    main()
