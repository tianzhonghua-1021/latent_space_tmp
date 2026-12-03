#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2D.5 | Final representation-domain-shift & transfer failure audit.

Reads Stage2D.4 JSON and first-seed Stage2D.4 MoE checkpoints; DOES NOT
train new weights. Audits:
  1. Held-out performance and selection reliability across prior 5 seeds;
  2. First-seed group-level errors and embedding nearest-train distances;
  3. Cross-dataset raw Stage1 polymer-representation overlap (group-weighted);
  4. Optional fixed-group-split / varied-initialization test (no weights saved).

Saves ONE JSON and ONE 3x3 PNG; never saves new model weights.
Place next to 2_d_4_selective_transfer.py and earlier companion scripts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.neighbors import NearestNeighbors

HERE=Path(__file__).resolve().parent


def import_d4():
    src=HERE/"2_d_4_selective_transfer.py"
    if not src.is_file():
        raise FileNotFoundError(f"Required sibling: {src}")
    spec=importlib.util.spec_from_file_location("stage2d5_d4",src)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


d4=import_d4()
d3=d4.d3
d1=d4.d1
NAMES=tuple(d4.NAMES)
STRATEGIES=tuple(d4.STRATEGIES)


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage2d4-json",type=Path,required=True)
    p.add_argument("--checkpoint-dir",type=Path,default=None)
    p.add_argument("--stage1-checkpoint",type=Path,default=None)
    p.add_argument("--data-dir",type=Path,default=HERE.parent)
    p.add_argument("--bcp",type=Path)
    p.add_argument("--self-assembly",type=Path)
    p.add_argument("--spindb",type=Path)
    p.add_argument("--bcp-sheet",default="diblock")
    p.add_argument("--bcp-header",type=int,default=1)
    p.add_argument("--min-class",type=int,default=50)
    p.add_argument("--allow-provisional-psmiles",action="store_true")
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--output",type=Path,default=HERE/"stage2d_5_outputs")
    p.add_argument("--max-points",type=int,default=600,
                   help="Max unique groups/rows for cross-domain similarity matrix")
    p.add_argument("--run-fixed-split-control",action="store_true",
                   help="Optional TRAINING: fixed target groups, change initialization only; never save weights")
    p.add_argument("--init-seeds",nargs="+",type=int,default=[101,102,103])
    p.add_argument("--control-target",choices=list(NAMES),default="SpinDB")
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--patience",type=int,default=8)
    p.add_argument("--loto-epochs",type=int,default=30)
    p.add_argument("--loto-patience",type=int,default=8)
    p.add_argument("--batch-size",type=int,default=96)
    p.add_argument("--lr",type=float,default=7e-4)
    p.add_argument("--private-scale",type=float,default=.12)
    p.add_argument("--experts",type=int,default=3)
    p.add_argument("--quick",action="store_true",help="Limit optional fixed-split training to 2 epochs")
    return p.parse_args()


def finite(v):
    x=float(v)
    return x if np.isfinite(x) else None


def robust_spearman(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    ok=np.isfinite(x)&np.isfinite(y)
    if ok.sum()<4 or np.std(x[ok])<1e-12 or np.std(y[ok])<1e-12:
        return {"rho":None,"p":None,"n":int(ok.sum())}
    s=spearmanr(x[ok],y[ok])
    return {"rho":finite(s.statistic),"p":finite(s.pvalue),"n":int(ok.sum())}


def metric_by_group(target,true,pred,groups,train_scale):
    report=[]
    ys=np.asarray(true)
    preds=np.asarray(pred)
    gs=np.asarray(groups,dtype=str)
    for group in np.unique(gs):
        ix=np.flatnonzero(gs==group)
        yy,pp=ys[ix],preds[ix]
        if target=="BCPs":
            error=float(np.mean(yy!=pp))
            metrics={"accuracy":float(accuracy_score(yy,pp)),
                     "macro_f1_present_classes":float(f1_score(yy,pp,average="macro",zero_division=0))}
        else:
            error=float(np.mean(np.abs(yy-pp)))
            metrics={"mae":error,
                     "r2":float(r2_score(yy,pp)) if len(ix)>=3 and np.std(yy)>1e-8 else None,
                     "mean_true":float(np.mean(yy)),"std_true":float(np.std(yy))}
        report.append({"group":group,"rows":len(ix),"error":error,
                       "standardized_error":float(error/max(train_scale,1e-6)) if target!="BCPs" else error,
                       "metrics":metrics})
    return sorted(report,key=lambda a:a["standardized_error"],reverse=True)


def sample_representation(model,name,item,ids,device):
    model.eval()
    p=item["process"][ids].to(device)
    z=item["polymer"][ids].to(device)
    zs=[]
    with torch.no_grad():
        for i in range(0,len(ids),256):
            zs.append(model.encode_shared(name,p[i:i+256],z[i:i+256]).cpu().numpy())
    return np.concatenate(zs,axis=0).astype(np.float32)


def cosine_nn(train,test):
    # Normalized embeddings make cosine OOD scores comparable across lengths.
    norm_train=np.linalg.norm(train,axis=1)
    norm_test=np.linalg.norm(test,axis=1)
    a=train/np.maximum(norm_train[:,None],1e-12)
    b=test/np.maximum(norm_test[:,None],1e-12)
    nn=NearestNeighbors(n_neighbors=1,metric="cosine",algorithm="brute")
    nn.fit(a)
    dist,_=nn.kneighbors(b)
    return dist[:,0].astype(float)


def load_model(path,device):
    try:blob=torch.load(path,map_location="cpu",weights_only=True)
    except TypeError:blob=torch.load(path,map_location="cpu")
    if blob.get("stage")!="2D.4":
        raise ValueError(f"Unexpected checkpoint stage {blob.get('stage')}: {path}")
    kwargs={k:blob["model_config"][k] for k in
            ("process_dims","polymer_dim","outputs","private_scale","experts")}
    model=d3.CollaborativeMoE(**kwargs)
    model.load_state_dict(blob["model_state"],strict=True)
    model.eval().to(device)
    return model,blob


def find_checkpoint(result,first_seed,target,strategy,root):
    key=f"{target}/{strategy}"
    entry=result["per_seed"][0]["checkpoints"].get(key)
    if entry is None:
        raise FileNotFoundError(f"Checkpoint metadata absent: {key}. D4 checkpoints required.")
    path=root/entry["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing Stage2D.4 checkpoint: {path}")
    return path


def nearest_group_diagnostic(model,target,item,device):
    train=item["split"]["train"]
    test=item["split"]["test"]
    ztrain=sample_representation(model,target,item,train,device)
    ztest=sample_representation(model,target,item,test,device)
    nearest=cosine_nn(ztrain,ztest)
    pred,_=d1.predict_and_embed(model,target,item,test,device)
    y=np.asarray(item["y"])[test]
    if target=="BCPs":
        errors=(pred!=y).astype(float)
        train_scale=1.
    else:
        train_scale=float(max(np.std(item["y"][train]),1e-6))
        errors=np.abs(pred-y)/train_scale
    corr=robust_spearman(nearest,errors)
    group_rows=metric_by_group(target,y,pred,item["groups"][test],train_scale)
    gname=np.asarray(item["groups"][test],dtype=str)
    for group in group_rows:
        z=nearest[gname==group["group"]]
        group["nn_cosine_distance_mean"]=float(np.mean(z))
        group["nn_cosine_distance_max"]=float(np.max(z))
    group_corr=robust_spearman([g["nn_cosine_distance_mean"] for g in group_rows],
                              [g["standardized_error"] for g in group_rows])
    # Train-to-train reference must exclude self-nearest neighbors.
    zz=ztrain/np.maximum(np.linalg.norm(ztrain,axis=1,keepdims=True),1e-12)
    knn=NearestNeighbors(n_neighbors=2,metric="cosine",algorithm="brute").fit(zz)
    dd,_=knn.kneighbors(zz)
    # The prediction above already covers this test split. Compute metrics
    # directly: d4.predict_split expects the full tasks dictionary, not item.
    test_metrics=d1.c2.metrics(y,pred,item["type"],
                                item["outputs"] if item["type"]=="classification" else None)
    return {"test_metrics":test_metrics,
            "n_train":len(train),"n_test":len(test),"test_group_count":len(np.unique(gname)),
            "test_distance_mean":float(np.mean(nearest)),
            "test_distance_p90":float(np.quantile(nearest,.9)),
            "train_leave_self_out_mean":float(np.mean(dd[:,1])),
            "distance_ratio_test_to_train":float(np.mean(nearest)/max(np.mean(dd[:,1]),1e-8)),
            "distance_error_spearman":corr,
            "group_distance_error_spearman":group_corr,
            "worst_groups":group_rows[:15],"all_groups":group_rows,
            "scatter":{"distance":nearest.tolist(),"error":errors.tolist()},
            "distance_sample":nearest[:min(300,len(nearest))].tolist()}


def normalized_vector(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def raw_polymer_domain_audit(tasks,bcp_map,name_map,cached,args):
    """Compare frozen Stage1 features before dataset-specific scaling.

    Reports row- and group-balanced centroids; raw Stage1 vectors share a
    tokenizer/encoder space. Missing structure placeholders tracked separately.
    """
    centers={};reprs={};coverage={};sampling={}
    rng=np.random.default_rng(1234)
    for name in NAMES:
        item=tasks[name]
        raw,valid=d1.c2.embed_rows(name,item["df"],bcp_map,name_map,cached,True)
        coverage[name]={"block_A":float(np.mean(valid[:,0])),
                        "block_B":float(np.mean(valid[:,1])),
                        "both":float(np.mean(np.all(valid>0,axis=1)))}
        # Aggregate each independent chemical group once to avoid repeated
        # experimental conditions over-weighting the same polymer identity.
        g=np.asarray(item["groups"],dtype=str)
        grouped=[]
        for group in np.unique(g):
            selected=np.flatnonzero(g==group)
            relevant=selected[np.any(valid[selected]>0,axis=1)]
            if len(relevant):grouped.append(np.mean(raw[relevant],axis=0))
        mat=np.asarray(grouped,dtype=np.float32)
        if len(mat)==0:
            raise RuntimeError(f"No valid structural embeddings in {name}")
        if len(mat)>args.max_points:
            mat=mat[rng.choice(len(mat),args.max_points,replace=False)]
        mat=normalized_vector(mat)
        centers[name]=normalized_vector(mat.mean(axis=0,keepdims=True))[0]
        reprs[name]=mat
        cov=np.linalg.svd(mat-mat.mean(axis=0),compute_uv=False)**2
        eig=cov/cov.sum() if cov.sum()>0 else np.array([1.])
        entropy=-np.sum(eig[eig>0]*np.log(eig[eig>0]))
        sampling[name]={"n_group_centroids":len(mat),"effective_rank":float(np.exp(entropy)),
                        "top5_variance_fraction":float(np.sum(eig[:5]))}
    centroid_cos={}; cross_nn={}
    for a in NAMES:
        centroid_cos[a]={};cross_nn[a]={}
        for b in NAMES:
            centroid_cos[a][b]=float(centers[a]@centers[b])
            cross_nn[a][b]=float(np.mean(cosine_nn(reprs[b],reprs[a])))
    return {"stage1_structure_coverage":coverage,"group_balanced":sampling,
            "centroid_cosine":centroid_cos,"mean_nearest_cosine_distance":cross_nn,
            "limitations":"Chemical group identities differ across datasets; raw Stage1 embeddings "
                          "have provisional mapping and some missing structures. "
                          "Similarity alone is NOT physical transfer proof."}


def historical_diagnostics(report):
    """Read only stored held-out scores; do not infer seed variance cause."""
    out={}
    for target in NAMES:
        key=d4.metric_name(target)
        row=report["summary"][target]
        base=np.asarray(row["target_only"]["seed_scores"],dtype=float)
        scores={}
        for strategy in STRATEGIES:
            entry=row[strategy]
            z=np.asarray(entry["seed_scores"],dtype=float)
            delta=z-base
            scores[strategy]={"test_mean":float(z.mean()),
                              "test_sd":float(np.std(z,ddof=1)) if len(z)>1 else None,
                              "paired_delta_mean":float(delta.mean()),
                              "paired_delta_sd":float(np.std(delta,ddof=1)) if len(delta)>1 else None,
                              "negative_score_seed_count":int(np.sum(z<0)),
                              "positive_transfer_count":int(np.sum(delta>0)),
                              "seeds":report["run"]["seeds"],
                              "seed_scores":z.tolist(),"paired_deltas":delta.tolist(),
                              "selection_frequency":entry.get("selection_frequency",{})}
        out[target]={"metric":key,"target_only_scores":base.tolist(),
                     "strategies":scores,
                     "test_group_shift_and_initialization_conflated":True}
    return out


def fixed_split_control(tasks,args,device):
    """Optional training with same groups, different initializations.

    Nothing is saved; report only target-only vs all on identical groups.
    """
    target=args.control_target
    rows=[]
    for seed in args.init_seeds[:1] if args.quick else args.init_seeds:
        for kind,subset in (("target_only",(target,)),("all_three",NAMES)):
            model,hist,epoch,_=d3.train("D3_MOE",subset,tasks,args,device,
                                        int(seed),loto=True,target=target)
            val=d4.predict_split(model,target,tasks,device,"val")
            test=d4.predict_split(model,target,tasks,device,"test")
            rows.append({"init_seed":int(seed),"mode":kind,"best_epoch":epoch,
                         "val":val,"test":test})
            print(f"[FIXED SPLIT] init={seed} {kind} {d4.metric_name(target)}="
                  f"{test[d4.metric_name(target)]:+.4f}",flush=True)
            del model
    return {"target":target,"fixed_group_partition_seed":args.seed,
            "training_initializations":rows,
            "interpretation":"Same group split, distinct train/init seeds; compares optimization variance "
                             "without changing test chemical groups"}


def plot_report(historical,geometry,raw,control,path):
    fig,axes=plt.subplots(3,3,figsize=(20,14),constrained_layout=True)
    fig.suptitle("Stage 2D.5 | Final domain-shift and transfer failure audit",fontsize=19)
    cols=["#839eb9","#db9e56","#459f98","#927cb0"]
    for i,name in enumerate(NAMES):
        ax=axes[0,i]
        xs=np.asarray(historical[name]["target_only_scores"])
        ax.plot(range(len(xs)),xs,"o--",label="Target-only",color="#555",lw=1.2)
        for j,arm in enumerate(("D4_0_ALL","D4_2_ADAPTIVE","D4_3_SELECTIVE")):
            y=historical[name]["strategies"][arm]["seed_scores"]
            ax.plot(range(len(y)),y,"o-",label=arm.replace("D4_",""),color=cols[j],lw=1.3)
        ax.axhline(0,color="#666",lw=.8)
        ax.set_xticks(range(len(xs)),historical[name]["strategies"]["D4_0_ALL"]["seeds"])
        ax.set_xlabel("Group partition + initialization seed")
        ax.set_title(f"{'ABC'[i]} | {name}: held-out {historical[name]['metric']}")
        ax.legend(fontsize=7)
        ax=axes[1,i]
        g=geometry[name]["D4_3_SELECTIVE"]
        xx=np.asarray(g["scatter"]["distance"]); yy=np.asarray(g["scatter"]["error"])
        ax.scatter(xx,yy,alpha=.42,s=12,color=cols[i],edgecolors="none")
        corr=g["distance_error_spearman"]["rho"]
        ax.set_title(f"{'DEF'[i]} | Nearest-train distance vs error (ρ={corr if corr is not None else float('nan'):.2f})")
        ax.set_xlabel("Cosine distance to training representation")
        ax.set_ylabel("Misclassification / standardized |error|")
    ax=axes[2,0]
    mat=np.array([[raw["centroid_cosine"][a][b] for b in NAMES] for a in NAMES])
    im=ax.imshow(mat,cmap="viridis",vmin=-1,vmax=1)
    ax.set_xticks(range(3),NAMES,rotation=17)
    ax.set_yticks(range(3),NAMES)
    for i in range(3):
        for j in range(3):ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",color="white" if mat[i,j]<.45 else "black")
    ax.set_title("G | Raw Stage1 group-centroid cosine")
    fig.colorbar(im,ax=ax,fraction=.047,pad=.04)
    ax=axes[2,1]
    mat2=np.array([[raw["mean_nearest_cosine_distance"][a][b] for b in NAMES] for a in NAMES])
    im2=ax.imshow(mat2,cmap="magma_r")
    ax.set_xticks(range(3),NAMES,rotation=17)
    ax.set_yticks(range(3),NAMES)
    for i in range(3):
        for j in range(3):ax.text(j,i,f"{mat2[i,j]:.2f}",ha="center",va="center",color="black")
    ax.set_title("H | Mean nearest raw Stage1 group distance")
    fig.colorbar(im2,ax=ax,fraction=.047,pad=.04)
    ax=axes[2,2]
    ratio=[geometry[n]["D4_3_SELECTIVE"]["distance_ratio_test_to_train"] for n in NAMES]
    ax.bar(range(3),ratio,color=cols[:3])
    ax.set_xticks(range(3),NAMES,rotation=12)
    ax.axhline(1,color="#555",ls="--",lw=1)
    ax.set_title("I | Test-to-train nearest-distance ratio")
    ax.set_ylabel("Mean test NN / mean leave-self-out train NN")
    for ax in axes.flat:ax.grid(axis="y",alpha=.12)
    fig.savefig(path,dpi=165,bbox_inches="tight")
    plt.close(fig)


def main():
    args=parse_args()
    if not args.allow_provisional_psmiles:
        raise SystemExit("Pass --allow-provisional-psmiles to acknowledge chemical mapping uncertainty")
    if min(args.threads,args.max_points,args.batch_size,args.epochs,args.patience,
           args.loto_epochs,args.loto_patience)<=0:
        raise ValueError("All counts/epochs/patience parameters must be positive")
    doc=json.loads(args.stage2d4_json.read_text(encoding="utf-8"))
    if doc.get("stage")!="2D.4" or not doc.get("per_seed"):
        raise ValueError("--stage2d4-json is not a completed D2.4 result file")
    args.seed=int(doc["run"]["seeds"][0])
    if args.stage1_checkpoint is None:
        args.stage1_checkpoint=Path(doc["stage1"]["path"])
    if not args.stage1_checkpoint.is_file():
        raise FileNotFoundError("Stage1 checkpoint missing: pass --stage1-checkpoint with your local path")
    ckpt_root=args.checkpoint_dir or args.stage2d4_json.resolve().parent
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available()
                        else "cpu" if args.device=="auto" else args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    args._device=device
    started=time.time()
    print(f"[SOURCE] D2.4 results={args.stage2d4_json}",flush=True)
    print(f"[CHECKPOINTS] {ckpt_root} | first split seed={args.seed}",flush=True)
    historical=historical_diagnostics(doc)
    frames,paths=d1.c2.prepare_data(args)
    for name,p in paths.items():
        expected=doc.get("sources",{}).get(name,{}).get("sha256")
        actual=d1.c2.file_sha(p)
        if expected and actual!=expected:
            raise RuntimeError(f"Dataset changed since D2.4: {name}; sha256 mismatch ({p})")
    source_stage1_sha=doc.get("stage1",{}).get("sha256")
    if source_stage1_sha and d1.c2.file_sha(args.stage1_checkpoint)!=source_stage1_sha:
        raise RuntimeError("Stage1 checkpoint differs from D2.4; use the matching checkpoint")
    stage1,vocab,config=d1.c2.stage1_model(args.stage1_checkpoint,device)
    bcp_map,structure_meta,name_map,tokens,units,issues=d1.c2.structure_catalog(frames,vocab,config)
    upstream=d1.c2.encode_catalog(stage1,tokens,device)
    del stage1
    tasks=d1.prepare_tasks(args,frames,bcp_map,name_map,upstream)
    raw=raw_polymer_domain_audit(tasks,bcp_map,name_map,upstream,args)
    geometry={}
    for target in NAMES:
        geometry[target]={}
        for method in ("D4_0_ALL","D4_3_SELECTIVE"):
            path=find_checkpoint(doc,args.seed,target,method,ckpt_root)
            model,blob=load_model(path,device)
            if blob.get("seed")!=args.seed or blob.get("target")!=target:
                raise RuntimeError(f"Checkpoint identity mismatch: {path}")
            measure=nearest_group_diagnostic(model,target,tasks[target],device)
            measure["checkpoint"]=str(path)
            measure["checkpoint_best_epoch"]=blob.get("best_epoch")
            geometry[target][method]=measure
            print(f"[DOMAIN] {target:<13} {method:<16} "
                  f"rho={measure['distance_error_spearman']['rho']} "
                  f"test/trainNNratio={measure['distance_ratio_test_to_train']:.3f}",flush=True)
            del model
    fixed=fixed_split_control(tasks,args,device) if args.run_fixed_split_control else None
    # Conservative final decision; not a statistical hypothesis test.
    transfer={} ; readiness={}
    for target in NAMES:
        arms=historical[target]["strategies"]
        best=max(STRATEGIES,key=lambda m:arms[m]["paired_delta_mean"])
        positive=arms[best]["positive_transfer_count"]
        transfer[target]={"largest_observed_mean_delta_method":best,
                          "largest_mean_delta":arms[best]["paired_delta_mean"],
                          "positive_count_of_seeds":positive,
                          "reproducible_positive_gain":bool(positive==len(doc["run"]["seeds"]) and arms[best]["paired_delta_mean"]>0)}
        readiness[target]="not_yet_validated" if not transfer[target]["reproducible_positive_gain"] else "candidate_only"
    report={"stage":"2D.5","created_utc":datetime.now(timezone.utc).isoformat(),
            "data_sources":{n:str(p) for n,p in paths.items()},
            "d4_input":str(args.stage2d4_json),"d4_seeds":doc["run"]["seeds"],
            "first_seed":args.seed,"device":str(device),
            "historical_repeated_group_splits":historical,
            "first_seed_geometry":geometry,
            "raw_stage1_domain_overlap":raw,
            "fixed_group_split_reinitialization":fixed,
            "final_stage2d_assessment":{
                "per_task":transfer,"transfer_readiness":readiness,
                "recommendation":"Freeze architecture development at Stage2D.5; do not claim stable cross-task transfer. "
                                 "Proceed Stage3 only as a controlled, evidence-aware comparison against process baselines.",
                "evidence_level":"Exploratory, 5 combined split/initialization seeds; fixed-split control is optional",
                "caveats":["All Stage1 BigSMILES/name structural mappings are provisional",
                           "Nearest distance is descriptive, not a causal explanation of error",
                           "D4 seed variation changes both group partition and initialization",
                           "Checkpoint-based geometry is available only for D4's first seed",
                           "Task-specific Stage2 process adapters cannot directly accept PEDOT process columns"]},
            "elapsed_seconds":round(time.time()-started,1)}
    figure=out/"2_d_5_transfer_failure_audit.png"
    js=out/"2_d_5_transfer_failure_audit.json"
    plot_report(historical,geometry,raw,fixed,figure)
    js.write_text(json.dumps(d3.json_ready(report),ensure_ascii=False,indent=2,allow_nan=False),
                  encoding="utf-8")
    print(f"[DONE] JSON={js}\n       PNG={figure}\n       New model weights: none",flush=True)


if __name__=="__main__":
    main()
