#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2D.4 | Selective cross-task collaboration and transfer reliability.

Main matched strategies (each target evaluated on group-disjoint held-out test):
  D4_0_ALL          Joint MoE, globally selected epoch (D3.3-style control)
  D4_1_PAIRWISE     Select best of two target+source MoEs using TARGET validation
  D4_2_ADAPTIVE     Joint MoE with dynamic train-only task weights, independent
                    TARGET validation checkpoint for each target
  D4_3_SELECTIVE    Validation-select from target-only, pairwise, D4_0, D4_2.

Each seed independently constructs group-disjoint dataset partitions. All
selection is based solely on target validation data; test data is never used
for selection. D4_3 is a selection POLICY over trained MoEs, not a separately
trained neural network. This is intentionally labeled to avoid overstating it.

Place next to 2_d_3_cross_task_collaboration.py and all of its dependencies.
Outputs: one JSON, one 3x3 PNG, and reload-checked .pt for first seed's
validation-selected models (3 tasks x 4 strategies).

WARNING: Stage2 named-polymer/BigSMILES mappings are provisional. The reported
experts are latent (do not imply an independently validated physical meaning).
"""
from __future__ import annotations

import argparse
from collections import Counter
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
from torch import nn

HERE = Path(__file__).resolve().parent


def load_stage3():
    path = HERE / "2_d_3_cross_task_collaboration.py"
    if not path.exists():
        raise FileNotFoundError(f"Place script beside {path.name}: {path}")
    spec = importlib.util.spec_from_file_location("stage2d4_d3", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


d3 = load_stage3()
d1 = d3.d1
NAMES = tuple(d3.NAMES)
STRATEGIES = ("D4_0_ALL", "D4_1_PAIRWISE", "D4_2_ADAPTIVE", "D4_3_SELECTIVE")
COLORS = ("#8ca1b9", "#e0a15e", "#4c9d98", "#967db0")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=HERE.parent)
    p.add_argument("--bcp", type=Path)
    p.add_argument("--self-assembly", type=Path)
    p.add_argument("--spindb", type=Path)
    p.add_argument("--bcp-sheet", default="diblock")
    p.add_argument("--bcp-header", type=int, default=1)
    p.add_argument("--min-class", type=int, default=50)
    p.add_argument("--stage1-checkpoint", type=Path, required=True)
    p.add_argument("--allow-provisional-psmiles", action="store_true")
    p.add_argument("--output", type=Path, default=HERE / "stage2d_4_outputs")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seeds", nargs="+", type=int, default=[42,43,44,45,46])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--loto-epochs", type=int, default=30,
                   help="Max epochs for target-only / pairwise candidate training")
    p.add_argument("--loto-patience", type=int, default=8,
                   help="Target validation patience for target-only / pairwise models")
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--experts", type=int, default=3)
    p.add_argument("--private-scale", type=float, default=.12)
    p.add_argument("--adaptive-temperature", type=float, default=2.0,
                   help="Temperature for epoch-wise train-only loss-rate weighting")
    p.add_argument("--save-first-seed-only", action="store_true", default=True)
    p.add_argument("--quick", action="store_true", help="First seed and 2 epochs per model")
    return p.parse_args()


def metric_name(target):
    return "macro_f1" if target == "BCPs" else "r2"


@torch.no_grad()
def predict_split(model, target, tasks, device, part):
    item=tasks[target]
    ix=item["split"][part]
    pred,_=d1.predict_and_embed(model,target,item,ix,device)
    metrics=d1.c2.metrics(item["y"][ix],pred,item["type"],
                           item["outputs"] if item["type"]=="classification" else None)
    return metrics


def evaluate_candidate(model, target, tasks, device):
    return {part:predict_split(model,target,tasks,device,part) for part in ("val","test")}


def choose_by_validation(records, target):
    """Maximize target val R² or Macro-F1; never read test metrics here."""
    metric=metric_name(target)
    ranking=sorted(records.items(),key=lambda kv:float(kv[1]["metrics"]["val"][metric]),
                   reverse=True)
    return ranking[0][0], [{"candidate":name,"val_score":float(obj["metrics"]["val"][metric])}
                            for name,obj in ranking]


def adaptive_weights(history, names, temperature):
    """Dynamic Weight Average (DWA) from TRAIN epochs only.

    Compare loss decrease ratios at epochs t-1/t-2. Slower-improving tasks get
    more weight. Bounded weights avoid task starvation/explosion.
    """
    if len(history)<2:
        return {n:1.0 for n in names}
    recent,previous=history[-1]["train_raw"],history[-2]["train_raw"]
    ratios=np.array([recent[n]/max(previous[n],1e-8) for n in names],dtype=float)
    ratios=np.clip(ratios,.2,5.)
    logits=(ratios-np.max(ratios))/temperature
    probs=np.exp(logits);probs=probs/probs.sum()
    raw=np.clip(len(names)*probs,.3,3.)
    raw=raw/raw.mean()
    return {n:float(w) for n,w in zip(names,raw)}


def train_dynamic(tasks,args,device,seed):
    """One jointly trained MoE with per-task best checkpoints.

    This avoids stitching independently selected task heads onto inconsistent
    shared encoders. A separate *complete* model state is retained per target.
    """
    names=NAMES
    d1.seed_everything(seed)
    model=d3.model_for("D3_MOE",tasks,args).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.02)
    class_weights={n:d1.class_weight(tasks[n],device) for n in names}
    fixed,initial_losses=d3.initial_scales(model,names,tasks,device,args.batch_size,class_weights)
    history=[]
    best={n:float("inf") for n in names}
    best_epoch={n:0 for n in names}
    states={n:None for n in names}
    stale={n:0 for n in names}
    n_epochs=2 if args.quick else args.epochs
    for epoch in range(1,n_epochs+1):
        task_weights=adaptive_weights(history,names,args.adaptive_temperature)
        model.train()
        perms={n:np.random.permutation(tasks[n]["split"]["train"]) for n in names}
        steps=max((len(ix)+args.batch_size-1)//args.batch_size for ix in perms.values())
        raw_losses={n:[] for n in names}
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            losses=[]
            for n in names:
                ix=d3.d2.batch_ids(perms,n,step,args.batch_size)
                raw=d1.batch_loss(model,n,tasks[n],ix,device,class_weights[n])
                raw_losses[n].append(float(raw.detach().item()))
                losses.append(raw*fixed[n]*task_weights[n])
            total=torch.stack(losses).mean()
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite adaptive training loss at epoch {epoch}")
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        val_raw,val_norm=d3.task_validation(model,names,tasks,device,class_weights,initial_losses)
        h={"epoch":epoch,"train_raw":{n:float(np.mean(raw_losses[n])) for n in names},
           "val_raw":val_raw,"val_normalized":val_norm,"dynamic_weights":task_weights}
        history.append(h)
        for n in names:
            if val_norm[n]<best[n]-1e-5:
                best[n]=val_norm[n];best_epoch[n]=epoch;stale[n]=0
                states[n]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                stale[n]+=1
        if epoch==1 or epoch%10==0 or epoch==n_epochs:
            print(f"[D4_ADAPTIVE] epoch={epoch:03d} "
                  +" ".join(f"{n}={val_norm[n]:.3f}@{best_epoch[n]}" for n in names),flush=True)
        if all(stale[n]>=args.patience for n in names):
            break
    models={}
    for n in names:
        restored=d3.model_for("D3_MOE",tasks,args).to(device)
        restored.load_state_dict(states[n],strict=True)
        models[n]=restored
    return models,history,best_epoch


def save_model(path, model, tasks, args, stage1_sha, seed, target, strategy, trained_on, epoch):
    """Save executable full MoE with complete preprocessing and verify reload."""
    blob={"stage":"2D.4","strategy":strategy,"seed":int(seed),
          "target":target,"trained_on":list(trained_on),"best_epoch":int(epoch),
          "model_class":"CollaborativeMoE","model_config":model.config(),
          "model_state":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
          "stage1_checkpoint_path":str(args.stage1_checkpoint),
          "stage1_checkpoint_sha256":stage1_sha,
          "representation_dim":128,
          "preprocessing":{n:{"process":tasks[n]["process_state"],
                              "polymer_embedding":tasks[n]["embedding_state"],
                              "target_center":tasks[n]["y_center"],
                              "target_scale":tasks[n]["y_scale"],"classes":tasks[n]["classes"]}
                           for n in NAMES},
          "inference":"Import CollaborativeMoE from 2_d_3_cross_task_collaboration.py; "
                      "encode_shared(task, process, polymer) produces common 128D; "
                      "task process adapter/gate required; do NOT infer PEDOT adapter exists."}
    torch.save(blob,path)
    try:check=torch.load(path,map_location="cpu",weights_only=True)
    except TypeError:check=torch.load(path,map_location="cpu")
    restored=d3.CollaborativeMoE(**{k:check["model_config"][k] for k in
                                   ("process_dims","polymer_dim","outputs","private_scale","experts")})
    restored.load_state_dict(check["model_state"],strict=True)
    restored.eval()
    orig_dev=next(model.parameters()).device
    model.cpu().eval()
    ix=tasks[target]["split"]["val"][:4]
    p,z=tasks[target]["process"][ix],tasks[target]["polymer"][ix]
    with torch.no_grad():
        diff=max(float((a-b).abs().max()) for a,b in (
            (model.encode_shared(target,p,z),restored.encode_shared(target,p,z)),
            (model.encode(target,p,z),restored.encode(target,p,z))))
    model.to(orig_dev)
    if diff>1e-6:
        raise RuntimeError(f"Reloaded representation mismatch: {diff}")
    return {"file":path.name,"reload_max_abs_diff":diff,"epoch":int(epoch)}


def run_one_seed(seed,tasks,args,device,stage1_sha,output,save_weights=False):
    print(f"\n[SEED {seed}] Matching group-held-out partitions",flush=True)
    histories={}
    # Control: one globally selected all-task MoE.
    all_model,all_h,all_epoch,_=d3.train("D3_MOE",NAMES,tasks,args,device,seed+330)
    histories["D4_0_ALL"]=all_h
    # One adaptive joint training trajectory; a coherent complete checkpoint
    # (including shared experts) is captured per target at its own val optimum.
    adaptive_models,adaptive_h,adaptive_epoch=train_dynamic(tasks,args,device,seed+330)
    histories["D4_2_ADAPTIVE"]=adaptive_h
    details={};saved={}
    for target in NAMES:
        other=[n for n in NAMES if n!=target]
        pool={}
        pool["all"]={"model":all_model,"trained_on":NAMES,"epoch":all_epoch,
                     "metrics":evaluate_candidate(all_model,target,tasks,device)}
        pool["adaptive"]={"model":adaptive_models[target],"trained_on":NAMES,
                          "epoch":adaptive_epoch[target],
                          "metrics":evaluate_candidate(adaptive_models[target],target,tasks,device)}
        for source_set in ((target,), (target,other[0]), (target,other[1])):
            label="only" if len(source_set)==1 else f"plus_{source_set[-1]}"
            # Each candidate target validation chooses a complete checkpoint.
            model,hist,epoch,_=d3.train("D3_MOE",source_set,tasks,args,device,
                                        seed+330,loto=True,target=target)
            pool[label]={"model":model,"trained_on":source_set,"epoch":epoch,
                         "metrics":evaluate_candidate(model,target,tasks,device)}
            histories[f"{target}/{label}"]=hist
        # Pairwise policy may compare ONLY the two pairwise candidates.
        pair_key,pair_ranking=choose_by_validation(
            {k:v for k,v in pool.items() if k.startswith("plus_")},target)
        # Selective policy can fall back to target-only to prevent forcing a
        # knowingly detrimental auxiliary task (as judged on val only).
        select_key,select_ranking=choose_by_validation(pool,target)
        winner={"D4_0_ALL":"all","D4_1_PAIRWISE":pair_key,
                "D4_2_ADAPTIVE":"adaptive","D4_3_SELECTIVE":select_key}
        metric=metric_name(target)
        base=pool["only"]["metrics"]["test"][metric]
        selected={}
        for strategy,key in winner.items():
            choice=pool[key]
            selected[strategy]={"candidate":key,"trained_on":list(choice["trained_on"]),
                                "best_epoch":choice["epoch"],"val":choice["metrics"]["val"],
                                "test":choice["metrics"]["test"],
                                "test_delta_vs_target_only":float(choice["metrics"]["test"][metric]-base)}
            print(f"[RESULT] seed={seed} {target:<13s} {strategy:<16s} "
                  f"{metric}={choice['metrics']['test'][metric]:+.4f} choice={key}",flush=True)
            if save_weights:
                path=output/f"2_d_4_seed{seed}_{target}_{strategy}_encoder.pt"
                saved[f"{target}/{strategy}"]=save_model(
                    path,choice["model"],tasks,args,stage1_sha,seed,target,strategy,
                    choice["trained_on"],choice["epoch"])
        details[target]={"single_task":{"val":pool["only"]["metrics"]["val"],
                                        "test":pool["only"]["metrics"]["test"],
                                        "best_epoch":pool["only"]["epoch"]},
                         "pairwise_val_ranking":pair_ranking,
                         "selective_val_ranking":select_ranking,
                         "selected":selected,
                         "all_candidates":{k:{"trained_on":list(v["trained_on"]),
                                              "best_epoch":v["epoch"],"val":v["metrics"]["val"],
                                              "test":v["metrics"]["test"]} for k,v in pool.items()}}
        for candidate in pool.values():
            if candidate["model"] not in (all_model,adaptive_models[target]):
                del candidate["model"]
    return {"seed":seed,"tasks":details,"training_histories":histories,
            "checkpoints":saved}


def summarize(repetitions):
    aggregate={}
    for target in NAMES:
        metric=metric_name(target)
        aggregate[target]={}
        for strategy in STRATEGIES:
            xs=np.array([run["tasks"][target]["selected"][strategy]["test"][metric]
                         for run in repetitions],dtype=float)
            gains=np.array([run["tasks"][target]["selected"][strategy]["test_delta_vs_target_only"]
                            for run in repetitions],dtype=float)
            choices=[run["tasks"][target]["selected"][strategy]["candidate"] for run in repetitions]
            aggregate[target][strategy]={"metric":metric,"mean":float(xs.mean()),
                "std":float(xs.std(ddof=1)) if len(xs)>1 else None,
                "seed_scores":xs.tolist(),"mean_delta_vs_target_only":float(gains.mean()),
                "std_delta":float(gains.std(ddof=1)) if len(gains)>1 else None,
                "positive_transfer_fraction":float(np.mean(gains>0)),
                "selection_frequency":dict(Counter(choices))}
        base=np.array([run["tasks"][target]["single_task"]["test"][metric]
                       for run in repetitions],dtype=float)
        aggregate[target]["target_only"]={"metric":metric,"mean":float(base.mean()),
                                           "std":float(base.std(ddof=1)) if len(base)>1 else None,
                                           "seed_scores":base.tolist()}
    return aggregate


def plot_report(aggregate,repetitions,path):
    fig,axs=plt.subplots(3,3,figsize=(19.5,14.5),constrained_layout=True)
    fig.suptitle("Stage 2D.4 | Selective cross-task collaboration (group-held-out)",fontsize=19)
    for r,target in enumerate(NAMES):
        metric=metric_name(target)
        arr=[aggregate[target][k]["mean"] for k in STRATEGIES]
        err=[aggregate[target][k]["std"] or 0 for k in STRATEGIES]
        ax=axs[r,0]
        ax.bar(range(4),arr,yerr=err,capsize=3,color=COLORS)
        ax.set_xticks(range(4),["All","Pairwise","Adaptive","Selective"],rotation=15)
        ax.axhline(0,color="#666",lw=.8)
        if target=="BCPs":ax.set_ylim(0,1)
        ax.set_title(f"{'ADG'[r]} | {target} held-out {metric} (mean ± SD)")
        ax=axs[r,1]
        gains=[aggregate[target][k]["mean_delta_vs_target_only"] for k in STRATEGIES]
        errs=[aggregate[target][k]["std_delta"] or 0 for k in STRATEGIES]
        ax.bar(range(4),gains,yerr=errs,capsize=3,color=COLORS)
        ax.set_xticks(range(4),["All","Pairwise","Adaptive","Selective"],rotation=15)
        ax.axhline(0,color="#666",lw=.8)
        ax.set_title(f"{'BEH'[r]} | Gain vs target-only (paired seeds)")
        ax=axs[r,2]
        vals=[aggregate[target][k]["positive_transfer_fraction"] for k in STRATEGIES]
        ax.bar(range(4),vals,color=COLORS)
        ax.set_xticks(range(4),["All","Pairwise","Adaptive","Selective"],rotation=15)
        ax.set_ylim(0,1.05)
        ax.set_title(f"{'CFI'[r]} | Fraction of seeds with positive gain")
    for ax in axs.flat:ax.grid(axis="y",alpha=.14)
    fig.savefig(path,dpi=165,bbox_inches="tight")
    plt.close(fig)


def main():
    a=parse_args()
    if not a.allow_provisional_psmiles:
        raise SystemExit("Pass --allow-provisional-psmiles to acknowledge unvalidated structural assignments")
    if not 0<a.private_scale<1 or a.adaptive_temperature<=0:
        raise ValueError("private-scale must be (0,1), adaptive-temperature must be positive")
    if min(a.threads,a.batch_size,a.patience,a.epochs,a.experts,
           a.loto_epochs,a.loto_patience)<1 or not a.seeds:
        raise ValueError("threads, batch size, epochs, patience, experts and seeds are required")
    seeds=list(dict.fromkeys(a.seeds))
    if a.quick:
        seeds=seeds[:1]
    torch.set_num_threads(a.threads)
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available()
                        else "cpu" if a.device=="auto" else a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    a._device=device
    out=a.output.expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    t0=time.time()
    # Loading Stage1 is done exactly once; task preprocess/split is redone for
    # every seed to assess variation in *both* heldout groups and training.
    frames,paths=d1.c2.prepare_data(a)
    stage1,vocab,config=d1.c2.stage1_model(a.stage1_checkpoint,device)
    bcp_map,meta,name_map,tokens,units,issues=d1.c2.structure_catalog(frames,vocab,config)
    cached=d1.c2.encode_catalog(stage1,tokens,device)
    del stage1
    sha=d1.c2.file_sha(a.stage1_checkpoint)
    runs=[]
    for i,seed in enumerate(seeds):
        a.seed=seed
        d1.seed_everything(seed)
        tasks=d1.prepare_tasks(a,frames,bcp_map,name_map,cached)
        run=run_one_seed(seed,tasks,a,device,sha,out,save_weights=(i==0))
        run["split_manifest"]={n:{part:{"rows":len(ix),
                                           "n_groups":len(set(tasks[n]["groups"][ix]))}
                                  for part,ix in tasks[n]["split"].items()} for n in NAMES}
        runs.append(run)
    overall=summarize(runs)
    doc={"stage":"2D.4","created_utc":datetime.now(timezone.utc).isoformat(),
         "run":{"seeds":seeds,"quick":a.quick,"device":str(device),
                "epochs":2 if a.quick else a.epochs,"patience":a.patience,
                "loto_epochs":2 if a.quick else a.loto_epochs,
                "loto_patience":a.loto_patience,
                "batch_size":a.batch_size,"experts":a.experts,"lr":a.lr,
                "adaptive_temperature":a.adaptive_temperature,
                "elapsed_seconds":round(time.time()-t0,1)},
         "stage1":{"path":str(a.stage1_checkpoint),"sha256":sha,"frozen":True},
         "sources":{n:{"path":str(path),"sha256":d1.c2.file_sha(path)} for n,path in paths.items()},
         "adapter":{"provisional_structural_mapping":True,"tokenizable_units":len(units),
                    "tokenization_issues":issues},
         "per_seed":runs,"summary":overall,
         "methodology":{"D4_0_ALL":"All-task MoE with global normalized validation selection",
             "D4_1_PAIRWISE":"Each target trains with each possible one-source partner; "
                             "select partner using target validation metric",
             "D4_2_ADAPTIVE":"MoE jointly trained with bounded DWA from train losses; "
                              "store complete task-best checkpoints",
             "D4_3_SELECTIVE":"Validation-selected policy over target-only, pairwise, "
                              "global joint, and adaptive joint complete models; NOT a newly trained network",
             "leakage":"Fixed seed-specific group-heldout test; all selection uses val only",
             "seed_scope":"Seeds change group partitions AND initialization; paired models within seed",
             "limits":"Multiple model choices on small validation groups can overfit selection; "
                      "compare distributions and rerun with more seeds/groups",
             "frozen_transfer_caution":"PEDOT needs a new process adapter, no direct task-independent "
                                       "polymer/process predictions guaranteed"}}
    png=out/"2_d_4_selective_transfer.png"
    js=out/"2_d_4_selective_transfer.json"
    plot_report(overall,runs,png)
    js.write_text(json.dumps(d3.json_ready(doc),ensure_ascii=False,indent=2,allow_nan=False),
                  encoding="utf-8")
    print(f"[DONE] {js}\n[FIGURE] {png}\n[CHECKPOINTS] First seed only",flush=True)


if __name__=="__main__":
    main()
