#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2D.3 | Cross-task collaborative process/polymer representation.

Matched group-held-out experiments on BCPs, SelfAssembly and SpinDB:
  D3_SP          Stage2D.2 Shared-Private, equal losses
  D3_BALANCED    Shared-Private, training-loss normalization
  D3_COOPERATE   Shared-Private, positive shared-gradient cooperation
  D3_MOE         Task-conditioned Mixture-of-Experts plus private residual

Additional leave-one-source-task-out (LOTO) transfer audit for D3_MOE:
for each target: train target alone, target+source1, target+source2, all three.
All arms use identical raw rows, train-only normalization and held-out groups.
No test labels are ever used for training, early stopping or expert selection.

Dependencies: Put this file beside 2_d_2_shared_private.py, 2_d_1_mesoscale_encoder.py
and their Stage1/Stage2 companion scripts. Uses the same provisional adapters as D2.2.
Outputs: one JSON, one 3x3 PNG, and reload-verified Stage2 encoder checkpoints.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def load_d2():
    path = HERE / "2_d_2_shared_private.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing sibling script: {path}")
    spec = importlib.util.spec_from_file_location("stage2d3_d2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


d2 = load_d2()
d1 = d2.d1
NAMES = tuple(d1.NAMES)
ARMS = ("D3_SP", "D3_BALANCED", "D3_COOPERATE", "D3_MOE")


def cli():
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
    p.add_argument("--output", type=Path, default=HERE / "stage2d_3_outputs")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=70)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--private-scale", type=float, default=.12)
    p.add_argument("--experts", type=int, default=3)
    p.add_argument("--cooperation", type=float, default=.25,
                   help="Positive-gradient consensus bonus, 0 disables cooperation")
    p.add_argument("--loto-epochs", type=int, default=30)
    p.add_argument("--loto-patience", type=int, default=8)
    p.add_argument("--skip-loto", action="store_true",
                   help="Skip 12 auxiliary transfer runs (fast architecture audit)")
    p.add_argument("--quick", action="store_true", help="2 epochs, smoke test only")
    return p.parse_args()


class CollaborativeMoE(nn.Module):
    """Shared experts with task-specific gates and task-private residuals.

    Note: expert numbers are latent functions, *not* assigned physical meanings.
    All tasks share polymer projector and expert weights, but have distinct
    process adapters, gates and prediction heads.
    """

    def __init__(self, process_dims, polymer_dim, outputs, private_scale=.12, experts=3):
        super().__init__()
        self.process_dims = dict(process_dims)
        self.polymer_dim = int(polymer_dim)
        self.outputs = dict(outputs)
        self.private_scale = float(private_scale)
        self.experts_count = int(experts)
        self.fusion = True
        self.process = nn.ModuleDict({name: nn.Sequential(
            nn.Linear(dim,128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128,128), nn.GELU()) for name,dim in process_dims.items()})
        self.polymer = nn.Sequential(nn.Linear(polymer_dim,128), nn.LayerNorm(128),nn.GELU(),
                                    nn.Linear(128,128),nn.GELU())
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(256,192), nn.GELU(), nn.Dropout(.15),
            nn.Linear(192,128), nn.LayerNorm(128)) for _ in range(experts)])
        self.gates = nn.ModuleDict({name: nn.Sequential(nn.Linear(256,64),nn.GELU(),
                                                       nn.Linear(64,experts)) for name in process_dims})
        self.private = nn.ModuleDict({name: nn.Sequential(nn.Linear(256,96),nn.GELU(),
                                                         nn.Linear(96,128),nn.LayerNorm(128))
                                      for name in process_dims})
        init = float(np.log(private_scale/(1-private_scale)))
        self.private_gate = nn.ParameterDict({name: nn.Parameter(torch.tensor(init)) for name in process_dims})
        self.heads = nn.ModuleDict({name: nn.Sequential(nn.GELU(),nn.Dropout(.1),nn.Linear(128,dim))
                                    for name,dim in outputs.items()})

    def _components(self, task, process_features, polymer_features):
        p = self.process[task](process_features)
        z = self.polymer(polymer_features)
        x = torch.cat([p,z],dim=1)
        weights = torch.softmax(self.gates[task](x),dim=-1)
        experts = torch.stack([ex(x) for ex in self.experts],dim=1)
        common = torch.sum(experts*weights.unsqueeze(-1),dim=1)+p
        return common,x,weights

    def encode_shared(self, task, process_features, polymer_features):
        return self._components(task,process_features,polymer_features)[0]

    def encode(self, task, process_features, polymer_features):
        common,x,_ = self._components(task,process_features,polymer_features)
        return common+torch.sigmoid(self.private_gate[task])*self.private[task](x)

    def gate_weights(self, task, process_features, polymer_features):
        return self._components(task,process_features,polymer_features)[2]

    def forward(self, task, process_features, polymer_features):
        return self.heads[task](self.encode(task,process_features,polymer_features))

    def config(self):
        return {"process_dims":self.process_dims,"polymer_dim":self.polymer_dim,
                "outputs":self.outputs,"private_scale":self.private_scale,
                "experts":self.experts_count,"representation_dim":128}


def model_for(arm, tasks, args):
    pdims={n:int(tasks[n]["process"].shape[1]) for n in NAMES}
    outs={n:int(tasks[n]["outputs"]) for n in NAMES}
    poly_dim=int(tasks[NAMES[0]]["polymer"].shape[1])
    if arm=="D3_MOE":
        return CollaborativeMoE(pdims,poly_dim,outs,args.private_scale,args.experts)
    return d2.SharedPrivateEncoder(pdims,poly_dim,outs,args.private_scale)


def initial_scales(model, names, tasks, device, batch_size, weights):
    """Train-only fixed loss magnitudes, never estimated from val/test."""
    model.eval()
    scales={}
    with torch.no_grad():
        for n in names:
            ids=tasks[n]["split"]["train"][:batch_size]
            val=d1.batch_loss(model,n,tasks[n],ids,device,weights[n]).item()
            scales[n]=max(val,1e-4)
    mean=float(np.mean(list(scales.values())))
    # Clamp: prevent initially low regression losses from dominating excessively.
    relative={n:float(np.clip(mean/scales[n],.25,4.0)) for n in names}
    norm=float(np.mean(list(relative.values())))
    return {n:v/norm for n,v in relative.items()},scales


def cosine_pairs(task_grads, indices, names):
    """Only shared parameters have aligned dimensions across tasks."""
    vectors=[]
    for gs in task_grads:
        chunks=[]
        for i in indices:
            if gs[i] is not None:
                chunks.append(gs[i].reshape(-1))
        vectors.append(torch.cat(chunks))
    cos={}
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            a,b=vectors[i],vectors[j]
            den=torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b)
            cos[f"{names[i]}__{names[j]}"]=float((torch.dot(a,b)/(den+1e-12)).item())
    return cos


def combine_cooperative(grads, named_params, shared, strength):
    """Add a bounded positive-consensus term to shared gradient average.

    This is a testable heuristic, not an implementation of PCGrad or CAGrad.
    Only positive cosine pairs add consensus; all task gradients retain their
    ordinary mean contribution. Nonshared parameters use ordinary averaging.
    """
    n=len(grads)
    result=[]
    shared_set=set(shared)
    vectors=[]
    if n>1:
        for task in grads:
            vectors.append(torch.cat([task[i].reshape(-1) for i in shared]))
    pair_contributions=[]
    if n>1 and strength>0:
        for i in range(n):
            for j in range(i+1,n):
                a,b=vectors[i],vectors[j]
                denom=torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b)
                sim=float((torch.dot(a,b)/(denom+1e-12)).item())
                if sim>0:
                    pair_contributions.append((i,j,min(sim,.5)))
    for k,_ in enumerate(named_params):
        valid=[g[k] for g in grads if g[k] is not None]
        if not valid:
            result.append(None)
            continue
        out=torch.stack(valid).sum(0)/n
        if k in shared_set and pair_contributions:
            bonus=sum(w*.5*(grads[i][k]+grads[j][k]) for i,j,w in pair_contributions)
            total_weight=sum(w for _,_,w in pair_contributions)
            out=out+strength*bonus/max(total_weight,1e-12)
        result.append(out)
    return result


@torch.no_grad()
def task_validation(model,names,tasks,device,weights,scales):
    model.eval()
    vals={}
    for n in names:
        t=tasks[n]
        parts=[]
        ix=t["split"]["val"]
        for chunk in np.array_split(ix,max(1,(len(ix)+255)//256)):
            loss=d1.batch_loss(model,n,t,chunk,device,weights[n]).item()
            parts.append((len(chunk),loss))
        vals[n]=float(sum(sz*v for sz,v in parts)/max(1,sum(sz for sz,_ in parts)))
    norm={n:float(vals[n]/scales[n]) for n in names}
    return vals,norm


def train(arm, subset, tasks, args, device, seed, *, loto=False, target=None):
    """Train every arm from scratch with identical initialization seed.

    For LOTO, target-specific val selects the epoch so other tasks cannot
    change target model selection. Held-out target test remains untouched.
    """
    names=tuple(subset)
    d1.seed_everything(seed)
    model=model_for(arm,tasks,args).to(device)
    params=list(model.parameters())
    named=list(model.named_parameters())
    shared=[i for i,(n,_) in enumerate(named)
            if n.startswith("polymer.") or n.startswith("shared_fusion.") or n.startswith("experts.")]
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=.02)
    class_weights={n:d1.class_weight(tasks[n],device) for n in names}
    objective_weights,scales=initial_scales(model,names,tasks,device,args.batch_size,class_weights)
    # Do not optimize validation weights or use them as feature scalers.
    best=float("inf"); best_ep=0; stale=0; best_state=None
    epochs=(2 if args.quick else args.loto_epochs if loto else args.epochs)
    patience=(args.loto_patience if loto else args.patience)
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        permutations={n:np.random.permutation(tasks[n]["split"]["train"]) for n in names}
        steps=max((len(ix)+args.batch_size-1)//args.batch_size for ix in permutations.values())
        train_losses=[]; gradients=[]
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            losses=[]
            for n in names:
                ids=d2.batch_ids(permutations,n,step,args.batch_size)
                loss=d1.batch_loss(model,n,tasks[n],ids,device,class_weights[n])
                multiplier=objective_weights[n] if arm in ("D3_BALANCED","D3_COOPERATE","D3_MOE") else 1.
                losses.append(loss*multiplier)
            total=torch.stack(losses).mean()
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite {arm}/{names} epoch {epoch}")
            if arm=="D3_COOPERATE" and len(names)>1:
                per_task=[torch.autograd.grad(loss,params,retain_graph=i<len(losses)-1,
                                              allow_unused=True)
                          for i,loss in enumerate(losses)]
                if step%5==0:
                    gradients.append(cosine_pairs(per_task,shared,names))
                merged=combine_cooperative(per_task,named,shared,args.cooperation)
                for p,g in zip(params,merged): p.grad=g
            else:
                total.backward()
            nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            train_losses.append(float(total.item()))
        val_raw,val_norm=task_validation(model,names,tasks,device,class_weights,scales)
        # Fixed, comparable selection across tasks; target-only when LOTO.
        val_objective=(val_norm[target] if loto else float(np.mean(list(val_norm.values()))))
        e={"epoch":epoch,"train_loss":float(np.mean(train_losses)),
           "val_objective":float(val_objective),"val_raw":val_raw,"val_normalized":val_norm}
        if gradients:
            e["gradient_cosine"]={k:float(np.mean([c[k] for c in gradients])) for k in gradients[0]}
        history.append(e)
        if val_objective<best-1e-5:
            best=val_objective;best_ep=epoch;stale=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: stale+=1
        if (epoch==1 or epoch%10==0 or epoch==epochs) and not loto:
            print(f"[{arm}] epoch={epoch:03d} val={val_objective:.4f} "
                  f"best={best:.4f}@{best_ep}",flush=True)
        if stale>=patience:break
    model.load_state_dict(best_state,strict=True)
    return model,history,best_ep,objective_weights


@torch.no_grad()
def expert_usage(model,tasks,device):
    if not isinstance(model,CollaborativeMoE):return {}
    model.eval();out={}
    for name in NAMES:
        ix=tasks[name]["split"]["test"]
        pieces=[]
        for part in np.array_split(ix,max(1,(len(ix)+255)//256)):
            weights=model.gate_weights(name,tasks[name]["process"][part].to(device),
                                        tasks[name]["polymer"][part].to(device))
            pieces.append(weights.cpu().numpy())
        z=np.concatenate(pieces)
        out[name]={"mean_gate":np.mean(z,axis=0).tolist(),
                   "gate_entropy":float(-np.mean(np.sum(z*np.log(np.clip(z,1e-8,None)),axis=1)))}
    return out


def save_checkpoint(path,arm,model,tasks,args,stage1_sha,best_epoch):
    config=model.config()
    blob={"stage":"2D.3","arm":arm,"model_config":config,
          "model_class":"CollaborativeMoE" if arm=="D3_MOE" else "SharedPrivateEncoder",
          "state_dict":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
          "seed":args.seed,"best_epoch":best_epoch,"representation_dim":128,
          "stage1_checkpoint_path":str(args.stage1_checkpoint),
          "stage1_checkpoint_sha256":stage1_sha,
          "preprocessing":{n:{"process":tasks[n]["process_state"],
                              "polymer_embedding":tasks[n]["embedding_state"],
                              "target_center":tasks[n]["y_center"],
                              "target_scale":tasks[n]["y_scale"],"classes":tasks[n]["classes"]}
                           for n in NAMES},
          "inference_note":"Use encode_shared(task,process,polymer) for 128D common branch; "
                           "task label still selects a process adapter/gate. "
                           "An unseen target such as PEDOT requires a new adapter and validation. "
                           "Never call task-conditioned encode() task-independent."}
    torch.save(blob,path)
    try:check=torch.load(path,map_location="cpu",weights_only=True)
    except TypeError:check=torch.load(path,map_location="cpu")
    if arm=="D3_MOE":
        ctor={k:check["model_config"][k] for k in ("process_dims","polymer_dim","outputs","private_scale","experts")}
        restored=CollaborativeMoE(**ctor).eval()
    else:
        ctor={k:check["model_config"][k] for k in ("process_dims","polymer_dim","outputs","private_scale")}
        restored=d2.SharedPrivateEncoder(**ctor).eval()
    restored.load_state_dict(check["state_dict"],strict=True)
    original_device=next(model.parameters()).device
    model.cpu().eval()
    n=NAMES[0];ix=tasks[n]["split"]["val"][:4]
    p,z=tasks[n]["process"][ix],tasks[n]["polymer"][ix]
    with torch.no_grad():
        common_diff=float(torch.max(torch.abs(model.encode_shared(n,p,z)-restored.encode_shared(n,p,z))))
        private_diff=float(torch.max(torch.abs(model.encode(n,p,z)-restored.encode(n,p,z))))
    model.to(original_device)
    if max(common_diff,private_diff)>1e-6:
        raise RuntimeError(f"Reload embedding mismatch: {common_diff},{private_diff}")
    return {"file":path.name,"best_epoch":best_epoch,"reload_max_abs_diff":max(common_diff,private_diff)}


def run_loto(tasks,args,device):
    """Full balanced factorial: target-only, target+each source, all three."""
    results={};histories={}
    for target in NAMES:
        sources=[s for s in NAMES if s!=target]
        combinations={"target_only":(target,),
                      f"plus_{sources[0]}":(target,sources[0]),
                      f"plus_{sources[1]}":(target,sources[1]),
                      "all_three":NAMES}
        results[target]={};histories[target]={}
        for key,names in combinations.items():
            print(f"[LOTO] target={target} sources={list(names)}",flush=True)
            # Matched architecture, fixed seed, same target groups/samples.
            model,hist,best,weights=train("D3_MOE",names,tasks,args,device,
                                          args.seed+900,loto=True,target=target)
            pred,emb=d1.predict_and_embed(model,target,tasks[target],tasks[target]["split"]["test"],device)
            item=tasks[target]
            score=d1.c2.metrics(item["y"][item["split"]["test"]],pred,item["type"],
                                 item["outputs"] if item["type"]=="classification" else None)
            results[target][key]={"training_tasks":list(names),"test":score,
                                  "best_epoch":best,"n_target_test":len(item["split"]["test"]),
                                  "train_weights":weights}
            histories[target][key]=hist
            metric="macro_f1" if target=="BCPs" else "r2"
            print(f"[LOTO] {target}/{key}: {metric}={score[metric]:+.4f}",flush=True)
            del model
        metric="macro_f1" if target=="BCPs" else "r2"
        base=results[target]["target_only"]["test"][metric]
        for entry in results[target].values():
            entry["delta_vs_target_only"]=float(entry["test"][metric]-base)
    return results,histories


def plot_report(results,histories,loto,path):
    fig,axs=plt.subplots(3,3,figsize=(19,14),constrained_layout=True)
    fig.suptitle("Stage 2D.3 | Collaborative representation and transfer test",fontsize=19)
    cols=("#849fba","#dba257","#9578ac","#429e96")
    for ri,n in enumerate(NAMES):
        key="macro_f1" if n=="BCPs" else "r2"
        ax=axs[ri,0]
        scores=[results[a][n]["scores"]["test"][key] for a in ARMS]
        ax.bar(np.arange(len(ARMS)),scores,color=cols)
        ax.set_xticks(np.arange(len(ARMS)),["SP","Balanced","Cooperate","MoE"],rotation=14)
        ax.axhline(0,color="gray",lw=.8)
        if n=="BCPs":ax.set_ylim(0,1)
        ax.set_title(f"{'ADG'[ri]} | {n} held-out {key}")
        ax=axs[ri,1]
        for a,col in zip(ARMS,cols):
            h=histories[a]
            ax.plot([v["epoch"] for v in h],[v["val_normalized"][n] for v in h],
                    label=a.replace("D3_",""),lw=1.5,color=col)
        ax.set_title(f"{'BEH'[ri]} | {n} validation / initial train loss")
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=7)
        ax=axs[ri,2]
        if loto:
            vals=loto[n]
            keys=list(vals)
            ds=[vals[k]["delta_vs_target_only"] for k in keys]
            ax.bar(np.arange(len(keys)),ds,color=["#a0a0a0","#e0a35d","#429e96","#907ab0"])
            ax.set_xticks(np.arange(len(keys)),["Only","+Source1","+Source2","All"],rotation=12)
            ax.axhline(0,color="gray",lw=.8)
            ax.set_title(f"{'CFI'[ri]} | LOTO gain over target-only ({key})")
            ax.text(.02,.97,f"Source1={next(s for s in NAMES if s!=n)}\nSource2={list(s for s in NAMES if s!=n)[1]}",
                    ha="left",va="top",transform=ax.transAxes,fontsize=8)
        else:
            drops=[results[a][n]["embedding_intervention_drop"] for a in ARMS]
            ax.bar(np.arange(4),drops,color=cols)
            ax.set_xticks(np.arange(4),["SP","Balanced","Cooperate","MoE"],rotation=14)
            ax.axhline(0,color="gray",lw=.8)
            ax.set_title(f"{'CFI'[ri]} | Polymer input replacement Δ {key}")
    for ax in axs.flat:ax.grid(axis="y",alpha=.14)
    fig.savefig(path,dpi=165,bbox_inches="tight")
    plt.close(fig)


def json_ready(obj):
    if isinstance(obj,dict):return {str(k):json_ready(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [json_ready(v) for v in obj]
    if isinstance(obj,np.ndarray):return json_ready(obj.tolist())
    if isinstance(obj,np.integer):return int(obj)
    if isinstance(obj,np.floating):return float(obj)
    if isinstance(obj,Path):return str(obj)
    if isinstance(obj,torch.Tensor):return json_ready(obj.detach().cpu().numpy())
    return obj


def main():
    args=cli()
    if not args.allow_provisional_psmiles:
        raise SystemExit("Use --allow-provisional-psmiles to acknowledge provisional chemical assignments")
    if any(v<1 for v in (args.epochs,args.patience,args.batch_size,args.experts,args.threads,
                         args.loto_epochs,args.loto_patience)):
        raise ValueError("Epochs, patience, batch size, experts and threads must be >=1")
    if not 0<args.private_scale<1 or args.cooperation<0:
        raise ValueError("private-scale must be (0,1); cooperation >=0")
    d1.seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available()
                        else "cpu" if args.device=="auto" else args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    args._device=device
    output=args.output.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    t0=time.time()
    frames,paths=d1.c2.prepare_data(args)
    stage1,vocab,config=d1.c2.stage1_model(args.stage1_checkpoint,device)
    bcp_map,structure_meta,name_map,tokens,units,issues=d1.c2.structure_catalog(frames,vocab,config)
    cached=d1.c2.encode_catalog(stage1,tokens,device)
    del stage1
    tasks=d1.prepare_tasks(args,frames,bcp_map,name_map,cached)
    sha=d1.c2.file_sha(args.stage1_checkpoint)
    results={};histories={};checkpoints={};weights_used={};usages={}
    for arm in ARMS:
        print(f"[START] {arm}",flush=True)
        model,hist,best,weights=train(arm,NAMES,tasks,args,device,args.seed+330)
        results[arm]=d1.evaluate_model(model,tasks,device,NAMES)
        histories[arm]=hist;weights_used[arm]=weights
        path=output/f"2_d_3_{arm}_multitask_encoder.pt"
        checkpoints[arm]=save_checkpoint(path,arm,model,tasks,args,sha,best)
        usages[arm]=expert_usage(model,tasks,device)
        for n in NAMES:
            metric="macro_f1" if n=="BCPs" else "r2"
            score=results[arm][n]["scores"]["test"][metric]
            print(f"[RESULT] {arm:<14s} {n:<13s} {metric}={score:+.4f}",flush=True)
        del model
    loto,hist_loto=({}, {}) if args.skip_loto else run_loto(tasks,args,device)
    result_file=output/"2_d_3_cross_task_collaboration.json"
    fig_file=output/"2_d_3_cross_task_collaboration.png"
    report={"stage":"2D.3","created_utc":datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds":round(time.time()-t0,1),
            "run":{"seed":args.seed,"quick":args.quick,"epochs":args.epochs,
                   "loto_epochs":args.loto_epochs,"patience":args.patience,
                   "batch_size":args.batch_size,"lr":args.lr,"device":str(device),
                   "experts":args.experts,"cooperation":args.cooperation,
                   "skip_loto":args.skip_loto},
            "stage1":{"checkpoint":str(args.stage1_checkpoint),"sha256":sha,"frozen":True},
            "data_sources":{n:{"path":str(path),"sha256":d1.c2.file_sha(path)} for n,path in paths.items()},
            "adapter":{"tokenizable_repeat_units":len(units),"tokenization_issues":issues,
                       "chemistry_mapping_provisional":True},
            "tasks":{n:{"rows":len(t["y"]),"group_policy":t["group_policy"],
                        "group_warnings":t["group_warnings"],"classes":t["classes"],
                        "structural_coverage":t["coverage"],
                        "partitions":{s:{"rows":len(ix),"unique_groups":len(set(t["groups"][ix]))}
                                      for s,ix in t["split"].items()}}
                      for n,t in tasks.items()},
            "models":results,"training_histories":histories,"loss_weights":weights_used,
            "moe_gate_usage":usages.get("D3_MOE",{}),
            "leave_one_source_task_out":loto,"loto_training_histories":hist_loto,
            "checkpoints":checkpoints,
            "protocol":{"baseline":"Shared-private equal loss; same seeds and target partitions",
                        "balanced":"Fixed inverse initial train-only loss scales (clamped); same data",
                        "cooperation":"Heuristic positive-gradient shared-parameter bonus, not PCGrad",
                        "moe":"Trainable shared experts with task-conditioned gates and private branches",
                        "model_selection":"Full multitask validation mean normalized task loss; "
                                          "LOTO uses target validation loss only",
                        "leakage_control":"All process/polymer scalers fitted on train only; group-disjoint test",
                        "transfer_evidence":"Positive LOTO delta relative to same-architecture target-only, "
                                            "not simply joint-vs-baseline performance",
                        "limits":"One group split/seed, provisional polymer mappings; repeat across seeds "
                                 "and inspect task/domain overlap before claiming causality",
                        "pedot_caution":"No PEDOT process adapter exists in this checkpoint; "
                                        "transfer to PEDOT requires new input adapter."}}
    plot_report(results,histories,loto,fig_file)
    result_file.write_text(json.dumps(json_ready(report),indent=2,ensure_ascii=False,allow_nan=False),
                           encoding="utf-8")
    print(f"[DONE] seconds={time.time()-t0:.1f}\n[JSON] {result_file}\n[PNG] {fig_file}",flush=True)
    for a,c in checkpoints.items():print(f"[PT] {a}: {output/c['file']}",flush=True)


if __name__=="__main__":
    main()
