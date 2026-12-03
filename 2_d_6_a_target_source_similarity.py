#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2D.6-A | Target-aware source-similarity and weight audit (NO TRAINING).

Sources: BCPs, SelfAssembly, SpinDB. Target: process-only PEDOT:PSS.
Evidence: (i) optional chemically reviewed PEDOT/PSS PSMILES -> Stage1
embedding distance, (ii) explicitly mapped process SEMANTICS and a verified
temperature-only numeric-overlap proxy, (iii) source structure coverage/rank.

Never reads PEDOT conductivity or coverage LABELS; never fits encoder weights.
Outputs one 3x3 PNG and one JSON. Weights are HYPOTHESES, not learned from
target predictive performance. For honest downstream CV, rerun per outer fold
using --target-indices containing ONLY target training-row indices.

Dependencies: put next to 2_d_5_transfer_failure_audit.py, previous Stage2
scripts, and 1_3_transformer_pretraining.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist

HERE=Path(__file__).resolve().parent


def load_previous():
    path=HERE/"2_d_5_transfer_failure_audit.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing companion script: {path}")
    spec=importlib.util.spec_from_file_location("stage2d6a_d5",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


d5=load_previous(); d1=d5.d1; c2=d1.c2
NAMES=("BCPs","SelfAssembly","SpinDB")
CATEGORIES=("composition","solvent","temperature","processing_rate",
            "time","surface","electric_field","environment","molecular_weight")
DEFAULT_CATEGORY_WEIGHTS={"composition":.18,"solvent":.20,"temperature":.22,
                          "processing_rate":.20,"time":.04,"surface":.04,
                          "electric_field":.04,"environment":.04,"molecular_weight":.04}

# Explicit semantically grounded interpretation of currently available columns.
# Values 1=close process meaning, 0.5=related but NOT directly numerically
# commensurate. They are design assumptions, not measurements.
PROCESS_TAGS={
 "BCPs":{"composition":1.,"temperature":.65,"molecular_weight":1.},
 "SelfAssembly":{"solvent":1.,"temperature":1.,"time":1.,"surface":1.,
                 "molecular_weight":1.,"composition":.5},
 "SpinDB":{"composition":1.,"solvent":1.,"temperature":1.,
           "processing_rate":.5,"electric_field":1.,"environment":1.},
 "PEDOT":{"composition":1.,"solvent":1.,"temperature":1.,"processing_rate":1.}}


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",type=Path,required=True,help="PEDOT_PSS_dataset.csv")
    p.add_argument("--target-indices",type=Path,default=None,
                   help="Optional text/CSV of zero-based PEDOT row indices (outer TRAIN only)")
    p.add_argument("--data-dir",type=Path,default=HERE.parent)
    p.add_argument("--bcp",type=Path)
    p.add_argument("--self-assembly",type=Path)
    p.add_argument("--spindb",type=Path)
    p.add_argument("--bcp-sheet",default="diblock")
    p.add_argument("--bcp-header",type=int,default=1)
    p.add_argument("--min-class",type=int,default=50)
    p.add_argument("--stage1-checkpoint",type=Path,required=True)
    p.add_argument("--pedot-psmiles",default=None,
                   help="User-reviewed repeat-unit PSMILES, never auto-inferred")
    p.add_argument("--pss-psmiles",default=None,
                   help="User-reviewed repeat-unit PSMILES, never auto-inferred")
    p.add_argument("--allow-provisional-psmiles",action="store_true")
    p.add_argument("--category-weights",type=Path,default=None,
                   help="JSON object mapping category names to nonnegative semantic importance")
    p.add_argument("--output",type=Path,default=HERE/"stage2d_6_a_outputs")
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--bootstrap",type=int,default=100)
    p.add_argument("--max-groups",type=int,default=600)
    p.add_argument("--temperatures",type=float,nargs="*",default=[.15,.3,.5,1.,2.])
    p.add_argument("--quick",action="store_true",help="Small bootstrap, no other scientific shortcut")
    return p.parse_args()


def load_target(args):
    if not args.target.is_file():
        raise FileNotFoundError(args.target)
    frame=pd.read_csv(args.target,low_memory=False)
    original=len(frame)
    selected=np.arange(original)
    if args.target_indices is not None:
        vals=re.findall(r"\d+",args.target_indices.read_text(encoding="utf-8-sig"))
        selected=np.unique(np.asarray([int(x) for x in vals],dtype=int))
        if not len(selected) or np.any(selected<0) or np.any(selected>=original):
            raise ValueError("--target-indices empty or contains out-of-range row numbers")
    expected=["DMSO concentration (Vol%)","EG concentration (Vol%)",
              "Coating speed (mm/sec)","Coating temperature (Celsius)",
              "Post-processing solvent No.","Post coating speed (mm/sec)",
              "Post coating temperature (Celsius)"]
    missing=[c for c in expected if c not in frame.columns]
    if missing:
        raise KeyError(f"Unexpected PEDOT schema; missing process columns: {missing}")
    # Explicitly exclude label columns BEFORE any access to target statistics.
    proc=frame.loc[selected,expected].copy().reset_index(drop=True)
    for col in expected:
        proc[col]=pd.to_numeric(proc[col],errors="coerce")
    coverage={col:float(proc[col].notna().mean()) for col in expected}
    if proc.empty:
        raise ValueError("No target rows")
    return proc,{"total_rows":original,"used_rows":len(proc),"used_indices":selected.tolist(),
                 "process_columns":expected,"process_coverage":coverage,
                 "conductivity_and_coverage_labels_accessed":False,
                 "selection_mode":"outer_train_only" if args.target_indices else "full_target_unlabeled_transductive"}


def get_category_weights(path):
    weights=dict(DEFAULT_CATEGORY_WEIGHTS)
    if path:
        incoming=json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(incoming,dict):
            raise TypeError("--category-weights must be JSON object")
        if set(incoming)-set(CATEGORIES):
            raise ValueError(f"Unexpected category: {set(incoming)-set(CATEGORIES)}")
        weights.update({k:float(v) for k,v in incoming.items()})
    if any(v<0 or not np.isfinite(v) for v in weights.values()) or sum(weights.values())<=0:
        raise ValueError("Category weights must be nonnegative and at least one positive")
    z=sum(weights.values())
    return {k:v/z for k,v in weights.items()}


def semantics(weights,proc):
    out={};audit={}
    for name in NAMES:
        joined={}
        for category in CATEGORIES:
            joined[category]=float(PROCESS_TAGS["PEDOT"].get(category,0)*
                                   PROCESS_TAGS[name].get(category,0))
        score=sum(weights[k]*v for k,v in joined.items())
        out[name]=score
        audit[name]={"category_alignment":joined,"score":float(score),
                     "caution":"Semantic overlap is a user-auditable heuristic; "
                               "e.g. electrospinning rpm is not coating mm/sec."}
    # Temperature is the ONLY predefined physically commensurate numeric
    # source/target family. BCPs T units unspecified, so deliberately excluded.
    tcols=["Coating temperature (Celsius)","Post coating temperature (Celsius)"]
    target_t=pd.concat([proc[c] for c in tcols],ignore_index=True).dropna().to_numpy(float)
    return out,audit,target_t


def overlap_temperature(source,target):
    """Fraction target temperatures inside observed source 5–95% interval.
    This is a coarse coverage proxy, not a physical transfer score.
    """
    a=np.asarray(source,float); b=np.asarray(target,float)
    a=a[np.isfinite(a)];b=b[np.isfinite(b)]
    if len(a)<4 or len(b)<2:
        return {"available":False,"target_coverage":None}
    lo,hi=np.quantile(a,[.05,.95]); target_lo,target_hi=np.quantile(b,[.05,.95])
    return {"available":True,"source_p05_p95":[float(lo),float(hi)],
            "target_p05_p95":[float(target_lo),float(target_hi)],
            "target_coverage":float(np.mean((b>=lo)&(b<=hi)))}


def unit_embedding(model,text,vocab,max_len,device):
    if not text:
        return None,{"supplied":False,"tokenized":False}
    try:ids,issue=c2.token_for_unit(text,vocab,max_len)
    except Exception as exc:
        return None,{"supplied":True,"tokenized":False,"reason":str(exc)}
    if issue is not None:
        return None,{"supplied":True,"tokenized":False,**issue}
    with torch.no_grad():
        z=model.encode(torch.tensor(ids[None,:],dtype=torch.long,device=device)).cpu().numpy()[0]
    return z.astype(float),{"supplied":True,"tokenized":True,
                            "source":"user_supplied_unverified_psmiles","n_tokens":int(np.count_nonzero(ids))}


def sample_source_structures(tasks,bcp_map,name_map,emb,args):
    """Group-balanced frozen Stage1 raw polymer-proxy vectors.

    Missing structures are not silently interpreted as chemical zeros;
    records with no mapped blocks are excluded from similarity statistics.
    """
    rng=np.random.default_rng(args.seed)
    result={};audit={}
    for name in NAMES:
        task=tasks[name]
        x,flag=c2.embed_rows(name,task["df"],bcp_map,name_map,emb,True)
        group=np.asarray(task["groups"],dtype=str)
        vectors=[]
        for key in np.unique(group):
            indices=np.flatnonzero(group==key)
            valid=indices[np.any(flag[indices]>0,axis=1)]
            if len(valid):vectors.append(x[valid].mean(axis=0))
        if not vectors:
            raise ValueError(f"No structural proxies for {name}")
        array=np.asarray(vectors,dtype=float)
        if len(array)>args.max_groups:
            array=array[rng.choice(len(array),args.max_groups,replace=False)]
        # Source raw embeddings are fixed by one Stage1 checkpoint and have
        # dimension 3*d (A, B, |A-B|), including zero placeholders for missing B.
        result[name]=array
        sv=np.linalg.svd(array-array.mean(axis=0),compute_uv=False)**2
        eig=sv/sv.sum() if sv.sum()>1e-12 else np.array([1.])
        entropy=-float(np.sum(eig[eig>0]*np.log(eig[eig>0])))
        audit[name]={"groups_with_structure":len(array),"total_groups":len(np.unique(group)),
                     "coverage_block_A":float(flag[:,0].mean()),
                     "coverage_block_B":float(flag[:,1].mean()),
                     "effective_rank":float(np.exp(entropy)),
                     "top5_variance_fraction":float(eig[:5].sum())}
    return result,audit


def structure_similarity(raw,ta,tb):
    """Calculate the same (A,B,|A-B|) proxy used by Stage2 adapters.

    PEDOT:PSS is NOT a diblock copolymer. A/B is only a representation proxy;
    this bridge does not model charges, complexation or composition fractions.
    """
    if ta is None or tb is None:
        return None,{"available":False,"reason":"Both PEDOT and PSS candidate PSMILES must tokenize"}
    target=np.concatenate([ta,tb,np.abs(ta-tb)]).reshape(1,-1)
    norm=lambda x:x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    out={}
    for name,a in raw.items():
        dist=cdist(norm(target),norm(a),metric="cosine")[0]
        nearest=float(np.min(dist));q10=float(np.quantile(dist,.1))
        out[name]={"nearest_cosine_distance":nearest,"p10_cosine_distance":q10,
                   "mean_cosine_distance":float(np.mean(dist)),
                   "similarity":float(np.clip(1-nearest,0,1))}
    return out,{"available":True,"target_proxy_dim":target.shape[1],
                "warning":"PEDOT/PSS proxy A/B is not chemically equivalent to "
                          "diblock architecture; interpret distances as exploratory."}


def reliability(audit):
    # Saturating rank reward, no inference that effective rank alone measures
    # representation accuracy. Explicit fixed heuristic for sensitivity audit.
    result={}
    for name,r in audit.items():
        cover=float(r["coverage_block_A"])
        rank=float(np.clip(np.log1p(r["effective_rank"])/np.log1p(10),0,1))
        result[name]={"coverage_component":cover,"rank_component":rank,
                      "score":float(.5*cover+.5*rank)}
    return result


def softmax_weights(scores,tau):
    z=np.asarray([scores[n] for n in NAMES],dtype=float)
    scaled=(z-z.max())/tau
    p=np.exp(scaled);p=p/p.sum()
    return {name:float(v) for name,v in zip(NAMES,p)}


def calculate_scores(poly,process,rel,weights,tau,temperature_overlap):
    """Predeclared score hypotheses; no labels/validation outcomes involved."""
    evidence={};available=poly is not None
    for name in NAMES:
        process_score=process[name]
        # Small explicit bonus for source/target temperature range coverage;
        # only sources with verified Celsius units are considered.
        t=temperature_overlap[name]
        if t["available"]:
            process_score=.85*process_score+.15*t["target_coverage"]
        poly_score=poly[name]["similarity"] if available else None
        evidence[name]={"polymer":poly_score,"process":float(process_score),
                        "reliability":rel[name]["score"],
                        "raw_semantic_score":process[name],
                        "temperature_overlap":t}
    if available:
        coeffs={"polymer":weights[0],"process":weights[1],"reliability":weights[2]}
    else:
        coeffs={"polymer":0.,"process":weights[1],"reliability":weights[2]}
        denom=coeffs["process"]+coeffs["reliability"]
        if denom<=0:
            raise ValueError("No available evidence: polymer is missing and both other coefficients are zero")
        coeffs["process"]/=denom;coeffs["reliability"]/=denom
    vals={n:sum(coeffs[key]*evidence[n][key] for key in ("polymer","process","reliability")
                if coeffs[key]>0) for n in NAMES}
    return softmax_weights(vals,tau),vals,evidence,coeffs


def sensitivity(poly,process,rel,temporal,args):
    # Explicit alternatives prevent arbitrary one-weight recommendation.
    policies={"equal":None,"process_only":(0.,1.,0.),
              "process_reliability":(0.,.7,.3),
              "polymer_only":(1.,0.,0.) if poly is not None else None,
              "polymer_process":(.5,.5,0.) if poly is not None else None,
              "full":(.4,.4,.2) if poly is not None else (0.,.7,.3)}
    result={}
    for policy,coeff in policies.items():
        if coeff is None and policy!="equal":
            result[policy]={"available":False,"reason":"Target PSMILES missing or incompatible"}
            continue
        if policy=="equal":
            result[policy]={"available":True,"per_temperature":{
                str(temp):{n:1/len(NAMES) for n in NAMES} for temp in args.temperatures}}
            continue
        result[policy]={"available":True,"coefficients":dict(zip(("polymer","process","reliability"),coeff)),
            "per_temperature":{str(temp):calculate_scores(poly,process,rel,coeff,temp,temporal)[0]
                               for temp in args.temperatures}}
    return result


def bootstrap_process_weights(frames,proc,poly,process,rel,base_coeff,args):
    """Target row bootstrap only changes Celsius overlap, not semantic scores.

    Interval measures target sample sampling variability of this proxy; does
    NOT include schema-mapping or chemical model uncertainty.
    """
    count=20 if args.quick else args.bootstrap
    if count<=0:return {"available":False}
    rng=np.random.default_rng(args.seed+151)
    a=np.concatenate([proc["Coating temperature (Celsius)"].dropna().to_numpy(float),
                      proc["Post coating temperature (Celsius)"].dropna().to_numpy(float)])
    source_t={"BCPs":None,
              "SelfAssembly":pd.to_numeric(frames["SelfAssembly"]["BCP_Annealing_Temperature_C"],errors="coerce"),
              "SpinDB":pd.to_numeric(frames["SpinDB"]["temperature_c"],errors="coerce")}
    samples={n:[] for n in NAMES}
    for _ in range(count):
        draw=rng.choice(a,size=len(a),replace=True)
        temporal={name:overlap_temperature(t.to_numpy(float),draw) if t is not None
                  else {"available":False,"target_coverage":None} for name,t in source_t.items()}
        weights,_,_,_=calculate_scores(poly,process,rel,base_coeff,.5,temporal)
        for name in NAMES:samples[name].append(weights[name])
    return {"available":True,"n_bootstrap":count,"source":"unlabeled_target_temperature_rows",
            "intervals":{n:{"p05":float(np.quantile(samples[n],.05)),
                            "median":float(np.quantile(samples[n],.5)),
                            "p95":float(np.quantile(samples[n],.95))} for n in NAMES},
            "caution":"Does not quantify uncertainty in PSMILES, process meaning or model transfer"}


def plot_report(meta,semantic,poly,source,rel,policy,sens,bootstrap,out):
    fig,ax=plt.subplots(3,3,figsize=(19,14.5),constrained_layout=True)
    fig.suptitle("Stage 2D.6-A | Target-aware source similarity (unlabeled audit)",fontsize=19)
    colors=("#7098b5","#dc9f59","#4ba093")
    m=ax[0,0]
    labels=["composition","solvent","temperature","processing_rate"]
    heat=np.array([[semantic[n]["category_alignment"].get(c,0) for c in labels] for n in NAMES])
    im=m.imshow(heat,cmap="YlGnBu",vmin=0,vmax=1,aspect="auto")
    m.set_xticks(range(4),labels,rotation=17);m.set_yticks(range(3),NAMES)
    for i in range(3):
        for j in range(4):m.text(j,i,f"{heat[i,j]:.1f}",ha="center",va="center",fontsize=9)
    m.set_title("A | Source-to-PEDOT process semantics")
    m=ax[0,1]
    m.bar(NAMES,[semantic[n]["score"] for n in NAMES],color=colors)
    m.set_ylim(0,1);m.set_title("B | Process semantic scores")
    m=ax[0,2]
    m.bar(NAMES,[source[n]["coverage_block_A"] for n in NAMES],color=colors)
    m.set_ylim(0,1.05);m.set_title("C | Source structure availability (A block)")
    m=ax[1,0]
    if poly is None:
        m.text(.5,.5,"NOT AVAILABLE\nProvide reviewed PEDOT/PSS PSMILES",ha="center",va="center",
               transform=m.transAxes,fontsize=12)
        m.set_xticks([]);m.set_yticks([])
    else:
        m.bar(NAMES,[poly[n]["nearest_cosine_distance"] for n in NAMES],color=colors)
    m.set_title("D | Target polymer nearest source cosine distance")
    m=ax[1,1]
    m.bar(NAMES,[source[n]["effective_rank"] for n in NAMES],color=colors)
    m.set_title("E | Stage1 group-balanced effective rank")
    m=ax[1,2]
    m.bar(NAMES,[rel[n]["score"] for n in NAMES],color=colors)
    m.set_ylim(0,1);m.set_title("F | Heuristic source reliability")
    m=ax[2,0]
    w=np.array([[policy[p][n] for n in NAMES] for p in ("equal","process_only","process_reliability","full")])
    im=m.imshow(w,cmap="viridis",vmin=0,vmax=1,aspect="auto")
    m.set_xticks(range(3),NAMES,rotation=10)
    m.set_yticks(range(4),["Equal","Process","Process+Rel","Full"])
    for i in range(4):
        for j in range(3):m.text(j,i,f"{w[i,j]:.2f}",ha="center",va="center",color="white" if w[i,j]<.2 else "black")
    m.set_title("G | Proposed source-training weights (τ=0.5)")
    m=ax[2,1]
    full=sens["full"]["per_temperature"]
    temp=np.array([float(s) for s in full])
    for name,c in zip(NAMES,colors):
        m.plot(temp,[full[str(t)][name] for t in temp],"o-",color=c,label=name)
    m.set_xlabel("Softmax temperature τ");m.set_ylim(0,1)
    m.legend(fontsize=8);m.set_title("H | Weight temperature sensitivity")
    m=ax[2,2]
    if bootstrap.get("available"):
        q=bootstrap["intervals"]
        x=np.arange(3)
        med=np.array([q[n]["median"] for n in NAMES])
        m.bar(x,med,color=colors)
        lo=np.array([q[n]["p05"] for n in NAMES]);hi=np.array([q[n]["p95"] for n in NAMES])
        m.errorbar(x,med,yerr=np.stack([med-lo,hi-med]),fmt="none",capsize=4,color="black")
        m.set_xticks(x,NAMES,rotation=8)
        m.set_ylim(0,1)
    else:m.text(.5,.5,"Bootstrap disabled",ha="center",va="center",transform=m.transAxes)
    m.set_title("I | Target-temperature bootstrap uncertainty")
    for axis in ax.flat:axis.grid(axis="y",alpha=.14)
    fig.savefig(out,dpi=165,bbox_inches="tight")
    plt.close(fig)


def main():
    args=cli()
    if not args.allow_provisional_psmiles:
        raise SystemExit("Pass --allow-provisional-psmiles for provisional source name/BigSMILES mapping")
    if args.threads<1 or args.max_groups<1 or args.bootstrap<0 or not args.temperatures or any(t<=0 for t in args.temperatures):
        raise ValueError("Check threads/max-groups/bootstrap/temperatures")
    if .5 not in args.temperatures:
        args.temperatures=sorted(set(args.temperatures+[.5]))
    torch.set_num_threads(args.threads)
    d1.seed_everything(args.seed)
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available()
                        else "cpu" if args.device=="auto" else args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    out=args.output.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    target,target_meta=load_target(args)
    frames,paths=c2.prepare_data(args)
    model,vocab,config=c2.stage1_model(args.stage1_checkpoint,device)
    bcp_map,bcp_meta,name_map,tokens,units,issues=c2.structure_catalog(frames,vocab,config)
    source_vectors=c2.encode_catalog(model,tokens,device)
    tasks=d1.prepare_tasks(args,frames,bcp_map,name_map,source_vectors)
    raw,struct_audit=sample_source_structures(tasks,bcp_map,name_map,source_vectors,args)
    z_pedot,check_pedot=unit_embedding(model,args.pedot_psmiles,vocab,config["max_len"],device)
    z_pss,check_pss=unit_embedding(model,args.pss_psmiles,vocab,config["max_len"],device)
    poly,poly_meta=structure_similarity(raw,z_pedot,z_pss)
    sem_weights=get_category_weights(args.category_weights)
    process,process_details,target_t=semantics(sem_weights,target)
    tsource={"BCPs":None,
             "SelfAssembly":pd.to_numeric(frames["SelfAssembly"]["BCP_Annealing_Temperature_C"],errors="coerce").to_numpy(float),
             "SpinDB":pd.to_numeric(frames["SpinDB"]["temperature_c"],errors="coerce").to_numpy(float)}
    overlap={n:overlap_temperature(tsource[n],target_t) if tsource[n] is not None
             else {"available":False,"reason":"Source T units not certified in BCPs",
                   "target_coverage":None} for n in NAMES}
    rel=reliability(struct_audit)
    base_coeff=(.4,.4,.2) if poly is not None else (0.,.7,.3)
    weights,score,evidence,normalized_coeff=calculate_scores(poly,process,rel,base_coeff,.5,overlap)
    sensitivity_result=sensitivity(poly,process,rel,overlap,args)
    base_policies={}
    for p in ("equal","process_only","process_reliability","full"):
        base_policies[p]=sensitivity_result[p]["per_temperature"][str(.5)] if str(.5) in sensitivity_result[p]["per_temperature"] else weights
    bootstrap=bootstrap_process_weights(frames,target,poly,process,rel,base_coeff,args)
    report={"stage":"2D.6-A","created_utc":datetime.now(timezone.utc).isoformat(),
        "run":{"seed":args.seed,"device":str(device),"quick":args.quick,
               "stage1_checkpoint":str(args.stage1_checkpoint),
               "stage1_sha256":c2.file_sha(args.stage1_checkpoint)},
        "target":{"path":str(args.target),"sha256":c2.file_sha(args.target),**target_meta},
        "sources":{n:{"path":str(p),"sha256":c2.file_sha(p)} for n,p in paths.items()},
        "stage1":{"representation_dim":int(source_vectors.shape[1]),"source_units":len(units),
                  "tokenization_issues":issues},
        "pedot_structural_proxy":{"PEDOT":check_pedot,"PSS":check_pss,**poly_meta,
                                  "target_repeat_units_assumed_unvalidated":True},
        "semantic_category_importance":sem_weights,
        "process_semantic_audit":process_details,
        "temperature_celsius_range_overlap":overlap,
        "source_structure_reliability":struct_audit,
        "source_reliability_scores":rel,
        "target_polymer_to_sources":poly,
        "selected_weight_formula":{"coefficients":normalized_coeff,"softmax_temperature":.5,
                                   "score_inputs":evidence,"raw_scores":score,
                                   "source_training_weights":weights},
        "policy_weights":base_policies,"sensitivity":sensitivity_result,
        "target_temperature_bootstrap":bootstrap,
        "readiness":{"target_polymer_distance_available":poly is not None,
            "can_claim_learned_weights":False,
            "can_claim_process_numerical_alignment":False,
            "transductive_if_full_target_used":args.target_indices is None,
            "recommended_next_step":"Use fold-specific target train rows and compare fixed source weights "
                                    "against equal-weight and process-only baselines, no test labels in selection.",
            "warnings":["PEDOT/PSS is a conductive complex, NOT a diblock polymer; A/B concatenation is proxy only",
                "Structure OOV or absent PSMILES means polymer similarity is unavailable, NOT zero",
                "Semantic process mapping is manually defined and unit-conservative",
                "Temperature range overlap is descriptive, not validated transferable process similarity",
                "Source effective rank and missing chemistry are crude reliability proxies",
                "Softmax probabilities are proposed fixed training weights, NOT calibrated transfer benefit"]}}
    result=out/"2_d_6_a_target_source_similarity.json"
    png=out/"2_d_6_a_target_source_similarity.png"
    plot_report(target_meta,process_details,poly,struct_audit,rel,base_policies,sensitivity_result,bootstrap,png)
    result.write_text(json.dumps(d1.c2.jsonable(report),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(f"[TARGET] rows={target_meta['used_rows']} mode={target_meta['selection_mode']} labels_used=NO",flush=True)
    print(f"[POLYMER] {'available' if poly is not None else 'UNAVAILABLE - provide reviewed --pedot-psmiles and --pss-psmiles'}",flush=True)
    print(f"[WEIGHTS] {weights}",flush=True)
    print(f"[DONE] JSON={result}\n       PNG={png}\n       New model weights: none",flush=True)


if __name__=="__main__":
    main()
