#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 2C.2 | Three-task frozen polymer transfer, CPU-compatible.

Compares identical fusion-head training procedure on matched rows/splits:
  M0 PROCESS_ONLY         process variables
  M1 NAME_OR_METADATA     process + polymer name or BigSMILES metadata
  M2 RANDOM_ENCODER      process + randomly initialized Stage1 architecture
  M3 FROZEN_PRETRAINED   process + frozen Stage1.3 polymer encoder

Targets: BCPs phase1 classification; self-assembly SEM FFT period regression;
electrospinning fiber diameter regression. No Stage1 encoder weights updated.

Place these three files together:
  1_3_transformer_pretraining.py
  2_b_adapter_validation.py
  2_c_1_independent_baselines.py

Windows:
  python 2_c_2_frozen_transfer.py --data-dir "D:\TJU\Automatic experiment\meso_encoder" \
    --stage1-checkpoint "D:\path\1_3_P2_MD5_256_best.pt" --allow-provisional-psmiles --quick

Source mappings for named polymers are PROVISIONAL repeat-unit *candidates*.
--allow-provisional-psmiles is a REQUIRED explicit acknowledgment before use.
All unknown/unparseable polymer identities receive zero embeddings with
presence flags, and are reported; no silent unknown-token substitution.

One JSON, one 3x3 PNG, and up to three best pretrained fusion-head PT files.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


HERE = Path(__file__).resolve().parent


def load_module(file, name):
    path = HERE / file
    if not path.is_file():
        raise FileNotFoundError(f"Required companion script missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b0 = load_module("2_b_adapter_validation.py", "stage2c2_b0")
s1 = load_module("1_3_transformer_pretraining.py", "stage2c2_s1")
c1 = load_module("2_c_1_independent_baselines.py", "stage2c2_c1")

# Chemically plausible examples only, never automatically certified.
PSMILES = {"ps": "*CC(*)c1ccccc1", "pmma": "*CC(*)(C)C(=O)OC",
           "pvdf": "*CC(F)(F)*", "pva": "*CC(*)O", "pan": "*CC(*)C#N",
           "pvp": "*CC(*)N1CCCC1=O"}
ALIASES = {"ps (polystyrene)": "ps", "ps": "ps", "pmma": "pmma",
           "pvdf": "pvdf", "pva": "pva", "pan": "pan", "pvp": "pvp"}


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=HERE.parent)
    p.add_argument("--bcp", type=Path, default=None)
    p.add_argument("--self-assembly", type=Path, default=None)
    p.add_argument("--spindb", type=Path, default=None)
    p.add_argument("--stage1-checkpoint", type=Path, required=True)
    p.add_argument("--allow-provisional-psmiles", action="store_true")
    p.add_argument("--bcp-sheet", default="diblock")
    p.add_argument("--bcp-header", type=int, default=1)
    p.add_argument("--output", type=Path, default=HERE / "stage2c_2_outputs")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--min-class", type=int, default=50)
    return p.parse_args()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def jsonable(x):
    if isinstance(x, dict): return {str(k): jsonable(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [jsonable(z) for z in x]
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.floating): return jsonable(float(x))
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def canonical_name(raw):
    key = str(raw).strip().lower()
    return ALIASES.get(key, key)


def prepare_data(arg):
    base = arg.data_dir.expanduser().resolve()
    paths = {
        "BCPs": c1.locate(arg.bcp, base, ["BCPs.xlsx", "BCPs*.xlsx"], "BCPs"),
        "SelfAssembly": c1.locate(arg.self_assembly, base,
                                  ["Enabling data-driven design of block copolymer self-assembly*.csv", "*block copolymer self-assembly*.csv"], "SelfAssembly"),
        "SpinDB": c1.locate(arg.spindb, base, ["Cogni-e-SpinDB*.csv", "*SpinDB*.csv"], "SpinDB")}
    frames = {"BCPs": pd.read_excel(paths["BCPs"], sheet_name=arg.bcp_sheet, header=arg.bcp_header),
              "SelfAssembly": pd.read_csv(paths["SelfAssembly"], sep=";", low_memory=False),
              "SpinDB": pd.read_csv(paths["SpinDB"], sep=",", low_memory=False)}
    for x in frames.values(): x.columns = [str(t).strip() for t in x.columns]
    return frames, paths


def stage1_model(checkpoint, device):
    blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = dict(blob["model_config"])
    pretrained = s1.PolymerTransformer(**config)
    pretrained.load_state_dict(blob["state_dict"], strict=True)
    pretrained.eval().to(device)
    return pretrained, blob["vocab"], config


def token_for_unit(psmiles, vocab, max_len):
    # Stage1 exact single-unit proxy: valid as tokenizer bridge, not proof of
    # actual homopolymer architecture or 100% block composition.
    tokens = ["[CLS]", "[ARCH_HOMO]", "[M1]", "[R100]"]
    tokens.extend(s1.smiles_tokens(psmiles))
    tokens.append("[SEP]")
    missing = [t for t in tokens if t not in vocab]
    if len(tokens) > max_len or missing:
        return None, {"truncated": len(tokens) > max_len, "oov": sorted(set(missing)), "n_tokens": len(tokens)}
    ids = np.zeros(max_len, dtype=np.int64)
    ids[:len(tokens)] = [vocab[t] for t in tokens]
    return ids, None


def structure_catalog(frames, vocab, config):
    """One global unit catalog shared by all datasets and both encoders."""
    unit_names = []
    unique_to_index = {}
    issues = {}

    def add(s, origin):
        if s is None:
            return None
        if s in unique_to_index:
            return unique_to_index[s]
        ids, issue = token_for_unit(s, vocab, config["max_len"])
        if issue is not None:
            issues.setdefault(s, {"origin": origin, **issue})
            return None
        unique_to_index[s] = len(unit_names)
        unit_names.append((s, ids))
        return unique_to_index[s]

    # BigSMILES nested repeat units: preserve A/B block order, all alternatives.
    bcp_map = {}
    bcp_structure_details = {}
    for raw in frames["BCPs"].BigSMILES.dropna().astype(str).unique():
        parsed = b0.evaluate_unique_bigsmiles(raw, vocab)
        blocks = []
        if parsed["parse_ok"] and len(parsed["blocks"]) == 2:
            for block in parsed["blocks"]:
                units = [add(u.get("canonical_candidate"), "BCPs") for u in block["repeat_unit_candidates"]]
                blocks.append([u for u in units if u is not None])
        if len(blocks) != 2:
            blocks = [[], []]
        extra = parsed.get("external_nonempty", [])
        meta = [float(bool(extra)), float(len(extra)), float(len(blocks[0])), float(len(blocks[1])),
                float(parsed.get("has_alternative_repeat_units", False))]
        bcp_map[raw] = blocks
        bcp_structure_details[raw] = {"unit_count": [len(x) for x in blocks],
                                      "status": parsed["full_conversion_status"],
                                      "exterior_fragments_preserved_but_not_encoded": extra,
                                      "metadata": meta}

    # Names are provisional and require direct user opt-in.
    named_map = {}
    for frame, fields in ((frames["SelfAssembly"], ["Polymer_A", "Polymer_B"]),
                          (frames["SpinDB"], ["polymer(s)"])):
        for field in fields:
            for raw in frame[field].dropna().astype(str).unique():
                key = canonical_name(raw)
                if key not in named_map:
                    named_map[key] = add(PSMILES.get(key), "named_polymer_candidate")
    ids = np.stack([x for _,x in unit_names]) if unit_names else np.empty((0,config["max_len"]), dtype=np.int64)
    return bcp_map, bcp_structure_details, named_map, ids, [x for x,_ in unit_names], issues


@torch.no_grad()
def encode_catalog(model, ids, device, batch=64):
    model.eval()
    buf = []
    for i in range(0,len(ids),batch):
        x = torch.as_tensor(ids[i:i+batch], dtype=torch.long, device=device)
        buf.append(model.encode(x).cpu().numpy().astype(np.float32))
    return np.concatenate(buf, axis=0) if buf else np.zeros((0,model.norm.normalized_shape[0]),dtype=np.float32)


def embed_rows(dataset, frame, catalog, name_map, frozen_embeddings, include_structure):
    bcp_map = catalog
    d = frozen_embeddings.shape[1]
    feature = []
    flags = []
    for _, row in frame.iterrows():
        if dataset == "BCPs":
            blocks = bcp_map.get(str(row["BigSMILES"]), [[], []])
        elif dataset == "SelfAssembly":
            blocks = [[name_map.get(canonical_name(row["Polymer_A"]))],
                      [name_map.get(canonical_name(row["Polymer_B"]))]]
        else:
            blocks = [[name_map.get(canonical_name(row["polymer(s)"]))], []]
        z = []
        hits = []
        for blk in blocks:
            avail = [i for i in blk if i is not None]
            hits.append(float(bool(avail)))
            z.append(frozen_embeddings[avail].mean(axis=0) if avail else np.zeros(d, dtype=np.float32))
        feature.append(np.concatenate([z[0], z[1], np.abs(z[0]-z[1])]))
        flags.append(hits)
    return np.asarray(feature, dtype=np.float32), np.asarray(flags, dtype=np.float32)


def prepare_condition_features(name, df, material=False, train_idx=None):
    if name == "BCPs":
        numerical, categorical = c1.BCP_NUMERIC, []
        namecols = []
    elif name == "SelfAssembly":
        numerical, categorical = c1.SELF_NUMERIC, c1.SELF_CATEGORICAL
        namecols = c1.SELF_MATERIAL if material else []
    else:
        numerical, categorical = c1.SPIN_NUMERIC, c1.SPIN_CATEGORICAL
        namecols = c1.SPIN_MATERIAL if material else []
    input_df, ncol, ccol = c1.process_features(df, numerical, categorical, namecols)
    transform = c1.preprocessor(ncol, ccol)
    fitted = transform.fit(input_df.iloc[train_idx])
    X = np.asarray(fitted.transform(input_df), dtype=np.float32)
    state = {"numeric": ncol, "categorical": ccol, "n_features": X.shape[1]}
    if ncol:
        npipeline = fitted.named_transformers_["numeric"]
        state["numeric_imputer_statistics"] = npipeline.named_steps["impute"].statistics_.tolist()
        state["numeric_scaler_mean"] = npipeline.named_steps["scale"].mean_.tolist()
        state["numeric_scaler_scale"] = npipeline.named_steps["scale"].scale_.tolist()
    if ccol:
        cpipeline = fitted.named_transformers_["categorical"]
        state["categorical_categories"] = [list(map(str, z)) for z in cpipeline.named_steps["encode"].categories_]
        state["categorical_imputer_statistics"] = list(map(str, cpipeline.named_steps["impute"].statistics_))
    return X, state


def normalize_extra_feature(f, train_idx):
    scaler = StandardScaler().fit(f[train_idx])
    return scaler.transform(f).astype(np.float32), {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}


class FusionHead(nn.Module):
    def __init__(self, d_in, n_outputs):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Dropout(.2),
                                  nn.Linear(128, 64), nn.GELU(), nn.Dropout(.15))
        self.output = nn.Linear(64, n_outputs)

    def forward(self, x):
        z = self.body(x)
        return self.output(z)


def metrics(truth, pred, task, n_classes=None):
    if task == "classification":
        labels = list(range(n_classes))
        return {"macro_f1": float(f1_score(truth,pred,labels=labels,average="macro",zero_division=0)),
                "accuracy": float(accuracy_score(truth,pred)),
                "balanced_accuracy": float(balanced_accuracy_score(truth,pred)),
                "confusion_matrix": confusion_matrix(truth,pred,labels=labels).tolist(), "n": len(truth)}
    return {"r2": float(r2_score(truth,pred)) if len(truth)>1 else None,
            "mae": float(mean_absolute_error(truth,pred)),
            "rmse": float(np.sqrt(mean_squared_error(truth,pred))), "n":len(truth)}


def fit_model(feature, y, split, task, args, device, n_classes=None):
    """Matched architecture and optimization for all four representations."""
    seed = args.seed + 107
    torch.manual_seed(seed)
    model = FusionHead(feature.shape[1],n_classes if task=="classification" else 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=7e-4,weight_decay=.02)
    train_y = y[split["train"]]
    if task == "classification":
        freq = np.bincount(train_y.astype(int), minlength=n_classes)
        inverse = 1/np.sqrt(np.maximum(freq,1))
        weights = torch.as_tensor(inverse/inverse.mean(),device=device,dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        center, scale = 0., 1.
    else:
        center = float(np.mean(train_y))
        scale = float(max(np.std(train_y), 1e-6))
        loss_fn = nn.SmoothL1Loss()
    X = torch.as_tensor(feature, device=device, dtype=torch.float32)
    y_tensor = torch.as_tensor(y, device=device, dtype=torch.long if task=="classification" else torch.float32)
    best, best_state, best_epoch, stale, history = -float("inf"), None, None, 0, []
    total_epochs = 2 if args.quick else args.epochs
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, total_epochs+1):
        model.train()
        ids = rng.permutation(split["train"])
        losses = []
        for start in range(0,len(ids),args.batch_size):
            ix = ids[start:start+args.batch_size]
            optimizer.zero_grad()
            pred = model(X[ix])
            if task == "classification":
                loss = loss_fn(pred, y_tensor[ix])
            else:
                loss = loss_fn(pred[:,0], (y_tensor[ix]-center)/scale)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            val_raw = model(X[split["val"]]).cpu().numpy()
        val_pred = val_raw.argmax(axis=1) if task=="classification" else val_raw[:,0]*scale+center
        score = metrics(y[split["val"]],val_pred,task,n_classes)
        objective = score["macro_f1"] if task=="classification" else -score["mae"]
        history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),
                        "val_macro_f1":score.get("macro_f1"),"val_mae":score.get("mae")})
        if objective>best+1e-7:
            best,stale,best_epoch=objective,0,epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=args.patience:break
    model.load_state_dict(best_state)
    model.eval()
    prediction = {}
    with torch.no_grad():
        for part,ix in split.items():
            raw = model(X[ix]).cpu().numpy()
            prediction[part] = raw.argmax(1) if task=="classification" else raw[:,0]*scale+center
    performance = {part:metrics(y[ix], prediction[part],task,n_classes) for part,ix in split.items()}
    saved = {"head_state":best_state, "input_dim":feature.shape[1],
             "n_outputs":n_classes if task=="classification" else 1,
             "target_center":center,"target_scale":scale,"best_epoch":best_epoch}
    return performance, history, prediction, saved


def dataset_frame(name, source, args):
    if name=="BCPs":
        df=source.dropna(subset=["BigSMILES","phase1","f1","f2","Mn","T"]).copy()
        df["phase1"]=c1.standardized_text(df.phase1)
        df=df[pd.to_numeric(df.Mn,errors="coerce")>0].copy()
        counts=df.phase1.value_counts()
        classes=sorted(counts[counts>=args.min_class].index.tolist())
        df=df[df.phase1.isin(classes)].reset_index(drop=True)
        y=df.phase1.map({n:i for i,n in enumerate(classes)}).to_numpy(dtype=np.int64,copy=True)
        groups,policy,warnings_group = c1.canonical_bcp_groups(df)
        return df,y,groups,"classification",classes,policy,warnings_group
    if name=="SelfAssembly":
        df=source.copy()
        df["wfft_Period_nm"]=pd.to_numeric(df["wfft_Period_nm"],errors="coerce")
        df=df[np.isfinite(df.wfft_Period_nm)&(df.wfft_Period_nm>0)].reset_index(drop=True)
        return df,df.wfft_Period_nm.to_numpy(dtype=np.float32,copy=True),c1.standardized_text(df.Sample_name).to_numpy(),"regression",[],"Sample_name",None
    df=source.copy()
    df["fiber_diameter_nm"]=pd.to_numeric(df["fiber_diameter_nm"],errors="coerce")
    df=df[np.isfinite(df.fiber_diameter_nm)&(df.fiber_diameter_nm>0)].reset_index(drop=True)
    return df,df.fiber_diameter_nm.to_numpy(dtype=np.float32,copy=True),c1.standardized_text(df.doi).to_numpy(),"regression",[],"DOI",None


def plot_report(tasks, path):
    fig,aa=plt.subplots(3,3,figsize=(19,14),constrained_layout=True)
    axes=aa.ravel()
    fig.suptitle("Stage 2C.2 | Matched frozen-polymer transfer",fontsize=19)
    order=["M0_PROCESS_ONLY","M1_NAME_OR_METADATA","M2_RANDOM_ENCODER","M3_FROZEN_PRETRAINED"]
    for row,key in enumerate(["BCPs","SelfAssembly","SpinDB"]):
        report=tasks[key]
        measure="macro_f1" if key=="BCPs" else "r2"
        err="accuracy" if key=="BCPs" else "mae"
        for c,met in enumerate([measure,err]):
            axis=axes[row*3+c]
            vals=[report["models"][k]["scores"]["test"][met] for k in order]
            axis.bar(range(4),vals,color="#469b94" if c==0 else "#d79a53")
            axis.set_xticks(range(4),["M0","M1","M2","M3"])
            axis.axhline(0,color="#777",linewidth=.9)
            axis.set_title(f"{'ABCDEFGHI'[row*3+c]} | {key} test {met}")
            if met in ("macro_f1","accuracy"):axis.set_ylim(0,1)
        axis=axes[row*3+2]
        for k,col in (("M2_RANDOM_ENCODER","#8a9fb8"),("M3_FROZEN_PRETRAINED","#5aab83")):
            history=report["models"][k]["history"]
            if history:
                xx=[h["epoch"] for h in history]
                yy=[h["val_macro_f1" if key=="BCPs" else "val_mae"] for h in history]
                axis.plot(xx,yy,label=k.replace("_ENCODER", "").replace("_PRETRAINED", ""),lw=1.5)
        axis.legend(fontsize=8)
        axis.set_xlabel("Epoch")
        axis.set_title(f"{'C' if row==0 else 'F' if row==1 else 'I'} | Validation random vs pretrained")
    for ax in axes: ax.grid(axis="y",alpha=.14)
    fig.savefig(path,dpi=170,bbox_inches="tight")
    plt.close(fig)


def main():
    arg=cli()
    if not arg.allow_provisional_psmiles:
        raise SystemExit("Refusing to silently treat name->PSMILES candidates as ground truth. Re-run with --allow-provisional-psmiles after accepting exploratory/uncertified mappings.")
    torch.set_num_threads(max(1,arg.threads))
    random.seed(arg.seed)
    np.random.seed(arg.seed)
    torch.manual_seed(arg.seed)
    device=torch.device("cuda" if arg.device=="auto" and torch.cuda.is_available() else "cpu" if arg.device=="auto" else arg.device)
    if device.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA not available")
    frames,files=prepare_data(arg)
    checkpoint=arg.stage1_checkpoint.expanduser().resolve()
    pretrained,vocab,config=stage1_model(checkpoint,device)
    bcp_map,structure_meta,name_map,token_catalog,unit_names,token_issues=structure_catalog(frames,vocab,config)
    print(f"[STAGE1] device={device}, unique tokenizable repeat-units={len(unit_names)}, unresolved={len(token_issues)}")
    # Architectural random control with independently random initialized weights.
    torch.manual_seed(arg.seed+1200)
    random_encoder=s1.PolymerTransformer(**config).eval().to(device)
    pretrained_emb=encode_catalog(pretrained,token_catalog,device)
    random_emb=encode_catalog(random_encoder,token_catalog,device)
    print(f"[EMBED] random/pretrained arrays {random_emb.shape} / {pretrained_emb.shape}")
    out=arg.output.expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    png_file=out/"2_c_2_frozen_transfer.png"
    json_file=out/"2_c_2_frozen_transfer.json"
    results={}
    models_order=["M0_PROCESS_ONLY","M1_NAME_OR_METADATA","M2_RANDOM_ENCODER","M3_FROZEN_PRETRAINED"]
    for name in ["BCPs","SelfAssembly","SpinDB"]:
        df,y,group,task,classes,policy,group_errors=dataset_frame(name,frames[name],arg)
        split=c1.split_groups(group,arg.seed,y=y if task=="classification" else None,
                              classes=list(range(len(classes))) if task=="classification" else None)
        if task == "classification" and set(np.unique(y[split["train"]])) != set(range(len(classes))):
            raise RuntimeError("Group split has classes absent from training; cannot fit a valid transfer head")
        cond,cond_description=prepare_condition_features(name,df,train_idx=split["train"])
        base_name, name_description=prepare_condition_features(name,df,material=True,train_idx=split["train"])
        pre,flags=embed_rows(name,df,bcp_map,name_map,pretrained_emb,True)
        rnd,_=embed_rows(name,df,bcp_map,name_map,random_emb,True)
        # Structure missingness flags shared identically between M2 and M3.
        pre,embedding_norm=normalize_extra_feature(pre,split["train"])
        rnd,random_norm=normalize_extra_feature(rnd,split["train"])
        features={"M0_PROCESS_ONLY":cond,
                  "M1_NAME_OR_METADATA":base_name,
                  "M2_RANDOM_ENCODER":np.column_stack([cond,rnd,flags]).astype(np.float32),
                  "M3_FROZEN_PRETRAINED":np.column_stack([cond,pre,flags]).astype(np.float32)}
        # BCP does not have molecular names: use concise topology flags in M1.
        if name=="BCPs":
            struct_extra=np.array([structure_meta[str(s)]["metadata"] for s in df.BigSMILES],dtype=np.float32)
            struct_extra,_=normalize_extra_feature(struct_extra,split["train"])
            features["M1_NAME_OR_METADATA"]=np.column_stack([cond,struct_extra]).astype(np.float32)
        report={"task":task,"phase_classes":classes,"split_policy":policy,
                "source_rows":len(frames[name]),"used_rows":len(df),
                "split":{k:{"rows":len(v),"n_groups":len(set(group[v])),
                             "class_counts":dict(Counter(df.phase1.iloc[v])) if name=="BCPs" else None}
                         for k,v in split.items()},
                "feature_description":{"conditions":cond_description,"names":name_description,
                                       "random_normalization":random_norm,"pretrained_normalization":embedding_norm},
                "structure_coverage":{"row_fraction_A":float(flags[:,0].mean()),
                                      "row_fraction_B":float(flags[:,1].mean()),
                                      "fully_mapped_rows":int(np.sum(flags[:,0] > 0)) if name=="SpinDB" else int(np.all(flags>0,axis=1).sum()),
                                      "requires_two_blocks": name != "SpinDB",
                                      "n_rows":len(df)},
                "models":{},"notes":[]}
        if group_errors:report["notes"].append(f"BCP parsing excluded/downgraded structures: {group_errors}")
        for idx, model_name in enumerate(models_order):
            model_feature=features[model_name]
            scores,history,preds,ckpt=fit_model(model_feature,y,split,task,arg,device,
                                                n_classes=len(classes) if task=="classification" else None)
            record={"scores":scores,"history":history,"best_epoch":ckpt["best_epoch"],
                    "feature_dim":model_feature.shape[1]}
            report["models"][model_name]=record
            m="macro_f1" if task=="classification" else "mae"
            print(f"[{name}] {model_name} val {m}={scores['val'][m]:.4f}; test {m}={scores['test'][m]:.4f}",flush=True)
            if model_name=="M3_FROZEN_PRETRAINED":
                pt=out/f"2_c_2_{name}_frozen_best.pt"
                ckpt.update({"source_checkpoint_sha256":file_sha(checkpoint),
                             "vocab":vocab,"stage1_config":config,"classes":classes,
                             "condition_feature_description":cond_description,
                             "feature_schema":"process + pretrained[mean(A),mean(B),abs(A-B)] + availability flags",
                             "embedding_normalization":embedding_norm,
                             "caveat":"repeat-unit candidates provisional; source BigSMILES bonding semantics not fully represented"})
                torch.save(ckpt,pt)
                record["saved_fusion_head"] = pt.name
        results[name]=report
    data={"stage":"2C.2_frozen_polymer_transfer","generated_utc":datetime.now(timezone.utc).isoformat(),
          "seed":arg.seed,"quick":arg.quick,"device":str(device),
          "source_files":{k:{"path":str(v),"sha256":file_sha(v)} for k,v in files.items()},
          "stage1_checkpoint":{"path":str(checkpoint),"sha256":file_sha(checkpoint),"model_config":config},
          "mapping":{"provisional_psmiles_used":True,"manual_chemistry_approval":False,
                     "candidate_mapping":PSMILES,"normalized_name_to_unit_id":name_map,
                     "unit_candidates":unit_names,"tokenization_failures":token_issues,
                     "bcp_structure_details":structure_meta},
          "tasks":results,"comparability":{"same_rows_same_split_within_each_dataset":True,
                   "random_vs_pretrained_same_architecture_and_head":True,
                   "no_stage1_finetuning":True,
                   "prior_2C1_comparison":"Check same filtering/grouping/seed and split counts; do not compare if different."},
          "limitations":["Candidate PSMILES mappings for named polymers are provisional and require chemistry confirmation before claiming transferable polymer effects.",
                         "Unmapped/OOV structures are zero-embedded with explicit availability flags; keep them in dataset but interpret as unknown chemistry.",
                         "Mean pooling does not encode stochastic-unit probabilities or BigSMILES connectivity descriptors.",
                         "SelfAssembly has two major polymer pairs; structural contribution is weakly identifiable.",
                         "SpinDB strongly varies by DOI. Repeat seed/group tests before claiming positive transfer.",
                         "Saved PTs contain fusion-head weights; to reproduce embedding one must load the unmodified Stage1 PT and use identical parsing/preprocessing."],
          "outputs":{"json":json_file.name,"png":png_file.name,
                     "fusion_heads":[f"2_c_2_{k}_frozen_best.pt" for k in results]}}
    plot_report(results,png_file)
    json_file.write_text(json.dumps(jsonable(data),indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    print(f"[DONE] {json_file}\n[DONE] {png_file}",flush=True)


if __name__=="__main__":
    main()
