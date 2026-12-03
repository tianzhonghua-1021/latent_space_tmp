"""Stage2-spec-6: audit need for a polymer SMILES -> encoder translator.

Place beside 2_spec_3_polymer_rep_fusion.py in polybench2026 root.
Existing dataset/checkpoint are READ-ONLY; writes one PNG and one JSON to
stage2_spec_6_outputs. No invented polymer connection sites or chain topology.

PowerShell:
python 2_spec_6_polymer_translator_audit.py --target CO2 --seeds 40 42 123 2025 2026 --iterations 400 --bootstrap 2000
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from rdkit import Chem, RDLogger
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MODELS = {
    "FTIR_ONLY": "FTIR only",
    "CURRENT_INDEXED": "FTIR+Current",
    "SYNTAX_REPAIRED": "FTIR+Repaired",
    "GRAPH_CANONICAL": "FTIR+Canonical",
    "RAW_WILDCARD": "FTIR+Raw tokens",
    "FTIR_MORGAN": "FTIR+Morgan",
    "CURRENT_POLYMER_ONLY": "Polymer only",
    "CANONICAL_POLYMER_ONLY": "Canonical only",
}


def import_stage3(root):
    path=root/"2_spec_3_polymer_rep_fusion.py"
    if not path.exists(): raise FileNotFoundError(f"Missing {path}")
    spec=importlib.util.spec_from_file_location("stage3_translator_reuse",path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def structures(meta):
    """Conservative audit. Canonical form used ONLY if RDKit confirms valid graph.

    Empty branch removal is explicitly a heuristic, NOT proof of chemical
    identity. On any failed parse we retain the original string as fallback.
    """
    RDLogger.DisableLog("rdApp.error")
    unique=meta.drop_duplicates("Item").sort_values("Item")[["Item","Polymer","SMILES"]]
    rows=[]
    for r in unique.itertuples(index=False):
        original="" if pd.isna(r.SMILES) else str(r.SMILES).strip()
        nstar=original.count("*")
        has_empty="()" in original
        native=Chem.MolFromSmiles(original) if original else None
        repaired=original.replace("()", "") if has_empty else original
        repaired_mol=Chem.MolFromSmiles(repaired) if repaired else None
        # Never infer attachment sites for 0/1/3+ wildcards.
        canonical=(Chem.MolToSmiles(repaired_mol,canonical=True,isomericSmiles=True)
                   if repaired_mol is not None else original)
        roundtrip=Chem.MolFromSmiles(canonical) if repaired_mol is not None else None
        canonical_equiv=(repaired_mol is not None and roundtrip is not None
                         and Chem.MolToSmiles(repaired_mol,canonical=True,isomericSmiles=True)
                         ==Chem.MolToSmiles(roundtrip,canonical=True,isomericSmiles=True))
        # Invalid structural guesses are never substituted.
        rows.append({"Item":int(r.Item),"Polymer":str(r.Polymer),"original_smiles":original,
                     "wildcards":nstar,"has_empty_branch":has_empty,
                     "original_rdkit_valid":native is not None,
                     "repair_applied":bool(has_empty and repaired_mol is not None),
                     "repaired_rdkit_valid":repaired_mol is not None,
                     "canonical_graph_equivalent_to_repaired":bool(canonical_equiv),
                     "repair_smiles":repaired if repaired_mol is not None else original,
                     "canonical_smiles":canonical,
                     "compatible_two_attachment_sites":nstar==2,
                     "warning":("Missing connection-site information" if nstar!=2 else
                                "Empty branch heuristic; chemical identity unverified" if has_empty else "")})
    return pd.DataFrame(rows)


def tensor_ids(legacy, table, vocab, max_len, mode):
    uniq=table.drop_duplicates("Item").sort_values("Item")[["Item","SMILES"]]
    ids=np.zeros((len(uniq),max_len),dtype=np.int64)
    oov, truncated, converted=0,0,0
    for i,r in enumerate(uniq.itertuples(index=False)):
        pieces=legacy.smiles_tokens(str(r.SMILES).strip())
        if mode=="indexed":
            seen=0; replacement=[]
            for token in pieces:
                if token=="*":
                    seen+=1
                    candidate=f"[*:{seen}]"
                    if candidate in vocab:token=candidate;converted+=1
                replacement.append(token)
            pieces=replacement
        seq=["[CLS]"]+pieces+["[SEP]"]
        if len(seq)>max_len:
            truncated+=1;seq=seq[:max_len-1]+["[SEP]"]
        oov+=sum(token not in vocab for token in seq)
        ids[i,:len(seq)]=[vocab.get(token,vocab["[UNK]"]) for token in seq]
    return ids,uniq.Item.to_numpy(dtype=int),{"oov_tokens":int(oov),"truncated_polymers":int(truncated),
                                            "converted_wildcards":int(converted)}


def embed(stage3,root,ckpt,variants,device,batch_size):
    legacy=stage3.load_legacy_model(root)
    checkpoint=torch.load(ckpt,map_location="cpu",weights_only=True)
    if checkpoint.get("sequence_mode")!="wpsmiles":raise ValueError("Expected WPSMILES Stage1R-A checkpoint")
    cfg,vocab=checkpoint["model_config"],checkpoint["vocab"]
    model=legacy.PolymerTransformer(cfg["vocab_size"],cfg["d_model"],cfg["heads"],cfg["layers"],
                                     cfg["ffn"],cfg["dropout"],cfg["max_len"],cfg["n_targets"])
    model.load_state_dict(checkpoint["model_state"],strict=True)
    dev=("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
    if dev=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    model=model.to(dev).eval()
    outputs={};audits={};raw_vectors={}
    for name,(table,mode) in variants.items():
        ids,polymer_ids,stats=tensor_ids(legacy,table,vocab,cfg["max_len"],mode)
        z=[]
        with torch.no_grad():
            for start in range(0,len(ids),batch_size):
                block=torch.tensor(ids[start:start+batch_size],dtype=torch.long,device=dev)
                z.append(model.encode(block).cpu().numpy())
        vectors=np.concatenate(z).astype(float)
        if not np.isfinite(vectors).all():raise ValueError(f"Nonfinite embeddings: {name}")
        lookup=dict(zip(polymer_ids,vectors))
        outputs[name]=np.stack([lookup[int(g)] for g in table.Item])
        audits[name]=stats
        raw_vectors[name]=vectors
    return outputs,audits,raw_vectors,{
        "checkpoint_path":str(ckpt),"sha256":hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "architecture":cfg,"device":dev,"sequence_mode":checkpoint["sequence_mode"]}


def pca_pair(a,b,n,label):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError(f"Nonfinite {label}")
    n=min(int(n),a.shape[1],len(a)-1)
    return PCA(n_components=n,svd_solver="randomized",random_state=3407,iterated_power=7).fit(a)


def score(y,p):
    return {"R2":float(r2_score(y,p)),"MAE":float(mean_absolute_error(y,p)),
            "RMSE":float(np.sqrt(mean_squared_error(y,p)))}


def fit_models(stage3,X,morgan,Z,y,groups,seeds,iterations,rep_dim):
    runs,all_predictions,folds=[],{},[]
    q=float(np.quantile(y,.10))
    for seed in seeds:
        preds={k:np.full(len(y),np.nan) for k in MODELS}
        for fold,(tr,te) in enumerate(stage3.splits(groups,seed)):
            if set(groups[tr]) & set(groups[te]):raise AssertionError("Group leakage")
            pca=PCA(n_components=.95,svd_solver="full").fit(X[tr])
            xtr,xte=pca.transform(X[tr]),pca.transform(X[te])
            f=pca_pair(morgan[tr],morgan[te],rep_dim,"Morgan")
            ftr,fte=f.transform(morgan[tr]),f.transform(morgan[te])
            zr={}
            for name,z in Z.items():
                trans=pca_pair(z[tr],z[te],rep_dim,name)
                zr[name]=(trans.transform(z[tr]),trans.transform(z[te]))
            mats={
                "FTIR_ONLY":(xtr,xte),
                "CURRENT_INDEXED":(np.column_stack((xtr,zr["current"][0])),np.column_stack((xte,zr["current"][1]))),
                "SYNTAX_REPAIRED":(np.column_stack((xtr,zr["repaired"][0])),np.column_stack((xte,zr["repaired"][1]))),
                "GRAPH_CANONICAL":(np.column_stack((xtr,zr["canonical"][0])),np.column_stack((xte,zr["canonical"][1]))),
                "RAW_WILDCARD":(np.column_stack((xtr,zr["raw"][0])),np.column_stack((xte,zr["raw"][1]))),
                "FTIR_MORGAN":(np.column_stack((xtr,ftr)),np.column_stack((xte,fte))),
                "CURRENT_POLYMER_ONLY":zr["current"],
                "CANONICAL_POLYMER_ONLY":zr["canonical"],
            }
            for name,(a,b) in mats.items():
                model=CatBoostRegressor(depth=6,iterations=iterations,learning_rate=.05,
                                        l2_leaf_reg=5,random_seed=42,loss_function="RMSE",
                                        verbose=False,allow_writing_files=False,thread_count=4)
                model.fit(a,y[tr]);preds[name][te]=model.predict(b)
            folds.append({"seed":int(seed),"fold":int(fold),"train_rows":len(tr),
                          "test_rows":len(te),"train_polymer_groups":len(np.unique(groups[tr])),
                          "test_polymer_groups":len(np.unique(groups[te])),"group_overlap":0,
                          "spectral_PCA_dim":xtr.shape[1]})
        for name,p in preds.items():
            if not np.isfinite(p).all():raise RuntimeError(f"Missing OOF prediction {seed}/{name}")
            err=np.abs(y-p)
            macro=float(pd.DataFrame({"id":groups,"err":err}).groupby("id").err.mean().mean())
            runs.append({"seed":int(seed),"model":name,**score(y,p),"polymer_macro_MAE":macro,
                         "low_10pct_MAE":float(err[y<=q].mean())})
        all_predictions[int(seed)]=preds
    return runs,all_predictions,folds


def bootstrap(y,groups,predictions,seeds,n_boot,bootstrap_seed):
    polymers=np.unique(groups)
    errors={}
    for name in MODELS:
        per_seed=[]
        for seed in seeds:
            p=predictions[int(seed)][name]
            per_seed.append(pd.Series(np.abs(y-p)).groupby(groups).mean().reindex(polymers).to_numpy())
        errors[name]=np.mean(per_seed,axis=0)
    pairs=[("repaired_vs_current","SYNTAX_REPAIRED","CURRENT_INDEXED"),
           ("canonical_vs_current","GRAPH_CANONICAL","CURRENT_INDEXED"),
           ("canonical_vs_repaired","GRAPH_CANONICAL","SYNTAX_REPAIRED"),
           ("canonical_polymer_only_vs_current","CANONICAL_POLYMER_ONLY","CURRENT_POLYMER_ONLY"),
           ("current_vs_raw","CURRENT_INDEXED","RAW_WILDCARD"),
           ("canonical_vs_morgan","GRAPH_CANONICAL","FTIR_MORGAN")]
    rng=np.random.default_rng(bootstrap_seed)
    indices=rng.integers(0,len(polymers),size=(n_boot,len(polymers)))
    result={}
    for label,candidate,reference in pairs:
        diff=errors[reference]-errors[candidate]
        dist=diff[indices].mean(axis=1)
        result[label]={"candidate":candidate,"reference":reference,
                       "macro_MAE_improvement":float(diff.mean()),
                       "ci95":[float(x) for x in np.quantile(dist,[.025,.975])],
                       "bootstrap_fraction_positive":float((dist>0).mean()),
                       "n_polymer_clusters":len(polymers)}
    return result


def plot(path,report,predictions,y):
    plt.rcParams.update({"font.size":10,"axes.titlesize":11})
    fig,ax=plt.subplots(2,3,figsize=(17,9.5),constrained_layout=True)
    keys=list(MODELS);labels=list(MODELS.values());c=plt.get_cmap("tab10")
    for a,metric,title in ((ax[0,0],"R2","A. Unseen-polymer R²"),
                            (ax[0,1],"MAE","B. Unseen-polymer MAE"),
                            (ax[1,0],"polymer_macro_MAE","D. Equal-weight polymer MAE")):
        means=[report["summary"][k][metric]["mean"] for k in keys]
        sds=[report["summary"][k][metric]["sd"] for k in keys]
        a.bar(range(len(keys)),means,color=[c(i) for i in range(len(keys))],alpha=.83)
        a.errorbar(range(len(keys)),means,yerr=sds,fmt="none",color="black",capsize=3)
        a.set(xticks=range(len(keys)),xticklabels=labels,title=title)
        a.tick_params(axis="x",rotation=35,labelsize=8)
    b=report["bootstrap_comparisons"]
    selected=["repaired_vs_current","canonical_vs_current","canonical_vs_repaired",
              "canonical_polymer_only_vs_current","current_vs_raw"]
    blabel=["Repair vs current","Canonical vs current","Canonical vs repair",
            "Canonical-only vs current","Current vs raw"]
    vals=[b[k]["macro_MAE_improvement"] for k in selected]
    lows=[m-b[k]["ci95"][0] for k,m in zip(selected,vals)]
    highs=[b[k]["ci95"][1]-m for k,m in zip(selected,vals)]
    a=ax[0,2]
    a.errorbar(range(len(selected)),vals,yerr=[lows,highs],fmt="o",capsize=4,color="teal")
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xticks=range(len(selected)),xticklabels=blabel,title="C. Translator gain: polymer bootstrap (95% CI)",
          ylabel="Macro-MAE gain (positive = better)")
    a.tick_params(axis="x",rotation=24,labelsize=8)
    a=ax[1,1]
    audit=report["structure_audit"]
    counts=[audit["n_two_wildcards"],audit["n_zero_wildcards"],audit["n_missing_smiles"],
            audit["n_invalid_initial"],audit["n_repaired_by_empty_branch_heuristic"]]
    names=["Two *","Zero *","Missing","Invalid raw","Repair heuristic"]
    a.bar(range(len(names)),counts,color=[c(i) for i in range(len(names))],alpha=.8)
    a.set(xticks=range(len(names)),xticklabels=names,title="E. Bath SMILES structure audit",ylabel="Polymer records")
    a.tick_params(axis="x",rotation=22)
    a=ax[1,2]
    first=report["seeds"][0]
    for key,col in (("CURRENT_INDEXED","tab:blue"),("SYNTAX_REPAIRED","tab:orange"),
                    ("GRAPH_CANONICAL","tab:green")):
        p=predictions[int(first)][key]
        a.scatter(y,p-y,s=11,alpha=.28,label=MODELS[key],color=col)
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xlabel="Actual log10 CO₂ permeability",ylabel="OOF residual (pred-actual)",
          title=f"F. Residual comparison (seed {first})")
    a.legend(fontsize=8)
    fig.suptitle(f"2_spec_6 | Polymer translator necessity | {report['target']} | "
                 f"{report['n_polymers']} polymer groups | {len(report['seeds'])} seeds",fontsize=15)
    fig.savefig(path,dpi=200);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",choices=["CO2","H2","N2","O2","CH4","He"],default="CO2")
    p.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    p.add_argument("--iterations",type=int,default=400)
    p.add_argument("--rep-dim",type=int,default=16)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--bootstrap-seed",type=int,default=20261110)
    p.add_argument("--input-dir",default=None)
    p.add_argument("--checkpoint",default=None)
    p.add_argument("--output-dir",default=None)
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    p.add_argument("--batch-size",type=int,default=64)
    args=p.parse_args()
    if len(set(args.seeds))<2 or len(set(args.seeds))!=len(args.seeds):p.error("Use >=2 unique seeds")
    if args.iterations<1 or args.rep_dim<1 or args.bootstrap<100:p.error("Invalid iterations/rep-dim/bootstrap")

    root=Path(__file__).resolve().parent
    stage3=import_stage3(root)
    base=stage3.find_dataset(root,args.input_dir)
    ckpt=Path(args.checkpoint).expanduser().resolve() if args.checkpoint else root/"weight/1r_a_polymer_encoder.pt"
    if not ckpt.is_file():raise FileNotFoundError(f"No checkpoint: {ckpt}")
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/"stage2_spec_6_outputs"
    # Audit all 204 metadata records, not just filtered CO2 cases.
    metadata=pd.read_csv(base/"data/bath1709/Dataset.csv")
    audit=structures(metadata)
    counts={"n_original_metadata_rows":int(len(metadata)),"n_two_wildcards":int((audit.wildcards==2).sum()),
            "n_zero_wildcards":int((audit.wildcards==0).sum()),
            "n_other_wildcard_counts":int((~audit.wildcards.isin([0,2])).sum()),
            "n_missing_smiles":int(audit.original_smiles.eq("").sum()),
            "n_invalid_initial":int((~audit.original_rdkit_valid).sum()),
            "n_repaired_by_empty_branch_heuristic":int(audit.repair_applied.sum()),
            "n_valid_after_repair":int(audit.repaired_rdkit_valid.sum()),
            "n_graph_equivalent_canonical":int(audit.canonical_graph_equivalent_to_repaired.sum())}
    meta=stage3.prepare_table(base,args.target)
    before=len(meta)
    meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    trans=audit.set_index("Item")
    variants={}
    for key,field,mode in (("current","original_smiles","indexed"),
                           ("repaired","repair_smiles","indexed"),
                           ("canonical","canonical_smiles","indexed"),
                           ("raw","original_smiles","raw")):
        frame=meta.copy()
        frame["SMILES"]=frame.Item.map(trans[field])
        if frame.SMILES.isna().any():raise ValueError(f"Missing translation mapping {key}")
        variants[key]=(frame,mode)
    X=stage3.spectral_matrix(base,meta)
    fp,invalid_fp=stage3.morgan_matrix(meta)
    Z,token_audits,raw_embeds,ckpt_audit=embed(stage3,root,ckpt,variants,args.device,args.batch_size)
    y=np.log10(meta[stage3.TARGETS[args.target]].to_numpy(dtype=float))
    groups=meta.Item.to_numpy(dtype=int)
    runs,predictions,folds=fit_models(stage3,X,fp,Z,y,groups,args.seeds,args.iterations,args.rep_dim)
    boot=bootstrap(y,groups,predictions,args.seeds,args.bootstrap,args.bootstrap_seed)
    summary={}
    for name in MODELS:
        subset=[r for r in runs if r["model"]==name]
        summary[name]={k:{"mean":float(np.mean([r[k] for r in subset])),
                          "sd":float(np.std([r[k] for r in subset],ddof=1))}
                       for k in ("R2","MAE","RMSE","polymer_macro_MAE","low_10pct_MAE")}
    # Embedding drift is computed across one vector per polymer, not per spectrum.
    drift={}
    for key in ("repaired","canonical","raw"):
        a,b=raw_embeds["current"],raw_embeds[key]
        cos=np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-12)
        drift[key]={"mean_cosine_similarity":float(cos.mean()),
                    "mean_l2_distance":float(np.linalg.norm(a-b,axis=1).mean()),
                    "n_embedding_exactly_unchanged":int(np.sum(np.all(a==b,axis=1)))}
    canonical_cmp=boot["canonical_vs_current"]
    repair_cmp=boot["repaired_vs_current"]
    recommend=(canonical_cmp["ci95"][0]>0 and summary["GRAPH_CANONICAL"]["R2"]["mean"]
               >=summary["CURRENT_INDEXED"]["R2"]["mean"])
    report={"stage":"2_spec_6_polymer_translator_audit","target":args.target,
            "data_root":str(base),"n_spectra":len(meta),"n_polymers":int(meta.Item.nunique()),
            "excluded_missing_smiles":before-len(meta),"seeds":args.seeds,"iterations":args.iterations,
            "rep_dim":args.rep_dim,"bootstrap":args.bootstrap,"bootstrap_seed":args.bootstrap_seed,
            "checkpoint":ckpt_audit,"structure_audit":counts,
            "structure_records":audit.to_dict(orient="records"),
            "tokenization":token_audits,"embedding_drift":drift,
            "invalid_morgan_polymer_ids":invalid_fp,"model_labels":MODELS,
            "runs":runs,"summary":summary,"folds":folds,"bootstrap_comparisons":boot,
            "recommend_translator_based_on_strict_CI_and_R2":bool(recommend),
            "decision_rule":"Canonical must have positive 95% polymer-cluster CI for macro-MAE improvement over current AND nondecreasing mean R2. Otherwise retain current mapping; heuristic repair independently assessed.",
            "warnings":[
                "This is a conservative syntax/canonicalization AUDIT, not a full chemically validated PSMILES->WPSMILES translator.",
                "Removing empty () branches is a HEURISTIC; atom connectivity for malformed originals cannot be proven equivalent.",
                "Molecules lacking two * sites are not assigned invented connection topology.",
                "RDKit canonical SMILES is a different serialization of a parsed repeat-unit graph, NOT proof of Stage1 pretraining WPSMILES compatibility.",
                "Only the current/translated representation changes; same spectra, targets, folds, and downstream CatBoost hyperparameters.",
                "Bootstrap is conditional on fixed OOF model predictions; repeated model selection would need external validation.",
                "Stage1 polymer overlap with Bath is not excluded; chemical novelty is not established."],
            "environment":{"python":platform.python_version(),"torch":torch.__version__}}
    out.mkdir(parents=True,exist_ok=True)
    stem=f"2_spec_6_{args.target.lower()}_polymer_translator_audit"
    png,jfile=out/(stem+".png"),out/(stem+".json")
    jfile.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    plot(png,report,predictions,y)
    print(json.dumps({"png":str(png),"json":str(jfile),"recommend_translator":bool(recommend),
                      "canonical_vs_current_macro_MAE_gain":round(canonical_cmp["macro_MAE_improvement"],4),
                      "repair_vs_current_macro_MAE_gain":round(repair_cmp["macro_MAE_improvement"],4)},ensure_ascii=False))


if __name__=="__main__":main()
