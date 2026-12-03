"""Stage15 | Remove the minimum-CO2 polymer and ALL its FTIR rows, then rerun Stage13.

Four models: OneHot+FTIR, FTIR+Stage1 Transformer, MatMCL Fusion,
FTIR+Morgan; Random KFold vs strict unseen-polymer GroupKFold.

Dependencies in this directory:
  2_spec_13_split_protocol_comparison.py
  2_spec_11_matmcl_inspired_fusion_encoder.py
  2_spec_3_polymer_rep_fusion.py
  weight/1r_a_polymer_encoder.pt

PowerShell:
python 2_spec_15_extreme_low_co2_ablation.py --target CO2 --seeds 40 42 123 2025 2026 --device cpu

Exactly one PNG and one JSON are written. No source data is modified.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_stage15(path, report, y, preds):
    """Stage13-style six panels with an explicitly labeled Stage15 title."""
    models=report["models"]
    order=list(models)
    result={(r["protocol"],r["model"]):r for r in report["full_summary"]}
    names=[models[k].replace(" + CatBoost","") for k in order]
    colors={"random":"#4c78a8","strict":"#e15759"}
    fig,ax=plt.subplots(2,3,figsize=(19.5,10.5),constrained_layout=True)
    for axis,field,title in zip(ax[0],["R2","MAE","RMSE"],
            ["A. Random vs strict R2","B. Random vs strict MAE","C. Random vs strict RMSE"]):
        for protocol,offset in [("random",-.2),("strict",.2)]:
            yy=[result[(protocol,m)][field]["mean"] for m in order]
            sd=[result[(protocol,m)][field]["sd"] for m in order]
            xx=np.arange(len(order))+offset
            axis.bar(xx,yy,width=.38,color=colors[protocol],
                     label=report["protocols"][protocol])
            axis.errorbar(xx,yy,yerr=sd,fmt="none",color="black",capsize=2)
        axis.set(title=title,xticks=np.arange(len(order)),xticklabels=names)
        axis.tick_params(axis="x",rotation=22,labelsize=8)
        if field=="R2":axis.axhline(0,ls="--",lw=.8,color="gray")
        axis.legend(fontsize=8)
    seed=report["seeds"][0];lo=float(y.min())-.3;hi=float(y.max())+.3
    for axis,protocol,title in zip(ax[1,:2],["random","strict"],
                                    ["D. Random KFold OOF","E. Strict GroupKFold OOF"]):
        for model in order:
            axis.scatter(y,preds[protocol][seed][model],alpha=.23,s=10,label=models[model])
        axis.plot([lo,hi],[lo,hi],"k--",lw=1,label="Ideal y=x")
        axis.set(xlim=(lo,hi),ylim=(lo,hi),xlabel="Actual log10 CO2",
                 ylabel="Predicted log10 CO2",title=f"{title} (seed {seed})")
        axis.legend(fontsize=7,loc="upper left")
    axis=ax[1,2]
    for j,m in enumerate(order):
        gap=result[("random",m)]["R2"]["mean"]-result[("strict",m)]["R2"]["mean"]
        score=result[("strict",m)]["MAE"]["mean"]
        axis.scatter(gap,score,s=70,label=models[m])
        axis.annotate(f"M{j}",(gap,score),xytext=(4,4),textcoords="offset points")
    axis.set(xlabel="R2 optimism: Random minus Strict",ylabel="Strict MAE",
             title="F. Split-induced optimism")
    axis.axvline(0,ls="--",lw=.8,color="gray");axis.legend(fontsize=7)
    fig.suptitle(f"2_spec_15 | Minimum-CO2 polymer removed ({report['removed_polymer']['n_FTIR_rows']} FTIR) | "
                 f"{report['n_polymers']} remaining polymers | {len(report['seeds'])} seeds",fontsize=15)
    fig.savefig(path,dpi=200);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",choices=["CO2","H2","N2","O2","CH4","He"],default="CO2")
    p.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    p.add_argument("--iterations",type=int,default=400)
    p.add_argument("--depth",type=int,default=6)
    p.add_argument("--cb-learning-rate",type=float,default=.05)
    p.add_argument("--l2",type=float,default=5.)
    p.add_argument("--ftir-dim",type=int,default=24)
    p.add_argument("--poly-dim",type=int,default=32)
    p.add_argument("--epochs",type=int,default=120)
    p.add_argument("--latent-dim",type=int,default=32)
    p.add_argument("--hidden-dim",type=int,default=96)
    p.add_argument("--groups-per-batch",type=int,default=16)
    p.add_argument("--spectra-per-polymer",type=int,default=3)
    p.add_argument("--temperature",type=float,default=.1)
    p.add_argument("--dropout",type=float,default=.1)
    p.add_argument("--learning-rate",type=float,default=3e-4)
    p.add_argument("--weight-decay",type=float,default=.01)
    p.add_argument("--w-pf",type=float,default=1.)
    p.add_argument("--w-sf",type=float,default=1.)
    p.add_argument("--w-ps",type=float,default=1.)
    p.add_argument("--log-every",type=int,default=20)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    p.add_argument("--onehot-mode",choices=["polymer","family"],default="polymer")
    p.add_argument("--family-column",default=None)
    p.add_argument("--checkpoint",default=None)
    p.add_argument("--input-dir",default=None)
    p.add_argument("--output-dir",default=None)
    p.add_argument("--minimum-tolerance",type=float,default=1e-10,
        help="Tolerance when checking tied minimum polymer median values")
    args=p.parse_args()
    if len(args.seeds)<2 or len(set(args.seeds))!=len(args.seeds):
        p.error("At least two unique seeds are required")
    if min(args.iterations,args.depth,args.epochs,args.ftir_dim,args.poly_dim,
           args.latent_dim,args.hidden_dim,args.groups_per_batch,args.spectra_per_polymer,
           args.log_every,args.threads,args.batch_size)<1:
        p.error("Integer hyperparameters must be positive")
    if args.groups_per_batch<2 or args.temperature<=0 or args.minimum_tolerance<0:
        p.error("Invalid contrastive settings or minimum tolerance")
    if min(args.w_pf,args.w_sf,args.w_ps)<0 or sum((args.w_pf,args.w_sf,args.w_ps))<=0:
        p.error("Contrastive loss weights must be nonnegative and not all zero")

    root=Path(__file__).resolve().parent
    s13_path=root/"2_spec_13_split_protocol_comparison.py"
    s13=None
    # Reuse the EXACT helpers and plotting protocol from Stage13.
    import importlib.util
    spec=importlib.util.spec_from_file_location("s15_stage13",s13_path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Stage13 script is required: {s13_path}")
    s13=importlib.util.module_from_spec(spec);spec.loader.exec_module(s13)
    base=s13.import_module(root/"2_spec_3_polymer_rep_fusion.py","s15_stage3")
    fusion=s13.import_module(root/"2_spec_11_matmcl_inspired_fusion_encoder.py","s15_fusion")
    source=base.find_dataset(root,args.input_dir)
    checkpoint=(Path(args.checkpoint).expanduser().resolve() if args.checkpoint else
                root/"weight/1r_a_polymer_encoder.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Stage1 checkpoint missing: {checkpoint}")
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    meta=base.prepare_table(source,args.target)
    n_pre_smiles=len(meta)
    meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    raw=meta[base.TARGETS[args.target]].to_numpy(float)
    if not np.isfinite(raw).all() or (raw<=0).any():
        raise ValueError("CO2 target must be finite and strictly positive")
    logy=np.log10(raw)
    groups=meta.Item.to_numpy(dtype=int)
    poly_medians=pd.DataFrame({"polymer":groups,"log10":logy}).groupby("polymer").log10.median()
    minimum=float(poly_medians.min())
    candidates=poly_medians.index[np.isclose(poly_medians.to_numpy(),minimum,
                                     rtol=0,atol=args.minimum_tolerance)].to_numpy()
    if len(candidates)!=1:
        raise ValueError(f"Found {len(candidates)} polymers tied at the minimum CO2 median: "
                         f"{candidates.tolist()}. Refusing to remove an ambiguous target.")
    removed_id=int(candidates[0])
    mask=(groups==removed_id)
    removed=meta.loc[mask].copy()
    if not len(removed):raise AssertionError("No rows for extreme polymer")
    removed_targets=raw[mask];removed_log=logy[mask]
    # All downstream inputs are computed AFTER exclusion; the source file is read-only.
    filtered=meta.loc[~mask].reset_index(drop=True)
    groups=filtered.Item.to_numpy(dtype=int)
    y=np.log10(filtered[base.TARGETS[args.target]].to_numpy(float))
    x=np.asarray(base.spectral_matrix(source,filtered),float)
    z,teacher_audit=base.tensor_embeddings(root,filtered,checkpoint,device,args.batch_size,"indexed")
    z=np.asarray(z,float)
    fp,invalid=base.morgan_matrix(filtered)
    fp=np.asarray(fp,float)
    if not all(np.isfinite(a).all() for a in (x,z,fp,y)):
        raise ValueError("Filtered features contain non-finite values")
    if removed_id in groups or len(np.unique(groups))!=len(poly_medians)-1:
        raise AssertionError("Polymer removal did not eliminate exactly one group")

    if args.onehot_mode=="family":
        choices=[args.family_column] if args.family_column else [
            "Polymer Family","Polymer_Family","polymer_family","Family","family",
            "Polymer Type","Polymer_Type","polymer_type","Class","class"]
        column=next((v for v in choices if v in filtered.columns),None)
        if column is None:
            raise ValueError(f"Requested family one-hot, but none of {choices} found in {list(filtered.columns)}")
        onehot_values=filtered[column].fillna("Unknown").astype(str).to_numpy()
    else:
        column="Item"
        onehot_values=groups.astype(str)

    preds={mode:{seed:{m:np.full(len(y),np.nan) for m in s13.MODELS}
                 for seed in args.seeds} for mode in s13.PROTOCOLS}
    fold_rows=[];split_audit=[];histories=[]
    for protocol in s13.PROTOCOLS:
        for seed in args.seeds:
            for fold,(tr,te) in enumerate(s13.split_indices(base,groups,seed,protocol)):
                overlap=np.intersect1d(groups[tr],groups[te])
                if protocol=="strict" and len(overlap):
                    raise AssertionError("Strict polymer split leaked polymer identity")
                a,b,dx=s13.pca_fold(x[tr],x[te],args.ftir_dim,seed+fold)
                ztr,zte=s13.scale_fold(z[tr],z[te])
                mtr,mte=fp[tr].astype(np.float32),fp[te].astype(np.float32)
                otr,ote,unknown,n_hot=s13.fit_onehot(onehot_values[tr],onehot_values[te])
                ptr,pte,dp=s13.pca_fold(z[tr],z[te],args.poly_dim,seed+fold)
                train_seed=seed*10007+fold*103
                net,hist=fusion.train_encoders(ptr,a,groups[tr],args,train_seed,device,False)
                histories.append({"protocol":protocol,"seed":seed,"fold":fold,**hist})
                _,_,ftr=fusion.representations(net,ptr,a,device,args.batch_size)
                _,_,fte=fusion.representations(net,pte,b,device,args.batch_size)
                matrices={
                    "M0_ONEHOT_FTIR":(np.column_stack((otr,a)),np.column_stack((ote,b))),
                    "M1_FTIR_TRANSFORMER":(np.column_stack((a,ztr)),np.column_stack((b,zte))),
                    "M2_FUSION":(ftr,fte),
                    "M3_FTIR_MORGAN":(np.column_stack((a,mtr)),np.column_stack((b,mte)))}
                split_audit.append({"protocol":protocol,"seed":seed,"fold":fold,
                    "train_rows":len(tr),"test_rows":len(te),
                    "train_polymers":int(len(np.unique(groups[tr]))),
                    "test_polymers":int(len(np.unique(groups[te]))),
                    "shared_polymer_ids":int(len(overlap)),
                    "unknown_test_onehot_rows":unknown,"onehot_dim":n_hot,
                    "FTIR_PCA_dim":dx,"Polymer_PCA_dim_for_fusion":dp})
                for model,(atr,ate) in matrices.items():
                    pr=s13.run_catboost(atr,ate,y[tr],train_seed,args)
                    preds[protocol][seed][model][te]=pr
                    fold_rows.append({"protocol":protocol,"seed":seed,"fold":fold,
                                      "model":model,**s13.scores(y[te],pr,groups[te])})

    for protocol,packs in preds.items():
        for seed,items in packs.items():
            for model,pr in items.items():
                if not np.isfinite(pr).all():
                    raise RuntimeError(f"Incomplete OOF: {protocol}/{seed}/{model}")
    full_runs=[{"protocol":protocol,"seed":seed,"model":m,
                **s13.scores(y,pr,groups)}
               for protocol,pack in preds.items() for seed,items in pack.items()
               for m,pr in items.items()]
    summary=s13.aggregate(full_runs,["R2","MAE","RMSE","polymer_macro_MAE"],
                          ["protocol","model"])
    report={"stage":"2_spec_15_extreme_low_co2_ablation","target":args.target,
        "n_spectra_before":len(meta),"n_spectra":len(filtered),
        "n_polymers_before":len(poly_medians),"n_polymers":len(np.unique(groups)),
        "excluded_missing_smiles":n_pre_smiles-len(meta),
        "removed_polymer":{"Item":removed_id,"n_FTIR_rows":int(mask.sum()),
            "polymer_median_log10_target":minimum,
            "min_log10_target":float(removed_log.min()),
            "max_log10_target":float(removed_log.max()),
            "unique_log10_targets":np.unique(removed_log).tolist(),
            "unique_raw_targets":np.unique(removed_targets).tolist(),
            "unique_SMILES":removed.SMILES.astype(str).unique().tolist(),
            "all_rows_removed":bool(not np.isin(removed_id,groups))},
        "removal_rule":"Smallest per-polymer median log10 target, determined before any split; remove ALL rows matching Item",
        "data_path":str(source),"checkpoint":str(checkpoint),
        "teacher_audit":teacher_audit,"invalid_morgan":invalid,
        "models":s13.MODELS,"protocols":s13.PROTOCOLS,"seeds":args.seeds,
        "onehot_mode":args.onehot_mode,"onehot_column":column,
        "full_summary":summary,"full_runs":full_runs,"fold_runs":fold_rows,
        "split_audit":split_audit,"pretrain_histories":histories,
        "settings":{"iterations":args.iterations,"epochs":args.epochs,
            "depth":args.depth,"cb_learning_rate":args.cb_learning_rate,
            "contrast_learning_rate":args.learning_rate,"l2":args.l2,
            "ftir_dim":args.ftir_dim,"poly_dim":args.poly_dim,
            "latent_dim":args.latent_dim,"groups_per_batch":args.groups_per_batch,
            "spectra_per_polymer":args.spectra_per_polymer,
            "device":device},
        "warnings":[
            "Stage15 tests a modified target population; increased R2 does not establish improved performance on the original full population.",
            "Extremal polymer chosen using outcome labels before CV; this is a deliberate diagnostic ablation, not a deployable prediction-time filter.",
            "Random KFold allows polymer overlap across train/test; strict grouped CV does not.",
            "All preprocessing is fitted on each training fold, consistent with Stage13.",
            "Removing a group changes fold assignments, so Stage13/Stage15 score differences are not fold-paired.",
            "Stage1 checkpoint pretraining overlap with downstream polymer identities has not been audited.",
            "The one-hot default represents polymer identity, not necessarily the original paper's polymer-family feature."],
        "environment":{"python":platform.python_version(),"numpy":np.__version__,
                       "torch":torch.__version__}}
    output=(Path(args.output_dir).expanduser().resolve() if args.output_dir else
            root/"stage2_spec_15_outputs")
    output.mkdir(parents=True,exist_ok=True)
    stem=f"2_spec_15_{args.target.lower()}_extreme_low_ablation"
    png=output/(stem+".png");js=output/(stem+".json")
    js.write_text(json.dumps(report,ensure_ascii=False,indent=2,
        default=lambda value:value.item() if isinstance(value,np.generic) else str(value)),
        encoding="utf-8")
    plot_stage15(png,report,y,preds)
    print(json.dumps({"png":str(png),"json":str(js),
        "removed_polymer":removed_id,"removed_FTIR":int(mask.sum()),
        "strict_R2":{s["model"]:round(s["R2"]["mean"],4)
                     for s in summary if s["protocol"]=="strict"}},ensure_ascii=False))


if __name__=="__main__":
    main()
