"""Stage14 | Why does FTIR + pretrained Transformer + CatBoost miss low CO2?

Five audits: matched low/high polymer counts; log10 vs raw target;
target distribution; grouped learning curves; three correlation matrices.

Requires 2_spec_3_polymer_rep_fusion.py beside this file and pretrained
weight/1r_a_polymer_encoder.pt. Exactly ONE PNG and ONE JSON are produced.

PowerShell (CPU):
python 2_spec_14_low_co2_failure_audit.py --target CO2 --seeds 40 42 123 2025 2026 --device cpu
"""
from __future__ import annotations

import argparse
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
from matplotlib.colors import TwoSlopeNorm
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def import_stage3(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing dependency: {path}")
    spec = importlib.util.spec_from_file_location("stage14_stage3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def convert(obj):
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj).__name__)


def fold_features(x, z, tr, te, dim, seed):
    """Fit PCA and all normalizers ONLY on training rows."""
    sx = StandardScaler().fit(x[tr])
    a = sx.transform(x[tr]); b = sx.transform(x[te])
    k = min(dim, len(tr)-1, a.shape[1])
    if k < 1:
        raise ValueError("Insufficient rows to fit FTIR PCA")
    pc = PCA(n_components=k, svd_solver="randomized", random_state=seed)
    a = pc.fit_transform(a); b = pc.transform(b)
    sp = StandardScaler().fit(a)
    a = sp.transform(a); b = sp.transform(b)
    sz = StandardScaler().fit(z[tr])
    return (np.column_stack([a, sz.transform(z[tr])]).astype(np.float32),
            np.column_stack([b, sz.transform(z[te])]).astype(np.float32))


def cat_predict(a, b, targets, seed, args):
    model = CatBoostRegressor(iterations=args.iterations, depth=args.depth,
        learning_rate=args.cb_learning_rate, l2_leaf_reg=args.l2,
        loss_function="RMSE", random_seed=int(seed),
        thread_count=args.threads, allow_writing_files=False, verbose=False)
    model.fit(a, targets)
    return np.asarray(model.predict(b), float)


def metrics(y, pred):
    y = np.asarray(y, float); pred = np.asarray(pred, float)
    return {"R2": float(r2_score(y, pred)) if len(y) > 1 and np.var(y) > 0 else None,
            "MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))), "n_rows": len(y)}


def mean_sd(vals):
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
    return {"mean": float(arr.mean()) if arr.size else None,
            "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.,
            "n": int(arr.size)}


def unique_polymer_table(groups, log_y):
    frame = pd.DataFrame({"group": groups, "log_y": log_y})
    grp = frame.groupby("group", sort=True)["log_y"]
    return grp.median(), grp.size()


def stratified_group_folds(groups, log_y, seed, folds, threshold):
    """Each unique polymer is assigned to one fold, stratified by its median target."""
    med, _ = unique_polymer_table(groups, log_y)
    rng = np.random.default_rng(seed)
    fold_groups = [[] for _ in range(folds)]
    for flag in (False, True):
        ids = med.index.to_numpy()[(med.to_numpy() < threshold) == flag].copy()
        rng.shuffle(ids)
        for j, group in enumerate(ids):
            fold_groups[j % folds].append(group)
    for j in range(folds):
        test = np.flatnonzero(np.isin(groups, fold_groups[j]))
        train = np.flatnonzero(~np.isin(groups, fold_groups[j]))
        if not len(train) or not len(test) or np.intersect1d(groups[train], groups[test]).size:
            raise AssertionError("Grouped fold is invalid")
        yield train, test


def pick_balanced_groups(group_ids, med, threshold, rng, frac=1.0):
    group_ids = np.asarray(group_ids)
    low = group_ids[med.loc[group_ids].to_numpy() < threshold]
    high = group_ids[med.loc[group_ids].to_numpy() >= threshold]
    n = max(1, int(np.floor(min(len(low), len(high)) * frac)))
    if not len(low) or not len(high):
        raise ValueError("Train partition has no low/high polymer groups")
    return np.concatenate([rng.choice(low, size=n, replace=False),
                           rng.choice(high, size=n, replace=False)])


def pearson_matrix(a):
    a = np.asarray(a, float)
    result = np.corrcoef(a, rowvar=False)
    return np.nan_to_num(result, nan=0., posinf=0., neginf=0.)


def correlations(x, z, log_y, raw_y, args):
    """Exploratory, full-data correlations only; NEVER used for model selection."""
    scaler = StandardScaler().fit(x)
    xp = scaler.transform(x)
    d = min(args.ftir_dim, xp.shape[1], len(xp)-1)
    ftir = PCA(n_components=d, random_state=42, svd_solver="randomized").fit_transform(xp)
    # Display is restricted to top target-correlated dimensions, but all
    # dimensions contribute to the JSON global summaries.
    feature_sets = {"FTIR_PCA": ftir, "Transformer": z,
                    "FTIR_PCA_plus_Transformer": np.column_stack([ftir, z])}
    names = {"FTIR_PCA": [f"F{i+1}" for i in range(ftir.shape[1])],
             "Transformer": [f"T{i+1}" for i in range(z.shape[1])],
             "FTIR_PCA_plus_Transformer":
                 [f"F{i+1}" for i in range(ftir.shape[1])] + [f"T{i+1}" for i in range(z.shape[1])]}
    out = {}; heatmaps = {}
    for name, mat in feature_sets.items():
        corr = pearson_matrix(np.column_stack([mat, log_y]))
        ry = corr[:-1, -1]
        top = np.argsort(-np.abs(ry))[:min(args.heatmap_top, len(ry))]
        kept = np.r_[top, len(ry)]
        heatmaps[name] = {"matrix": corr[np.ix_(kept, kept)],
                          "labels": [names[name][i] for i in top] + ["logCO2"]}
        out[name] = {"n_features": mat.shape[1],
            "pearson_with_log_target": ry,
            "pearson_with_raw_target": pearson_matrix(np.column_stack([mat, raw_y]))[:-1, -1],
            "top_features": [{"name": names[name][int(i)], "pearson_r": float(ry[i])}
                             for i in top],
            "max_abs_pearson": float(np.max(np.abs(ry))),
            "mean_abs_pearson": float(np.mean(np.abs(ry))),
            "note": "Descriptive full-data Pearson r, not held-out predictive performance."}
    return out, heatmaps


def grouped_linear_probe(x, z, y, groups, args, threshold):
    """Unsupervised fold-local PCA + supervised Ridge evaluated out-of-fold."""
    results={k:[] for k in ["FTIR_PCA","Transformer","FTIR_PCA_plus_Transformer"]}
    for seed in args.seeds:
        oof={k:np.full(len(y),np.nan) for k in results}
        for fold,(tr,te) in enumerate(stratified_group_folds(
                groups,y,seed,args.folds,threshold)):
            sx=StandardScaler().fit(x[tr]); xx=sx.transform(x[tr]); xt=sx.transform(x[te])
            d=min(args.ftir_dim, len(tr)-1, xx.shape[1])
            pc=PCA(n_components=d,random_state=seed+fold,svd_solver="randomized")
            ftr=pc.fit_transform(xx); fte=pc.transform(xt)
            pz=StandardScaler().fit(z[tr]); ztr=pz.transform(z[tr]); zte=pz.transform(z[te])
            blocks={"FTIR_PCA":(ftr,fte),"Transformer":(ztr,zte),
                    "FTIR_PCA_plus_Transformer":(np.column_stack([ftr,ztr]),
                                                  np.column_stack([fte,zte]))}
            for name,(aa,bb) in blocks.items():
                scaler=StandardScaler().fit(aa)
                model=Ridge(alpha=args.ridge_alpha).fit(scaler.transform(aa),y[tr])
                oof[name][te]=model.predict(scaler.transform(bb))
        for name,pr in oof.items():
            if not np.isfinite(pr).all():raise AssertionError("Incomplete Ridge OOF")
            results[name].append({"seed":seed,**metrics(y,pr)})
    return {name:{"R2":mean_sd([v["R2"] for v in rows]),
                  "MAE":mean_sd([v["MAE"] for v in rows]),"runs":rows}
            for name,rows in results.items()}


def build_distribution(log_y, groups, threshold, width):
    start = np.floor(float(log_y.min())/width)*width
    stop = np.ceil(float(log_y.max())/width)*width + width*.01
    edges = np.arange(start, stop+width, width)
    if len(edges) < 2:
        edges = np.array([start, start+width])
    counts, _ = np.histogram(log_y, bins=edges)
    med, sizes = unique_polymer_table(groups, log_y)
    polymer_counts, _ = np.histogram(med.to_numpy(), bins=edges)
    return [{"log10_interval": [float(a), float(b)],
             "raw_interval": [float(10**a), float(10**b)],
             "n_spectra": int(c), "n_polymer_medians": int(p)}
            for a,b,c,p in zip(edges[:-1], edges[1:], counts, polymer_counts)]


def plot_output(path, report, heatmaps):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11})
    fig, axs = plt.subplots(3, 3, figsize=(19.5, 15.3), constrained_layout=True)
    ax = axs[0,0]
    bins = report["distribution_bins"]
    centers = [(d["log10_interval"][0]+d["log10_interval"][1])/2 for d in bins]
    widths = [d["log10_interval"][1]-d["log10_interval"][0] for d in bins]
    ax.bar(centers, [d["n_spectra"] for d in bins], width=np.asarray(widths)*.85,
           color="#4c78a8", alpha=.8, label="FTIR observations")
    ax2 = ax.twinx()
    ax2.plot(centers, [d["n_polymer_medians"] for d in bins], "o-", color="#e15759",
             label="Polymer medians")
    ax.axvline(report["threshold_log10"], color="black", linestyle="--", label="Polymer-median threshold")
    ax.set(xlabel="Observed log10(CO2 permeability)", ylabel="Number of FTIR observations",
           title="A. Target distribution (log10)")
    ax2.set_ylabel("Number of polymer medians")
    a,b=ax.get_legend_handles_labels(); c,d=ax2.get_legend_handles_labels()
    ax.legend(a+c,b+d,fontsize=7,loc="upper left")

    ax=axs[0,1]
    keys=["low","high"]
    groups=["natural_train","balanced_train"]
    for i,key in enumerate(groups):
        means=[report["balanced_summary"][key][r]["MAE"]["mean"] for r in keys]
        sds=[report["balanced_summary"][key][r]["MAE"]["sd"] for r in keys]
        ax.bar(np.arange(2)+(.18 if i else -.18),means,width=.34,yerr=sds,
               capsize=3,label="Equal polymer counts" if i else "Original training mix")
    ax.set(xticks=[0,1],xticklabels=["Low CO2","High CO2"],ylabel="MAE (log10)",
           title="B. Low/high group performance")
    ax.legend(fontsize=8)

    ax=axs[0,2]
    trans=report["transform_summary"]
    labels=["log-trained","raw-trained"]
    for j,field in enumerate(["MAE_log10","RMSE_log10"]):
        values=[trans[k][field]["mean"] for k in ["log10","raw"]]
        errors=[trans[k][field]["sd"] for k in ["log10","raw"]]
        ax.bar(np.arange(2)+(-.18 if j==0 else .18),values,width=.34,yerr=errors,
               capsize=3,label=field)
    ax.set(xticks=[0,1],xticklabels=labels,ylabel="Error evaluated in log10 space",
           title="C. Train target: log10 versus raw")
    ax.legend(fontsize=8)

    for pos, metric, title in [(axs[1,0],"R2","D. Grouped learning curve: R2"),
                               (axs[1,1],"MAE","E. Grouped learning curve: MAE")]:
        for setting,color in [("natural","#4c78a8"),("balanced","#e15759")]:
            pack=report["learning_summary"][setting]
            x=[float(k) for k in sorted(pack,key=float)]
            v=[pack[str(k)][metric]["mean"] for k in x]
            err=[pack[str(k)][metric]["sd"] for k in x]
            pos.errorbar(x,v,yerr=err,marker="o",capsize=2,color=color,label=setting)
        pos.set(xlabel="Fraction of available TRAIN polymer groups",ylabel=metric,title=title)
        if metric=="R2":pos.axhline(0,color="gray",ls="--",lw=.7)
        pos.legend(fontsize=8)

    ax=axs[1,2]
    labels=["FTIR PCA","Transformer","Combined"]
    corr=report["correlation"]
    names=list(corr)
    maxs=[corr[k]["max_abs_pearson"] for k in names]
    avgs=[corr[k]["mean_abs_pearson"] for k in names]
    ii=np.arange(3)
    ax.bar(ii-.17,maxs,width=.34,label="Max |Pearson r|")
    ax.bar(ii+.17,avgs,width=.34,label="Mean |Pearson r|")
    ax.set(xticks=ii,xticklabels=labels,ylim=(0,1),title="F. Target-correlation overview",
           ylabel="Absolute Pearson correlation (descriptive)")
    ax.legend(fontsize=8)
    probe=report["grouped_linear_probe"]
    brief="Grouped Ridge OOF R2: " + ", ".join(
        f"{short} {probe[key]['R2']['mean']:.2f}" for short,key in
        [("F","FTIR_PCA"),("T","Transformer"),("F+T","FTIR_PCA_plus_Transformer")])
    ax.text(.02,.97,brief,transform=ax.transAxes,va="top",fontsize=7.2,
            bbox={"facecolor":"white","alpha":.9,"edgecolor":"#cccccc"})

    for ax,key,title in zip(axs[2],heatmaps,["G. FTIR PCA + target",
                                            "H. Transformer + target",
                                            "I. Combined features + target"]):
        mat=heatmaps[key]["matrix"]
        names=heatmaps[key]["labels"]
        im=ax.imshow(mat,cmap="RdBu_r",vmin=-1,vmax=1,interpolation="nearest")
        ax.set(xticks=np.arange(len(names)),yticks=np.arange(len(names)),
               xticklabels=names,yticklabels=names,title=title)
        ax.tick_params(axis="x",labelrotation=90,labelsize=7)
        ax.tick_params(axis="y",labelsize=7)
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
    fig.suptitle(f"2_spec_14 | Low-{report['target']} failure audit | "
                 f"{report['n_polymers']} polymers | {len(report['seeds'])} seeds | strict grouped CV",
                 fontsize=15)
    fig.savefig(path,dpi=190)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",choices=["CO2","H2","N2","O2","CH4","He"],default="CO2")
    p.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--iterations",type=int,default=400)
    p.add_argument("--depth",type=int,default=6)
    p.add_argument("--cb-learning-rate",type=float,default=.05)
    p.add_argument("--l2",type=float,default=5.)
    p.add_argument("--ftir-dim",type=int,default=24)
    p.add_argument("--heatmap-top",type=int,default=12)
    p.add_argument("--ridge-alpha",type=float,default=100.)
    p.add_argument("--bin-width",type=float,default=.5)
    p.add_argument("--learning-fractions",nargs="+",type=float,default=[.2,.4,.6,.8,1.])
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    p.add_argument("--checkpoint",default=None)
    p.add_argument("--input-dir",default=None)
    p.add_argument("--output-dir",default=None)
    args=p.parse_args()
    if args.folds<2 or min(args.iterations,args.depth,args.ftir_dim,args.heatmap_top,
                            args.threads,args.batch_size)<1 or args.bin_width<=0:
        p.error("Invalid positive hyperparameters")
    if not args.seeds or len(set(args.seeds))!=len(args.seeds):
        p.error("Seeds must be nonempty and unique")
    if not args.learning_fractions or any(not (0<f<=1) for f in args.learning_fractions):
        p.error("Learning fractions must be in (0,1]")

    root=Path(__file__).resolve().parent
    base=import_stage3(root/"2_spec_3_polymer_rep_fusion.py")
    source=base.find_dataset(root,args.input_dir)
    ckpt=(Path(args.checkpoint).expanduser().resolve() if args.checkpoint else
          root/"weight/1r_a_polymer_encoder.pt")
    if not ckpt.is_file():raise FileNotFoundError(f"Missing pretrained checkpoint: {ckpt}")
    device="cuda" if args.device=="auto" and torch.cuda.is_available() else args.device
    if device=="auto":device="cpu"
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu")
    meta=base.prepare_table(source,args.target)
    before=len(meta)
    meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    x=np.asarray(base.spectral_matrix(source,meta),float)
    z,teacher_audit=base.tensor_embeddings(root,meta,ckpt,device,args.batch_size,"indexed")
    z=np.asarray(z,float)
    raw_y=meta[base.TARGETS[args.target]].to_numpy(float)
    if np.any(raw_y<=0):raise ValueError("Raw permeability must be positive for log10 comparison")
    log_y=np.log10(raw_y)
    groups=meta.Item.to_numpy(dtype=int)
    if not all(np.isfinite(a).all() for a in [x,z,raw_y,log_y]):
        raise ValueError("Nonfinite data")
    med,sizes=unique_polymer_table(groups,log_y)
    threshold=float(np.median(med))
    low_ids=med.index[med<threshold].to_numpy()
    high_ids=med.index[med>=threshold].to_numpy()
    if min(len(low_ids),len(high_ids))<args.folds:
        raise ValueError("Insufficient low/high polymer groups for stratified CV")
    group_side=pd.Series(np.where(med<threshold,"low","high"),index=med.index)
    row_side=group_side.loc[groups].to_numpy()
    distribution=build_distribution(log_y,groups,threshold,args.bin_width)
    corr,heatmaps=correlations(x,z,log_y,raw_y,args)
    probe=grouped_linear_probe(x,z,log_y,groups,args,threshold)

    balanced_runs=[];transform_runs=[];learning_runs=[];fold_audit=[]
    fraction_keys=sorted(set(float(f) for f in args.learning_fractions)|{1.})
    for seed in args.seeds:
        for fold,(tr,te) in enumerate(stratified_group_folds(groups,log_y,seed,args.folds,threshold)):
            fit_seed=int(seed*10007+fold*103)
            rng=np.random.default_rng(fit_seed)
            train_groups=np.unique(groups[tr])
            train_counts={"low":int(np.sum(med.loc[train_groups]<threshold)),
                          "high":int(np.sum(med.loc[train_groups]>=threshold))}
            test_counts={"low":int(np.sum(med.loc[np.unique(groups[te])]<threshold)),
                         "high":int(np.sum(med.loc[np.unique(groups[te])]>=threshold))}
            fold_audit.append({"seed":seed,"fold":fold,"train_rows":len(tr),"test_rows":len(te),
                               "train_polymer_counts":train_counts,"test_polymer_counts":test_counts,
                               "shared_polymers":int(np.intersect1d(groups[tr],groups[te]).size)})

            a,b=fold_features(x,z,tr,te,args.ftir_dim,fit_seed)
            # Original Stage13 analogue: full TRAIN fold, exactly the same features.
            pred_log=cat_predict(a,b,log_y[tr],fit_seed,args)
            pred_raw=cat_predict(a,b,raw_y[tr],fit_seed,args)
            pred_raw_log=np.log10(np.maximum(pred_raw,np.finfo(float).tiny))
            for transform,pred_log_eval,pred_raw_eval in [
                ("log10",pred_log,10**np.clip(pred_log,-300,300)),
                ("raw",pred_raw_log,pred_raw)]:
                transform_runs.append({"seed":seed,"fold":fold,"transform":transform,
                    "MAE_log10":float(mean_absolute_error(log_y[te],pred_log_eval)),
                    "RMSE_log10":float(np.sqrt(mean_squared_error(log_y[te],pred_log_eval))),
                    "R2_log10":float(r2_score(log_y[te],pred_log_eval)),
                    "MAE_raw":float(mean_absolute_error(raw_y[te],pred_raw_eval)),
                    "RMSE_raw":float(np.sqrt(mean_squared_error(raw_y[te],pred_raw_eval))),
                    "nonpositive_raw_predictions":int(np.sum(pred_raw<=0)) if transform=="raw" else 0})

            matched=pick_balanced_groups(train_groups,med,threshold,rng,1.)
            balanced_tr=tr[np.isin(groups[tr],matched)]
            a_eq,b_eq=fold_features(x,z,balanced_tr,te,args.ftir_dim,fit_seed+1)
            pred_bal=cat_predict(a_eq,b_eq,log_y[balanced_tr],fit_seed+1,args)
            for setting,pred in [("natural_train",pred_log),("balanced_train",pred_bal)]:
                for side in ("low","high"):
                    selection=(row_side[te]==side)
                    score=metrics(log_y[te][selection],pred[selection])
                    # One polymer contributes equally regardless of its # FTIR replicates.
                    df=pd.DataFrame({"group":groups[te][selection],
                                     "error":abs(log_y[te][selection]-pred[selection])})
                    score["polymer_macro_MAE"]=float(df.groupby("group").error.mean().mean())
                    balanced_runs.append({"seed":seed,"fold":fold,"setting":setting,
                                          "side":side,**score,
                                          "n_train_polymers":int(len(np.unique(groups[balanced_tr]))
                                              if setting=="balanced_train" else len(train_groups))})

            # Group-level learning curve: no training/test polymer overlap;
            # balanced fraction also equalizes the two sides within TRAIN.
            for setting in ("natural","balanced"):
                for fraction in fraction_keys:
                    if setting=="balanced":
                        chosen=pick_balanced_groups(train_groups,med,threshold,
                                                     np.random.default_rng(fit_seed+int(fraction*1000)+77),fraction)
                    else:
                        n=max(4,int(round(fraction*len(train_groups))))
                        n=min(n,len(train_groups))
                        chosen=np.random.default_rng(fit_seed+int(fraction*1000)+33).choice(
                            train_groups,n,replace=False)
                    part=tr[np.isin(groups[tr],chosen)]
                    if len(part)<max(6,args.ftir_dim+1):
                        # PCA automatically shrinks for short training folds.
                        pass
                    f_tr,f_te=fold_features(x,z,part,te,args.ftir_dim,fit_seed+len(part))
                    output=cat_predict(f_tr,f_te,log_y[part],fit_seed+len(part),args)
                    met=metrics(log_y[te],output)
                    learning_runs.append({"setting":setting,"fraction":fraction,"seed":seed,
                        "fold":fold,"n_train_polymers":int(len(chosen)),
                        "n_train_spectra":int(len(part)),**met})

    def nested_summary(rows,category,subcat,fields):
        out={}
        for c in sorted({r[category] for r in rows}):
            out[str(c)]={}
            for s in sorted({r[subcat] for r in rows if r[category]==c}):
                selected=[r for r in rows if r[category]==c and r[subcat]==s]
                out[str(c)][str(s)]={f:mean_sd([r[f] for r in selected]) for f in fields}
        return out
    balanced_summary=nested_summary(balanced_runs,"setting","side",
                                    ["R2","MAE","RMSE","polymer_macro_MAE"])
    transform_summary={k:{m:mean_sd([r[m] for r in transform_runs if r["transform"]==k])
                           for m in ("R2_log10","MAE_log10","RMSE_log10","MAE_raw","RMSE_raw")}
                       for k in ("log10","raw")}
    learning_summary=nested_summary(learning_runs,"setting","fraction",["R2","MAE","RMSE"])
    report={"stage":"2_spec_14_low_co2_failure_audit","target":args.target,
        "n_spectra":len(log_y),"n_polymers":len(med),"seeds":args.seeds,
        "data_path":str(source),"checkpoint":str(ckpt),"stage1_audit":teacher_audit,
        "excluded_missing_smiles":before-len(meta),"threshold_log10":threshold,
        "threshold_raw":float(10**threshold),"low_definition":
            "Polymer median(log10 target) < median across polymer medians; test membership fixed by unique polymer",
        "group_counts":{"low":len(low_ids),"high":len(high_ids)},
        "row_counts":{"low":int((row_side=="low").sum()),
                      "high":int((row_side=="high").sum())},
        "log10_target_summary":{"min":float(log_y.min()),"max":float(log_y.max()),
            "mean":float(log_y.mean()),"median":float(np.median(log_y)),
            "std":float(log_y.std(ddof=1)),"quantiles":{
                str(q):float(np.quantile(log_y,q)) for q in [.01,.05,.1,.25,.5,.75,.9,.95,.99]}},
        "distribution_bins":distribution,"balanced_summary":balanced_summary,
        "balanced_runs":balanced_runs,"transform_summary":transform_summary,
        "transform_runs":transform_runs,"learning_summary":learning_summary,
        "learning_runs":learning_runs,"correlation":corr,
        "grouped_linear_probe":probe,"fold_audit":fold_audit,
        "settings":{"iterations":args.iterations,"depth":args.depth,
            "cb_learning_rate":args.cb_learning_rate,"ftir_dim":args.ftir_dim,
            "heatmap_top":args.heatmap_top,"ridge_alpha":args.ridge_alpha,
            "learning_fractions":fraction_keys,
            "bin_width":args.bin_width,"device":device,"threads":args.threads},
        "warnings":[
            "All predictive comparisons use strict unseen-polymer held-out folds; the split is stratified at the polymer-median target level.",
            "Stage14 uses its own stratified GROUP CV, not the identical fold assignments of Stage13; compare cautiously.",
            "Equal counts means equal unique polymer groups in TRAIN, not equal FTIR replicate rows; rows per polymer can vary.",
            "Low/high conditional R2 uses subgroup variance and can be negative even if global R2 is positive; compare MAE and polymer-macro MAE.",
            "Raw-trained predictions <= 0 are clipped to machine tiny only for log10 scoring; inspect nonpositive_raw_predictions.",
            "Raw-scale RMSE/MAE and log-scale RMSE/MAE are different objectives; cross-compare only on the same evaluation scale.",
            "Learning curves are held-out test scores; subsets are sampled per fraction, not necessarily nested.",
            "Correlation matrices are exploratory in-sample Pearson coefficients; selecting top features with target uses labels and MUST NOT be fed into predictive evaluation.",
            "Stage1 pretraining overlap with evaluation polymers has not been independently audited."]}
    dest=(Path(args.output_dir).expanduser().resolve() if args.output_dir else root/"stage2_spec_14_outputs")
    dest.mkdir(parents=True,exist_ok=True)
    stem=f"2_spec_14_{args.target.lower()}_low_permeability_audit"
    js=dest/(stem+".json");png=dest/(stem+".png")
    js.write_text(json.dumps(report,indent=2,ensure_ascii=False,default=convert),encoding="utf-8")
    plot_output(png,report,heatmaps)
    print(json.dumps({"json":str(js),"png":str(png),
        "summary":{"log_MAE":transform_summary["log10"]["MAE_log10"]["mean"],
                   "raw_trained_log_MAE":transform_summary["raw"]["MAE_log10"]["mean"]}},
        ensure_ascii=False))


if __name__=="__main__":
    main()
