"""Stage 2 spec-10 | Structure-to-FTIR pretraining identifiability audit.

Workflow (all outer splits by polymer; NO CO2 labels used in spectral mapping):
  frozen Stage1 WPSMILES Transformer -> polymer embedding -> spectral PCA scores
  Fit Ridge alignment on outer-TRAIN polymer centroids only.
  Compare real, Morgan, shuffled and random alignment on held-out polymers.
  Freeze alignments, evaluate CO2 with limited labeled TRAIN polymers.

Only two outputs: stage2_spec_10_outputs/2_spec_10_co2_*.json and *.png.

PowerShell one line:
python 2_spec_10_spectral_pretraining_identifiability.py --target CO2 --seeds 40 42 123 2025 2026 --iterations 400 --bootstrap 2000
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
from catboost import CatBoostRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


MODELS = {
    "M0_FTIR": "FTIR",
    "M1_FTIR_MORGAN": "FTIR+Morgan",
    "M2_FTIR_POLY": "FTIR+Stage1",
    "M3_FTIR_REAL_MAP": "FTIR+Real-map",
    "M4_FTIR_SHUFFLED_MAP": "FTIR+Shuffle-map",
    "M5_FTIR_MORGAN_MAP": "FTIR+Morgan-map",
    "M6_MAP_ONLY": "Real-map only",
    "M7_FTIR_RANDOM_MAP": "FTIR+Random-map",
}


def load_stage3(root):
    path = root / "2_spec_3_polymer_rep_fusion.py"
    if not path.exists():
        raise FileNotFoundError(f"Required Stage3 loader missing: {path}")
    spec = importlib.util.spec_from_file_location("spec10_stage3", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cap_pca_fit(train, dim, seed):
    n = min(int(dim), len(train)-1, train.shape[1])
    if n < 1:
        raise ValueError("PCA needs at least two train samples")
    return PCA(n_components=n, svd_solver="randomized", random_state=seed).fit(train)


def scale_pair(a, b):
    scaler = StandardScaler().fit(a)
    return scaler.transform(a), scaler.transform(b)


def group_centroids(x, z, groups):
    unique = np.unique(groups)
    return (np.stack([x[groups == g].mean(axis=0) for g in unique]),
            np.stack([z[groups == g].mean(axis=0) for g in unique]), unique)


class Alignment:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, z, target, groups, mode, seed):
        zc, tc, _ = group_centroids(z, target, groups)
        rng = np.random.default_rng(seed)
        if mode == "shuffled":
            # Shuffle polymer correspondence, never permute sample-level replicates.
            tc = tc[rng.permutation(len(tc))]
        self.in_scaler = StandardScaler().fit(zc)
        self.out_scaler = StandardScaler().fit(tc)
        self.model = Ridge(alpha=self.alpha).fit(
            self.in_scaler.transform(zc), self.out_scaler.transform(tc))
        return self

    def predict(self, z):
        p = self.model.predict(self.in_scaler.transform(z))
        return self.out_scaler.inverse_transform(p)


def inner_splits(groups, seed, n_folds):
    unique = np.unique(groups)
    n_folds = min(n_folds, len(unique))
    if n_folds < 2:
        raise ValueError("Inner alignment requires at least two train polymers")
    for a, b in KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(unique):
        train = np.flatnonzero(np.isin(groups, unique[a]))
        test = np.flatnonzero(np.isin(groups, unique[b]))
        yield train, test


def crossfit_alignment(train_z, train_t, train_groups, test_z,
                       alpha, n_folds, seed, mode):
    # Train-side mapping is cross-fitted across polymers. The held-out mapping
    # is trained on ALL outer-training polymers; neither uses permeability labels.
    oof = np.full((len(train_z), train_t.shape[1]), np.nan)
    for j, (a, b) in enumerate(inner_splits(train_groups, seed, n_folds)):
        m = Alignment(alpha).fit(train_z[a], train_t[a], train_groups[a],
                                 mode=mode, seed=seed + 101*j)
        oof[b] = m.predict(train_z[b])
    full = Alignment(alpha).fit(train_z, train_t, train_groups,
                                mode=mode, seed=seed + 4001)
    held = full.predict(test_z)
    if not np.isfinite(oof).all() or not np.isfinite(held).all():
        raise RuntimeError("Alignment generated nonfinite outputs")
    return oof, held


def align_metrics(pred, truth, groups):
    pc, tc, _ = group_centroids(pred, truth, groups)
    delta = np.linalg.norm(pc - tc, axis=1)
    numerator = np.sum(pc*tc, axis=1)
    cosine = numerator / (np.linalg.norm(pc, axis=1)*np.linalg.norm(tc, axis=1)+1e-12)
    return {"centroid_MAE": float(np.abs(pc-tc).mean()),
            "centroid_R2": float(r2_score(tc, pc, multioutput="variance_weighted")),
            "centroid_cosine": float(cosine.mean()),
            "centroid_RMSE_norm": float(np.sqrt(np.mean(delta**2))),
            "n_heldout_polymers": len(np.unique(groups))}


def cb_predict(a, b, y, iterations, seed):
    m = CatBoostRegressor(iterations=iterations, depth=6, learning_rate=.05,
                          l2_leaf_reg=5, loss_function="RMSE", random_seed=seed,
                          thread_count=4, verbose=False, allow_writing_files=False)
    m.fit(a, y)
    return np.asarray(m.predict(b), dtype=float)


def metric(y, p, groups):
    err = np.abs(y-p)
    gerr = pd.Series(err).groupby(groups).mean()
    return {"R2": float(r2_score(y,p)),
            "MAE": float(mean_absolute_error(y,p)),
            "RMSE": float(np.sqrt(mean_squared_error(y,p))),
            "polymer_macro_MAE": float(gerr.mean())}


def run(stage3, x, z, fp, random_rep, y, groups, args):
    all_runs, all_alignment, fold_meta = [], [], []
    main_predictions = {s: {k: np.full(len(y), np.nan) for k in MODELS}
                        for s in args.seeds}
    label_counts = sorted(set(int(v) for v in args.label_counts if v > 0))
    # Each (seed, fold) uses the SAME selected train polymers for all methods.
    for seed in args.seeds:
        for fold, (tr, te) in enumerate(stage3.splits(groups, seed)):
            tg, vg = groups[tr], groups[te]
            if len(np.intersect1d(np.unique(tg), np.unique(vg))):
                raise AssertionError("Group leakage in outer split")

            # Spectral representation and all scalers are outer-TRAIN-only.
            xpca = cap_pca_fit(x[tr], args.ftir_dim, seed + fold)
            xtr, xte = xpca.transform(x[tr]), xpca.transform(x[te])
            zpca = cap_pca_fit(z[tr], args.poly_dim, seed + fold)
            ztr, zte = zpca.transform(z[tr]), zpca.transform(z[te])
            fpca = cap_pca_fit(fp[tr], args.morgan_dim, seed + fold)
            ftr, fte = fpca.transform(fp[tr]), fpca.transform(fp[te])
            # This is a polymer-ID-consistent random teacher, not random per row.
            rpca = cap_pca_fit(random_rep[tr], args.poly_dim, seed + fold)
            randtr, randte = rpca.transform(random_rep[tr]), rpca.transform(random_rep[te])

            # Full-training polymer-centroid spectrum defines the teacher.
            real_tr, real_te = crossfit_alignment(ztr, xtr, tg, zte,
                args.alpha, args.inner_folds, seed + fold*107, "real")
            shuf_tr, shuf_te = crossfit_alignment(ztr, xtr, tg, zte,
                args.alpha, args.inner_folds, seed + fold*107, "shuffled")
            morg_tr, morg_te = crossfit_alignment(ftr, xtr, tg, fte,
                args.alpha, args.inner_folds, seed + fold*107, "real")
            rnd_tr, rnd_te = crossfit_alignment(randtr, xtr, tg, randte,
                args.alpha, args.inner_folds, seed + fold*107, "real")

            # Shared preprocessing of real/morgan/shuffle embedding projections.
            real_tr, real_te = scale_pair(real_tr, real_te)
            shuf_tr, shuf_te = scale_pair(shuf_tr, shuf_te)
            morg_tr, morg_te = scale_pair(morg_tr, morg_te)
            rnd_tr, rnd_te = scale_pair(rnd_tr, rnd_te)

            # Held-out alignment scores should use *unscaled* target-space predictions:
            raw_real = Alignment(args.alpha).fit(ztr, xtr, tg, "real", seed).predict(zte)
            raw_shuf = Alignment(args.alpha).fit(ztr, xtr, tg, "shuffled", seed).predict(zte)
            raw_morg = Alignment(args.alpha).fit(ftr, xtr, tg, "real", seed).predict(fte)
            raw_rnd = Alignment(args.alpha).fit(randtr, xtr, tg, "real", seed).predict(randte)
            global_mean = np.broadcast_to(xtr.mean(axis=0), xte.shape)
            for name, p in (("Real-Transformer",raw_real), ("Shuffled-Transformer",raw_shuf),
                            ("Morgan",raw_morg), ("Random-embedding",raw_rnd),
                            ("Mean",global_mean)):
                all_alignment.append({"seed":seed,"fold":fold,"method":name,
                                      **align_metrics(p, xte, vg)})

            matrices = {
                "M0_FTIR": (xtr,xte),
                "M1_FTIR_MORGAN": (np.column_stack((xtr,ftr)),np.column_stack((xte,fte))),
                "M2_FTIR_POLY": (np.column_stack((xtr,ztr)),np.column_stack((xte,zte))),
                "M3_FTIR_REAL_MAP": (np.column_stack((xtr,real_tr)),np.column_stack((xte,real_te))),
                "M4_FTIR_SHUFFLED_MAP": (np.column_stack((xtr,shuf_tr)),np.column_stack((xte,shuf_te))),
                "M5_FTIR_MORGAN_MAP": (np.column_stack((xtr,morg_tr)),np.column_stack((xte,morg_te))),
                "M6_MAP_ONLY": (real_tr,real_te),
                "M7_FTIR_RANDOM_MAP": (np.column_stack((xtr,rnd_tr)),
                                        np.column_stack((xte,rnd_te))),
            }
            train_polymers = np.unique(tg)
            # Label-scarcity curve: all unlabeled outer-TRAIN spectra available
            # for pretraining, but CO2 labels restricted to the selected groups.
            ordered = np.random.default_rng(seed*1009 + fold*73).permutation(train_polymers)
            requested = label_counts + [len(train_polymers)]
            actual_counts = sorted(set(min(v,len(train_polymers)) for v in requested))
            fold_meta.append({"seed":seed,"fold":fold,"n_train":len(tr),
                              "n_test":len(te),"n_train_polymers":len(train_polymers),
                              "n_test_polymers":len(np.unique(vg)),
                              "label_counts":actual_counts,
                              "spectral_PCA_dim":xtr.shape[1],
                              "stage1_PCA_dim":ztr.shape[1]})
            for n in actual_counts:
                chosen = ordered[:n]
                labeled = np.isin(tg,chosen)
                # Deterministic nested subsets enable interpretable curves.
                # All seven models for the complete-label benchmark. For label
                # scarcity, focus on the four essential baselines to save CPU.
                selected_models=(list(matrices) if n == len(train_polymers)
                                 else ["M0_FTIR","M1_FTIR_MORGAN",
                                       "M2_FTIR_POLY","M3_FTIR_REAL_MAP"])
                for name in selected_models:
                    a,b=matrices[name]
                    pred = cb_predict(a[labeled],b,y[tr][labeled],args.iterations,seed)
                    row = {"seed":seed,"fold":fold,"labeled_polymers":int(n),
                           "n_labeled_spectra":int(labeled.sum()),"model":name,
                           **metric(y[te],pred,vg)}
                    all_runs.append(row)
                    if n == len(train_polymers):
                        main_predictions[seed][name][te] = pred
    for seed in args.seeds:
        for name, p in main_predictions[seed].items():
            if not np.isfinite(p).all():
                raise RuntimeError(f"Incomplete full-label OOF: {seed}/{name}")
    return all_runs, all_alignment, fold_meta, main_predictions


def bootstrap(y, groups, prediction, seeds, repeats, seed):
    unique = np.unique(groups)
    per_model = {}
    for model in MODELS:
        per_seed = []
        for s in seeds:
            err = np.abs(y-prediction[s][model])
            per_seed.append(pd.Series(err).groupby(groups).mean().reindex(unique).to_numpy())
        per_model[model] = np.mean(per_seed,axis=0)
    pairs = [("real_map_vs_ftir","M3_FTIR_REAL_MAP","M0_FTIR"),
             ("real_map_vs_shuffled","M3_FTIR_REAL_MAP","M4_FTIR_SHUFFLED_MAP"),
             ("real_map_vs_morgan_map","M3_FTIR_REAL_MAP","M5_FTIR_MORGAN_MAP"),
             ("real_map_vs_random_map","M3_FTIR_REAL_MAP","M7_FTIR_RANDOM_MAP"),
             ("real_map_vs_ftir_morgan","M3_FTIR_REAL_MAP","M1_FTIR_MORGAN"),
             ("stage1_vs_ftir_morgan","M2_FTIR_POLY","M1_FTIR_MORGAN")]
    idx = np.random.default_rng(seed).integers(0,len(unique),(repeats,len(unique)))
    result = {}
    for title,a,b in pairs:
        diff = per_model[b]-per_model[a]
        sample = diff[idx].mean(axis=1)
        result[title]={"candidate":a,"reference":b,
                       "macro_MAE_improvement":float(diff.mean()),
                       "ci95":np.quantile(sample,[.025,.975]).tolist(),
                       "bootstrap_fraction_positive":float((sample>0).mean())}
    return result


def aggregate(rows, fields, group_fields):
    data = {}
    for item in rows:
        key = tuple(item[k] for k in group_fields)
        data.setdefault(key,[]).append(item)
    result=[]
    for key, sub in sorted(data.items(),key=lambda e:str(e[0])):
        row = dict(zip(group_fields,key))
        for field in fields:
            vals = np.array([v[field] for v in sub],dtype=float)
            row[field] = {"mean":float(vals.mean()),
                          "sd":float(vals.std(ddof=1)) if len(vals)>1 else 0.,
                          "n":len(vals)}
        result.append(row)
    return result


def plot(path,report,y,predictions):
    plt.rcParams.update({"font.size":10,"axes.titlesize":11})
    fig, ax=plt.subplots(2,3,figsize=(19.5,10.5),constrained_layout=True)
    colors=plt.get_cmap("tab10")
    models=list(MODELS)
    full=report["full_label_summary"]
    lookup={r["model"]:r for r in full}
    for a,field,title in ((ax[0,0],"R2","A. Strict unseen-polymer R²"),
                          (ax[0,1],"MAE","B. Strict unseen-polymer MAE")):
        means=[lookup[m][field]["mean"] for m in models]
        stds=[lookup[m][field]["sd"] for m in models]
        a.bar(np.arange(len(models)),means,color=[colors(i) for i in range(len(models))])
        a.errorbar(np.arange(len(models)),means,yerr=stds,fmt="none",color="black",capsize=3)
        a.set(xticks=np.arange(len(models)),xticklabels=[MODELS[m] for m in models],title=title)
        a.tick_params(axis="x",rotation=30,labelsize=8)

    a=ax[0,2]
    summary={r["method"]:r for r in report["alignment_summary"]}
    names=list(summary)
    means=[summary[k]["centroid_cosine"]["mean"] for k in names]
    sd=[summary[k]["centroid_cosine"]["sd"] for k in names]
    a.bar(np.arange(len(names)),means,color=[colors(i) for i in range(len(names))])
    a.errorbar(np.arange(len(names)),means,yerr=sd,fmt="none",color="black",capsize=3)
    a.axhline(0,ls="--",color="gray")
    a.set(xticks=np.arange(len(names)),xticklabels=names,
          title="C. Held-out polymer centroid cosine")
    a.tick_params(axis="x",rotation=23,labelsize=8)

    a=ax[1,0]
    curves=report["label_curve_summary"]
    label_names=[str(v) for v in report["label_counts_requested"]]+["All"]
    for j,m in enumerate(models[:4]):
        rows=sorted((r for r in curves if r["model"]==m),
                    key=lambda e:label_names.index(e["label_target"]))
        a.errorbar([label_names.index(r["label_target"]) for r in rows],
                   [r["polymer_macro_MAE"]["mean"] for r in rows],
                   yerr=[r["polymer_macro_MAE"]["sd"] for r in rows],
                   label=MODELS[m],marker="o",markersize=3,capsize=2,color=colors(j))
    a.set(xticks=range(len(label_names)),xticklabels=label_names,
          xlabel="Labeled train polymers (All = full outer train)",
          ylabel="Fold polymer-macro MAE",title="D. Label-scarcity learning curve")
    a.legend(fontsize=7,ncol=2)

    a=ax[1,1]
    pairs=report["paired_bootstrap"]
    labels=list(pairs)
    v=[pairs[k]["macro_MAE_improvement"] for k in labels]
    low=[v[i]-pairs[k]["ci95"][0] for i,k in enumerate(labels)]
    high=[pairs[k]["ci95"][1]-v[i] for i,k in enumerate(labels)]
    a.errorbar(range(len(labels)),v,yerr=[low,high],fmt="o",color="teal",capsize=3)
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xticks=range(len(labels)),xticklabels=[l.replace("_"," ") for l in labels],
          title="E. Paired polymer bootstrap (95% CI)",
          ylabel="Macro-MAE gain; positive = better")
    a.tick_params(axis="x",rotation=25,labelsize=7.5)

    a=ax[1,2];s=report["seeds"][0]
    for j,m in enumerate(("M0_FTIR","M1_FTIR_MORGAN","M3_FTIR_REAL_MAP",
                           "M4_FTIR_SHUFFLED_MAP")):
        p=predictions[s][m]
        a.scatter(y,p-y,s=10,alpha=.24,color=colors(j),label=MODELS[m])
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xlabel="Observed log10 permeability",ylabel="OOF residual (pred - actual)",
          title=f"F. Full-label OOF residuals (seed {s})")
    a.legend(fontsize=8)
    fig.suptitle(f"2_spec_10 | Spectral pretraining identifiability | {report['target']} | "
                 f"{report['n_polymers']} polymer groups | {len(report['seeds'])} seeds",fontsize=15)
    fig.savefig(path,dpi=200)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",choices=["CO2","H2","N2","O2","CH4","He"],default="CO2")
    parser.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    parser.add_argument("--iterations",type=int,default=400)
    parser.add_argument("--label-counts",nargs="+",type=int,default=[10,20,40,70])
    parser.add_argument("--ftir-dim",type=int,default=24)
    parser.add_argument("--poly-dim",type=int,default=16)
    parser.add_argument("--morgan-dim",type=int,default=16)
    parser.add_argument("--alpha",type=float,default=10.)
    parser.add_argument("--inner-folds",type=int,default=4)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--bootstrap-seed",type=int,default=20261110)
    parser.add_argument("--input-dir",default=None)
    parser.add_argument("--checkpoint",default=None)
    parser.add_argument("--output-dir",default=None)
    parser.add_argument("--device",choices=["cpu","cuda","auto"],default="cpu")
    parser.add_argument("--batch-size",type=int,default=64)
    args=parser.parse_args()
    if len(args.seeds)<2 or len(args.seeds)!=len(set(args.seeds)):
        parser.error("Provide at least two different seeds")
    if min(args.iterations,args.ftir_dim,args.poly_dim,args.morgan_dim,
           args.inner_folds,args.bootstrap,args.batch_size)<1:
        parser.error("Positive parameters required")
    if args.bootstrap<100:parser.error("Use --bootstrap >=100")
    if not args.label_counts or min(args.label_counts)<2:
        parser.error("Need label counts >=2")
    root=Path(__file__).resolve().parent
    stage3=load_stage3(root)
    source=stage3.find_dataset(root,args.input_dir)
    checkpoint=Path(args.checkpoint).expanduser().resolve() if args.checkpoint else root/"weight/1r_a_polymer_encoder.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing pretrained checkpoint: {checkpoint}")
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/"stage2_spec_10_outputs"
    meta=stage3.prepare_table(source,args.target)
    original=len(meta)
    meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    x=stage3.spectral_matrix(source,meta)
    z,teacher_audit=stage3.tensor_embeddings(root,meta,checkpoint,args.device,args.batch_size,"indexed")
    fp,invalid_fp=stage3.morgan_matrix(meta)
    y=np.log10(meta[stage3.TARGETS[args.target]].to_numpy(dtype=float))
    groups=meta.Item.to_numpy(dtype=int)
    rng=np.random.default_rng(20261110)
    group_ids=np.unique(groups)
    random_lookup={g:rng.standard_normal(z.shape[1]) for g in group_ids}
    random_rep=np.stack([random_lookup[g] for g in groups])
    if not (np.isfinite(x).all() and np.isfinite(z).all() and np.isfinite(fp).all()
            and np.isfinite(y).all()):
        raise ValueError("Input contains nonfinite values; audit source files")
    runs,alignments,folds,predictions=run(stage3,x,z,fp,random_rep,y,groups,args)
    # Full-label results summarized at seed level (OOF), not pooled across folds.
    full=[]
    for seed in args.seeds:
        for model,p in predictions[seed].items():
            full.append({"seed":seed,"model":model,**metric(y,p,groups)})
    full_summary=aggregate(full,["R2","MAE","RMSE","polymer_macro_MAE"],["model"])
    align_summary=aggregate(alignments,["centroid_cosine","centroid_MAE",
         "centroid_R2","centroid_RMSE_norm"],["method"])
    # Separate each requested label budget; note actual counts if budget > train groups.
    curve=[]
    for row in runs:
        # Full outer-training count varies by fold; preserve its meaning as All.
        corresponding=next(f for f in folds if f["seed"]==row["seed"] and f["fold"]==row["fold"])
        label_target = ("All" if row["labeled_polymers"]==corresponding["n_train_polymers"]
                        else str(row["labeled_polymers"]))
        curve.append({**row,"label_target":label_target})
    curve_summary=aggregate(curve,["R2","MAE","RMSE","polymer_macro_MAE"],
                            ["label_target","model"])
    paired=bootstrap(y,groups,predictions,args.seeds,args.bootstrap,args.bootstrap_seed)
    report={"stage":"2_spec_10_spectral_pretraining_identifiability",
      "target":args.target,"n_spectra":len(meta),"n_polymers":int(meta.Item.nunique()),
      "excluded_missing_smiles":original-len(meta),"dataset_root":str(source),
      "checkpoint":str(checkpoint),"teacher_audit":teacher_audit,
      "invalid_morgan_polymer_ids":invalid_fp,"seeds":args.seeds,
      "iterations":args.iterations,"label_counts_requested":args.label_counts,
      "alignment_alpha":args.alpha,"inner_folds":args.inner_folds,
      "FTIR_PCA_dim":args.ftir_dim,"polymer_PCA_dim":args.poly_dim,
      "Morgan_PCA_dim":args.morgan_dim,"bootstrap":args.bootstrap,
      "models":MODELS,"runs":runs,"alignment_folds":alignments,
      "fold_metadata":folds,"full_label_runs":full,
      "full_label_summary":full_summary,"alignment_summary":align_summary,
      "label_curve_summary":curve_summary,"paired_bootstrap":paired,
      "protocol":"Outer grouped 5-fold; all spectral PCA/teacher PCA/scalers/structure-to-spectrum Ridge fitted only on outer-train. Inner group OOF projections for downstream train features. Label-scarcity subsets nested by polymer; unlabeled paired train spectra remain available for pretraining.",
      "warnings":[
        "FTIR spectra here are measured FTIR, not UV-vis; no explicit process or mesostructure labels.",
        "This is a fixed frozen cross-modal linear pretraining probe, not end-to-end neural spectral encoder training.",
        "Pretraining uses all outer-train paired structure/FTIR samples (without gas labels).",
        "Cross-fitted mapped train features and full-train mapped test features may have different noise; controls share this design.",
        "The All learning-curve point denotes the complete outer-train polymer set.",
        "Near-duplicate/overlapping polymers in Stage1 pretraining source are not yet independently audited.",
        "Unseen-polymer test performance MUST NOT be equated to paper random-KFold results.",
        "Repeated CV/bootstrap intervals are descriptive conditional on hyperparameters."],
      "environment":{"python":platform.python_version(),"numpy":np.__version__}}
    out.mkdir(exist_ok=True,parents=True)
    stem=f"2_spec_10_{args.target.lower()}_spectral_pretraining_identifiability"
    output_json=out/(stem+".json")
    output_png=out/(stem+".png")
    output_json.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    plot(output_png,report,y,predictions)
    print(json.dumps({"png":str(output_png),"json":str(output_json),
                      "R2":{r["model"]:round(r["R2"]["mean"],3) for r in full_summary}},ensure_ascii=False))


if __name__=="__main__":
    main()
