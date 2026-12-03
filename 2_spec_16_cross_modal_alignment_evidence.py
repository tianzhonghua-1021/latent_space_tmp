"""Stage16: evidence audit of polymer--FTIR alignment (CPU; one PNG + JSON).

The three *different* levels are:
  1. Identity: held-out-polymer cross-modal retrieval and embedding non-collapse.
  2. Property: strict polymer-GroupKFold performance versus direct concatenation,
     unimodal alternatives, and deliberately mismatched training pairs.
  3. Physical: descriptor/spectral-feature discovery only. No independent
     morphology/free-volume/crystallinity ground truth => NOT VALIDATED.

Compatibility: uses the local project's existing Stage13, Stage11 (revised),
and Stage3 helper modules and weight/1r_a_polymer_encoder.pt. Every PCA,
scaler, contrastive fit and regressor is refit on outer TRAIN polymers only.
The external Stage1 checkpoint is frozen and assumed not trained on Bath pairs.

PowerShell (one line):
python 2_spec_16_cross_modal_alignment_evidence.py --target CO2 --seeds 40 42 123 2025 2026 --epochs 100 --device cpu --threads 4

Outputs (no other files): 2_spec_16_co2_alignment_evidence.png/.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

MODS = {
    "P": "Stage1 only",
    "S": "FTIR PCA only",
    "C": "Direct concat",
    "F": "Aligned fusion",
    "X": "Shuffled-pair fusion",
}


def import_local(path, name):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required local project script: {path}")
    sp = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(module)
    return module


def safe_number(x):
    v = float(x)
    return v if np.isfinite(v) else None


def stat_summary(values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    return {"mean": safe_number(a.mean()) if len(a) else None,
            "sd": safe_number(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "n": int(len(a))}


def cos_matrix(a, b):
    aa = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    bb = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return aa @ bb.T


def mean_by_group(values, groups):
    ids = np.unique(groups)
    return ids, np.stack([values[groups == g].mean(axis=0) for g in ids])


def retrieval(poly, spectra, group, topk=5):
    """One query per unique polymer; candidate FTIR means per polymer.

    Crucial: retrieval candidates are TEST polymers only; no group from the
    contrastive train set is included. Chance top1 is 1 / test group count.
    """
    ids, p = mean_by_group(poly, group)
    _, s = mean_by_group(spectra, group)
    scores = cos_matrix(p, s)
    rank = np.argsort(-scores, axis=1)
    correct = np.arange(len(ids))
    positions = np.array([int(np.flatnonzero(rank[i] == i)[0]) + 1
                          for i in range(len(ids))])
    same = np.diag(scores)
    different = scores[~np.eye(len(ids), dtype=bool)]
    return {"top1": float(np.mean(positions == 1)),
            "top5": float(np.mean(positions <= min(topk, len(ids)))),
            "mrr": float(np.mean(1.0 / positions)),
            "chance_top1": 1.0 / len(ids),
            "cosine_gap": float(same.mean() - different.mean()),
            "matched_mean_cosine": float(same.mean()),
            "mismatched_mean_cosine": float(different.mean()),
            "n_candidate_polymers": int(len(ids)),
            "similarity_matrix": scores}


def spectral_feature_audit(raw_spectra, transformed_poly, y, groups, n_top):
    """Polymer-level descriptive correlations, NOT leakage-safe model features.

    Computed on the whole data *for descriptive discovery only*. All target
    associations must be treated as exploratory (selection bias).
    """
    ids, s = mean_by_group(raw_spectra, groups)
    _, p = mean_by_group(transformed_poly, groups)
    y_g = np.array([np.median(y[groups == g]) for g in ids])
    out = []
    for j in range(s.shape[1]):
        r = spearmanr(s[:, j], y_g).statistic
        if np.isfinite(r):
            out.append({"channel_index": j, "spearman_r": float(r)})
    out.sort(key=lambda item: -abs(item["spearman_r"]))
    pca = PCA(n_components=min(12, len(ids)-1, s.shape[1]), random_state=40)
    spec_pc = pca.fit_transform(StandardScaler().fit_transform(s))
    p_small = PCA(n_components=min(12, len(ids)-1, p.shape[1]),random_state=40).fit_transform(
        StandardScaler().fit_transform(p))
    cross=np.zeros((p_small.shape[1],spec_pc.shape[1]))
    pairs=[]
    for i in range(p_small.shape[1]):
        for j in range(spec_pc.shape[1]):
            v=spearmanr(p_small[:,i],spec_pc[:,j]).statistic
            cross[i,j]=float(v) if np.isfinite(v) else 0.0
            pairs.append({"Transformer_PC":i+1,"FTIR_PC":j+1,
                          "spearman_r":float(cross[i,j])})
    pairs.sort(key=lambda d:-abs(d["spearman_r"]))
    def ranks(x, label):
        r = []
        for j in range(x.shape[1]):
            v = spearmanr(x[:,j], y_g).statistic
            if np.isfinite(v):
                r.append({"feature": f"{label}{j+1}","spearman_r": float(v)})
        return sorted(r,key=lambda a:-abs(a["spearman_r"]))[:n_top]
    # This is a direction-finding audit; explicit physical properties are absent.
    return {"n_polymers":len(ids),"top_raw_FTIR_channels":out[:n_top],
            "top_FTIR_PCs":ranks(spec_pc,"F"),
            "top_Transformer_PCs":ranks(p_small,"T"),
            "top_cross_modal_PC_pairs":pairs[:n_top],
            "cross_modal_PC_correlation_matrix":cross.tolist(),
            "FTIR_PCA_variance_ratio":pca.explained_variance_ratio_.tolist(),
            "spectral_axis_note":"Channel indices are NOT wavenumbers; consult the source spectral-axis metadata.",
            "warning":"Descriptive full-data correlations only; not an independent validation or causal effect."}


def effective_rank(z):
    if len(z)<3:return None
    s = np.linalg.svd(z-z.mean(0),compute_uv=False)**2
    w = s / max(s.sum(),1e-12)
    w = w[w>1e-12]
    return float(np.exp(-(w*np.log(w)).sum())) if len(w) else 0.0


def collapse_audit(z):
    # Unnormalized magnitude is not a collapse criterion for unit embeddings.
    return {"effective_rank":effective_rank(z),
            "mean_dim_std":float(np.std(z,axis=0).mean()),
            "between_polymer_cosine":float(cos_matrix(z,z)[~np.eye(len(z),dtype=bool)].mean())
                if len(z)>1 else None}


def confidence_interval_delta(y, groups, pred_a, pred_b, bootstrap, seed):
    """Paired polymer bootstrap: MAE(B) - MAE(A), positive => A better."""
    ids = np.unique(groups)
    rng = np.random.default_rng(seed)
    group_indices=[np.flatnonzero(groups==g) for g in ids]
    n=len(group_indices)
    vals=[]
    for _ in range(bootstrap):
        chosen=rng.integers(0,n,size=n)
        ix=np.concatenate([group_indices[int(j)] for j in chosen])
        vals.append(np.mean(np.abs(pred_b[ix]-y[ix])) -
                    np.mean(np.abs(pred_a[ix]-y[ix])))
    return {"delta_MAE_B_minus_A":float(np.mean(vals)),
            "CI95":np.percentile(vals,[2.5,97.5]).tolist(),
            "p_bootstrap_nonpositive":float(np.mean(np.asarray(vals)<=0))}


def pooled_seed_bootstrap(y, groups, prediction_by_seed, first, second, seeds, n, rngseed):
    """Sample polymer IDs once per replicate, then average paired seed deltas.

    This preserves dependence between seeds evaluated on the *same* polymers.
    """
    unique=np.unique(groups)
    ix_by_group=[np.flatnonzero(groups==g) for g in unique]
    rg=np.random.default_rng(rngseed)
    samples=[]
    for _ in range(n):
        sampled=rg.integers(0,len(unique),len(unique))
        idx=np.concatenate([ix_by_group[int(j)] for j in sampled])
        seed_deltas=[float(np.mean(np.abs(prediction_by_seed[s][second][idx]-y[idx]))-
                           np.mean(np.abs(prediction_by_seed[s][first][idx]-y[idx])))
                     for s in seeds]
        samples.append(np.mean(seed_deltas))
    return {"model_A":first,"model_B":second,
            "delta_MAE_B_minus_A":float(np.mean(samples)),
            "CI95":np.percentile(samples,[2.5,97.5]).tolist(),
            "p_bootstrap_nonpositive":float(np.mean(np.asarray(samples)<=0)),
            "method":"paired polymer-level bootstrap, same resampled groups across all seeds"}


def prepare_fold(stage13, x, z, tr, te, seed, ftir_dim, poly_dim):
    a,b,_=stage13.pca_fold(x[tr],x[te],ftir_dim,seed)
    u,v,_=stage13.pca_fold(z[tr],z[te],poly_dim,seed)
    # Standardized PCA representations are learned entirely on train fold.
    return a,b,u,v


def train_one(fusion, p, s, groups, args, seed, shuffle):
    return fusion.train_encoders(p,s,groups,args,seed,"cpu",shuffle)


def metrics(stage13,y,p,groups):
    return stage13.scores(y,p,groups)


def interpret(report, threshold):
    r=report["identity_summary"]
    advantage=r["aligned_top1_minus_chance"]["mean"]
    gap=r["aligned_cosine_gap"]["mean"]
    null_top1=r["shuffled_top1"]["mean"]
    delta=r["property_comparisons"]["aligned_vs_concat"]["delta_MAE_B_minus_A"]
    ci=r["property_comparisons"]["aligned_vs_concat"]["CI95"]
    e=report["collapse_summary"]
    no_collapse=e["poly_effective_rank"]["mean"]>threshold and e["spec_effective_rank"]["mean"]>threshold
    identity=bool(advantage>0 and gap>0 and no_collapse and
                  r["aligned_top1"]["mean"]>null_top1)
    control_ci=r["property_comparisons"]["aligned_vs_shuffled"]["CI95"]
    property_gain=bool(ci[0]>0 and delta>0 and control_ci[0]>0)
    return {
       "identity_alignment":"supported" if identity else "not_established",
       "identity_requires":"held-out retrieval above chance and shuffled control + positive cosine gap + noncollapsed embeddings",
       "property_alignment_gain":"supported_vs_direct_concat" if property_gain else "not_established",
       "physical_alignment":"not_assessable_without_independent_physical_labels",
       "important":"Loss decreasing, same latent dimension, or improved random-split R2 alone do not demonstrate alignment.",
       "threshold_note":f"Effective-rank screening threshold = {threshold}; diagnostic heuristic, not a hypothesis test."}


def plot(path, report, example, audit):
    fig,axs=plt.subplots(3,3,figsize=(20,15),constrained_layout=True)
    ax=axs.ravel()
    mat=example["similarity_matrix"]
    im=ax[0].imshow(mat,cmap="RdBu_r",vmin=-1,vmax=1,aspect="auto")
    ax[0].set(title="A. Held-out polymer-to-FTIR similarity",xlabel="FTIR polymer index",ylabel="Transformer polymer index")
    fig.colorbar(im,ax=ax[0],fraction=.04)

    df=pd.DataFrame(report["fold_records"])
    top1=df.groupby("type").top1.agg(["mean","std"]).reindex(["aligned","shuffled","chance"])
    ax[1].bar(top1.index,top1["mean"],yerr=top1["std"].fillna(0),color=["#4c78a8","#e15759","gray"],capsize=3)
    ax[1].set(title="B. Unseen-polymer retrieval Recall@1",ylabel="Recall@1")
    ax[1].set_ylim(bottom=0)

    gaps=df.groupby("type").cosine_gap.agg(["mean","std"]).reindex(["aligned","shuffled"])
    ax[2].bar(gaps.index,gaps["mean"],yerr=gaps["std"].fillna(0),capsize=3,color=["#4c78a8","#e15759"])
    ax[2].axhline(0,color="black",lw=.9,ls="--")
    ax[2].set(title="C. Positive minus negative cosine",ylabel="Cosine gap")

    runs=report["property_runs"]
    for j,key,title in [(3,"R2","D. Strict GroupKFold R2"),(4,"MAE","E. Strict GroupKFold MAE")]:
        bars=[stat_summary([v[key] for v in runs if v["model"]==m]) for m in MODS]
        ax[j].bar(range(len(MODS)),[q["mean"] for q in bars],yerr=[q["sd"] for q in bars],capsize=3)
        ax[j].set(xticks=range(len(MODS)),xticklabels=list(MODS),title=title)
        if key=="R2":ax[j].axhline(0,color="gray",ls="--")

    comp=report["identity_summary"]["property_comparisons"]
    names=list(comp)
    vals=[comp[n]["delta_MAE_B_minus_A"] for n in names]
    lowers=[vals[i]-comp[n]["CI95"][0] for i,n in enumerate(names)]
    uppers=[comp[n]["CI95"][1]-vals[i] for i,n in enumerate(names)]
    ax[5].errorbar(vals,range(len(names)),xerr=[lowers,uppers],fmt="o",capsize=3,color="#267c88")
    ax[5].set(yticks=range(len(names)),yticklabels=[n.replace("_"," ") for n in names],title="F. Paired polymer-bootstrap ΔMAE",xlabel="Positive = first model better")
    ax[5].axvline(0,color="gray",ls="--")

    e=report["collapse_summary"]
    vals=[e[k]["mean"] for k in ("poly_effective_rank","spec_effective_rank","fusion_effective_rank")]
    ax[6].bar(["Poly","FTIR","Fusion"],vals,color=["#4c78a8","#f28e2b","#59a14f"])
    ax[6].set(title="G. Embedding effective rank (held-out)",ylabel="Effective rank")

    candidates=(audit["top_FTIR_PCs"][:4]+audit["top_Transformer_PCs"][:4])
    ax[7].barh([d["feature"] for d in candidates][::-1],[d["spearman_r"] for d in candidates][::-1])
    ax[7].set(title="H. Exploratory polymer-level feature associations",xlabel="Spearman r with log10 CO2")
    ax[7].axvline(0,color="gray",lw=.7)

    cross=np.asarray(audit["cross_modal_PC_correlation_matrix"])
    hm=ax[8].imshow(cross,cmap="RdBu_r",vmin=-1,vmax=1,aspect="auto")
    ax[8].set(title="I. Candidate cross-modal PC associations",xlabel="FTIR PCs",ylabel="Transformer PCs",
              xticks=range(cross.shape[1]),xticklabels=np.arange(1,cross.shape[1]+1),
              yticks=range(cross.shape[0]),yticklabels=np.arange(1,cross.shape[0]+1))
    fig.colorbar(hm,ax=ax[8],fraction=.04)
    verdict=report["verdict"]
    fig.suptitle("2_spec_16 | Three-tier cross-modal alignment evidence | " +
                 f"{report['n_polymers']} polymers | {len(report['seeds'])} seeds\n"+
                 f"Identity: {verdict['identity_alignment']}  |  Property gain: {verdict['property_alignment_gain']}  |  Physical: not independently tested",
                 fontsize=14)
    fig.savefig(path,dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",default="CO2")
    p.add_argument("--seeds",nargs="+",type=int,default=[40,42,123,2025,2026])
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--iterations",type=int,default=400)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--device",choices=["cpu"],default="cpu")
    p.add_argument("--ftir-dim",type=int,default=24)
    p.add_argument("--poly-dim",type=int,default=32)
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
    p.add_argument("--log-every",type=int,default=25)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--depth",type=int,default=6)
    p.add_argument("--cb-learning-rate",type=float,default=.05)
    p.add_argument("--l2",type=float,default=5.)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--rank-threshold",type=float,default=2.)
    p.add_argument("--checkpoint",default=None)
    p.add_argument("--input-dir",default=None)
    p.add_argument("--output-dir",default=None)
    a=p.parse_args()
    if len(a.seeds)<2 or min(a.epochs,a.iterations,a.threads,a.bootstrap,a.groups_per_batch)<1:
        p.error("Use >=2 seeds and positive training settings")
    if a.groups_per_batch<2 or a.temperature<=0:
        p.error("Contrastive groups-per-batch must be >=2; temperature >0")
    if min(a.w_pf,a.w_sf,a.w_ps)<0 or a.w_pf+a.w_sf+a.w_ps<=0:
        p.error("Invalid contrastive weights")
    torch.set_num_threads(a.threads)

    root=Path(__file__).resolve().parent
    s13=import_local(root/"2_spec_13_split_protocol_comparison.py","s16_stage13")
    fusion=import_local(root/"2_spec_11_matmcl_inspired_fusion_encoder.py","s16_fusion")
    base=import_local(root/"2_spec_3_polymer_rep_fusion.py","s16_stage3")
    ckpt=Path(a.checkpoint) if a.checkpoint else root/"weight/1r_a_polymer_encoder.pt"
    if not ckpt.is_file():raise FileNotFoundError(f"Stage1 checkpoint missing: {ckpt}")
    src=base.find_dataset(root,a.input_dir)
    meta=base.prepare_table(src,a.target)
    meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    groups=meta.Item.to_numpy(dtype=int)
    y=np.log10(meta[base.TARGETS[a.target]].to_numpy(float))
    if not np.isfinite(y).all():raise ValueError("Targets must be positive finite values")
    x=np.asarray(base.spectral_matrix(src,meta),dtype=float)
    z,teacher_audit=base.tensor_embeddings(root,meta,ckpt,"cpu",a.batch_size,"indexed")
    z=np.asarray(z,dtype=float)
    if not(np.isfinite(x).all() and np.isfinite(z).all()):raise ValueError("Nonfinite spectral or Stage1 feature")
    folds=[]; retrieval_records=[]; collapse_rows=[]; run_rows=[]
    pred={seed:{m:np.full(len(y),np.nan) for m in MODS} for seed in a.seeds}
    example=None
    for seed in a.seeds:
        for k,(tr,te) in enumerate(s13.split_indices(base,groups,seed,"strict")):
            if np.intersect1d(groups[tr],groups[te]).size:
                raise AssertionError("Held-out polymer leakage in strict CV")
            aa,bb,pp,qq=prepare_fold(s13,x,z,tr,te,seed+k,a.ftir_dim,a.poly_dim)
            net,hist=train_one(fusion,pp,aa,groups[tr],a,seed*10007+k*103,False)
            net_shuffle,hist_shuf=train_one(fusion,pp,aa,groups[tr],a,seed*10007+k*103+19,True)
            ptr, str_, ftr=fusion.representations(net,pp,aa,"cpu",a.batch_size)
            pte, ste, fte=fusion.representations(net,qq,bb,"cpu",a.batch_size)
            _,_, shtr=fusion.representations(net_shuffle,pp,aa,"cpu",a.batch_size)
            psh,ssh,shte=fusion.representations(net_shuffle,qq,bb,"cpu",a.batch_size)
            matched=retrieval(pte,ste,groups[te]); null=retrieval(psh,ssh,groups[te])
            if example is None:
                example={"similarity_matrix":matched["similarity_matrix"]}
            for label,rr in (("aligned",matched),("shuffled",null)):
                retrieval_records.append({"seed":seed,"fold":k,"type":label,
                    **{key:val for key,val in rr.items() if key!="similarity_matrix"}})
            retrieval_records.append({"seed":seed,"fold":k,"type":"chance",
                                      "top1":matched["chance_top1"],"cosine_gap":0.})
            _,grp_p=mean_by_group(pte,groups[te])
            _,grp_s=mean_by_group(ste,groups[te])
            _,grp_f=mean_by_group(fte,groups[te])
            collapse_rows.append({"seed":seed,"fold":k,
                "poly_effective_rank":effective_rank(grp_p),
                "spec_effective_rank":effective_rank(grp_s),
                "fusion_effective_rank":effective_rank(grp_f),
                "poly_mean_dim_std":float(grp_p.std(axis=0).mean()),
                "spec_mean_dim_std":float(grp_s.std(axis=0).mean())})
            matrices={
                "P":(pp,qq),"S":(aa,bb),
                "C":(np.column_stack((pp,aa)),np.column_stack((qq,bb))),
                "F":(ftr,fte),"X":(shtr,shte),
            }
            for m,(atr,ate) in matrices.items():
                prediction=s13.run_catboost(atr,ate,y[tr],seed*10007+k*103,a)
                pred[seed][m][te]=prediction
            folds.append({"seed":seed,"fold":k,"n_train":len(tr),"n_test":len(te),
                          "n_test_polymer":len(np.unique(groups[te])),
                          "contrastive_loss_final":hist["loss_trace"][-1]["loss"] if hist["loss_trace"] else None,
                          "shuffle_loss_final":hist_shuf["loss_trace"][-1]["loss"] if hist_shuf["loss_trace"] else None})
        for m in MODS:
            if not np.isfinite(pred[seed][m]).all():
                raise RuntimeError(f"Missing OOF predictions for seed={seed},model={m}")
            run_rows.append({"seed":seed,"model":m,**metrics(s13,y,pred[seed][m],groups)})

    full_summary={m:{metric:stat_summary([r[metric] for r in run_rows if r["model"]==m])
                     for metric in ("R2","MAE","RMSE","polymer_macro_MAE")}
                  for m in MODS}
    # Matched paired bootstrap samples *polymers*, with the same sample across seeds.
    comparisons={}
    for name,first,second in [
        ("aligned_vs_concat","F","C"),
        ("aligned_vs_shuffled","F","X"),
        ("aligned_vs_poly_only","F","P"),
        ("aligned_vs_spectrum_only","F","S"),
        ("concat_vs_poly_only","C","P"),
        ("concat_vs_spectrum_only","C","S")]:
        comparisons[name]=pooled_seed_bootstrap(y,groups,pred,first,second,
                                                 a.seeds,a.bootstrap,511)
    sub=pd.DataFrame(retrieval_records)
    aligned=sub.loc[sub.type=="aligned"]
    chance=sub.loc[sub.type=="chance"]
    summary={"aligned_top1":stat_summary(aligned.top1),
             "aligned_top1_minus_chance":stat_summary(aligned.top1.to_numpy()-chance.top1.to_numpy()),
             "aligned_cosine_gap":stat_summary(aligned.cosine_gap),
             "shuffled_top1":stat_summary(sub.loc[sub.type=="shuffled"].top1),
             "shuffled_cosine_gap":stat_summary(sub.loc[sub.type=="shuffled"].cosine_gap),
             "property_comparisons":comparisons}
    collapses={key:stat_summary([r[key] for r in collapse_rows])
               for key in ("poly_effective_rank","spec_effective_rank","fusion_effective_rank",
                           "poly_mean_dim_std","spec_mean_dim_std")}
    audit=spectral_feature_audit(x,z,y,groups,10)
    counts=pd.Series(groups).value_counts().to_numpy()
    report={"stage":"2_spec_16_cross_modal_alignment_evidence","target":a.target,
        "n_spectra":int(len(y)),"n_polymers":int(len(np.unique(groups))),
        "seeds":a.seeds,"n_folds_per_seed":5,"model_legend":MODS,
        "identity_summary":summary,"collapse_summary":collapses,
        "physical_proxy_discovery":audit,"full_property_summary":full_summary,
        "property_runs":run_rows,"fold_records":retrieval_records,
        "training_fold_audit":folds,"collapse_fold_audit":collapse_rows,
        "polymer_counts":counts.tolist(),
        "pretrained_stage1_audit":teacher_audit,
        "methodology":{"split":"Strict unseen-polymer 5-fold CV",
            "fit_on_train_only":["FTIR PCA","Transformer PCA","scalers","contrastive encoders","CatBoost"],
            "external_stage1_checkpoint":str(ckpt),
            "identity_eval":"Among held-out polymer FTIR means; one query per polymer",
            "shuffled_control":"Contrastive training with permuted polymer-to-FTIR pairing; downstream original test inputs",
            "target_feature_exploration":"Descriptive full-data polymer-level Spearman; not used for training",
            "physical_limit":"No free-volume, crystallinity, morphology labels in this dataset; no independent physical alignment conclusion"},
        "predictions_first_seed":{m:pred[a.seeds[0]][m].tolist() for m in MODS},
        "true_log10":y.tolist(),"polymer_ids":groups.tolist()}
    report["verdict"]=interpret(report,a.rank_threshold)
    out=Path(a.output_dir) if a.output_dir else root
    out.mkdir(parents=True,exist_ok=True)
    prefix=f"2_spec_16_{a.target.lower()}_alignment_evidence"
    png=out/f"{prefix}.png"; js=out/f"{prefix}.json"
    plot(png,report,example,audit)
    with js.open("w",encoding="utf-8") as f:
        json.dump(report,f,indent=2,ensure_ascii=False,default=lambda v: v.item() if isinstance(v,np.generic) else str(v))
    print(f"Saved: {png.name} | {js.name}")
    print(f"Identity: {report['verdict']['identity_alignment']} | Property: {report['verdict']['property_alignment_gain']} | Physical: not independently testable")


if __name__=="__main__":
    main()
