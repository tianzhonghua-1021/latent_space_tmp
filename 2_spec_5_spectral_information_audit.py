"""Stage2-spec-5: Does FTIR add independent information beyond polymer structure?

Place in polybench2026 root with 2_spec_3_polymer_rep_fusion.py and original
1_3_transformer_pretraining.py. Existing datasets and weights remain untouched.
Output: exactly one PNG and one JSON under stage2_spec_5_outputs.

PowerShell:
python 2_spec_5_spectral_information_audit.py --target CO2 --seeds 40 42 123 2025 2026 --iterations 400 --bootstrap 2000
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
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


MODEL_LABELS = {
    "M0_MEAN": "Mean",
    "M1_MORGAN": "Morgan only",
    "M2_TRANSFORMER": "Transformer only",
    "M3_FTIR": "FTIR only",
    "M4_FTIR_MORGAN": "FTIR+Morgan",
    "M5_FTIR_TRANSFORMER": "FTIR+Transformer",
    "M6_FULL": "FTIR+Morgan+Transformer",
    "M7_PERM_FTIR_MORGAN": "Perm.FTIR+Morgan",
    "M8_PERM_FTIR_TRANSFORMER": "Perm.FTIR+Transformer",
}
TARGETS = ["CO2", "H2", "N2", "O2", "CH4", "He"]


def import_stage3(root):
    path = root / "2_spec_3_polymer_rep_fusion.py"
    if not path.is_file():
        raise FileNotFoundError(f"Required Stage3 script not found: {path}")
    spec = importlib.util.spec_from_file_location("spec_stage3_reusable", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite_pca(a, b, dim, name):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    for label, data in (("train", a), ("test", b)):
        if not np.isfinite(data).all():
            raise ValueError(f"Non-finite entries in {name} {label}: "
                             f"{np.size(data)-np.isfinite(data).sum()} bad elements")
    n = min(int(dim), a.shape[0]-1, a.shape[1])
    p = PCA(n_components=n, svd_solver="randomized", random_state=3407,
            iterated_power=7).fit(a)
    return p.transform(a), p.transform(b)


def score(y, p):
    return {"R2": float(r2_score(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p))}


def catboost(tr, te, ytrain, iterations):
    model = CatBoostRegressor(depth=6, iterations=iterations, learning_rate=.05,
                              l2_leaf_reg=5, random_seed=42, loss_function="RMSE",
                              verbose=False, allow_writing_files=False, thread_count=4)
    model.fit(tr, ytrain)
    return model.predict(te)


def run_cv(stage3, spectrum, fingerprints, polymer_rep, y, groups,
           seeds, iterations, rep_dim, permutation_seed):
    reports, by_seed, fold_meta = [], {}, []
    q10 = float(np.quantile(y, .10))
    for seed in seeds:
        pred = {name: np.full(len(y), np.nan) for name in MODEL_LABELS}
        for fold, (tr, te) in enumerate(stage3.splits(groups, seed)):
            if set(groups[tr]) & set(groups[te]):
                raise AssertionError("Data leakage: polymer ID in both train/test")

            # Train-fold spectra PCA. Keeping Stage3's 95%-variance convention.
            pca = PCA(n_components=.95, svd_solver="full").fit(spectrum[tr])
            xtr, xte = pca.transform(spectrum[tr]), pca.transform(spectrum[te])
            mtr, mte = finite_pca(fingerprints[tr], fingerprints[te], rep_dim, "Morgan")
            ztr, zte = finite_pca(polymer_rep[tr], polymer_rep[te], rep_dim, "Transformer")

            # Strict negative control: permute spectra exclusively among TRAINING
            # rows, independently of labels. Test rows retain their REAL spectra.
            # No target labels or test spectra are used to choose the permutation.
            rng = np.random.default_rng(permutation_seed + 1009 * seed + fold)
            xp = xtr[rng.permutation(len(tr))]

            matrices = {
                "M1_MORGAN": (mtr, mte),
                "M2_TRANSFORMER": (ztr, zte),
                "M3_FTIR": (xtr, xte),
                "M4_FTIR_MORGAN": (np.column_stack((xtr, mtr)), np.column_stack((xte, mte))),
                "M5_FTIR_TRANSFORMER": (np.column_stack((xtr, ztr)), np.column_stack((xte, zte))),
                "M6_FULL": (np.column_stack((xtr, mtr, ztr)), np.column_stack((xte, mte, zte))),
                "M7_PERM_FTIR_MORGAN": (np.column_stack((xp, mtr)), np.column_stack((xte, mte))),
                "M8_PERM_FTIR_TRANSFORMER": (np.column_stack((xp, ztr)), np.column_stack((xte, zte))),
            }
            pred["M0_MEAN"][te] = float(np.mean(y[tr]))
            for name, (a, b) in matrices.items():
                pred[name][te] = catboost(a, b, y[tr], iterations)
            fold_meta.append({"seed": int(seed), "fold": int(fold),
                              "train_rows": int(len(tr)), "test_rows": int(len(te)),
                              "train_polymers": int(np.unique(groups[tr]).size),
                              "test_polymers": int(np.unique(groups[te]).size),
                              "spectral_PCA_dim": int(xtr.shape[1]),
                              "group_overlap": 0})
        for name, p in pred.items():
            if not np.isfinite(p).all():
                raise RuntimeError(f"OOF predictions missing for {name}, seed={seed}")
            err = np.abs(y-p)
            macro = float(pd.DataFrame({"polymer": groups, "err": err})
                          .groupby("polymer").err.mean().mean())
            reports.append({"seed": int(seed), "model": name, **score(y, p),
                            "polymer_macro_MAE": macro,
                            "bottom_10pct_MAE": float(err[y <= q10].mean()),
                            "other_90pct_MAE": float(err[y > q10].mean())})
        by_seed[int(seed)] = pred
    return reports, by_seed, fold_meta


def polymer_vectors(y, groups, by_seed, seeds):
    polymers = np.unique(groups)
    out = {}
    for name in MODEL_LABELS:
        errs = []
        for seed in seeds:
            p = by_seed[int(seed)][name]
            errs.append(pd.Series(np.abs(y-p)).groupby(groups).mean().reindex(polymers).to_numpy())
        out[name] = np.mean(errs, axis=0)
    return out, polymers


def bootstrap_comparisons(errors, polymers, n_boot, seed):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(polymers), size=(n_boot, len(polymers)))
    comparisons = [
        ("FTIR_vs_mean", "M3_FTIR", "M0_MEAN"),
        ("FTIR_increment_over_Morgan", "M4_FTIR_MORGAN", "M1_MORGAN"),
        ("FTIR_increment_over_Transformer", "M5_FTIR_TRANSFORMER", "M2_TRANSFORMER"),
        ("FTIR_increment_over_Morgan_Transformer", "M6_FULL", "M1_MORGAN"),
        ("Full_increment_over_FTIR_Morgan", "M6_FULL", "M4_FTIR_MORGAN"),
        ("True_vs_permuted_FTIR_Morgan", "M4_FTIR_MORGAN", "M7_PERM_FTIR_MORGAN"),
        ("True_vs_permuted_FTIR_Transformer", "M5_FTIR_TRANSFORMER", "M8_PERM_FTIR_TRANSFORMER"),
        ("Transformer_vs_Morgan", "M2_TRANSFORMER", "M1_MORGAN"),
    ]
    result = {}
    for key, candidate, reference in comparisons:
        # Positive means candidate lowers the polymer-macro absolute error.
        diff = errors[reference] - errors[candidate]
        samples = diff[indices].mean(axis=1)
        result[key] = {"candidate": candidate, "reference": reference,
                       "macro_MAE_improvement": float(diff.mean()),
                       "ci95": [float(x) for x in np.quantile(samples, [.025, .975])],
                       "bootstrap_fraction_positive": float(np.mean(samples > 0)),
                       "n_polymer_clusters": int(len(polymers))}
    return result


def residual_correlation(y, groups, by_seed, seeds):
    """Use polymer-mean SIGNED residuals; no pseudo-replication from spectra."""
    keys = ["M1_MORGAN", "M2_TRANSFORMER", "M3_FTIR", "M4_FTIR_MORGAN", "M5_FTIR_TRANSFORMER"]
    polymer_ids = np.unique(groups)
    residuals = {}
    for key in keys:
        per_seed = []
        for s in seeds:
            signed = by_seed[int(s)][key] - y
            per_seed.append(pd.Series(signed).groupby(groups).mean().reindex(polymer_ids).to_numpy())
        residuals[key] = np.mean(per_seed, axis=0)
    data = np.stack([residuals[k] for k in keys], axis=0)
    corr = np.corrcoef(data)
    return {"models": keys, "pearson_polymer_mean_signed_residual": corr.tolist(),
            "n_polymers": int(len(polymer_ids))}


def plot(path, report, by_seed, y):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), constrained_layout=True)
    names = list(MODEL_LABELS)
    short = list(MODEL_LABELS.values())
    for a, field, title in ((axes[0,0], "R2", "A. Unseen-polymer R²"),
                             (axes[0,1], "MAE", "B. Unseen-polymer MAE"),
                             (axes[1,0], "polymer_macro_MAE", "D. Equal-weight polymer MAE")):
        mean = [report["summary"][k][field]["mean"] for k in names]
        sd = [report["summary"][k][field]["sd"] for k in names]
        colors = [plt.get_cmap("tab10")(i % 10) for i in range(len(names))]
        a.bar(range(len(names)), mean, color=colors, alpha=.83)
        a.errorbar(range(len(names)), mean, yerr=sd, fmt="none", color="black", capsize=3)
        a.set(xticks=np.arange(len(names)), xticklabels=short, title=title)
        a.tick_params(axis="x", labelrotation=33, labelsize=8)

    a = axes[0,2]
    cmp_keys = ["FTIR_increment_over_Morgan", "FTIR_increment_over_Transformer",
                "True_vs_permuted_FTIR_Morgan", "True_vs_permuted_FTIR_Transformer",
                "Full_increment_over_FTIR_Morgan"]
    labels = ["FTIR | Morgan", "FTIR | Transformer", "Real vs shuffled\n(Morgan)",
              "Real vs shuffled\n(Transformer)", "Transformer | FTIR+Morgan"]
    comps = [report["paired_bootstrap"][k] for k in cmp_keys]
    means = [v["macro_MAE_improvement"] for v in comps]
    lows = [m-v["ci95"][0] for m,v in zip(means,comps)]
    highs = [v["ci95"][1]-m for m,v in zip(means,comps)]
    a.errorbar(range(len(cmp_keys)), means, yerr=[lows, highs], fmt="o", capsize=4, color="teal")
    a.axhline(0,color="black",ls="--",lw=1)
    a.set(xticks=np.arange(len(labels)), xticklabels=labels, title="C. FTIR contribution: polymer bootstrap (95% CI)",
          ylabel="Macro-MAE gain (positive = better)")
    a.tick_params(axis="x", labelrotation=20, labelsize=8)

    a = axes[1,1]
    corr = np.asarray(report["residual_correlations"]["pearson_polymer_mean_signed_residual"])
    im = a.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    mini = ["Morgan", "Transformer", "FTIR", "FTIR+Morgan", "FTIR+Trans."]
    a.set(xticks=range(len(mini)), yticks=range(len(mini)),
          xticklabels=mini, yticklabels=mini, title="E. Polymer-level signed residual correlation")
    a.tick_params(axis="x", labelrotation=25, labelsize=8)
    for i in range(len(mini)):
        for j in range(len(mini)):
            a.text(j,i,f"{corr[i,j]:.2f}",ha="center",va="center",fontsize=8,
                   color="white" if abs(corr[i,j]) > .65 else "black")
    fig.colorbar(im, ax=a, shrink=.8)

    a = axes[1,2]
    first = report["seeds"][0]
    for key, label, color in (("M1_MORGAN", "Morgan", "tab:orange"),
                               ("M3_FTIR", "FTIR", "tab:blue"),
                               ("M4_FTIR_MORGAN", "Fusion", "tab:green")):
        p = by_seed[first][key]
        a.scatter(y, p-y, s=11, alpha=.28, label=label, color=color)
    a.axhline(0, color="black", ls="--", lw=1)
    a.set(xlabel="Actual log10 permeability", ylabel="OOF residual (pred - actual)",
          title=f"F. Low-permeability systematic bias (seed {first})")
    a.legend(fontsize=8)

    fig.suptitle(f"2_spec_5 | Independent FTIR information | {report['target']} | "
                 f"{report['n_polymers']} groups | {len(report['seeds'])} seeds",fontsize=15)
    fig.savefig(path,dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=TARGETS, default="CO2")
    ap.add_argument("--seeds", nargs="+", type=int, default=[40,42,123,2025,2026])
    ap.add_argument("--iterations", type=int, default=400)
    ap.add_argument("--rep-dim", type=int, default=16)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--bootstrap-seed", type=int, default=20261109)
    ap.add_argument("--permutation-seed", type=int, default=1307)
    ap.add_argument("--input-dir", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds)<2:
        ap.error("At least two different seeds required")
    if args.iterations<1 or args.rep_dim<1 or args.bootstrap<100:
        ap.error("iterations/rep-dim must be >0; bootstrap >=100")

    root = Path(__file__).resolve().parent
    stage3 = import_stage3(root)
    base = stage3.find_dataset(root, args.input_dir)
    ckpt = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else root / "weight/1r_a_polymer_encoder.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing pretrained encoder: {ckpt}")
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else root / "stage2_spec_5_outputs"

    meta = stage3.prepare_table(base, args.target)
    before = len(meta)
    meta = meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    X = stage3.spectral_matrix(base, meta)
    fp, invalid_fp = stage3.morgan_matrix(meta)
    Z, encode_audit = stage3.tensor_embeddings(root, meta, ckpt, args.device, args.batch_size, "indexed")
    y = np.log10(meta[stage3.TARGETS[args.target]].to_numpy(dtype=float))
    groups = meta.Item.to_numpy(dtype=int)

    runs, predictions, folds = run_cv(stage3, X, fp, Z, y, groups, args.seeds,
                                      args.iterations, args.rep_dim, args.permutation_seed)
    vectors, polymers = polymer_vectors(y, groups, predictions, args.seeds)
    bootstrap = bootstrap_comparisons(vectors, polymers, args.bootstrap, args.bootstrap_seed)
    correlations = residual_correlation(y, groups, predictions, args.seeds)
    fields = ["R2", "RMSE", "MAE", "polymer_macro_MAE", "bottom_10pct_MAE", "other_90pct_MAE"]
    summary = {}
    for name in MODEL_LABELS:
        subset = [r for r in runs if r["model"] == name]
        summary[name] = {f: {"mean": float(np.mean([r[f] for r in subset])),
                             "sd": float(np.std([r[f] for r in subset], ddof=1))}
                         for f in fields}

    report = {
        "stage": "2_spec_5_spectral_information_audit", "target": args.target,
        "dataset_root": str(base), "checkpoint": str(ckpt),
        "n_spectra": len(meta), "n_polymers": int(meta.Item.nunique()),
        "n_excluded_missing_smiles": before-len(meta), "n_spectral_bins": X.shape[1],
        "n_invalid_morgan_polymers": len(invalid_fp), "invalid_morgan_polymer_ids": invalid_fp,
        "seeds": args.seeds, "iterations": args.iterations, "rep_dim": args.rep_dim,
        "bootstrap_replicates": args.bootstrap, "bootstrap_seed": args.bootstrap_seed,
        "permutation_seed": args.permutation_seed,
        "protocol": "GroupKFold/seed shuffling by polymer Item; equal complete-case population; 95% spectral PCA per train fold; 16d feature PCA per train fold; frozen Transformer; paired cluster bootstrap by polymer",
        "model_labels": MODEL_LABELS, "encoder_audit": encode_audit,
        "folds": folds, "runs": runs, "summary": summary,
        "paired_bootstrap": bootstrap, "residual_correlations": correlations,
        "warnings": [
            "Negative-control FTIR permutation shuffles TRAIN spectral rows only; held-out TEST FTIR is genuine. This creates deliberate train-test feature mismatch and diagnoses reliance on correct spectral pairing, not a causal intervention.",
            "One permutation per seed/fold only. Repeat permutation seeds if conclusions are marginal.",
            "Bootstrap resamples polymers from existing paired OOF predictions, not newly retrained models; CIs are conditional on these splits/models.",
            "SMILES tokens proxy for Stage1 WPSMILES, and pretraining overlap with FTIR polymers has not been independently excluded.",
            "Models are fixed-hyperparameter comparisons; no tuning on grouped-test labels or sample filtering based on target.",
            "Spectra from same polymer are correlated; macro-MAE and paired bootstrap aggregate spectra within polymer first.",
        ],
        "environment": {"python": platform.python_version(), "torch": torch.__version__},
    }
    output.mkdir(parents=True, exist_ok=True)
    stem = f"2_spec_5_{args.target.lower()}_spectral_information_audit"
    png_path, json_path = output/(stem+".png"), output/(stem+".json")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(png_path, report, predictions, y)
    print(json.dumps({"png":str(png_path), "json":str(json_path),
                      "R2":{k:round(v["R2"]["mean"],3) for k,v in summary.items()},
                      "FTIR_increment_over_Morgan_macro_MAE":round(bootstrap["FTIR_increment_over_Morgan"]["macro_MAE_improvement"],4)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
