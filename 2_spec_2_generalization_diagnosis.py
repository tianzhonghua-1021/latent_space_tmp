"""Stage2 spectral generalization diagnosis (CPU, standalone in polybench2026 root).

Reads previous stage files in place, writes ONLY PNG and JSON to its own folder.
PowerShell:
  python .\2_spec_2_generalization_diagnosis.py --target CO2 --seeds 40 42 123 2025 2026

The goal is *unseen-polymer* evaluation, not reproduction of the paper's
post-hoc Williams-plot applicability-domain score.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
import inspect
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


TARGET_COLUMNS = {"CO2": "CO2", "CH4": "CH4", "H2": "H2", "N2": "N2", "O2": "O2", "He": "He (Barrer)"}
MODELS = ["dummy", "family_catboost", "spectra_ridge", "spectra_catboost", "fusion_catboost"]


def find_input_folder(root: Path, supplied: str | None) -> Path:
    if supplied:
        folder = Path(supplied).expanduser().resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"Input folder does not exist: {folder}")
        return folder
    candidates = [root / "2_spec_stage1_reproduction", root / "2_spec_stage0_preparation", root]
    for folder in candidates:
        if (folder / "data/bath1709/Dataset.csv").is_file() and (folder / "sources/ftir_prior/data").is_dir():
            return folder
    raise FileNotFoundError("Cannot locate prior benchmark files. Pass --input-dir PATH pointing at 2_spec_stage1_reproduction.")


def load_data(folder: Path, target: str) -> dict:
    meta = pd.read_csv(folder / "data/bath1709/Dataset.csv")
    mapping = pd.read_csv(folder / "data/bath1709/graphs.csv", header=None, names=["spectrum_id", "Item"])
    prior_mapping = pd.read_csv(folder / "sources/ftir_prior/graphs.csv", header=None, names=["spectrum_id", "prior_Item"])
    comparison = mapping.merge(prior_mapping, on="spectrum_id", how="left")
    changed = set(comparison.loc[comparison.Item != comparison.prior_Item, "spectrum_id"].astype(int))
    valid = mapping.merge(meta, on="Item", how="inner", validate="many_to_one")
    col = TARGET_COLUMNS[target]
    valid[col] = pd.to_numeric(valid[col], errors="coerce")
    valid = valid.loc[np.isfinite(valid[col]) & (valid[col] > 0)].sort_values("spectrum_id").reset_index(drop=True)
    spectral_dir = folder / "sources/ftir_prior/data"
    unique_ids = set(mapping.spectrum_id.astype(int))
    spectra = {}
    for sid in unique_ids:
        p = spectral_dir / f"{sid}.csv"
        if not p.is_file():
            raise FileNotFoundError(f"Missing spectrum: {p}")
        arr = np.loadtxt(p, delimiter=",")
        if arr.ndim != 2 or arr.shape[1] != 2 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid spectral CSV: {p}")
        arr = arr[np.argsort(arr[:, 0])]
        spectra[sid] = arr
    grid = np.linspace(min(s[:, 0].min() for s in spectra.values()),
                       max(s[:, 0].max() for s in spectra.values()),
                       max(len(s) for s in spectra.values()))
    X = np.stack([interp1d(spectra[int(sid)][:, 0], spectra[int(sid)][:, 1],
                              kind="nearest", fill_value="extrapolate", bounds_error=False)(grid)
                  for sid in valid.spectrum_id])
    family = pd.get_dummies(valid[["Category", "Chemical Family"]].fillna("Unknown"), dtype=float).to_numpy()
    valid["log10_y"] = np.log10(valid[col].to_numpy(dtype=float))
    return {"meta": valid, "spectra": X, "family": family, "y": valid.log10_y.to_numpy(),
            "groups": valid.Item.to_numpy(), "mismatched_mapping_ids": changed,
            "n_source_spectra": len(unique_ids), "n_metadata_polymers": int(meta.Item.nunique())}


def calc(y, yp):
    return {"R2": float(r2_score(y, yp)) if len(y) >= 2 else None,
            "MAE": float(mean_absolute_error(y, yp)),
            "RMSE": float(np.sqrt(mean_squared_error(y, yp)))}


def grouped_mae(frame: pd.DataFrame) -> float:
    return float(frame.groupby("Item")["abs_error"].mean().mean())


def train_fold(X, F, y, tr, te, iterations, seed):
    # PCA must be fitted on the training fold only; no test spectrum is used.
    pca = PCA(n_components=.95, svd_solver="full")
    Ztr, Zte = pca.fit_transform(X[tr]), pca.transform(X[te])
    predictors = {}
    predictors["dummy"] = DummyRegressor(strategy="mean").fit(F[tr], y[tr]).predict(F[te])
    for key, xa, xb in [
        ("family_catboost", F[tr], F[te]),
        ("spectra_catboost", Ztr, Zte),
        ("fusion_catboost", np.column_stack([Ztr, F[tr]]), np.column_stack([Zte, F[te]])),
    ]:
        model = CatBoostRegressor(iterations=iterations, depth=6, learning_rate=.05,
                                  l2_leaf_reg=5, loss_function="RMSE", random_seed=seed,
                                  thread_count=4, verbose=False, allow_writing_files=False)
        model.fit(xa, y[tr])
        predictors[key] = model.predict(xb)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(Ztr, y[tr])
    predictors["spectra_ridge"] = ridge.predict(Zte)
    return predictors, int(Ztr.shape[1])


def run(data: dict, args) -> tuple[dict, pd.DataFrame]:
    X, F, y, groups = (data[k] for k in ("spectra", "family", "y", "groups"))
    metadata = data["meta"]
    predictions = []
    runs = []
    for seed in args.seeds:
        if "shuffle" in inspect.signature(GroupKFold).parameters:
            split_iterator = GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups)
        else:
            # sklearn <1.6 has no GroupKFold(shuffle=...); shuffle distinct polymer IDs instead.
            unique_groups = np.unique(groups)
            split_iterator = (
                (np.flatnonzero(np.isin(groups, unique_groups[train_g])),
                 np.flatnonzero(np.isin(groups, unique_groups[test_g])))
                for train_g, test_g in KFold(n_splits=5, shuffle=True, random_state=seed).split(unique_groups)
            )
        preds = {k: np.full(len(y), np.nan) for k in MODELS}
        fold_info = []
        for f, (tr, te) in enumerate(split_iterator):
            if set(groups[tr]) & set(groups[te]):
                raise AssertionError("Group leakage: train and test share polymer ID")
            pred_fold, components = train_fold(X, F, y, tr, te, args.iterations, seed)
            for model, prediction in pred_fold.items():
                preds[model][te] = prediction
            fold_info.append({"fold": f, "n_train": len(tr), "n_test": len(te),
                              "n_train_polymers": int(len(set(groups[tr]))),
                              "n_test_polymers": int(len(set(groups[te]))),
                              "pca_components": components, "polymer_overlap": 0})
        for model, yp in preds.items():
            if not np.isfinite(yp).all():
                raise AssertionError(f"Missing prediction for {model}")
            frame = metadata[["Item", "Polymer", "spectrum_id", "Chemical Family", "log10_y"]].copy()
            frame["prediction"] = yp
            frame["abs_error"] = abs(yp-y)
            frame["model"] = model
            frame["seed"] = seed
            frame["mapping_changed_in_prior"] = frame.spectrum_id.isin(data["mismatched_mapping_ids"])
            predictions.append(frame)
            runs.append({"seed": seed, "model": model, **calc(y, yp),
                         "polymer_macro_MAE": grouped_mae(frame), "folds": fold_info})
    all_predictions = pd.concat(predictions, ignore_index=True)
    q05, q10, q25 = np.quantile(y, [.05, .10, .25])
    bands = {"all": np.ones(len(y), bool), "bottom_5pct": y <= q05,
             "bottom_10pct": y <= q10, "bottom_25pct": y <= q25,
             "above_bottom_10pct": y > q10,
             "non_mapping_changed": ~metadata.spectrum_id.isin(data["mismatched_mapping_ids"]).to_numpy()}
    sensitivity = {}
    for model in MODELS:
        frame = all_predictions.loc[all_predictions.model == model]
        sensitivity[model] = {}
        for label, mask in bands.items():
            rows = frame.loc[frame.spectrum_id.isin(metadata.loc[mask, "spectrum_id"])]
            sensitivity[model][label] = {
                "n_spectra_per_seed": int(mask.sum()),
                "MAE_mean_over_seeds": float(rows.groupby("seed").abs_error.mean().mean()),
            }
    result = {
        "protocol": "5-fold GroupKFold by polymer identity, fold-local PCA, 95% variance",
        "input_dir": str(args.input_dir), "output_dir": str(args.output_dir),
        "target": args.target, "seeds": args.seeds, "iterations": args.iterations,
        "environment": {"python": platform.python_version()},
        "n_spectra": int(len(y)), "n_polymers": int(len(set(groups))),
        "n_spectral_bins": int(X.shape[1]), "n_family_features": int(F.shape[1]),
        "mapping_disagreements": int(sum(metadata.spectrum_id.isin(data["mismatched_mapping_ids"]))),
        "target_quantiles_log10": {"q05": float(q05), "q10": float(q10), "q25": float(q25)},
        "runs": runs, "sensitivity": sensitivity,
        "summary": {},
        "warnings": [
            "Global target quantiles are post-hoc diagnostics, never used for training or model selection.",
            "Spectrum-level metrics weight polymers by number of spectra; polymer-macro MAE is separately reported.",
            "No applicability-domain filtering is performed; no test labels are used in training.",
            "Mapping IDs follow the newer Bath 1709 graphs.csv, not the older research group's mapping.",
            "All comparisons are on the same strict grouped folds for each seed; Stage1 polymer embeddings are NOT used here.",
        ],
    }
    for model in MODELS:
        rows = [r for r in runs if r["model"] == model]
        result["summary"][model] = {
            metric: {"mean": float(np.mean([r[metric] for r in rows])),
                     "sd": float(np.std([r[metric] for r in rows], ddof=1)) if len(rows) > 1 else 0.0}
            for metric in ("R2", "MAE", "RMSE", "polymer_macro_MAE")
        }
    return result, all_predictions


def plot(result: dict, predictions: pd.DataFrame, filename: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12})
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    names = {"dummy": "Mean", "family_catboost": "Family-CB", "spectra_ridge": "FTIR-Ridge",
             "spectra_catboost": "FTIR-CB", "fusion_catboost": "Fusion-CB"}
    colors = plt.get_cmap("tab10")
    models = MODELS
    for idx, metric in enumerate(("R2", "MAE")):
        ax = axes[0, idx]
        means = [result["summary"][m][metric]["mean"] for m in models]
        sds = [result["summary"][m][metric]["sd"] for m in models]
        ax.bar(range(len(models)), means, color=[colors(i) for i in range(len(models))], alpha=.8)
        ax.errorbar(range(len(models)), means, yerr=sds, fmt="none", ecolor="black", capsize=3)
        ax.set(xticks=range(len(models)), xticklabels=[names[m] for m in models], ylabel=metric,
               title=f"{'A' if idx == 0 else 'B'}. Unseen-polymer {metric}")
        ax.tick_params(axis="x", rotation=25)
    ax = axes[0, 2]
    seed = result["seeds"][0]
    subset = predictions[(predictions.seed == seed) & (predictions.model == "fusion_catboost")]
    ax.scatter(subset.log10_y, subset.prediction, s=13, alpha=.5)
    bounds = [min(subset.log10_y.min(), subset.prediction.min()), max(subset.log10_y.max(), subset.prediction.max())]
    ax.plot(bounds, bounds, "k--", lw=1)
    ax.set(xlabel="Actual log10 permeability", ylabel="OOF predicted", title="C. Strict grouped: fusion")
    ax = axes[1, 0]
    for idx, model in enumerate(models):
        frame = predictions[predictions.model == model]
        binned = frame.assign(bin=pd.cut(frame.log10_y, bins=np.quantile(frame.log10_y, [0, .1, .25, .5, .75, 1]),
                                           include_lowest=True, duplicates="drop")).groupby("bin", observed=True).abs_error.mean()
        ax.plot(range(len(binned)), binned.values, marker="o", color=colors(idx), label=names[model])
    ax.set(xlabel="Actual log10 permeability quantile bin (low → high)", ylabel="MAE log10",
           title="D. Error by target regime")
    ax.legend(fontsize=7, ncol=2)
    ax = axes[1, 1]
    errors = subset.groupby(["Item", "Polymer"], dropna=False).abs_error.mean().sort_values(ascending=False).head(12)
    ax.barh(range(len(errors)), errors.values[::-1], color="#CC6677")
    ax.set(yticks=range(len(errors)), yticklabels=[str(i[1])[:24] for i in errors.index[::-1]],
           xlabel="Polymer-mean abs error (log10)", title="E. Worst unseen polymers")
    ax = axes[1, 2]
    values = [result["summary"][m]["polymer_macro_MAE"]["mean"] for m in models]
    ax.bar(range(len(models)), values, color=[colors(i) for i in range(len(models))])
    ax.set(xticks=range(len(models)), xticklabels=[names[m] for m in models],
           ylabel="Polymer-macro MAE log10", title="F. Equal-weight polymer error")
    ax.tick_params(axis="x", rotation=25)
    fig.suptitle(f"2_spec_2 | {result['target']} | {result['n_polymers']} unseen-polymer groups | {len(result['seeds'])} seeds", fontsize=15)
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None, help="Previous-stage folder; auto-detected from script directory")
    parser.add_argument("--output-dir", default=None, help="Default: polybench2026/stage2_spec_2_outputs")
    parser.add_argument("--target", choices=TARGET_COLUMNS, default="CO2")
    parser.add_argument("--seeds", type=int, nargs="+", default=[40, 42, 123, 2025, 2026])
    parser.add_argument("--iterations", type=int, default=400)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    args.input_dir = find_input_folder(root, args.input_dir)
    args.output_dir = Path(args.output_dir).resolve() if args.output_dir else root / "stage2_spec_2_outputs"
    data = load_data(args.input_dir, args.target)
    result, predictions = run(data, args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"2_spec_2_{args.target.lower()}_generalization_diagnosis"
    (args.output_dir / f"{stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(result, predictions, args.output_dir / f"{stem}.png")
    print(json.dumps({"png": str(args.output_dir / f"{stem}.png"),
                      "json": str(args.output_dir / f"{stem}.json"),
                      "summary": {k: {"R2": round(v["R2"]["mean"], 3),
                                       "MAE": round(v["MAE"]["mean"], 3)} for k, v in result["summary"].items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
