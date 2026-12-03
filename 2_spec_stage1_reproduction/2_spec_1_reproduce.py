"""FTIR -> gas permeability: paper-style and leakage-controlled CV benchmark.

Examples:
  python 2_spec_1_reproduce.py --target CO2 --seeds 40 42 2026
  python 2_spec_1_reproduce.py --target CO2 --seeds 40 --iterations 50  # smoke test

Only PNG and JSON files are emitted. The original datasets are read-only.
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path(__file__).resolve().parent
TARGETS = {"CO2": "CO2", "H2": "H2", "N2": "N2", "O2": "O2", "CH4": "CH4", "He": "He (Barrer)"}


def load_dataset(gas: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    meta = pd.read_csv(ROOT / "data/bath1709/Dataset.csv")
    mapping = pd.read_csv(ROOT / "data/bath1709/graphs.csv", header=None, names=["sid", "Item"])
    merged = mapping.merge(meta, on="Item", how="inner")
    merged = merged.loc[merged[TARGETS[gas]].notna()].copy()
    merged = merged.loc[pd.to_numeric(merged[TARGETS[gas]], errors="coerce") > 0].copy()
    merged = merged.sort_values("sid").reset_index(drop=True)

    # Interpolation follows the notebook's union-of-ranges / nearest-neighbour convention.
    files = ROOT / "sources/ftir_prior/data"
    arrays = {}
    for sid in mapping.sid.unique():
        spectrum = np.loadtxt(files / f"{int(sid)}.csv", delimiter=",")
        arrays[int(sid)] = spectrum
    minimum = min(x[:, 0].min() for x in arrays.values())
    maximum = max(x[:, 0].max() for x in arrays.values())
    grid = np.linspace(minimum, maximum, max(len(x) for x in arrays.values()))
    spectral = np.stack([
        interp1d(arrays[int(sid)][:, 0], arrays[int(sid)][:, 1],
                 kind="nearest", fill_value="extrapolate", bounds_error=False)(grid)
        for sid in merged.sid
    ])
    categorical = pd.get_dummies(merged[["Category", "Chemical Family"]].fillna("Unknown"), dtype=float)
    family = categorical.to_numpy(dtype=np.float64)
    y = np.log10(merged[TARGETS[gas]].astype(float).to_numpy())
    group = merged.Item.to_numpy()
    return spectral, family, y, group, merged


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "R2_log10": float(r2_score(y, p)),
        "MAE_log10": float(mean_absolute_error(y, p)),
        "RMSE_log10": float(np.sqrt(mean_squared_error(y, p))),
        "R2_Barrer": float(r2_score(10 ** y, 10 ** p)),
        "MAE_Barrer": float(mean_absolute_error(10 ** y, 10 ** p)),
    }


def fit_predict(spectral, family, y, groups, *, mode, seed, iterations):
    n = len(y)
    pred = np.full(n, np.nan)
    fold_rows = []
    if mode == "paper_style":
        folds = KFold(n_splits=5, shuffle=True, random_state=seed).split(spectral)
        pca = PCA(n_components=0.95, svd_solver="full").fit(spectral)
        full_z = pca.transform(spectral)
    else:
        # Reproducible group partition; group IDs are shuffled only at group level.
        rng = np.random.default_rng(seed)
        unique = np.unique(groups)
        shuffled = rng.permutation(unique)
        group_rank = {g: i for i, g in enumerate(shuffled)}
        randomized_group = np.array([group_rank[g] for g in groups])
        folds = GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(spectral, y, randomized_group)
    for fold_id, (train, test) in enumerate(folds):
        if mode == "paper_style":
            tr_z, te_z = full_z[train], full_z[test]
        else:
            pca = PCA(n_components=0.95, svd_solver="full").fit(spectral[train])
            tr_z, te_z = pca.transform(spectral[train]), pca.transform(spectral[test])
        xtr = np.hstack((tr_z, family[train]))
        xte = np.hstack((te_z, family[test]))
        model = CatBoostRegressor(depth=6, iterations=iterations, l2_leaf_reg=5,
                                  learning_rate=0.05, loss_function="RMSE", random_seed=42,
                                  verbose=False, thread_count=4, allow_writing_files=False)
        model.fit(xtr, y[train])
        pred[test] = model.predict(xte)
        fold_rows.append({"fold": fold_id, "n_train": len(train), "n_test": len(test),
                          "n_pca": int(tr_z.shape[1]),
                          "polymer_overlap": int(len(set(groups[train]) & set(groups[test]))),
                          **scores(y[test], pred[test])})
    if not np.isfinite(pred).all():
        raise RuntimeError("Missing out-of-fold prediction")
    return pred, fold_rows


def draw(report: dict, all_preds: dict, y: np.ndarray, out: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.dpi": 150})
    fig, axs = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    colors = {"paper_style": "#4477AA", "strict_grouped": "#CC6677"}
    for j, mode in enumerate(("paper_style", "strict_grouped")):
        p = all_preds[(mode, report["seeds"][0])]
        ax = axs[0, j]
        ax.scatter(y, p, s=11, alpha=.55, color=colors[mode])
        edges = [min(y.min(), p.min()), max(y.max(), p.max())]
        ax.plot(edges, edges, "k--", lw=1)
        ax.set(xlabel="Actual log10 permeability", ylabel="Predicted", title=f"{mode}: seed {report['seeds'][0]}")
        ax = axs[1, j]
        ax.scatter(y, p-y, s=11, alpha=.5, color=colors[mode])
        ax.axhline(0, color="black", ls="--", lw=1)
        ax.set(xlabel="Actual log10 permeability", ylabel="Residual", title=f"{mode}: residuals")
    rows = pd.DataFrame(report["runs"])
    for metric, ax in (("R2_log10", axs[0, 2]), ("MAE_log10", axs[1, 2])):
        for i, mode in enumerate(("paper_style", "strict_grouped")):
            vals = rows.loc[rows["mode"] == mode, metric].to_numpy()
            ax.scatter(np.full(len(vals), i), vals, color=colors[mode], s=30)
            if len(vals):
                ax.hlines(vals.mean(), i-.2, i+.2, color="black")
        ax.set(xticks=[0, 1], xticklabels=["Paper-style", "Strict grouped"], ylabel=metric,
               title=f"Repeated CV: {metric}")
    fig.suptitle(f"2_spec_1 | FTIR → {report['target']} permeability | n={report['n_records']}", fontsize=15)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=TARGETS, default="CO2")
    parser.add_argument("--seeds", nargs="+", type=int, default=[40, 42, 123, 2025, 2026])
    parser.add_argument("--iterations", type=int, default=400)
    args = parser.parse_args()
    spectral, family, y, groups, merged = load_dataset(args.target)
    report = {"target": args.target, "seeds": args.seeds, "iterations": args.iterations,
              "n_records": len(y), "n_polymer_groups": int(len(np.unique(groups))),
              "n_spectral_bins": int(spectral.shape[1]), "n_family_features": int(family.shape[1]),
              "python": platform.python_version(), "runs": [],
              "definitions": {
                  "paper_style": "Full-data PCA + shuffled KFold; reconstructs notebook's leakage-prone evaluation design, not its applicability-domain filtering.",
                  "strict_grouped": "Training-fold-only PCA + shuffled GroupKFold; no test polymer in training fold.",
                  "data_mapping": "Official Bath 1709 graphs.csv is authoritative; older study mapping differs for 52 records.",
                  "scores": "Pooled out-of-fold predictions; may differ from mean-of-fold scores in paper.",
              }}
    predictions = {}
    for mode in ("paper_style", "strict_grouped"):
        for seed in args.seeds:
            pred, folds = fit_predict(spectral, family, y, groups, mode=mode,
                                      seed=seed, iterations=args.iterations)
            predictions[(mode, seed)] = pred
            report["runs"].append({"mode": mode, "seed": seed, **scores(y, pred), "folds": folds})
    report["summary"] = {}
    for mode in ("paper_style", "strict_grouped"):
        runs = [r for r in report["runs"] if r["mode"] == mode]
        report["summary"][mode] = {
            k: {"mean": float(np.mean([r[k] for r in runs])),
                "std": float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0}
            for k in ("R2_log10", "MAE_log10", "RMSE_log10", "R2_Barrer", "MAE_Barrer")
        }
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    stem = f"2_spec_1_{args.target.lower()}_reproduction"
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    draw(report, predictions, y, out / f"{stem}.png")
    print(json.dumps({"json": str(out / f'{stem}.json'), "png": str(out / f'{stem}.png'),
                      "summary": report["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
