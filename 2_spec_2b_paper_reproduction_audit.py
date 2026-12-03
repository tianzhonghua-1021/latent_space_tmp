"""Audit paper-style reproduction of Jafari et al. (2026) CO2 FTIR benchmark.

Put this file in polybench2026 root. It reads the existing 2_spec_stage1_reproduction
folder and creates ONLY PNG + JSON in stage2_spec_2b_outputs.

PowerShell:
  python 2_spec_2b_paper_reproduction_audit.py --target CO2 --seeds 40 --iterations 400

Important: Williams filtering in the released notebook uses full-data fitted
residuals, and is *not* a valid unbiased external-test evaluation. This script
reproduces that method transparently and separately tests grouped alternatives.
"""
from __future__ import annotations

import argparse
import inspect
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

TARGETS = {"CO2": "CO2", "H2": "H2", "N2": "N2", "O2": "O2", "CH4": "CH4", "He": "He (Barrer)"}
PAPER_FAMILY = [
    "Acrylic", "Fluoropolymer", "Phenolic", "Polyacetal", "Polyamide", "Polyanhydride",
    "Polycarbonate", "Polydiene", "Polyester", "Polyether", "Polyketone", "Polyolefin",
    "Polystyrene", "Polysulfone", "Polyurethane", "Polyvinyl",
]


def locate(folder: Path, given: str | None) -> Path:
    if given:
        p = Path(given).resolve()
        if not (p / "data/bath1709/Dataset.csv").is_file():
            raise FileNotFoundError(f"Invalid --input-dir: {p}")
        return p
    for p in (folder / "2_spec_stage1_reproduction", folder / "2_spec_stage0_preparation", folder):
        if (p / "data/bath1709/Dataset.csv").is_file() and (p / "sources/ftir_prior/data").is_dir():
            return p
    raise FileNotFoundError("Input not found. Use --input-dir .\\2_spec_stage1_reproduction")


def read_data(base: Path, gas: str) -> dict:
    meta = pd.read_csv(base / "data/bath1709/Dataset.csv")
    mapping = pd.read_csv(base / "data/bath1709/graphs.csv", header=None, names=["sid", "Item"])
    spectra = {}
    for sid in sorted(mapping.sid.unique()):
        arr = np.loadtxt(base / "sources/ftir_prior/data" / f"{int(sid)}.csv", delimiter=",")
        arr = arr[np.argsort(arr[:, 0])]
        spectra[int(sid)] = arr
    wavelength = np.linspace(min(a[:, 0].min() for a in spectra.values()),
                             max(a[:, 0].max() for a in spectra.values()),
                             max(len(a) for a in spectra.values()))
    ids = sorted(spectra)
    full_spectra = np.stack([
        interp1d(spectra[sid][:, 0], spectra[sid][:, 1], kind="nearest",
                 bounds_error=False, fill_value="extrapolate")(wavelength)
        for sid in ids
    ])
    # Released notebook fits PCA on every available spectrum BEFORE selecting gas labels.
    pca_full = PCA().fit(full_spectra)
    n_pc = int(np.searchsorted(np.cumsum(pca_full.explained_variance_ratio_), .95) + 1)
    pca_final = PCA(n_components=n_pc).fit(full_spectra)
    z_full = pca_final.transform(full_spectra)
    z_by_sid = {sid: z_full[i] for i, sid in enumerate(ids)}
    merged = mapping.merge(meta, on="Item", how="left", validate="many_to_one")
    column = TARGETS[gas]
    merged[column] = pd.to_numeric(merged[column], errors="coerce")
    merged = merged.loc[np.isfinite(merged[column]) & (merged[column] > 0)].copy()
    merged = merged.sort_values("sid").reset_index(drop=True)
    cat = merged["Category"].fillna("").astype(str).str.strip()
    fam = merged["Chemical Family"].fillna("").astype(str).str.strip()
    # Match the 18 hard-coded one-hot features listed by the original notebook.
    extra = np.column_stack([
        (cat == "Amorphous").to_numpy(dtype=float),
        (cat == "Semi-crystalline").to_numpy(dtype=float),
        *[(fam == f).to_numpy(dtype=float) for f in PAPER_FAMILY],
    ])
    Z = np.stack([z_by_sid[int(i)] for i in merged.sid])
    X = np.column_stack([Z, extra])
    return {"X": X, "Z": Z, "extra": extra, "y": np.log10(merged[column].to_numpy(dtype=float)),
            "groups": merged.Item.to_numpy(), "merged": merged, "pca_components": n_pc,
            "n_all_spectra": len(ids), "n_wavenumbers": full_spectra.shape[1],
            "n_family_unrepresented": int(np.sum(extra[:, 2:].sum(axis=1) == 0))}


def model(iterations: int, seed: int = 42):
    return CatBoostRegressor(depth=6, iterations=iterations, learning_rate=.05,
                             l2_leaf_reg=5, loss_function="RMSE", random_seed=seed,
                             verbose=False, thread_count=4, allow_writing_files=False)


def metrics(y, pred):
    return {"R2": float(r2_score(y, pred)), "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "MAE": float(mean_absolute_error(y, pred)),
            "R2_Barrer": float(r2_score(10 ** y, 10 ** pred))}


def split_iterator(n, groups, seed, grouped):
    if not grouped:
        yield from KFold(5, shuffle=True, random_state=seed).split(np.arange(n))
    elif "shuffle" in inspect.signature(GroupKFold).parameters:
        yield from GroupKFold(5, shuffle=True, random_state=seed).split(np.arange(n), groups=groups)
    else:
        distinct = np.unique(groups)
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(distinct):
            yield np.flatnonzero(np.isin(groups, distinct[tr])), np.flatnonzero(np.isin(groups, distinct[te]))


def cv(X, y, groups, seed, iterations, grouped=False, fold_pca=False, Zraw=None,
       extra=None, train_filter=False):
    predictions = np.full(len(y), np.nan)
    fold_metrics = []
    total_filtered = 0
    for f, (tr, te) in enumerate(split_iterator(len(y), groups, seed, grouped)):
        if fold_pca:
            # Reconstruct strictly fold-local PCA from the provided original spectra.
            pca = PCA(n_components=.95, svd_solver="full").fit(Zraw[tr])
            xa = np.column_stack([pca.transform(Zraw[tr]), extra[tr]])
            xb = np.column_stack([pca.transform(Zraw[te]), extra[te]])
        else:
            xa, xb = X[tr], X[te]
        fit_indices = np.arange(len(tr))
        if train_filter:
            prelim = model(iterations).fit(xa, y[tr])
            # Training labels only. Test fold is not used to define filtering.
            removed, _ = williams(xa, y[tr], prelim.predict(xa), sigma=None)
            candidate = np.flatnonzero(~removed)
            if len(candidate) > max(50, xa.shape[1] + 5):
                fit_indices = candidate
                total_filtered += int(removed.sum())
        fitted = model(iterations).fit(xa[fit_indices], y[tr][fit_indices])
        pred = fitted.predict(xb)
        predictions[te] = pred
        fold_metrics.append({"fold": f, "n_train": len(tr), "n_test": len(te),
                             "n_fit_after_filter": len(fit_indices),
                             "polymer_overlap": len(set(groups[tr]) & set(groups[te])),
                             **metrics(y[te], pred)})
    result = {"mean_fold": {k: float(np.mean([f[k] for f in fold_metrics])) for k in ("R2", "RMSE", "MAE", "R2_Barrer")},
              "pooled_oof": metrics(y, predictions), "folds": fold_metrics,
              "n_training_records_filtered_total": total_filtered}
    return result, predictions


def williams(X, y, y_fitted, sigma=None):
    # Same hat-matrix pseudoinverse formula as the public author notebook.
    Xi = np.column_stack([np.ones(len(X)), X])
    h = np.einsum("ij,jk,ik->i", Xi, np.linalg.pinv(Xi.T @ Xi), Xi)
    threshold = 2 * Xi.shape[1] / len(X)
    if sigma is None:
        sigma = float(np.sqrt(mean_squared_error(y, y_fitted)))
    standardized = (y - y_fitted) / (max(sigma, 1e-12) * np.sqrt(np.clip(1 - h, 1e-10, None)))
    rejected = (np.abs(standardized) > 2.0) | (h > threshold)
    return rejected, {"h": h, "standardized": standardized, "h_threshold": threshold,
                      "sigma": sigma, "n_rejected": int(rejected.sum())}


def run_one(d, seed, iterations, strict):
    X, y, groups = d["X"], d["y"], d["groups"]
    a, pa = cv(X, y, groups, seed, iterations, grouped=False)
    # Reproduce notebook's data-dependent exclusion: fit on entire data, use
    # mean-of-fold RMSE (NOT pooled RMSE) to standardize in-sample residuals.
    full = model(iterations).fit(X, y)
    rejected, w = williams(X, y, full.predict(X), a["mean_fold"]["RMSE"])
    keep = ~rejected
    if keep.sum() < 100:
        raise ValueError("Too many records removed by Williams filter")
    b, pb = cv(X[keep], y[keep], groups[keep], seed, iterations, grouped=False)
    ret = {"paper_before": a, "paper_after": b,
           "williams": {"n_rejected": int(rejected.sum()), "n_retained": int(keep.sum()),
                        "sigma": w["sigma"], "h_threshold": w["h_threshold"],
                        "removed_spectrum_ids": d["merged"].loc[rejected, "sid"].astype(int).tolist()},
           "diagnostic_samples": {"y": y.tolist(), "paper_oof": pa.tolist(),
                                  "leverage": w["h"].tolist(), "standardized_residual": w["standardized"].tolist(),
                                  "removed": rejected.astype(int).tolist()}}
    if strict:
        # Strict version: PCA is fit inside CV on the raw interpolated spectra.
        c, pc = cv(X, y, groups, seed, iterations, grouped=True, fold_pca=True,
                   Zraw=d["raw_spectra"], extra=d["extra"])
        e, pe = cv(X, y, groups, seed, iterations, grouped=True, fold_pca=True,
                   Zraw=d["raw_spectra"], extra=d["extra"], train_filter=True)
        ret["strict_before"] = c
        ret["strict_train_filter"] = e
    return ret


def render(d, result, target, path):
    first = result["seeds"][str(result["seed_list"][0])]
    order = [k for k in ["paper_before", "paper_after", "strict_before", "strict_train_filter"] if k in first]
    labels = {"paper_before": "Paper / raw", "paper_after": "Paper / Williams",
              "strict_before": "Grouped / raw", "strict_train_filter": "Grouped / train-filter"}
    colors = {"paper_before": "#4477AA", "paper_after": "#228833",
              "strict_before": "#CC6677", "strict_train_filter": "#AA7733"}
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    fig, axs = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for i, field in enumerate(["R2", "RMSE", "MAE"]):
        ax = axs[0, i]
        for k, key in enumerate(order):
            vals = [result["seeds"][str(s)][key]["mean_fold"][field] for s in result["seed_list"]]
            ax.scatter(np.full(len(vals), k), vals, s=22, color=colors[key])
            ax.hlines(np.mean(vals), k-.2, k+.2, color="black", lw=1.4)
        ax.set(xticks=range(len(order)), xticklabels=[labels[k] for k in order], title=f"{'ABC'[i]}. Mean-fold {field}")
        ax.tick_params(axis="x", rotation=23)
    data = first["diagnostic_samples"]
    yy, pp = np.asarray(data["y"]), np.asarray(data["paper_oof"])
    axs[1, 0].scatter(yy, pp, s=10, alpha=.5)
    lo, hi = min(yy.min(), pp.min()), max(yy.max(), pp.max())
    axs[1, 0].plot([lo, hi], [lo, hi], "k--", lw=1)
    axs[1, 0].set(xlabel="Observed log10", ylabel="OOF predicted", title="D. Paper-style OOF before filtering")
    flagged = np.asarray(data["removed"], dtype=bool)
    axs[1, 1].scatter(np.asarray(data["leverage"])[~flagged], np.asarray(data["standardized_residual"])[~flagged],
                      s=11, alpha=.5)
    axs[1, 1].scatter(np.asarray(data["leverage"])[flagged], np.asarray(data["standardized_residual"])[flagged],
                      s=20, facecolors="none", edgecolors="red")
    axs[1, 1].axvline(first["williams"]["h_threshold"], ls="--", color="green")
    for q in (-2, 2):
        axs[1, 1].axhline(q, ls="--", color="red")
    axs[1, 1].set(xlabel="Leverage", ylabel="Standardized residual", title="E. Williams selection (full fitted model)")
    axs[1, 2].axis("off")
    notes = [f"Target: {target}", f"Initial: {result['n_initial']} spectra / {result['n_polymers']} polymers",
             f"Paper original: 843 records; cleaned: 806", f"Current: {first['williams']['n_retained']} after Williams",
             "Results use mean-of-fold metric for paper comparison.",
             "Paper-style Williams uses ALL observed labels.",
             "Thus paper-after is NOT unbiased test performance."]
    axs[1, 2].text(.03, .95, "\n\n".join(notes), va="top", fontsize=11, transform=axs[1, 2].transAxes)
    fig.suptitle(f"2_spec_2b | Paper reproduction audit | {target}", fontsize=15)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--target", choices=TARGETS, default="CO2")
    parser.add_argument("--seeds", nargs="+", type=int, default=[40])
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--skip-strict", action="store_true", help="Only reproduce author's notebook protocol")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    base = locate(root, args.input_dir)
    output = Path(args.output_dir).resolve() if args.output_dir else root / "stage2_spec_2b_outputs"
    data = read_data(base, args.target)
    # Fold-local PCA needs original spectra; reverse the exact same interpolation.
    # (This additional load does not change the paper-style features.)
    raw_dir = base / "sources/ftir_prior/data"
    arrays = [np.loadtxt(raw_dir / f"{int(sid)}.csv", delimiter=",") for sid in data["merged"].sid]
    lo, hi = min(a[:, 0].min() for a in arrays), max(a[:, 0].max() for a in arrays)
    grid = np.linspace(lo, hi, data["n_wavenumbers"])
    data["raw_spectra"] = np.stack([interp1d(a[:, 0], a[:, 1], kind="nearest",
                        bounds_error=False, fill_value="extrapolate")(grid) for a in arrays])
    result = {"benchmark": "Jafari et al. 2026; public Bath notebook implementation audit",
              "input_dir": str(base), "output_dir": str(output), "target": args.target,
              "seed_list": args.seeds, "iterations": args.iterations,
              "n_initial": int(len(data["y"])), "n_polymers": int(len(np.unique(data["groups"]))),
              "n_full_spectra": data["n_all_spectra"], "n_pca_components": data["pca_components"],
              "n_wavenumbers": data["n_wavenumbers"],
              "n_family_not_in_paper_list": data["n_family_unrepresented"],
              "python": platform.python_version(), "seeds": {},
              "warnings": [
                  "Author paper describes grouped CV but public notebook uses plain KFold.",
                  "Author notebook fits PCA on all spectra before CV (including test spectra).",
                  "Williams filtering uses full-data fitted residuals and true labels, then re-evaluates the selected data.",
                  "Strict_train_filter uses training labels only and never removes test examples.",
                  "Author paper reports 843 pre-clean and 806 post-clean CO2 records; current Bath mapping yields a different count.",
                  "The published notebook expects 18 precomputed one-hot columns absent from downloaded Dataset.csv; these are reconstructed from categories.",
              ]}
    for seed in args.seeds:
        result["seeds"][str(seed)] = run_one(data, seed, args.iterations, not args.skip_strict)
    output.mkdir(exist_ok=True, parents=True)
    stem = f"2_spec_2b_{args.target.lower()}_paper_reproduction_audit"
    (output / (stem + ".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    render(data, result, args.target, output / (stem + ".png"))
    print(json.dumps({"output": str(output), "n": result["n_initial"],
                      "seed_40_or_first": {k: round(v["mean_fold"]["R2"], 4)
                          for k, v in result["seeds"][str(args.seeds[0])].items() if k.startswith(("paper_", "strict_"))}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
