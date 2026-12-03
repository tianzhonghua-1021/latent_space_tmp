#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_13a | Polymer identification versus property generalization.

Scientific question:
  Why can FTIR PCA -> CO2 prediction work with random spectrum-level KFold,
  but deteriorate under unseen-polymer GroupKFold? Is polymer identity learnable
  from replicate FTIR spectra?

PRIMARY COMPARISONS
  A. Identical fold-local FTIR PCA -> CatBoost regressor: row-random vs
     polymer-disjoint splits; FTIR nearest-spectrum and nearest-polymer-centroid
     identity-transfer baselines under the same splits.
  B. FTIR polymer-ID retrieval accuracy for random held-out spectra, among
     polymers that have at least one training spectrum. An ID lookup using the
     *known* polymer ID is an upper-bound diagnostic, not a usable predictor.
  C. Within-polymer vs between-polymer spectral fingerprint distances; the
     distance AUC does not use property labels and is purely descriptive.

NOTE: All model-side PCA/scaling is FIT ON THE TRAINING FOLD ONLY. Spectra of
     the same polymer share one permeability value; random spectrum splits can
     reward ID recognition or label recall. This is not independent-polymer
     generalization. The optional --family-column is a family-held-out stress
     test only (NOT a validated chemical-scaffold split).

Run in polybench2026 root:
  python 4_latent_13a_polymer_identification_audit.py --target CO2 --threads 4
  python 4_latent_13a_polymer_identification_audit.py --input-dir 2_spec_stage1_reproduction

Outputs exactly ONE PNG and ONE JSON (<10 MB) in 4_latent_13a_outputs.
Dependencies: numpy, pandas, scipy, scikit-learn, catboost, matplotlib, tqdm.
There are no checkpoint or 1_3 pretraining dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.interpolate import interp1d
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

NAME = "4_latent_13a_polymer_identification_audit"
TARGETS = {"CO2": "CO2", "H2": "H2", "He": "He (Barrer)",
           "N2": "N2", "O2": "O2", "CH4": "CH4"}
METHODS = ("CatBoost", "FTIR_1NN", "FTIR_centroid", "Oracle_ID")
PROTOCOLS = ("random", "polymer_group")
COLORS = {"random": "#3a76a6", "polymer_group": "#c2714d"}
LIMIT = 10_000_000


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", type=str, default=None,
                   help="Source root with data/bath1709/{Dataset.csv,graphs.csv} and sources/ftir_prior/data/*.csv")
    p.add_argument("--target", choices=list(TARGETS), default="CO2")
    p.add_argument("--seeds", nargs="+", type=int, default=[40, 42, 123, 2025, 2026])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--ftir-dim", type=int, default=24)
    p.add_argument("--preprocess", choices=["raw", "spectrum_zscore"], default="raw",
                   help="Raw interpolation matches the old CatBoost/PCA experiment; spectrum_zscore is sensitivity option")
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--l2", type=float, default=5.0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--family-column", default=None,
                   help="Optional additional family-held-out CV, if a genuine family metadata column exists")
    p.add_argument("--fingerprint-pairs", type=int, default=6000,
                   help="Max sampled within-polymer pairs and separately between-polymer pairs")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--self-test", action="store_true", help="Run tiny synthetic-data pipeline/IO test")
    a = p.parse_args()
    if a.folds < 2 or a.ftir_dim < 1 or a.iterations < 1 or a.threads < 1 or a.bootstrap < 0:
        p.error("Positive folds (>=2), PCA dimension, iterations and threads are required")
    if len(a.seeds) == 0 or len(set(a.seeds)) != len(a.seeds):
        p.error("Seeds must be unique")
    return a


def find_source(root: Path, specified):
    if specified is not None:
        dirs = [Path(specified).expanduser().resolve()]
    else:
        dirs = [root / "2_spec_stage1_reproduction", root / "2_spec_stage0_preparation", root]
    for base in dirs:
        if ((base / "data" / "bath1709" / "Dataset.csv").is_file() and
            (base / "data" / "bath1709" / "graphs.csv").is_file() and
            (base / "sources" / "ftir_prior" / "data").is_dir()):
            return base
    raise FileNotFoundError(
        "Bath FTIR input not found. Pass --input-dir path-to-source-root; expected "
        "data/bath1709/Dataset.csv, data/bath1709/graphs.csv, sources/ftir_prior/data/*.csv"
    )


def hashfile(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_metadata(base, target):
    table = pd.read_csv(base / "data/bath1709/Dataset.csv")
    graph = pd.read_csv(base / "data/bath1709/graphs.csv", header=None, names=["sid", "Item"])
    if "Item" not in table.columns or TARGETS[target] not in table.columns:
        raise ValueError(f"Source Dataset.csv must contain Item and {TARGETS[target]}")
    if graph.sid.isna().any() or graph.Item.isna().any():
        raise ValueError("graphs.csv contains missing spectrum ID or polymer Item")
    if graph.sid.duplicated().any():
        raise ValueError("graphs.csv spectrum IDs are not unique")
    merged = graph.merge(table, on="Item", how="inner", validate="many_to_one")
    merged[TARGETS[target]] = pd.to_numeric(merged[TARGETS[target]], errors="coerce")
    merged = merged.loc[np.isfinite(merged[TARGETS[target]]) & (merged[TARGETS[target]] > 0)].copy()
    merged = merged.sort_values("sid").reset_index(drop=True)
    if merged.Item.nunique() < 10:
        raise ValueError("Too few polymer identities after target filtering")
    group_value_nunique = merged.groupby("Item")[TARGETS[target]].nunique(dropna=True)
    if (group_value_nunique > 1).any():
        raise ValueError("One Item carries multiple target values: identity label lookup is not well-defined")
    return merged, graph


def spectral_data(base, graph, rows):
    # Same historical union grid + nearest-neighbour interpolation as 2_spec_3.
    # Unsupervised grid construction, no target labels; all source files are read
    # so the union grid matches the original published pipeline.
    directory = base / "sources" / "ftir_prior" / "data"
    all_sids = graph.sid.astype(int).unique()
    observed = {}
    x_min, x_max, n_max = np.inf, -np.inf, 0
    for sid in tqdm(all_sids, desc="Load FTIR spectra", unit="spectrum", leave=False):
        file = directory / f"{int(sid)}.csv"
        if not file.is_file():
            raise FileNotFoundError(f"Missing FTIR spectrum: {file}")
        a = np.loadtxt(file, delimiter=",")
        if a.ndim != 2 or a.shape[1] < 2 or len(a) < 3:
            raise ValueError(f"Bad FTIR spectrum file: {file}")
        a = a[np.argsort(a[:, 0])][:, :2]
        if not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError(f"Nonfinite or non-unique FTIR axis in: {file}")
        observed[int(sid)] = a
        x_min = min(x_min, a[:, 0].min())
        x_max = max(x_max, a[:, 0].max())
        n_max = max(n_max, len(a))
    grid = np.linspace(x_min, x_max, n_max)
    ids = rows.sid.astype(int).to_numpy()
    X = np.stack([
        interp1d(observed[int(sid)][:, 0], observed[int(sid)][:, 1], kind="nearest",
                 bounds_error=False, fill_value="extrapolate")(grid)
        for sid in tqdm(ids, desc="Interpolate cohort", unit="spectrum", leave=False)
    ]).astype(np.float64)
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite FTIR values after interpolation")
    return X, grid


def per_spectrum_zscore(X):
    # Not fitted across samples, hence no train/test parameter leakage.
    m = np.mean(X, axis=1, keepdims=True)
    sd = np.std(X, axis=1, keepdims=True)
    return (X - m) / np.maximum(sd, 1e-8)


def splits(groups, seed, protocol, folds, family=None):
    if protocol == "random":
        yield from KFold(n_splits=folds, shuffle=True, random_state=seed).split(groups)
        return
    grouping = groups if protocol == "polymer_group" else family
    if grouping is None:
        raise RuntimeError("Optional family split requires --family-column")
    if len(np.unique(grouping)) < folds:
        raise ValueError(f"Not enough unique groups for {protocol} with {folds} folds")
    # Use shuffled GroupKFold when supported; older scikit-learn fallback
    # is a deterministic seeded group bin packer for fold variation.
    if "shuffle" in inspect.signature(GroupKFold).parameters:
        yield from GroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(groups, groups=grouping)
    else:
        rng = np.random.default_rng(seed)
        vals, inv, sizes = np.unique(grouping, return_inverse=True, return_counts=True)
        order = rng.permutation(len(vals))
        order = order[np.argsort(-sizes[order], kind="stable")]
        fold_assign = np.empty(len(vals), dtype=int)
        fold_counts = np.zeros(folds, dtype=int)
        for k in order:
            f = int(np.argmin(fold_counts))
            fold_assign[k] = f
            fold_counts[f] += sizes[k]
        for f in range(folds):
            test = np.flatnonzero(fold_assign[inv] == f)
            train = np.flatnonzero(fold_assign[inv] != f)
            yield train, test


def folded_pca(X_train, X_test, dim, seed):
    k = min(dim, X_train.shape[0] - 1, X_train.shape[1])
    if k < 1:
        raise ValueError("Too few training spectra for PCA")
    pca = PCA(n_components=k, svd_solver="randomized", random_state=seed)
    T = pca.fit_transform(X_train)
    E = pca.transform(X_test)
    scaler = StandardScaler().fit(T)
    return scaler.transform(T).astype(np.float32), scaler.transform(E).astype(np.float32), k


def predict_fold(a, b, y, ids, tr, te, params, seed):
    rngs = {}
    ids_tr, ids_te, y_tr = ids[tr], ids[te], y[tr]
    x_tr, x_te, dim = folded_pca(a, b, params.ftir_dim, seed)
    model = CatBoostRegressor(
        iterations=params.iterations, depth=params.depth,
        learning_rate=params.learning_rate, l2_leaf_reg=params.l2,
        loss_function="RMSE", thread_count=params.threads,
        random_seed=seed, verbose=False, allow_writing_files=False)
    model.fit(x_tr, y_tr)
    rngs["CatBoost"] = np.asarray(model.predict(x_te), dtype=float)

    n_neighbors = min(3, len(tr))
    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm="brute", n_jobs=params.threads)
    nn.fit(x_tr)
    nn_ix = nn.kneighbors(x_te, return_distance=False)
    near_group = ids_tr[nn_ix]
    rngs["FTIR_1NN"] = y_tr[nn_ix[:, 0]].astype(float)

    # Nearest polymer centroid is an identity retrieval model, not a regression fit.
    uniq, inv = np.unique(ids_tr, return_inverse=True)
    centers = np.zeros((len(uniq), x_tr.shape[1]), dtype=float)
    np.add.at(centers, inv, x_tr)
    counts = np.bincount(inv)
    centers /= counts[:, None]
    closest = cdist(x_te, centers, metric="euclidean").argmin(axis=1)
    centroid_groups = uniq[closest]
    label_lookup = {g: float(y_tr[ids_tr == g].mean()) for g in uniq}
    rngs["FTIR_centroid"] = np.asarray([label_lookup[g] for g in centroid_groups])

    seen = np.isin(ids_te, uniq)
    fallback = float(y_tr.mean())
    # Uses TEST polymer IDs as an oracle for already-seen labels; diagnostic
    # upper bound only. Cannot be used for unseen polymer prediction.
    rngs["Oracle_ID"] = np.asarray([label_lookup.get(g, fallback) for g in ids_te])
    return rngs, {
        "n_train": len(tr), "n_test": len(te), "pca_dim": dim,
        "n_train_polymers": len(uniq), "n_test_polymers": len(np.unique(ids_te)),
        "test_rows_with_seen_polymer": int(seen.sum()),
        "test_seen_fraction": float(seen.mean()),
        "ftir_1nn_correct_seen": int(np.sum((near_group[:, 0] == ids_te) & seen)),
        "ftir_top3_correct_seen": int(np.sum(np.any(near_group == ids_te[:, None], axis=1) & seen)),
        "ftir_centroid_correct_seen": int(np.sum((centroid_groups == ids_te) & seen)),
    }


def summary_score(y, pred, groups):
    mae = np.mean(np.abs(y - pred))
    df = pd.DataFrame({"group": groups, "y": y, "p": pred})
    grp = df.groupby("group", sort=False).mean(numeric_only=True)
    return {
        "spectrum_R2": float(r2_score(y, pred)),
        "polymer_macro_R2": float(r2_score(grp.y.to_numpy(), grp.p.to_numpy())),
        "spectrum_MAE": float(mae),
        "polymer_macro_MAE": float(np.mean(np.abs(grp.y - grp.p))),
    }


def fingerprint_pairs(X, groups, maximum=6000, seed=4007):
    rng = np.random.default_rng(seed)
    Z = per_spectrum_zscore(X)
    idx = {group: np.flatnonzero(groups == group) for group in np.unique(groups)}
    valid = [group for group, rows in idx.items() if len(rows) >= 2]
    if len(valid) < 2:
        return {"status": "insufficient_repeats", "n_repeat_polymers": len(valid)}
    # Sample polymers uniformly so high-replicate identities do not dominate.
    within = []
    for _ in range(maximum):
        g = valid[int(rng.integers(len(valid)))]
        i, j = rng.choice(idx[g], size=2, replace=False)
        within.append(float(np.sqrt(np.mean((Z[i] - Z[j]) ** 2))))
    between = []
    vals = list(idx)
    for _ in range(maximum):
        k, l = rng.choice(len(vals), size=2, replace=False)
        i = int(rng.choice(idx[vals[k]]))
        j = int(rng.choice(idx[vals[l]]))
        between.append(float(np.sqrt(np.mean((Z[i] - Z[j]) ** 2))))
    within, between = np.asarray(within), np.asarray(between)
    auc = float(roc_auc_score(np.r_[np.ones(len(within)), np.zeros(len(between))],
                              np.r_[-within, -between]))
    return {"status": "ok", "n_repeat_polymers": len(valid),
            "n_within_pairs": len(within), "n_between_pairs": len(between),
            "within_median": float(np.median(within)),
            "between_median": float(np.median(between)),
            "median_ratio_between_over_within": float(np.median(between) / max(np.median(within), 1e-12)),
            "distance_auc_identity_separability": auc,
            "within_distances": within.tolist(), "between_distances": between.tolist()}


def mean_sd(rows, key):
    v = np.asarray([row[key] for row in rows], dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "values_by_seed": [float(q) for q in v]}


def polymer_group_bootstrap(y, pred_random, pred_group, groups, draws, seed=1223):
    if draws <= 0:
        return None
    unique = np.unique(groups)
    yy = np.array([np.mean(y[groups == g]) for g in unique])
    pr = np.array([np.mean(pred_random[groups == g]) for g in unique])
    pg = np.array([np.mean(pred_group[groups == g]) for g in unique])
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(draws):
        sampled = rng.integers(len(unique), size=len(unique))
        if np.std(yy[sampled]) < 1e-8:
            continue
        stats.append(float(r2_score(yy[sampled], pr[sampled]) -
                           r2_score(yy[sampled], pg[sampled])))
    return {"first_seed_group_cluster_bootstrap_gap_CI95":
            [float(v) for v in np.quantile(stats, [.025, .975])]} if stats else None


def draw_png(report, first, fp, png):
    plt.rcParams.update({"font.size": 9.6, "axes.titlesize": 11, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9), constrained_layout=True)
    ax = axes[0, 0]
    methods = ("CatBoost", "FTIR_1NN", "FTIR_centroid", "Oracle_ID")
    names = ("CatBoost", "FTIR 1-NN", "FTIR ID centroid", "Known-ID lookup*")
    pos = np.arange(len(methods))
    for protocol, delta in (("random", -0.19), ("polymer_group", 0.19)):
        vals = [report["summary"][protocol][m]["polymer_macro_R2"]["mean"] for m in methods]
        errs = [report["summary"][protocol][m]["polymer_macro_R2"]["sd"] for m in methods]
        if protocol == "polymer_group":
            vals[-1] = np.nan  # Oracle ID lookup is undefined for unseen polymer IDs
        ax.bar(pos + delta, vals, width=0.36, color=COLORS[protocol],
               label="Random spectra" if protocol == "random" else "Unseen polymer")
        for i in range(len(methods)):
            if np.isfinite(vals[i]) and i != 3:
                ax.errorbar(pos[i] + delta, vals[i], yerr=errs[i], fmt="none", ecolor="black", capsize=2)
    ax.axhline(0, color="black", linewidth=.7, linestyle="--")
    ax.set_xticks(pos, names, rotation=15, ha="right")
    ax.set(ylabel="Polymer-macro held-out R²", title="A | Random versus unseen-polymer prediction")
    ax.legend(fontsize=8)
    ax.text(.01, .02, "*Known-ID label recall: diagnostic upper bound", transform=ax.transAxes,
            fontsize=7.3, va="bottom", color="dimgray")

    ax = axes[0, 1]
    v = report["identity_diagnostics"]["random"]
    bars = [v["test_seen_fraction"], v["ftir_1nn_accuracy_given_seen"],
            v["ftir_top3_accuracy_given_seen"], v["ftir_centroid_accuracy_given_seen"]]
    titles = ["ID present\nin train", "FTIR 1-NN\nID accuracy", "FTIR top-3\nID recall", "FTIR centroid\nID accuracy"]
    ax.bar(np.arange(len(bars)), np.multiply(bars, 100), color=["#919ba6", "#3a76a6", "#5a99ba", "#258a7a"])
    ax.set_xticks(range(len(bars)), titles)
    ax.set_ylim(0, 110)
    for i, v in enumerate(bars):
        ax.text(i, 100*v+2, f"{100*v:.1f}%", ha="center", fontsize=9)
    ax.set(ylabel="Percent of held-out spectra", title="B | Can FTIR recognize polymer identity?")
    ax.text(.02, .02, "ID metrics conditioned on having a train spectrum (except first bar).",
            transform=ax.transAxes, fontsize=7.5, va="bottom", color="dimgray")

    ax = axes[1, 0]
    if fp["status"] == "ok":
        w, b = np.asarray(fp["within_distances"]), np.asarray(fp["between_distances"])
        high = float(np.quantile(np.r_[w, b], .99))
        low = float(min(np.min(w), np.min(b)))
        bins = np.linspace(low, max(high, low + 1e-4), 45)
        ax.hist(w, bins=bins, color="#3a76a6", alpha=.56, density=True, label="Same polymer")
        ax.hist(b, bins=bins, color="#c2714d", alpha=.52, density=True, label="Different polymers")
        ax.axvline(np.median(w), color="#3a76a6", linestyle="--", linewidth=1.2)
        ax.axvline(np.median(b), color="#c2714d", linestyle="--", linewidth=1.2)
        ax.legend(fontsize=8)
        ax.set(xlabel="Per-spectrum z-scored FTIR RMS distance", ylabel="Density",
               title=f"C | FTIR fingerprint separability (AUC={fp['distance_auc_identity_separability']:.3f})")
    else:
        ax.text(.5, .5, "Insufficient within-polymer replicates", ha="center", va="center", transform=ax.transAxes)
        ax.set(title="C | FTIR fingerprint separability")

    ax = axes[1, 1]
    y = np.asarray(first["y"])
    pr = np.asarray(first["random"]["CatBoost"])
    pg = np.asarray(first["polymer_group"]["CatBoost"])
    ax.scatter(y, pr, s=12, alpha=.22, color="#3a76a6", label="Random held-out spectra")
    ax.scatter(y, pg, s=12, alpha=.22, color="#c2714d", label="Unseen polymers")
    limits = [float(min(y.min(), pr.min(), pg.min())), float(max(y.max(), pr.max(), pg.max()))]
    ax.plot(limits, limits, "k--", linewidth=1, label="Ideal")
    ax.set(xlabel="Observed log₁₀ permeability", ylabel="CatBoost out-of-fold prediction",
           title=f"D | Generalization failure (seed {first['seed']})")
    ax.legend(fontsize=8)
    fig.suptitle(f"4_latent_13a | Polymer identification vs unseen-polymer generalization | "
                 f"{report['target']} | {report['cohort']['n_polymers']} polymers / "
                 f"{report['cohort']['n_spectra']} spectra", fontsize=13)
    fig.savefig(png, dpi=175)
    plt.close(fig)


def make_synthetic_source(root):
    rng = np.random.default_rng(202613)
    src = root / "synthetic_Bath"
    ds = src / "data" / "bath1709"
    sp = src / "sources" / "ftir_prior" / "data"
    ds.mkdir(parents=True, exist_ok=True)
    sp.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(700, 3800, 128)
    rows, links = [], []
    sid = 0
    for item in range(100, 124):
        c = rng.normal(size=4)
        y = 10 ** (0.7*c[0] + 0.2*c[1] - 0.15*c[2])
        rows.append({"Item": item, "CO2": y, "Polymer": f"synth_{item}", "SMILES": "*CC*"})
        fingerprint = np.exp(-.5*((grid-(1700+85*c[0]))/30)**2) + .5*np.exp(-.5*((grid-(2700+90*c[1]))/48)**2)
        fingerprint += .12*np.sin(grid/300 + c[2])
        for _ in range(5):
            sid += 1
            sp_row = fingerprint + rng.normal(scale=.017, size=len(grid))
            np.savetxt(sp / f"{sid}.csv", np.column_stack([grid, sp_row]), delimiter=",")
            links.append((sid, item))
    pd.DataFrame(rows).to_csv(ds / "Dataset.csv", index=False)
    pd.DataFrame(links).to_csv(ds / "graphs.csv", index=False, header=False)
    return src


def serialize(obj):
    if isinstance(obj, dict):
        return {str(k): serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serialize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return serialize(obj.tolist())
    if isinstance(obj, float):
        return float(round(obj, 7)) if np.isfinite(obj) else None
    return obj


def main():
    a = arguments()
    root = Path(__file__).resolve().parent
    if a.self_test:
        folder = Path(tempfile.mkdtemp(prefix="13a_synthetic_"))
        src = make_synthetic_source(folder)
        a.input_dir = str(src)
        a.seeds = [40, 42]
        a.folds = 3
        a.iterations = 45
        a.bootstrap = 100
        a.fingerprint_pairs = 400
        print(f"[13a] Self-test: synthetic data from {src}")
    base = find_source(root, a.input_dir)
    output = Path(a.out_dir).expanduser().resolve() if a.out_dir else root / "4_latent_13a_outputs"
    output.mkdir(exist_ok=True, parents=True)
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(a.threads))
    meta, graph = source_metadata(base, a.target)
    X, grid = spectral_data(base, graph, meta)
    if a.preprocess == "spectrum_zscore":
        X = per_spectrum_zscore(X)
    ids = meta.Item.to_numpy()
    y = np.log10(meta[TARGETS[a.target]].to_numpy(dtype=float))
    protocols = list(PROTOCOLS)
    family = None
    if a.family_column:
        if a.family_column not in meta.columns:
            raise ValueError(f"Family column {a.family_column!r} not in Dataset.csv; available {list(meta.columns)}")
        family = meta[a.family_column].fillna("Unknown").astype(str).to_numpy()
        # A polymer must have exactly one family; labels cannot be inferred from y.
        family_counts = pd.DataFrame({"g": ids, "f": family}).groupby("g").f.nunique()
        if (family_counts > 1).any():
            raise ValueError("Inconsistent family assignments within an Item")
        protocols.append("family_group")
    if len(np.unique(ids)) < a.folds or len(y) < a.folds:
        raise ValueError("Number of polymer groups or spectra smaller than folds")
    stats = {p: {m: [] for m in METHODS} for p in protocols}
    fold_audits = {p: [] for p in protocols}
    seed_details = {}
    first = None
    for seed in tqdm(a.seeds, desc="Experiment seeds", unit="seed"):
        pred_by_protocol = {}
        for protocol in protocols:
            oof = {m: np.full(len(y), np.nan, dtype=float) for m in METHODS}
            audits = []
            fold_iter = list(splits(ids, seed, protocol, a.folds, family=family))
            for fold, (tr, te) in enumerate(tqdm(fold_iter, desc=f"{protocol} / seed {seed}", unit="fold", leave=False)):
                if protocol != "random" and np.intersect1d(ids[tr], ids[te]).size:
                    raise AssertionError("Polymer group leakage into strict held-out fold")
                if protocol == "family_group" and np.intersect1d(family[tr], family[te]).size:
                    raise AssertionError("Family leakage into family-held-out fold")
                fitted, audit = predict_fold(X[tr], X[te], y, ids, tr, te, a, seed + fold*1001)
                for m in METHODS:
                    if np.isfinite(oof[m][te]).any():
                        raise AssertionError("Duplicate OOF assignment")
                    oof[m][te] = fitted[m]
                audits.append({"seed": seed, "fold": fold, **audit})
            for m, value in oof.items():
                if not np.isfinite(value).all():
                    raise AssertionError(f"Missing OOF prediction: {protocol}/{m}/seed {seed}")
                stats[protocol][m].append(summary_score(y, value, ids))
            fold_audits[protocol].extend(audits)
            pred_by_protocol[protocol] = oof
        seed_details[str(seed)] = {
            "CatBoost_random_R2": stats["random"]["CatBoost"][-1]["polymer_macro_R2"],
            "CatBoost_polymer_group_R2": stats["polymer_group"]["CatBoost"][-1]["polymer_macro_R2"],
            "CatBoost_gap_random_minus_group":
                stats["random"]["CatBoost"][-1]["polymer_macro_R2"] -
                stats["polymer_group"]["CatBoost"][-1]["polymer_macro_R2"],
        }
        if first is None:
            first = {"seed": seed, "y": y.tolist(),
                     **{p: {m: v.tolist() for m, v in oof.items()} for p, oof in pred_by_protocol.items()}}
    summary = {p: {m: {k: mean_sd(stats[p][m], k)
                          for k in ("spectrum_R2", "polymer_macro_R2", "spectrum_MAE", "polymer_macro_MAE")}
                   for m in METHODS} for p in protocols}
    identity_diagnostics = {}
    for p, rows in fold_audits.items():
        n = sum(row["n_test"] for row in rows)
        seen = sum(row["test_rows_with_seen_polymer"] for row in rows)
        identity_diagnostics[p] = {
            "n_test_rows_across_seeds": n,
            "n_seen_rows_across_seeds": seen,
            "test_seen_fraction": float(seen / max(n, 1)),
            "ftir_1nn_accuracy_given_seen":
                float(sum(row["ftir_1nn_correct_seen"] for row in rows) / max(seen, 1)),
            "ftir_top3_accuracy_given_seen":
                float(sum(row["ftir_top3_correct_seen"] for row in rows) / max(seen, 1)),
            "ftir_centroid_accuracy_given_seen":
                float(sum(row["ftir_centroid_correct_seen"] for row in rows) / max(seen, 1)),
        }
    fp = fingerprint_pairs(X, ids, a.fingerprint_pairs, a.seeds[0]+1007)
    contrasts = {"per_seed_random_minus_polymer_group_CatBoost_polymer_macro_R2":
                 [seed_details[str(s)]["CatBoost_gap_random_minus_group"] for s in a.seeds]}
    contrasts["mean_random_minus_group_CatBoost_polymer_macro_R2"] = float(np.mean(contrasts[
        "per_seed_random_minus_polymer_group_CatBoost_polymer_macro_R2"]))
    contrasts["first_seed_bootstrap"] = polymer_group_bootstrap(y,
        np.asarray(first["random"]["CatBoost"]), np.asarray(first["polymer_group"]["CatBoost"]),
        ids, a.bootstrap, a.seeds[0]+205)
    audit = {"stage": NAME, "target": a.target, "self_test": bool(a.self_test),
        "research_questions": ["Random vs group generalization gap", "FTIR polymer-ID recognizability",
                               "Within vs between polymer FTIR fingerprint separability"],
        "source": {"root": str(base),
                   "Dataset_sha256": hashfile(base / "data/bath1709/Dataset.csv"),
                   "graphs_sha256": hashfile(base / "data/bath1709/graphs.csv")},
        "cohort": {"n_spectra": len(meta), "n_polymers": int(len(np.unique(ids))),
                   "n_spectral_grid_points": len(grid),
                   "spectrum_count_per_polymer": {
                       "min": int(meta.groupby("Item").size().min()),
                       "median": float(meta.groupby("Item").size().median()),
                       "max": int(meta.groupby("Item").size().max())},
                   "n_polymers_with_repeats": int((meta.groupby("Item").size() > 1).sum()),
                   "number_of_target_values_per_polymer_max":
                       int(meta.groupby("Item")[TARGETS[a.target]].nunique().max()),
                   "group_identity_column": "Item"},
        "parameters": {"seeds": a.seeds, "folds": a.folds, "ftir_dim": a.ftir_dim,
                       "preprocess": a.preprocess, "iterations": a.iterations, "depth": a.depth,
                       "learning_rate": a.learning_rate, "l2_leaf_reg": a.l2,
                       "threads": a.threads, "family_column": a.family_column,
                       "fingerprint_pairs_per_class": a.fingerprint_pairs,
                       "bootstrap": a.bootstrap},
        "split_audit": {"protocols": protocols,
                        "random_is_spectrum_row_level": True,
                        "polymer_group_has_zero_train_test_identity_overlap": True,
                        "family_group_is_optional_metadata_stress_test_not_validated_scaffold": True,
                        "pca_fit_on_outer_train_only": True,
                        "pca_scaler_fit_on_outer_train_only": True,
                        "CatBoost_uses_no_test_labels": True,
                        "identity_lookup_IS_DIAGNOSTIC_ORACLE": True},
        "summary": summary, "identity_diagnostics": identity_diagnostics,
        "fingerprint_audit": fp, "contrasts": contrasts,
        "per_seed": seed_details, "outer_fold_details": fold_audits,
        "plot_data": {"first_seed": first},
        "interpretation_limits": [
            "Random KFold can place spectra of the same polymer on both sides and is NOT unseen-polymer prediction.",
            "Known-ID oracle deliberately uses test polymer identity for a diagnostic upper bound; not a deployable model.",
            "A high random R2 does not establish a transferable FTIR-to-property mechanism.",
            "Identity retrieval accuracy is conditioned on the same polymer being present in training.",
            "Polymer-level R2 from row-level random splits does not make the evaluation group-independent.",
            "Within/between RMS fingerprint contrast uses spectra-only information; it is not a conditional-property test.",
            "Original Bath union-grid interpolation uses all unlabeled spectra to define the wavelength grid.",
            "Only one source cohort was tested; source/protocol shifts and independently measured permeability are not controlled."
        ]}
    png = output / f"{NAME}.png"
    result = output / f"{NAME}.json"
    draw_png(audit, first, fp, png)
    payload = json.dumps(serialize(audit), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    size = len(payload.encode("utf-8"))
    if size > LIMIT:
        raise RuntimeError(f"Report JSON {size} bytes exceeds 10 MB; lower --fingerprint-pairs")
    result.write_text(payload, encoding="utf-8")
    if not png.is_file() or not result.is_file():
        raise AssertionError("Missing expected outputs")
    if a.self_test:
        gap = contrasts["mean_random_minus_group_CatBoost_polymer_macro_R2"]
        known = identity_diagnostics["random"]["test_seen_fraction"]
        assert known > .7, f"Synthetic identity overlap too small: {known}"
        assert fp["distance_auc_identity_separability"] > .8, "Synthetic fingerprint audit failed"
        print(f"[13a] Self-test passed | random-known-ID={known:.3f} | gap={gap:.3f}")
    print(f"[13a] {len(meta)} spectra / {len(np.unique(ids))} polymer identities")
    print(f"[13a] CatBoost polymer-macro R2 random="
          f"{summary['random']['CatBoost']['polymer_macro_R2']['mean']:.4f}, "
          f"unseen={summary['polymer_group']['CatBoost']['polymer_macro_R2']['mean']:.4f}")
    print(f"[13a] Output PNG: {png}")
    print(f"[13a] Output JSON: {result} ({size/1e6:.3f} MB)")


if __name__ == "__main__":
    main()
