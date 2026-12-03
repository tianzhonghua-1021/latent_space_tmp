#!/usr/bin/env python3
r"""PolyBench26 Stage 1.1: CPU-friendly property prediction baselines.

Run on Windows / PowerShell, in polybench26 directory:
    python 1_1_baseline.py
    python 1_1_baseline.py --quick

Input: PolymerBenchmark2026/stage0_2_outputs/0_2_master.csv
Output: stage1_1_outputs/ (JSON, CSV, PNG; original files unchanged)

Important design decisions:
- Ridge, RF and MLP use *exactly the same* split/feature matrix per target.
- Features: component-wise Morgan fingerprints, composition-weighted mean,
  presence/max and architecture one-hot; no property targets used as features.
- Missing targets are excluded independently per task. Target scaling fits
  train rows only. RF is fitted in original target units.
- These are structural baselines, not trained polymer encoders.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# Limit BLAS oversubscription before NumPy/sklearn imports, not the RF worker count.
for env_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(env_name, "4")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

PROPS = ["Cp", "Cv", "Rg", "density", "refractive_index", "Tg_K", "EA", "IP", "electron_aff", "ionization_energy"]
ARCHES = ["homopolymer", "alternating", "random", "block", "unspecified"]
COLORS = {"Dummy": "#999999", "Ridge": "#4779AE", "RF": "#45A084", "MLP": "#D18B3E"}


def parse_args():
    p = argparse.ArgumentParser(description="PolyBench26 Stage 1.1 supervised property baselines")
    p.add_argument("--data", type=Path, default=None, help="0_2_master.csv; autodetect by default")
    p.add_argument("--out", type=Path, default=None, help="Output directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bits", type=int, default=1024)
    p.add_argument("--radius", type=int, default=2)
    p.add_argument("--jobs", type=int, default=8, help="RF threads; 8 recommended for Ultra 7 155H")
    p.add_argument("--trees", type=int, default=120)
    p.add_argument("--mlp-epochs", type=int, default=140, help="Maximum sklearn MLP iterations")
    p.add_argument("--quick", action="store_true", help="Smoke test: 50 trees, 50 MLP iterations, max 10k train rows per property")
    p.add_argument("--only", nargs="*", default=None, help="Optional property subset, e.g. --only density Tg_K")
    p.add_argument("--skip-mlp", action="store_true")
    p.add_argument("--skip-rf", action="store_true")
    p.add_argument("--no-cache", action="store_true", help="Recompute Morgan fingerprints")
    return p.parse_args()


def find_data(candidate):
    paths = [candidate] if candidate else []
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        paths += [base / "PolymerBenchmark2026" / "stage0_2_outputs" / "0_2_master.csv",
                  base / "stage0_2_outputs" / "0_2_master.csv"]
    for path in paths:
        if path is not None and path.is_file():
            return path.resolve()
    raise FileNotFoundError("Cannot find 0_2_master.csv. Supply --data with its full path.")


def validate_master(df, properties):
    needed = ["record_id", "chemistry_group", "split", "architecture", "monomers_json", "fractions_json"]
    absent = [c for c in needed if c not in df]
    if absent:
        raise ValueError(f"Missing required columns: {absent}")
    if df.record_id.duplicated().any():
        raise ValueError("Duplicate record_id: stage0_2 master is not unique")
    if not set(df.split.unique()).issubset({"train", "val", "test"}):
        raise ValueError("Unexpected split labels")
    if any(not set(df.loc[df.split == s, "chemistry_group"]).isdisjoint(
            set(df.loc[df.split != s, "chemistry_group"])) for s in ("train", "val", "test")):
        raise ValueError("CHEMISTRY GROUP LEAKAGE: same group appears in multiple splits")
    if not properties:
        raise ValueError("No recognized property columns found")
    print(f"[OK] {len(df):,} rows, {df.chemistry_group.nunique():,} chemical groups; split isolation passed")


def components(row):
    try:
        monos = json.loads(row["monomers_json"])
        frac = json.loads(row["fractions_json"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Bad monomer JSON in {row['record_id']}: {exc}") from exc
    if not isinstance(monos, list) or not monos:
        return [], []
    if not isinstance(frac, list) or len(frac) != len(monos) or not frac:
        # For alternating polymers with unspecified ratio, use equal weights as a
        # representation-only proxy; never claim it was an observed composition.
        frac = [1 / len(monos)] * len(monos)
    else:
        frac = np.asarray(frac, dtype=float)
        if not np.isfinite(frac).all() or (frac < 0).any() or frac.sum() <= 0:
            return [], []
        frac = (frac / frac.sum()).tolist()
    return monos, frac


def generate_features(df, bits, radius, output, use_cache):
    cache = output / f"1_1_morgan_{bits}_r{radius}.npz"
    if use_cache and cache.is_file():
        z = np.load(cache, allow_pickle=False)
        if (len(z["record_ids"]) == len(df) and
                np.array_equal(z["record_ids"], df.record_id.to_numpy(dtype=str))):
            print(f"[CACHE] Loaded aligned fingerprint matrix: {cache.name}")
            return z["X"], z["valid"].astype(bool), z["fraction_proxy"].astype(bool)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    cached_fps = {}
    X = np.zeros((len(df), bits * 2 + len(ARCHES) + 2), dtype=np.float32)
    valid = np.zeros(len(df), dtype=bool)
    proxy = np.zeros(len(df), dtype=bool)
    for i, (_, row) in enumerate(df.iterrows()):
        mono, weights = components(row)
        if not mono:
            continue
        # A missing composition is represented by equal mixture, tracked in JSON.
        try:
            raw_ratio = json.loads(row["fractions_json"])
            proxy[i] = not isinstance(raw_ratio, list) or len(raw_ratio) != len(mono)
        except (TypeError, ValueError):
            proxy[i] = True
        fps = []
        for smi in mono:
            if smi not in cached_fps:
                mol = Chem.MolFromSmiles(smi)
                cached_fps[smi] = np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.float32) if mol is not None else None
            if cached_fps[smi] is None:
                fps = []
                break
            fps.append(cached_fps[smi])
        if not fps:
            continue
        arr = np.stack(fps)
        X[i, :bits] = np.average(arr, axis=0, weights=weights)
        X[i, bits:bits * 2] = arr.max(axis=0)
        arch = str(row["architecture"])
        X[i, bits * 2 + (ARCHES.index(arch) if arch in ARCHES else ARCHES.index("unspecified"))] = 1
        X[i, -2] = len(mono)
        X[i, -1] = -sum(w * np.log(max(w, 1e-12)) for w in weights)
        valid[i] = True
        if i and i % 10000 == 0:
            print(f"[FEATURES] {i:,}/{len(df):,}; unique monomer fingerprints cached: {len(cached_fps):,}", flush=True)
    np.savez_compressed(cache, X=X, valid=valid, fraction_proxy=proxy,
                        record_ids=df.record_id.to_numpy(dtype=str))
    return X, valid, proxy


def metrics(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return {"n": len(y), "MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": float(r2_score(y, pred)) if len(y) >= 2 else None}


def make_model(name, args, y_scale):
    if name == "Dummy":
        return DummyRegressor(strategy="mean")
    if name == "Ridge":
        return Ridge(alpha=10.0, solver="lsqr")
    if name == "RF":
        return RandomForestRegressor(n_estimators=50 if args.quick else args.trees,
                                     min_samples_leaf=2, max_features=.7,
                                     max_depth=24, n_jobs=max(1, args.jobs), random_state=args.seed)
    if name == "MLP":
        return MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3,
                            learning_rate_init=1e-3, batch_size=256, early_stopping=True,
                            validation_fraction=.1, n_iter_no_change=12,
                            max_iter=50 if args.quick else args.mlp_epochs, random_state=args.seed)
    raise KeyError(name)


def plot_results(scores, preds, props, output):
    # Panel 1: MAE per property, independent units — use normalized MAE to compare tasks.
    fig, axs = plt.subplots(2, 3, figsize=(19, 11), dpi=150, constrained_layout=True)
    for ax, prop in zip(axs.flat, props):
        data = [(p["y_true"], p["y_pred"]) for p in preds if p["property"] == prop and p["model"] == "RF" and p["split"] == "test"]
        if data:
            y = np.array([a for a, b in data], float)
            yp = np.array([b for a, b in data], float)
            # Scatter cap for a responsive PDF/PNG on consumer CPUs.
            rng = np.random.default_rng(42)
            ids = rng.choice(len(y), size=min(1800, len(y)), replace=False)
            ax.scatter(y[ids], yp[ids], s=8, alpha=.35, color=COLORS["RF"], rasterized=True)
            lo, hi = min(float(y.min()), float(yp.min())), max(float(y.max()), float(yp.max()))
            ax.plot([lo, hi], [lo, hi], "--", lw=1.2, color="#666666")
            score = next((s for s in scores if s["property"] == prop and s["model"] == "RF" and s["split"] == "test"), None)
            if score:
                ax.set_title(f"{prop} | RF test R²={score['R2']:.3f}, MAE={score['MAE']:.3g}")
        else:
            ax.text(.5, .5, "No RF predictions", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(prop)
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
    for ax in axs.flat[len(props):]:
        ax.axis("off")
    fig.suptitle("Stage 1.1 | Random Forest held-out test parity", fontsize=18)
    fig.savefig(output / "1_1_parity_panels.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    test = [s for s in scores if s["split"] == "test"]
    fig, axs = plt.subplots(2, 3, figsize=(19, 10), dpi=150, constrained_layout=True)
    for ax, prop in zip(axs.flat, props):
        ss = [s for s in test if s["property"] == prop]
        names = [s["model"] for s in ss]
        ax.bar(names, [s["R2"] for s in ss], color=[COLORS[n] for n in names])
        ax.axhline(0, color="#777777", linewidth=1)
        ax.set_title(f"{prop} | test R²")
        ax.tick_params(axis="x", rotation=15)
    for ax in axs.flat[len(props):]:
        ax.axis("off")
    fig.suptitle("Stage 1.1 | Model comparison", fontsize=18)
    fig.savefig(output / "1_1_comparison_panels.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    source = find_data(args.data)
    out = (args.out or source.parent.parent / "stage1_1_outputs").resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"[CONFIG] CPU jobs={args.jobs}, RF trees={50 if args.quick else args.trees}, quick={args.quick}")
    print(f"[SOURCE] {source}")
    df = pd.read_csv(source, low_memory=False)
    properties = [p for p in PROPS if p in df.columns and (args.only is None or p in args.only)]
    validate_master(df, properties)
    X, valid, proxy = generate_features(df, args.bits, args.radius, out, not args.no_cache)
    if not valid.any():
        raise RuntimeError("No valid Morgan graphs")
    print(f"[FEATURES] {int(valid.sum()):,}/{len(valid):,} valid; {int(proxy.sum()):,} equal-weight proxy compositions")
    all_scores, all_preds, task_metadata = [], [], {}
    model_names = ["Dummy", "Ridge"] + ([] if args.skip_rf else ["RF"]) + ([] if args.skip_mlp else ["MLP"])
    rng = np.random.default_rng(args.seed)
    for property_name in properties:
        y = pd.to_numeric(df[property_name], errors="coerce").to_numpy(dtype=float)
        eligible = valid & np.isfinite(y)
        idx = {}
        for split in ("train", "val", "test"):
            chosen = np.flatnonzero(eligible & df.split.eq(split).to_numpy())
            if args.quick and split == "train" and len(chosen) > 10000:
                chosen = np.sort(rng.choice(chosen, 10000, replace=False))
            idx[split] = chosen
        if min(len(idx[s]) for s in idx) < 3:
            print(f"[SKIP] {property_name}: fewer than 3 labeled samples in some partition")
            task_metadata[property_name] = {"status": "skipped", "sizes": {s: len(v) for s, v in idx.items()}}
            continue
        y_scaler = StandardScaler().fit(y[idx["train"]].reshape(-1, 1))
        # StandardScaler is fit on training fingerprint features only.
        x_scaler = StandardScaler().fit(X[idx["train"]])
        task_metadata[property_name] = {"status": "trained", "sizes": {s: len(v) for s, v in idx.items()},
                                        "train_y_mean": float(y_scaler.mean_[0]), "train_y_std": float(y_scaler.scale_[0])}
        print(f"\n[TASK] {property_name}: {task_metadata[property_name]['sizes']}", flush=True)
        for name in model_names:
            begin = time.perf_counter()
            model = make_model(name, args, y_scaler)
            model_uses_scaling = name in ("Ridge", "MLP")
            fit_x = x_scaler.transform(X[idx["train"]]) if model_uses_scaling else X[idx["train"]]
            fit_y = y_scaler.transform(y[idx["train"]].reshape(-1, 1)).ravel() if model_uses_scaling else y[idx["train"]]
            with warnings.catch_warnings(record=True) as warns:
                warnings.simplefilter("always")
                model.fit(fit_x, fit_y)
            sec = time.perf_counter() - begin
            for split in ("train", "val", "test"):
                ids = idx[split]
                eval_x = x_scaler.transform(X[ids]) if model_uses_scaling else X[ids]
                pred = np.asarray(model.predict(eval_x), dtype=float)
                if model_uses_scaling:
                    pred = y_scaler.inverse_transform(pred.reshape(-1, 1)).ravel()
                score = {"property": property_name, "model": name, "split": split,
                         **metrics(y[ids], pred), "fit_seconds": sec}
                all_scores.append(score)
                if split in ("val", "test"):
                    for j, target, yhat in zip(ids, y[ids], pred):
                        all_preds.append({"record_id": str(df.iloc[j].record_id),
                                          "property": property_name, "model": name, "split": split,
                                          "architecture": str(df.iloc[j].architecture),
                                          "y_true": float(target), "y_pred": float(yhat)})
            test_score = all_scores[-1]
            print(f"  {name:5s} | test R²={test_score['R2']:+.4f}, MAE={test_score['MAE']:.5g} | fit {sec:.1f}s", flush=True)
            if warns:
                print(f"    [WARN] {warns[-1].message}")

    pd.DataFrame(all_scores).to_csv(out / "1_1_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_preds).to_csv(out / "1_1_predictions.csv", index=False, encoding="utf-8-sig")
    completed = [p for p in properties if task_metadata.get(p, {}).get("status") == "trained"]
    if completed:
        plot_results(all_scores, all_preds, completed, out)
    summary = {"script": "1_1_baseline.py", "created_utc": datetime.now(timezone.utc).isoformat(),
               "source_csv": str(source), "n_rows": len(df), "n_graph_valid": int(valid.sum()),
               "n_equal_weight_proxy": int(proxy.sum()), "split_counts": dict(Counter(df.split)),
               "architecture_counts": dict(Counter(df.architecture)), "rdkit_version": rdBase.rdkitVersion,
               "configuration": vars(args) | {"data": str(source), "out": str(out)},
               "tasks": task_metadata, "scores": all_scores,
               "notes": ["Different tasks have different units; compare within each target only.",
                         "Tg originates from a different label source than MD properties.",
                         "Structure split prevents exact identity leakage, not chemical-family leakage.",
                         "Missing monomer fractions are represented by equal weights; proxies are counted.",
                         "Architecture and source are correlated; interpret pooled scores cautiously."]}
    (out / "1_1_baseline.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[DONE] Outputs in {out}")


if __name__ == "__main__":
    main()
