#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 2C.1 | Independent and group-held-out downstream baselines.

Models: Dummy, Ridge/Logistic, Random Forest, small MLP, plus material-name RF
where name fields are available. NO pretrained Transformer is used here.

Three independent tasks:
  BCPs          -> phase1 (classification; chemical-structure grouped)
  SelfAssembly  -> wfft_Period_nm (regression; sample grouped)
  SpinDB        -> fiber_diameter_nm (regression; DOI grouped)

Exactly one JSON and one 3x3 PNG per run. No model weights or CSV are written.
Only training folds fit imputers, scalers, and categorical vocabularies. Model
selection uses validation data only; test data are evaluated once per model.

PowerShell:
  conda activate polybench26
  python .\2_c_1_independent_baselines.py --data-dir "D:\TJU\Automatic experiment\meso_encoder"
  python .\2_c_1_independent_baselines.py --data-dir "D:\TJU\Automatic experiment\meso_encoder" --quick

Dependencies: pandas numpy matplotlib scikit-learn openpyxl; RDKit only if
2_b_adapter_validation.py is available and used for canonical BCP grouping.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import TransformedTargetRegressor


ROOT = Path(__file__).resolve().parent
BCP_NUMERIC = ["f1", "f2", "Mn", "T"]
SELF_NUMERIC = ["Molecular_weight_A_g_over_mol", "Molecular_weight_B_g_over_mol",
                "BCP_Thickness_nm", "BCP_Annealing_Temperature_C", "BCP_Annealing_Time_s",
                "RCP_Grafting_Temperature_C", "RCP_Grafting_Time_s", "RCP_thickness_nm",
                "PDI_BCP"]
SELF_CATEGORICAL = ["BCP_Solvent", "BCP_Process_Type", "Neat_or_Blend", "Substrate",
                    "Substrate_Neutralization"]
SELF_MATERIAL = ["Polymer_A", "Polymer_B", "Homopolymer_A", "Homopolymer_B"]
SPIN_NUMERIC = ["solution_concentration", "needle_diameter_g", "rotation_speed_rpm",
                "voltage_kv", "flow_rate_ml/h", "tip_collector_distance_cm",
                "temperature_c", "humidity_%"]
SPIN_CATEGORICAL = ["solution_concentration_unit", "needle_type", "collector_type",
                    "is_solvent_blend", "solvent(s)"]
SPIN_MATERIAL = ["polymer(s)"]


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT.parent)
    p.add_argument("--bcp", type=Path, default=None)
    p.add_argument("--self-assembly", type=Path, default=None)
    p.add_argument("--spindb", type=Path, default=None)
    p.add_argument("--bcp-sheet", default="diblock")
    p.add_argument("--bcp-header", type=int, default=1)
    p.add_argument("--output", type=Path, default=ROOT / "stage2c_1_outputs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--quick", action="store_true", help="smoke test, RF=40, MLP=40; not publishable metrics")
    p.add_argument("--min-class", type=int, default=50)
    return p.parse_args()


def locate(explicit, folder, patterns, kind):
    if explicit is not None:
        f = explicit.expanduser().resolve()
        if not f.is_file(): raise FileNotFoundError(f)
        return f
    for base in (folder, ROOT, ROOT.parent, Path.cwd()):
        if not base.is_dir(): continue
        for pattern in patterns:
            candidates = sorted(p for p in base.glob(pattern) if p.is_file() and not p.name.startswith("~$"))
            if candidates: return candidates[0].resolve()
    raise FileNotFoundError(f"Cannot find {kind}; specify its explicit path argument")


def filehash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def finite_json(obj):
    if isinstance(obj, dict): return {str(k): finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [finite_json(v) for v in obj]
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return finite_json(float(obj))
    if isinstance(obj, (np.bool_,)): return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj): return None
    return obj


def standardized_text(s):
    return s.astype("string").fillna("<MISSING>").str.strip().str.lower().replace("", "<MISSING>")


def canonical_bcp_groups(df):
    """Use Stage2B parser's sorted block-unit chemistry if available.

    This is the same general grouping principle as Stage2B.2. If the parser is
    missing, use full BigSMILES groups and disclose weaker isolation.
    """
    path = ROOT / "2_b_adapter_validation.py"
    if not path.is_file():
        return df.BigSMILES.astype(str).to_numpy(), "raw_BigSMILES", None
    try:
        spec = importlib.util.spec_from_file_location("stage2c_bcp_parser", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        map_key = {}
        invalid = []
        for s in df.BigSMILES.unique():
            p = mod.evaluate_unique_bigsmiles(str(s), vocab=None)
            if not p["parse_ok"] or len(p["blocks"]) != 2:
                invalid.append(s)
                map_key[s] = "invalid:" + str(s)
                continue
            blocks = []
            for b in p["blocks"]:
                units = [u.get("canonical_candidate") for u in b["repeat_unit_candidates"]]
                if not b["grammar"].get("ok") or not units or any(v is None for v in units):
                    invalid.append(s)
                    blocks = []
                    break
                blocks.append(tuple(sorted(units)))
            map_key[s] = json.dumps(sorted(blocks)) if blocks else "invalid:" + str(s)
        return df.BigSMILES.map(map_key).to_numpy(), "canonical_block_repeat_unit_sets", invalid
    except (ImportError, ValueError, AttributeError) as exc:
        return df.BigSMILES.astype(str).to_numpy(), "raw_BigSMILES_parser_error", str(exc)


def split_groups(groups, seed, test_size=.20, val_size=.15, y=None, classes=None):
    indexes = np.arange(len(groups))
    # GroupShuffleSplit chooses fractions of *groups*, not fractions of rows.
    # With heavily repeated SEM images, that can produce train < val rows.
    # Sample multiple reproducible group partitions without fitting models,
    # selecting only for group-isolation, row balance, and label *support*.
    chosen, best_cost = None, float("inf")
    n = len(groups)
    for attempt in range(160):
        outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed+10*attempt)
        trainval, test = next(outer.split(indexes, groups=groups))
        inner = GroupShuffleSplit(n_splits=1, test_size=val_size/(1-test_size), random_state=seed+10*attempt+1)
        train_rel, val_rel = next(inner.split(trainval, groups=groups[trainval]))
        candidate = {"train": trainval[train_rel], "val": trainval[val_rel], "test": test}
        fracs = np.array([len(candidate[z])/n for z in ("train", "val", "test")])
        cost = float(np.sum(np.abs(fracs - [1-val_size-test_size, val_size, test_size])))
        if y is not None and classes is not None:
            for part in ("train", "val", "test"):
                absent = set(classes) - set(y[candidate[part]])
                cost += (4.0 if part == "train" else .4) * len(absent)
        if cost < best_cost:
            chosen, best_cost = candidate, cost
    split = chosen
    sets = {name: set(groups[idx]) for name, idx in split.items()}
    if (sets["train"] & sets["val"]) or (sets["train"] & sets["test"]) or (sets["val"] & sets["test"]):
        raise AssertionError("Group leakage detected")
    return split


def process_features(df, numeric, categorical, include_material=None):
    cols_n = [c for c in numeric if c in df]
    cols_c = [c for c in [*categorical, *(include_material or [])] if c in df]
    data = df[[*cols_n, *cols_c]].copy()
    for c in cols_n: data[c] = pd.to_numeric(data[c], errors="coerce")
    for c in cols_c: data[c] = standardized_text(data[c]).astype(object)
    return data, cols_n, cols_c


def preprocessor(cols_n, cols_c):
    branches = []
    if cols_n:
        branches.append(("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler())]), cols_n))
    if cols_c:
        branches.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cols_c))
    return ColumnTransformer(branches, remainder="drop", sparse_threshold=0)


def model_spec(task, seed, jobs, quick):
    if task == "classification":
        return {
            "Dummy": DummyClassifier(strategy="most_frequent"),
            "Linear": LogisticRegression(max_iter=1200, class_weight="balanced"),
            "RF": RandomForestClassifier(n_estimators=40 if quick else 180, min_samples_leaf=2,
                                         class_weight="balanced_subsample", n_jobs=jobs, random_state=seed),
            "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=40 if quick else 180,
                                 early_stopping=True, n_iter_no_change=12,
                                 random_state=seed, learning_rate_init=7e-4),
        }
    return {
        "Dummy": DummyRegressor(strategy="mean"),
        "Linear": Ridge(alpha=10.),
        "RF": RandomForestRegressor(n_estimators=40 if quick else 180, min_samples_leaf=2,
                                    n_jobs=jobs, random_state=seed),
        "MLP": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=40 if quick else 180,
                            early_stopping=True, n_iter_no_change=12,
                            random_state=seed, learning_rate_init=7e-4),
    }


def score(y, pred, task, labels=None):
    if task == "classification":
        return {"macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(y, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
                "n": int(len(y))}
    return {"r2": float(r2_score(y, pred)) if len(y) > 1 else None,
            "mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "n": int(len(y))}


def evaluate(name, df, y, groups, task, numeric, categorical, material, args, y_labels=None):
    split = split_groups(groups, args.seed, y=y if task == "classification" else None,
                         classes=y_labels if task == "classification" else None)
    info = {"name": name, "task": task, "split_policy": None,
            "split": {k: {"rows": len(v), "unique_groups": len(set(groups[v]))} for k, v in split.items()},
            "feature_sets": {}, "models": {}, "warnings": []}
    if task == "classification":
        for k, idx in split.items():
            counts = Counter(y[idx])
            info["split"][k]["labels"] = {str(l): int(counts.get(l, 0)) for l in y_labels}
        missing_train = sorted(set(y_labels) - set(y[split["train"]]))
        missing_val = sorted(set(y_labels) - set(y[split["val"]]))
        if missing_train:
            raise RuntimeError(f"{name}: train split has no samples for {missing_train}; use another seed")
        if missing_val:
            info["warnings"].append(f"Some validation classes missing: {missing_val}. Macro-F1 includes all classes; interpretation limited.")

    # process-only baseline, then optional material-name augmentation.
    feature_variants = {"process_only": None}
    if material: feature_variants["process_plus_names"] = material
    preds = {}
    for feature_set, names in feature_variants.items():
        x, ncols, ccols = process_features(df, numeric, categorical, names)
        info["feature_sets"][feature_set] = {"numeric": ncols, "categorical": ccols,
            "missing_fraction": {z: float(df[z].isna().mean()) for z in [*ncols, *ccols]}}
        for mname, algorithm in model_spec(task, args.seed, args.jobs, args.quick).items():
            # Avoid duplicating Dummy/Linear/MLP for material baseline; the
            # name-augmented RF is a targeted ablation only.
            if feature_set != "process_only" and mname != "RF": continue
            key = mname if feature_set == "process_only" else "RF_plus_names"
            pipeline = Pipeline([("preprocess", preprocessor(ncols, ccols)), ("model", algorithm)])
            # Stable MLP/Ridge regression: target scaler is fit on TRAIN ONLY.
            # Predictions are inverse-transformed to original physical units.
            if task == "regression" and mname in {"MLP", "Linear"}:
                pipeline = TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())
            with warnings.catch_warnings(record=True) as logged:
                warnings.simplefilter("always")
                pipeline.fit(x.iloc[split["train"]], y[split["train"]])
            pred = {part: pipeline.predict(x.iloc[ids]) for part, ids in split.items()}
            preds[key] = pred
            info["models"][key] = {
                "feature_set": feature_set,
                "scores": {part: score(y[ids], pred[part], task, labels=y_labels) for part, ids in split.items()},
                "fit_warnings": sorted(set(str(w.message)[:300] for w in logged))[:6],
            }
            val_metric = info["models"][key]["scores"]["val"]["macro_f1" if task == "classification" else "mae"]
            print(f"[{name}] {key:14s} val {'F1' if task=='classification' else 'MAE'}={val_metric:.4f}", flush=True)

    metric = "macro_f1" if task == "classification" else "mae"
    sign = 1 if task == "classification" else -1
    best = max(info["models"], key=lambda k: sign*info["models"][k]["scores"]["val"][metric])
    info["selected_by_validation"] = best
    # Predictions are stored as bounded summary data in JSON. No CSV emitted.
    info["test_prediction_preview"] = {"true": y[split["test"]][:20].tolist(),
                                       "pred": preds[best]["test"][:20].tolist()}
    return info, y[split["test"]], preds[best]["test"]


def dataframe_stats(df, y, group):
    return {"n_rows": len(df), "n_groups": len(set(group)),
            "target_nonmissing": int(pd.Series(y).notna().sum()),
            "group_top_counts": {str(k): int(v) for k,v in Counter(group).most_common(10)}}


def visualization(results, parity, path):
    fig, aa = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    a = aa.ravel()
    fig.suptitle("Stage 2C.1 | Independent group-held-out baselines", fontsize=19)
    for i, dataset in enumerate(["BCPs", "SelfAssembly", "SpinDB"]):
        res = results[dataset]
        models = list(res["models"])
        scores = {m: res["models"][m]["scores"]["test"] for m in models}
        metrics = (["macro_f1", "accuracy"] if dataset == "BCPs" else ["r2", "mae"])
        for col, met in enumerate(metrics):
            ax = a[i*3+col]
            values = [scores[m][met] for m in models]
            ax.bar(range(len(models)), values, color="#4b9e95" if col == 0 else "#d59d58")
            ax.set_xticks(range(len(models)), models, rotation=20, ha="right", fontsize=9)
            ax.set_title(f"{'ABCDEFGHI'[i*3+col]} | {dataset} Test {met}")
            if met in ("macro_f1", "accuracy"): ax.set_ylim(0, 1)
            ax.axhline(0, color="#555", linewidth=.8)
        ax = a[i*3+2]
        truth, pred = parity[dataset]
        if dataset == "BCPs":
            cm = np.array(res["models"][res["selected_by_validation"]]["scores"]["test"]["confusion_matrix"])
            im = ax.imshow(cm, cmap="Blues")
            labels = res["labels"]
            ax.set_xticks(range(len(labels)), labels, rotation=50, ha="right", fontsize=8)
            ax.set_yticks(range(len(labels)), labels, fontsize=8)
            fig.colorbar(im, ax=ax, fraction=.05)
            ax.set_title("C | BCPs val-selected test confusion")
        else:
            rng = np.random.default_rng(42)
            n = min(len(truth), 900)
            index = rng.choice(len(truth), n, replace=False)
            ax.scatter(np.asarray(truth)[index], np.asarray(pred)[index], s=12, alpha=.38, color="#4f9e97")
            lo, hi = min(np.min(truth), np.min(pred)), max(np.max(truth), np.max(pred))
            ax.plot([lo,hi], [lo,hi], "--", color="#555", linewidth=1)
            ax.set_xlabel("True")
            ax.set_ylabel("Predicted")
            ax.set_title(f"{'F' if dataset=='SelfAssembly' else 'I'} | Val-selected test parity")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    cfg = cli()
    base = cfg.data_dir.expanduser().resolve()
    files = {
        "BCPs": locate(cfg.bcp, base, ["BCPs.xlsx", "BCPs*.xlsx"], "BCPs"),
        "SelfAssembly": locate(cfg.self_assembly, base, ["Enabling data-driven design of block copolymer self-assembly*.csv", "*block copolymer self-assembly*.csv"], "SelfAssembly"),
        "SpinDB": locate(cfg.spindb, base, ["Cogni-e-SpinDB*.csv", "*SpinDB*.csv"], "SpinDB"),
    }
    df = {
        "BCPs": pd.read_excel(files["BCPs"], sheet_name=cfg.bcp_sheet, header=cfg.bcp_header),
        "SelfAssembly": pd.read_csv(files["SelfAssembly"], sep=";", low_memory=False),
        "SpinDB": pd.read_csv(files["SpinDB"], sep=",", low_memory=False),
    }
    for d in df.values(): d.columns = [str(c).strip() for c in d.columns]
    out = cfg.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    json_out = out / "2_c_1_independent_baselines.json"
    png_out = out / "2_c_1_independent_baselines.png"
    results, parity, audits = {}, {}, {}

    # BCP task: 7 common phases, no structure in the process-only features.
    b = df["BCPs"].dropna(subset=["BigSMILES", "phase1", "f1", "f2", "Mn", "T"]).copy()
    b["phase1"] = standardized_text(b.phase1)
    b = b[pd.to_numeric(b.Mn, errors="coerce") > 0].copy()
    common = b.phase1.value_counts()
    phases = sorted(common[common >= cfg.min_class].index.tolist())
    b = b[b.phase1.isin(phases)].reset_index(drop=True)
    b_groups, grouping, rejected = canonical_bcp_groups(b)
    # Integer classes avoid sklearn MLPClassifier's internal np.isnan() issue
    # with object/string labels in recent releases; class order is explicit.
    by = b.phase1.map({label: i for i, label in enumerate(phases)}).to_numpy(dtype=np.int64, copy=True)
    results["BCPs"], *parts = evaluate("BCPs", b, by, b_groups, "classification", BCP_NUMERIC, [], [], cfg, y_labels=list(range(len(phases))))
    results["BCPs"]["labels"] = phases
    results["BCPs"]["split_policy"] = grouping + " + GroupShuffleSplit"
    parity["BCPs"] = tuple(parts)
    audits["BCPs"] = {**dataframe_stats(b, by, b_groups), "original_rows": len(df["BCPs"]),
                       "excluded_rare_phase_rows": int(len(df["BCPs"])-len(b)),
                       "canonical_grouping_fallback": rejected}

    # Self-assembly: SEM-derived targets are forbidden from features.
    s = df["SelfAssembly"].copy()
    s["wfft_Period_nm"] = pd.to_numeric(s["wfft_Period_nm"], errors="coerce")
    s = s[np.isfinite(s["wfft_Period_nm"]) & (s["wfft_Period_nm"] > 0)].copy().reset_index(drop=True)
    sg = standardized_text(s["Sample_name"]).to_numpy()
    sy = s.wfft_Period_nm.to_numpy(dtype=np.float64, copy=True)
    results["SelfAssembly"], *parts = evaluate("SelfAssembly", s, sy, sg, "regression", SELF_NUMERIC, SELF_CATEGORICAL, SELF_MATERIAL, cfg)
    results["SelfAssembly"]["split_policy"] = "Sample_name GroupShuffleSplit; SEM image rows from same sample never cross splits"
    parity["SelfAssembly"] = tuple(parts)
    audits["SelfAssembly"] = {**dataframe_stats(s, sy, sg), "original_rows": len(df["SelfAssembly"]),
                              "n_unique_sample_name": int(s.Sample_name.nunique()),
                              "n_unique_image_name": int(s.Image_Name.nunique()) if "Image_Name" in s else None}

    # Electrospinning: no post-outcome fiber diameter variation or tail labels
    # among features; DOI grouping guards against paper-level duplication.
    e = df["SpinDB"].copy()
    e["fiber_diameter_nm"] = pd.to_numeric(e["fiber_diameter_nm"], errors="coerce")
    e = e[np.isfinite(e.fiber_diameter_nm) & (e.fiber_diameter_nm > 0)].copy().reset_index(drop=True)
    eg = standardized_text(e["doi"]).to_numpy()
    ey = e.fiber_diameter_nm.to_numpy(dtype=np.float64, copy=True)
    results["SpinDB"], *parts = evaluate("SpinDB", e, ey, eg, "regression", SPIN_NUMERIC, SPIN_CATEGORICAL, SPIN_MATERIAL, cfg)
    results["SpinDB"]["split_policy"] = "DOI GroupShuffleSplit; literature groups do not cross splits"
    parity["SpinDB"] = tuple(parts)
    audits["SpinDB"] = {**dataframe_stats(e, ey, eg), "original_rows": len(df["SpinDB"]),
                        "concentration_units": dict(Counter(e.solution_concentration_unit.fillna("<MISSING>").astype(str)))}

    report = {
        "stage": "2C.1_independent_downstream_baselines",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg.seed, "quick": cfg.quick,
        "input": {k: {"path": str(v), "sha256": filehash(v)} for k,v in files.items()},
        "tasks": results, "data_audits": audits,
        "selection": "Choose best per dataset ONLY by validation macro-F1 (classification) or MAE (regression); test not used for selection",
        "limitations": [
            "BCPs group isolation is based on canonical candidate repeat-unit sets when Stage2B parser is available; does not guarantee scaffold novelty.",
            "SEM self-assembly images are repeated measures. Sample_name split reduces but may not eliminate overlap among equivalent preparations with different names.",
            "Self-assembly contains nearly exclusively PS-PMMA; process baseline cannot establish learned chemistry effects.",
            "SpinDB DOI grouping is strict but can expose severe publication-domain shift. Polymer-held-out study is future work.",
            "BCPs class imbalance and absence of classes in held-out sets can destabilize macro-F1.",
            "Concentration values in wt% and w/v% are NOT converted; unit is represented categorically.",
            "SelfAssembly wfft_Period_nm is derived from SEM FFT; no image-derived measurements are used as inputs.",
            "One random seed and one split cannot establish statistically stable generalization; repeat grouped splits before making transfer claims.",
            "This is strictly a CPU supervised baseline; no Stage1 weights, PSMILES mappings or transformer features are used.",
        ],
        "outputs": {"json": json_out.name, "png": png_out.name},
    }
    visualization(results, parity, png_out)
    json_out.write_text(json.dumps(finite_json(report), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[DONE] {json_out}\n[DONE] {png_out}", flush=True)


if __name__ == "__main__":
    main()
