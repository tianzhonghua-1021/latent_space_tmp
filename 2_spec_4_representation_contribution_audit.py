"""Stage2-4: reliability and attribution audit of Stage1 polymer representations.

Place beside 2_spec_3_polymer_rep_fusion.py and 1_3_transformer_pretraining.py
in polybench2026. Original data and checkpoint stay in their existing folders.

PowerShell (one line):
python 2_spec_4_representation_contribution_audit.py --target CO2 --seeds 40 42 123 2025 2026 --iterations 400 --bootstrap 2000

Writes exactly one PNG and one JSON in stage2_spec_4_outputs.
"""
from __future__ import annotations

import argparse
import hashlib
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


NAMES = ["S_FTIR_FAMILY", "T_FTIR_TRAINED", "U_FTIR_UNTRAINED",
         "G_FTIR_MORGAN", "F_FTIR_TRAINED_MORGAN", "P_TRAINED_ONLY",
         "R_FTIR_RANDOM_VECTOR", "H_FTIR_RAW_TOKENS"]
SHORT = ["FTIR+Family", "FTIR+Trained", "FTIR+Untrained", "FTIR+Morgan",
         "FTIR+Trained+Morgan", "Trained only", "FTIR+Random", "FTIR+Raw tokens"]


def load_stage3(root):
    path = root / "2_spec_3_polymer_rep_fusion.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Stage3 script: {path}")
    spec = importlib.util.spec_from_file_location("stage3_spec_reuse", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_ids(legacy, merged, vocab, max_len, attachment_mode):
    # Reproduce Stage3 tokenization exactly; NEVER use gas targets here.
    polymers = merged.drop_duplicates("Item").sort_values("Item")[["Item", "SMILES"]]
    ids = np.zeros((len(polymers), max_len), dtype=np.int64)
    stats = {"n_polymers": len(polymers), "raw_oov_count": 0,
             "mapped_wildcard_count": 0, "remaining_oov_count": 0,
             "truncated_count": 0, "failed_polymer_ids": []}
    for i, row in enumerate(polymers.itertuples(index=False)):
        polymer_id, smiles = int(row.Item), row.SMILES
        if pd.isna(smiles) or not str(smiles).strip():
            pieces = ["[UNK]"]
            stats["failed_polymer_ids"].append(polymer_id)
        else:
            try:
                pieces = legacy.smiles_tokens(str(smiles).strip())
                stats["raw_oov_count"] += sum(t not in vocab for t in pieces)
                if attachment_mode == "indexed":
                    seen, adapted = 0, []
                    for token in pieces:
                        if token == "*":
                            seen += 1
                            candidate = f"[*:{seen}]"
                            if candidate in vocab:
                                token = candidate
                                stats["mapped_wildcard_count"] += 1
                        adapted.append(token)
                    pieces = adapted
            except Exception:
                pieces = ["[UNK]"]
                stats["failed_polymer_ids"].append(polymer_id)
        tokens = ["[CLS]"] + pieces + ["[SEP]"]
        if len(tokens) > max_len:
            stats["truncated_count"] += 1
            tokens = tokens[:max_len - 1] + ["[SEP]"]
        stats["remaining_oov_count"] += sum(t not in vocab for t in tokens)
        ids[i, :len(tokens)] = [vocab.get(t, vocab["[UNK]"]) for t in tokens]
    return ids, polymers.Item.to_numpy(dtype=int), stats


def embed_variants(root, merged, ckpt_path, device, batch_size, seed):
    stage3 = load_stage3(root)
    legacy = stage3.load_legacy_model(root)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if checkpoint.get("sequence_mode") != "wpsmiles":
        raise ValueError("Expected Stage1R-A WPSMILES checkpoint")
    cfg, vocab = checkpoint["model_config"], checkpoint["vocab"]

    def init_model():
        return legacy.PolymerTransformer(cfg["vocab_size"], cfg["d_model"], cfg["heads"],
                                         cfg["layers"], cfg["ffn"], cfg["dropout"],
                                         cfg["max_len"], cfg["n_targets"])

    trained = init_model()
    trained.load_state_dict(checkpoint["model_state"], strict=True)
    # Fixed random init with identical architecture/vocab, not iid random vectors.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        untrained = init_model()
    use_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if use_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu")

    encoded, audits = {}, {}
    for mode in ("indexed", "raw"):
        ids, polymer_ids, audit = build_ids(legacy, merged, vocab, cfg["max_len"], mode)
        audits[mode] = audit
        for variant, model in (("trained", trained), ("untrained", untrained)) if mode == "indexed" else (("trained", trained),):
            model.to(use_device).eval()
            blocks = []
            with torch.no_grad():
                for start in range(0, len(ids), batch_size):
                    batch = torch.from_numpy(ids[start:start+batch_size]).to(use_device)
                    blocks.append(model.encode(batch).cpu().numpy())
            z = np.concatenate(blocks).astype(np.float64)
            lookup = dict(zip(polymer_ids, z))
            encoded[f"{variant}_{mode}"] = np.stack([lookup[int(x)] for x in merged.Item])
    return encoded, {"checkpoint": str(ckpt_path),
                     "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
                     "config": cfg, "tokenization": audits, "random_model_seed": seed,
                     "device": use_device,
                     "smiles_proxy_warning": "SMILES lexical tokens are NOT canonical pretrained WPSMILES"}


def metric(y, pred):
    return {"R2": float(r2_score(y, pred)),
            "MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred)))}


def pca_transform(train, test, requested, label="representation"):
    train, test = np.asarray(train, dtype=np.float64), np.asarray(test, dtype=np.float64)
    for split_name, array in (("train", train), ("test", test)):
        bad = int((~np.isfinite(array)).sum())
        if bad:
            raise ValueError(f"{label} has {bad} non-finite values in {split_name} "
                             f"(shape={array.shape}); investigate encoder outputs before PCA")
    n = min(int(requested), train.shape[1], len(train)-1)
    if n < 1:
        raise ValueError("Not enough training rows for PCA")
    # Windows SciPy/LAPACK gesdd can intermittently fail on highly duplicated,
    # nearly rank-deficient per-spectrum polymer embeddings. The randomized
    # solver avoids that full SVD path while retaining fold-local fitting.
    # The random seed makes the projection deterministic across repeat CV.
    p = PCA(n_components=n, svd_solver="randomized", random_state=3407,
            iterated_power=7).fit(train)
    return p.transform(train), p.transform(test)


def run_cv(stage3, X, family, embeds, fp, rnd, y, groups, seeds, iterations, rep_dim):
    rows, predictions, fold_checks = [], {}, []
    q10 = float(np.quantile(y, .10))
    for seed in seeds:
        preds = {name: np.full(len(y), np.nan) for name in NAMES}
        for fold, (tr, te) in enumerate(stage3.splits(groups, seed)):
            if set(groups[tr]) & set(groups[te]):
                raise AssertionError("Polymer group leakage")
            spectral = PCA(n_components=.95, svd_solver="full").fit(X[tr])
            a, b = spectral.transform(X[tr]), spectral.transform(X[te])
            r = {}
            for name, raw in embeds.items():
                r[name] = pca_transform(raw[tr], raw[te], rep_dim, label=f"{name} seed={seed} fold={fold}")
            mtr, mte = pca_transform(fp[tr], fp[te], rep_dim, label=f"Morgan seed={seed} fold={fold}")
            vtr, vte = pca_transform(rnd[tr], rnd[te], rep_dim, label=f"random_vector seed={seed} fold={fold}")
            ttr, tte = r["trained_indexed"]
            utr, ute = r["untrained_indexed"]
            htr, hte = r["trained_raw"]
            mats = [
                (np.column_stack((a, family[tr])), np.column_stack((b, family[te]))),
                (np.column_stack((a, ttr)), np.column_stack((b, tte))),
                (np.column_stack((a, utr)), np.column_stack((b, ute))),
                (np.column_stack((a, mtr)), np.column_stack((b, mte))),
                (np.column_stack((a, ttr, mtr)), np.column_stack((b, tte, mte))),
                (ttr, tte),
                (np.column_stack((a, vtr)), np.column_stack((b, vte))),
                (np.column_stack((a, htr)), np.column_stack((b, hte))),
            ]
            for name, (xtr, xte) in zip(NAMES, mats):
                model = CatBoostRegressor(depth=6, iterations=iterations, learning_rate=.05,
                                          l2_leaf_reg=5, random_seed=42, loss_function="RMSE",
                                          verbose=False, allow_writing_files=False, thread_count=4)
                model.fit(xtr, y[tr])
                preds[name][te] = model.predict(xte)
            fold_checks.append({"seed": seed, "fold": fold,
                                "train_rows": len(tr), "test_rows": len(te),
                                "train_polymers": len(np.unique(groups[tr])),
                                "test_polymers": len(np.unique(groups[te])),
                                "pca_spectrum_dim": a.shape[1], "group_overlap": 0})
        for name, pred in preds.items():
            if not np.isfinite(pred).all():
                raise RuntimeError(f"OOF has missing predictions: {name}, seed={seed}")
            errs = np.abs(y - pred)
            macro = float(pd.DataFrame({"id": groups, "error": errs}).groupby("id").error.mean().mean())
            rows.append({"seed": seed, "model": name, **metric(y, pred),
                         "polymer_macro_MAE": macro,
                         "lowest_10pct_MAE": float(errs[y <= q10].mean()),
                         "above_lowest_10pct_MAE": float(errs[y > q10].mean())})
        predictions[int(seed)] = preds
    return rows, predictions, fold_checks


def paired_bootstrap(y, groups, predictions, seeds, n_boot, seed):
    """Cluster bootstrap over polymers; average across seeds BEFORE resampling.

    Samples polymers with replacement and computes macro MAE improvement; the
    same polymer and CV seeds are paired for both models. This is conditional
    on existing fitted models/splits, not a nested retraining confidence bound.
    """
    polymers = np.unique(groups)
    polymer_errors = {}
    for name in NAMES:
        per_seed = []
        for s in seeds:
            err = np.abs(y - predictions[int(s)][name])
            per_seed.append(pd.Series(err).groupby(groups).mean().reindex(polymers).to_numpy())
        polymer_errors[name] = np.mean(per_seed, axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(polymers), size=(n_boot, len(polymers)))
    comparisons = [
        ("trained_vs_untrained", "T_FTIR_TRAINED", "U_FTIR_UNTRAINED"),
        ("trained_vs_random_vector", "T_FTIR_TRAINED", "R_FTIR_RANDOM_VECTOR"),
        ("trained_vs_morgan", "T_FTIR_TRAINED", "G_FTIR_MORGAN"),
        ("fusion_vs_morgan", "F_FTIR_TRAINED_MORGAN", "G_FTIR_MORGAN"),
        ("fusion_vs_trained", "F_FTIR_TRAINED_MORGAN", "T_FTIR_TRAINED"),
        ("indexed_vs_raw", "T_FTIR_TRAINED", "H_FTIR_RAW_TOKENS"),
        ("trained_vs_original", "T_FTIR_TRAINED", "S_FTIR_FAMILY"),
    ]
    results = {}
    for label, candidate, reference in comparisons:
        # Positive numbers mean candidate has LOWER polymer-macro absolute error.
        delta = polymer_errors[reference] - polymer_errors[candidate]
        dist = delta[idx].mean(axis=1)
        results[label] = {"candidate": candidate, "reference": reference,
                          "mean_improvement": float(delta.mean()),
                          "ci95": [float(v) for v in np.quantile(dist, [.025, .975])],
                          "p_improvement_bootstrap": float((dist > 0).mean()),
                          "n_clusters": len(polymers)}
    return results, polymer_errors


def plot(path, report, rows, error_vectors, predictions, y):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5), constrained_layout=True)
    c = plt.get_cmap("tab10")
    for panel, field, title in ((ax[0,0], "R2", "A. Unseen-polymer R²"),
                                (ax[0,1], "MAE", "B. Unseen-polymer MAE"),
                                (ax[1,0], "polymer_macro_MAE", "D. Equal-weight polymer MAE"),
                                (ax[1,1], "lowest_10pct_MAE", "E. Lowest 10% permeability MAE")):
        mu = [np.mean([r[field] for r in rows if r["model"] == n]) for n in NAMES]
        sd = [np.std([r[field] for r in rows if r["model"] == n], ddof=1) for n in NAMES]
        panel.bar(np.arange(len(NAMES)), mu, color=[c(i % 10) for i in range(len(NAMES))], alpha=.85)
        panel.errorbar(np.arange(len(NAMES)), mu, yerr=sd, fmt="none", ecolor="black", capsize=3)
        panel.set(xticks=np.arange(len(NAMES)), xticklabels=SHORT, title=title)
        panel.tick_params(axis="x", rotation=36, labelsize=8)
    labels = ["Pretraining\nvs untrained", "Pretraining\nvs Morgan", "Fusion\nvs Morgan",
              "Indexed\nvs raw", "Trained\nvs FTIR+family"]
    keys = ["trained_vs_untrained", "trained_vs_morgan", "fusion_vs_morgan",
            "indexed_vs_raw", "trained_vs_original"]
    e = [report["paired_bootstrap"][key] for key in keys]
    delta = [r["mean_improvement"] for r in e]
    low = [d-r["ci95"][0] for d,r in zip(delta,e)]
    high = [r["ci95"][1]-d for d,r in zip(delta,e)]
    a = ax[0,2]
    a.errorbar(np.arange(len(keys)), delta, yerr=[low, high], fmt="o", color="teal", capsize=4)
    a.axhline(0, color="black", ls="--", lw=1)
    a.set(xticks=np.arange(len(keys)), xticklabels=labels, title="C. Polymer-cluster paired bootstrap (95% CI)",
          ylabel="Macro-MAE improvement (positive = better)")
    a.tick_params(axis="x", rotation=25, labelsize=8)
    a = ax[1,2]
    first = report["seeds"][0]
    for key, label, color in (("S_FTIR_FAMILY", "FTIR+Family", "tab:blue"),
                               ("T_FTIR_TRAINED", "FTIR+Trained", "tab:orange"),
                               ("G_FTIR_MORGAN", "FTIR+Morgan", "tab:green")):
        z = predictions[first][key]
        a.scatter(y, z-y, s=10, alpha=.3, label=label, color=color)
    a.axhline(0, color="black", ls="--", lw=1)
    a.set(xlabel="Observed log10 permeability", ylabel="OOF residual (predicted - actual)",
          title=f"F. Residual bias (seed {first})")
    a.legend(fontsize=8)
    fig.suptitle(f"2_spec_4 | Attribution reliability | {report['target']} | "
                 f"{report['n_polymers']} polymer groups | {len(report['seeds'])} seeds", fontsize=15)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="CO2", choices=["CO2", "H2", "N2", "O2", "CH4", "He"])
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[40,42,123,2025,2026])
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--rep-dim", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261109)
    parser.add_argument("--random-model-seed", type=int, default=3407)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide at least two distinct --seeds")
    if args.rep_dim < 1 or args.bootstrap < 100 or args.iterations < 1:
        parser.error("rep-dim and iterations must be positive; bootstrap must be >=100")

    root = Path(__file__).resolve().parent
    stage3 = load_stage3(root)
    base = stage3.find_dataset(root, args.input_dir)
    checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else root / "weight/1r_a_polymer_encoder.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint}")
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else root / "stage2_spec_4_outputs"

    meta = stage3.prepare_table(base, args.target)
    total_before = len(meta)
    # All candidate models MUST have identical complete-case records.
    meta = meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    if meta.Item.nunique() < 10:
        raise ValueError("Too few complete-case polymers")
    X = stage3.spectral_matrix(base, meta)
    family = pd.get_dummies(meta[["Category", "Chemical Family"]].fillna("Unknown"), dtype=float).to_numpy()
    fp, invalid_fp = stage3.morgan_matrix(meta)
    embeddings, encoder_audit = embed_variants(root, meta, checkpoint, args.device,
                                               args.batch_size, args.random_model_seed)
    rng = np.random.default_rng(3407)
    unique_groups = np.unique(meta.Item.to_numpy())
    lookup = {int(g): rng.normal(size=embeddings["trained_indexed"].shape[1]) for g in unique_groups}
    rnd = np.stack([lookup[int(x)] for x in meta.Item])
    y = np.log10(meta[stage3.TARGETS[args.target]].to_numpy(dtype=float))
    groups = meta.Item.to_numpy(dtype=int)
    runs, predictions, checks = run_cv(stage3, X, family, embeddings, fp, rnd, y,
                                      groups, args.seeds, args.iterations, args.rep_dim)
    comparisons, vectors = paired_bootstrap(y, groups, predictions, args.seeds,
                                            args.bootstrap, args.bootstrap_seed)
    fields = ("R2", "MAE", "RMSE", "polymer_macro_MAE", "lowest_10pct_MAE", "above_lowest_10pct_MAE")
    summary = {name: {field: {"mean": float(np.mean([r[field] for r in runs if r["model"] == name])),
                              "sd": float(np.std([r[field] for r in runs if r["model"] == name], ddof=1))}
                      for field in fields} for name in NAMES}
    report = {
        "stage": "2_spec_4_representation_contribution_audit",
        "target": args.target, "data_root": str(base), "checkpoint": str(checkpoint),
        "n_spectra": len(meta), "n_polymers": int(meta.Item.nunique()),
        "n_excluded_missing_smiles": total_before - len(meta),
        "n_ft_ir_grid_points": X.shape[1], "n_invalid_morgan_polymers": len(invalid_fp),
        "invalid_morgan_polymer_ids": invalid_fp, "seeds": args.seeds,
        "iterations": args.iterations, "representation_pca_dim": args.rep_dim,
        "bootstrap_n": args.bootstrap, "bootstrap_seed": args.bootstrap_seed,
        "encoder": encoder_audit,
        "protocol": "5-fold shuffled polymer-group holdout per seed; identical rows/folds for every model; spectra and representation PCA fitted on training fold only; frozen encoders; CatBoost fixed hyperparameters",
        "model_names": dict(zip(NAMES, SHORT)), "runs": runs, "folds": checks,
        "summary": summary, "paired_bootstrap": comparisons,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "torch": torch.__version__},
        "warnings": [
            "Stage1 pretraining polymer overlap with Bath has not been audited; this is not proof of chemical novelty.",
            "Bath SMILES mapped to proxy WPSMILES attachments; indexed versus raw is an input-sensitivity test.",
            "Cluster bootstrap conditions on fitted out-of-fold predictions and CV seeds; it does not retrain models and is not a full training-uncertainty CI.",
            "This is unseen-polymer validation, NOT the paper's row-wise KFold comparison.",
            "Correlated repeated FTIR spectra are aggregated at polymer level in paired inference.",
            "Model selection using these test results would require a fresh external test set.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    stem = f"2_spec_4_{args.target.lower()}_representation_contribution_audit"
    json_path, png_path = output / (stem + ".json"), output / (stem + ".png")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(png_path, report, runs, vectors, predictions, y)
    print(json.dumps({"png": str(png_path), "json": str(json_path),
                      "R2": {k: round(v["R2"]["mean"], 3) for k, v in summary.items()},
                      "attribution_macro_MAE_improvement": round(comparisons["trained_vs_untrained"]["mean_improvement"], 4)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
