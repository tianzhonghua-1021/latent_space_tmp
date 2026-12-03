"""Frozen Stage1R-A polymer Transformer + FTIR fusion benchmark.

Put this file in polybench2026 root. Reads existing data and weights in place;
writes ONLY a PNG and JSON into stage2_spec_3_outputs.

PowerShell:
  python 2_spec_3_polymer_rep_fusion.py --target CO2 --seeds 40 42 123 2025 2026 --iterations 400

IMPORTANT: the Stage1R-A model was pretrained on WPSMILES, but Bath FTIR
metadata contains only SMILES. By default this uses SMILES lexical tokens
as a proxy. Record OOV/truncation and interpret transfer cautiously.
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
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
import inspect


MODELS = ["M0_FTIR_FAMILY", "M1_POLYMER", "M2_FTIR_POLYMER", "M3_FULL",
          "M4_FTIR_MORGAN", "M5_FTIR_RANDOM"]
TARGETS = {"CO2": "CO2", "H2": "H2", "N2": "N2", "O2": "O2", "CH4": "CH4", "He": "He (Barrer)"}


def project_root() -> Path:
    return Path(__file__).resolve().parent


def find_dataset(root: Path, given: str | None) -> Path:
    candidates = [Path(given).expanduser().resolve()] if given else [root / "2_spec_stage1_reproduction",
                                                                 root / "2_spec_stage0_preparation", root]
    for base in candidates:
        if (base / "data/bath1709/Dataset.csv").is_file() and (base / "sources/ftir_prior/data").is_dir():
            return base
    raise FileNotFoundError("FTIR dataset not found; pass --input-dir .\\2_spec_stage1_reproduction")


def load_legacy_model(root: Path):
    # Local original Stage1 code supplies the EXACT model and smiles_tokens implementation.
    path = root / "1_3_transformer_pretraining.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; use the original Stage1 file in polybench2026 root")
    spec = importlib.util.spec_from_file_location("stage1_legacy_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare_table(base: Path, gas: str):
    meta = pd.read_csv(base / "data/bath1709/Dataset.csv")
    mapping = pd.read_csv(base / "data/bath1709/graphs.csv", header=None, names=["sid", "Item"])
    merged = mapping.merge(meta, on="Item", how="inner", validate="many_to_one")
    col = TARGETS[gas]
    merged[col] = pd.to_numeric(merged[col], errors="coerce")
    merged = merged[np.isfinite(merged[col]) & (merged[col] > 0)].sort_values("sid").reset_index(drop=True)
    if merged.Item.nunique() < 5:
        raise ValueError("Insufficient polymer groups")
    return merged


def spectral_matrix(base: Path, merged: pd.DataFrame):
    # Same 860-spectrum union grid and nearest-neighbour interpolation as 2_spec_1.
    mapping = pd.read_csv(base / "data/bath1709/graphs.csv", header=None, names=["sid", "Item"])
    spectra = {}
    for sid in mapping.sid.unique():
        a = np.loadtxt(base / "sources/ftir_prior/data" / f"{int(sid)}.csv", delimiter=",")
        a = a[np.argsort(a[:, 0])]
        spectra[int(sid)] = a
    grid = np.linspace(min(a[:, 0].min() for a in spectra.values()),
                       max(a[:, 0].max() for a in spectra.values()),
                       max(len(a) for a in spectra.values()))
    X = np.stack([interp1d(spectra[int(sid)][:, 0], spectra[int(sid)][:, 1],
                              kind="nearest", bounds_error=False, fill_value="extrapolate")(grid)
                  for sid in merged.sid])
    return X


def tensor_embeddings(root: Path, merged: pd.DataFrame, checkpoint_path: Path,
                      device: str, batch_size: int, attachment_mode: str):
    legacy = load_legacy_model(root)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    required = {"model_state", "model_config", "vocab", "sequence_mode"}
    if not required.issubset(checkpoint):
        raise ValueError(f"Checkpoint missing required keys: {sorted(required-set(checkpoint))}")
    if checkpoint["sequence_mode"] != "wpsmiles":
        raise ValueError(f"Expected Stage1R-A wpsmiles checkpoint, got {checkpoint['sequence_mode']}")
    cfg, vocab = checkpoint["model_config"], checkpoint["vocab"]
    model = legacy.PolymerTransformer(cfg["vocab_size"], cfg["d_model"], cfg["heads"],
                                      cfg["layers"], cfg["ffn"], cfg["dropout"],
                                      cfg["max_len"], cfg["n_targets"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    use_device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
    if use_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model.to(use_device).eval()
    # One embedding per unique polymer ID, shared across its replicate FTIR spectra.
    polymers = merged.drop_duplicates("Item").sort_values("Item")[["Item", "Polymer", "SMILES"]].copy()
    ids = np.zeros((len(polymers), cfg["max_len"]), dtype=np.int64)
    oov, truncated, failed = {}, {}, {}
    raw_oov_total = 0
    mapped_wildcards = 0
    for row_idx, row in enumerate(polymers.itertuples(index=False)):
        sid, name, smiles = row
        if pd.isna(smiles) or not str(smiles).strip():
            failed[int(sid)] = "missing_smiles"
            pieces = ["[UNK]"]
        else:
            try:
                pieces = legacy.smiles_tokens(str(smiles).strip())
                raw_oov_total += sum(t not in vocab for t in pieces)
                if attachment_mode == "indexed":
                    # This is an explicit *proxy* for WPSMILES syntax, not an
                    # exact recovery of the original architecture/monomer metadata.
                    seen = 0
                    adapted = []
                    for token in pieces:
                        if token == "*":
                            seen += 1
                            mapped = f"[*:{seen}]"
                            if mapped in vocab:
                                token = mapped
                                mapped_wildcards += 1
                        adapted.append(token)
                    pieces = adapted
            except Exception as exc:
                failed[int(sid)] = f"tokenization_failed: {type(exc).__name__}"
                pieces = ["[UNK]"]
        sequence = ["[CLS]"] + pieces + ["[SEP]"]
        if len(sequence) > cfg["max_len"]:
            truncated[int(sid)] = len(sequence)
            sequence = sequence[:cfg["max_len"] - 1] + ["[SEP]"]
        unknown = sum(token not in vocab for token in sequence)
        if unknown:
            oov[int(sid)] = unknown
        ids[row_idx, :len(sequence)] = [vocab.get(t, vocab["[UNK]"]) for t in sequence]
    blocks = []
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            batch = torch.from_numpy(ids[start:start+batch_size]).to(use_device)
            blocks.append(model.encode(batch).cpu().numpy())
    embedding = np.concatenate(blocks)
    lookup = {int(p): embedding[i] for i, p in enumerate(polymers.Item)}
    Z = np.stack([lookup[int(g)] for g in merged.Item])
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    return Z, {"checkpoint_path": str(checkpoint_path), "checkpoint_sha256": digest,
               "model_config": cfg, "sequence_mode": checkpoint["sequence_mode"],
               "embedding_dim": int(Z.shape[1]), "n_polymers": int(len(polymers)),
               "proxy_encoding": "Bath SMILES lexical tokens used as proxy for pretrained WPSMILES sequences",
               "attachment_mode": attachment_mode,
               "raw_oov_tokens_before_attachment_conversion": raw_oov_total,
               "n_wildcards_converted": mapped_wildcards,
               "n_missing_or_failed": len(failed), "failed_polymer_ids": failed,
               "n_oov_polymers": len(oov), "oov_tokens_total": int(sum(oov.values())),
               "n_truncated_polymers": len(truncated), "truncated_polymer_ids": truncated,
               "device": use_device}


def morgan_matrix(merged: pd.DataFrame, n_bits: int = 512):
    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError as exc:
        raise ImportError("Morgan FP requires RDKit: conda install -c conda-forge rdkit") from exc
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    RDLogger.DisableLog("rdApp.error")
    per_polymer, invalid = {}, []
    for row in merged.drop_duplicates("Item").itertuples(index=False):
        sid, smi = int(row.Item), str(row.SMILES)
        # RDKit supports wildcard polymer attachment atoms, but not every legacy pseudo-SMILES.
        mol = Chem.MolFromSmiles(smi)
        if mol is None and "()" in smi:
            # Explicit conservative repair for empty branches in the source table.
            mol = Chem.MolFromSmiles(smi.replace("()", ""))
        if mol is None:
            invalid.append(sid)
            per_polymer[sid] = np.zeros(n_bits, dtype=np.float32)
        else:
            arr = np.zeros(n_bits, dtype=np.float32)
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), arr)
            per_polymer[sid] = arr
    return np.stack([per_polymer[int(g)] for g in merged.Item]), invalid


def scores(y, p):
    return {"R2": float(r2_score(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p))}


def splits(groups: np.ndarray, seed: int):
    if "shuffle" in inspect.signature(GroupKFold).parameters:
        yield from GroupKFold(5, shuffle=True, random_state=seed).split(np.arange(len(groups)), groups=groups)
    else:
        unique = np.unique(groups)
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(unique):
            yield np.flatnonzero(np.isin(groups, unique[tr])), np.flatnonzero(np.isin(groups, unique[te]))


def run_cv(X, family, embed, fp, rnd, y, groups, seeds, iterations, rep_dim):
    runs, sample_outputs = [], {}
    for seed in seeds:
        prediction = {k: np.full(len(y), np.nan) for k in MODELS}
        fold_metrics = []
        for fold, (tr, te) in enumerate(splits(groups, seed)):
            assert not set(groups[tr]) & set(groups[te]), "Group leakage"
            # ALL transforms fitted on TRAIN fold only. Dimension kept small (n polymers=129).
            ps = PCA(n_components=.95, svd_solver="full").fit(X[tr])
            xtr, xte = ps.transform(X[tr]), ps.transform(X[te])
            def transform_rep(raw, n):
                n = min(n, raw.shape[1], len(tr)-1)
                p = PCA(n_components=n, svd_solver="full").fit(raw[tr])
                return p.transform(raw[tr]), p.transform(raw[te])
            ztr, zte = transform_rep(embed, rep_dim)
            ftr, fte = transform_rep(fp, min(32, rep_dim))
            rtr, rte = transform_rep(rnd, rep_dim)
            mats = {
                "M0_FTIR_FAMILY": (np.column_stack((xtr, family[tr])), np.column_stack((xte, family[te]))),
                "M1_POLYMER": (ztr, zte),
                "M2_FTIR_POLYMER": (np.column_stack((xtr, ztr)), np.column_stack((xte, zte))),
                "M3_FULL": (np.column_stack((xtr, family[tr], ztr)), np.column_stack((xte, family[te], zte))),
                "M4_FTIR_MORGAN": (np.column_stack((xtr, ftr)), np.column_stack((xte, fte))),
                "M5_FTIR_RANDOM": (np.column_stack((xtr, rtr)), np.column_stack((xte, rte))),
            }
            per_fold = {"fold": fold, "n_train": len(tr), "n_test": len(te), "n_train_polymers": len(set(groups[tr])),
                        "n_test_polymers": len(set(groups[te])), "polymer_overlap": 0,
                        "pca_spectral_dim": int(xtr.shape[1]), "pca_polymer_dim": int(ztr.shape[1])}
            for key, (a, b) in mats.items():
                cb = CatBoostRegressor(depth=6, iterations=iterations, learning_rate=.05,
                                       l2_leaf_reg=5, random_seed=42, loss_function="RMSE",
                                       verbose=False, allow_writing_files=False, thread_count=4)
                cb.fit(a, y[tr]); pred = cb.predict(b)
                prediction[key][te] = pred
                per_fold[key] = scores(y[te], pred)
            fold_metrics.append(per_fold)
        for key, pred in prediction.items():
            frame = pd.DataFrame({"polymer": groups, "error": np.abs(y-pred)})
            q10 = np.quantile(y, .10)
            runs.append({"seed": seed, "model": key, **scores(y, pred),
                         "polymer_macro_MAE": float(frame.groupby("polymer").error.mean().mean()),
                         "lowest_10pct_MAE": float(np.abs(y[y<=q10]-pred[y<=q10]).mean()),
                         "above_lowest_10pct_MAE": float(np.abs(y[y>q10]-pred[y>q10]).mean()),
                         "folds": fold_metrics if key == MODELS[0] else None})
        sample_outputs[seed] = prediction
    return runs, sample_outputs


def plot(report, preds, y, png):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12})
    fig, ax = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    labels = ["FTIR+Family", "Polymer", "FTIR+Polymer", "Full fusion", "FTIR+Morgan", "FTIR+Random"]
    colors = plt.get_cmap("tab10")
    for a, field, name in [(ax[0,0],"R2","A. Unseen-polymer R2"), (ax[0,1],"MAE","B. Unseen-polymer MAE"),
                           (ax[1,0],"polymer_macro_MAE","D. Polymer-macro MAE"),
                           (ax[1,1],"lowest_10pct_MAE","E. Lowest 10% MAE")]:
        means, sd = [], []
        for model in MODELS:
            val = [r[field] for r in report["runs"] if r["model"] == model]
            means.append(np.mean(val)); sd.append(np.std(val, ddof=1) if len(val)>1 else 0)
        a.bar(range(6), means, color=[colors(i) for i in range(6)], alpha=.8)
        a.errorbar(range(6), means, yerr=sd, fmt="none", color="black", capsize=3)
        a.set(xticks=range(6), xticklabels=labels, title=name)
        a.tick_params(axis="x", rotation=28)
    seed = report["seeds"][0]
    for a, key, title in [(ax[0,2],"M0_FTIR_FAMILY","C. Original FTIR baseline"),
                           (ax[1,2],"M3_FULL","F. Full fusion")]:
        p = preds[seed][key]
        a.scatter(y,p,s=12,alpha=.5)
        low,high=min(y.min(),p.min()),max(y.max(),p.max())
        a.plot([low,high],[low,high],"k--",lw=1)
        a.set(xlabel="Observed log10",ylabel="OOF predicted",title=title)
    fig.suptitle(f"2_spec_3 | Frozen Stage1R-A + FTIR | {report['target']} | {report['n_polymers']} groups",fontsize=15)
    fig.savefig(png,dpi=200);plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--target", choices=TARGETS, default="CO2")
    p.add_argument("--seeds", nargs="+", type=int, default=[40,42,123,2025,2026])
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--rep-dim", type=int, default=16)
    p.add_argument("--device", choices=["auto","cpu","cuda"], default="cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--complete-case", action="store_true",
                   help="Exclude polymer records with missing SMILES from ALL six models (sensitivity test)")
    p.add_argument("--attachment-mode", choices=["indexed", "raw"], default="indexed",
                   help="Proxy WPSMILES attachment handling: map bare * to [*:1], [*:2] ... or keep raw")
    args = p.parse_args()
    root=project_root();base=find_dataset(root,args.input_dir)
    checkpoint=Path(args.checkpoint).resolve() if args.checkpoint else root/"weight/1r_a_polymer_encoder.pt"
    output=Path(args.output_dir).resolve() if args.output_dir else root/"stage2_spec_3_outputs"
    if not checkpoint.is_file(): raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    meta=prepare_table(base,args.target)
    n_before=len(meta)
    if args.complete_case:
        meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne("")].reset_index(drop=True)
    X=spectral_matrix(base,meta)
    Z, encoder_audit=tensor_embeddings(root,meta,checkpoint,args.device,args.batch_size,args.attachment_mode)
    # Family one-hot features align with the Stage2-2 diagnostic, not hard-coded paper categories.
    family=pd.get_dummies(meta[["Category","Chemical Family"]].fillna("Unknown"),dtype=float).to_numpy()
    fp,invalid_fp=morgan_matrix(meta)
    # One random embedding per polymer, fixed for all seeds and its replicate spectra.
    unique=np.unique(meta.Item.to_numpy());rng=np.random.default_rng(3407)
    look={int(g):rng.normal(size=Z.shape[1]) for g in unique}
    random_rep=np.stack([look[int(g)] for g in meta.Item])
    y=np.log10(meta[TARGETS[args.target]].to_numpy(dtype=float))
    runs,preds=run_cv(X,family,Z,fp,random_rep,y,meta.Item.to_numpy(),args.seeds,args.iterations,args.rep_dim)
    report={"stage":"2_spec_3_frozen_polymer_rep_fusion", "input_dir":str(base),
            "target":args.target,"n_spectra":len(meta),"n_polymers":int(meta.Item.nunique()),
            "complete_case":bool(args.complete_case), "n_removed_missing_smiles":int(n_before-len(meta)),
            "n_spectral_bins":X.shape[1],"seeds":args.seeds,"iterations":args.iterations,
            "representation_pca_dim":args.rep_dim,"environment":{"python":platform.python_version(),"torch":torch.__version__},
            "encoder":encoder_audit,"invalid_morgan_polymer_ids":invalid_fp,
            "protocol":"5-fold grouped by Item; fold-local PCA; frozen Stage1 encoder; identical splits per seed",
            "warnings":["Bath provides SMILES, not WPSMILES: embedding input distribution differs from pretraining.",
                        "Stage1-pretraining overlap with target polymers has NOT been excluded; audit before claims of chemical novelty.",
                        "No selection based on test labels; lowest-decile metrics are post-hoc diagnostics.",
                        "Same random polymer representation reused across all folds and seeds to avoid random baselines changing with splits."],
            "runs":runs,"summary":{}}
    for name in MODELS:
        subset=[r for r in runs if r["model"]==name]
        report["summary"][name]={k:{"mean":float(np.mean([r[k] for r in subset])),
                                     "sd":float(np.std([r[k] for r in subset],ddof=1)) if len(subset)>1 else 0.0}
                                 for k in ("R2","MAE","RMSE","polymer_macro_MAE","lowest_10pct_MAE","above_lowest_10pct_MAE")}
    output.mkdir(parents=True,exist_ok=True)
    stem=f"2_spec_3_{args.target.lower()}_polymer_rep_fusion"
    (output/(stem+".json")).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    plot(report,preds,y,output/(stem+".png"))
    print(json.dumps({"png":str(output/(stem+".png")),"json":str(output/(stem+".json")),
                      "R2":{m:round(v["R2"]["mean"],3) for m,v in report["summary"].items()}},ensure_ascii=False))


if __name__=="__main__":
    main()
