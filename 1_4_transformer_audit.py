#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 1.4 | Frozen pretrained polymer representation validity audit.

Compared representations: P0/P1/P2/P3 pretrained CLS, RANDOM CLS,
Morgan compositional fingerprint. All use the same train/val/test rows,
train-fitted scaler, validation-selected Ridge alpha, test once per task.

One JSON + one 3x3 PNG; pretrained weights are READ ONLY. No new .pt/.csv.

HPC example:
 python 1_4_transformer_audit.py \
   --data /home/zhonghuatian/polybench2026/data/0_2_master.csv \
   --checkpoints /home/zhonghuatian/polybench2026/stage1_3_outputs/<FORMAL_RUN_ID> \
   --device cuda

Smoke test (2k rows; NOT scientifically valid):
 python 1_4_transformer_audit.py --checkpoints /path/to/run --quick --device cuda

Requires torch numpy pandas matplotlib scikit-learn rdkit.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.error")
except ImportError:
    Chem = DataStructs = rdFingerprintGenerator = None


TARGETS = ("Cp", "Cv", "Rg", "density", "refractive_index", "Tg_K")
SPLITS = ("train", "val", "test")
VARIANTS = ("P0_SIX_160", "P1_SIX_256", "P2_MD5_256", "P3_SIX_WEIGHTED_256")
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[ARCH_HOMO]", "[ARCH_ALT]", "[ARCH_RANDOM]", "[ARCH_BLOCK]", "[ARCH_UNKNOWN]", "[M1]", "[M2]", "[M3]", "[M4]", "[MORE]", "[RATIO_UNKNOWN]"]
ARCH_TOKEN = {"homopolymer": "[ARCH_HOMO]", "alternating": "[ARCH_ALT]", "random": "[ARCH_RANDOM]", "block": "[ARCH_BLOCK]", "unspecified": "[ARCH_UNKNOWN]"}
SMILES_REGEX = re.compile(r"\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Al|Ca|Fe|Zn|Cu|Sn|Ag|Au|@@?|%\d{2}|\d|\(|\)|\.|=|#|-|\+|\\|/|:|~|\*|\$|[A-Za-z]|[^\s]")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--checkpoints", type=Path, required=True, help="Formal Stage 1.3 run directory containing 4 best.pt files")
    p.add_argument("--out", type=Path, default=None, help="Default: ./stage1_4_outputs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alpha-grid", type=float, nargs="+", default=(0.1, 1.0, 10.0, 100.0))
    p.add_argument("--fingerprint-bits", type=int, default=512)
    p.add_argument("--similarity-pairs", type=int, default=6000)
    p.add_argument("--embedding-subset", type=int, default=600)
    p.add_argument("--quick", action="store_true", help="2000-ish rows, only for runtime validation")
    return p.parse_args()


def resolve_data(requested):
    paths = [requested] if requested is not None else []
    root = Path(__file__).resolve().parent
    paths.extend((root / "data" / "0_2_master.csv",
                  root / "PolymerBenchmark2026" / "stage0_2_outputs" / "0_2_master.csv",
                  root / "stage0_2_outputs" / "0_2_master.csv"))
    for path in paths:
        if path is not None and path.is_file():
            return path.resolve()
    raise FileNotFoundError("Could not find 0_2_master.csv; specify --data")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def listfield(value):
    try:
        obj = json.loads(value) if isinstance(value, str) else value
        return obj if isinstance(obj, list) else []
    except (TypeError, ValueError):
        return []


def record_tokens(row, max_monomers):
    monos = listfield(row["monomers_json"])
    fractions = listfield(row["fractions_json"])
    result = ["[CLS]", ARCH_TOKEN.get(str(row["architecture"]).lower(), "[ARCH_UNKNOWN]")]
    for idx, mono in enumerate(monos[:max_monomers]):
        result.append(f"[M{idx + 1}]")
        if len(fractions) == len(monos) and all(isinstance(v, (int, float)) for v in fractions):
            result.append(f"[R{round(max(0, min(1, float(fractions[idx]))) * 100):03d}]")
        else:
            result.append("[RATIO_UNKNOWN]")
        tok = SMILES_REGEX.findall(str(mono).strip())
        if "".join(tok) != str(mono).strip():
            raise ValueError(f"SMILES cannot roundtrip tokenizer: {str(mono)[:60]}")
        result.extend(tok)
        result.append("[SEP]")
    if len(monos) > max_monomers:
        result.append("[MORE]")
    return result


def tokens_as_ids(token_lists, vocab, max_len):
    result = np.zeros((len(token_lists), max_len), dtype=np.int64)
    unknown = Counter()
    truncated = 0
    for i, tokens in enumerate(token_lists):
        if len(tokens) > max_len:
            truncated += 1
            tokens = tokens[:max_len - 1] + ["[SEP]"]
        for j, token in enumerate(tokens):
            if token not in vocab:
                unknown[token] += 1
            result[i, j] = vocab.get(token, vocab["[UNK]"])
    return result, {"truncated": truncated, "rate": truncated / len(token_lists),
                    "unknown_tokens": dict(unknown.most_common(20)),
                    "unknown_count": sum(unknown.values())}


class PolymerTransformer(nn.Module):
    """Same named layers and encode(ids) as supplied GPU Stage 1.2/1.3 script."""
    def __init__(self, vocab_size, d_model, heads, layers, ffn, dropout, max_len, n_targets):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads,
                                           dim_feedforward=ffn, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_targets)

    def encode(self, ids):
        mask = ids.ne(0)
        positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        h = self.embedding(ids) + self.position(positions)
        h = self.encoder(h, src_key_padding_mask=~mask)
        return self.norm(h[:, 0, :])

    def forward(self, ids):
        return self.head(self.dropout(self.encode(ids)))


def load_checkpoint(path, expected):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "vocab", "model_config", "targets", "best_epoch"):
        if key not in obj:
            raise ValueError(f"Checkpoint {path} missing {key}")
    if obj.get("variant") != expected:
        raise ValueError(f"Checkpoint variant mismatch: expected {expected}, found {obj.get('variant')}")
    if obj["model_config"]["vocab_size"] != len(obj["vocab"]):
        raise ValueError("Vocabulary size disagrees with model configuration")
    return obj


@torch.no_grad()
def encode_all(model, ids, device, batch):
    model.eval()
    result = []
    for i in range(0, len(ids), batch):
        x = torch.from_numpy(ids[i:i+batch]).to(device)
        result.append(model.encode(x).float().cpu().numpy())
    return np.concatenate(result, axis=0).astype(np.float32)


def random_control(ckpt, ids, device, batch, seed):
    # Same P1 architecture/tokenizer, seeded but UNTRAINED weights.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = PolymerTransformer(**ckpt["model_config"]).to(device)
    return encode_all(model, ids, device, batch)


def morgan_feature_matrix(df, bits):
    if Chem is None:
        raise ImportError("RDKit is required for the Morgan baseline; install rdkit")
    maker = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits)
    cache = {}
    features = np.zeros((len(df), bits), dtype=np.float32)
    invalid = Counter()
    for i, row in enumerate(df[["monomers_json", "fractions_json"]].itertuples(index=False)):
        monos = listfield(row.monomers_json)
        fractions = listfield(row.fractions_json)
        if fractions and len(fractions) == len(monos) and sum(float(x) for x in fractions) > 0:
            w = np.array(fractions, dtype=np.float32)
            w = w / w.sum()
        else:
            w = np.ones(len(monos), dtype=np.float32) / max(1, len(monos))
        for monomer, weight in zip(monos, w):
            if monomer not in cache:
                mol = Chem.MolFromSmiles(str(monomer))
                if mol is None:
                    invalid[str(monomer)] += 1
                    cache[monomer] = None
                else:
                    fp = maker.GetFingerprint(mol)
                    buffer = np.zeros(bits, dtype=np.int8)
                    DataStructs.ConvertToNumpyArray(fp, buffer)
                    cache[monomer] = buffer.astype(np.float32)
            if cache[monomer] is not None:
                features[i] += weight * cache[monomer]
        if (i + 1) % 10000 == 0:
            print(f"[MORGAN] {i + 1:,}/{len(df):,}; cached monomers={len(cache):,}", flush=True)
    return features, {"n_cached_monomers": len(cache), "invalid_monomers": len(invalid),
                      "invalid_examples": list(invalid)[:12],
                      "fingerprint_definition": f"radius 2, {bits}-bit Morgan, composition-weighted average; unknown fractions equal-weight proxy"}


def target_matrix(df):
    return {p: pd.to_numeric(df[p], errors="coerce").to_numpy(float)
            for p in TARGETS if p in df.columns}


def probe_ridge(X, df, targets, alphas):
    """Ridge fitted on training labels only, alpha selected by validation R².

    Never use test for hyperparameter selection; do not use checkpoint head.
    StandardScaler fitted on training rows only for each representation.
    """
    masks = {s: df.split.eq(s).to_numpy() for s in SPLITS}
    scaler = StandardScaler().fit(X[masks["train"]])
    z = scaler.transform(X).astype(np.float32)
    result = {}
    for prop, y in targets.items():
        finite = np.isfinite(y)
        index = {s: np.flatnonzero(masks[s] & finite) for s in SPLITS}
        if min(len(index[s]) for s in SPLITS) < 5:
            result[prop] = {"status": "insufficient_labels", "split_counts": {s: len(index[s]) for s in SPLITS}}
            continue
        train_y = y[index["train"]]
        choices = []
        for alpha in alphas:
            model = Ridge(alpha=float(alpha), solver="lsqr")
            model.fit(z[index["train"]], train_y)
            pred = model.predict(z[index["val"]])
            val_mae = float(mean_absolute_error(y[index["val"]], pred))
            val_r2 = float(r2_score(y[index["val"]], pred))
            choices.append((val_mae, alpha, val_r2))
        # Validation MAE, same physical units within target, selects alpha.
        choices.sort(key=lambda tup: (tup[0], tup[1]))
        selected_mae, alpha, selected_r2 = choices[0]
        # Refit on TRAIN ONLY. Validation remains used exclusively for alpha
        # choice and is not combined with train to avoid optimistic reporting.
        model = Ridge(alpha=float(alpha), solver="lsqr")
        model.fit(z[index["train"]], train_y)
        true = y[index["test"]]
        pred = model.predict(z[index["test"]])
        baseline = float(np.mean(train_y))
        train_std = float(np.std(train_y))
        result[prop] = {
            "status": "ok", "train_n": int(len(index["train"])),
            "val_n": int(len(index["val"])), "test_n": int(len(index["test"])),
            "selected_alpha": float(alpha), "val_mae": selected_mae,
            "val_R2": selected_r2,
            "test_R2": float(r2_score(true, pred)),
            "test_MAE": float(mean_absolute_error(true, pred)),
            "test_RMSE": float(np.sqrt(np.mean((true - pred)**2))),
            "test_NRMSE_train_std": float(np.sqrt(np.mean((true - pred)**2)) / max(train_std, 1e-12)),
            "dummy_train_mean_test_R2": float(r2_score(true, np.full_like(true, baseline))),
            "dummy_train_mean_test_MAE": float(mean_absolute_error(true, np.full_like(true, baseline))),
        }
    return result


def effective_rank(X, indices, subset, seed):
    rng = np.random.default_rng(seed)
    selection = rng.choice(indices, min(subset, len(indices)), replace=False)
    a = X[selection].astype(np.float64)
    a -= a.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(a, axis=1)
    variances = np.var(a, axis=0)
    singular = np.linalg.svd(a, full_matrices=False, compute_uv=False)
    spectrum = singular**2
    spectrum /= max(spectrum.sum(), 1e-20)
    nonzero = spectrum[spectrum > 0]
    rank = float(np.exp(-(nonzero * np.log(nonzero)).sum()))
    return {"sample_size": int(len(selection)), "embedding_dim": int(X.shape[1]),
            "effective_rank": rank, "mean_dim_variance": float(variances.mean()),
            "fraction_near_constant_dims": float((variances < 1e-7).mean()),
            "centered_norm_mean": float(norms.mean()),
            "top_5_variance_spectrum_fraction": float(np.sum(spectrum[:5]))}


def chemistry_similarity_correlation(X, fingerprints, indices, n_pairs, seed):
    rng = np.random.default_rng(seed)
    if len(indices) < 10:
        return {"status": "too_few_rows"}
    first = rng.choice(indices, n_pairs, replace=True)
    second = rng.choice(indices, n_pairs, replace=True)
    mask = first != second
    first, second = first[mask], second[mask]
    if not len(first):
        return {"status": "no_valid_pairs"}
    x = X.astype(np.float64)
    norm = np.linalg.norm(x, axis=1).clip(min=1e-12)
    cosine = (x[first] * x[second]).sum(axis=1) / (norm[first] * norm[second])
    # Fingerprint is a weighted continuous composition vector, so use
    # continuous Tanimoto as a proxy (not binary Morgan Jaccard).
    f = fingerprints.astype(np.float64)
    dot = np.sum(f[first] * f[second], axis=1)
    a = np.sum(f[first] ** 2, axis=1)
    b = np.sum(f[second] ** 2, axis=1)
    continuous_tanimoto = dot / np.maximum(a + b - dot, 1e-12)
    corr = spearmanr(cosine, continuous_tanimoto).statistic
    return {"status": "ok", "sampled_pairs": int(len(first)),
            "spearman_embedding_cosine_vs_continuous_morgan_tanimoto": float(corr),
            "mean_embedding_cosine": float(np.mean(cosine)),
            "mean_chemical_similarity": float(np.mean(continuous_tanimoto)),
            "note": "A property-aware representation need not maximize Morgan correlation. This is a structural diagnostic, not an optimality score."}


def novelty_by_test_row(df, finger, max_train=1000, max_test=600, seed=42):
    """Sampled nearest train fingerprint similarity for per-sample novelty.

    Critical: this is not a scaffold-disjoint test. Never report it as one.
    """
    rng = np.random.default_rng(seed)
    train = np.flatnonzero(df.split.eq("train"))
    test = np.flatnonzero(df.split.eq("test"))
    train = rng.choice(train, min(max_train, len(train)), replace=False)
    test = rng.choice(test, min(max_test, len(test)), replace=False)
    f = finger.astype(np.float32)
    near = []
    tr = f[train]
    train_norm = (tr**2).sum(axis=1)
    for i in test:
        dot = tr @ f[i]
        denom = train_norm + (f[i] ** 2).sum() - dot
        near.append(float(np.max(dot / np.maximum(denom, 1e-12))))
    return {"sampled_train": int(len(train)), "sampled_test": int(len(test)),
            "nearest_similarity_median": float(np.median(near)),
            "nearest_similarity_q10": float(np.quantile(near, .1)),
            "nearest_similarity_q90": float(np.quantile(near, .9)),
            "fraction_max_above_0p8": float(np.mean(np.asarray(near) >= .8)),
            "warning": "Sampled similarity proxy, not a newly held-out chemical split"}


def render_panels(report, output):
    reps = list(report["representations"])
    pre = [x for x in reps if x in VARIANTS]
    allprops = list(TARGETS)
    colors = ["#447cb5", "#d89a46", "#48a08f", "#9f77b1", "#a0a0a0", "#6a88aa"]
    fig, ax = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    p = ax.ravel()
    fig.suptitle("Stage 1.4 | Frozen polymer representation validity", fontsize=18)

    # A overall common MD5 Linear Probe NRMSE
    vals = [report["representations"][name]["linear_probe"]["common_md5_macro_nrmse"] for name in reps]
    p[0].bar(range(len(reps)), vals, color=colors[:len(reps)])
    p[0].set_xticks(range(len(reps)), reps, rotation=28, ha="right")
    p[0].set_title("A | Common MD5 frozen Ridge NRMSE ↓")

    # B task-level held out R² for all representations
    width = .8 / max(1, len(reps))
    for j, name in enumerate(reps):
        task = report["representations"][name]["linear_probe"]["per_task"]
        values = [task.get(t, {}).get("test_R2", np.nan) for t in allprops]
        p[1].bar(np.arange(len(allprops)) + (j - (len(reps)-1)/2)*width,
                 values, width=width, label=name, color=colors[j])
    p[1].set_xticks(range(len(allprops)), allprops, rotation=20)
    p[1].axhline(0, color="gray", lw=.8)
    p[1].set_title("B | Frozen Ridge test R² per task")
    p[1].legend(fontsize=7)

    # C effective rank
    ranks = [report["representations"][name]["geometry"]["effective_rank"] for name in reps]
    p[2].bar(range(len(reps)), ranks, color=colors[:len(reps)])
    p[2].set_xticks(range(len(reps)), reps, rotation=28, ha="right")
    p[2].set_title("C | Effective rank, sampled test")

    # D Morgan correlation
    rhos = [report["representations"][name]["chemical_similarity"].get(
        "spearman_embedding_cosine_vs_continuous_morgan_tanimoto", np.nan) for name in reps]
    p[3].bar(range(len(reps)), rhos, color=colors[:len(reps)])
    p[3].set_xticks(range(len(reps)), reps, rotation=28, ha="right")
    p[3].set_title("D | Chemical vs embedding similarity Spearman")

    # E normalized variance concentration
    fractions = [report["representations"][name]["geometry"]["top_5_variance_spectrum_fraction"] for name in reps]
    p[4].bar(range(len(reps)), fractions, color=colors[:len(reps)])
    p[4].set_xticks(range(len(reps)), reps, rotation=28, ha="right")
    p[4].set_ylim(0, 1)
    p[4].set_title("E | Variance carried by first 5 directions")

    # F classification of source as a confounder by task availability
    split = report["dataset"]
    nums = [split["split_rows"].get(s, 0) for s in SPLITS]
    p[5].bar(SPLITS, nums, color=["#447cb5", "#dda454", "#4ba08b"])
    p[5].set_title("F | Evaluation sample counts")

    # G differences pretrained vs random for mean MD5 probe
    random_val = report["representations"]["RANDOM_CLS"]["linear_probe"]["common_md5_macro_nrmse"]
    gains = [random_val - report["representations"][name]["linear_probe"]["common_md5_macro_nrmse"] for name in pre]
    p[6].bar(pre, gains, color=colors[:len(pre)])
    p[6].axhline(0, color="gray", lw=.8)
    p[6].set_xticks(range(len(pre)), pre, rotation=28, ha="right")
    p[6].set_title("G | Gain over RANDOM CLS (positive=better)")

    # H projection of property support
    cov = report["dataset"]["labeled_rows_by_property"]
    p[7].bar(list(cov), list(cov.values()), color="#6795ba")
    p[7].set_title("H | Labeled samples per property")
    p[7].tick_params(axis="x", rotation=23)

    # I token truncation per variant
    trunc = [report["representations"][n]["tokenization"].get("rate", np.nan)*100 for n in pre]
    p[8].bar(pre, trunc, color=colors[:len(pre)])
    p[8].set_xticks(range(len(pre)), pre, rotation=28, ha="right")
    p[8].set_title("I | Stage 1 sequence truncation (%)")

    fig.savefig(output, dpi=175, bbox_inches="tight")
    plt.close(fig)


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return clean(float(obj))
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if Chem is None:
        raise ImportError("rdkit is required; install via conda install -c conda-forge rdkit")
    if any(v <= 0 for v in args.alpha_grid):
        raise ValueError("--alpha-grid values must be positive")
    torch.set_num_threads(max(1, args.threads))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    source = resolve_data(args.data)
    checkpoints = args.checkpoints.resolve()
    if not checkpoints.is_dir():
        raise FileNotFoundError(checkpoints)
    read = {name: checkpoints / f"1_3_{name}_best.pt" for name in VARIANTS}
    missing = [str(p) for p in read.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Formal checkpoint run is incomplete: {missing}")
    loaded = {name: load_checkpoint(read[name], name) for name in VARIANTS}
    hashes = {name: sha(path) for name, path in read.items()}
    source_hash = sha(source)
    # Prevent accidentally comparing weights trained on unrelated files or
    # different split policies. Never claim strict component generalization
    # using models pretrained on the original split.
    for name, saved in loaded.items():
        if saved.get("source_sha256") != source_hash:
            raise ValueError(f"{name}: checkpoint's master CSV SHA256 differs from --data")
        if saved.get("split_policy") != "original":
            raise ValueError(f"{name}: this audit expects original split; found {saved.get('split_policy')}")
        if saved.get("seed") != args.seed:
            raise ValueError(f"{name}: saved seed {saved.get('seed')} != requested {args.seed}")
    df = pd.read_csv(source, low_memory=False, encoding="utf-8-sig")
    required = ("record_id", "chemistry_group", "split", "monomers_json", "fractions_json", "architecture")
    if any(x not in df.columns for x in required):
        raise ValueError(f"Missing master CSV columns: {[x for x in required if x not in df.columns]}")
    if set(df.split) != set(SPLITS):
        raise ValueError("Missing train/val/test labels")
    if (df.groupby("chemistry_group").split.nunique() > 1).any():
        raise ValueError("chemistry_group leakage across splits")
    if args.quick:
        # Deterministic stratified-by-source smoke sample only; not official results.
        parts = []
        for s, cap in (("train", 1500), ("val", 350), ("test", 350)):
            part = df[df.split == s]
            chunks = []
            for src, sub in part.groupby("source_dataset"):
                take = max(10, int(round(cap * len(sub) / len(part))))
                chunks.append(sub.sample(min(take, len(sub)), random_state=args.seed))
            parts.append(pd.concat(chunks).sample(frac=1, random_state=args.seed))
        df = pd.concat(parts, ignore_index=True)
    print(f"[INPUT] n={len(df):,}, device={device}, run={checkpoints}", flush=True)
    targets = target_matrix(df)
    print(f"[TOKENS] Tokenizing {len(df):,} records", flush=True)
    token_lists = [record_tokens(row, int(loaded["P1_SIX_256"]["max_monomers"])) for _, row in df.iterrows()]
    all_features = {}
    representations = {}
    start = time.perf_counter()
    for name in VARIANTS:
        saved = loaded[name]
        ids, diag = tokens_as_ids(token_lists, saved["vocab"], saved["model_config"]["max_len"])
        model = PolymerTransformer(**saved["model_config"]).to(device)
        model.load_state_dict(saved["state_dict"], strict=True)
        z = encode_all(model, ids, device, args.batch_size)
        all_features[name] = z
        representations[name] = {"origin": "pretrained", "checkpoint": str(read[name]),
                                 "checkpoint_sha256": hashes[name],
                                 "best_pretraining_epoch": int(saved["best_epoch"]),
                                 "tokenization": diag, "embedding_dim": z.shape[1]}
        del model, ids
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[ENCODE] {name}: {z.shape}", flush=True)
    # RANDOM baseline uses precisely the P1 architecture, tokenizer and inputs.
    base = loaded["P1_SIX_256"]
    rids, rdiag = tokens_as_ids(token_lists, base["vocab"], base["model_config"]["max_len"])
    random_z = random_control(base, rids, device, args.batch_size, args.seed + 991)
    all_features["RANDOM_CLS"] = random_z
    representations["RANDOM_CLS"] = {"origin": "untrained_random_transformer",
                                     "embedding_dim": random_z.shape[1], "random_seed": args.seed + 991,
                                     "tokenization": rdiag}
    del rids
    print("[MORGAN] Building compositional fingerprint baseline", flush=True)
    mf, mdiag = morgan_feature_matrix(df, args.fingerprint_bits)
    all_features["MORGAN"] = mf
    representations["MORGAN"] = {"origin": "Morgan radius2 weighted mean", "embedding_dim": mf.shape[1],
                                 "fingerprint_audit": mdiag,
                                 "tokenization": {"rate": 0., "note": "Not tokenized"}}

    test_ids = np.flatnonzero(df.split.eq("test").to_numpy())
    train_test_overlap = {}
    split_monos = {s: set() for s in SPLITS}
    for s, cell in zip(df.split, df.monomers_json):
        split_monos[s].update(str(x) for x in listfield(cell))
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        train_test_overlap[f"{a}_{b}"] = len(split_monos[a] & split_monos[b])

    for idx, (name, X) in enumerate(all_features.items()):
        print(f"[PROBE] {name} ridge / geometry / chemical similarity", flush=True)
        probe = probe_ridge(X, df, targets, args.alpha_grid)
        md = [probe[k]["test_NRMSE_train_std"] for k in TARGETS[:-1]
              if k in probe and probe[k].get("status") == "ok"]
        all_names = [probe[k]["test_NRMSE_train_std"] for k in TARGETS
                     if k in probe and probe[k].get("status") == "ok"]
        representations[name]["linear_probe"] = {
            "per_task": probe,
            "common_md5_macro_nrmse": float(np.mean(md)) if len(md) == 5 else None,
            "all_available_tasks_macro_nrmse": float(np.mean(all_names)) if all_names else None,
            "alpha_grid": list(args.alpha_grid),
            "model": "Ridge(solver=lsqr), train-only StandardScaler, val-only alpha selection",
        }
        representations[name]["geometry"] = effective_rank(X, test_ids, args.embedding_subset, args.seed)
        representations[name]["chemical_similarity"] = chemistry_similarity_correlation(
            X, mf, test_ids, args.similarity_pairs, args.seed)
        print(f"[RESULT] {name} common MD5 NRMSE={representations[name]['linear_probe']['common_md5_macro_nrmse']}", flush=True)

    output_root = (args.out or Path(__file__).resolve().parent / "stage1_4_outputs").resolve()
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + f"_seed{args.seed}" + ("_quick" if args.quick else "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        raise ValueError("Invalid run_id")
    output = output_root / run_id
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "stage": "1_4_transformer_representation_validity",
        "created_utc": datetime.now(timezone.utc).isoformat(), "quick_smoke_test": args.quick,
        "source": {"path": str(source), "sha256": source_hash},
        "checkpoint_source": str(checkpoints), "run_id": run_id,
        "device": str(device), "seed": args.seed,
        "dataset": {"n_rows": int(len(df)),
                    "split_rows": {s: int((df.split == s).sum()) for s in SPLITS},
                    "labeled_rows_by_property": {k: int(np.isfinite(v).sum()) for k,v in targets.items()},
                    "chemistry_group_overlap": {f"{a}_{b}": len(set(df.loc[df.split == a, "chemistry_group"]) &
                                                         set(df.loc[df.split == b, "chemistry_group"]))
                                                for a,b in (("train","val"),("train","test"),("val","test"))},
                    "exact_monomer_overlap": train_test_overlap,
                    "sampled_test_nearest_train_chemical_similarity": novelty_by_test_row(df, mf, seed=args.seed)},
        "representations": representations,
        "elapsed_seconds": time.perf_counter() - start,
        "methodology": {
            "frozen_encoder": True,
            "linear_probe": "Ridge on frozen embeddings; scaler fitted on train; alpha picked using val MAE; test evaluated once per representation and property",
            "fairness": "All six representations use exactly the same dataset split and label masks per property; P2 never sees Tg supervision during pretraining, but may be probed for Tg on Stage 1.4 labels as a cross-task diagnostic.",
            "random": "Untrained architecture-matched P1 Transformer, deterministic seed",
            "no_strict_split_claim": "Weights trained on ORIGINAL split; 1.4 uses same split. Monomer overlap is documented; rerun Stage 1.3 with a monomer-disjoint training split before claiming monomer-disjoint generalization.",
            "probe_not_fully_independent": "Frozen ridge probes are trained using labeled training rows also used for supervised pretraining; this assesses representation accessibility but is not an independent downstream transfer benchmark.",
            "effective_rank_limitation": "Effective rank below dimension is not proof of complete embedding collapse.",
            "similarity_limitation": "Morgan correlation is descriptive; a chemistry-aware property representation need not imitate Morgan distances.",
            "single_seed": "Single seed and holdout; uncertainty across seeds/splits not established.",
        },
        "outputs": {"json": "1_4_transformer_audit.json", "png": "1_4_transformer_audit.png"},
    }
    render_panels(report, output / "1_4_transformer_audit.png")
    (output / "1_4_transformer_audit.json").write_text(
        json.dumps(clean(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[DONE] {output}", flush=True)
    print("[NEXT] Upload JSON + PNG for review; no pretrained checkpoints were overwritten.", flush=True)


if __name__ == "__main__":
    main()
