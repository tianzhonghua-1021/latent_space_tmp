#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""PolyBench2026 Stage 1.3: controlled supervised Transformer pretraining.

Four ablations on identical splits and core architecture:
  P0_SIX_160:  six tasks; 160 tokens; original uniform active-task loss
  P1_SIX_256:  six tasks; 256 tokens; original uniform active-task loss
  P2_MD5_256: MD five tasks; 256 tokens; original uniform active-task loss
  P3_SIX_WEIGHTED_256: six tasks; 256 tokens; capped inverse-sqrt task weights

Outputs per run: ONE JSON, ONE multi-panel PNG, FOUR best-weight .pt files.
No embeddings CSV, secondary plots or per-model JSON files are written.
The checkpoint model class/encode(ids) matches Stage 1.2.

Windows:
  python 1_3_transformer_pretraining.py --quick --device cpu

Slurm GPU, once source CSV is available:
  python 1_3_transformer_pretraining.py --device cuda --epochs 80 --patience 12

Strict monomer-disjoint diagnostic experiment (separate run):
  python 1_3_transformer_pretraining.py --device cuda --split-policy monomer_component

Requires: torch numpy pandas matplotlib scikit-learn.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


TARGETS = ["Cp", "Cv", "Rg", "density", "refractive_index", "Tg_K"]
MD5 = TARGETS[:-1]
SEED = 42
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[ARCH_HOMO]", "[ARCH_ALT]", "[ARCH_RANDOM]", "[ARCH_BLOCK]", "[ARCH_UNKNOWN]", "[M1]", "[M2]", "[M3]", "[M4]", "[MORE]", "[RATIO_UNKNOWN]"]
SMILES_REGEX = re.compile(r"\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Al|Ca|Fe|Zn|Cu|Sn|Ag|Au|@@?|%\d{2}|\d|\(|\)|\.|=|#|-|\+|\\|/|:|~|\*|\$|[A-Za-z]|[^\s]")
ARCH_TOKEN = {"homopolymer": "[ARCH_HOMO]", "alternating": "[ARCH_ALT]", "random": "[ARCH_RANDOM]", "block": "[ARCH_BLOCK]", "unspecified": "[ARCH_UNKNOWN]"}


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="Run root; unique timestamp subfolder is created")
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--eval-batch-size", type=int, default=192)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=.02)
    p.add_argument("--dropout", type=float, default=.15)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--ffn", type=int, default=256)
    p.add_argument("--max-monomers", type=int, default=4)
    p.add_argument("--min-delta", type=float, default=.002)
    p.add_argument("--weight-cap", type=float, default=3.0)
    p.add_argument("--split-policy", choices=["original", "monomer_component"], default="original")
    p.add_argument("--quick", action="store_true", help="Smoke test: max 2 epochs, capped train/val/test, all four variants")
    p.add_argument("--only", choices=["all", "P0", "P1", "P2", "P3"], default="all",
                   help="Run a single variant or all (official comparison requires all)")
    p.add_argument("--deterministic", action="store_true", help="Prefer deterministic CUDA kernels; may reduce speed")
    return p.parse_args()


def data_path(requested):
    candidates = [requested] if requested else []
    for root in (Path(__file__).resolve().parent, Path.cwd()):
        candidates.extend([root / "PolymerBenchmark2026" / "stage0_2_outputs" / "0_2_master.csv",
                           root / "stage0_2_outputs" / "0_2_master.csv"])
    for path in candidates:
        if path is not None and path.is_file():
            return path.resolve()
    raise FileNotFoundError("0_2_master.csv not found. Specify --data /absolute/path/0_2_master.csv")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_all(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def field_list(value):
    try:
        obj = json.loads(value) if isinstance(value, str) else value
        return obj if isinstance(obj, list) else []
    except (TypeError, ValueError):
        return []


def smiles_tokens(value):
    value = str(value).strip()
    tokens = SMILES_REGEX.findall(value)
    if "".join(tokens) != value:
        raise ValueError(f"SMILES failed token roundtrip: {value[:100]}")
    return tokens


def record_tokens(row, max_monomers):
    monos = field_list(row["monomers_json"])
    ratios = field_list(row["fractions_json"])
    result = ["[CLS]", ARCH_TOKEN.get(str(row["architecture"]).lower(), "[ARCH_UNKNOWN]")]
    for i, mono in enumerate(monos[:max_monomers]):
        result.append(f"[M{i+1}]")
        if len(ratios) == len(monos) and all(isinstance(x, (int, float)) for x in ratios):
            result.append(f"[R{round(max(0.0, min(1.0, float(ratios[i]))) * 100):03d}]")
        else:
            result.append("[RATIO_UNKNOWN]")
        result.extend(smiles_tokens(mono))
        result.append("[SEP]")
    if len(monos) > max_monomers:
        result.append("[MORE]")
    return result


def token_vocab(lists, train_indices):
    # Exactly compatible with the pretrained Stage 1.2 vocabulary construction.
    counter = Counter(token for i in train_indices for token in lists[i])
    vocab = dict.fromkeys(SPECIAL + [f"[R{i:03d}]" for i in range(101)])
    for token in sorted(counter):
        vocab.setdefault(token, None)
    return {token: i for i, token in enumerate(vocab)}


def encode_sequences(lists, vocab, max_len):
    ids = np.zeros((len(lists), max_len), dtype=np.int64)
    truncated = 0
    unknown = Counter()
    for i, tokens in enumerate(lists):
        if len(tokens) > max_len:
            truncated += 1
            tokens = tokens[:max_len - 1] + ["[SEP]"]
        for j, token in enumerate(tokens):
            if token not in vocab:
                unknown[token] += 1
            ids[i, j] = vocab.get(token, vocab["[UNK]"])
    return ids, truncated, unknown


class PolymerDataset(Dataset):
    def __init__(self, x, y, avail):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y.astype(np.float32))
        self.avail = torch.from_numpy(avail.astype(np.float32))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i], self.avail[i]


class PolymerTransformer(nn.Module):
    """Exact module names/shapes and encode(ids) interface of Stage 1.2."""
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
        keep = ids.ne(0)
        position = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        h = self.embedding(ids) + self.position(position)
        h = self.encoder(h, src_key_padding_mask=~keep)
        return self.norm(h[:, 0, :])

    def forward(self, ids):
        return self.head(self.dropout(self.encode(ids)))


class DisjointSet:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        a, b = self.find(x), self.find(y)
        if a != b:
            if self.size[a] < self.size[b]:
                a, b = b, a
            self.parent[b] = a
            self.size[a] += self.size[b]


def partition_monomer_components(df, seed):
    """Create entirely monomer-disjoint partitions, as a sensitivity analysis.

    A giant connected component must remain intact; no 80/10/10 guarantee.
    Allocation uses row counts & source composition only (never property values).
    """
    ds = DisjointSet(len(df))
    first = {}
    for i, monos in enumerate(df.monomers_json):
        for mono in set(str(s) for s in field_list(monos)):
            if mono in first:
                ds.union(i, first[mono])
            else:
                first[mono] = i
    comps = defaultdict(list)
    for i in range(len(df)):
        comps[ds.find(i)].append(i)
    entries = sorted(comps.values(), key=lambda idx: len(idx), reverse=True)
    rng = np.random.default_rng(seed)
    # Shuffle equal-sized components deterministically to reduce ordering biases.
    decorated = [(len(x), float(rng.random()), x) for x in entries]
    decorated.sort(key=lambda r: (-r[0], r[1]))
    targets = np.array([.8, .1, .1]) * len(df)
    assigned = np.zeros(3, dtype=int)
    labels = np.empty(len(df), dtype=object)
    for _, _, member_indices in decorated:
        # Fill the most under-target split; giant component naturally goes to train.
        deficit = targets - assigned
        dest = int(np.argmax(deficit / np.maximum(1., targets)))
        labels[member_indices] = PARTITIONS[dest]
        assigned[dest] += len(member_indices)
    if set(labels) != set(PARTITIONS):
        raise RuntimeError("Monomer-component split could not create three partitions")
    return labels, {"n_components": len(entries), "largest_component_rows": len(entries[0]),
                    "row_counts": dict(zip(PARTITIONS, [int(v) for v in assigned])),
                    "warning": "Data-derived deterministic sensitivity split; cannot guarantee class/source/target balance."}


PARTITIONS = ("train", "val", "test")


def prepare_df(source, args):
    df = pd.read_csv(source, low_memory=False, encoding="utf-8-sig")
    needed = ["record_id", "chemistry_group", "split", "source_dataset", "architecture", "monomers_json", "fractions_json"]
    missing = [key for key in needed if key not in df]
    if missing:
        raise ValueError(f"Master dataset missing {missing}")
    if df.record_id.duplicated().any():
        raise ValueError("Duplicate record_id in master CSV")
    if set(df.split) != set(PARTITIONS):
        raise ValueError(f"Unexpected split values: {df.split.unique()}")
    if (df.groupby("chemistry_group").split.nunique() > 1).any():
        raise ValueError("Original chemistry groups cross partitions")
    split_meta = {"policy": args.split_policy,
                  "original_split_rows": df.split.value_counts().to_dict()}
    if args.split_policy == "monomer_component":
        df = df.copy()
        labels, extra = partition_monomer_components(df, args.seed)
        df["split"] = labels
        split_meta["monomer_component"] = extra
    split_meta["chosen_split_rows_full"] = df.split.value_counts().to_dict()
    split_meta["chosen_split_group_counts_full"] = {s: int(df.loc[df.split == s, "chemistry_group"].nunique()) for s in PARTITIONS}
    if args.quick:
        # Quick mode is only a smoke test. Keep every partition and ensure all
        # source-specific targets remain represented where possible.
        parts = []
        for s, cap in (("train", 1500), ("val", 400), ("test", 400)):
            part = df[df.split == s]
            if len(part) > cap:
                # Stratify by provenance so Tg data is present in quick mode.
                sampled = []
                proportions = part.source_dataset.value_counts(normalize=True)
                for k, source_name in enumerate(proportions.index):
                    subset = part[part.source_dataset == source_name]
                    take = max(1, int(round(cap * proportions.iloc[k])))
                    sampled.append(subset.sample(n=min(take, len(subset)), random_state=args.seed))
                part = pd.concat(sampled).drop_duplicates("record_id")
                if len(part) > cap:
                    part = part.sample(n=cap, random_state=args.seed)
            parts.append(part)
        df = pd.concat(parts, ignore_index=True)
    split_meta["chosen_split_rows_used"] = df.split.value_counts().to_dict()
    split_meta["shared_exact_monomers"] = exact_monomer_overlap(df)
    return df.reset_index(drop=True), split_meta


def exact_monomer_overlap(df):
    sets = {s: set() for s in PARTITIONS}
    for s, cell in zip(df.split, df.monomers_json):
        sets[s].update(str(m) for m in field_list(cell))
    return {f"{a}_{b}": len(sets[a] & sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}


def scaled_targets(df, target_names):
    raw = np.stack([pd.to_numeric(df[t], errors="coerce").to_numpy(dtype=np.float64) for t in target_names], axis=1)
    avail = np.isfinite(raw)
    train = df.split.eq("train").to_numpy()
    mean, std, train_counts = [], [], []
    for j, target in enumerate(target_names):
        observed = raw[train & avail[:, j], j]
        if len(observed) < 10:
            raise ValueError(f"{target} has only {len(observed)} training labels in this split")
        mean.append(float(np.mean(observed)))
        std.append(max(float(np.std(observed)), 1e-10))
        train_counts.append(len(observed))
    mean, std = np.asarray(mean), np.asarray(std)
    normalized = (raw - mean) / std
    normalized[~avail] = 0
    return raw, normalized.astype(np.float32), avail, mean, std, np.asarray(train_counts)


def make_loader(x, y, mask, subset, batch_size, shuffle=False, seed=SEED):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(PolymerDataset(x[subset], y[subset], mask[subset]),
                      batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=generator)


def masked_loss(pred, truth, mask, weights):
    # Same average-across-observed-tasks objective as Stage 1.2 for P0/P1/P2.
    sq = (pred.float() - truth).square() * mask
    count = mask.sum(dim=0)
    active = count.gt(0)
    if not bool(active.any()):
        return pred.float().sum() * 0
    per = sq.sum(dim=0) / count.clamp_min(1.0)
    w = weights[active]
    return (per[active] * w).sum() / w.sum().clamp_min(1e-8)


def weights_for_tasks(target_names, counts, scheme, cap):
    if scheme == "uniform":
        return np.ones(len(counts), dtype=float)
    # P3 tests a bounded relative task-weight adjustment. Exact weights are
    # logged in JSON and checkpoint; not called uncertainty weighting.
    raw = np.sqrt(max(counts) / np.maximum(1, counts))
    return np.minimum(raw, cap)


@torch.no_grad()
def evaluate(model, loader, device, target_names, mean, std):
    model.eval()
    pred, truth, avail = [], [], []
    for x, y, mask in loader:
        pred.append(model(x.to(device)).float().cpu().numpy())
        truth.append(y.numpy())
        avail.append(mask.numpy().astype(bool))
    if not pred:
        raise RuntimeError("Empty data split")
    p = np.concatenate(pred)
    t = np.concatenate(truth)
    m = np.concatenate(avail)
    details = {}
    norm_errors = []
    for j, name in enumerate(target_names):
        keep = m[:, j]
        if not keep.any():
            details[name] = {"n": 0, "R2": None, "MAE": None, "RMSE": None, "NRMSE": None}
            continue
        true = t[keep, j] * std[j] + mean[j]
        predicted = p[keep, j] * std[j] + mean[j]
        norm_rmse = float(np.sqrt(np.mean((p[keep, j] - t[keep, j]) ** 2)))
        norm_errors.append(norm_rmse)
        details[name] = {"n": int(keep.sum()), "R2": float(r2_score(true, predicted)) if keep.sum() >= 2 else None,
                         "MAE": float(mean_absolute_error(true, predicted)),
                         "RMSE": float(np.sqrt(mean_squared_error(true, predicted))),
                         "NRMSE": norm_rmse}
    return {"macro_nrmse": float(np.mean(norm_errors)) if norm_errors else math.inf,
            "per_task": details, "pred_normalized": p, "true_normalized": t, "mask": m}


def model_config(args, vocab_size, target_names, max_len):
    return {"vocab_size": vocab_size, "d_model": args.d_model, "heads": args.heads,
            "layers": args.layers, "ffn": args.ffn, "dropout": args.dropout,
            "max_len": max_len, "n_targets": len(target_names)}


@torch.no_grad()
def embedding_probe(model, loader, device, max_rows=512):
    """Descriptive collapse check, not an independent transfer benchmark."""
    model.eval()
    batches = []
    n = 0
    for x, _, _ in loader:
        z = model.encode(x.to(device)).float().cpu().numpy()
        take = min(len(z), max_rows - n)
        batches.append(z[:take])
        n += take
        if n >= max_rows:
            break
    if n < 2:
        return {"n": n}
    z = np.concatenate(batches, axis=0)
    centered = z - z.mean(axis=0)
    variance = centered.var(axis=0)
    # Effective rank via normalized singular energy of centered embeddings.
    energy = np.linalg.svd(centered, full_matrices=False, compute_uv=False) ** 2
    ratio = energy / max(float(energy.sum()), 1e-15)
    entropy = float(-np.sum(ratio[ratio > 0] * np.log(ratio[ratio > 0])))
    norms = np.linalg.norm(z, axis=1)
    return {"n": n, "embedding_dim": z.shape[1],
            "mean_dim_variance": float(variance.mean()),
            "fraction_near_constant_dims": float((variance < 1e-7).mean()),
            "effective_rank": float(np.exp(entropy)),
            "mean_embedding_norm": float(norms.mean())}


def train_variant(spec, args, df, encoded, vocab, source, device, out, split_meta):
    name = spec["name"]
    names = spec["targets"]
    ids = encoded[spec["max_len"]]["ids"]
    raw, y, mask, mean, std, counts = scaled_targets(df, names)
    weights_np = weights_for_tasks(names, counts, spec["loss_scheme"], args.weight_cap)
    weights = torch.tensor(weights_np, device=device, dtype=torch.float32)
    # Tg-only PolyMetriX rows have no MD5 supervision. Exclude them from P2
    # batches, including validation. Otherwise empty-label batches produce
    # zero gradients but can still trigger AdamW weight decay.
    has_any_target = mask.any(axis=1)
    partition_ids = {s: np.flatnonzero(df.split.eq(s).to_numpy() & has_any_target) for s in PARTITIONS}
    if any(not len(v) for v in partition_ids.values()):
        raise ValueError(f"{name} has an empty labeled partition: { {k: len(v) for k, v in partition_ids.items()} }")
    loaders = {s: make_loader(ids, y, mask, partition_ids[s],
                              args.batch_size if s == "train" else args.eval_batch_size,
                              shuffle=(s == "train"), seed=args.seed) for s in PARTITIONS}

    # Reset seed for identical initial shared layers across P0/P1/P2/P3.
    seed_all(args.seed, args.deterministic)
    config = model_config(args, len(vocab), names, spec["max_len"])
    model = PolymerTransformer(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.65, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best = float("inf")
    best_epoch, stale = 0, 0
    history = []
    checkpoint = out / f"1_3_{name}_best.pt"
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, nrows = 0., 0
        for x, truth, observed in loaders["train"]:
            x = x.to(device)
            truth = truth.to(device)
            observed = observed.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                prediction = model(x)
                loss = masked_loss(prediction, truth, observed, weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss for {name} at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.item()) * len(x)
            nrows += len(x)
        valid = evaluate(model, loaders["val"], device, names, mean, std)
        criterion = valid["macro_nrmse"]
        if not np.isfinite(criterion):
            raise RuntimeError(f"Nonfinite validation metric for {name}")
        scheduler.step(criterion)
        hist = {"epoch": epoch, "train_masked_mse": total / max(nrows, 1),
                "val_macro_nrmse": criterion,
                "val_task_nrmse": {k: v["NRMSE"] for k, v in valid["per_task"].items()},
                "lr": float(optimizer.param_groups[0]["lr"])}
        history.append(hist)
        if criterion < best - args.min_delta:
            best, best_epoch, stale = criterion, epoch, 0
            torch.save({"state_dict": model.state_dict(), "vocab": vocab, "targets": names,
                        "target_mean": mean.tolist(), "target_std": std.tolist(),
                        "model_config": config, "max_monomers": args.max_monomers,
                        "best_epoch": epoch, "seed": args.seed,
                        "stage": "1_3", "variant": name, "split_policy": args.split_policy,
                        "loss_scheme": spec["loss_scheme"], "task_weights": weights_np.tolist(),
                        "source_sha256": sha256(source),
                        "note": "encode(ids) returns 128-dimensional CLS representation with default d_model=128"}, checkpoint)
        else:
            stale += 1
        print(f"[{name}] epoch {epoch:03d} trainMSE={hist['train_masked_mse']:.4f} valNRMSE={criterion:.4f} best={best:.4f}@{best_epoch} stale={stale}/{args.patience}", flush=True)
        if stale >= args.patience:
            print(f"[{name}] early stop at epoch {epoch}", flush=True)
            break
    elapsed = time.perf_counter() - start
    # Test once, after validation-based checkpoint selection.
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    val_final = evaluate(model, loaders["val"], device, names, mean, std)
    test_final = evaluate(model, loaders["test"], device, names, mean, std)
    probe = embedding_probe(model, loaders["test"], device)
    per_task = test_final["per_task"]
    common = [per_task[p]["NRMSE"] for p in MD5 if p in per_task and per_task[p]["NRMSE"] is not None]
    common_val = [val_final["per_task"][p]["NRMSE"] for p in MD5 if p in val_final["per_task"] and val_final["per_task"][p]["NRMSE"] is not None]
    # Train-only target statistics and missingness, for auditable task weighting.
    report = {
        "name": name, "targets": names, "max_len": spec["max_len"],
        "labeled_rows_used_by_split": {s: len(partition_ids[s]) for s in PARTITIONS},
        "loss_scheme": spec["loss_scheme"], "task_weights": {p: float(w) for p, w in zip(names, weights_np)},
        "training_labels_per_target": {p: int(c) for p, c in zip(names, counts)},
        "training": {"epochs_run": len(history), "best_epoch": best_epoch,
                     "best_val_macro_nrmse": best, "elapsed_seconds": elapsed,
                     "history": history},
        "model_parameters": int(sum(x.numel() for x in model.parameters())),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "val": val_final["per_task"], "test": test_final["per_task"],
        "val_macro_nrmse_own_tasks": val_final["macro_nrmse"],
        "test_macro_nrmse_own_tasks": test_final["macro_nrmse"],
        "val_macro_nrmse_common_md5": float(np.mean(common_val)) if common_val else None,
        "test_macro_nrmse_common_md5": float(np.mean(common)) if common else None,
        "embedding_diagnostic_test_subset": probe,
    }
    return report


def figure(results, stats, output):
    names = list(results)
    fig, axes = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    ax = axes.ravel()
    fig.suptitle("Stage 1.3 | Controlled polymer pretraining ablations", fontsize=17)
    colors = ["#4c82b8", "#d79345", "#4ca78c", "#a178b5"]

    # A each model validation learning curves
    for i, name in enumerate(names):
        history = results[name]["training"]["history"]
        ax[0].plot([x["epoch"] for x in history], [x["val_macro_nrmse"] for x in history],
                   label=name, color=colors[i % len(colors)])
    ax[0].set_title("A | Validation macro NRMSE (own tasks)")
    ax[0].set_xlabel("Epoch")
    ax[0].legend(fontsize=8)

    # B compare only common MD five targets
    ax[1].bar(range(len(names)), [results[n]["test_macro_nrmse_common_md5"] for n in names],
              color=colors[:len(names)])
    ax[1].set_xticks(range(len(names)), names, rotation=25, ha="right")
    ax[1].set_title("B | Held-out NRMSE, common MD five")

    # C R2 per MD task
    width = .75 / max(1, len(names))
    for i, name in enumerate(names):
        r2 = [results[name]["test"].get(p, {}).get("R2") for p in MD5]
        ax[2].bar(np.arange(len(MD5)) + (i - (len(names) - 1) / 2) * width,
                  [np.nan if x is None else x for x in r2], width=width,
                  label=name, color=colors[i % len(colors)])
    ax[2].axhline(0, color="gray", linewidth=.8)
    ax[2].set_xticks(range(len(MD5)), MD5, rotation=20)
    ax[2].set_title("C | Test R², common tasks")
    ax[2].legend(fontsize=7)

    # D number of train labels per task
    labels = stats["task_labeled_train"]
    ax[3].bar(list(labels), list(labels.values()), color="#739bb6")
    ax[3].set_title("D | Train labels per target")
    ax[3].tick_params(axis="x", rotation=20)

    # E truncation
    keys = sorted(stats["tokenization"], key=int)
    ax[4].bar(keys, [stats["tokenization"][n]["truncation_fraction"] * 100 for n in keys], color="#b98ca5")
    ax[4].set_title("E | Sequence truncation")
    ax[4].set_ylabel("Rows truncated (%)")

    # F relative task weights in each variant
    for i, name in enumerate(names):
        values = [results[name]["task_weights"].get(p, 0) for p in TARGETS]
        ax[5].plot(range(len(TARGETS)), values, marker="o", label=name, color=colors[i % len(colors)])
    ax[5].set_xticks(range(len(TARGETS)), TARGETS, rotation=20)
    ax[5].set_title("F | Training task weights")
    ax[5].legend(fontsize=7)

    # G embedding effective ranks
    ax[6].bar(names, [results[n]["embedding_diagnostic_test_subset"].get("effective_rank", np.nan) for n in names],
              color=colors[:len(names)])
    ax[6].tick_params(axis="x", rotation=25)
    ax[6].set_title("G | CLS embedding effective rank")
    ax[6].set_ylabel("Effective rank (sampled test)")

    # H train optimization losses
    for i, name in enumerate(names):
        history = results[name]["training"]["history"]
        ax[7].plot([x["epoch"] for x in history], [x["train_masked_mse"] for x in history],
                   label=name, color=colors[i % len(colors)])
    ax[7].set_yscale("log")
    ax[7].set_xlabel("Epoch")
    ax[7].set_title("H | Masked training MSE (own tasks)")
    ax[7].legend(fontsize=8)

    # I target-wise prediction gains relative to P0
    baseline = results.get("P0_SIX_160")
    if baseline:
        for i, name in enumerate(names):
            diffs = []
            for p in MD5:
                reference = baseline["test"].get(p, {}).get("NRMSE")
                estimate = results[name]["test"].get(p, {}).get("NRMSE")
                diffs.append(reference - estimate if reference is not None and estimate is not None else np.nan)
            ax[8].plot(range(len(MD5)), diffs, marker="o", label=name, color=colors[i % len(colors)])
        ax[8].axhline(0, color="gray", linewidth=.8)
        ax[8].set_xticks(range(len(MD5)), MD5, rotation=20)
        ax[8].set_ylabel("P0 NRMSE - variant NRMSE")
    else:
        ax[8].text(.5, .5, "P0 not in selected models", ha="center", transform=ax[8].transAxes)
    ax[8].set_title("I | Improvement over P0 on held-out MD tasks")
    ax[8].legend(fontsize=7)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def safe_json(v):
    if isinstance(v, dict):
        return {str(k): safe_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [safe_json(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.floating,)):
        return safe_json(float(v))
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def main():
    args = get_args()
    if args.d_model % args.heads:
        raise ValueError("d_model must be divisible by heads")
    if args.max_monomers > 4 or args.max_monomers < 1:
        raise ValueError("Stage 1.2 compatible tokenizer supports 1..4 monomers")
    if args.quick:
        args.epochs = min(args.epochs, 2)
        args.patience = min(args.patience, 2)
    seed_all(args.seed, args.deterministic)
    torch.set_num_threads(max(1, args.threads))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    source = data_path(args.data)
    base = (args.out or Path(__file__).resolve().parent / "stage1_3_outputs").resolve()
    run_id = args.run_id or (datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + f"_seed{args.seed}_{args.split_policy}" + ("_quick" if args.quick else ""))
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        raise ValueError("run-id can only contain letters, numbers, dots, hyphens and underscores")
    out = base / run_id
    # No silent overwrite of previous work or checkpoint file.
    out.mkdir(parents=True, exist_ok=False)
    print(f"[SOURCE] {source}", flush=True)
    print(f"[OUTPUT] {out}", flush=True)
    print(f"[DEVICE] {device}" + (f" | {torch.cuda.get_device_name()}" if device.type == "cuda" else ""), flush=True)
    df, split_meta = prepare_df(source, args)
    print(f"[DATA] N={len(df):,}; split={split_meta['chosen_split_rows_used']}; shared-monomers={split_meta['shared_exact_monomers']}", flush=True)
    tokens = [record_tokens(row, args.max_monomers) for _, row in df.iterrows()]
    train_ids = np.flatnonzero(df.split.eq("train").to_numpy())
    vocab = token_vocab(tokens, train_ids)
    encoded = {}
    for length in (160, 256):
        ids, truncated, unknown = encode_sequences(tokens, vocab, length)
        encoded[length] = {"ids": ids, "truncated": truncated,
                           "unknown": dict(unknown.most_common(20))}
        print(f"[TOKENS] max_len={length}; truncated={truncated:,} ({truncated/len(df):.2%}); unknown={sum(unknown.values())}", flush=True)
    if encoded[256]["truncated"] / len(df) > .01:
        print("[WARN] >1% sequences still truncated at 256; consider a longer follow-up experiment.", flush=True)

    all_specs = [
        {"name": "P0_SIX_160", "targets": TARGETS, "max_len": 160, "loss_scheme": "uniform"},
        {"name": "P1_SIX_256", "targets": TARGETS, "max_len": 256, "loss_scheme": "uniform"},
        {"name": "P2_MD5_256", "targets": MD5, "max_len": 256, "loss_scheme": "uniform"},
        {"name": "P3_SIX_WEIGHTED_256", "targets": TARGETS, "max_len": 256, "loss_scheme": "inverse_sqrt_capped"},
    ]
    specs = all_specs if args.only == "all" else [all_specs[int(args.only[1])]]
    results = {}
    full_train = df.loc[df.split == "train"]
    stats = {"task_labeled_train": {t: int(full_train[t].notna().sum()) for t in TARGETS},
             "tokenization": {str(n): {"truncated": value["truncated"],
                                      "truncation_fraction": value["truncated"] / len(df),
                                      "unseen_tokens_top20": value["unknown"]}
                              for n, value in encoded.items()}}
    start = time.perf_counter()
    for spec in specs:
        print(f"[START] {spec['name']} | {spec['targets']} | max_len={spec['max_len']}", flush=True)
        results[spec["name"]] = train_variant(spec, args, df, encoded, vocab, source, device, out, split_meta)
    elapsed = time.perf_counter() - start
    comparison = {name: {"val_macro_nrmse_common_md5": record["val_macro_nrmse_common_md5"],
                         "test_macro_nrmse_common_md5": record["test_macro_nrmse_common_md5"],
                         "test_macro_nrmse_own_tasks": record["test_macro_nrmse_own_tasks"],
                         "best_epoch": record["training"]["best_epoch"]}
                  for name, record in results.items()}
    report = {
        "stage": "1_3_controlled_transformer_pretraining",
        "created_utc": datetime.now(timezone.utc).isoformat(), "run_id": run_id,
        "input": {"master": str(source), "sha256": sha256(source)},
        "output": str(out), "device": str(device), "pytorch": torch.__version__,
        "configuration": {"seed": args.seed, "split_policy": args.split_policy,
                          "quick_smoke_test": args.quick, "only": args.only,
                          "epochs": args.epochs, "patience": args.patience,
                          "min_delta": args.min_delta, "batch_size": args.batch_size,
                          "eval_batch_size": args.eval_batch_size, "lr": args.lr,
                          "weight_decay": args.weight_decay, "dropout": args.dropout,
                          "d_model": args.d_model, "heads": args.heads,
                          "layers": args.layers, "ffn": args.ffn,
                          "max_monomers": args.max_monomers, "weight_cap": args.weight_cap},
        "split_audit": split_meta,
        "data_audit": {"n_rows": len(df), "n_unique_groups": int(df.chemistry_group.nunique()),
                       **stats, "vocab_size": len(vocab)},
        "model_comparison": comparison,
        "models": results,
        "elapsed_seconds_all_models": elapsed,
        "cuda_peak_memory_mib": float(torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else None,
        "limitations": [
            "This remains supervised property pretraining, not masked-language pretraining.",
            "P0 is newly trained at 160 tokens; it is NOT necessarily numerically identical to an archived Stage 1.2 checkpoint.",
            "The uploaded Stage 1.2 GPU script already defaults to 256 tokens; do not label it a 160-token model without checking its actual checkpoint.",
            "P2 MD5 has different supervised task set; compare common MD5 only, and report Tg separately for six-task variants.",
            "Original group split is not monomer-disjoint. Optional --split-policy monomer_component is a separate sensitivity experiment.",
            "Strict monomer-component split changes evaluation distributions and cannot be compared directly to original split without qualifications.",
            "Validation alone selects best epochs; the test set is evaluated once after restoring the selected checkpoint.",
            "Embedding effective rank is a collapse diagnostic, not proof of chemically transferable information.",
            "BCPs BigSMILES compatibility must be independently validated before any downstream transfer claims.",
        ],
        "files": {"json": "1_3_transformer_pretraining.json",
                  "png": "1_3_transformer_pretraining.png",
                  "checkpoints": [f"1_3_{spec['name']}_best.pt" for spec in specs]},
    }
    figure(results, stats, out / "1_3_transformer_pretraining.png")
    (out / "1_3_transformer_pretraining.json").write_text(
        json.dumps(safe_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[DONE] {run_id} | elapsed={elapsed:.1f}s | outputs={out}", flush=True)
    for name, val in comparison.items():
        print(f"  {name}: common MD5 test NRMSE={val['test_macro_nrmse_common_md5']:.4f}; best_epoch={val['best_epoch']}", flush=True)


if __name__ == "__main__":
    main()
