#!/usr/bin/env python3
r"""PolyBench26 Stage 1.2: supervised Polymer Transformer pretraining.

PowerShell:
  conda activate polybench26
  python -m pip install torch numpy pandas matplotlib scikit-learn
  python 1_2_transformer.py --quick
  python 1_2_transformer.py

All outputs go to <polybench2026>/stage1_2_transformer_outputs:
  1_2_transformer.json, 1_2_transformer.png, 1_2_best.pt

To reuse the representation, load the checkpoint and call model.encode(ids, mask).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TARGETS = ["Cp", "Cv", "Rg", "density", "refractive_index", "Tg_K"]
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[ARCH_HOMO]", "[ARCH_ALT]", "[ARCH_RANDOM]", "[ARCH_BLOCK]", "[ARCH_UNKNOWN]", "[M1]", "[M2]", "[M3]", "[M4]", "[MORE]", "[RATIO_UNKNOWN]"]
# Covers bracket atoms, two-character elements, stereochemical and bond syntax.
SMILES_REGEX = re.compile(r"\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Al|Ca|Fe|Zn|Cu|Sn|Ag|Au|@@?|%\d{2}|\d|\(|\)|\.|=|#|-|\+|\\|/|:|~|\*|\$|[A-Za-z]|[^\s]")
ARCH_TOKEN = {"homopolymer": "[ARCH_HOMO]", "alternating": "[ARCH_ALT]", "random": "[ARCH_RANDOM]", "block": "[ARCH_BLOCK]", "unspecified": "[ARCH_UNKNOWN]"}


def get_args():
    p = argparse.ArgumentParser(description="PolyBench26 multi-task Transformer pretraining")
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=.02)
    p.add_argument("--dropout", type=float, default=.15)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--ffn", type=int, default=256)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--max-monomers", type=int, default=4)
    p.add_argument("--min-delta", type=float, default=.002, help="Minimum improvement in macro validation normalized RMSE")
    p.add_argument("--quick", action="store_true", help="Fast smoke-test subset, 4 epochs; outputs into stage1_2_transformer_quick")
    p.add_argument("--no-embedding-export", action="store_true", help="Do not append per-record embeddings to checkpoint")
    return p.parse_args()


def locate_data(requested):
    options = [requested] if requested else []
    for base in [Path.cwd(), Path(__file__).resolve().parent]:
        options += [base / "PolymerBenchmark2026" / "stage0_2_outputs" / "0_2_master.csv",
                    base / "stage0_2_outputs" / "0_2_master.csv"]
    for p in options:
        if p is not None and p.is_file():
            return p.resolve()
    raise FileNotFoundError("Cannot find 0_2_master.csv; use --data full_path")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_field(value, default):
    try:
        obj = json.loads(value) if isinstance(value, str) else value
        return obj if isinstance(obj, list) else default
    except (TypeError, ValueError):
        return default


def smiles_tokens(s):
    s = str(s).strip()
    toks = SMILES_REGEX.findall(s)
    if "".join(toks) != s:
        raise ValueError(f"Tokenization failed to round-trip SMILES: {s[:80]}")
    return toks


def record_tokens(row, max_monomers):
    monos = parse_field(row["monomers_json"], [])
    ratios = parse_field(row["fractions_json"], [])
    arch = ARCH_TOKEN.get(str(row["architecture"]).lower(), "[ARCH_UNKNOWN]")
    toks = ["[CLS]", arch]
    capped = monos[:max_monomers]
    for i, mono in enumerate(capped):
        toks.append(f"[M{i+1}]")
        if len(ratios) == len(monos) and all(isinstance(v, (int, float)) for v in ratios):
            # Numeric ratio tokens quantized to 0.01. Real labels remain unchanged.
            value = max(0., min(1., float(ratios[i])))
            toks.append(f"[R{round(value * 100):03d}]")
        else:
            toks.append("[RATIO_UNKNOWN]")
        toks.extend(smiles_tokens(mono))
        toks.append("[SEP]")
    if len(monos) > max_monomers:
        toks.append("[MORE]")
    return toks


def token_vocab(token_lists, train_ids):
    counts = Counter(t for i in train_ids for t in token_lists[i])
    # Ratio token space is fixed to avoid OOV for unseen test compositions.
    vocab = dict.fromkeys(SPECIAL + [f"[R{i:03d}]" for i in range(101)])
    for tok in sorted(counts):
        vocab.setdefault(tok, None)
    return {t: i for i, t in enumerate(vocab)}


def make_ids(token_lists, vocab, max_len):
    ids = np.zeros((len(token_lists), max_len), dtype=np.int64)
    lengths = np.zeros(len(token_lists), dtype=np.int32)
    truncated = 0
    for i, tokens in enumerate(token_lists):
        if len(tokens) > max_len:
            truncated += 1
            tokens = tokens[:max_len - 1] + ["[SEP]"]
        lengths[i] = len(tokens)
        ids[i, :len(tokens)] = [vocab.get(t, vocab["[UNK]"]) for t in tokens]
    return ids, lengths, truncated


class PolymerDataset(Dataset):
    def __init__(self, ids, y, mask, row_ids):
        self.ids = torch.from_numpy(ids)
        self.y = torch.from_numpy(y.astype(np.float32))
        self.mask = torch.from_numpy(mask.astype(np.float32))
        self.row_ids = np.asarray(row_ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.y[i], self.mask[i]


class PolymerTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, heads, layers, ffn, dropout, max_len, n_targets):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, dim_feedforward=ffn,
                                           dropout=dropout, activation="gelu", batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_targets)

    def encode(self, ids):
        keep = ids.ne(0)
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        h = self.embedding(ids) + self.position(pos)
        h = self.encoder(h, src_key_padding_mask=~keep)
        return self.norm(h[:, 0, :])

    def forward(self, ids):
        return self.head(self.dropout(self.encode(ids)))


def weighted_mask_mse(pred, truth, avail):
    sq = (pred - truth).square() * avail
    count = avail.sum(dim=0)
    # Equal task weight per batch for available tasks; missing targets contribute 0.
    per_task = sq.sum(dim=0) / count.clamp_min(1.)
    active = count.gt(0)
    return per_task[active].mean() if active.any() else pred.sum() * 0


def load_targets(df):
    # Never infer statistics from validation/test. No target access outside masks.
    train = df["split"].eq("train").to_numpy()
    targets = [p for p in TARGETS if p in df.columns]
    raw = np.stack([pd.to_numeric(df[p], errors="coerce").to_numpy(dtype=np.float64) for p in targets], axis=1)
    mask = np.isfinite(raw)
    means, scales = [], []
    for j, name in enumerate(targets):
        y = raw[train & mask[:, j], j]
        if len(y) < 10:
            raise ValueError(f"Insufficient train labels for {name}: {len(y)}")
        means.append(float(y.mean()))
        std = float(y.std())
        scales.append(std if std > 1e-12 else 1.)
    means, scales = np.array(means), np.array(scales)
    z = (raw - means) / scales
    z[~mask] = 0.0
    return targets, raw, z.astype(np.float32), mask, means, scales


@torch.no_grad()
def eval_model(model, loader, device, n_targets):
    model.eval()
    all_pred, all_true, all_mask = [], [], []
    for ids, y, mask in loader:
        p = model(ids.to(device)).cpu().numpy()
        all_pred.append(p)
        all_true.append(y.numpy())
        all_mask.append(mask.numpy())
    if not all_pred:
        return None
    pred = np.concatenate(all_pred)
    truth = np.concatenate(all_true)
    mask = np.concatenate(all_mask).astype(bool)
    per = {}
    for j in range(n_targets):
        valid = mask[:, j]
        if valid.any():
            per[j] = float(np.sqrt(np.mean((pred[valid, j] - truth[valid, j]) ** 2)))
    macro = float(np.mean(list(per.values()))) if per else math.inf
    return {"loss": macro, "per_task_nrmse": per, "pred": pred, "truth": truth, "mask": mask}


def actual_metrics(eval_out, targets, means, scales):
    pred, truth, mask = eval_out["pred"], eval_out["truth"], eval_out["mask"]
    result = {}
    for j, prop in enumerate(targets):
        valid = mask[:, j]
        if not valid.any():
            result[prop] = {"n": 0, "R2": None, "MAE": None, "RMSE": None}
            continue
        true = truth[valid, j] * scales[j] + means[j]
        yhat = pred[valid, j] * scales[j] + means[j]
        result[prop] = {"n": int(valid.sum()), "R2": float(r2_score(true, yhat)) if valid.sum() > 1 else None,
                        "MAE": float(mean_absolute_error(true, yhat)),
                        "RMSE": float(np.sqrt(mean_squared_error(true, yhat)))}
    return result


def plot_panels(history, validation, test, targets, output):
    fig, ax = plt.subplots(2, 3, figsize=(18.5, 10.5), dpi=150, constrained_layout=True)
    ep = [x["epoch"] for x in history]
    ax[0, 0].plot(ep, [x["train_loss"] for x in history], label="train normalized MSE", color="#4786B5")
    ax[0, 0].plot(ep, [x["val_nrmse"] for x in history], label="val macro normalized RMSE", color="#DE8E3D")
    ax[0, 0].set_title("A | Optimization history (different metrics)")
    ax[0, 0].set_xlabel("Epoch")
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].plot(ep, [x["val_nrmse"] for x in history], color="#C77851")
    ax[0, 1].axvline(history[int(np.argmin([x["val_nrmse"] for x in history]))]["epoch"], ls="--", color="#777777")
    ax[0, 1].set_title("B | Validation early stopping")
    ax[0, 1].set_xlabel("Epoch")
    names = targets
    tr2 = [test[n]["R2"] if test[n]["R2"] is not None else np.nan for n in names]
    vr2 = [validation[n]["R2"] if validation[n]["R2"] is not None else np.nan for n in names]
    x = np.arange(len(names))
    ax[0, 2].bar(x - .18, vr2, width=.35, label="Val", color="#4E80B5")
    ax[0, 2].bar(x + .18, tr2, width=.35, label="Test", color="#46A08A")
    ax[0, 2].axhline(0, c="gray", lw=.8)
    ax[0, 2].set_xticks(x, names, rotation=30)
    ax[0, 2].set_title("C | Per-property R²")
    ax[0, 2].legend()
    ax[1, 0].bar(names, [test[n]["n"] for n in names], color="#8B7AB8")
    ax[1, 0].tick_params(axis="x", rotation=30)
    ax[1, 0].set_title("D | Test labeled samples")
    ax[1, 1].bar(names, [test[n]["MAE"] if test[n]["MAE"] is not None else 0 for n in names], color="#58A5A2")
    ax[1, 1].set_yscale("symlog")
    ax[1, 1].tick_params(axis="x", rotation=30)
    ax[1, 1].set_title("E | Test MAE (different physical units)")
    ax[1, 2].plot(ep, [x["lr"] for x in history], color="#9B799C")
    ax[1, 2].set_title("F | Learning-rate schedule")
    ax[1, 2].set_xlabel("Epoch")
    fig.suptitle("PolyBench26 Stage 1.2 | Supervised Polymer Transformer", fontsize=17)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    args = get_args()
    if args.d_model % args.heads:
        raise ValueError("--d-model must be divisible by --heads")
    if args.quick:
        args.epochs = min(args.epochs, 4)
        args.patience = 3
    seed_everything(args.seed)
    torch.set_num_threads(max(1, args.threads))
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    source = locate_data(args.data)
    # Always under the working project root, never under the Git repository.
    work = Path(__file__).resolve().parent
    out = (args.out or work / ("stage1_2_transformer_quick" if args.quick else "stage1_2_transformer_outputs")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(source, low_memory=False)
    for col in ["record_id", "chemistry_group", "architecture", "monomers_json", "fractions_json", "split"]:
        if col not in df:
            raise ValueError(f"Missing column {col}; regenerate 0_2_master.csv")
    if df.record_id.duplicated().any():
        raise ValueError("Duplicate record ids")
    if set(df.split) != {"train", "val", "test"}:
        raise ValueError("Train/val/test splits are required")
    group_split_count = df.groupby("chemistry_group")["split"].nunique()
    if (group_split_count > 1).any():
        raise ValueError("Chemical identity leakage across splits")
    if args.quick:
        # Sample by row only for dry-run; official runs always use full splits.
        pieces = []
        for s, cap in [("train", 5000), ("val", 800), ("test", 800)]:
            d = df[df.split.eq(s)]
            pieces.append(d.sample(n=min(cap, len(d)), random_state=args.seed))
        df = pd.concat(pieces, ignore_index=True)
    targets, raw, y, masks, mean, scale = load_targets(df)
    lists = [record_tokens(row, args.max_monomers) for _, row in df.iterrows()]
    train_ids = np.flatnonzero(df.split.eq("train").to_numpy())
    vocab = token_vocab(lists, train_ids)
    ids, lengths, truncated = make_ids(lists, vocab, args.max_len)
    print(f"[DATA] N={len(df):,}, vocab={len(vocab)}, max_len={args.max_len}, truncated={truncated} ({truncated/len(df):.1%})")
    if truncated / len(df) > .05:
        print("[WARN] >5% structures truncated. Increase --max-len for the formal experiment.")
    loaders = {}
    for s in ("train", "val", "test"):
        subset = np.flatnonzero(df.split.eq(s).to_numpy())
        data = PolymerDataset(ids[subset], y[subset], masks[subset], df.record_id.iloc[subset])
        loaders[s] = DataLoader(data, batch_size=args.batch_size, shuffle=(s == "train"), num_workers=0)
    model = PolymerTransformer(len(vocab), args.d_model, args.heads, args.layers, args.ffn,
                               args.dropout, args.max_len, len(targets)).to(device)
    print(f"[DEVICE] {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.65, patience=3)
    checkpoint = out / "1_2_best.pt"
    best = float("inf")
    best_epoch = -1
    bad = 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, count = 0., 0
        for b_ids, b_y, b_mask in loaders["train"]:
            b_ids, b_y, b_mask = b_ids.to(device), b_y.to(device), b_mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred = model(b_ids)
                loss = weighted_mask_mse(pred.float(), b_y, b_mask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item()) * len(b_ids)
            count += len(b_ids)
        val = eval_model(model, loaders["val"], device, len(targets))
        if val is None:
            raise RuntimeError("Empty validation set")
        val_metric = val["loss"]
        scheduler.step(val_metric)
        lr = float(optimizer.param_groups[0]["lr"])
        record = {"epoch": epoch, "train_loss": running / max(count, 1),
                  "val_nrmse": val_metric, "val_per_task_nrmse": {targets[k]: v for k, v in val["per_task_nrmse"].items()}, "lr": lr}
        history.append(record)
        improved = val_metric < best - args.min_delta
        if improved:
            best = val_metric
            best_epoch = epoch
            bad = 0
            # The checkpoint includes architecture, vocab, property scalers,
            # preprocessing choices and model weights for exact reproduction.
            torch.save({"state_dict": model.state_dict(), "vocab": vocab, "targets": targets,
                        "target_mean": mean.tolist(), "target_std": scale.tolist(),
                        "model_config": {"vocab_size": len(vocab), "d_model": args.d_model,
                                         "heads": args.heads, "layers": args.layers, "ffn": args.ffn,
                                         "dropout": args.dropout, "max_len": args.max_len,
                                         "n_targets": len(targets)},
                        "max_monomers": args.max_monomers, "best_epoch": epoch, "seed": args.seed}, checkpoint)
        else:
            bad += 1
        print(f"epoch {epoch:03d} | train MSE {record['train_loss']:.4f} | val macro NRMSE {val_metric:.4f} | best {best:.4f} @ {best_epoch} | lr={lr:.2g} | patience {bad}/{args.patience}", flush=True)
        if bad >= args.patience:
            print(f"[EARLY STOP] Validation did not improve for {args.patience} epochs")
            break
    elapsed = time.perf_counter() - start
    peak_gpu_memory_mb = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None
    if peak_gpu_memory_mb is not None:
        print(f"[GPU] Peak allocated memory: {peak_gpu_memory_mb:.0f} MiB", flush=True)
    # PyTorch >=2.6 loads only tensors/basic safe objects with weights_only=True.
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    val_final = eval_model(model, loaders["val"], device, len(targets))
    test_final = eval_model(model, loaders["test"], device, len(targets))
    val_metrics = actual_metrics(val_final, targets, mean, scale)
    test_metrics = actual_metrics(test_final, targets, mean, scale)
    # Export embeddings inside the same model checkpoint (no additional CSV files).
    if not args.no_embedding_export:
        model.eval()
        z_list = []
        with torch.no_grad():
            for start_i in range(0, len(ids), args.batch_size):
                batch = torch.from_numpy(ids[start_i:start_i + args.batch_size]).to(device)
                z_list.append(model.encode(batch).cpu().to(torch.float16))
        saved["record_ids"] = df.record_id.astype(str).tolist()
        saved["embeddings_float16"] = torch.cat(z_list, dim=0)
        torch.save(saved, checkpoint)
    plot_panels(history, val_metrics, test_metrics, targets, out / "1_2_transformer.png")
    report = {
        "script": "1_2_transformer.py", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(source), "output": str(out), "checkpoint": str(checkpoint),
        "device": str(device), "pytorch": torch.__version__, "n_records": len(df),
        "peak_gpu_memory_mib": peak_gpu_memory_mb,
        "n_chemical_groups": int(df.chemistry_group.nunique()),
        "split_counts": {s: int(df.split.eq(s).sum()) for s in ("train", "val", "test")},
        "tokenization": {"type": "polymer-aware SMILES tokens + architecture + quantized fractions",
                         "vocab_size": len(vocab), "max_len": args.max_len, "truncated": truncated,
                         "truncation_rate": truncated / len(df),
                         "unknown_fraction_rows": int(sum(len(parse_field(r["fractions_json"], [])) != len(parse_field(r["monomers_json"], [])) for _, r in df.iterrows()))},
        "model": {"d_model": args.d_model, "layers": args.layers, "heads": args.heads,
                  "ffn": args.ffn, "dropout": args.dropout,
                  "n_parameters": int(sum(p.numel() for p in model.parameters()))},
        "training": {"seed": args.seed, "requested_epochs": args.epochs, "epochs_run": len(history),
                     "best_epoch": best_epoch, "best_macro_val_nrmse": best,
                     "patience": args.patience, "min_delta": args.min_delta,
                     "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
                     "elapsed_seconds": elapsed, "history": history},
        "train_target_scaling": {t: {"mean": float(mean[j]), "std": float(scale[j])} for j, t in enumerate(targets)},
        "val": val_metrics, "test": test_metrics,
        "limitations": ["Validation is used for early stopping; test is evaluated only after restoring best checkpoint.",
                        "Chemical group split does not guarantee scaffold-family generalization.",
                        "This is supervised multitask learning; not an unsupervised language model.",
                        "Tg is experimental whereas other labels are MD-derived; model may learn source-specific signals.",
                        "Missing copolymer fractions use [RATIO_UNKNOWN], not assumed physical ratios.",
                        "Tokenized repeat units are not full polymer chains or BigSMILES."]}
    (out / "1_2_transformer.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] best epoch={best_epoch}, val macro NRMSE={best:.4f}; seconds={elapsed:.1f}")
    for prop in targets:
        m = test_metrics[prop]
        print(f"  {prop:18s} n={m['n']:5d} | test R²={m['R2']:+.4f} | MAE={m['MAE']:.5g}")
    print(f"[OUTPUT] {out}")


if __name__ == "__main__":
    main()
