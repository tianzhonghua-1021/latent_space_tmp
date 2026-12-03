#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 2B.2 | CPU-safe hierarchical polymer/condition transfer.

Requires these files beside this script:
  2_b_adapter_validation.py (Stage 2B.0 parser)
  1_3_transformer_pretraining.py (Stage 1 model definition)

Example (Linux CPU):
  python 2_b_2_hierarchical_finetune.py --input /path/BCPs.xlsx \
      --stage1-checkpoint /path/1_3_P2_MD5_256_best.pt --device cpu

Optional CPU-expensive encoder fine tuning:
  python 2_b_2_hierarchical_finetune.py --input /path/BCPs.xlsx \
      --stage1-checkpoint /path/1_3_P2_MD5_256_best.pt \
      --enable-finetune --epochs 18 --batch-size 24 --threads 8

Exactly one comprehensive JSON and one 3x3 PNG per run, plus checkpoint PT(s).
No extra CSV; no modifications to input or Stage1 checkpoint.

IMPORTANT: BigSMILES -> repeat-unit PSMILES is a *lossy candidate adapter*.
Raw exterior fragments and bonding descriptor metadata are preserved in JSON;
the Stage1 encoder cannot natively understand those descriptors. Feature flags
capture their presence but are NOT chemically complete representations.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


ROOT = Path(__file__).resolve().parent


def import_from_file(filename, name):
    file = ROOT / filename
    if not file.is_file():
        raise FileNotFoundError(f"Required sibling file not found: {file}")
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b0 = import_from_file("2_b_adapter_validation.py", "bcp_b0")
stage1 = import_from_file("1_3_transformer_pretraining.py", "polybench_stage1")


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--stage1-checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / "stage2b_2_outputs")
    p.add_argument("--sheet", default="diblock")
    p.add_argument("--header-row", type=int, default=1)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--enable-finetune", action="store_true")
    p.add_argument("--quick", action="store_true", help="2 epoch smoke test; metrics not scientific")
    p.add_argument("--min-class-rows", type=int, default=50)
    return p.parse_args()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def f1_stats(y, pred, labels):
    return {"macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
            "support": {str(k): int((y == k).sum()) for k in labels}}


def get_group_key(parsed):
    """Canonical unit-set grouping: same block-unit chemistry never crosses splits.

    This is deliberately more conservative than literal BigSMILES grouping.
    It does NOT guarantee scaffold-disjoint generalization.
    """
    units = []
    for block in parsed["blocks"]:
        if not block["grammar"].get("ok"):
            return None
        ps = [u.get("canonical_candidate") for u in block["repeat_unit_candidates"]]
        if not ps or any(x is None for x in ps):
            return None
        units.append(tuple(sorted(ps)))
    return json.dumps(sorted(units), sort_keys=True)


def unit_ids(psmiles, vocab, max_len):
    # Exactly the Stage1 single-monomer training template. This is a proxy:
    # [ARCH_HOMO] and [R100] refer to a unit, not actual block composition.
    tokens = ["[CLS]", "[ARCH_HOMO]", "[M1]", "[R100]"]
    tokens += stage1.smiles_tokens(psmiles)
    tokens.append("[SEP]")
    if len(tokens) > max_len:
        raise ValueError(f"Stage1 sequence truncated ({len(tokens)}>{max_len}): {psmiles}")
    unknown = sorted(set(t for t in tokens if t not in vocab))
    if unknown:
        raise ValueError(f"Stage1 vocabulary OOV {unknown} for {psmiles}")
    ids = np.zeros(max_len, dtype=np.int64)
    ids[:len(tokens)] = [vocab[t] for t in tokens]
    return ids


def load_stage1(path, device):
    if not path.is_file():
        raise FileNotFoundError(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(ckpt["model_config"])
    vocab = ckpt["vocab"]
    model = stage1.PolymerTransformer(**config)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    return model, vocab, config


def build_structures(df, vocab, max_len):
    unique_text = df["BigSMILES"].unique().tolist()
    canonical_units = []
    unit_to_id = {}
    structures = {}
    rejected = {}
    metadata = {}
    for smi in unique_text:
        p = b0.evaluate_unique_bigsmiles(smi, vocab)
        if not p["parse_ok"] or len(p["blocks"]) != 2:
            rejected[smi] = p["full_conversion_status"]
            continue
        if not all(b["grammar"].get("ok") for b in p["blocks"]):
            rejected[smi] = "block_grammar"
            continue
        block_ids = []
        try:
            for block in p["blocks"]:
                ids = []
                for u in block["repeat_unit_candidates"]:
                    candidate = u.get("canonical_candidate")
                    if not u["rdkit_valid"] or candidate is None:
                        raise ValueError("invalid_repeat_unit")
                    if candidate not in unit_to_id:
                        unit_ids(candidate, vocab, max_len)  # verify before caching
                        unit_to_id[candidate] = len(canonical_units)
                        canonical_units.append(candidate)
                    ids.append(unit_to_id[candidate])
                block_ids.append(ids)
        except ValueError as exc:
            rejected[smi] = str(exc)
            continue
        if any(not x for x in block_ids):
            rejected[smi] = "empty_block"
            continue
        external = [x for x in p["external_fragments"] if x.strip()]
        left_right = [tuple(b["grammar"].get(k) for k in ("terminal_left", "terminal_right")) for b in p["blocks"]]
        desc = Counter(d for b in p["blocks"] for u in b["repeat_unit_candidates"] for d in u["descriptors"])
        # Small explicit metadata proxy; raw strings retained in report.
        feats = [float(bool(external)), float(len(external)), float(sum(len(t) for t in external)),
                 float(sum(len(x) for x in block_ids)),
                 float(desc.get("[$]", 0)), float(desc.get("[>]", 0)), float(desc.get("[<]", 0)),
                 float(any(b["grammar"].get("endgroups_raw") for b in p["blocks"]))]
        structures[smi] = {"units": block_ids, "group": get_group_key(p), "metadata": feats}
        metadata[smi] = {"outside": external, "terminal_descriptors": left_right,
                         "unit_descriptors": [[u["descriptors"] for u in b["repeat_unit_candidates"]] for b in p["blocks"]],
                         "n_units": [len(x) for x in block_ids]}
    if not canonical_units:
        raise RuntimeError("No unit PSMILES passed Stage1 tokenizer validation")
    tokens = np.stack([unit_ids(s, vocab, max_len) for s in canonical_units])
    return structures, rejected, metadata, canonical_units, tokens


@torch.no_grad()
def frozen_unit_embeddings(model, tokens, device, batch_size=64):
    emb = []
    model.eval()
    for i in range(0, len(tokens), batch_size):
        t = torch.as_tensor(tokens[i:i+batch_size], device=device, dtype=torch.long)
        emb.append(model.encode(t).cpu().numpy().astype(np.float32))
    return np.concatenate(emb)


def merge_embeddings(emb, structs, smi):
    a, b = structs[smi]["units"]
    return np.concatenate([emb[a].mean(axis=0), emb[b].mean(axis=0),
                           np.abs(emb[a].mean(axis=0)-emb[b].mean(axis=0))], axis=0)


def fingerprint_matrix(structs, smi_list, unit_names):
    # Structural baseline independent of pretrained Transformer.
    fp = []
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    for s in unit_names:
        mol = Chem.MolFromSmiles(s)
        fp.append(np.asarray(generator.GetFingerprintAsNumPy(mol), dtype=np.float32))
    fp = np.stack(fp)
    rows = []
    for smi in smi_list:
        a, b = structs[smi]["units"]
        x = (fp[a].mean(axis=0), fp[b].mean(axis=0))
        rows.append(np.concatenate([x[0], x[1], np.abs(x[0]-x[1])]))
    return np.stack(rows).astype(np.float32)


def group_split(groups, seed):
    index = np.arange(len(groups))
    s1 = GroupShuffleSplit(n_splits=1, test_size=.20, random_state=seed)
    trainval, test = next(s1.split(index, groups=groups))
    s2 = GroupShuffleSplit(n_splits=1, test_size=.1875, random_state=seed+1)
    train_local, val_local = next(s2.split(trainval, groups=groups[trainval]))
    return {"train": trainval[train_local], "val": trainval[val_local], "test": test}


def ensure_split_valid(split, groups):
    sets = {k: set(groups[v]) for k, v in split.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if sets[a] & sets[b]:
            raise AssertionError(f"Chemical grouping leakage between {a} and {b}")


def train_rf(x, y, split, seed):
    m = RandomForestClassifier(n_estimators=180, min_samples_leaf=2,
                               class_weight="balanced_subsample", n_jobs=8, random_state=seed)
    m.fit(x[split["train"]], y[split["train"]])
    pred = {k: m.predict(x[idx]) for k, idx in split.items()}
    return m, pred


class FusionHead(nn.Module):
    def __init__(self, input_dim, n_classes):
        super().__init__()
        self.seq = nn.Sequential(nn.Linear(input_dim, 128), nn.GELU(), nn.Dropout(.25),
                                 nn.Linear(128, 64), nn.GELU(), nn.Dropout(.15),
                                 nn.Linear(64, n_classes))

    def forward(self, x):
        return self.seq(x)


def fit_frozen_head(x, y, split, n_classes, args, device, file):
    model = FusionHead(x.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.02)
    counts = np.bincount(y[split["train"]], minlength=n_classes)
    # The fixed class list is never learned from validation/test labels.
    weights = 1.0 / np.sqrt(np.maximum(counts, 1))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights / weights.mean(), device=device, dtype=torch.float))
    data = TensorDataset(torch.from_numpy(x[split["train"]]), torch.from_numpy(y[split["train"]]))
    loader = DataLoader(data, batch_size=64, shuffle=True)
    best, stale, history = -1., 0, []
    limit = 2 if args.quick else max(8, args.epochs)
    for epoch in range(1, limit+1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            val_pred = model(torch.as_tensor(x[split["val"]], device=device)).argmax(1).cpu().numpy()
        score = float(f1_score(y[split["val"]], val_pred, labels=list(range(n_classes)), average="macro", zero_division=0))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_macro_f1": score})
        print(f"[FROZEN HEAD] epoch {epoch} val macro-F1={score:.4f} best={max(best,score):.4f}", flush=True)
        if score > best + 1e-5:
            best, stale = score, 0
            torch.save({"head_state": model.state_dict(), "input_dim": x.shape[1],
                        "n_classes": n_classes, "best_epoch": epoch}, file)
        else:
            stale += 1
            if stale >= args.patience:
                break
    saved = torch.load(file, map_location=device, weights_only=True)
    model.load_state_dict(saved["head_state"])
    model.eval()
    with torch.no_grad():
        pred = {k: model(torch.as_tensor(x[idx], device=device)).argmax(1).cpu().numpy() for k, idx in split.items()}
    return pred, history, saved["best_epoch"]


class EndToEnd(nn.Module):
    def __init__(self, stage1_model, condition_dim, n_classes):
        super().__init__()
        self.unit_encoder = stage1_model
        h = stage1_model.norm.normalized_shape[0]
        self.fusion = FusionHead(3*h + condition_dim, n_classes)

    def forward(self, unit_tokens, row_unit_lists, conditions):
        # Multiple rows can share a structure: encode each unique unit only once
        # per minibatch, retaining a full differentiable graph.
        unique = sorted({int(i) for row in row_unit_lists for block in row for i in block})
        indices = {u: j for j, u in enumerate(unique)}
        z = self.unit_encoder.encode(unit_tokens[unique])
        rows = []
        for blocks in row_unit_lists:
            a = z[[indices[i] for i in blocks[0]]].mean(0)
            b = z[[indices[i] for i in blocks[1]]].mean(0)
            rows.append(torch.cat([a, b, (a-b).abs()]))
        return self.fusion(torch.cat([torch.stack(rows), conditions], dim=1))


def fit_finetune(model, all_tokens, row_units, cond, y, split, args, device, out):
    train_ids = split["train"]
    val_ids = split["val"]
    counts = np.bincount(y[train_ids], minlength=int(y.max())+1)
    weight = 1/np.sqrt(np.maximum(counts, 1))
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(weight/weight.mean(), device=device, dtype=torch.float))
    opt = torch.optim.AdamW([{"params": model.unit_encoder.parameters(), "lr": args.lr*.2},
                            {"params": model.fusion.parameters(), "lr": args.lr}], weight_decay=args.weight_decay)
    token_tensor = torch.as_tensor(all_tokens, device=device, dtype=torch.long)
    cond_tensor = torch.as_tensor(cond, device=device, dtype=torch.float)
    best, stale, history = -1., 0, []
    best_epoch = None
    for epoch in range(1, (2 if args.quick else args.epochs)+1):
        model.train()
        idx = np.random.permutation(train_ids)
        losses = []
        for start in range(0, len(idx), args.batch_size):
            chunk = idx[start:start+args.batch_size]
            opt.zero_grad()
            logits = model(token_tensor, [row_units[i] for i in chunk], cond_tensor[chunk])
            loss = loss_fn(logits, torch.as_tensor(y[chunk], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            losses.append(float(loss.item()))
        val_logits = predict_logits(model, token_tensor, row_units, cond_tensor, val_ids, args.batch_size)
        val_pred = val_logits.argmax(1)
        score = float(f1_score(y[val_ids], val_pred, labels=list(range(int(y.max())+1)), average="macro", zero_division=0))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_macro_f1": score})
        print(f"[FINETUNE] epoch {epoch} val macro-F1={score:.4f} best={max(best,score):.4f}", flush=True)
        if score > best + 1e-5:
            best, stale, best_epoch = score, 0, epoch
            torch.save({"encoder_state": model.unit_encoder.state_dict(),
                        "fusion_state": model.fusion.state_dict(), "best_epoch": epoch}, out)
        else:
            stale += 1
            if stale >= args.patience:
                break
    saved = torch.load(out, map_location=device, weights_only=True)
    model.unit_encoder.load_state_dict(saved["encoder_state"])
    model.fusion.load_state_dict(saved["fusion_state"])
    token_tensor = torch.as_tensor(all_tokens, device=device, dtype=torch.long)
    preds = {k: predict_logits(model, token_tensor, row_units, cond_tensor, idx, args.batch_size).argmax(1)
             for k, idx in split.items()}
    return preds, history, best_epoch


@torch.no_grad()
def predict_logits(model, tokens, row_units, conditions, indices, batch_size):
    model.eval()
    parts = []
    for i in range(0, len(indices), batch_size):
        chunk = indices[i:i+batch_size]
        logits = model(tokens, [row_units[j] for j in chunk], conditions[chunk])
        parts.append(logits.cpu().numpy())
    return np.concatenate(parts) if parts else np.zeros((0, model.fusion.seq[-1].out_features))


def make_figure(report, y, split, preds, names, path):
    fig, axs = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    a = axs.ravel()
    fig.suptitle("Stage 2B.2 | Hierarchical polymer encoder transfer (group held-out)", fontsize=19)
    models = list(preds)
    xx = np.arange(len(models))
    for j, (field, title) in enumerate((("macro_f1", "A | Test macro-F1"),
                                       ("balanced_accuracy", "B | Test balanced accuracy"),
                                       ("accuracy", "C | Test accuracy"))):
        a[j].bar(xx, [report["models"][k]["test"][field] for k in models], color="#4b9b95")
        a[j].set_xticks(xx, models, rotation=25, ha="right", fontsize=9)
        a[j].set_title(title)
        a[j].set_ylim(0, 1)
    v = [len(split[k]) for k in ("train", "val", "test")]
    a[3].bar(["train", "val", "test"], v, color="#d79c5b")
    a[3].set_title("D | Group-disjoint row support")
    counts = Counter(y)
    a[4].bar(range(len(names)), [counts[k] for k in range(len(names))], color="#9d8aaa")
    a[4].set_xticks(range(len(names)), names, rotation=25, ha="right")
    a[4].set_title("E | Class imbalance")
    best = max(models, key=lambda m: report["models"][m]["val"]["macro_f1"])
    cm = np.array(report["models"][best]["test"]["confusion_matrix"])
    im = a[5].imshow(cm, cmap="Blues")
    a[5].set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    a[5].set_yticks(range(len(names)), names, fontsize=8)
    a[5].set_title(f"F | Test confusion: {best} (val-selected)")
    fig.colorbar(im, ax=a[5], fraction=.046)
    for j, key in enumerate(("M2_FROZEN_PRETRAINED", "M3_FINETUNE_PRETRAINED"), start=6):
        history = report["history"].get(key, [])
        if history:
            a[j].plot([h["epoch"] for h in history], [h["val_macro_f1"] for h in history], marker="o", ms=3)
        else:
            a[j].text(.5, .5, "Not run", ha="center", transform=a[j].transAxes)
        a[j].set_title(f"{chr(65+j)} | {key} validation")
        a[j].set_xlabel("Epoch")
        a[j].set_ylabel("Macro-F1")
    group_n = [report["split"][k]["n_chemical_groups"] for k in ("train", "val", "test")]
    a[8].bar(["train", "val", "test"], group_n, color="#7baa86")
    a[8].set_title("I | Chemistry group counts")
    for x in a:
        x.grid(axis="y", alpha=.13)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    args = cli()
    seed_all(args.seed)
    torch.set_num_threads(max(1, args.threads))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    source = args.input.expanduser().resolve()
    out_root = args.output.expanduser().resolve()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_seed{args.seed}" + ("_quick" if args.quick else "")
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    json_path = out / "2_b_2_hierarchical_finetune.json"
    png_path = out / "2_b_2_hierarchical_finetune.png"
    df = pd.read_excel(source, sheet_name=args.sheet, header=args.header_row)
    df.columns = df.columns.map(lambda x: str(x).strip())
    required = ["BigSMILES", "phase1", "f1", "f2", "Mn", "T"]
    if any(col not in df for col in required):
        raise ValueError(f"Missing columns: {[x for x in required if x not in df]}")
    df = df.dropna(subset=["BigSMILES", "phase1", "f1", "f2", "Mn", "T"]).copy()
    df["BigSMILES"] = df.BigSMILES.astype(str).str.strip()
    df["phase1"] = df.phase1.astype(str).str.strip().str.lower()

    encoder, vocab, config = load_stage1(args.stage1_checkpoint, device)
    print(f"[SOURCE] {source}\n[MODEL] {args.stage1_checkpoint}\n[DEVICE] {device}", flush=True)
    structs, rejected, metadata, unit_names, tokens = build_structures(df, vocab, config["max_len"])
    df = df[df.BigSMILES.isin(structs)].copy()
    df = df[df.Mn.gt(0)].copy()
    before_classes = df.phase1.value_counts()
    classes = sorted([k for k, n in before_classes.items() if n >= args.min_class_rows])
    df = df[df.phase1.isin(classes)].copy().reset_index(drop=True)
    if not len(df) or len(classes) < 2:
        raise RuntimeError("Insufficient supported class data")
    # Exact group key: canonical block-unit sets irrespective of serialization.
    groups = np.array([structs[s]["group"] for s in df.BigSMILES])
    split = group_split(groups, args.seed)
    ensure_split_valid(split, groups)
    y = df.phase1.map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=np.int64)
    print(f"[DATA] {len(df):,} rows; {len(set(groups))} groups; classes={classes}", flush=True)
    for k, ids in split.items():
        print(f"[SPLIT] {k}: {len(ids)} rows; {len(set(groups[ids]))} groups; class support={np.bincount(y[ids],minlength=len(classes)).tolist()}", flush=True)
    if any(len(np.unique(y[split[k]])) < 2 for k in ("train", "val", "test")):
        raise RuntimeError("Split has fewer than two classes. Change --seed or revisit class support before training.")

    # All normalization learned on train only. f2 is included but exactly 1-f1,
    # so we preserve it for provenance and explicitly document collinearity.
    # pandas 2.x / NumPy may expose a read-only view; log10(Mn) modifies this
    # array in place, so request an explicit writable copy.
    numeric = df[["f1", "f2", "Mn", "T"]].to_numpy(dtype=np.float64, copy=True)
    numeric[:, 2] = np.log10(numeric[:, 2])
    scale = StandardScaler().fit(numeric[split["train"]])
    cond = scale.transform(numeric).astype(np.float32)
    smi_list = df.BigSMILES.tolist()
    meta = np.array([structs[s]["metadata"] for s in smi_list], dtype=np.float32)
    meta_scale = StandardScaler().fit(meta[split["train"]])
    meta = meta_scale.transform(meta).astype(np.float32)

    unit_emb = frozen_unit_embeddings(encoder, tokens, device)
    frozen = np.stack([merge_embeddings(unit_emb, structs, s) for s in smi_list])
    fingerprint = fingerprint_matrix(structs, smi_list, unit_names)
    features = {"M0_CONDITION_ONLY": cond,
                "M1_STRUCTURE_BASELINE": np.column_stack([fingerprint, cond, meta]),
                "M2_FROZEN_PRETRAINED": np.column_stack([frozen, cond, meta]).astype(np.float32)}
    models, preds, history, files = {}, {}, {}, {}
    labels = list(range(len(classes)))
    for name in ("M0_CONDITION_ONLY", "M1_STRUCTURE_BASELINE"):
        _, yp = train_rf(features[name], y, split, args.seed)
        preds[name] = yp
        models[name] = {part: f1_stats(y[ids], yp[part], labels) for part, ids in split.items()}
        print(f"[{name}] test macro-F1={models[name]['test']['macro_f1']:.4f}", flush=True)

    frozen_path = out / "2_b_2_frozen_best.pt"
    yp, h, best_epoch = fit_frozen_head(features["M2_FROZEN_PRETRAINED"], y, split, len(classes), args, device, frozen_path)
    preds["M2_FROZEN_PRETRAINED"] = yp
    history["M2_FROZEN_PRETRAINED"] = h
    models["M2_FROZEN_PRETRAINED"] = {part: f1_stats(y[ids], yp[part], labels) for part, ids in split.items()}
    files["frozen_checkpoint"] = frozen_path.name

    if args.enable_finetune:
        # Every unit is encoded once per batch; microstructure metadata is
        # fused separately and Stage1 weights are actually updated.
        new_encoder, _, _ = load_stage1(args.stage1_checkpoint, device)
        end2end = EndToEnd(new_encoder, cond.shape[1]+meta.shape[1], len(classes)).to(device)
        row_units = [structs[s]["units"] for s in smi_list]
        finetune_path = out / "2_b_2_finetuned_best.pt"
        yp, h, best_epoch_ft = fit_finetune(end2end, tokens, row_units,
                                           np.column_stack([cond, meta]).astype(np.float32),
                                           y, split, args, device, finetune_path)
        preds["M3_FINETUNE_PRETRAINED"] = yp
        history["M3_FINETUNE_PRETRAINED"] = h
        models["M3_FINETUNE_PRETRAINED"] = {part: f1_stats(y[ids], yp[part], labels) for part, ids in split.items()}
        files["finetune_checkpoint"] = finetune_path.name

    # A reusable mesoscopic model checkpoint must carry the vocabulary,
    # normalization, class mapping, and exact Stage1 architecture. The raw
    # BigSMILES parser source remains an external audited dependency.
    artifact_meta = {
        "stage1_model_config": config, "vocab": vocab, "phase_classes": classes,
        "condition_columns": ["f1", "f2", "log10_Mn", "T"],
        "condition_mean": scale.mean_.tolist(),
        "condition_scale": scale.scale_.tolist(),
        "metadata_mean": meta_scale.mean_.tolist(),
        "metadata_scale": meta_scale.scale_.tolist(),
        "stage1_checkpoint_sha256": b0.sha256(args.stage1_checkpoint),
        "adapter": "block-order preserved, mean-pool repeat-unit embeddings, concatenate a,b,abs(a-b), conditions, metadata",
        "token_proxy": ["[CLS]", "[ARCH_HOMO]", "[M1]", "[R100]", "SMILES", "[SEP]"],
        "warnings": ["Lossy BigSMILES candidate adapter; not a lossless polymer description",
                     "Frozen fusion weights require the original Stage1 encoder weights"],
    }
    for kind, filename in files.items():
        path = out / filename
        stored = torch.load(path, map_location="cpu", weights_only=True)
        stored["inference_metadata"] = artifact_meta
        if kind == "frozen_checkpoint":
            stored["stage1_encoder_state"] = {k: v.detach().cpu() for k, v in encoder.state_dict().items()}
        torch.save(stored, path)
    for name in models:
        print(f"[RESULT] {name} val={models[name]['val']['macro_f1']:.4f} test={models[name]['test']['macro_f1']:.4f}", flush=True)

    report = {
        "stage": "2B.2_hierarchical_transfer", "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "quick": args.quick, "seed": args.seed, "device": str(device), "threads": args.threads,
        "source": {"data": str(source), "sha256": b0.sha256(source),
                   "checkpoint": str(args.stage1_checkpoint), "checkpoint_sha256": b0.sha256(args.stage1_checkpoint)},
        "model_config": config, "phase_classes": classes, "models": models, "history": history,
        "split": {k: {"rows": len(v), "n_chemical_groups": len(set(groups[v])),
                      "phase_counts": dict(Counter(df.phase1.iloc[v]))} for k, v in split.items()},
        "split_policy": "GroupShuffleSplit on sorted canonical repeat-unit block-set pairs, seed fixed before model comparison; val for model selection, test once per model",
        "scalers": {"condition_columns": ["f1", "f2", "log10_Mn", "T"],
                    "condition_mean": scale.mean_.tolist(), "condition_scale": scale.scale_.tolist(),
                    "metadata_mean": meta_scale.mean_.tolist(), "metadata_scale": meta_scale.scale_.tolist()},
        "data_audit": {"rows_after_filter": len(df), "unique_chemistry_groups": len(set(groups)),
                       "n_unique_repeat_units": len(unit_names), "rejected_bigsmiles": rejected,
                       "excluded_phase_counts": {k: int(v) for k, v in before_classes.items() if k not in classes},
                       "per_structure_metadata": metadata,
                       "class_presence_warning": "A held-out split can lack rare classes; macro-F1 still includes all retained labels."},
        "prediction_summary": {name: {k: {"n": len(v[k]), "predicted_label_counts": dict(Counter(classes[int(z)] for z in v[k]))} for k in v} for name, v in preds.items()},
        "limits": ["BigSMILES conversion is candidate-only and loses stochastic connectivity/sequence semantics.",
                   "Mean set pooling imposes equal representation weight, not measured repeat-unit probabilities.",
                   "Stage1 single-unit ARCH_HOMO/R100 template is a proxy and may induce domain shift.",
                   "External fragments and bonding descriptors only enter as coarse metadata counts; not fully chemically modeled.",
                   "f2=1-f1 is redundant but retained with explicit scaler documentation.",
                   "At most ~54 chemistry groups; one seed is exploratory, not definitive proof of transfer.",
                   "Selection among architectures using the displayed test score is forbidden; tune on validation only.",
                   "FROZEN PT stores the trained fusion head, while the immutable Stage1 PT and documented scalers are needed for reuse."],
        "outputs": {"json": json_path.name, "png": png_path.name, **files},
    }
    make_figure(report, y, split, preds, classes, png_path)
    json_path.write_text(json.dumps(b0.sanitize_json(report), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[DONE] {out}", flush=True)


if __name__ == "__main__":
    main()
