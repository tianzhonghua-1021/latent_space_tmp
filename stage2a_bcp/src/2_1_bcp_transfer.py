#!/usr/bin/env python3
"""Stage 2A grouped diblock mesophase transfer from the Stage 1 encoder."""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             log_loss, precision_recall_fscore_support, f1_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from bcp_bigsmiles_adapter import parse_diblock
from mesoscale_model import MesoscaleModel


def audit_module(root):
    path = root / "src" / "2_0_bcp_audit.py"
    spec = importlib.util.spec_from_file_location("bcp_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def choose_group_split(df, labels):
    # Search only for class coverage and row balance, never model performance.
    generator = np.random.default_rng(42)
    best = None
    for candidate in generator.integers(0, 2**31 - 1, size=2000):
        train_val, test = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=int(candidate)).split(
            df, df.phase, df.chemistry_group))
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.17647, random_state=int(candidate)).split(
            df.iloc[train_val], df.phase.iloc[train_val], df.chemistry_group.iloc[train_val]))
        parts = {"train": train_val[a], "val": train_val[b], "test": test}
        counts = {name: df.phase.iloc[rows].value_counts().reindex(labels, fill_value=0)
                  for name, rows in parts.items()}
        if counts["train"].min() < 30 or min(counts["val"].min(), counts["test"].min()) < 20:
            continue
        fractions = np.array([len(parts[name]) / len(df) for name in ("train", "val", "test")])
        score = float(np.abs(fractions - [.70, .15, .15]).sum())
        if best is None or score < best[0]:
            best = (score, int(candidate), parts)
    if best is None:
        raise ValueError("Could not make a group-independent split with all classes represented")
    _, candidate, parts = best
    sets = [set(df.chemistry_group.iloc[parts[name]]) for name in ("train", "val", "test")]
    assert all(not sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2)))
    return candidate, parts


def classify_metrics(y, prob, labels):
    pred = prob.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=np.arange(len(labels)), zero_division=0)
    return {"n": len(y), "macro_f1": float(f1_score(y, pred, labels=np.arange(len(labels)), average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "accuracy": float(accuracy_score(y, pred)),
            "log_loss": float(log_loss(y, prob, labels=np.arange(len(labels)))),
            "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                                  "f1": float(f1[i]), "n": int(support[i])}
                          for i, label in enumerate(labels)},
            "confusion": confusion_matrix(y, pred, labels=np.arange(len(labels))).tolist()}


def full_prob(model, x, n_classes):
    prob = model.predict_proba(x)
    result = np.zeros((len(x), n_classes), dtype=np.float64)
    result[:, model.classes_.astype(int)] = prob
    return np.clip(result, 1e-12, 1.0) / np.clip(result, 1e-12, 1.0).sum(axis=1, keepdims=True)


def neural_predict(model, loader, device):
    model.eval()
    logits, embeddings = [], []
    with torch.no_grad():
        for block_a, block_b, features, _ in loader:
            block_a, block_b, features = block_a.to(device), block_b.to(device), features.to(device)
            z = model.encode_mesoscale(block_a, block_b, features)
            embeddings.append(z.cpu().numpy())
            logits.append(model.classifier(z).softmax(1).cpu().numpy())
    return np.concatenate(logits), np.concatenate(embeddings)


def plot_report(report, output):
    labels = report["labels"]
    models = ["M0_CONDITION_ONLY", "M1_STRUCTURE_BASELINE", "M2_FROZEN_PRETRAINED", "M3_FINETUNE_PRETRAINED"]
    fig, ax = plt.subplots(3, 3, figsize=(20, 15), constrained_layout=True)
    splits = report["split"]["class_counts"]
    x = np.arange(len(labels))
    for i, name in enumerate(("train", "val", "test")):
        ax[0, 0].bar(x, [splits[name][v] for v in labels], bottom=np.array([
            sum(splits[old][v] for old in ("train", "val", "test")[:i]) for v in labels]), label=name)
    ax[0, 0].set_xticks(x, labels, rotation=35)
    ax[0, 0].set_title("A | Phase counts by grouped split")
    ax[0, 0].legend()
    audit = report["audit"]
    ax[0, 1].bar(["parsed", "failed"], [audit["parsed_rows"], audit["workbook_rows"] - audit["parsed_rows"]])
    ax[0, 1].set_title(f"B | BigSMILES projection; {audit['adapter']['truncated_unique_blocks']} truncated blocks")
    for name in models[2:]:
        curve = report["models"][name]["history"]
        ax[0, 2].plot([v["epoch"] for v in curve], [v["val_macro_f1"] for v in curve], label=name[3:])
    ax[0, 2].set_title("C | Validation macro-F1")
    ax[0, 2].set_xlabel("Epoch")
    ax[0, 2].legend(fontsize=8)
    ax[1, 0].bar(range(4), [report["models"][n]["test"]["macro_f1"] for n in models])
    ax[1, 0].set_xticks(range(4), [n[:2] for n in models])
    ax[1, 0].set_title("D | Group-holdout test macro-F1")
    ax[1, 1].bar(np.arange(4) - .18, [report["models"][n]["test"]["balanced_accuracy"] for n in models], .36, label="Balanced acc")
    ax[1, 1].bar(np.arange(4) + .18, [report["models"][n]["test"]["log_loss"] for n in models], .36, label="Log loss")
    ax[1, 1].set_xticks(range(4), [n[:2] for n in models])
    ax[1, 1].set_title("E | Group-holdout metrics")
    ax[1, 1].legend()
    best = report["best_transfer_model"]
    cm = np.array(report["models"][best]["test"]["confusion"], dtype=float)
    cm /= np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax[1, 2].imshow(cm, vmin=0, vmax=1, cmap="Blues")
    ax[1, 2].set_xticks(x, labels, rotation=40)
    ax[1, 2].set_yticks(x, labels)
    ax[1, 2].set_title("F | Best transfer model confusion")
    ax[2, 0].bar(labels, [report["models"][best]["test"]["per_class"][v]["f1"] for v in labels])
    ax[2, 0].tick_params(axis="x", rotation=40)
    ax[2, 0].set_title("G | Per-class test F1")
    ax[2, 1].bar(np.arange(2) - .18, [report["models"][n]["test"]["macro_f1"] for n in models[:2]], .36, label="Group")
    ax[2, 1].bar(np.arange(2) + .18, [report["row_random_reference"][n]["macro_f1"] for n in models[:2]], .36, label="Row random")
    ax[2, 1].set_xticks(range(2), ["M0", "M1"])
    ax[2, 1].set_title("H | Split sensitivity (baselines)")
    ax[2, 1].legend()
    points = np.array(report["test_embeddings_pca"])
    ax[2, 2].scatter(points[:, 0], points[:, 1], c=report["test_embedding_labels"], cmap="tab10", s=8, alpha=.6)
    ax[2, 2].set_title("I | Test embedding PCA (descriptive)")
    fig.suptitle("Stage 2A | Diblock mesophase transfer", fontsize=18)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "runs" / args.run_id
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Run directory is already populated: {out}")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(8)
    audit = audit_module(root)
    df, audit_report = audit.audit_workbook(root)
    counts = df.phase.value_counts()
    group_counts = df.groupby("phase").chemistry_group.nunique()
    labels = sorted(counts[(counts >= 100) & (group_counts >= 5)].index.tolist())
    excluded = df[~df.phase.isin(labels) | df.parsed.isna() | df.conflicting_key]
    df = df[df.phase.isin(labels) & df.parsed.notna() & ~df.conflicting_key].reset_index(drop=True)
    split_seed, parts = choose_group_split(df, labels)
    class_counts = {name: df.phase.iloc[rows].value_counts().reindex(labels, fill_value=0).astype(int).to_dict()
                    for name, rows in parts.items()}
    label_map = {label: i for i, label in enumerate(labels)}
    y = df.phase.map(label_map).to_numpy(dtype=np.int64)
    stage1, saved, base = audit.load_stage1(root)
    vocab = dict(saved["vocab"])
    new_tokens = sorted(audit_report["adapter"]["new_tokens"])
    for token in new_tokens:
        vocab[token] = len(vocab)
    if new_tokens:
        embedding = nn.Embedding(len(vocab), base.embedding.embedding_dim, padding_idx=0)
        with torch.no_grad():
            embedding.weight[:len(saved["vocab"])].copy_(base.embedding.weight)
            for token in new_tokens:
                embedding.weight[vocab[token]].copy_(base.embedding.weight[vocab["[UNK]"]] +
                                                     .01 * torch.randn_like(base.embedding.weight[0]))
        base.embedding = embedding
    tokenized = [[audit.block_tokens(block, stage1) for block in row["parsed"]["blocks"]]
                 for _, row in df.iterrows()]
    length = max(len(tokens) for pair in tokenized for tokens in pair)
    if length > saved["model_config"]["max_len"]:
        raise ValueError("BCP block token length exceeds Stage 1 positional embedding")
    arrays = [stage1.make_ids([pair[i] for pair in tokenized], vocab, length) for i in (0, 1)]
    if any(item[2] for item in arrays):
        raise ValueError("BCP block token truncation")
    block_ids = [item[0] for item in arrays]
    unknown_count = sum(token not in vocab for pair in tokenized for tokens in pair for token in tokens)
    if unknown_count:
        raise ValueError(f"Unknown BCP tokens after extension: {unknown_count}")
    connector_features = []
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fingerprint_cache = {}
    fingerprints = []
    for parsed in df.parsed:
        row_fp, metadata = [], []
        for block in parsed["blocks"]:
            array = []
            for unit in block["units"]:
                key = unit["canonical"]
                if key not in fingerprint_cache:
                    fingerprint_cache[key] = generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(key))
                array.append(fingerprint_cache[key])
            row_fp.append(np.mean(array, axis=0))
            metadata.extend([len(block["units"]), *[block["connectors"].count(code) for code in ("[$]", "[<]", "[>]")]])
        fingerprints.append(np.concatenate(row_fp))
        connector_features.append(metadata)
    connector_features = np.asarray(connector_features, dtype=np.float32)
    basic = np.column_stack([df.f1.to_numpy(dtype=float), np.log10(df.Mn.to_numpy(dtype=float)),
                             df["T"].to_numpy(dtype=float)]).astype(np.float32)
    if not np.isfinite(basic).all():
        raise ValueError("Missing or invalid composition, Mn, or T in training scope")
    condition = basic
    structure = np.column_stack([np.asarray(fingerprints), basic, connector_features])
    fusion_raw = np.column_stack([basic, connector_features])
    scaler = StandardScaler().fit(fusion_raw[parts["train"]])
    fusion = scaler.transform(fusion_raw).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.quick:
        raise RuntimeError("Formal Stage 2A training requires a Slurm-allocated CUDA GPU")
    loaders = {}
    for name, rows in parts.items():
        dataset = TensorDataset(torch.from_numpy(block_ids[0][rows]), torch.from_numpy(block_ids[1][rows]),
                                torch.from_numpy(fusion[rows]), torch.from_numpy(y[rows]))
        loaders[name] = DataLoader(dataset, batch_size=64, shuffle=name == "train")
    models = {}
    baseline_predictions = {}
    for name, x in (("M0_CONDITION_ONLY", condition), ("M1_STRUCTURE_BASELINE", structure)):
        model = RandomForestClassifier(n_estimators=20 if args.quick else 200,
                                       min_samples_leaf=2, max_features=.7, n_jobs=8, random_state=42,
                                       class_weight="balanced_subsample")
        model.fit(x[parts["train"]], y[parts["train"]])
        val_prob = full_prob(model, x[parts["val"]], len(labels))
        baseline_predictions[name] = (model, x)
        models[name] = {"val": classify_metrics(y[parts["val"]], val_prob, labels)}
    weights = np.bincount(y[parts["train"]], minlength=len(labels))
    class_weights = torch.tensor(len(parts["train"]) / (len(labels) * weights), dtype=torch.float32, device=device)
    best_states = {}
    for name, frozen in (("M2_FROZEN_PRETRAINED", True), ("M3_FINETUNE_PRETRAINED", False)):
        torch.manual_seed(42)
        model = MesoscaleModel(copy.deepcopy(base), fusion.shape[1], len(labels), frozen).to(device)
        encoder_params = [p for p in model.stage1.parameters() if p.requires_grad]
        head_params = list(model.fusion.parameters()) + list(model.classifier.parameters())
        optimizer = torch.optim.AdamW([{"params": head_params, "lr": 3e-4},
                                       {"params": encoder_params, "lr": 3e-5}], weight_decay=.02)
        amp = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best_f1, best_logloss, best_epoch, bad = -1., math.inf, 0, 0
        history = []
        for epoch in range(1, (2 if args.quick else args.epochs) + 1):
            model.train()
            losses = []
            for block_a, block_b, features, targets in loaders["train"]:
                block_a, block_b, features, targets = (item.to(device) for item in (block_a, block_b, features, targets))
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(block_a, block_b, features)
                    loss = nn.functional.cross_entropy(logits.float(), targets, weight=class_weights)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite {name} loss at epoch {epoch}")
                amp.scale(loss).backward()
                amp.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                amp.step(optimizer)
                amp.update()
                losses.append(float(loss.item()))
            val_prob, _ = neural_predict(model, loaders["val"], device)
            val_metrics = classify_metrics(y[parts["val"]], val_prob, labels)
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                            "val_macro_f1": val_metrics["macro_f1"], "val_log_loss": val_metrics["log_loss"]})
            improved = (val_metrics["macro_f1"] > best_f1 + 1e-6 or
                        (abs(val_metrics["macro_f1"] - best_f1) <= 1e-6 and val_metrics["log_loss"] < best_logloss))
            if improved:
                best_f1, best_logloss, best_epoch, bad = val_metrics["macro_f1"], val_metrics["log_loss"], epoch, 0
                best_states[name] = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                models[name] = {"val": val_metrics, "best_epoch": best_epoch}
            else:
                bad += 1
            print(name, epoch, "val macro-F1", round(val_metrics["macro_f1"], 4), "best", round(best_f1, 4), flush=True)
            if bad >= 12:
                break
        models[name]["history"] = history
    best_name = max(("M2_FROZEN_PRETRAINED", "M3_FINETUNE_PRETRAINED"),
                    key=lambda name: (models[name]["val"]["macro_f1"], -models[name]["val"]["log_loss"]))
    predictions, embeddings = {}, {}
    for name, (model, x) in baseline_predictions.items():
        prob = full_prob(model, x[parts["test"]], len(labels))
        models[name]["test"] = classify_metrics(y[parts["test"]], prob, labels)
        predictions[name] = prob
    for name, frozen in (("M2_FROZEN_PRETRAINED", True), ("M3_FINETUNE_PRETRAINED", False)):
        model = MesoscaleModel(copy.deepcopy(base), fusion.shape[1], len(labels), frozen).to(device)
        model.load_state_dict(best_states[name])
        prob, z = neural_predict(model, loaders["test"], device)
        models[name]["test"] = classify_metrics(y[parts["test"]], prob, labels)
        predictions[name], embeddings[name] = prob, z
    row_random = {}
    ix = np.arange(len(df))
    train_val_random, test_random = train_test_split(
        ix, test_size=len(parts["test"]), random_state=42, stratify=y)
    train_random, _ = train_test_split(train_val_random, test_size=len(parts["val"]),
                                      random_state=42, stratify=y[train_val_random])
    for name, x in (("M0_CONDITION_ONLY", condition), ("M1_STRUCTURE_BASELINE", structure)):
        model = RandomForestClassifier(n_estimators=20 if args.quick else 200,
                                       min_samples_leaf=2, max_features=.7, n_jobs=8, random_state=42,
                                       class_weight="balanced_subsample")
        model.fit(x[train_random], y[train_random])
        row_random[name] = classify_metrics(y[test_random], full_prob(model, x[test_random], len(labels)), labels)
    test_rows = parts["test"]
    for name in models:
        prob = predictions[name]
        models[name]["test_no_phase2"] = classify_metrics(
            y[test_rows][df.phase2.iloc[test_rows].isna().to_numpy()],
            prob[df.phase2.iloc[test_rows].isna().to_numpy()], labels)
    model = MesoscaleModel(copy.deepcopy(base), fusion.shape[1], len(labels), best_name == "M2_FROZEN_PRETRAINED").to(device)
    model.load_state_dict(best_states[best_name])
    model.eval()
    first = next(iter(loaders["test"]))
    first = [item[:2].to(device) for item in first]
    with torch.no_grad():
        reference_z = model.encode_mesoscale(*first[:3]).cpu()
        reference_logits = model(*first[:3]).cpu()
    expanded_config = {**saved["model_config"], "vocab_size": len(vocab)}
    checkpoint = {"state_dict": best_states[best_name], "best_transfer_model": best_name,
                  "stage1_checkpoint_sha256": sha256(root / "source_stage1" / "1_2_best.pt"),
                  "vocab": vocab, "stage1_model_config": expanded_config,
                  "adapter_version": 1, "adapter_projection": audit_report["adapter"]["projection"],
                  "labels": labels, "feature_order": ["f1", "log10_Mn", "T", "A_n_units", "A_dollar", "A_left", "A_right",
                                                      "B_n_units", "B_dollar", "B_left", "B_right"],
                  "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist(),
                  "max_block_len": length, "seed": 42,
                  "split_ind": {name: df.ind.iloc[rows].astype(int).tolist() for name, rows in parts.items()}}
    ckpt_path = out / "2_1_best_mesoscale_encoder.pt"
    torch.save(checkpoint, ckpt_path)
    reloaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    stage1_reload = stage1.PolymerTransformer(**reloaded["stage1_model_config"])
    restored = MesoscaleModel(stage1_reload, len(reloaded["feature_order"]), len(labels), best_name == "M2_FROZEN_PRETRAINED").to(device)
    restored.load_state_dict(reloaded["state_dict"])
    restored.eval()
    with torch.no_grad():
        assert torch.allclose(reference_z, restored.encode_mesoscale(*first[:3]).cpu(), atol=1e-6)
        assert torch.allclose(reference_logits, restored(*first[:3]).cpu(), atol=1e-6)
    pca = PCA(n_components=2, random_state=42).fit_transform(embeddings[best_name])
    report = {"run_id": args.run_id, "quick": args.quick, "device": str(device),
              "torch": torch.__version__, "cuda_version": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "data_sha256": sha256(root / "data" / "BCPs.xlsx"),
              "stage1_checkpoint_sha256": checkpoint["stage1_checkpoint_sha256"],
              "source_code_sha256": {path.name: sha256(path) for path in (root / "src").glob("*.py")},
              "audit": audit_report, "labels": labels,
              "excluded": {"rows": len(excluded), "by_phase": excluded.phase.value_counts().to_dict(),
                           "invalid_structure_inds": excluded.loc[excluded.parsed.isna(), "ind"].astype(int).tolist(),
                           "conflicting_key_inds": excluded.loc[excluded.conflicting_key, "ind"].astype(int).tolist()},
              "training_rows": len(df), "structure_rows": len(df),
              "tokenizer": {"vocab_size": len(vocab), "new_tokens": new_tokens,
                            "max_block_len": length, "unknown_after_extension": unknown_count, "truncated": 0},
              "split": {"method": "canonical unordered block-chemistry GroupShuffleSplit, deterministic coverage search",
                        "search_seed": 42, "selected_candidate_seed": split_seed,
                        "counts": {name: len(rows) for name, rows in parts.items()},
                        "group_counts": {name: int(df.chemistry_group.iloc[rows].nunique()) for name, rows in parts.items()},
                        "class_counts": class_counts,
                        "ind": checkpoint["split_ind"]},
              "models": models, "best_transfer_model": best_name,
              "row_random_reference": row_random,
              "test_predictions": [{"ind": int(df.ind.iloc[row]), "DOI": str(df.DOI.iloc[row]),
                                     "phase1": df.phase.iloc[row], "phase2": None if pd.isna(df.phase2.iloc[row]) else str(df.phase2.iloc[row]),
                                     "probabilities": {name: predictions[name][i].tolist() for name in models}}
                                    for i, row in enumerate(test_rows)],
              "test_embeddings_pca": pca.tolist(), "test_embedding_labels": y[test_rows].tolist(),
              "reload_check": {"shape": list(reference_z.shape), "embedding_and_logits_equal": True},
              "limitations": ["Repeat-unit projection retains connector metadata but is not a full BigSMILES graph.",
                              "Class coverage was selected using labels only; no model score informed the split.",
                              "Row-random M0/M1 results are an ease reference, not chemical generalization.",
                              "T is a measurement condition; the workbook header does not state its unit."]}
    plot_report(report, out / "2_1_stage2a.png")
    (out / "2_1_stage2a.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE]", args.run_id, best_name,
          {name: round(models[name]["test"]["macro_f1"], 4) for name in models}, flush=True)


if __name__ == "__main__":
    main()
