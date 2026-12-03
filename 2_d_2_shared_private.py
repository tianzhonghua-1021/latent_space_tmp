#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2D.2: Shared/private polymer-process encoder with gradient audit.

Run next to 2_d_1_mesoscale_encoder.py and its companion scripts.
Three matched arms: D2.1 shared fusion, shared/private, shared/private+PCGrad.
Stage1 polymer Transformer is frozen; Stage2 adapters are trainable.
Outputs: one 3x3 PNG, one JSON, and reload-verified Stage2 .pt weights.
The Stage2 PSMILES/name mappings are provisional and require explicit opt-in.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def load_previous():
    path = HERE / "2_d_1_mesoscale_encoder.py"
    if not path.exists():
        raise FileNotFoundError(f"Place this script next to {path.name}: {path}")
    spec = importlib.util.spec_from_file_location("stage2d2_previous", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


d1 = load_previous()
NAMES = d1.NAMES
ARMS = ("D2_SHARED", "SP_EQUAL", "SP_PCGRAD")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=HERE.parent)
    p.add_argument("--bcp", type=Path)
    p.add_argument("--self-assembly", type=Path)
    p.add_argument("--spindb", type=Path)
    p.add_argument("--bcp-sheet", default="diblock")
    p.add_argument("--bcp-header", type=int, default=1)
    p.add_argument("--min-class", type=int, default=50)
    p.add_argument("--stage1-checkpoint", type=Path, required=True)
    p.add_argument("--allow-provisional-psmiles", action="store_true")
    p.add_argument("--output", type=Path, default=HERE / "stage2d_2_outputs")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=70)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--private-scale", type=float, default=0.12,
                   help="Initial sigmoid gate of the private branch (0..1)")
    p.add_argument("--quick", action="store_true", help="2 epochs, pipeline smoke test only")
    return p.parse_args()


class SharedPrivateEncoder(nn.Module):
    """128D common representation plus a task-conditioned private residual.

    encode_shared(...) is a common-space representation suitable for transfer;
    encode(task,...) combines common and private representations and is task-
    dependent. Never describe the latter as task-independent.
    """

    def __init__(self, process_dims, polymer_dim, outputs, private_scale=.12):
        super().__init__()
        self.process_dims = dict(process_dims)
        self.polymer_dim = int(polymer_dim)
        self.outputs = dict(outputs)
        self.private_scale = float(private_scale)
        self.fusion = True
        self.process = nn.ModuleDict({name: nn.Sequential(
            nn.Linear(dim, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU())
            for name, dim in process_dims.items()})
        self.polymer = nn.Sequential(
            nn.Linear(polymer_dim, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU())
        self.shared_fusion = nn.Sequential(
            nn.Linear(256, 192), nn.GELU(), nn.Dropout(.15),
            nn.Linear(192, 128), nn.LayerNorm(128))
        self.private_fusion = nn.ModuleDict({name: nn.Sequential(
            nn.Linear(256, 96), nn.GELU(), nn.Linear(96, 128), nn.LayerNorm(128))
            for name in process_dims})
        initial_logit = float(np.log(private_scale / (1.0 - private_scale)))
        self.private_gate = nn.ParameterDict({name: nn.Parameter(torch.tensor(initial_logit))
                                               for name in process_dims})
        self.heads = nn.ModuleDict({name: nn.Sequential(
            nn.GELU(), nn.Dropout(.10), nn.Linear(128, outputs[name]))
            for name in process_dims})

    def _features(self, task, process_features, polymer_features):
        pz = self.process[task](process_features)
        polyz = self.polymer(polymer_features)
        return pz, torch.cat([pz, polyz], dim=1)

    def encode_shared(self, task, process_features, polymer_features):
        process_z, fused = self._features(task, process_features, polymer_features)
        return self.shared_fusion(fused) + process_z

    def encode(self, task, process_features, polymer_features):
        process_z, fused = self._features(task, process_features, polymer_features)
        common = self.shared_fusion(fused) + process_z
        return common + torch.sigmoid(self.private_gate[task]) * self.private_fusion[task](fused)

    def forward(self, task, process_features, polymer_features):
        return self.heads[task](self.encode(task, process_features, polymer_features))

    def config(self):
        return {"process_dims": self.process_dims, "polymer_dim": self.polymer_dim,
                "outputs": self.outputs, "private_scale": self.private_scale,
                "representation_dim": 128}


def build_sp(tasks, initial_scale):
    return SharedPrivateEncoder(
        {name: tasks[name]["process"].shape[1] for name in NAMES},
        tasks[NAMES[0]]["polymer"].shape[1],
        {name: tasks[name]["outputs"] for name in NAMES}, initial_scale)


def batch_ids(perms, name, step, batch_size):
    pool = perms[name]
    return pool[(step * batch_size + np.arange(batch_size)) % len(pool)]


def pairwise_gradients(grads, shared_indices):
    vectors = []
    for task_grads in grads:
        vec = torch.cat([task_grads[i].detach().flatten() if task_grads[i] is not None
                         else torch.zeros(0, device=next(g for g in task_grads if g is not None).device)
                         for i in shared_indices])
        vectors.append(vec)
    pair_stats = {}
    for i in range(len(NAMES)):
        for j in range(i + 1, len(NAMES)):
            a, b = vectors[i], vectors[j]
            denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
            pair_stats[f"{NAMES[i]}__{NAMES[j]}"] = (
                float((torch.dot(a, b) / denom).item()) if denom.item() > 1e-12 else 0.)
    return pair_stats, vectors


def pcgrad_merge(grads, shared_indices, nparams, seed):
    """Project conflicting shared gradients; mean task-specific gradients."""
    shared_set = set(shared_indices)
    out = [None] * nparams
    order_rng = np.random.default_rng(seed)
    for idx in range(nparams):
        if idx in shared_set:
            continue
        valid = [g[idx] for g in grads if g[idx] is not None]
        if valid:
            out[idx] = torch.stack(valid).sum(0) / len(grads)
    projected = []
    for i in range(len(grads)):
        current = {idx: (grads[i][idx].clone() if grads[i][idx] is not None else None)
                   for idx in shared_indices}
        other_ids = [j for j in range(len(grads)) if j != i]
        order_rng.shuffle(other_ids)
        for j in other_ids:
            dot = None
            norm = None
            for idx in shared_indices:
                gi, gj = current[idx], grads[j][idx]
                if gi is None or gj is None:
                    continue
                contribution = torch.sum(gi * gj)
                magnitude = torch.sum(gj * gj)
                dot = contribution if dot is None else dot + contribution
                norm = magnitude if norm is None else norm + magnitude
            if dot is not None and dot.item() < 0 and norm.item() > 1e-12:
                coef = dot / (norm + 1e-12)
                for idx in shared_indices:
                    if current[idx] is not None and grads[j][idx] is not None:
                        current[idx] = current[idx] - coef * grads[j][idx]
        projected.append(current)
    for idx in shared_indices:
        valid = [p[idx] for p in projected if p[idx] is not None]
        if valid:
            out[idx] = torch.stack(valid).sum(0) / len(grads)
    return out


def train_sp(arm, tasks, args, device):
    d1.seed_everything(args.seed + 300)
    model = build_sp(tasks, args.private_scale).to(device)
    params = list(model.parameters())
    named = list(model.named_parameters())
    shared_indices = [i for i, (name, _) in enumerate(named)
                      if name.startswith("polymer.") or name.startswith("shared_fusion.")]
    if not shared_indices:
        raise RuntimeError("No shared gradient parameters found")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.02)
    weights = {name: d1.class_weight(tasks[name], device) for name in NAMES}
    best_state, best_val, best_epoch, stale = None, float("inf"), 0, 0
    history = []
    nepochs = 2 if args.quick else args.epochs
    for epoch in range(1, nepochs + 1):
        model.train()
        perms = {name: np.random.permutation(tasks[name]["split"]["train"]) for name in NAMES}
        nsteps = max((len(ids) + args.batch_size - 1) // args.batch_size for ids in perms.values())
        train_losses, cosines = [], []
        for step in range(nsteps):
            optimizer.zero_grad(set_to_none=True)
            losses = [d1.batch_loss(model, name, tasks[name],
                                    batch_ids(perms, name, step, args.batch_size), device, weights[name])
                      for name in NAMES]
            if any(not torch.isfinite(loss) for loss in losses):
                raise FloatingPointError(f"Nonfinite loss {arm} epoch {epoch}")
            # Inspect the *unmodified* task gradients before applying PCGrad.
            task_grads = [torch.autograd.grad(loss, params, retain_graph=i < len(losses) - 1,
                                              allow_unused=True)
                          for i, loss in enumerate(losses)]
            cos, _ = pairwise_gradients(task_grads, shared_indices)
            cosines.append(cos)
            if arm == "SP_PCGRAD":
                merged = pcgrad_merge(task_grads, shared_indices, len(params),
                                      args.seed + 100000 * epoch + step)
            else:
                merged = []
                for i in range(len(params)):
                    valid = [grads[i] for grads in task_grads if grads[i] is not None]
                    merged.append(torch.stack(valid).sum(0) / len(task_grads) if valid else None)
            for param, grad in zip(params, merged):
                param.grad = grad
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            train_losses.append(float(torch.stack(losses).mean().item()))
        val_loss, task_vals = d1.validate_loss(model, NAMES, tasks, device, weights)
        pair_mean = {pair: float(np.mean([value[pair] for value in cosines])) for pair in cosines[0]}
        pair_conflict = {pair: float(np.mean([value[pair] < 0 for value in cosines])) for pair in cosines[0]}
        entry = {"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss,
                 "val_loss_by_task": task_vals, "gradient_cosine": pair_mean,
                 "gradient_conflict_fraction": pair_conflict,
                 "mean_gradient_cosine": float(np.mean(list(pair_mean.values()))),
                 "conflict_fraction": float(np.mean(list(pair_conflict.values())))}
        history.append(entry)
        if val_loss < best_val - 1e-6:
            best_val, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or epoch == nepochs:
            print(f"[{arm}] epoch={epoch:03d} train={entry['train_loss']:.4f} "
                  f"val={val_loss:.4f} conflict={entry['conflict_fraction']:.2%} "
                  f"best={best_val:.4f}@{best_epoch}", flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state, strict=True)
    return model, history, best_epoch


def export_checkpoint(path, model, tasks, args, best_epoch, stage1_sha, arm):
    blob = {"stage": "2D.2", "model_mode": arm, "model_class": "SharedPrivateEncoder",
            "model_config": model.config(), "model_state": {k: v.cpu().detach().clone()
                                                         for k, v in model.state_dict().items()},
            "stage1_checkpoint_path": str(args.stage1_checkpoint),
            "stage1_checkpoint_sha256": stage1_sha,
            "seed": args.seed, "best_epoch": best_epoch, "encoder_output_dim": 128,
            "preprocessing": {name: {"process": tasks[name]["process_state"],
                                     "polymer_embedding": tasks[name]["embedding_state"],
                                     "regression_target_center": tasks[name]["y_center"],
                                     "regression_target_scale": tasks[name]["y_scale"],
                                     "classes": tasks[name]["classes"]} for name in NAMES},
            "inference_note": "Import SharedPrivateEncoder from 2_d_2_shared_private.py. "
                              "encode_shared(task, process, polymer) returns a common 128D space; "
                              "encode(task, process, polymer) is task-conditioned. "
                              "Restore train-only preprocessing and Stage1 polymer embeddings."}
    torch.save(blob, path)
    restored_blob = torch.load(path, map_location="cpu", weights_only=True)
    restored = SharedPrivateEncoder(**{k: restored_blob["model_config"][k] for k in
                                      ("process_dims", "polymer_dim", "outputs", "private_scale")})
    restored.load_state_dict(restored_blob["model_state"], strict=True)
    restored.eval()
    original_device = next(model.parameters()).device
    model.cpu().eval()
    ix = tasks[NAMES[0]]["split"]["val"][:4]
    proc, poly = tasks[NAMES[0]]["process"][ix], tasks[NAMES[0]]["polymer"][ix]
    with torch.no_grad():
        diffs = [torch.max(torch.abs(f(model, proc, poly) - f(restored, proc, poly))).item()
                 for f in [lambda m,p,z: m.encode_shared(NAMES[0],p,z),
                           lambda m,p,z: m.encode(NAMES[0],p,z)]]
    model.to(original_device)
    if max(diffs) > 1e-6:
        raise RuntimeError(f"Checkpoint reload verification failed: {diffs}")
    return float(max(diffs))


def plot_report(results, histories, path):
    fig, axes = plt.subplots(3, 3, figsize=(19.5, 14), constrained_layout=True)
    fig.suptitle("Stage 2D.2 | Shared-private transfer and gradient conflict", fontsize=19)
    colors = ("#91a5bc", "#e3a057", "#429f99")
    for row, name in enumerate(NAMES):
        metric = "macro_f1" if name == "BCPs" else "r2"
        vals = [results[arm][name]["scores"]["test"][metric] for arm in ARMS]
        ax = axes[row, 0]
        ax.bar(range(3), vals, color=colors)
        ax.set_xticks(range(3), ["D2.1", "SP equal", "SP PCGrad"])
        ax.axhline(0, lw=.8, color="#666")
        if name == "BCPs": ax.set_ylim(0, 1)
        ax.set_title(f"{'ADG'[row]} | {name} held-out {metric}")
        ax = axes[row, 1]
        for arm, color in zip(ARMS, colors):
            h = histories[arm]
            ax.plot([e["epoch"] for e in h], [e["val_loss_by_task"][name] for e in h],
                    label=arm, color=color, lw=1.7)
        ax.set_title(f"{'BEH'[row]} | {name} validation objective")
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=7)
        ax = axes[row, 2]
        if row == 0:
            pairs = [f"{NAMES[i]}__{NAMES[j]}" for i in range(3) for j in range(i+1,3)]
            h = histories["SP_EQUAL"]
            for pair in pairs:
                ax.plot([e["epoch"] for e in h], [e["gradient_cosine"][pair] for e in h], label=pair)
            ax.axhline(0, color="#666", lw=.8)
            ax.legend(fontsize=7)
            ax.set_title("C | SP equal: shared-gradient cosine")
        elif row == 1:
            for arm, color in zip(ARMS[1:], colors[1:]):
                h = histories[arm]
                ax.plot([e["epoch"] for e in h], [e["conflict_fraction"] for e in h],
                        color=color, label=arm)
            ax.set_ylim(0, 1)
            ax.set_title("F | Fraction of conflicting gradient pairs")
            ax.legend(fontsize=8)
        else:
            vals = [results[arm][name]["embedding_intervention_drop"] for arm in ARMS]
            ax.bar(range(3), vals, color=colors)
            ax.set_xticks(range(3), ["D2.1", "SP equal", "SP PCGrad"])
            ax.axhline(0, color="#666", lw=.8)
            ax.set_title("I | SpinDB structure replacement Δ R²")
        ax.set_xlabel("Epoch" if row != 2 else "")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.14)
    fig.savefig(path, dpi=165, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    if not args.allow_provisional_psmiles:
        raise SystemExit("Provisional polymer mapping: pass --allow-provisional-psmiles to acknowledge")
    if not 0 < args.private_scale < 1:
        raise ValueError("--private-scale must be between 0 and 1")
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        raise ValueError("epochs, patience and batch-size must be positive")
    d1.seed_everything(args.seed)
    torch.set_num_threads(max(1, args.threads))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    args._device = device
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    frames, paths = d1.c2.prepare_data(args)
    stage1, vocab, config = d1.c2.stage1_model(args.stage1_checkpoint, device)
    bcp_map, structure_meta, name_map, tokens, units, issues = d1.c2.structure_catalog(
        frames, vocab, config)
    upstream = d1.c2.encode_catalog(stage1, tokens, device)
    del stage1
    tasks = d1.prepare_tasks(args, frames, bcp_map, name_map, upstream)
    stage1_sha = d1.c2.file_sha(args.stage1_checkpoint)
    results, histories, checkpoints = {}, {}, {}
    for arm in ARMS:
        print(f"[START] {arm} | device={device}", flush=True)
        if arm == "D2_SHARED":
            model, history, best = d1.train_model("D2_SHARED_FUSION", tasks, args, device)
        else:
            model, history, best = train_sp(arm, tasks, args, device)
        results[arm] = d1.evaluate_model(model, tasks, device, NAMES)
        histories[arm] = history
        if arm != "D2_SHARED":
            weights_path = output / f"2_d_2_{arm}_multitask_encoder.pt"
            diff = export_checkpoint(weights_path, model, tasks, args, best, stage1_sha, arm)
            checkpoints[arm] = {"filename": weights_path.name, "best_epoch": best,
                                "reload_max_abs_diff": diff, "encoder_dim": 128,
                                "common_and_task_conditioned_embeddings": True}
        else:
            checkpoints[arm] = {"best_epoch": best, "saved": False,
                                "reason": "Original D2.1 checkpoint already available"}
        for name in NAMES:
            key = "macro_f1" if name == "BCPs" else "r2"
            score = results[arm][name]["scores"]["test"][key]
            print(f"[TEST] {arm:<12s} {name:<13s} {key}={score:+.4f}", flush=True)
    meta = {"stage": "2D.2", "created_utc": datetime.now(timezone.utc).isoformat(),
            "run": {"seed": args.seed, "quick": args.quick, "epochs": 2 if args.quick else args.epochs,
                    "patience": args.patience, "batch_size": args.batch_size, "lr": args.lr,
                    "private_scale": args.private_scale, "device": str(device)},
            "stage1": {"checkpoint": str(args.stage1_checkpoint), "sha256": stage1_sha,
                       "weights_frozen": True},
            "data_sources": {name: {"path": str(path), "sha256": d1.c2.file_sha(path)}
                             for name, path in paths.items()},
            "adapter": {"tokenizable_repeat_units": len(units),
                        "tokenization_failures": issues,
                        "provisional_chemistry_validation_pending": True},
            "splits": {name: {"group_policy": task["group_policy"],
                               "group_warnings": task["group_warnings"],
                               "class_names": task["classes"],
                               "structure_coverage": task["coverage"],
                               "n_total": len(task["y"]),
                               "partitions": {split: {"rows": len(ix),
                                                      "groups": len(set(task["groups"][ix]))}
                                              for split, ix in task["split"].items()}}
                       for name, task in tasks.items()},
            "results": results, "histories": histories, "checkpoints": checkpoints,
            "interpretation": {
                "D2_SHARED": "D2.1 shared fusion retrained on identical group split",
                "SP_EQUAL": "Task-private residual branches, equal task losses; audit native shared gradients",
                "SP_PCGRAD": "Same SP architecture; PCGrad on polymer and shared-fusion parameters only",
                "selection": "Best epoch based on average validation objective across three tasks",
                "leakage_guard": "Scaler fitted on train only; test groups never used for training or model selection",
                "gradient_diagnostics": "Cosines measured BEFORE PCGrad; negative cosine indicates task conflict",
                "checkpoint_usage": "Use encode_shared for a common 128D transfer representation; "
                                    "encode(task,...) requires a known task adapter; "
                                    "PEDOT is unseen, requiring new process adapter and transfer validation",
                "limitation": "Single seed; uncertainty and downstream gains require repeated group splits"}}
    png = output / "2_d_2_shared_private.png"
    report = output / "2_d_2_shared_private.json"
    plot_report(results, histories, png)
    with report.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=d1.c2.json_default if hasattr(d1.c2, "json_default") else str)
    print(f"[DONE] results={report}\n       chart={png}\n       weights={list(checkpoints)}", flush=True)


if __name__ == "__main__":
    main()
