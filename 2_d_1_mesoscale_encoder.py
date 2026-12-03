#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 2D.1 | Train/export 128-D process-conditioned polymer encoders.

Models on identical group-heldout partitions:
  D0_PROCESS       independent process-only 128-D encoder + task head
  D1_LOCAL_FUSION independent polymer/process fusion encoder for each task
  D2_SHARED_FUSION shared polymer projector + shared 128-D fusion encoder,
                   task-specific process adapters and prediction heads

Stage1 polymer transformer weights remain frozen. Stage2 process encoders,
polymer projection, fusion encoder and prediction heads ARE trained. The
standalone 128-D embedding is the output of MesoscaleModel.encode().

Requires these sibling Python files:
  2_c_2_frozen_transfer.py, 1_3_transformer_pretraining.py,
  2_b_adapter_validation.py, 2_c_1_independent_baselines.py

Output: ONE JSON, ONE 3x3 PNG, plus Stage2 best .pt checkpoints.
PSMILES candidate mappings remain provisional, requiring an explicit opt-in.
"""

from __future__ import annotations

import argparse
from collections import Counter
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
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent


def load_prior():
    path = HERE / "2_c_2_frozen_transfer.py"
    if not path.is_file():
        raise FileNotFoundError(f"Companion script absent: {path}")
    spec = importlib.util.spec_from_file_location("stage2d1_c2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c2 = load_prior()
NAMES = ("BCPs", "SelfAssembly", "SpinDB")
MODES = ("D0_PROCESS", "D1_LOCAL_FUSION", "D2_SHARED_FUSION")


def cli():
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
    p.add_argument("--output", type=Path, default=HERE / "stage2d_1_outputs")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=70)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--quick", action="store_true", help="Two epochs only; pipeline check, not scientific results")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MesoscaleModel(nn.Module):
    """Self-contained Stage2 trainable encoder, independent of Stage1 class.

    Stage1 provides cached (fixed) polymer vectors. The trainable process and
    fusion branches learn to represent their interactions. Inference needs
    stage1 tokenizer/checkpoint to calculate raw polymer vectors.
    """

    def __init__(self, process_dims, polymer_dim, outputs, fusion=True, shared=True):
        super().__init__()
        self.fusion = bool(fusion)
        self.shared = bool(shared)
        self.process_dims = dict(process_dims)
        self.polymer_dim = int(polymer_dim)
        self.outputs = dict(outputs)
        self.process = nn.ModuleDict({k: nn.Sequential(nn.Linear(d, 128), nn.LayerNorm(128), nn.GELU(),
                                                        nn.Linear(128, 128), nn.GELU())
                                      for k, d in process_dims.items()})
        if self.fusion:
            self.polymer = nn.Sequential(nn.Linear(polymer_dim, 128), nn.LayerNorm(128), nn.GELU(),
                                         nn.Linear(128, 128), nn.GELU())
            self.fuse = nn.Sequential(nn.Linear(256, 192), nn.GELU(), nn.Dropout(.15),
                                      nn.Linear(192, 128), nn.LayerNorm(128))
        else:
            self.polymer = None
            self.fuse = None
        self.heads = nn.ModuleDict({k: nn.Sequential(nn.GELU(), nn.Dropout(.10), nn.Linear(128, n))
                                    for k, n in outputs.items()})

    def encode(self, task, process_features, polymer_features=None):
        process_z = self.process[task](process_features)
        if not self.fusion:
            return process_z
        if polymer_features is None:
            raise ValueError("Fusion requires a polymer embedding")
        poly_z = self.polymer(polymer_features)
        # Residual processing signal preserves a process-only pathway.
        return self.fuse(torch.cat([process_z, poly_z], dim=1)) + process_z

    def forward(self, task, process_features, polymer_features=None):
        z = self.encode(task, process_features, polymer_features)
        return self.heads[task](z)

    def config(self):
        return {"process_dims": self.process_dims, "polymer_dim": self.polymer_dim,
                "outputs": self.outputs, "fusion": self.fusion, "shared": self.shared,
                "representation_dim": 128}


def prepare_tasks(arg, frames, bcp_map, name_map, encodings):
    tasks = {}
    for name in NAMES:
        df, y, groups, target_type, classes, group_policy, warnings = c2.dataset_frame(name, frames[name], arg)
        split = c2.c1.split_groups(groups, arg.seed, y=y if target_type == "classification" else None,
                                   classes=list(range(len(classes))) if target_type == "classification" else None)
        if target_type == "classification" and set(np.unique(y[split["train"]])) != set(range(len(classes))):
            raise RuntimeError("BCP group split lacks training examples for one or more classes")
        proc, proc_state = c2.prepare_condition_features(name, df, train_idx=split["train"])
        raw, valid = c2.embed_rows(name, df, bcp_map, name_map, encodings, True)
        poly, scale_state = c2.normalize_extra_feature(raw, split["train"])
        poly = np.column_stack([poly, valid]).astype(np.float32)
        y = np.asarray(y)
        if target_type == "classification":
            y_center, y_scale = 0., 1.
            n_output = len(classes)
        else:
            y_center = float(np.mean(y[split["train"]]))
            y_scale = float(max(np.std(y[split["train"]]), 1e-6))
            n_output = 1
        tasks[name] = {"df": df, "y": y, "groups": groups, "split": split,
                       "type": target_type, "classes": classes, "outputs": n_output,
                       "process": torch.as_tensor(proc, dtype=torch.float32),
                       "polymer": torch.as_tensor(poly, dtype=torch.float32),
                       "target": torch.as_tensor(y, dtype=torch.long if target_type == "classification" else torch.float32),
                       "y_center": y_center, "y_scale": y_scale,
                       "process_state": proc_state, "embedding_state": scale_state,
                       "coverage": {"A": float(valid[:, 0].mean()), "B": float(valid[:, 1].mean())},
                       "group_policy": group_policy, "group_warnings": warnings}
        print(f"[TASK] {name} rows={len(df)} groups={len(np.unique(groups))} "
              f"process_dim={proc.shape[1]} polymer_dim={poly.shape[1]} ", flush=True)
    return tasks


def model_for(tasks, mode, name=None):
    active = NAMES if mode == "D2_SHARED_FUSION" else (name,)
    process_dims = {k: tasks[k]["process"].shape[1] for k in active}
    output_dims = {k: tasks[k]["outputs"] for k in active}
    return MesoscaleModel(process_dims, tasks[active[0]]["polymer"].shape[1], output_dims,
                          fusion=(mode != "D0_PROCESS"), shared=(mode == "D2_SHARED_FUSION"))


def task_loss(raw, labels, item, weight=None):
    if item["type"] == "classification":
        return nn.functional.cross_entropy(raw, labels.long(), weight=weight)
    standardized = (labels.float() - item["y_center"]) / item["y_scale"]
    return nn.functional.smooth_l1_loss(raw[:, 0], standardized)


def class_weight(item, device):
    if item["type"] != "classification":
        return None
    ids = item["target"][item["split"]["train"]].numpy()
    freq = np.bincount(ids, minlength=item["outputs"])
    inv = 1 / np.sqrt(np.maximum(freq, 1))
    return torch.tensor(inv / inv.mean(), dtype=torch.float32, device=device)


def batch_loss(model, name, item, indexes, device, weight):
    p = item["process"][indexes].to(device)
    z = item["polymer"][indexes].to(device) if model.fusion else None
    target = item["target"][indexes].to(device)
    return task_loss(model(name, p, z), target, item, weight)


@torch.no_grad()
def validate_loss(model, names, tasks, device, weights):
    model.eval()
    losses = []
    for name in names:
        item = tasks[name]
        ids = item["split"]["val"]
        parts = []
        for block in np.array_split(ids, max(1, (len(ids)+255)//256)):
            parts.append((len(block), batch_loss(model, name, item, block, device, weights[name]).item()))
        losses.append(sum(n*x for n,x in parts)/max(1,sum(n for n,_ in parts)))
    # Every dataset has equal weight in shared-model early stopping.
    return float(np.mean(losses)), {name: float(v) for name,v in zip(names,losses)}


def train_model(mode, tasks, arg, device, only_name=None):
    names = list(NAMES if mode == "D2_SHARED_FUSION" else (only_name,))
    seed_everything(arg.seed + {"D0_PROCESS": 100, "D1_LOCAL_FUSION": 200, "D2_SHARED_FUSION": 300}[mode])
    model = model_for(tasks, mode, only_name).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=.02)
    weights = {name: class_weight(tasks[name], device) for name in names}
    best_loss = float("inf")
    best_state, best_epoch, stale, curve = None, 0, 0, []
    epochs = 2 if arg.quick else arg.epochs
    for epoch in range(1, epochs+1):
        model.train()
        permutations = {name: np.random.permutation(tasks[name]["split"]["train"]) for name in names}
        # Balanced multi-task gradient updates: each task contributes one batch
        # per step; oversample short tasks by cycling with deterministic seed.
        n_steps = max((len(v)+arg.batch_size-1)//arg.batch_size for v in permutations.values())
        losses = []
        for step in range(n_steps):
            optim.zero_grad()
            batch_losses = []
            for name in names:
                ids = permutations[name]
                ix = ids[(np.arange(arg.batch_size) + step*arg.batch_size) % len(ids)]
                batch_losses.append(batch_loss(model, name, tasks[name], ix, device, weights[name]))
            loss = torch.stack(batch_losses).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss in {mode} epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            losses.append(float(loss.item()))
        val_mean, val_by_task = validate_loss(model, names, tasks, device, weights)
        curve.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                      "val_loss": val_mean, "val_loss_by_task": val_by_task})
        if val_mean < best_loss - 1e-6:
            best_loss, stale, best_epoch = val_mean, 0, epoch
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= arg.patience:
                break
        if epoch == 1 or epoch % 10 == 0:
            print(f"[{mode}/{only_name or 'shared'}] epoch={epoch} train={np.mean(losses):.4f} "
                  f"val={val_mean:.4f} best={best_loss:.4f}", flush=True)
    model.load_state_dict(best_state, strict=True)
    return model, curve, best_epoch


@torch.no_grad()
def predict_and_embed(model, name, item, ids, device, intervene=False):
    model.eval()
    predictions, embeddings = [], []
    for block in np.array_split(ids, max(1, (len(ids)+255)//256)):
        proc = item["process"][block].to(device)
        polymer = item["polymer"][block].to(device) if model.fusion else None
        if intervene and polymer is not None:
            # Replace learned structural features by their normalized train
            # mean; retain availability indicators rather than hiding missingness.
            polymer = polymer.clone()
            polymer[:, :-2] = 0.
        z = model.encode(name, proc, polymer)
        raw = model.heads[name](z)
        pred = raw.argmax(1) if item["type"] == "classification" else raw[:,0]*item["y_scale"]+item["y_center"]
        predictions.append(pred.cpu().numpy())
        embeddings.append(z.cpu().numpy())
    return np.concatenate(predictions), np.concatenate(embeddings)


def evaluate_model(model, tasks, device, names):
    results = {}
    for name in names:
        item = tasks[name]
        scored = {}
        for part, ids in item["split"].items():
            pred, embed = predict_and_embed(model, name, item, ids, device)
            metrics = c2.metrics(item["y"][ids], pred, item["type"],
                                 item["outputs"] if item["type"] == "classification" else None)
            scored[part] = metrics
            if part == "test":
                baseline = pred
                embedding_sample = embed[: min(8, len(embed))]
        if model.fusion:
            pred_zero, _ = predict_and_embed(model, name, item, item["split"]["test"], device, intervene=True)
            perturbed = c2.metrics(item["y"][item["split"]["test"]], pred_zero, item["type"],
                                   item["outputs"] if item["type"] == "classification" else None)
            metric = "macro_f1" if item["type"] == "classification" else "r2"
            drop = float(scored["test"][metric] - perturbed[metric])
        else:
            perturbed, drop = None, None
        class_metrics = None
        if item["type"] == "classification":
            class_metrics = {c: float(f1_score(item["y"][item["split"]["test"]], baseline,
                                                 labels=[i], average="macro", zero_division=0))
                             for i,c in enumerate(item["classes"])}
        results[name] = {"scores": scored, "train_mean_embedding_intervention": perturbed,
                         "embedding_intervention_drop": drop,
                         "test_per_class_f1": class_metrics,
                         "embedding_shape": [len(item["split"]["test"]), 128],
                         "embedding_sample_norms": np.linalg.norm(embedding_sample, axis=1).tolist()}
    return results


def save_model(path, model, tasks, names, mode, arg, checkpoint_sha):
    """Save executable Stage2 encoder and schema, not just its prediction head."""
    blob = {"stage": "2D.1", "model_mode": mode, "model_config": model.config(),
            "model_state": {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
            "stage1_checkpoint_path": str(arg.stage1_checkpoint),
            "stage1_checkpoint_sha256": checkpoint_sha,
            "encoder_output_dim": 128,
            "preprocessing": {n: {"process": tasks[n]["process_state"],
                                  "polymer_embedding": tasks[n]["embedding_state"],
                                  "regression_target_center": tasks[n]["y_center"],
                                  "regression_target_scale": tasks[n]["y_scale"],
                                  "classes": tasks[n]["classes"]} for n in names},
            "prediction_head_separable": True,
            "inference_note": "Reload MesoscaleModel(**model_config), call encode(task, process_tensor, polymer_tensor) to get 128-D. Replicate recorded training-only scaling and Stage1 tokenization."}
    torch.save(blob, path)
    check = torch.load(path, map_location="cpu", weights_only=True)
    restored = MesoscaleModel(**{k:check["model_config"][k] for k in
                                 ("process_dims", "polymer_dim", "outputs", "fusion", "shared")}).eval()
    restored.load_state_dict(check["model_state"], strict=True)
    # Verify actual embedding equality after checkpoint reload.
    model_cpu = model.cpu().eval()
    name = names[0]
    ix = tasks[name]["split"]["val"][: min(4, len(tasks[name]["split"]["val"]))]
    with torch.no_grad():
        proc = tasks[name]["process"][ix]
        poly = tasks[name]["polymer"][ix] if model.fusion else None
        left = model_cpu.encode(name, proc, poly)
        right = restored.encode(name, proc, poly)
        max_diff = float(torch.max(torch.abs(left-right)))
    if max_diff > 1e-6:
        raise RuntimeError(f"Reloaded encoder mismatch: {max_diff}")
    model.to(arg._device)
    return max_diff


def plot_report(results, histories, filename):
    fig, axes = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    fig.suptitle("Stage 2D.1 | Process-conditioned 128D mesoscale encoder", fontsize=19)
    colors = ["#8f9fb9", "#e0a25a", "#3e9f97"]
    for row, name in enumerate(NAMES):
        score_name = "macro_f1" if name == "BCPs" else "r2"
        axis = axes[row, 0]
        scores = [results[mode][name]["scores"]["test"][score_name] for mode in MODES]
        axis.bar(range(3), scores, color=colors)
        axis.set_xticks(range(3), ["D0", "D1", "D2"])
        axis.axhline(0, lw=.8, color="#555")
        axis.set_title(f"{'ADG'[row]} | {name}: test {score_name}")
        if name == "BCPs": axis.set_ylim(0, 1)
        axis = axes[row,1]
        for mode, color in zip(MODES, colors):
            hist = histories[mode][name if mode != "D2_SHARED_FUSION" else "shared"]
            axis.plot([h["epoch"] for h in hist], [h["val_loss"] for h in hist],
                      label=mode[:2], lw=1.8, color=color)
        axis.set_title(f"{'BEH'[row]} | Validation objective (lower better)")
        axis.set_xlabel("Epoch")
        axis.legend(fontsize=8)
        axis = axes[row,2]
        drops = [results[mode][name]["embedding_intervention_drop"] for mode in MODES[1:]]
        axis.bar([0,1], drops, color=colors[1:])
        axis.set_xticks([0,1], ["D1", "D2"])
        axis.axhline(0, color="#555", lw=.8)
        axis.set_title(f"{'CFI'[row]} | Train-mean embedding replacement Δ {score_name}")
        axis.set_ylabel("Original - intervention")
    for ax in axes.ravel(): ax.grid(axis="y", alpha=.16)
    fig.savefig(filename, dpi=165, bbox_inches="tight")
    plt.close(fig)


def main():
    arg = cli()
    if not arg.allow_provisional_psmiles:
        raise SystemExit("BigSMILES and named polymer PSMILES candidates require --allow-provisional-psmiles")
    if arg.batch_size < 1: raise ValueError("batch-size must be >=1")
    seed_everything(arg.seed)
    torch.set_num_threads(max(1,arg.threads))
    device = torch.device("cuda" if arg.device=="auto" and torch.cuda.is_available() else
                          "cpu" if arg.device=="auto" else arg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    arg._device = device
    frames, paths = c2.prepare_data(arg)
    stage1, vocab, config = c2.stage1_model(arg.stage1_checkpoint, device)
    bcp_map, structure_meta, name_map, tokens, units, issues = c2.structure_catalog(frames,vocab,config)
    upstream = c2.encode_catalog(stage1, tokens, device)
    tasks = prepare_tasks(arg, frames, bcp_map, name_map, upstream)
    output = arg.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_sha = c2.file_sha(arg.stage1_checkpoint)
    results = {m:{} for m in MODES}
    histories = {m:{} for m in MODES}
    checkpoints = {}
    for mode in MODES:
        active = (None,) if mode == "D2_SHARED_FUSION" else NAMES
        for name in active:
            model, history, best_epoch = train_model(mode, tasks, arg, device, name)
            examined = NAMES if name is None else (name,)
            measured = evaluate_model(model, tasks, device, examined)
            results[mode].update(measured)
            histories[mode][name or "shared"] = history
            key = f"{mode}_{name or 'multitask'}"
            file = output / f"2_d_1_{key}_encoder.pt"
            difference = save_model(file,model,tasks,examined,mode,arg,checkpoint_sha)
            checkpoints[key] = {"filename":file.name,"best_epoch":best_epoch,
                                "reload_max_abs_diff":difference,
                                "has_stage2_encoder_weights":True}
            for data_name in examined:
                score = measured[data_name]["scores"]["test"]
                value = score["macro_f1"] if data_name=="BCPs" else score["r2"]
                print(f"[RESULT] {mode} {data_name} heldout={value:+.4f}",flush=True)
    # Build reusable manifest. Do not export training-sample embeddings as a
    # claimed generalization metric; encoder checkpoint is the artifact.
    metrics_by_task = {name: {mode:results[mode][name] for mode in MODES} for name in NAMES}
    output_json = output/"2_d_1_mesoscale_encoder.json"
    output_png = output/"2_d_1_mesoscale_encoder.png"
    doc = {"stage":"2D.1","created_utc":datetime.now(timezone.utc).isoformat(),
           "run":{"seed":arg.seed,"quick":arg.quick,"device":str(device),
                  "epochs_requested":2 if arg.quick else arg.epochs,"patience":arg.patience},
           "stage1":{"checkpoint":str(arg.stage1_checkpoint),"sha256":checkpoint_sha,
                     "configuration":config,"weights_frozen":True},
           "data_sources":{n:{"path":str(p),"sha256":c2.file_sha(p)} for n,p in paths.items()},
           "adapter":{"tokenizable_repeat_units":len(units),"tokenization_failures":issues,
                      "named_polymer_candidates":c2.PSMILES,
                      "provisional_chemistry_validation_pending":True},
           "tasks":{name:{"rows":len(tasks[name]["y"]),
                          "group_policy":tasks[name]["group_policy"],
                          "group_warnings":tasks[name]["group_warnings"],
                          "class_names":tasks[name]["classes"],
                          "n_groups":len(np.unique(tasks[name]["groups"])),
                          "group_disjoint_split":{k:{"rows":len(ix),"groups":len(set(tasks[name]["groups"][ix]))}
                                                  for k,ix in tasks[name]["split"].items()},
                          "structure_coverage":tasks[name]["coverage"],
                          "process_feature_schema":tasks[name]["process_state"],
                          "embedding_scaler":tasks[name]["embedding_state"],
                          "results":metrics_by_task[name]} for name in NAMES},
           "training_histories":histories,"checkpoints":checkpoints,
           "methods":{"D0_PROCESS":"Independent trainable 128-D process encoder; no polymer input",
                      "D1_LOCAL_FUSION":"Separate trainable 128-D polymer/process fusion encoder per dataset",
                      "D2_SHARED_FUSION":"One shared polymer projection and shared fusion encoder with task-specific process adapters/heads; equal per-task gradient weight",
                      "validation_checkpoint":"Minimize validation loss (equal average across tasks for D2)",
                      "downstream_heads":"Dataset-specific classification or standardized regression",
                      "embedding_interface":"MesoscaleModel.encode(dataset_name, process_features, polymer_features) -> [batch,128]"},
           "limitations":["This is an initial trainable encoder candidate, not yet a validated universal mesoscale descriptor.",
                          "Cross-dataset processing variables are not identical; D2 uses task-specific adapters.",
                          "The upstream Stage1 encoder is frozen; polymer projection and Stage2 fusion weights are trainable.",
                          "The same polymer repeat-unit candidates are provisional and do not preserve full BigSMILES semantics.",
                          "A single group split cannot establish transfer robustness; repeat over several seeds and evaluate unseen chemistry.",
                          "SelfAssembly chemistry diversity is low; SpinDB experiment/source shifts remain large.",
                          "Checkpoints store Stage2 trainable encoder weights and preprocess schema; raw polymer inputs still require Stage1 checkpoint and adapters."],
           "outputs":{"json":output_json.name,"png":output_png.name,"checkpoint_files":[v["filename"] for v in checkpoints.values()]}}
    plot_report(results,histories,output_png)
    output_json.write_text(json.dumps(c2.jsonable(doc),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(f"[DONE] {output_json}\n[DONE] {output_png}",flush=True)


if __name__=="__main__":
    main()
