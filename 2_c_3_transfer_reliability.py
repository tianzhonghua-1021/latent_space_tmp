#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 2C.3 | Transfer reliability and representation contribution audit.

Requires sibling scripts 2_c_2_frozen_transfer.py, 2_b_adapter_validation.py,
1_3_transformer_pretraining.py, 2_c_1_independent_baselines.py.

Runs four matched baselines across held-out-group splits and seeds. For the
pretrained model, test-set-only representation interventions compare original
predictions with train-mean embedding replacement, row permutation, and
whole-group donor embedding replacement. Interventions DO NOT retrain or
select checkpoints. Test labels are NEVER used for tuning/selection.

Output: exactly one JSON and one 3x3 PNG in the chosen output directory.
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
from sklearn.metrics import f1_score


HERE = Path(__file__).resolve().parent


def load_previous():
    path = HERE / "2_c_2_frozen_transfer.py"
    if not path.exists():
        raise FileNotFoundError(f"Place 2_c_2_frozen_transfer.py alongside this script: {path}")
    spec = importlib.util.spec_from_file_location("stage2c2_reliability", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c2 = load_previous()
MODEL_NAMES = ["M0_PROCESS_ONLY", "M1_NAME_OR_METADATA", "M2_RANDOM_ENCODER", "M3_FROZEN_PRETRAINED"]
TASK_NAMES = ["BCPs", "SelfAssembly", "SpinDB"]


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=HERE.parent)
    p.add_argument("--bcp", type=Path)
    p.add_argument("--self-assembly", type=Path)
    p.add_argument("--spindb", type=Path)
    p.add_argument("--stage1-checkpoint", required=True, type=Path)
    p.add_argument("--allow-provisional-psmiles", action="store_true")
    p.add_argument("--bcp-sheet", default="diblock")
    p.add_argument("--bcp-header", type=int, default=1)
    p.add_argument("--output", type=Path, default=HERE / "stage2c_3_outputs")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--min-class", type=int, default=50)
    p.add_argument("--quick", action="store_true", help="2 seeds, 2 epochs, sanity checking only")
    return p.parse_args()


def make_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_head(saved, features, device, task):
    model = c2.FusionHead(int(saved["input_dim"]), int(saved["n_outputs"])).to(device)
    model.load_state_dict(saved["head_state"], strict=True)
    model.eval()
    with torch.no_grad():
        values = model(torch.from_numpy(np.asarray(features, dtype=np.float32)).to(device)).cpu().numpy()
    return values.argmax(axis=1) if task == "classification" else values[:, 0] * saved["target_scale"] + saved["target_center"]


def score_metric(performance, task):
    return float(performance["macro_f1"] if task == "classification" else performance["r2"])


def make_interventions(features, heldout, groups, seed, embedding_start, embedding_end):
    """Preserve process features and missingness flags; intervene on embeddings.

    Whole-group donors draw from a different TEST group only; train data never
    enters the intervention. The fitted model is fixed throughout.
    """
    rng = np.random.default_rng(seed + 91317)
    baseline = np.asarray(features[heldout], dtype=np.float32)
    span = slice(embedding_start, embedding_end)
    result = {"original": baseline.copy()}
    mean_replacement = baseline.copy()
    mean_replacement[:, span] = 0.0  # standardized TRAIN-mean embedding, not raw zero vector
    result["train_mean"] = mean_replacement

    shuffled = baseline.copy()
    if len(heldout) > 1:
        perm = rng.permutation(len(heldout))
        if np.array_equal(perm, np.arange(len(heldout))):
            perm = np.roll(perm, 1)
        shuffled[:, span] = baseline[perm, span]
    result["row_shuffle"] = shuffled

    held_groups = np.asarray(groups, dtype=str)[heldout]
    unique = np.unique(held_groups)
    group_swap = baseline.copy()
    if len(unique) > 1:
        donors = np.roll(rng.permutation(unique), 1)
        for i, source_group in enumerate(rng.permutation(unique)):
            # Choose a group guaranteed different from source_group.
            candidate = donors[i]
            if candidate == source_group:
                candidate = unique[(np.searchsorted(unique, source_group) + 1) % len(unique)]
            target_mask = held_groups == source_group
            donor_mask = held_groups == candidate
            group_swap[target_mask, span] = np.mean(baseline[donor_mask, span], axis=0)
    result["group_swap"] = group_swap
    return result


def per_class_f1(y_true, y_pred, classes):
    return {cls: float(f1_score(y_true, y_pred, labels=[i], average="macro", zero_division=0))
            for i, cls in enumerate(classes)}


def group_summary(groups, y, pred, heldout, task, top=12):
    """Diagnostic only, never used to select seeds or models."""
    g = np.asarray(groups, dtype=str)[heldout]
    summary = []
    for name, n in Counter(g).most_common(top):
        keep = g == name
        actual, estimate = y[heldout][keep], pred[keep]
        item = {"group": str(name), "n": int(n)}
        if task == "classification":
            item["accuracy"] = float(np.mean(actual == estimate))
        else:
            item["mae"] = float(np.mean(np.abs(actual - estimate)))
            item["mean_target"] = float(np.mean(actual))
        summary.append(item)
    return summary


def paired_summary(values):
    a = np.asarray(values, dtype=float)
    n = int(np.isfinite(a).sum())
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None, "positive_count": 0}
    good = a[np.isfinite(a)]
    return {"n": n, "mean": float(good.mean()),
            "std": float(good.std(ddof=1)) if n > 1 else None,
            "min": float(good.min()), "max": float(good.max()),
            "positive_count": int((good > 0).sum())}


def draw(report, png):
    fig, axes = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    fig.suptitle("Stage 2C.3 | Frozen transfer reliability and contribution", fontsize=20)
    for row, name in enumerate(TASK_NAMES):
        item = report[name]
        runs = item["runs"]
        seeds = [int(r["seed"]) for r in runs]
        metric = "macro-F1" if name == "BCPs" else "R²"
        axis = axes[row, 0]
        for model, short, color in ((MODEL_NAMES[0], "M0 process", "#7697bb"),
                                    (MODEL_NAMES[2], "M2 random", "#dba05a"),
                                    (MODEL_NAMES[3], "M3 pretrained", "#429e93")):
            axis.plot(seeds, [r["models"][model]["test_metric"] for r in runs],
                      marker="o", linewidth=1.8, label=short, color=color)
        axis.set_title(f"{'ADG'[row]} | {name}: held-out {metric}")
        axis.set_xlabel("Split / training seed")
        axis.legend(fontsize=8)

        axis = axes[row, 1]
        d2 = [r["deltas"]["pretrained_minus_random"] for r in runs]
        d0 = [r["deltas"]["pretrained_minus_process"] for r in runs]
        positions = np.arange(len(seeds))
        axis.bar(positions - .18, d2, width=.35, color="#429e93", label="M3 - M2")
        axis.bar(positions + .18, d0, width=.35, color="#8e77ab", label="M3 - M0")
        axis.axhline(0, color="#444", lw=1)
        axis.set_xticks(positions, [str(s) for s in seeds])
        axis.set_title(f"{'BEH'[row]} | Paired Δ {metric} (positive = better)")
        axis.set_xlabel("Seed")
        axis.legend(fontsize=8)

        axis = axes[row, 2]
        modes = ["train_mean", "row_shuffle", "group_swap"]
        changes = [item["summary"]["intervention_drops"][m]["mean"] for m in modes]
        axis.bar(np.arange(3), changes, color=["#bc87b3", "#78ac98", "#d9a165"])
        axis.set_xticks(np.arange(3), ["Mean", "Row shuffle", "Group swap"])
        axis.axhline(0, color="#444", lw=1)
        axis.set_title(f"{'CFI'[row]} | M3 intervention drop in {metric}")
        axis.set_ylabel("Original - intervened (positive = contribution)")
        for j, value in enumerate(changes):
            if value is not None: axis.text(j, value, f"{value:+.3f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=9)
    for ax in axes.ravel(): ax.grid(axis="y", alpha=.16)
    fig.savefig(png, dpi=165, bbox_inches="tight")
    plt.close(fig)


def main():
    arg = cli()
    if not arg.allow_provisional_psmiles:
        raise SystemExit("Candidate polymer name/BigSMILES conversions require explicit --allow-provisional-psmiles")
    arg.seeds = list(dict.fromkeys(arg.seeds[:2] if arg.quick else arg.seeds))
    if len(arg.seeds) < 2 and not arg.quick:
        raise SystemExit("Use at least two seeds (recommend >=5) to audit reliability")
    torch.set_num_threads(max(1, arg.threads))
    device = torch.device("cuda" if arg.device == "auto" and torch.cuda.is_available() else
                          "cpu" if arg.device == "auto" else arg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    frames, files = c2.prepare_data(arg)
    pretrained, vocab, config = c2.stage1_model(arg.stage1_checkpoint, device)
    bcp_map, structure_meta, name_map, tokens, names, failures = c2.structure_catalog(frames, vocab, config)
    # Random encoder is initialized ONCE and held constant across seeds.
    make_rng(123456)
    random_encoder = c2.s1.PolymerTransformer(**config).to(device).eval()
    pre_e = c2.encode_catalog(pretrained, tokens, device)
    rnd_e = c2.encode_catalog(random_encoder, tokens, device)
    print(f"[CATALOG] tokenizable={len(names)} tokenization_failures={len(failures)} seeds={arg.seeds}", flush=True)

    output = arg.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    for dataset in TASK_NAMES:
        df, y, groups, task, classes, policy, warnings = c2.dataset_frame(dataset, frames[dataset], arg)
        emb_pre, flags = c2.embed_rows(dataset, df, bcp_map, name_map, pre_e, True)
        emb_rnd, _ = c2.embed_rows(dataset, df, bcp_map, name_map, rnd_e, True)
        if dataset == "BCPs":
            material = np.asarray([structure_meta[str(s)]["metadata"] for s in df.BigSMILES], dtype=np.float32)
        print(f"[DATA] {dataset}: N={len(df)}, groups={len(np.unique(groups))}", flush=True)
        runs = []
        for seed in arg.seeds:
            make_rng(seed)
            arg.seed = seed
            split = c2.c1.split_groups(groups, seed, y=y if task == "classification" else None,
                                       classes=list(range(len(classes))) if task == "classification" else None)
            if task == "classification" and set(np.unique(y[split["train"]])) != set(range(len(classes))):
                raise RuntimeError(f"{dataset} seed={seed} has unobserved training classes; change seed policy")
            cond, cond_state = c2.prepare_condition_features(dataset, df, train_idx=split["train"])
            material_features, material_state = c2.prepare_condition_features(dataset, df, material=True,
                                                                              train_idx=split["train"])
            if dataset == "BCPs":
                scaled_mat, mat_state = c2.normalize_extra_feature(material, split["train"])
                material_features = np.column_stack([cond, scaled_mat]).astype(np.float32)
            ep, ep_state = c2.normalize_extra_feature(emb_pre, split["train"])
            er, er_state = c2.normalize_extra_feature(emb_rnd, split["train"])
            features = {MODEL_NAMES[0]: cond, MODEL_NAMES[1]: material_features,
                        MODEL_NAMES[2]: np.column_stack([cond, er, flags]).astype(np.float32),
                        MODEL_NAMES[3]: np.column_stack([cond, ep, flags]).astype(np.float32)}
            model_records, pretrained_saved = {}, None
            for model_name in MODEL_NAMES:
                scores, history, predictions, trained = c2.fit_model(features[model_name], y, split,
                                                                      task, arg, device,
                                                                      n_classes=len(classes) if task == "classification" else None)
                model_records[model_name] = {"test_metric": score_metric(scores["test"], task),
                                             "scores": scores, "selected_epoch": trained["best_epoch"],
                                             "history": history}
                if model_name == MODEL_NAMES[3]:
                    pretrained_saved = trained
                    final_predictions = predictions["test"]
                print(f"[{dataset} seed={seed}] {model_name} test={score_metric(scores['test'],task):+.4f}", flush=True)
            base = model_records[MODEL_NAMES[3]]["test_metric"]
            emb_start = cond.shape[1]
            emb_end = emb_start + ep.shape[1]
            variations = make_interventions(features[MODEL_NAMES[3]], split["test"], groups,
                                            seed, emb_start, emb_end)
            intervention = {}
            for mode, test_feature in variations.items():
                predicted = predict_head(pretrained_saved, test_feature, device, task)
                perf = c2.metrics(y[split["test"]], predicted, task,
                                  len(classes) if task == "classification" else None)
                intervention[mode] = {"test_metric": score_metric(perf, task),
                                      "metric_drop_from_original": float(base - score_metric(perf, task)),
                                      "metrics": perf}
            run = {"seed": seed,
                   "split": {p: {"n": len(ix), "groups": len(set(groups[ix])),
                                  "class_support": dict(Counter(df.phase1.iloc[ix])) if task == "classification" else None}
                             for p, ix in split.items()},
                   "models": model_records,
                   "deltas": {"pretrained_minus_random": base - model_records[MODEL_NAMES[2]]["test_metric"],
                              "pretrained_minus_process": base - model_records[MODEL_NAMES[0]]["test_metric"],
                              "pretrained_minus_metadata": base - model_records[MODEL_NAMES[1]]["test_metric"]},
                   "interventions": intervention,
                   "class_f1": per_class_f1(y[split["test"]], final_predictions, classes) if task == "classification" else None,
                   "largest_test_groups": group_summary(groups, y, final_predictions, split["test"], task),
                   "preprocessing": {"process": cond_state, "metadata": material_state,
                                     "pretrained_embedding_scaler": ep_state,
                                     "random_embedding_scaler": er_state}}
            runs.append(run)

        summary = {"models": {m: paired_summary([r["models"][m]["test_metric"] for r in runs]) for m in MODEL_NAMES},
                   "paired_deltas": {k: paired_summary([r["deltas"][k] for r in runs]) for k in runs[0]["deltas"]},
                   "intervention_drops": {mode: paired_summary([r["interventions"][mode]["metric_drop_from_original"]
                                                                 for r in runs]) for mode in ("train_mean", "row_shuffle", "group_swap")}}
        result[dataset] = {"task": task, "metric_higher_is_better": "macro_f1" if task == "classification" else "r2",
                           "used_rows": len(df), "n_chemistry_or_source_groups": len(np.unique(groups)),
                           "group_policy": policy, "group_warnings": warnings, "classes": classes,
                           "representation_coverage": {"block_A": float(flags[:, 0].mean()),
                                                       "block_B": float(flags[:, 1].mean()),
                                                       "requires_two_blocks": dataset != "SpinDB"},
                           "runs": runs, "summary": summary}

    json_path = output / "2_c_3_transfer_reliability.json"
    png_path = output / "2_c_3_transfer_reliability.png"
    document = {"stage": "2C.3", "date_utc": datetime.now(timezone.utc).isoformat(),
                "quick": arg.quick, "seeds": arg.seeds, "device": str(device),
                "checkpoint": {"path": str(arg.stage1_checkpoint), "sha256": c2.file_sha(arg.stage1_checkpoint)},
                "data": {key: {"path": str(path), "sha256": c2.file_sha(path)} for key, path in files.items()},
                "mapping": {"provisional_chemistry_approval": False, "candidate_repeat_units": names,
                            "tokenization_failures": failures, "named_polymer_candidates": c2.PSMILES},
                "method": {"group_heldout": True,
                           "model_selection": "validation only; test used for final scoring and perturbation diagnosis",
                           "seed_changes": "split and downstream head random seed; random upstream encoder kept fixed",
                           "intervention_timing": "post-fit at heldout test only; no retraining",
                           "train_mean": "replace normalized embedding with 0; missingness flags untouched",
                           "row_shuffle": "shuffle normalized embedding blocks between heldout test rows",
                           "group_swap": "replace each heldout test group's embeddings by donor test group mean",
                           "paired_delta": "M3 metric minus comparison metric on identical seed/split"},
                "tasks": result,
                "limitations": ["Five-seed evaluation provides descriptive reproducibility, not an independent hypothesis test.",
                                "M3 vs M2 compares pretraining representations with fixed random encoder, not random ensembles.",
                                "Test-set perturbations are diagnostic only and must never guide tuning on the same heldout test.",
                                "The approximate BigSMILES/PSMILES mapping omits full polymer connectivity and requires chemistry validation.",
                                "Different datasets use non-identical grouping units; scores must not be pooled across tasks.",
                                "Do not claim causal polymer-structure effects from permutation importance alone."],
                "outputs": {"json": json_path.name, "png": png_path.name}}
    draw(result, png_path)
    json_path.write_text(json.dumps(c2.jsonable(document), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[DONE] {json_path}\n[DONE] {png_path}", flush=True)


if __name__ == "__main__":
    main()
