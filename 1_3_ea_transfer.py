#!/usr/bin/env python3
"""Evaluate frozen PolyBench26 embeddings on the unseen EA target."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("PolymerBenchmark2026/Datasets/task4_architecture_transfer/legacy_train.csv"))
    p.add_argument("--out", type=Path, default=Path("stage1_3_generalization_outputs/ea_transfer.json"))
    args = p.parse_args()

    spec = importlib.util.spec_from_file_location("transformer", Path(__file__).with_name("1_2_transformer.py"))
    transformer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transformer)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    df = pd.read_csv(args.data).dropna(subset=["SMILES", "EA (eV)"]).copy()
    mols = [Chem.MolFromSmiles(s) for s in df.SMILES]
    invalid = sum(mol is None for mol in mols)
    df = df[[mol is not None for mol in mols]].reset_index(drop=True)
    mols = [mol for mol in mols if mol is not None]
    groups = np.array([Chem.MolToSmiles(mol) for mol in mols])
    y = df["EA (eV)"].to_numpy(dtype=float)
    vocab = saved["vocab"]
    tokens = [["[CLS]", "[ARCH_UNKNOWN]", "[M1]", "[RATIO_UNKNOWN]", *transformer.smiles_tokens(s), "[SEP]"] for s in df.SMILES]
    max_len = min(max(map(len, tokens)), saved["model_config"]["max_len"])
    ids, _, truncated = transformer.make_ids(tokens, vocab, max_len)
    if truncated:
        raise ValueError(f"EA inputs truncated: {truncated}")
    model = transformer.PolymerTransformer(**saved["model_config"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    cls_batches, mean_batches = [], []
    with torch.no_grad():
        for i in range(0, len(ids), 128):
            batch = torch.from_numpy(ids[i:i + 128])
            keep = batch.ne(0)
            pos = torch.arange(batch.shape[1]).unsqueeze(0)
            h = model.norm(model.encoder(model.embedding(batch) + model.position(pos),
                                         src_key_padding_mask=~keep))
            cls_batches.append(h[:, 0].numpy())
            mean_batches.append(((h * keep.unsqueeze(-1)).sum(1) / keep.sum(1).unsqueeze(-1)).numpy())
    features = np.concatenate(cls_batches)
    mean_features = np.concatenate(mean_batches)
    torch.manual_seed(0)
    random_model = transformer.PolymerTransformer(**saved["model_config"])
    random_model.eval()
    with torch.no_grad():
        random_features = np.concatenate([random_model.encode(torch.from_numpy(ids[i:i + 128])).numpy()
                                          for i in range(0, len(ids), 128)])
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    morgan = np.stack([generator.GetFingerprintAsNumPy(mol) for mol in mols]).astype(np.float32)

    results = []
    for fold, (train, test) in enumerate(GroupKFold(n_splits=5).split(features, y, groups)):
        models = {
            "frozen_transformer": GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                {"ridge__alpha": [0.1, 1, 10, 100]}, cv=GroupKFold(3), scoring="r2"),
            "mean_pooled_transformer": GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                {"ridge__alpha": [0.1, 1, 10, 100]}, cv=GroupKFold(3), scoring="r2"),
            "random_encoder": GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                {"ridge__alpha": [0.1, 1, 10, 100]}, cv=GroupKFold(3), scoring="r2"),
            "morgan_rf": RandomForestRegressor(n_estimators=120, min_samples_leaf=2,
                max_features=.7, max_depth=24, n_jobs=8, random_state=42),
            "mean": DummyRegressor(),
        }
        for name, estimator in models.items():
            x = features if name == "frozen_transformer" else mean_features if name == "mean_pooled_transformer" else random_features if name == "random_encoder" else morgan
            if name in ("frozen_transformer", "mean_pooled_transformer", "random_encoder"):
                estimator.fit(x[train], y[train], groups=groups[train])
            else:
                estimator.fit(x[train], y[train])
            pred = estimator.predict(x[test])
            result = {"fold": fold, "model": name, "n_test": len(test),
                      "r2": float(r2_score(y[test], pred)),
                      "rmse": float(np.sqrt(mean_squared_error(y[test], pred))),
                      "mae": float(mean_absolute_error(y[test], pred))}
            results.append(result)
            print(result, flush=True)

    summary = {name: {metric: float(np.mean([r[metric] for r in results if r["model"] == name]))
                      for metric in ("r2", "rmse", "mae")}
               for name in ("frozen_transformer", "mean_pooled_transformer", "random_encoder", "morgan_rf", "mean")}
    report = {"task": "EA transfer with frozen encoder", "n_rows": len(df),
              "invalid_smiles_excluded": invalid,
              "n_unique_canonical_smiles": len(set(groups)), "folds": 5,
              "split": "GroupKFold by canonical SMILES; inner GroupKFold tunes Ridge alpha",
              "ea_in_pretraining_targets": "EA" in saved["targets"],
              "max_input_tokens": max(map(len, tokens)), "truncated": truncated,
              "unknown_token_rate": float(np.mean([t not in vocab for ts in tokens for t in ts])),
              "results": results, "summary": summary}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SUMMARY", summary, flush=True)


if __name__ == "__main__":
    main()
