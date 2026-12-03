#!/usr/bin/env python3
"""Compare EA fine-tuning from PolyBench26 weights with training from scratch."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

RDLogger.DisableLog("rdApp.error")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    torch.set_num_threads(8)
    spec = importlib.util.spec_from_file_location("transformer", Path(__file__).with_name("1_2_transformer.py"))
    transformer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transformer)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    df = pd.read_csv(args.data).dropna(subset=["SMILES", "EA (eV)"]).copy()
    mols = [Chem.MolFromSmiles(s) for s in df.SMILES]
    df = df[[mol is not None for mol in mols]].reset_index(drop=True)
    mols = [mol for mol in mols if mol is not None]
    groups = np.array([Chem.MolToSmiles(mol) for mol in mols])
    y = df["EA (eV)"].to_numpy(dtype=np.float32)
    tokens = [["[CLS]", "[ARCH_UNKNOWN]", "[M1]", "[RATIO_UNKNOWN]",
               *transformer.smiles_tokens(s), "[SEP]"] for s in df.SMILES]
    ids, _, truncated = transformer.make_ids(tokens, saved["vocab"], max(map(len, tokens)))
    assert not truncated
    outer = list(GroupKFold(5).split(ids, y, groups))
    train_val, test = outer[args.fold]
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.125, random_state=42 + args.fold).split(
        ids[train_val], y[train_val], groups[train_val]))
    train, val = train_val[a], train_val[b]
    mean, scale = float(y[train].mean()), float(y[train].std())
    if scale <= 0:
        raise ValueError("EA training labels have zero variance")
    targets = (y - mean) / scale
    config = {**saved["model_config"], "n_targets": 1}
    pretrained = {k: v for k, v in saved["state_dict"].items() if not k.startswith("head.")}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This fine-tuning experiment requires an allocated GPU")
    results = []
    for mode in ("pretrained", "scratch"):
        torch.manual_seed(42 + args.fold)
        torch.cuda.manual_seed_all(42 + args.fold)
        model = transformer.PolymerTransformer(**config).to(device)
        if mode == "pretrained":
            missing, unexpected = model.load_state_dict(pretrained, strict=False)
            assert set(missing) == {"head.weight", "head.bias"} and not unexpected
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.02)
        scaler = torch.amp.GradScaler("cuda")
        loaders = {}
        for name, rows in (("train", train), ("val", val), ("test", test)):
            dataset = TensorDataset(torch.from_numpy(ids[rows]), torch.from_numpy(targets[rows]))
            loaders[name] = DataLoader(dataset, batch_size=64, shuffle=name == "train")
        best, bad, best_epoch, best_state = float("inf"), 0, 0, None
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch_ids, batch_y in loaders["train"]:
                batch_ids, batch_y = batch_ids.to(device), batch_y.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    loss = (model(batch_ids).squeeze(-1).float() - batch_y).square().mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite EA loss: {mode} epoch {epoch}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            model.eval()
            preds = []
            with torch.no_grad():
                for batch_ids, _ in loaders["val"]:
                    preds.append(model(batch_ids.to(device)).squeeze(-1).cpu().numpy())
            val_pred = np.concatenate(preds) * scale + mean
            val_rmse = float(np.sqrt(mean_squared_error(y[val], val_pred)))
            history.append({"epoch": epoch, "val_rmse": val_rmse})
            if val_rmse < best - .001:
                best, bad, best_epoch = val_rmse, 0, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if bad >= 6:
                break
        model.load_state_dict(best_state)
        model.eval()
        preds = []
        with torch.no_grad():
            for batch_ids, _ in loaders["test"]:
                preds.append(model(batch_ids.to(device)).squeeze(-1).cpu().numpy())
        test_pred = np.concatenate(preds) * scale + mean
        result = {"fold": args.fold, "mode": mode, "n_train": len(train), "n_val": len(val),
                  "n_test": len(test), "best_epoch": best_epoch, "val_rmse": best,
                  "test_r2": float(r2_score(y[test], test_pred)),
                  "test_rmse": float(np.sqrt(mean_squared_error(y[test], test_pred))),
                  "test_mae": float(mean_absolute_error(y[test], test_pred)),
                  "history": history}
        results.append(result)
        print(result, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"target": "EA (eV)", "split": "outer GroupKFold(5), inner GroupShuffleSplit",
                                    "input_max_len": ids.shape[1], "checkpoint_targets": saved["targets"],
                                    "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
