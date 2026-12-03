#!/usr/bin/env python3
"""Morgan RF baseline on the exact EA fine-tuning folds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

RDLogger.DisableLog("rdApp.error")

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()
df = pd.read_csv(args.data).dropna(subset=["SMILES", "EA (eV)"]).copy()
mols = [Chem.MolFromSmiles(s) for s in df.SMILES]
df = df[[mol is not None for mol in mols]].reset_index(drop=True)
mols = [mol for mol in mols if mol is not None]
groups = np.array([Chem.MolToSmiles(mol) for mol in mols])
y = df["EA (eV)"].to_numpy(dtype=np.float32)
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
x = np.stack([generator.GetFingerprintAsNumPy(mol) for mol in mols])
rows = []
for fold, (train_val, test) in enumerate(GroupKFold(5).split(x, y, groups)):
    a, _ = next(GroupShuffleSplit(n_splits=1, test_size=.125, random_state=42 + fold).split(
        x[train_val], y[train_val], groups[train_val]))
    train = train_val[a]
    model = RandomForestRegressor(n_estimators=120, min_samples_leaf=2, max_features=.7,
                                  max_depth=24, n_jobs=8, random_state=42)
    model.fit(x[train], y[train])
    pred = model.predict(x[test])
    rows.append({"fold": fold, "n_train": len(train), "n_test": len(test),
                 "r2": float(r2_score(y[test], pred)),
                 "rmse": float(np.sqrt(mean_squared_error(y[test], pred)))})
    print(rows[-1], flush=True)
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps({"protocol": "Same outer and inner folds as 1_3_ea_finetune.py",
                                "results": rows,
                                "mean_r2": float(np.mean([row["r2"] for row in rows])),
                                "mean_rmse": float(np.mean([row["rmse"] for row in rows]))}, indent=2))
