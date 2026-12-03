#!/usr/bin/env python3
"""Audit the diblock workbook and Stage 1 tokenizer before Stage 2A training."""
import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bcp_bigsmiles_adapter import parse_diblock


def load_stage1(root):
    source = root / "source_stage1" / "1_2_transformer.py"
    spec = importlib.util.spec_from_file_location("stage1_transformer", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checkpoint = torch.load(root / "source_stage1" / "1_2_best.pt", map_location="cpu", weights_only=True)
    model = module.PolymerTransformer(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return module, checkpoint, model


def block_tokens(block, stage1):
    tokens = ["[CLS]", "[ARCH_UNKNOWN]"]
    for i, unit in enumerate(block["units"], 1):
        tokens.extend([f"[M{i}]", "[RATIO_UNKNOWN]", *stage1.smiles_tokens(unit["smiles"]), "[SEP]"])
    return tokens


def audit_workbook(root):
    source = root / "data" / "BCPs.xlsx"
    csv = root / "data" / "diblock.csv"
    manifest_path = root / "data" / "source_manifest.json"
    if csv.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        if digest(source) != manifest["workbook_sha256"] or digest(csv) != manifest["diblock_csv_sha256"]:
            raise ValueError("Workbook or prepared CSV differs from the source manifest")
        df = pd.read_csv(csv, low_memory=False)
        other_sheet_rows = manifest["other_sheet_rows"]
    else:
        df = pd.read_excel(source, sheet_name="diblock", header=1)
        other_sheet_rows = {name: len(pd.read_excel(source, sheet_name=name, header=1))
                            for name in ("triblock", "tetrablock", "hexablock", "undecablock")}
    df["phase"] = df.phase1.astype(str).str.strip().str.lower()
    cache, failures = {}, []
    for value in df.BigSMILES.unique():
        try:
            cache[value] = parse_diblock(value)
        except ValueError as exc:
            cache[value] = None
            failures.append({"BigSMILES": value, "reason": str(exc),
                             "rows": int(df.BigSMILES.eq(value).sum())})
    df["parsed"] = df.BigSMILES.map(cache)
    df["chemistry_group"] = df.parsed.map(lambda x: x["chemistry_group"] if x else None)
    stage1, checkpoint, model = load_stage1(root)
    vocab = checkpoint["vocab"]
    all_tokens, lengths = [], []
    for parsed in cache.values():
        if parsed is None:
            continue
        for block in parsed["blocks"]:
            tokens = block_tokens(block, stage1)
            all_tokens.extend(tokens)
            lengths.append(len(tokens))
    unknown = Counter(token for token in all_tokens if token not in vocab)
    sample = next(x for x in cache.values() if x is not None)
    tokenized = [block_tokens(block, stage1) for block in sample["blocks"]]
    ids, _, _ = stage1.make_ids(tokenized, vocab, checkpoint["model_config"]["max_len"])
    with torch.no_grad():
        shape = list(model.encode(torch.from_numpy(ids)).shape)
    key = ["BigSMILES", "f1", "Mn", "T"]
    grouped = df.groupby(key, dropna=False)
    duplicate_keys = int((grouped.size() > 1).sum())
    conflicting_keys = int((grouped.phase.nunique() > 1).sum())
    df["conflicting_key"] = grouped.phase.transform("nunique").gt(1)
    profile = {}
    for col in df.columns[:151]:
        series = df[col]
        numeric = pd.to_numeric(series, errors="coerce")
        profile[col] = {"dtype": str(series.dtype), "non_null": int(series.notna().sum()),
                        "unique": int(series.nunique(dropna=True)),
                        "numeric_valid": int(numeric.notna().sum()),
                        "min": float(numeric.min()) if numeric.notna().any() else None,
                        "max": float(numeric.max()) if numeric.notna().any() else None}
    audit = {
        "workbook_rows": len(df), "workbook_columns": 151,
        "other_sheet_rows": other_sheet_rows,
        "column_profile": profile,
        "phase_counts": df.phase.value_counts().to_dict(),
        "phase_group_counts": df.groupby("phase").chemistry_group.nunique().to_dict(),
        "phase2_non_null": int(df.phase2.notna().sum()),
        "phase2_counts": df.phase2.dropna().astype(str).str.strip().str.lower().value_counts().to_dict(),
        "phase_method_counts": df.phase_method.fillna("missing").astype(str).str.strip().value_counts().to_dict(),
        "phase_method_by_phase": pd.crosstab(df.phase, df.phase_method.fillna("missing")).to_dict(),
        "unique_bigsmiles": int(df.BigSMILES.nunique()),
        "unique_chemical_groups": int(df.chemistry_group.nunique()),
        "parsed_rows": int(df.parsed.notna().sum()), "parse_failures": failures,
        "duplicate_keys": duplicate_keys, "conflicting_keys": conflicting_keys,
        "conflicting_rows": int(df.conflicting_key.sum()),
        "t_meas_matches_t": int(((df["T"] == df["T_meas"]) & df.T_meas.notna()).sum()),
        "t_meas_non_null": int(df.T_meas.notna().sum()),
        "temperature_interpretation": "T equals every non-missing T_meas; use T as measurement condition. Header does not state units.",
        "fraction_sum_max_error": float((df.f1 + df.f2 - 1).abs().max()),
        "stage1_checkpoint_best_epoch": int(checkpoint["best_epoch"]),
        "stage1_encoder_shape_check": shape,
        "adapter": {"version": 1, "projection": "connector-stripped repeat units; raw syntax and connector tokens retained separately",
                    "old_vocab_size": len(vocab), "new_tokens": dict(unknown),
                    "unknown_token_rate": len([t for t in all_tokens if t not in vocab]) / len(all_tokens),
                    "max_block_tokens": max(lengths),
                    "truncated_unique_blocks": sum(n > checkpoint["model_config"]["max_len"] for n in lengths),
                    "block_token_length_percentiles": np.percentile(lengths, [0, 50, 90, 95, 99, 100]).tolist()},
    }
    return df, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    _, report = audit_workbook(args.root)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("workbook_rows", "phase_counts", "unique_chemical_groups",
                                                  "parsed_rows", "parse_failures", "conflicting_rows", "adapter")},
                     ensure_ascii=False))
