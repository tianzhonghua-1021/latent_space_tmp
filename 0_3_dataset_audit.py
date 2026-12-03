#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 0.3: PolyBench2026 pretraining reliability and transfer-readiness audit.

Read-only analysis. Writes exactly ONE JSON and ONE multi-panel PNG.

Windows (run from D:\\TJU\\Automatic experiment\\meso_encoder\\polybench2026):
    python 0_3_dataset_audit.py
    python 0_3_dataset_audit.py --bcp "D:\\TJU\\Automatic experiment\\meso_encoder\\BCPs.xlsx"

HPC:
    python 0_3_dataset_audit.py --master /home/zhonghuatian/polybench2026/PolymerBenchmark2026/stage0_2_outputs/0_2_master.csv

Dependencies: numpy pandas matplotlib rdkit; optional openpyxl for --bcp.
Never edits Stage 0.2 files, Stage 1 checkpoints, or train/test membership.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.error")
except ImportError:
    Chem = DataStructs = rdFingerprintGenerator = None


PROPERTIES = ("Cp", "Cv", "Rg", "density", "refractive_index", "Tg_K")
COLORS = {"train": "#3682b7", "val": "#efa34b", "test": "#49a58a"}
SEED = 42
SMILES_REGEX = re.compile(r"\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Al|Ca|Fe|Zn|Cu|Sn|Ag|Au|@@?|%\d{2}|\d|\(|\)|\.|=|#|-|\+|\\|/|:|~|\*|\$|[A-Za-z]|[^\s]")
ARCH_TOKEN = {"homopolymer": "[ARCH_HOMO]", "alternating": "[ARCH_ALT]", "random": "[ARCH_RANDOM]", "block": "[ARCH_BLOCK]", "unspecified": "[ARCH_UNKNOWN]"}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master", type=Path, default=None, help="Path to 0_2_master.csv (auto-discovered otherwise)")
    p.add_argument("--bcp", type=Path, default=None, help="Optional BCPs.xlsx for domain comparison")
    p.add_argument("--output", type=Path, default=None, help="Default: <working directory>/stage0_3_outputs")
    p.add_argument("--max-fp-monomers", type=int, default=3000, help="Number of sampled unique monomers for diversity")
    p.add_argument("--max-neighbor-train", type=int, default=800, help="Chemistry-group fingerprints sampled from train")
    p.add_argument("--max-neighbor-holdout", type=int, default=200, help="Group fingerprints sampled per holdout")
    p.add_argument("--random-seed", type=int, default=SEED)
    return p.parse_args()


def resolve_master(user_path):
    if user_path is not None:
        if not user_path.exists():
            raise FileNotFoundError(user_path)
        return user_path.resolve()
    base = Path(__file__).resolve().parent
    candidates = [
        base / "PolymerBenchmark2026" / "stage0_2_outputs" / "0_2_master.csv",
        base / "stage0_2_outputs" / "0_2_master.csv",
        Path.cwd() / "PolymerBenchmark2026" / "stage0_2_outputs" / "0_2_master.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError("Cannot find 0_2_master.csv; pass --master explicitly")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def parsed_list(cell):
    try:
        obj = json.loads(cell) if isinstance(cell, str) else cell
        if isinstance(obj, list):
            return obj
    except (TypeError, ValueError, json.JSONDecodeError):
        pass
    return []


def summarize_distribution(series):
    series = pd.to_numeric(series, errors="coerce")
    x = series[np.isfinite(series)]
    if len(x) == 0:
        return {"n": 0}
    q = x.quantile([0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    iqr = float(q.loc[0.75] - q.loc[0.25])
    return {
        "n": len(x), "mean": float(x.mean()), "std": float(x.std()),
        "unique_values": int(x.nunique()),
        "quantiles": {str(k): float(v) for k, v in q.items()},
        "iqr": iqr, "fraction_identical_to_mode": float(x.value_counts(normalize=True).iloc[0]),
        "outside_1p5_iqr_fraction": float(((x < q.loc[0.25] - 1.5 * iqr) |
                                            (x > q.loc[0.75] + 1.5 * iqr)).mean()),
    }


def sample_evenly(items, n, rng):
    items = list(items)
    if len(items) <= n:
        return items
    return [items[i] for i in sorted(rng.choice(len(items), size=n, replace=False))]


def composition(row):
    monos = [str(s).strip() for s in parsed_list(row["monomers_json"]) if str(s).strip()]
    fractions = parsed_list(row["fractions_json"])
    return monos, fractions


def chemical_audit(df, rng, args):
    mono_count = Counter()
    mono_by_split = defaultdict(set)
    group_fingerprint_components = {}
    bad_fraction = 0
    architectures = Counter(df["architecture"].fillna("UNKNOWN").astype(str))
    group_architectures = defaultdict(set)
    n_compositions = Counter()
    n_unspecified = 0
    for row in df[["monomers_json", "fractions_json", "chemistry_group", "architecture", "split"]].itertuples(index=False):
        monos = [str(s).strip() for s in parsed_list(row.monomers_json) if str(s).strip()]
        fractions = parsed_list(row.fractions_json)
        n_compositions[len(monos)] += 1
        if not fractions:
            n_unspecified += 1
        if fractions and (len(monos) != len(fractions) or any(not isinstance(x, (float, int)) or x < 0 for x in fractions)):
            bad_fraction += 1
        for monomer in set(monos):
            mono_count[monomer] += 1
            mono_by_split[row.split].add(monomer)
        group_architectures[row.chemistry_group].add(str(row.architecture))
        if row.chemistry_group not in group_fingerprint_components:
            group_fingerprint_components[row.chemistry_group] = monos

    n = len(df)
    counts = np.array(list(mono_count.values()), dtype=float)
    frequencies = counts / counts.sum() if counts.size else np.array([])
    monomer_stats = {
        "unique_monomers": len(mono_count),
        "singleton_monomers": sum(c == 1 for c in mono_count.values()),
        "top_10_monomers": [{"smiles": s, "row_frequency": int(c)} for s, c in mono_count.most_common(10)],
        "effective_monomer_diversity_inverse_simpson": float(1 / sum(frequencies ** 2)) if len(frequencies) else None,
        "fraction_of_monomer_occurrences_top_10": float(sum(c for _, c in mono_count.most_common(10)) / counts.sum()) if counts.size else None,
        "monomer_overlap_between_splits": {
            f"{a}_{b}": {"count": len(mono_by_split[a] & mono_by_split[b]),
                          "fraction_of_smaller_set": len(mono_by_split[a] & mono_by_split[b]) / max(1, min(len(mono_by_split[a]), len(mono_by_split[b])))}
            for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
        },
    }
    answer = {
        "unique_chemistry_groups": len(group_fingerprint_components),
        "rows_per_group": summarize_distribution(pd.Series(df.groupby("chemistry_group").size())),
        "architectures": dict(architectures),
        "unique_group_architectures": {a: sum(a in v for v in group_architectures.values()) for a in architectures},
        "monomers_per_row": {str(k): v for k, v in sorted(n_compositions.items())},
        "rows_with_unspecified_fraction": n_unspecified,
        "rows_with_invalid_fraction": bad_fraction,
        "monomers": monomer_stats,
        "chemistry_group_components_example": [{"group": str(g), "monomers": v}
                                                for g, v in list(group_fingerprint_components.items())[:3]],
    }
    return answer, mono_count, group_fingerprint_components


def fingerprint_audit(mono_count, group_components, df, rng, args):
    if Chem is None:
        return {"status": "unavailable", "reason": "rdkit not installed"}, {}, {}
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    cache = {}
    invalid = []

    def fp(s):
        if s in cache:
            return cache[s]
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            invalid.append(s)
            cache[s] = None
        else:
            cache[s] = fpgen.GetFingerprint(mol)
        return cache[s]

    monomer_sample = sample_evenly(sorted(mono_count), max(2, args.max_fp_monomers), rng)
    monomer_fps = [fp(s) for s in monomer_sample]
    monomer_fps = [x for x in monomer_fps if x is not None]
    n_pairs = min(30000, len(monomer_fps) * (len(monomer_fps) - 1) // 2)
    pairwise = []
    if len(monomer_fps) >= 2 and n_pairs:
        i = rng.integers(0, len(monomer_fps), size=n_pairs)
        j = rng.integers(0, len(monomer_fps), size=n_pairs)
        pairwise = [float(DataStructs.TanimotoSimilarity(monomer_fps[a], monomer_fps[b]))
                    for a, b in zip(i, j) if a != b]

    def group_fps(groups):
        out = {}
        for g in groups:
            components = group_components[g]
            fps = [fp(s) for s in components]
            fps = [x for x in fps if x is not None]
            if fps:
                # OR-union is a coarse structural proxy; composition is deliberately ignored.
                union = DataStructs.ExplicitBitVect(1024)
                for component_fp in fps:
                    union |= component_fp
                out[g] = union
        return out

    split_groups = {s: sorted(df.loc[df.split == s, "chemistry_group"].unique()) for s in COLORS}
    train = group_fps(sample_evenly(split_groups["train"], args.max_neighbor_train, rng))
    distances = {}
    nearest_values = {}
    for split in ("val", "test"):
        holdout = group_fps(sample_evenly(split_groups[split], args.max_neighbor_holdout, rng))
        nearest = [max(DataStructs.BulkTanimotoSimilarity(hfp, list(train.values())))
                   for hfp in holdout.values()] if train else []
        nearest_values[split] = nearest
        distances[split] = {
            "n_holdout_groups_sampled": len(holdout), "n_training_groups_sampled": len(train),
            "nearest_train_tanimoto": summarize_distribution(pd.Series(nearest)),
            "fraction_nearest_above_0p8": float(np.mean(np.array(nearest) >= .8)) if nearest else None,
            "fraction_nearest_above_0p6": float(np.mean(np.array(nearest) >= .6)) if nearest else None,
        }
    answer = {
        "status": "ok", "fingerprint": "Morgan radius 2, 1024 bits; chemistry-group OR-union",
        "note": "Sample-based diagnostics, NOT a formal scaffold split or exact chemical distance.",
        "monomer_diversity": {"sampled_monomers": len(monomer_sample),
                              "invalid_in_sample": len([s for s in monomer_sample if cache.get(s) is None]),
                              "sampled_pairwise_tanimoto": summarize_distribution(pd.Series(pairwise))},
        "holdout_to_train": distances,
        "invalid_smiles_examples": invalid[:10],
    }
    return answer, nearest_values, {s: fp(s) for s in monomer_sample if fp(s) is not None}


def target_audit(df):
    report = {}
    for prop in PROPERTIES:
        if prop not in df:
            report[prop] = {"status": "missing_column"}
            continue
        target = pd.to_numeric(df[prop], errors="coerce")
        per_split = {}
        for split in COLORS:
            mask = (df.split == split) & np.isfinite(target)
            per_split[split] = summarize_distribution(target[mask])
        known = np.isfinite(target)
        unique_group_count = int(df.loc[known, "chemistry_group"].nunique())
        source_counts = df.loc[known, "source_dataset"].value_counts().to_dict()
        groups = df.loc[known].assign(_y=target.loc[known]).groupby("chemistry_group")["_y"]
        multigroup = groups.agg(["size", "std"])
        multigroup = multigroup[multigroup["size"] >= 2]
        train_vals = target[(df.split == "train") & known]
        test_vals = target[(df.split == "test") & known]
        if len(train_vals) and len(test_vals):
            outside = float(((test_vals < train_vals.min()) | (test_vals > train_vals.max())).mean())
        else:
            outside = None
        report[prop] = {
            "status": "ok", "n_observed": int(known.sum()), "fraction_observed": float(known.mean()),
            "labeled_chemistry_groups": unique_group_count,
            "source_dataset_counts": {str(k): int(v) for k, v in source_counts.items()},
            "per_split": per_split,
            "test_outside_train_target_range_fraction": outside,
            "groups_with_repeated_target_measurements": int(len(multigroup)),
            "repeated_groups_nonzero_std_fraction": float((multigroup["std"].fillna(0) > 1e-10).mean()) if len(multigroup) else None,
            "within_group_target_std": summarize_distribution(multigroup["std"].dropna()),
            "repeated_group_note": "Variation may reflect distinct composition, simulation condition or source; not necessarily measurement noise.",
        }
    return report


def missingness_and_correlation(df):
    available = [p for p in PROPERTIES if p in df]
    masks = df[available].notna().astype(int)
    joint = masks.T.dot(masks)
    corr = df[available].apply(pd.to_numeric, errors="coerce").corr(min_periods=30)
    return {
        "properties_per_row": {str(k): int(v) for k, v in sorted(masks.sum(axis=1).value_counts().items())},
        "co_observed_counts": {a: {b: int(joint.loc[a, b]) for b in available} for a in available},
        "pearson_correlation_pairwise_complete": {a: {b: clean_json(float(corr.loc[a, b])) for b in available} for a in available},
        "important_warning": "Pairwise correlations are not a common-sample multi-task validation; verify provenance and condition confounding.",
    }


def tokenization_audit(df):
    """Reproduce 1_2_transformer.py record_tokens for max_monomers=4.

    The original checkpoint's exact vocab/hyperparameters should still be
    checked separately before interpreting these diagnostics.
    """
    length_by_split = defaultdict(list)
    token_by_split = defaultdict(Counter)
    invalid_examples = []
    for row in df[["monomers_json", "fractions_json", "architecture", "split"]].itertuples(index=False):
        monos = parsed_list(row.monomers_json)
        fractions = parsed_list(row.fractions_json)
        arch = ARCH_TOKEN.get(str(row.architecture).lower(), "[ARCH_UNKNOWN]")
        tokens = ["[CLS]", arch]
        for idx, mono in enumerate(monos[:4]):
            tokens.append(f"[M{idx + 1}]")
            if len(fractions) == len(monos) and all(isinstance(v, (float, int)) for v in fractions):
                tokens.append(f"[R{round(max(0, min(1, float(fractions[idx]))) * 100):03d}]")
            else:
                tokens.append("[RATIO_UNKNOWN]")
            part = SMILES_REGEX.findall(str(mono).strip())
            if "".join(part) != str(mono).strip() and len(invalid_examples) < 10:
                invalid_examples.append(str(mono)[:80])
            tokens.extend(part)
            tokens.append("[SEP]")
        if len(monos) > 4:
            tokens.append("[MORE]")
        length_by_split[row.split].append(len(tokens))
        token_by_split[row.split].update(tokens)
    # Stage 1 uses a fixed ratio vocabulary, while all other tokens are
    # collected on the training subset only.
    train_vocab = set(token_by_split["train"])
    train_vocab.update(f"[R{i:03d}]" for i in range(101))
    result = {"reference": "1_2_transformer.py::record_tokens; max_monomers=4",
              "invalid_round_trip_example": invalid_examples,
              "max_length_coverage": {}, "unseen_token_rate": {}}
    for split, lens in length_by_split.items():
        arr = np.asarray(lens)
        result["max_length_coverage"][split] = {
            "n": len(arr), "median": float(np.median(arr)), "p95": float(np.quantile(arr, .95)),
            "p99": float(np.quantile(arr, .99)), "max": int(arr.max()),
            **{f"fraction_truncated_at_{m}": float((arr > m).mean()) for m in (160, 256, 384)}
        }
        unknown = sum(c for t, c in token_by_split[split].items() if t not in train_vocab)
        total = sum(token_by_split[split].values())
        result["unseen_token_rate"][split] = {
            "rate": float(unknown / max(1, total)),
            "unknown_token_types": sorted(t for t in token_by_split[split] if t not in train_vocab)[:50]
        }
    return result


def split_audit(df):
    missing_cols = [c for c in ("record_id", "chemistry_group", "split", "source_dataset", "architecture", "monomers_json", "fractions_json") if c not in df]
    if missing_cols:
        raise ValueError(f"Missing required master columns: {missing_cols}")
    if not set(df.split.dropna().unique()).issubset({"train", "val", "test"}):
        raise ValueError(f"Unexpected split labels: {df.split.unique()}")
    group_sets = {s: set(df.loc[df.split == s, "chemistry_group"].astype(str)) for s in COLORS}
    leaks = {f"{a}_{b}": len(group_sets[a] & group_sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    source = pd.crosstab(df.source_dataset, df.split)
    group_sizes = df.groupby("chemistry_group").size()
    return {
        "rows": len(df), "duplicate_record_id_count": int(df.record_id.duplicated().sum()),
        "duplicate_full_row_count": int(df.duplicated().sum()),
        "split_row_counts": df.split.value_counts().to_dict(),
        "split_chemical_group_counts": {s: len(v) for s, v in group_sets.items()},
        "group_overlap_counts": leaks,
        "passed_group_isolation": not any(leaks.values()),
        "source_by_split": {str(src): {str(k): int(v) for k, v in row.items()} for src, row in source.to_dict("index").items()},
        "largest_group_size": int(group_sizes.max()),
        "top_10_group_share": float(group_sizes.nlargest(10).sum() / len(df)),
        "warnings": (["Some chemistry groups occur across partitions; do not interpret held-out performance as chemistry-generalization."] if any(leaks.values()) else [])
    }


def optional_bcp_audit(path, monomer_count, rng, args):
    if path is None:
        return {"status": "not_requested", "hint": "Use --bcp path/to/BCPs.xlsx to check representation shift"}
    if not path.exists():
        return {"status": "not_found", "path": str(path)}
    try:
        book = pd.read_excel(path, sheet_name="diblock", header=1)
    except Exception as e:
        return {"status": "read_failed", "path": str(path), "error": str(e)}
    book.columns = [str(c).strip() for c in book.columns]
    bigcol = next((c for c in book if c.lower() == "bigsmiles"), None)
    if not bigcol:
        return {"status": "missing_bigsmiles", "columns_first_30": list(book.columns[:30])}
    entries = book[bigcol].dropna().astype(str)
    uniq = sorted(set(entries))
    tokens = Counter()
    for s in uniq:
        tokens.update(re.findall(r"\[[^\]]+\]|Br|Cl|Si|[A-Z][a-z]?|[a-z]|\d|\S", s))
    # Lexical comparison only; BigSMILES connection syntax is not ordinary PSMILES.
    stage_tokens = Counter()
    for s in sample_evenly(sorted(monomer_count), min(3000, len(monomer_count)), rng):
        stage_tokens.update(re.findall(r"\[[^\]]+\]|Br|Cl|Si|[A-Z][a-z]?|[a-z]|\d|\S", s))
    unknown = {str(t): int(n) for t, n in tokens.items() if t not in stage_tokens}
    return {
        "status": "ok", "path": str(path), "sha256": digest(path),
        "n_rows": int(len(book)), "n_labeled_bigsmiles": int(len(entries)), "unique_bigsmiles_strings": len(uniq),
        "fraction_bigsmiles_tokens_not_seen_in_sampled_stage1_monomers": float(sum(unknown.values()) / max(1, sum(tokens.values()))),
        "unseen_lexical_tokens_top_20": dict(Counter(unknown).most_common(20)),
        "important_limitation": "Lexical shift is only an approximate domain signal; use exact Stage 1 tokenizer and a validated BigSMILES block parser before transfer conclusions.",
    }


def make_figure(df, report, fp_values, out):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.facecolor": "white"})
    fig, axes = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    axs = axes.ravel()
    colors = [COLORS[k] for k in COLORS]

    # A: source and split balance
    pivot = pd.crosstab(df.source_dataset, df.split).reindex(columns=list(COLORS), fill_value=0)
    pivot = pivot.sort_values(list(COLORS), ascending=False).head(12)
    bottom = np.zeros(len(pivot))
    for split, color in COLORS.items():
        v = pivot[split].to_numpy()
        axs[0].barh(np.arange(len(pivot)), v, left=bottom, color=color, label=split)
        bottom += v
    axs[0].set_yticks(np.arange(len(pivot)), [str(i)[:24] for i in pivot.index])
    axs[0].invert_yaxis()
    axs[0].set_title("A | Source vs split (top 12)")
    axs[0].legend(fontsize=8)

    # B: target coverage
    ps = [p for p in PROPERTIES if p in df]
    coverage = [(pd.to_numeric(df[p], errors="coerce").notna().mean()) for p in ps]
    axs[1].bar(ps, coverage, color="#4d9e91")
    axs[1].set_ylim(0, 1.05)
    axs[1].set_title("B | Target observed fraction")
    axs[1].tick_params(axis="x", rotation=20)
    for i, v in enumerate(coverage):
        axs[1].text(i, v + .018, f"{v:.1%}", ha="center", fontsize=8)

    # C: distinct chemical groups per target
    groups = [df.loc[df[p].notna(), "chemistry_group"].nunique() for p in ps]
    axs[2].bar(ps, groups, color="#9c77aa")
    axs[2].set_title("C | Labeled chemical groups")
    axs[2].tick_params(axis="x", rotation=20)

    # D: six target distributions, each normalized independently
    for j, prop in enumerate(ps):
        vec = pd.to_numeric(df[prop], errors="coerce").dropna().to_numpy()
        if len(vec) >= 5 and np.std(vec) > 0:
            normalized = (vec - np.median(vec)) / max(1e-9, np.quantile(vec, .75) - np.quantile(vec, .25))
            normalized = np.clip(normalized, -4, 4)
            axs[3].hist(normalized, bins=45, density=True, histtype="step", linewidth=1.5, label=prop)
    axs[3].set_title("D | Robust-scaled targets (median/IQR)")
    axs[3].set_xlabel("Relative value (clipped to ±4)")
    axs[3].legend(fontsize=8)

    # E: co-observation map
    avail = [p for p in PROPERTIES if p in df]
    co = np.array([[int((df[a].notna() & df[b].notna()).sum()) for b in avail] for a in avail])
    im = axs[4].imshow(co, cmap="Blues")
    axs[4].set_xticks(range(len(avail)), avail, rotation=35, ha="right")
    axs[4].set_yticks(range(len(avail)), avail)
    axs[4].set_title("E | Paired target availability")
    for i in range(len(avail)):
        for j in range(len(avail)):
            axs[4].text(j, i, str(co[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if co[i, j] > co.max() * .55 else "black")

    # F: source label coupling
    sources = df.source_dataset.astype(str).value_counts().head(8).index
    source_data = np.array([[df.loc[df.source_dataset.astype(str) == src, p].notna().mean() for p in avail] for src in sources])
    axs[5].imshow(source_data, aspect="auto", vmin=0, vmax=1, cmap="YlGnBu")
    axs[5].set_yticks(range(len(sources)), [s[:22] for s in sources])
    axs[5].set_xticks(range(len(avail)), avail, rotation=35, ha="right")
    axs[5].set_title("F | Target coverage by source")

    # G: groups size
    sizes = df.groupby("chemistry_group").size().to_numpy()
    axs[6].hist(sizes, bins=35, color="#6083a8", alpha=.85)
    axs[6].set_yscale("log")
    axs[6].set_title("G | Samples / chemistry group (log counts)")
    axs[6].set_xlabel("Samples per group")

    # H: per split Rg/density joint, if present (sampling for visibility)
    if "Rg" in df and "density" in df:
        for split, color in COLORS.items():
            frame = df.loc[(df.split == split) & df.Rg.notna() & df.density.notna(), ["Rg", "density"]]
            frame = frame.sample(min(1500, len(frame)), random_state=SEED) if len(frame) else frame
            axs[7].scatter(frame.Rg, frame.density, s=5, alpha=.3, c=color, label=split)
        axs[7].set_xlabel("Rg")
        axs[7].set_ylabel("Density")
        axs[7].legend(fontsize=8)
    else:
        axs[7].text(.5, .5, "Rg / density not jointly available", ha="center", transform=axs[7].transAxes)
    axs[7].set_title("H | Joint target & split support")

    # I: holdout similarity
    has_any = False
    for split in ("val", "test"):
        values = fp_values.get(split, [])
        if values:
            axs[8].hist(values, bins=np.linspace(0, 1, 21), alpha=.48, label=split, color=COLORS[split])
            has_any = True
    if has_any:
        axs[8].legend(fontsize=8)
        axs[8].set_xlabel("Max Tanimoto to sampled train groups")
    else:
        axs[8].text(.5, .5, "Install RDKit for similarity diagnostics", ha="center", transform=axs[8].transAxes)
    axs[8].set_title("I | Chemical novelty (sampled proxy)")

    fig.suptitle("Stage 0.3 | Pretraining data reliability audit", fontsize=18)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = arguments()
    if args.bcp is None:
        auto_bcp = Path(__file__).resolve().parent.parent / "BCPs.xlsx"
        if auto_bcp.exists():
            args.bcp = auto_bcp
    rng = np.random.default_rng(args.random_seed)
    master = resolve_master(args.master)
    out = (args.output or (Path(__file__).resolve().parent / "stage0_3_outputs")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "0_3_dataset_audit.json"
    png_path = out / "0_3_dataset_audit.png"
    print(f"[SOURCE] {master}", flush=True)
    df = pd.read_csv(master, low_memory=False, encoding="utf-8-sig")
    if df.empty:
        raise ValueError("0_2_master.csv is empty")
    for col in ("chemistry_group", "split", "source_dataset", "architecture", "monomers_json", "fractions_json"):
        if col in df:
            df[col] = df[col].fillna("").astype(str)
    for prop in PROPERTIES:
        if prop in df:
            df[prop] = pd.to_numeric(df[prop], errors="coerce").replace([np.inf, -np.inf], np.nan)

    split = split_audit(df)
    print(f"[SPLIT] rows={len(df):,} groups={df.chemistry_group.nunique():,}; leakage={split['group_overlap_counts']}", flush=True)
    chemical, mono_count, group_components = chemical_audit(df, rng, args)
    print(f"[CHEMISTRY] monomers={len(mono_count):,}, architecture={chemical['architectures']}", flush=True)
    targets = target_audit(df)
    cross_targets = missingness_and_correlation(df)
    tokenizer = tokenization_audit(df)
    fingerprint, neighbors, _ = fingerprint_audit(mono_count, group_components, df, rng, args)
    bcp = optional_bcp_audit(args.bcp, mono_count, rng, args)
    reasons = []
    if not split["passed_group_isolation"]:
        reasons.append("CRITICAL: chemistry_group crosses train/val/test")
    if split["duplicate_record_id_count"]:
        reasons.append("Duplicate record_id found")
    if any(c["status"] == "ok" and c["fraction_observed"] < .1 for c in targets.values()):
        reasons.append("One or more targets have <10% label coverage")
    if any(c["status"] == "ok" and c["labeled_chemistry_groups"] < 100 for c in targets.values()):
        reasons.append("Some targets cover fewer than 100 distinct chemical groups")
    if chemical["monomers"]["monomer_overlap_between_splits"].get("train_test", {}).get("count", 0):
        reasons.append("Train/test share constituent monomers despite group-disjoint split; inspect near-neighbor leakage")
    reasons.extend([
        "The six target types have unequal coverage and originate from possibly different simulation/experimental sources.",
        "Group isolation does not imply scaffold/monomer isolation; validate chemical-neighbor novelty.",
        "This data-only audit CANNOT prove the pretrained encoder learned transferable chemistry: next test pretrained vs random weights using frozen embeddings and chemically disjoint splits.",
        "Density, Rg, Cp, Cv may depend on simulation temperature, molecular weight or morphology not represented in the master CSV; verify source provenance.",
    ])
    report = {
        "stage": "0_3_pretraining_reliability_audit", "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"master_path": str(master), "master_sha256": digest(master),
                   "optional_bcp": str(args.bcp) if args.bcp else None},
        "config": {"seed": args.random_seed, "max_fp_monomers": args.max_fp_monomers,
                   "max_neighbor_train": args.max_neighbor_train, "max_neighbor_holdout": args.max_neighbor_holdout,
                   "rdkit_available": Chem is not None},
        "split_integrity": split,
        "chemical_diversity": chemical,
        "property_quality": targets,
        "multi_target_support": cross_targets,
        "stage1_tokenizer_compatibility": tokenizer,
        "fingerprint_diversity_and_novelty": fingerprint,
        "bcp_domain_comparison": bcp,
        "interpretation_flags": reasons,
        "outputs": {"json": json_path.name, "png": png_path.name},
    }
    make_figure(df, report, neighbors, png_path)
    json_path.write_text(json.dumps(clean_json(report), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[DONE] {json_path}", flush=True)
    print(f"[DONE] {png_path}", flush=True)
    print("[NEXT] Upload JSON and PNG; do not retrain Stage 1 until results are reviewed.", flush=True)


if __name__ == "__main__":
    main()
