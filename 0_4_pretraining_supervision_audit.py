#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 0.4: pretraining supervision, chemical independence and BCP transfer audit.

Read-only: exactly ONE JSON + ONE multi-panel PNG. Does not create new splits,
alter source files, or load/train Stage 1 weights.

Windows:
  python 0_4_pretraining_supervision_audit.py
  python 0_4_pretraining_supervision_audit.py --bcp "D:\TJU\Automatic experiment\meso_encoder\BCPs.xlsx"

HPC:
  python 0_4_pretraining_supervision_audit.py --master /path/to/0_2_master.csv --bcp /path/to/BCPs.xlsx

Dependencies: numpy pandas matplotlib rdkit openpyxl.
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

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.error")
except ImportError:
    Chem = rdFingerprintGenerator = None


PROPS = ("Cp", "Cv", "Rg", "density", "refractive_index", "Tg_K")
PARTITIONS = ("train", "val", "test")
SEED = 42


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master", type=Path, default=None)
    p.add_argument("--bcp", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--max-fingerprint", type=int, default=2500,
                   help="Sampled monomer count for pair similarity/structural scaffold diagnostics")
    return p.parse_args()


def locate_master(path):
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(path)
        return path.resolve()
    root = Path(__file__).resolve().parent
    for p in (root / "PolymerBenchmark2026" / "stage0_2_outputs" / "0_2_master.csv",
              root / "stage0_2_outputs" / "0_2_master.csv"):
        if p.is_file():
            return p.resolve()
    raise FileNotFoundError("Could not locate 0_2_master.csv. Specify --master.")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(value):
    if isinstance(value, dict):
        return {str(k): convert(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [convert(x) for x in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating,)):
        return convert(float(value))
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def list_field(value):
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
        return parsed if isinstance(parsed, list) else []
    except (ValueError, TypeError):
        return []


def entropy(counts):
    a = np.asarray(counts, dtype=float)
    if a.sum() == 0:
        return 0.0
    p = a[a > 0] / a.sum()
    return float(-(p * np.log2(p)).sum())


def finite_stats(v):
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "min": float(a.min()), "median": float(np.median(a)),
            "p95": float(np.quantile(a, .95)), "max": float(a.max()),
            "mean": float(a.mean())}


def table_audit(df):
    required = ("record_id", "chemistry_group", "split", "source_dataset", "architecture",
                "monomers_json", "fractions_json")
    absent = [c for c in required if c not in df]
    if absent:
        raise ValueError(f"Missing columns: {absent}")
    if not set(df.split.unique()).issubset(PARTITIONS):
        raise ValueError(f"Unexpected split values {df.split.unique()}")
    counts = pd.crosstab(df.source_dataset, df.split)
    report = {"n_rows": int(len(df)), "n_groups": int(df.chemistry_group.nunique()),
              "split_rows": {s: int((df.split == s).sum()) for s in PARTITIONS},
              "sources_by_split": {str(k): {str(j): int(v) for j, v in x.items()} for k, x in counts.to_dict("index").items()},
              "duplicate_record_ids": int(df.record_id.duplicated().sum())}
    groups = {s: set(df.loc[df.split == s, "chemistry_group"].astype(str)) for s in PARTITIONS}
    report["chemistry_group_intersection"] = {f"{a}-{b}": len(groups[a] & groups[b])
                                               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    return report


def supervision_audit(df):
    props = [p for p in PROPS if p in df]
    sources = list(df.source_dataset.astype(str).value_counts().index)
    source_names = sorted(sources)
    task = {}
    counts_by_source = np.zeros((len(source_names), len(props)), dtype=int)
    source_n = np.array([(df.source_dataset == s).sum() for s in source_names])
    for j, p in enumerate(props):
        valid = pd.to_numeric(df[p], errors="coerce").notna()
        counts = []
        for i, s in enumerate(source_names):
            counts_by_source[i, j] = int((valid & (df.source_dataset == s)).sum())
            counts.append(counts_by_source[i, j])
        n = int(valid.sum())
        labeled_group_counts = {split: int(df.loc[valid & (df.split == split), "chemistry_group"].nunique())
                                for split in PARTITIONS}
        conditional_source_entropy = entropy(counts)
        task[p] = {"labels": n, "label_fraction": n / len(df),
                   "labeled_groups_by_split": labeled_group_counts,
                   "source_label_counts": dict(zip(source_names, counts)),
                   "source_entropy_bits_given_labeled": conditional_source_entropy,
                   "source_effective_count_perplexity": float(2 ** conditional_source_entropy),
                   "train_std": float(pd.to_numeric(df.loc[valid & (df.split == "train"), p], errors="coerce").std()),
                   "train_n": int((valid & (df.split == "train")).sum())}
    co = np.zeros((len(props), len(props)), dtype=int)
    for i, p in enumerate(props):
        for j, q in enumerate(props):
            co[i, j] = int((df[p].notna() & df[q].notna()).sum())
    masks = df[props].notna()
    signature = masks.apply(lambda r: "".join("1" if v else "0" for v in r), axis=1)
    signatures = Counter(signature)
    # Missingness alone predicts dataset provenance if labels are source-coupled.
    by_signature_source = pd.crosstab(signature, df.source_dataset)
    weighted_purity = by_signature_source.max(axis=1).sum() / len(df)
    # Empirical rows per target are not independent if sourced from same study.
    report = {
        "property_order": props, "source_order": source_names,
        "source_row_counts": dict(zip(source_names, source_n.astype(int))),
        "task_coverage": task,
        "co_observed_label_matrix": co.tolist(),
        "observation_patterns": {k: int(v) for k, v in signatures.most_common()},
        "property_presence_pattern_predicts_source_accuracy": float(weighted_purity),
        "source_confounding_warning": "If source is predictable from which labels are present, multitask heads have dataset-specific supervision. This is a risk signal, not direct proof of encoder source learning.",
    }
    return report, counts_by_source, co


class DisjointSet:
    def __init__(self, n):
        self.parent = list(range(n))
        self.sz = [1] * n

    def find(self, x):
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, x, y):
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        if self.sz[px] < self.sz[py]:
            px, py = py, px
        self.parent[py] = px
        self.sz[px] += self.sz[py]


def graph_audit(df):
    """Rows connected when they share an *identical canonical constituent monomer*.

    This is a diagnostic upper bound on strict monomer-disjoint split feasibility;
    not a mandate to adopt a potentially unbalanced split.
    """
    ds = DisjointSet(len(df))
    first_occurrence = {}
    mono_splits = defaultdict(set)
    mono_rows = Counter()
    all_monos = []
    for idx, (cell, partition) in enumerate(zip(df.monomers_json, df.split)):
        monos = tuple(sorted(set(str(m) for m in list_field(cell) if str(m))))
        all_monos.append(monos)
        for mono in monos:
            mono_splits[mono].add(partition)
            mono_rows[mono] += 1
            first = first_occurrence.setdefault(mono, idx)
            ds.union(first, idx)
    sizes = Counter(ds.find(i) for i in range(len(df)))
    component_source = defaultdict(Counter)
    component_splits = defaultdict(Counter)
    component_labels = defaultdict(Counter)
    for i, row in df.iterrows():
        comp = ds.find(i)
        component_source[comp][str(row.source_dataset)] += 1
        component_splits[comp][str(row.split)] += 1
        for p in PROPS:
            if p in df and pd.notna(row[p]):
                component_labels[comp][p] += 1
    ordered = sorted(sizes.items(), key=lambda x: x[1], reverse=True)
    n_shared = {f"{a}-{b}": int(sum(a in splits and b in splits for splits in mono_splits.values()))
                for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    report = {
        "definition": "Two rows connected if at least one identical constituent monomer appears in both (transitive closure).",
        "n_exact_unique_monomers": len(mono_splits),
        "monomers_repeated_across_splits": n_shared,
        "n_row_components": len(sizes),
        "component_size_stats": finite_stats(list(sizes.values())),
        "largest_components": [
            {"rank": k + 1, "n_rows": int(sz), "fraction_rows": sz / len(df),
             "split_rows": dict(component_splits[comp]), "source_rows": dict(component_source[comp]),
             "property_labeled_rows": dict(component_labels[comp])}
            for k, (comp, sz) in enumerate(ordered[:10])
        ],
        "largest_component_fraction": ordered[0][1] / len(df),
        "rows_in_components_size_at_least_2": sum(sizes[c] for c in sizes if sizes[c] >= 2) / len(df),
        "n_components_with_multiple_existing_splits": sum(len(component_splits[k]) > 1 for k in sizes),
        "n_monomer_disjoint_components_covering_at_least_1_percent": sum(v >= len(df) * .01 for v in sizes.values()),
        "caution": "A giant connected component makes a fully monomer-disjoint 80/10/10 split impossible without dropping rows. Use graded scaffold/fingerprint splits and report sample retention.",
    }
    return report, [size for _, size in ordered], mono_splits, mono_rows


def sampled_scaffolds(mono_rows, rng, cap):
    if Chem is None:
        return {"status": "rdkit_unavailable"}, []
    from rdkit.Chem.Scaffolds import MurckoScaffold
    monomers = list(mono_rows)
    if len(monomers) > cap:
        ids = rng.choice(len(monomers), cap, replace=False)
        monomers = [monomers[i] for i in ids]
    scaffolds = Counter()
    parsed = 0
    no_scaffold = 0
    valid_fps = []
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    for s in monomers:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        parsed += 1
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        if not scaffold:
            no_scaffold += 1
            scaffold = "<ACYCLIC>"
        scaffolds[scaffold] += 1
        valid_fps.append(fpgen.GetFingerprint(m))
    return ({"status": "ok", "sample_size": len(monomers), "parsed": parsed,
             "unique_murcko_scaffolds_including_acyclic_class": len(scaffolds),
             "fraction_acyclic_scaffold": no_scaffold / max(1, parsed),
             "most_common_scaffolds": [{"scaffold": k, "count": v} for k, v in scaffolds.most_common(10)],
             "limitation": "Murcko scaffold is not an adequate universal descriptor for polymer chains; acyclic monomers collapse to one scaffold."},
            [v for v in scaffolds.values()])


def read_bigsmiles_blocks(text):
    """Extract top-level curly blocks without claiming a lossless BigSMILES→PSMILES conversion."""
    src = str(text)
    stack = []
    blocks = []
    outside = []
    end = -1
    for i, char in enumerate(src):
        if char == "{":
            if not stack:
                if i > end + 1:
                    outside.append(src[end + 1:i])
                start = i + 1
            stack.append(i)
        elif char == "}":
            if not stack:
                return {"ok": False, "reason": "unmatched_closing_brace"}
            stack.pop()
            if not stack:
                blocks.append(src[start:i])
                end = i
    if stack:
        return {"ok": False, "reason": "unmatched_opening_brace"}
    if end < len(src) - 1:
        outside.append(src[end + 1:])
    if not blocks:
        return {"ok": False, "reason": "no_top_level_braces"}
    return {"ok": True, "blocks": blocks, "outside": "".join(outside)}


def preview_block_to_smiles(raw):
    """Only a syntax *probe*, never a chemistry-preserving canonical conversion."""
    if "," in raw:
        return {"valid": False, "reason": "multiple_stochastic_alternatives", "smiles": None}
    # BigSMILES bonds and descriptors cannot be mapped losslessly by deletion.
    normalized = raw
    for descriptor in ("[$]", "[>]", "[<]", "[]"):
        normalized = normalized.replace(descriptor, "")
    normalized = normalized.strip()
    if not normalized:
        return {"valid": False, "reason": "empty_after_descriptor_removal", "smiles": None}
    if Chem is None:
        return {"valid": False, "reason": "rdkit_not_installed", "smiles": normalized}
    mol = Chem.MolFromSmiles(normalized)
    return {"valid": bool(mol is not None),
            "reason": "rdkit_parseable_lossy_probe_only" if mol is not None else "rdkit_parse_failed",
            "smiles": Chem.MolToSmiles(mol) if mol is not None else normalized}


def bcp_audit(path):
    if path is None:
        return {"status": "not_provided"}, [], []
    if not path.exists():
        return {"status": "file_not_found", "path": str(path)}, [], []
    try:
        bcp = pd.read_excel(path, sheet_name="diblock", header=1)
    except Exception as e:
        return {"status": "excel_read_failed", "reason": str(e)}, [], []
    bcp.columns = [str(s).strip() for s in bcp.columns]
    required = ("BigSMILES", "phase1")
    missing = [s for s in required if s not in bcp.columns]
    if missing:
        return {"status": "missing_required_columns", "missing": missing}, [], []
    bcp = bcp[bcp.BigSMILES.notna()].copy()
    bcp["normalized_phase"] = bcp.phase1.astype(str).str.strip().str.lower()
    unique = bcp.BigSMILES.astype(str).value_counts()
    parsed = {}
    outcomes = Counter()
    samples = defaultdict(list)
    for text in unique.index:
        info = read_bigsmiles_blocks(text)
        if not info["ok"]:
            status = info["reason"]
        else:
            nblocks = len(info["blocks"])
            outcomes[f"block_count_{nblocks}"] += 1
            if info["outside"].strip():
                outcomes["has_nonempty_outside_fragments"] += 1
            probe = [preview_block_to_smiles(x) for x in info["blocks"]]
            outcomes["all_blocks_parseable_after_lossy_removal"] += int(all(v["valid"] for v in probe))
            if nblocks != 2:
                status = "not_exactly_two_blocks"
            elif info["outside"].strip():
                status = "two_blocks_plus_external_structure"
            elif not all(v["valid"] for v in probe):
                status = "two_blocks_but_probe_not_parseable"
            else:
                status = "two_blocks_parseable_lossy_probe"
        outcomes[status] += 1
        if len(samples[status]) < 5:
            samples[status].append({"bigsmiles": text[:200], "n_rows": int(unique[text])})
        parsed[text] = info

    # Independent number of chemistries, not simply number of rows.
    group_chemistry = defaultdict(set)
    for text, phase in zip(bcp.BigSMILES.astype(str), bcp.normalized_phase):
        group_chemistry[phase].add(text)
    by_phase = bcp.normalized_phase.value_counts()
    major = by_phase[by_phase >= 20].index.tolist()
    n_bcp = len(bcp)
    predictor = {}
    for field in ("T", "T_meas", "T_anneal", "Mn", "f1", "f2", "D", "N"):
        if field in bcp:
            n = int(pd.to_numeric(bcp[field], errors="coerce").notna().sum())
            predictor[field] = {"count": n, "fraction": n / max(1, n_bcp)}
    report = {
        "status": "ok", "path": str(path), "sha256": digest(path), "rows": n_bcp,
        "unique_bigsmiles": len(unique), "unique_smiles_per_phase": {p: len(v) for p, v in group_chemistry.items()},
        "phase_distribution": {str(k): int(v) for k, v in by_phase.items()},
        "n_phase_categories": len(by_phase), "unique_structures_frequency": finite_stats(unique.values),
        "block_syntax_audit_unique_bigsmiles": dict(outcomes),
        "representative_examples": dict(samples),
        "predictor_coverage": predictor,
        "major_phases_ge20_rows": major,
        "phase_by_bigsmiles_conflicting_fraction": float((bcp.groupby("BigSMILES").normalized_phase.nunique() > 1).mean()),
        "methodological_warning": "A parseable descriptor-stripped fragment is NOT chemically equivalent to BigSMILES. Validate attachment atoms, sequence architecture and external groups before applying Stage 1 tokenizer.",
    }
    return report, list(by_phase.items()), [(k, len(group_chemistry[k])) for k in by_phase.index]


def recommend(report, graph, bcp):
    flags = []
    if graph["largest_component_fraction"] >= .5:
        flags.append("High priority: exact-monomer connected graph contains a giant component, so strict monomer-disjoint holdout is unlikely to preserve 80/10/10 proportions.")
    if graph["monomers_repeated_across_splits"]["train-test"]:
        flags.append("Current group split leaves identical monomers across train and test. Evaluate a stricter cluster split as sensitivity analysis.")
    if report["property_presence_pattern_predicts_source_accuracy"] > .9:
        flags.append("Label availability strongly identifies source dataset. Include MD-only and Tg-only pretraining ablations.")
    if bcp.get("status") == "ok" and bcp["unique_bigsmiles"] < 100:
        flags.append("BCPs has fewer than 100 unique BigSMILES: report held-out chemistry/group count and per-class group support before any transfer experiment.")
    flags.extend([
        "Stage 0.4 is a data-only audit; it does not determine whether 60 epochs or architecture size caused downstream failure.",
        "Do not treat descriptor-deleted BigSMILES as a lossless PSMILES translation.",
        "For Stage 1.3 compare original six-target, MD-five-target and Tg-only, max_len=160/256 where feasible; use early stop with validation-only selection.",
        "For transfer, compare pretrained, random-weight and Morgan baselines under identical chemistry-held-out splits; never tune on test labels.",
    ])
    return flags


def figure(df, supervision, source_matrix, co, graph, comp_sizes, scaffold, bcp, bcp_phases, bcp_uniq_phase, output):
    props = supervision["property_order"]
    sources = supervision["source_order"]
    fig, ax = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    a = ax.ravel()
    fig.suptitle("Stage 0.4 | Supervision & transfer readiness", fontsize=18)

    # A source / target observation
    im = a[0].imshow(source_matrix, cmap="Blues", aspect="auto")
    a[0].set_xticks(range(len(props)), props, rotation=30, ha="right")
    a[0].set_yticks(range(len(sources)), sources)
    a[0].set_title("A | Labeled rows by source")
    for i in range(source_matrix.shape[0]):
        for j in range(source_matrix.shape[1]):
            a[0].text(j, i, f"{source_matrix[i, j]:,}", ha="center", va="center", fontsize=8,
                      color="white" if source_matrix[i, j] > source_matrix.max() * .5 else "black")

    # B source-conditioned task entropy
    vals = [supervision["task_coverage"][p]["source_entropy_bits_given_labeled"] for p in props]
    a[1].bar(props, vals, color="#5c94a8")
    a[1].set_ylabel("H(source | label available), bits")
    a[1].set_title("B | Source diversity per target")
    a[1].tick_params(axis="x", rotation=30)

    # C target co-occurrence fractions
    obs = np.diag(co)
    frac = co / np.maximum(1, np.minimum.outer(obs, obs))
    a[2].imshow(frac, cmap="YlGnBu", vmin=0, vmax=1)
    a[2].set_xticks(range(len(props)), props, rotation=30, ha="right")
    a[2].set_yticks(range(len(props)), props)
    a[2].set_title("C | Co-observation / smaller task")
    for i in range(len(props)):
        for j in range(len(props)):
            a[2].text(j, i, f"{frac[i,j]:.2f}", ha="center", va="center", fontsize=8,
                      color="white" if frac[i, j] > .6 else "black")

    # D row-connected monomer component sizes
    if comp_sizes:
        a[3].hist(np.log10(np.asarray(comp_sizes)), bins=32, color="#ab79a4")
    a[3].set_xlabel("log10(rows in monomer-connected component)")
    a[3].set_title("D | Exact-monomer connectivity")

    # E top-10 component share
    largest = [c["fraction_rows"] for c in graph["largest_components"]]
    a[4].bar(np.arange(1, len(largest) + 1), largest, color="#e59c4a")
    a[4].set_title("E | Largest connected components")
    a[4].set_ylabel("Share of all rows")
    a[4].set_xlabel("Component rank")

    # F shared monomer counts
    overlap = graph["monomers_repeated_across_splits"]
    a[5].bar(list(overlap), list(overlap.values()), color="#479f93")
    a[5].set_title("F | Exact monomers crossing splits")
    a[5].tick_params(axis="x", rotation=20)

    # G Murcko scaffold dominance (sampled)
    scaf = scaffold.get("most_common_scaffolds", [])
    if scaf:
        labels = [(x["scaffold"][:15] or "ACYCLIC") for x in scaf[:8]]
        a[6].barh(range(len(labels)), [x["count"] for x in scaf[:8]], color="#7999ca")
        a[6].set_yticks(range(len(labels)), labels)
        a[6].invert_yaxis()
    else:
        a[6].text(.5, .5, "RDKit unavailable", ha="center", transform=a[6].transAxes)
    a[6].set_title("G | Monomer scaffolds (sampled)")

    # H BCP phase counts vs chemistry support
    if bcp_phases:
        top = bcp_phases[:8]
        a[7].bar(range(len(top)), [n for _, n in top], color="#55a197")
        a[7].set_xticks(range(len(top)), [str(s)[:12] for s, _ in top], rotation=30, ha="right")
        a[7].set_ylabel("Rows")
    else:
        a[7].text(.5, .5, "BCPs.xlsx not loaded", ha="center", transform=a[7].transAxes)
    a[7].set_title("H | BCP phase frequency")

    # I BCP unique structures supporting each class
    if bcp_uniq_phase:
        top = bcp_uniq_phase[:8]
        a[8].bar(range(len(top)), [n for _, n in top], color="#e4a34f")
        a[8].set_xticks(range(len(top)), [str(s)[:12] for s, _ in top], rotation=30, ha="right")
        a[8].set_ylabel("Unique BigSMILES")
    else:
        a[8].text(.5, .5, "BCPs.xlsx not loaded", ha="center", transform=a[8].transAxes)
    a[8].set_title("I | BCP chemistry support by phase")
    fig.savefig(output, dpi=175, bbox_inches="tight")
    plt.close(fig)


def main():
    args = arguments()
    root = Path(__file__).resolve().parent
    master = locate_master(args.master)
    bcp_path = args.bcp
    if bcp_path is None:
        auto = root.parent / "BCPs.xlsx"
        if auto.exists():
            bcp_path = auto
    output_dir = (args.output or root / "stage0_4_outputs").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "0_4_pretraining_supervision_audit.json"
    png_path = output_dir / "0_4_pretraining_supervision_audit.png"
    df = pd.read_csv(master, encoding="utf-8-sig", low_memory=False)
    for prop in PROPS:
        if prop in df:
            df[prop] = pd.to_numeric(df[prop], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if len(df) == 0:
        raise ValueError("Master file contains zero rows")
    print(f"[DATA] {len(df):,} rows; {df.chemistry_group.nunique():,} chemical groups", flush=True)
    rng = np.random.default_rng(args.seed)
    integrity = table_audit(df)
    supervision, source_matrix, co = supervision_audit(df)
    graph, comp_sizes, mono_splits, mono_rows = graph_audit(df)
    print(f"[GRAPH] monomers={len(mono_rows):,}; connected_components={graph['n_row_components']:,}; largest_fraction={graph['largest_component_fraction']:.2%}", flush=True)
    scaffold, _ = sampled_scaffolds(mono_rows, rng, args.max_fingerprint)
    bcp, bcp_phases, bcp_unique = bcp_audit(bcp_path)
    print(f"[BCP] {bcp.get('status')}; unique BigSMILES={bcp.get('unique_bigsmiles', 'NA')}", flush=True)
    flags = recommend(supervision, graph, bcp)
    result = {
        "stage": "0_4_pretraining_supervision_audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"master": str(master), "master_sha256": digest(master),
                   "bcp": str(bcp_path) if bcp_path else None},
        "configuration": {"seed": args.seed, "sampled_scaffold_monomers_max": args.max_fingerprint,
                          "rdkit_available": Chem is not None, "read_only": True},
        "integrity": integrity,
        "multitask_supervision": supervision,
        "monomer_connected_split_feasibility": graph,
        "sampled_murcko_scaffold_analysis": scaffold,
        "bcp_bigsmiles_block_and_phase_audit": bcp,
        "findings_and_next_experiments": flags,
        "outputs": {"json": json_path.name, "png": png_path.name},
    }
    figure(df, supervision, source_matrix, co, graph, comp_sizes, scaffold,
           bcp, bcp_phases, bcp_unique, png_path)
    json_path.write_text(json.dumps(convert(result), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[DONE] {json_path}", flush=True)
    print(f"[DONE] {png_path}", flush=True)
    print("[NEXT] Upload both files; review audit before retraining Stage 1.", flush=True)


if __name__ == "__main__":
    main()
