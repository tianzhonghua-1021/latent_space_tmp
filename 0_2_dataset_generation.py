#!/usr/bin/env python3
r"""PolyBench26 Stage 0.2: generate leakage-controlled supervised datasets.

Run from the parent polybench2026 folder:
    python 0_2_dataset_generation.py --repo .\PolymerBenchmark2026

Input: generated PSMILES/ and wPSMILES/ CSVs, optionally 0_clean audit output.
Output: stage0_2_outputs/{master,transformer,gnn,splits,diagnostics}.

Important: this script constructs *repeat-unit/composition* targets. It does not
invent BigSMILES or 3D graphs. GNN inputs are atom/bond graph JSONL records,
with monomer lists + polymer architecture and mixture fractions preserved.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase, RDLogger

RDLogger.DisableLog("rdApp.error")

PROPS = ["Cp", "Cv", "Rg", "density", "refractive_index", "Tg_K", "EA", "IP", "electron_aff", "ionization_energy"]
PROP_LOOKUP = {p.lower(): p for p in PROPS}
MAIN_MD = {"Cp", "Cv", "Rg", "density", "refractive_index"}
SUBSET = re.compile(r"_(?:300|1000|3000|10000)_(?:Cp|Cv|Rg|density|refractive_index|EA|IP)\.csv$", re.I)


def cli():
    parser = argparse.ArgumentParser(description="PolyBench26 Stage 0.2 supervised dataset generator")
    parser.add_argument("--repo", type=Path, default=None, help="PolymerBenchmark2026 directory or its Datasets directory")
    parser.add_argument("--out", type=Path, default=None, help="Output directory outside the repo/Datasets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=float, default=.8)
    parser.add_argument("--val", type=float, default=.1)
    parser.add_argument("--test", type=float, default=.1)
    parser.add_argument("--include-electronic", action="store_true", help="Include VIPEA and polyVERSE (default: MD and experimental Tg only)")
    parser.add_argument("--include-md300", action="store_true", help="Also include MD_300; default MD_5000 only")
    parser.add_argument("--no-graphs", action="store_true", help="Skip atom/bond graph JSONL serialization")
    parser.add_argument("--max-records", type=int, default=0, help="Optional deterministic cap on structure groups for debugging")
    return parser.parse_args()


def dataset_path(arg):
    candidates = []
    if arg:
        candidates.extend([arg, arg / "Datasets"])
    cwd = Path.cwd()
    here = Path(__file__).resolve().parent
    for p in (cwd, here, *cwd.parents, *here.parents):
        candidates += [p / "PolymerBenchmark2026" / "Datasets", p / "Datasets"]
    for p in candidates:
        p = p.resolve()
        if (p / "dataset_manifest.json").is_file() and (p / "PSMILES").is_dir():
            return p
    raise FileNotFoundError("PolyBench26 Datasets not found: use --repo PATH")


def canonical(smiles):
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None
    except Exception:
        return None


def parse_list(raw):
    if isinstance(raw, (tuple, list)):
        return [str(x).strip() for x in raw]
    if pd.isna(raw):
        return []
    txt = str(raw).strip()
    if txt.startswith("["):
        try:
            v = ast.literal_eval(txt)
            if isinstance(v, (list, tuple)):
                return [str(x).strip() for x in v]
        except (ValueError, SyntaxError):
            pass
    # PolyBench26's random_copolymer PSMILES CSV is not a Python list:
    # smiles_list = '*CC(*)...,*C(C)...' (comma-delimited components).
    if "," in txt:
        return [token.strip() for token in txt.split(",") if token.strip()]
    return [txt] if txt else []


def ratio(raw):
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, (list, tuple)):
        seq = raw
    else:
        txt = str(raw).strip()
        try:
            if txt.startswith(("[", "(")):
                seq = ast.literal_eval(txt)
            elif "," in txt:
                # PolyBench26 random copolymer ratios appear as '1,2'.
                seq = [float(x.strip()) for x in txt.split(",")]
            else:
                seq = [float(txt)]
        except (ValueError, SyntaxError):
            return []
    try:
        nums = [float(x) for x in seq]
        if not nums or any(not np.isfinite(x) or x < 0 for x in nums) or sum(nums) <= 0:
            return []
        return [round(x / sum(nums), 8) for x in nums]
    except (TypeError, ValueError):
        return []


def stable_id(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def graph_of(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    atoms = [{"z": a.GetAtomicNum(), "symbol": a.GetSymbol(), "charge": a.GetFormalCharge(),
              "aromatic": int(a.GetIsAromatic()), "h": a.GetTotalNumHs(), "chirality": str(a.GetChiralTag()),
              "attachment": int(a.GetAtomicNum() == 0)} for a in mol.GetAtoms()]
    bonds = [{"source": b.GetBeginAtomIdx(), "target": b.GetEndAtomIdx(), "type": str(b.GetBondType()),
              "aromatic": int(b.GetIsAromatic()), "stereo": str(b.GetStereo())} for b in mol.GetBonds()]
    return {"atoms": atoms, "bonds": bonds}


def get_meta(path, root):
    rel = path.relative_to(root)
    representation = rel.parts[0]
    dataset = rel.parts[1]
    architecture = next((a for a in ["homopolymer", "alternating", "random", "block"] if path.name.lower().startswith(a)), "unspecified")
    return {"path": rel.as_posix(), "representation": representation,
            "dataset": dataset, "architecture": architecture}


def read_tables(root, args, diagnostics):
    tables = {}
    paths = sorted((root / "PSMILES").rglob("*.csv")) + sorted((root / "wPSMILES").rglob("*.csv"))
    for path in paths:
        if SUBSET.search(path.name):
            continue
        meta = get_meta(path, root)
        ds = meta["dataset"]
        if ds == "MD_300" and not args.include_md300:
            continue
        if ds not in {"MD_5000", "MD_300", "PolyMetriX"} and not args.include_electronic:
            continue
        df = pd.read_csv(path, low_memory=False)
        property_cols = [c for c in df.columns if c.lower() in PROP_LOOKUP]
        if len(property_cols) != 1:
            diagnostics.append({**meta, "status": "skipped", "reason": f"expected one target, got {property_cols}"})
            continue
        prop = PROP_LOOKUP[property_cols[0].lower()]
        df = df.copy()
        df["value"] = pd.to_numeric(df[property_cols[0]], errors="coerce")
        df = df.loc[np.isfinite(df["value"])].reset_index(drop=True)
        if "smiles" not in df.columns and "smiles_list" not in df.columns:
            diagnostics.append({**meta, "status": "skipped", "reason": "no smiles or smiles_list"})
            continue
        # Unique target/architecture/dataset per representation; never conflate MD sizes.
        key = (ds, meta["architecture"], prop, meta["representation"])
        if key in tables:
            raise ValueError(f"Multiple files for same key {key}: {path}")
        tables[key] = (df, meta)
        diagnostics.append({**meta, "status": "loaded", "property": prop, "valid_rows": len(df)})
    return tables


def raw_identity(row, arch, representation):
    """Identity based on component chemistry + order + ratio, not source file."""
    if "smiles_list" in row and pd.notna(row["smiles_list"]):
        monomers = parse_list(row["smiles_list"])
    else:
        monomers = [str(row.get("smiles", "")).strip()]
    canon = [canonical(s) for s in monomers]
    if not canon or any(x is None for x in canon):
        return None
    fractions = ratio(row.get("copolymer_ratio")) if "copolymer_ratio" in row else []
    # Unspecified copolymer ratios are intentionally not inferred.
    if fractions and len(fractions) != len(canon):
        return None
    return {"architecture": arch, "monomers": canon, "fractions": fractions}


def pair_tables(tables, args, diagnostics):
    samples = defaultdict(lambda: {"targets": defaultdict(list), "representations": {}, "metadata": {}})
    keys = sorted({k[:3] for k in tables})
    for ds, arch, prop in keys:
        p = tables.get((ds, arch, prop, "PSMILES"))
        w = tables.get((ds, arch, prop, "wPSMILES"))
        # The generation scripts use matching underlying source rows; their
        # independent deduplication may alter order/count. Pair ONLY after
        # strict label-array verification; otherwise keep one canonical source.
        paired = False
        if p and w and len(p[0]) == len(w[0]):
            paired = bool(np.array_equal(p[0]["value"].to_numpy(), w[0]["value"].to_numpy()))
        diagnostics.append({"dataset": ds, "architecture": arch, "property": prop,
                            "status": "pair_check", "paired_exact": paired,
                            "n_psmiles": len(p[0]) if p else 0,
                            "n_wpsmiles": len(w[0]) if w else 0})
        # Prefer PSMILES identity if available, otherwise wPSMILES only.
        primary = p or w
        if primary is None:
            continue
        frame, meta = primary
        accepted = 0
        for i, row in frame.iterrows():
            info = raw_identity(row, arch, meta["representation"])
            if info is None:
                continue
            accepted += 1
            identity = [ds, info]  # preserve simulation origin; grouping across datasets handled below
            row_id = stable_id(identity)
            sample = samples[row_id]
            sample["metadata"] = {"dataset": ds, "architecture": arch, "identity": info}
            sample["targets"][prop].append(float(row["value"]))
            if meta["representation"] == "PSMILES":
                sample["representations"]["psmiles"] = info["monomers"]
            else:
                sample["representations"]["wpsmiles"] = str(row.get("smiles", ""))
            if paired:
                sample["representations"]["wpsmiles"] = str(w[0].iloc[i].get("smiles", ""))
                sample["representations"]["psmiles"] = info["monomers"]
        diagnostics.append({"dataset": ds, "architecture": arch, "property": prop,
                            "status": "structure_parse", "input_rows": len(frame),
                            "accepted_rows": accepted, "excluded_rows": len(frame) - accepted,
                            "retained_fraction": accepted / len(frame) if len(frame) else None})
        if len(frame) and accepted == 0:
            raise ValueError(f"Zero parsable structures in {meta['path']}; check smiles_list/ratio format")
        # When pairing fails, emit no wPSMILES augmentation; prevents incorrect labels.
        if not paired and w is not None and p is not None:
            diagnostics.append({"dataset": ds, "architecture": arch, "property": prop,
                                "status": "unpaired_notice", "reason": "using PSMILES only; wPSMILES rows not assigned by position"})
    return samples


def stratified_group_split(rows, args):
    """One split per chemical identity, shared across datasets / target tasks."""
    groups = defaultdict(list)
    for idx, rec in enumerate(rows):
        # Group by chemistry/architecture across MD scales and external datasets.
        groups[rec["chemistry_group"]].append(idx)
    rng = np.random.default_rng(args.seed)
    group_keys = list(groups)
    rng.shuffle(group_keys)
    n = len(group_keys)
    n_train = int(round(n * args.train))
    n_val = int(round(n * args.val))
    partition = {key: "train" if i < n_train else "val" if i < n_train + n_val else "test"
                 for i, key in enumerate(group_keys)}
    for rec in rows:
        rec["split"] = partition[rec["chemistry_group"]]
    return {k: list(partition.values()).count(k) for k in ("train", "val", "test")}


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def plot_diagnostics(rows, order, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib absent: PNG skipped")
        return
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=150, constrained_layout=True)
    axes = axes.ravel()
    architecture = Counter(r["architecture"] for r in rows)
    source = Counter(r["source_dataset"] for r in rows)
    split = Counter(r["split"] for r in rows)
    prop = {p: sum(p in r["targets"] for r in rows) for p in order}
    panels = [
        ("A  Architecture", architecture, "#4E79A7"),
        ("B  Dataset source", source, "#59A14F"),
        ("C  Train / val / test", split, "#F28E2B"),
        ("D  Labeled structures per target", prop, "#B07AA1"),
    ]
    for ax, (title, values, color) in zip(axes[:4], panels):
        ax.bar(list(values), list(values.values()), color=color)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
    nprops = Counter(len(r["targets"]) for r in rows)
    axes[4].bar([str(k) for k in sorted(nprops)], [nprops[k] for k in sorted(nprops)], color="#76B7B2")
    axes[4].set_title("E  Properties per structure")
    nmonomers = Counter(len(r["monomers"]) for r in rows)
    axes[5].bar([str(k) for k in sorted(nmonomers)], [nmonomers[k] for k in sorted(nmonomers)], color="#E15759")
    axes[5].set_title("F  Monomer count per record")
    fig.suptitle("PolyBench26 Stage 0.2 | Dataset Generation", fontsize=17)
    fig.savefig(out / "0_2_dataset_panels.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    args = cli()
    if not np.isclose(args.train + args.val + args.test, 1.0) or min(args.train, args.val, args.test) <= 0:
        raise ValueError("Train/val/test fractions must be positive and sum to 1")
    root = dataset_path(args.repo)
    out = (args.out or root.parent / "stage0_2_outputs").resolve()
    if out == root or root in out.parents:
        raise ValueError("Output must be outside the Datasets source directory")
    out.mkdir(parents=True, exist_ok=True)
    diagnostics = []
    tables = read_tables(root, args, diagnostics)
    samples = pair_tables(tables, args, diagnostics)
    rows = []
    disagreements = []
    for uid, sample in samples.items():
        info = sample["metadata"]["identity"]
        chemistry_group = stable_id(info)
        targets = {}
        for prop, vals in sample["targets"].items():
            finite = np.asarray(vals, dtype=float)
            # Conflicting labels remain in report; never silently average them.
            if len(finite) > 1 and not np.allclose(finite, finite[0], rtol=1e-8, atol=1e-10):
                disagreements.append({"record_id": uid, "property": prop, "values": finite.tolist()[:30]})
                continue
            targets[prop] = float(finite[0])
        if not targets:
            continue
        rows.append({"record_id": uid, "chemistry_group": chemistry_group,
                     "source_dataset": sample["metadata"]["dataset"],
                     "architecture": info["architecture"], "monomers": info["monomers"],
                     "fractions": info["fractions"], "wpsmiles": sample["representations"].get("wpsmiles", ""),
                     "targets": targets})
    if args.max_records > 0:
        rng = np.random.default_rng(args.seed)
        chosen = set(rng.choice(sorted(set(x["chemistry_group"] for x in rows)),
                                size=min(args.max_records, len(set(x["chemistry_group"] for x in rows))), replace=False))
        rows = [x for x in rows if x["chemistry_group"] in chosen]
    counts = stratified_group_split(rows, args)
    order = [p for p in PROPS if any(p in rec["targets"] for rec in rows)]
    # One canonical table shared by Transformer and GNN. Missing values are null,
    # accompanied by explicit per-target supervision masks.
    table_rows = []
    for rec in rows:
        table_row = {k: rec[k] for k in ["record_id", "chemistry_group", "source_dataset", "architecture", "split"]}
        table_row.update({"monomers_json": json.dumps(rec["monomers"], ensure_ascii=False),
                          "fractions_json": json.dumps(rec["fractions"]), "wpsmiles": rec["wpsmiles"]})
        for p in order:
            table_row[p] = rec["targets"].get(p, np.nan)
            table_row[f"mask_{p}"] = int(p in rec["targets"])
        table_rows.append(table_row)
    master = pd.DataFrame(table_rows)
    master.to_csv(out / "0_2_master.csv", index=False, encoding="utf-8-sig")
    # Tokenizer input: monomer strings are kept separate with explicit metadata
    # instead of pretending multi-component systems are single SMILES.
    for split in ("train", "val", "test"):
        subset = [r for r in rows if r["split"] == split]
        with (out / f"0_2_transformer_{split}.jsonl").open("w", encoding="utf-8") as f:
            for rec in subset:
                f.write(json.dumps({"id": rec["record_id"], "architecture": rec["architecture"],
                                    "monomers": rec["monomers"], "fractions": rec["fractions"],
                                    "wpsmiles": rec["wpsmiles"] or None,
                                    "targets": {p: rec["targets"].get(p) for p in order},
                                    "mask": {p: int(p in rec["targets"]) for p in order}}, ensure_ascii=False) + "\n")
        if not args.no_graphs:
            graph_cache = {}
            with (out / f"0_2_gnn_{split}.jsonl").open("w", encoding="utf-8") as f:
                for rec in subset:
                    for smi in rec["monomers"]:
                        if smi not in graph_cache:
                            graph_cache[smi] = graph_of(smi)
                    if any(graph_cache[smi] is None for smi in rec["monomers"]):
                        continue
                    f.write(json.dumps({"id": rec["record_id"], "architecture": rec["architecture"],
                                        "monomer_graphs": [graph_cache[smi] for smi in rec["monomers"]],
                                        "fractions": rec["fractions"],
                                        "targets": {p: rec["targets"].get(p) for p in order},
                                        "mask": {p: int(p in rec["targets"]) for p in order}}, ensure_ascii=False) + "\n")
    pd.DataFrame(diagnostics).to_csv(out / "0_2_source_audit.csv", index=False, encoding="utf-8-sig")
    save_json(out / "0_2_conflicting_labels.json", disagreements)
    # No normalization learned from held-out data. Provide train-only reference
    # statistics; downstream trainer may use these without data leakage.
    train_frame = master.loc[master["split"] == "train"]
    stats = {}
    for p in order:
        values = pd.to_numeric(train_frame[p], errors="coerce").dropna()
        stats[p] = {"n_train": int(len(values)), "mean_train": float(values.mean()) if len(values) else None,
                    "std_train": float(values.std(ddof=0)) if len(values) else None,
                    "median_train": float(values.median()) if len(values) else None}
    save_json(out / "0_2_train_target_stats.json", stats)
    report = {"version": "0_2", "created_utc": datetime.now(timezone.utc).isoformat(),
              "source": str(root), "n_source_files": len(tables), "n_samples": len(rows),
              "n_unique_chemistry_groups": len(set(x["chemistry_group"] for x in rows)),
              "split_group_counts": counts,
              "split_row_counts": dict(Counter(x["split"] for x in rows)),
              "properties": order, "labeled_rows_per_property": {p: sum(p in x["targets"] for x in rows) for p in order},
              "architecture_counts": dict(Counter(x["architecture"] for x in rows)),
              "source_counts": dict(Counter(x["source_dataset"] for x in rows)),
              "n_label_conflicts_excluded": len(disagreements),
              "pairing_policy": "PSMILES to wPSMILES paired only if entire corresponding ordered property arrays agree exactly",
              "cautions": ["No invented BigSMILES", "Atom graphs are repeat-unit graphs, not polymer networks",
                           "Monomer composition ratios may be missing for alternating copolymers",
                           "No target scaling before splitting", "MD properties are simulation-derived",
                           "Experimental Tg and MD inputs may have distinct label domains",
                           "Group keys use architecture and canonical monomer structure; related scaffold leakage is still possible"],
              "rdkit_version": rdBase.rdkitVersion, "seed": args.seed}
    save_json(out / "0_2_report.json", report)
    plot_diagnostics(rows, order, out)
    print(f"[DONE] {len(rows):,} structures; splits={report['split_row_counts']}; targets={order}")
    print(f"[DONE] Outputs saved to {out}")


if __name__ == "__main__":
    main()
