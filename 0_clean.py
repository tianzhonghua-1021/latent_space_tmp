#!/usr/bin/env python3
r"""PolyBench26 Stage 0: reproducible, non-destructive CSV audit and cleaning.

Windows PowerShell example (from Dataset_construction_scripts):
    python "..\..\..\0_clean.py" --root ".." --write-clean

Recommended: place this script in the parent `polybench2026` directory and run:
    python "D:\TJU\Automatic experiment\meso_encoder\polybench2026\0_clean.py" --write-clean

Output: <root>/stage0_outputs/ (never changes the source repository).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from rdkit import Chem
    from rdkit import rdBase
except ImportError:
    Chem = None
    rdBase = None

PROPERTY_ALIASES = {
    "density": "density", "rg": "Rg", "cp": "Cp", "cv": "Cv",
    "refractive_index": "refractive_index", "tg_k": "Tg_K",
    "ea": "EA", "ip": "IP", "electron_aff": "electron_aff",
    "ionization_energy": "ionization_energy",
}
PROPERTY_UNITS = {
    "density": "source unit", "Rg": "source unit", "Cp": "source unit",
    "Cv": "source unit", "refractive_index": "dimensionless",
    "Tg_K": "K", "EA": "eV", "IP": "eV",
    "electron_aff": "source unit", "ionization_energy": "source unit",
}
SUBSET_RE = re.compile(r"_(300|1000|3000|10000)_(?:Cp|Cv|Rg|density|refractive_index|EA|IP)\.csv$", re.I)
NUMERIC_EPS = 1e-10


def args_parser():
    p = argparse.ArgumentParser(description="PolyBench26 CSV audit and optional clean export")
    p.add_argument("--root", type=Path, default=None, help="PolymerBenchmark2026 or its Datasets directory; autodetect if omitted")
    p.add_argument("--out", type=Path, default=None, help="Output directory (default: <repo>/stage0_outputs)")
    p.add_argument("--write-clean", action="store_true", help="Write normalized cleaned long-form CSV, never alter sources")
    p.add_argument("--max-rdkit", type=int, default=20000, help="Max unique PSMILES checked per file; 0 checks all")
    p.add_argument("--no-rdkit", action="store_true", help="Skip RDKit validity check")
    p.add_argument("--include-subsets", action="store_true", help="Include nested benchmark subsamples (normally exclude)")
    p.add_argument("--no-figures", action="store_true", help="Skip matplotlib figures")
    return p.parse_args()


def resolve_datasets(explicit: Path | None):
    candidates = []
    if explicit:
        candidates.extend([explicit, explicit / "Datasets"])
    here = Path(__file__).resolve().parent
    cwd = Path.cwd()
    for folder in (here, cwd, *cwd.parents, *here.parents):
        candidates.extend([folder / "PolymerBenchmark2026" / "Datasets", folder / "Datasets", folder])
    seen = set()
    for path in candidates:
        path = path.resolve()
        if path in seen:
            continue
        seen.add(path)
        if (path / "dataset_manifest.json").is_file() and (path / "PSMILES").is_dir():
            return path
    raise FileNotFoundError("Cannot find PolyBench26 Datasets. Pass --root with the full repo or Datasets path.")


def safe_str(value):
    if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
        return ""
    return str(value).strip()


def parse_monomers(value):
    if isinstance(value, (list, tuple)):
        return [safe_str(x) for x in value if safe_str(x)]
    s = safe_str(value)
    if not s:
        return []
    if s.startswith("["):
        try:
            result = ast.literal_eval(s)
            if isinstance(result, (list, tuple)):
                return [safe_str(x) for x in result if safe_str(x)]
        except (SyntaxError, ValueError):
            pass
    return [s]


def structure_key(row):
    """Conservative identity; never treat different architectures/ratios as equal."""
    arch = safe_str(row.get("architecture", "unknown"))
    if safe_str(row.get("smiles_list", "")):
        monomers = parse_monomers(row.get("smiles_list"))
        return json.dumps([arch, monomers, safe_str(row.get("copolymer_ratio", ""))], ensure_ascii=False)
    return json.dumps([arch, safe_str(row.get("smiles", ""))], ensure_ascii=False)


def infer_architecture(path, df):
    name = path.name.lower()
    for kind in ("homopolymer", "alternating", "random", "block"):
        if name.startswith(kind):
            return kind
    if "copolymer_architecture" in df.columns:
        return "from_column"
    return "unspecified"


def classify_file(path, root):
    rel = path.relative_to(root)
    pieces = rel.parts
    rep = pieces[0]
    dataset = pieces[1] if len(pieces) >= 2 else "unknown"
    scale = dataset if dataset in ("MD_300", "MD_5000") else "not_MD"
    return rep, dataset, scale, rel.as_posix()


def write_json(path, obj):
    def convert(x):
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, (datetime,)):
            return x.isoformat()
        raise TypeError(f"Not JSON serializable: {type(x)}")
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=convert, allow_nan=False), encoding="utf-8")


def rdkit_check(smiles_series, limit):
    if Chem is None:
        return {"status": "unavailable", "reason": "RDKit not installed"}
    unique = smiles_series.dropna().astype(str).str.strip().drop_duplicates()
    unique = unique[unique.ne("")]
    n = len(unique)
    if limit > 0 and n > limit:
        unique = unique.sample(n=limit, random_state=42)
    checked, valid, failed = len(unique), 0, []
    try:
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.error")
    except Exception:
        pass
    for s in unique:
        try:
            ok = Chem.MolFromSmiles(s) is not None
        except Exception:
            ok = False
        valid += bool(ok)
        if not ok and len(failed) < 8:
            failed.append(s[:140])
    return {"status": "sampled" if checked < n else "complete", "unique_total": n,
            "checked": checked, "valid": valid, "invalid": checked - valid,
            "valid_rate": round(valid / checked, 5) if checked else None,
            "examples_invalid": failed}


def audit_one(path, root, args, clean_rows):
    rep, dataset, scale, rel = classify_file(path, root)
    report = {"file": rel, "representation": rep, "dataset": dataset, "simulation_scale": scale}
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as e:
        report.update(status="read_error", error=str(e))
        return report
    report["status"] = "ok"
    report["rows"] = len(df)
    report["columns"] = list(df.columns)
    arch = infer_architecture(path, df)
    report["architecture"] = arch
    report["missing_by_column"] = {col: int(df[col].isna().sum()) for col in df.columns}
    report["duplicate_full_rows"] = int(df.duplicated().sum())
    prop_cols = [col for col in df.columns if col.lower() in PROPERTY_ALIASES]
    report["property_columns"] = prop_cols
    report["properties"] = {}
    for col in prop_cols:
        v = pd.to_numeric(df[col], errors="coerce")
        finite = v[np.isfinite(v)]
        report["properties"][col] = {
            "valid_numeric": len(finite), "missing_or_nonnumeric": len(v) - len(finite),
            "min": float(finite.min()) if len(finite) else None,
            "p01": float(finite.quantile(.01)) if len(finite) else None,
            "median": float(finite.median()) if len(finite) else None,
            "p99": float(finite.quantile(.99)) if len(finite) else None,
            "max": float(finite.max()) if len(finite) else None,
            "std": float(finite.std()) if len(finite) > 1 else None,
        }
    if "smiles" in df:
        s = df["smiles"].astype("string").str.strip()
        report["missing_structure"] = int(s.isna().sum() + s.eq("").sum())
        report["unique_structure_strings"] = int(s.nunique(dropna=True))
        report["duplicate_structure_strings"] = int(s.notna().sum() - s.nunique(dropna=True))
        if not args.no_rdkit and rep == "PSMILES":
            report["rdkit"] = rdkit_check(s, args.max_rdkit)
    elif "smiles_list" in df:
        s = df["smiles_list"].astype("string").str.strip()
        report["missing_structure"] = int(s.isna().sum() + s.eq("").sum())
        report["unique_structure_strings"] = int(s.nunique(dropna=True))
        report["rdkit"] = {"status": "not_applicable", "reason": "smiles_list is multi-component, not a single molecule"}
    else:
        report["missing_structure"] = len(df)
        report["warning"] = "No smiles/smiles_list column"
    if args.write_clean and prop_cols:
        base_cols = [c for c in ("smiles", "smiles_list", "copolymer_ratio", "copolymer_architecture") if c in df]
        for col in prop_cols:
            tmp = df[base_cols].copy()
            tmp["property_value"] = pd.to_numeric(df[col], errors="coerce")
            tmp = tmp[np.isfinite(tmp["property_value"])].copy()
            if not len(tmp):
                continue
            tmp["representation_type"] = rep
            tmp["source_dataset"] = dataset
            tmp["source_file"] = rel
            tmp["simulation_scale"] = scale
            tmp["architecture"] = tmp["copolymer_architecture"].astype(str) if "copolymer_architecture" in tmp else arch
            tmp["property_name"] = PROPERTY_ALIASES[col.lower()]
            tmp["property_unit"] = PROPERTY_UNITS.get(tmp["property_name"], "source unit")
            tmp["structure_key"] = tmp.apply(structure_key, axis=1)
            for c in ("smiles", "smiles_list", "copolymer_ratio", "copolymer_architecture"):
                if c not in tmp:
                    tmp[c] = ""
            clean_rows.append(tmp[["structure_key", "smiles", "smiles_list", "copolymer_ratio",
                                   "architecture", "representation_type", "source_dataset", "source_file",
                                   "simulation_scale", "property_name", "property_value", "property_unit"]])
    return report


def plot_panels(reports, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib unavailable; skipping PNG (pip install matplotlib)")
        return False
    data = [r for r in reports if r.get("status") == "ok"]
    if not data:
        return False
    fig, ax = plt.subplots(2, 3, figsize=(19, 10.5), dpi=150, constrained_layout=True)
    colors = {"PSMILES": "#3274A1", "wPSMILES": "#E1812C"}
    # A: total records per dataset / representation
    count = Counter()
    for r in data:
        count[(r["dataset"], r["representation"])] += r["rows"]
    keys = sorted({k[0] for k in count})
    x = np.arange(len(keys))
    for j, rep in enumerate(("PSMILES", "wPSMILES")):
        ax[0, 0].bar(x + (j - .5) * .36, [count[(k, rep)] for k in keys], width=.35, label=rep, color=colors[rep])
    ax[0, 0].set_xticks(x, keys, rotation=25, ha="right")
    ax[0, 0].set_title("A  Records by dataset and representation")
    ax[0, 0].set_ylabel("Rows (includes multiple property files)")
    ax[0, 0].legend(frameon=False)
    # B: property count, only one representation to avoid double counting
    pc = Counter()
    for r in data:
        if r["representation"] == "PSMILES":
            for k, v in r["properties"].items():
                pc[k] += v["valid_numeric"]
    ax[0, 1].barh(list(pc), list(pc.values()), color="#3B9C87")
    ax[0, 1].set_title("B  Labeled rows by property (PSMILES)")
    # C: architectures
    ac = Counter()
    for r in data:
        if r["representation"] == "PSMILES":
            ac[r["architecture"]] += r["rows"]
    ax[0, 2].bar(list(ac), list(ac.values()), color="#9575CD")
    ax[0, 2].tick_params(axis="x", rotation=25)
    ax[0, 2].set_title("C  Row count by architecture (PSMILES)")
    # D: missing rate
    mr = [(r["file"].split("/")[-1], sum(v["missing_or_nonnumeric"] for v in r["properties"].values()), sum(r["rows"] for _ in r["properties"])) for r in data if r["representation"] == "PSMILES" and r["properties"]]
    mr = sorted(mr, key=lambda t: t[1] / t[2] if t[2] else 0, reverse=True)[:12]
    ax[1, 0].barh([q[0] for q in mr][::-1], [q[1]/q[2] * 100 if q[2] else 0 for q in mr][::-1], color="#C66F6F")
    ax[1, 0].set_title("D  Missing/non-numeric labels (top 12)")
    ax[1, 0].set_xlabel("Percent")
    ax[1, 0].tick_params(axis="y", labelsize=8)
    # E: row duplicates
    dup = sorted([r for r in data if r["representation"] == "PSMILES"], key=lambda r: r.get("duplicate_full_rows", 0), reverse=True)[:10]
    ax[1, 1].barh([r["file"].split("/")[-1] for r in dup][::-1], [r.get("duplicate_full_rows", 0) for r in dup][::-1], color="#B78B43")
    ax[1, 1].set_title("E  Exact duplicate CSV rows (top 10)")
    ax[1, 1].tick_params(axis="y", labelsize=8)
    # F: RDKit success
    valid = [(r["file"].split("/")[-1], r["rdkit"]["valid_rate"] * 100) for r in data if r.get("rdkit", {}).get("valid_rate") is not None]
    valid = sorted(valid, key=lambda p: p[1])[:12]
    if valid:
        ax[1, 2].barh([v[0] for v in valid][::-1], [v[1] for v in valid][::-1], color="#5685B5")
        ax[1, 2].set_xlim(0, 100)
    ax[1, 2].set_title("F  RDKit parse success (lowest 12; sampled)")
    ax[1, 2].set_xlabel("Percent of checked unique strings")
    ax[1, 2].tick_params(axis="y", labelsize=8)
    fig.suptitle("PolyBench26 Stage 0 | Source CSV Audit", fontsize=17)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    args = args_parser()
    root = resolve_datasets(args.root)
    output = (args.out or (root.parent / "stage0_outputs")).resolve()
    if output == root or root in output.parents:
        raise ValueError("Output directory must be outside Datasets to avoid scanning generated files")
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted((root / "PSMILES").rglob("*.csv")) + sorted((root / "wPSMILES").rglob("*.csv"))
    if not args.include_subsets:
        paths = [p for p in paths if not SUBSET_RE.search(p.name)]
    print(f"[INFO] Source: {root}")
    print(f"[INFO] Scanning {len(paths)} CSVs; RDKit cap/file = {args.max_rdkit}")
    clean_rows, reports = [], []
    for i, path in enumerate(paths, 1):
        print(f"[{i:03d}/{len(paths):03d}] {path.relative_to(root)}", flush=True)
        reports.append(audit_one(path, root, args, clean_rows))
    overview = pd.DataFrame([{
        "file": r["file"], "status": r["status"], "representation": r["representation"],
        "dataset": r["dataset"], "simulation_scale": r["simulation_scale"],
        "architecture": r.get("architecture", ""), "rows": r.get("rows", 0),
        "property_columns": ";".join(r.get("property_columns", [])),
        "unique_structure_strings": r.get("unique_structure_strings", np.nan),
        "missing_structure": r.get("missing_structure", np.nan),
        "duplicate_full_rows": r.get("duplicate_full_rows", np.nan),
        "rdkit_rate": r.get("rdkit", {}).get("valid_rate", np.nan),
        "rdkit_checked": r.get("rdkit", {}).get("checked", 0),
    } for r in reports])
    overview.to_csv(output / "0_file_inventory.csv", index=False, encoding="utf-8-sig")
    property_summary = [{"file": r["file"], "representation": r["representation"], "architecture": r.get("architecture"), "property": p, **v}
                        for r in reports for p, v in r.get("properties", {}).items()]
    pd.DataFrame(property_summary).to_csv(output / "0_property_summary.csv", index=False, encoding="utf-8-sig")
    cleaned_summary = None
    if args.write_clean and clean_rows:
        long = pd.concat(clean_rows, ignore_index=True)
        before = len(long)
        # Only remove identical records; conflicting measurements remain for inspection.
        long = long.drop_duplicates(subset=["source_file", "structure_key", "property_name", "property_value"])
        long.to_csv(output / "0_clean_long.csv", index=False, encoding="utf-8-sig")
        # Join within the same dataset, simulation scale, architecture, representation.
        # Do not merge independently simulated conditions or experimental sources.
        grouped = long.groupby(["representation_type", "source_dataset", "simulation_scale", "architecture", "structure_key", "property_name"], dropna=False)["property_value"]
        conflicts = grouped.nunique().reset_index(name="n_distinct_values")
        conflicts = conflicts[conflicts.n_distinct_values > 1]
        conflicts.to_csv(output / "0_conflicting_labels.csv", index=False, encoding="utf-8-sig")
        coverage = long.groupby(["representation_type", "source_dataset", "simulation_scale", "architecture", "structure_key"], dropna=False)["property_name"].nunique().reset_index(name="n_properties")
        coverage.to_csv(output / "0_structure_coverage.csv", index=False, encoding="utf-8-sig")
        cleaned_summary = {"rows_before_exact_dedup": before, "rows_after_exact_dedup": len(long), "conflicting_structure_property_groups": len(conflicts), "unique_grouped_structures": len(coverage)}
    fig_ok = False
    if not args.no_figures:
        fig_ok = plot_panels(reports, output / "0_audit_panels.png")
    payload = {
        "script": "0_clean.py", "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(root), "output": str(output),
        "policy": {"no_source_mutation": True, "subsets_included": args.include_subsets,
                   "rdkit_max_unique_per_file": args.max_rdkit, "rdkit_version": rdBase.rdkitVersion if rdBase else None,
                   "important": "Counts of property records are not counts of unique polymer structures; PSMILES and wPSMILES are parallel representations. Units in MD output require source confirmation."},
        "n_files": len(paths), "n_errors": sum(r["status"] != "ok" for r in reports),
        "clean_export": cleaned_summary, "figure_created": fig_ok, "files": reports,
    }
    write_json(output / "0_audit.json", payload)
    print(f"\n[DONE] Outputs: {output}")
    print(f"[DONE] Files: {len(paths)}; read errors: {payload['n_errors']}")
    if cleaned_summary:
        print(f"[DONE] Clean long records: {cleaned_summary['rows_after_exact_dedup']:,}")
    if payload["n_errors"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
