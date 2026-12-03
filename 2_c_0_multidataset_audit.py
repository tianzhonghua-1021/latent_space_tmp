#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 2C.0 | BCPs + SEM self-assembly + electrospinning data audit.

Read-only: exactly ONE comprehensive JSON and ONE 3x3 PNG; no CSV/weights.
It audits provenance, units, target coverage, potential leakage, and a
MANUAL-REVIEW polymer-name -> PSMILES *candidate* dictionary. It never
silently pretends a polymer name identifies a unique chemical structure.

PowerShell (all inputs reside in D:\TJU\Automatic experiment\meso_encoder):
  conda activate polybench26
  python .\2_c_0_multidataset_audit.py
  python .\2_c_0_multidataset_audit.py --data-dir "D:\TJU\Automatic experiment\meso_encoder"

Dependencies: pandas, numpy, matplotlib, openpyxl; rdkit optional for
candidate SMILES validation. The standard polybench26 environment has them.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from rdkit import Chem
except ImportError:
    Chem = None


HERE = Path(__file__).resolve().parent
# All examples are *candidate repeat-unit PSMILES*, not polymer identity proofs.
# Unknown/chemically ambiguous polymers must be assigned by a human.
REPEAT_UNIT_CANDIDATES = {
    "PS": "*CC(*)c1ccccc1",
    "PMMA": "*CC(*)(C)C(=O)OC",
    "PVDF": "*CC(F)(F)*",
    "PVA": "*CC(*)O",
    "PAN": "*CC(*)C#N",
    "PVP": "*CC(*)N1CCCC1=O",
}
NAME_ALIASES = {"PS (POLYSTYRENE)": "PS", "PMMA": "PMMA", "PS": "PS",
                "PVDF": "PVDF", "PVA": "PVA", "PAN": "PAN", "PVP": "PVP"}

DATASET_FILES = {
    "BCPs": {"patterns": ["BCPs.xlsx", "BCPs*.xlsx"], "format": "xlsx"},
    "SelfAssembly": {"patterns": ["Enabling data-driven design of block copolymer self-assembly*.csv", "*block copolymer self-assembly*.csv"], "format": "semicolon_csv"},
    "SpinDB": {"patterns": ["Cogni-e-SpinDB*.csv", "*SpinDB*.csv"], "format": "comma_csv"},
}

SELF_TARGETS = ["wfft_Period_nm", "correlation_length_nm", "LER_sigma_avg_nm",
                "LWR_sigma_avg_nm", "Defect_Density_um", "opa_Hermans"]
SPIN_TARGETS = ["fiber_diameter_nm", "fiber_diameter_variation_nm", "was_formation_stable"]
BCP_PROCESSES = ["f1", "f2", "Mn", "T"]
SELF_PROCESSES = ["Molecular_weight_A_g_over_mol", "Molecular_weight_B_g_over_mol",
                  "BCP_Solvent", "BCP_Thickness_nm", "BCP_Process_Type",
                  "BCP_Annealing_Temperature_C", "BCP_Annealing_Time_s",
                  "Neat_or_Blend", "RCP_Grafting_Temperature_C"]
SPIN_PROCESSES = ["solution_concentration", "solution_concentration_unit", "solvent(s)",
                  "rotation_speed_rpm", "voltage_kv", "flow_rate_ml/h",
                  "tip_collector_distance_cm", "temperature_c", "humidity_%",
                  "needle_type", "collector_type"]


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--bcp", type=Path, default=None)
    p.add_argument("--self-assembly", type=Path, default=None)
    p.add_argument("--spindb", type=Path, default=None)
    p.add_argument("--bcp-sheet", default="diblock")
    p.add_argument("--bcp-header-row", type=int, default=1)
    p.add_argument("--output", type=Path, default=HERE / "stage2c_0_outputs")
    return p.parse_args()


def locate_file(kind, user_path, data_dir):
    if user_path is not None:
        p = user_path.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    folders = [data_dir, HERE, HERE.parent, Path.cwd()]
    for folder in folders:
        if folder is None or not folder.is_dir():
            continue
        for pattern in DATASET_FILES[kind]["patterns"]:
            options = sorted(p for p in folder.glob(pattern) if p.is_file() and not p.name.startswith("~$"))
            if options:
                return options[0].resolve()
    raise FileNotFoundError(f"Cannot find {kind}; pass its --path option or --data-dir")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1024*1024), b""):
            h.update(c)
    return h.hexdigest()


def clean_json(v):
    if isinstance(v, dict): return {str(k): clean_json(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)): return [clean_json(x) for x in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return clean_json(float(v))
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, float) and not np.isfinite(v): return None
    if pd.isna(v): return None
    return v


def norm_text(value):
    if pd.isna(value): return "<MISSING>"
    return re.sub(r"\s+", " ", str(value).strip()).upper() or "<MISSING>"


def is_present(col):
    s = col.astype("string").str.strip()
    return col.notna() & s.ne("").fillna(False) & ~s.str.upper().isin(["N/A", "NA", "NULL", "NONE"]).fillna(False)


def numeric_profile(df, col):
    if col not in df: return {"available": False}
    v = pd.to_numeric(df[col], errors="coerce")
    arr = v[np.isfinite(v)]
    return {"available": True, "non_null_numeric": int(len(arr)),
            "fraction": float(len(arr)/max(len(df), 1)),
            "min": float(arr.min()) if len(arr) else None,
            "p10": float(arr.quantile(.1)) if len(arr) else None,
            "median": float(arr.median()) if len(arr) else None,
            "p90": float(arr.quantile(.9)) if len(arr) else None,
            "max": float(arr.max()) if len(arr) else None,
            "non_positive": int((arr <= 0).sum())}


def column_profile(df, col):
    if col not in df: return {"available": False}
    present = is_present(df[col])
    return {"available": True, "non_missing": int(present.sum()),
            "fraction": float(present.mean()),
            "unique_non_missing": int(df.loc[present, col].nunique(dropna=True))}


def duplicates_profile(df, columns):
    cols = [x for x in columns if x in df]
    if not cols: return {"columns": [], "unique": None, "duplicates": None}
    subset = df[cols].copy()
    for c in cols:
        if subset[c].dtype == object:
            subset[c] = subset[c].map(norm_text)
    return {"columns": cols, "unique": int(len(subset.drop_duplicates())),
            "duplicates": int(subset.duplicated().sum()),
            "duplicate_fraction": float(subset.duplicated().mean())}


def mapping_for_name(raw, source):
    original = norm_text(raw)
    normalized = NAME_ALIASES.get(original, original)
    candidate = REPEAT_UNIT_CANDIDATES.get(normalized)
    valid = None
    if candidate is not None and Chem is not None:
        mol = Chem.MolFromSmiles(candidate)
        valid = bool(mol is not None and sum(a.GetAtomicNum() == 0 for a in mol.GetAtoms()) == 2)
    if candidate is None:
        if "-R-" in original or "-R" in original or "RANDOM" in original:
            issue = "random_copolymer_composition_and_connectivity_missing"
        elif original in {"NO", "0", "<MISSING>"}:
            issue = "no_polymer_or_missing"
        else:
            issue = "manual_chemistry_mapping_required"
    else:
        issue = "nominal_repeat_unit_only; stereochemistry, endgroups, grades and molecular-weight distribution unknown"
    return {"source_dataset": source, "original_name": original,
            "standard_name": normalized, "psmiles_candidate": candidate,
            "rdkit_parseable": valid, "mapping_status": "candidate_needs_manual_review" if candidate else "unmapped",
            "issue": issue, "approved_for_training": False}


def mapping_inventory(df, cols, source):
    table = []
    for col in cols:
        if col not in df: continue
        counts = Counter(norm_text(x) for x in df[col])
        for name, freq in counts.most_common():
            entry = mapping_for_name(name, source)
            entry.update({"column": col, "rows": int(freq)})
            table.append(entry)
    return table


def base_profile(df, source, path):
    return {"source": source, "file": str(path), "sha256": sha256(path),
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "columns": df.columns.tolist(),
            "exact_row_duplicates": int(df.duplicated().sum()),
            "missingness_fraction_all_columns": {
                c: round(float(1-is_present(df[c]).mean()), 6) for c in df.columns
            }}


def audit_bcp(df, path):
    need = ["BigSMILES", "phase1", "f1", "f2", "Mn", "T"]
    absent = [c for c in need if c not in df]
    if absent: raise ValueError(f"BCPs missing {absent}; check --bcp-sheet and --bcp-header-row")
    x = base_profile(df, "BCPs", path)
    x["grain"] = "one literature condition/phase observation; repeated BigSMILES are expected"
    x["identifiers"] = {"unique_bigsmiles": int(df.BigSMILES.nunique(dropna=True)),
                        "unique_doi": int(df.DOI.nunique(dropna=True)) if "DOI" in df else None}
    x["target"] = {"phase1": column_profile(df, "phase1"),
                   "counts": dict(Counter(df.phase1.fillna("<MISSING>").astype(str).str.lower().str.strip()))}
    x["process_variables"] = {c: numeric_profile(df, c) for c in BCP_PROCESSES}
    f1 = pd.to_numeric(df.f1, errors="coerce")
    f2 = pd.to_numeric(df.f2, errors="coerce")
    both = f1.notna() & f2.notna()
    x["composition"] = {"valid_pairs": int(both.sum()),
                        "abs_f1_plus_f2_minus_1_above_0p05": int(((f1[both]+f2[both]-1).abs()>.05).sum())}
    x["duplicate_condition_proxy"] = duplicates_profile(df, ["BigSMILES", "f1", "f2", "Mn", "T", "phase1"])
    x["flags"] = ["Chemical group-disjoint splitting needed; rows sharing BigSMILES are not independent",
                  "Only phase1 is an observed target; exclude phase_method and source/post-outcome metadata from predictors"]
    return x


def audit_self(df, path):
    need = ["Polymer_A", "Polymer_B", "Sample_name", "wfft_Period_nm", "BCP_Annealing_Temperature_C"]
    missing = [x for x in need if x not in df]
    if missing: raise ValueError(f"Self-assembly schema missing {missing}; ensure delimiter is semicolon")
    x = base_profile(df, "SelfAssembly", path)
    x["grain"] = "one SEM/image-analysis record; multiple images per sample and preparation"
    x["identifiers"] = {"unique_sample_name": int(df.Sample_name.nunique(dropna=True)),
                        "unique_image": int(df.Image.nunique(dropna=True)) if "Image" in df else None,
                        "unique_system": int(df.System.nunique(dropna=True)) if "System" in df else None}
    x["polymer_pairs"] = [{"polymer_A": str(a), "polymer_B": str(b), "rows": int(n)}
                          for (a, b), n in df.groupby(["Polymer_A", "Polymer_B"], dropna=False).size().items()]
    x["name_mapping_audit"] = mapping_inventory(df, ["Polymer_A", "Polymer_B", "Polymer_C",
                                                   "Homopolymer_A", "Homopolymer_B", "RCP_A", "RCP_B"], "SelfAssembly")
    x["targets"] = {c: numeric_profile(df, c) for c in SELF_TARGETS}
    x["process_variables"] = {c: column_profile(df, c) for c in SELF_PROCESSES}
    x["morphology"] = {"Morphology": dict(Counter(df.Morphology.fillna("<MISSING>").astype(str))) if "Morphology" in df else {},
                       "Orientation": dict(Counter(df.Orientation.fillna("<MISSING>").astype(str))) if "Orientation" in df else {}}
    config = ["Sample_name", "Polymer_A", "Polymer_B", "Molecular_weight_A_g_over_mol",
              "Molecular_weight_B_g_over_mol", "BCP_Solvent", "BCP_Thickness_nm",
              "BCP_Process_Type", "BCP_Annealing_Temperature_C", "BCP_Annealing_Time_s"]
    x["repeat_image_and_condition_risk"] = {"sample_name": duplicates_profile(df, ["Sample_name"]),
                                             "preparation_proxy": duplicates_profile(df, config),
                                             "without_thickness": duplicates_profile(df, [c for c in config if c != "BCP_Thickness_nm"])}
    x["potential_image_target_leakage_columns"] = [c for c in ["Image", "Image_Name", "SEM", "l0", "sl0", "d", "sd",
        "brightness", "contrast", "nm_over_pixel", "InvResolution", "Width_final", "Height_final", "opa_Hermans",
        "correlation_length_nm", "Defect_Density_um", "LER_sigma_avg_nm", "LWR_sigma_avg_nm"] if c in df]
    x["flags"] = ["Do not split images from one sample/preparation between training and test",
                  "Morphology is nearly constant on labeled rows; use morphology regression targets instead",
                  "Do not feed image-derived measurements into a process-to-morphology prediction model",
                  "PS-PMMA dominance limits chemical diversity; verify system/source stratification",
                  "Some numeric target tails are extreme; flag for physical/unit review, do not silently delete"]
    return x


def audit_spin(df, path):
    need = ["polymer(s)", "doi", "fiber_diameter_nm", "voltage_kv", "flow_rate_ml/h"]
    absent = [x for x in need if x not in df]
    if absent: raise ValueError(f"SpinDB missing {absent}")
    x = base_profile(df, "SpinDB", path)
    x["grain"] = "one electrospinning literature experiment; multiple records per article/polymer"
    x["identifiers"] = {"unique_doi": int(df.doi.nunique(dropna=True)),
                        "unique_polymer_names": int(df["polymer(s)"].nunique(dropna=True))}
    x["polymer_name_counts"] = dict(Counter(df["polymer(s)"].fillna("<MISSING>").astype(str)))
    x["name_mapping_audit"] = mapping_inventory(df, ["polymer(s)"], "SpinDB")
    x["targets"] = {c: (numeric_profile(df, c) if c != "was_formation_stable" else
                        {"coverage": column_profile(df, c), "counts": dict(Counter(df[c].fillna("<MISSING>").astype(str)))})
                    for c in SPIN_TARGETS}
    x["process_variables"] = {c: column_profile(df, c) for c in SPIN_PROCESSES}
    input_cols = [c for c in ["doi", "polymer(s)", *SPIN_PROCESSES] if c in df]
    x["experiment_repeat_risk"] = {"exact_input_proxy": duplicates_profile(df, input_cols),
                                  "doi": duplicates_profile(df, ["doi"])}
    x["concentration_units"] = dict(Counter(df.solution_concentration_unit.fillna("<MISSING>").astype(str))) if "solution_concentration_unit" in df else {}
    x["flags"] = ["DOI-disjoint evaluation is important; also test polymer-disjoint transfer",
                  "Different concentration units (wt%, w/v%) cannot be treated as identical numbers",
                  "Solvent mixture representations must retain components and ratios",
                  "Polymer abbreviations may hide stereochemistry, molecular weight, grade, and composition"]
    return x


def figure(audits, out):
    a, b, c = audits["BCPs"], audits["SelfAssembly"], audits["SpinDB"]
    fig, ax = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    x = ax.ravel()
    fig.suptitle("Stage 2C.0 | Three-dataset downstream readiness audit", fontsize=19)
    labels = ["BCPs", "SelfAssembly", "SpinDB"]
    count = [audits[k]["shape"]["rows"] for k in labels]
    x[0].bar(labels, count, color=["#41899e", "#73a79a", "#d59d55"])
    x[0].set_title("A | Raw observations")

    nuniq = [a["identifiers"]["unique_bigsmiles"], b["identifiers"]["unique_sample_name"], c["identifiers"]["unique_doi"]]
    x[1].bar(labels, nuniq, color="#8c9dbb")
    x[1].set_title("B | Independent-identity proxies (not same grain)")
    for lab, v in zip(labels, nuniq):
        x[1].annotate(str(v), (lab, v), xytext=(0, 5), textcoords="offset points", ha="center")

    targets = ["phase1", *SELF_TARGETS[:4], "fiber_diameter_nm"]
    coverage = [a["target"]["phase1"]["fraction"],
                *[b["targets"][z]["fraction"] for z in SELF_TARGETS[:4]],
                c["targets"]["fiber_diameter_nm"]["fraction"]]
    x[2].bar(range(len(targets)), coverage, color="#58a499")
    x[2].set_xticks(range(len(targets)), targets, rotation=35, ha="right", fontsize=9)
    x[2].set_ylim(0, 1.05)
    x[2].set_title("C | Main target coverage")

    phase = Counter(a["target"]["counts"])
    top = phase.most_common(8)
    x[3].bar(range(len(top)), [v for _,v in top], color="#d59d55")
    x[3].set_xticks(range(len(top)), [k for k,_ in top], rotation=35, ha="right")
    x[3].set_title("D | BCP phase imbalance")

    names = b["polymer_pairs"]
    x[4].barh(range(len(names)), [v["rows"] for v in names], color="#9d85ad")
    x[4].set_yticks(range(len(names)), [f"{z['polymer_A'][:8]} / {z['polymer_B'][:15]}" for z in names])
    x[4].set_title("E | Self-assembly polymer-pair diversity")

    fields = ["wfft_Period_nm", "correlation_length_nm", "LER_sigma_avg_nm", "Defect_Density_um"]
    x[5].bar(range(len(fields)), [b["targets"][q]["median"] for q in fields], color="#6b9c89")
    x[5].set_xticks(range(len(fields)), fields, rotation=25, ha="right")
    x[5].set_yscale("log")
    x[5].set_title("F | Self-assembly target medians (log; differing units)")

    spin_polymers = Counter(c["polymer_name_counts"]).most_common(9)
    x[6].bar(range(len(spin_polymers)), [v for _,v in spin_polymers], color="#599fbb")
    x[6].set_xticks(range(len(spin_polymers)), [k for k,_ in spin_polymers], rotation=30, ha="right")
    x[6].set_title("G | Electrospinning polymer coverage")

    proc_fields = ["solution_concentration", "rotation_speed_rpm", "voltage_kv", "flow_rate_ml/h", "temperature_c", "humidity_%"]
    x[7].bar(range(len(proc_fields)), [c["process_variables"][k]["fraction"] for k in proc_fields], color="#c48c74")
    x[7].set_xticks(range(len(proc_fields)), proc_fields, rotation=30, ha="right", fontsize=9)
    x[7].set_ylim(0, 1.05)
    x[7].set_title("H | Electrospinning process-variable completeness")

    groups = [a["duplicate_condition_proxy"]["unique"], b["repeat_image_and_condition_risk"]["preparation_proxy"]["unique"], c["experiment_repeat_risk"]["exact_input_proxy"]["unique"]]
    x[8].bar(labels, groups, color="#94a46f")
    x[8].set_title("I | Distinct input configurations (different grain)")
    for q in x: q.grid(axis="y", alpha=.15)
    fig.savefig(out, dpi=175, bbox_inches="tight")
    plt.close(fig)


def main():
    arg = args()
    data_dir = arg.data_dir.expanduser().resolve() if arg.data_dir else None
    paths = {"BCPs": locate_file("BCPs", arg.bcp, data_dir),
             "SelfAssembly": locate_file("SelfAssembly", arg.self_assembly, data_dir),
             "SpinDB": locate_file("SpinDB", arg.spindb, data_dir)}
    out = arg.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_file = out / "2_c_0_multidataset_audit.json"
    plot_file = out / "2_c_0_multidataset_audit.png"
    data = {"BCPs": pd.read_excel(paths["BCPs"], sheet_name=arg.bcp_sheet, header=arg.bcp_header_row),
            "SelfAssembly": pd.read_csv(paths["SelfAssembly"], sep=";", low_memory=False),
            "SpinDB": pd.read_csv(paths["SpinDB"], sep=",", low_memory=False)}
    for k in data:
        data[k].columns = data[k].columns.map(lambda c: str(c).strip())
        print(f"[DATA] {k}: {data[k].shape} from {paths[k]}", flush=True)
    audits = {"BCPs": audit_bcp(data["BCPs"], paths["BCPs"]),
              "SelfAssembly": audit_self(data["SelfAssembly"], paths["SelfAssembly"]),
              "SpinDB": audit_spin(data["SpinDB"], paths["SpinDB"])}

    # One canonical review list; no unapproved mapping is treated as ground truth.
    names = {"SelfAssembly": ["Polymer_A", "Polymer_B", "Polymer_C"], "SpinDB": ["polymer(s)"]}
    review = []
    for name, cols in names.items():
        review.extend(mapping_inventory(data[name], cols, name))
    report = {
        "stage": "2C.0_multidataset_audit",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": audits,
        "polymer_mapping_review": review,
        "mapping_policy": {"automatic_final_mapping_approved": False,
                           "rdkit_available": Chem is not None,
                           "guidance": "Each candidate requires manual chemistry validation. Do not map unknown names to arbitrary guessed PSMILES.",
                           "modeling": "BCPs BigSMILES hierarchical block adapter; self-assembly block components; electrospinning homopolymer/blend membership."},
        "downstream_targets": {"BCPs": {"type": "classification", "targets": ["phase1"]},
                               "SelfAssembly": {"type": "multitask_regression", "targets": SELF_TARGETS[:5]},
                               "SpinDB": {"type": "regression_optional_classification", "targets": ["fiber_diameter_nm", "was_formation_stable"]}},
        "split_recommendations": {
            "BCPs": "chemical structure-disjoint; report per-phase group support",
            "SelfAssembly": "all images of same Sample_name and matched preparation in one fold; compare System holdout",
            "SpinDB": "DOI-disjoint primary; polymer-name-disjoint stress test",
        },
        "red_flags": [
            "Image-derived SEM/FFT/defect quantities are outcomes, not permissible inputs for process-to-morphology prediction.",
            "Self-assembly has strongly limited polymer chemistry; the many image rows do not imply many independent polymers or conditions.",
            "Electrospinning and BCP self-assembly are different physical processes; shared polymer encoder does not imply shared identical process encoder.",
            "Polymer names are ambiguous; structure mapping candidates must be approved before training.",
            "Mixtures, random copolymers, and polymer grades cannot be replaced by one invented repeat unit.",
            "Do not merge unlike targets into one scalar; use task-specific heads and dataset-specific missing-label masks.",
        ],
        "outputs": {"json": report_file.name, "png": plot_file.name},
    }
    figure(audits, plot_file)
    report_file.write_text(json.dumps(clean_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[DONE] {report_file}\n[DONE] {plot_file}", flush=True)


if __name__ == "__main__":
    main()
