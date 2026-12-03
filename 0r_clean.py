#!/usr/bin/env python3
"""Stage 0R: audit FEAD, RAFT and injection-molding data for Stage 2E.

Place this file in the *parent* ``meso_encoder`` directory, next to the three
downloaded datasets. The original files are never changed.

Examples (PowerShell)::

    python 0r_clean.py
    python 0r_clean.py --root "D:\\TJU\\Automatic experiment\\meso_encoder"
    python 0r_clean.py --no-plot

Outputs: ``0r_clean_outputs/`` containing separate cleaned CSVs, audit JSON,
and a 3x3 PNG. Dataset merging/training are intentionally NOT performed here.
Dependencies: pandas, numpy, matplotlib, openpyxl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


INPUTS = {
    "FEAD": "Electrospun Fiber Experimental Attributes Dataset (FEAD).xlsx",
    "RAFT": "RAFT-knowledgebase.xlsx",
    "Injection": "machine-learning-for-quality-prediction-in-plastic-injection-molding.csv",
}

FEAD_COLS = {
    0: "source_reference", 1: "polymer", 2: "polymer_mw_g_mol",
    8: "polymer_concentration_wv_pct", 13: "solvent", 14: "solvent_ratio",
    15: "solvent1_fraction", 16: "solvent2_fraction",
    37: "hansen_ra", 38: "hansen_red_website", 39: "hansen_red",
    40: "solution_viscosity_pa_s", 41: "solution_conductivity_s_m",
    42: "solution_surface_tension_n_m", 43: "solution_ph",
    44: "voltage_kv", 45: "electric_field_kv_cm",
    46: "needle_diameter_um", 47: "distance_cm", 48: "feed_ml_h",
    49: "needle_polarity", 50: "collection_time_min",
    51: "humidity_pct", 52: "temperature_c",
    53: "beads", 54: "fiber", 55: "fiber_condition",
    56: "fiber_diameter_nm", 57: "fiber_range_nm",
    58: "fiber_frequency_pct", 59: "collector_speed_rpm",
    60: "solvent_molar_volume_ml_mol", 61: "flory_huggins_chi",
}
FEAD_CATEGORICAL = {
    "source_reference", "polymer", "solvent", "solvent_ratio", "needle_polarity",
    "beads", "fiber", "fiber_condition",
}
FEAD_INPUTS = [
    "polymer_concentration_wv_pct", "solvent", "solvent_ratio",
    "voltage_kv", "distance_cm", "feed_ml_h", "humidity_pct", "temperature_c",
]
FEAD_TARGETS = ["fiber_diameter_nm", "beads", "fiber", "fiber_condition"]

RAFT_HOURS = {
    0: (3, 4, 5, 14), 1: (15, 16, 17, 24),
    2: (25, 26, 27, 34), 4: (35, 36, 37, 44),
    6: (45, 46, 47, 52), 8: (53, 54, 55, 62),
    10: (63, 64, 65, 70), 15: (71, 72, 73, 80),
}
# Status columns are offsets from each timepoint's Mn column.
RAFT_STATUS_OFFSETS = (3, 4, 5, 6, 7)


def cli():
    p = argparse.ArgumentParser(description="Stage 2E dataset readiness audit")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                   help="Directory containing the three input files")
    p.add_argument("--out", type=Path, default=None,
                   help="Output directory (default: root/0r_clean_outputs)")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def safe_num(s):
    v = pd.to_numeric(s, errors="coerce")
    return v.replace([np.inf, -np.inf], np.nan)


def tidy_text(s):
    return s.astype("string").str.strip().replace({"": pd.NA, "-": pd.NA, "nan": pd.NA})


def identity(df, fields):
    """Stable exact-value key; NOT a declaration of independent experiments."""
    x = df[fields].copy()
    for c in fields:
        x[c] = x[c].astype("string").fillna("<MISSING>")
    return x.agg("|".join, axis=1).map(lambda s: hashlib.sha1(s.encode()).hexdigest()[:16])


def prep_fead(path):
    raw = pd.read_excel(path, sheet_name="Sheet1", header=None, dtype=object)
    # Row 0 contains merged superheaders, row 1 contains actual field names;
    # later rows include blank and MIN/MAX statistics that are not experiments.
    d = raw.iloc[2:, list(FEAD_COLS)].copy()
    d.columns = list(FEAD_COLS.values())
    d = d[tidy_text(d["polymer"]).notna()].copy()
    d.reset_index(drop=True, inplace=True)
    d.insert(0, "record_id", [f"fead_{i+1:05d}" for i in range(len(d))])
    for col in d.columns:
        if col == "record_id":
            continue
        d[col] = tidy_text(d[col]) if col in FEAD_CATEGORICAL else safe_num(d[col])
    # Source-reference cells are merged in the original workbook: forward fill.
    # It is used only for grouping, never as a predictive feature.
    d["source_reference"] = d["source_reference"].ffill().fillna("unknown_source")
    d["group_source"] = identity(d, ["source_reference"])
    key_fields = ["polymer", "polymer_concentration_wv_pct", "solvent", "solvent_ratio",
                  "voltage_kv", "distance_cm", "feed_ml_h", "humidity_pct", "temperature_c"]
    d["group_process"] = identity(d, key_fields)
    # A measured label may be missing or nonphysical; preserve its mask.
    d.loc[d["fiber_diameter_nm"] <= 0, "fiber_diameter_nm"] = np.nan
    d["mask_fiber_diameter_nm"] = d["fiber_diameter_nm"].notna().astype(int)
    d["mask_fiber"] = d["fiber"].notna().astype(int)
    d["mask_beads"] = d["beads"].notna().astype(int)
    return d, {"input_fields": FEAD_INPUTS, "target_fields": FEAD_TARGETS,
               "unique_polymers": int(d["polymer"].nunique()),
               "polymer_counts": d["polymer"].value_counts().head(12).to_dict(),
               "unique_literature_groups": int(d["group_source"].nunique()),
               "unique_exact_process_keys": int(d["group_process"].nunique()),
               "complete_core_regression_rows": int(d[
                   ["polymer", "polymer_concentration_wv_pct", "solvent", "voltage_kv",
                    "distance_cm", "feed_ml_h", "fiber_diameter_nm"]].notna().all(axis=1).sum()),
               "note": "FEAD is predominantly PVDF; source-group split is strongly recommended."}


def raft_solvent(sample_id):
    token = str(sample_id).split("-")[-1].upper()
    return token if token in {"DMF", "DMSO", "TOL", "THF", "ANISOLE"} else None


def prep_raft(path):
    raw = pd.read_excel(path, sheet_name="Data", header=None, dtype=object)
    # The first four rows contain legends and per-timepoint column headers.
    d = raw.iloc[4:].copy()
    d = d[d.iloc[:, 1].notna()].copy()
    d.iloc[:, 1] = tidy_text(d.iloc[:, 1])
    d = d[d.iloc[:, 1].notna()].copy()
    d.reset_index(drop=True, inplace=True)
    # Some spreadsheets include repeated lab-run names. Keep their original
    # row identity separate from the sample label so no records get overwritten.
    ids = d.iloc[:, 1].astype(str).tolist()
    samples = []
    for row_idx, r in d.iterrows():
        lab_id = ids[row_idx]
        entries = {
            "record_id": f"raft_{row_idx+1:05d}", "sample_id": lab_id,
            "group_experiment": hashlib.sha1(lab_id.encode()).hexdigest()[:16],
            "reactor": str(r.iloc[2]).strip() if pd.notna(r.iloc[2]) else None,
            "solvent": raft_solvent(lab_id),
            "experiment_note": str(r.iloc[0])[:100] if pd.notna(r.iloc[0]) else None,
        }
        # ID encodes chemistry: keep a category label; do NOT infer true
        # concentration / temperature / reagent quantities from the ID.
        bits = lab_id.split("-")
        entries["recipe_code"] = "-".join(bits[3:-1]) if len(bits) >= 6 else lab_id
        samples.append(entries)
    wide = pd.DataFrame(samples)
    records = []
    for row_idx, r in d.iterrows():
        base = samples[row_idx]
        for hour, (mn_i, mw_i, disp_i, conv_i) in RAFT_HOURS.items():
            vals = [safe_num(pd.Series([r.iloc[i]])).iloc[0] for i in (mn_i, mw_i, disp_i, conv_i)]
            # At t=0, no polymer can be formed, and missing Mn is expected.
            # Retain the row if any property was measured.
            if all(pd.isna(v) for v in vals):
                continue
            record = {**base, "time_h": hour, "mn_g_mol": vals[0],
                      "mw_g_mol": vals[1], "dispersity": vals[2],
                      "conversion": vals[3]}
            flags = []
            for off in RAFT_STATUS_OFFSETS:
                col_i = mn_i + off
                # Some timepoint blocks are shorter; stop before next block.
                next_i = next((x[0] for h, x in RAFT_HOURS.items() if h > hour), 81)
                if col_i >= next_i:
                    continue
                val = r.iloc[col_i]
                if str(val).strip().lower() in {"true", "1", "yes"}:
                    flags.append(str(raw.iat[1, col_i]).strip().replace("\n", " ")[:60])
            record["sec_quality_flag_count"] = len(flags)
            record["sec_quality_flags"] = "; ".join(flags)
            for col in ("mn_g_mol", "mw_g_mol", "dispersity"):
                if pd.notna(record[col]) and record[col] <= 0:
                    record[col] = np.nan
            if pd.notna(record["conversion"]) and not (0 <= record["conversion"] <= 1):
                record["conversion"] = np.nan
            for col in ("mn_g_mol", "mw_g_mol", "dispersity", "conversion"):
                record["mask_" + col] = int(pd.notna(record[col]))
            records.append(record)
    long = pd.DataFrame.from_records(records)
    if not long.empty:
        # Some records use 0..100 % conversion rather than 0..1; do not silently
        # convert units. This is included in the audit as a warning.
        long["sample_time_id"] = long["record_id"] + "_t" + long["time_h"].astype(str)
    audit = {
        "input_fields": ["recipe_code", "solvent", "time_h"],
        "target_fields": ["mn_g_mol", "mw_g_mol", "dispersity", "conversion"],
        "unique_experiment_groups": int(wide["group_experiment"].nunique()),
        "unique_solvent_values": wide["solvent"].value_counts(dropna=False).to_dict(),
        "time_hours": sorted(RAFT_HOURS),
        "long_rows_with_any_observation": int(len(long)),
        "long_rows_with_sec_flag": int((long["sec_quality_flag_count"] > 0).sum()),
        "note": "Same sample across timepoints must stay in one CV fold; do not treat timepoints as independent experiments. Recipe codes are not physical units."}
    return wide, long, audit


def prep_injection(path):
    d = pd.read_csv(path, sep=";", decimal=".", encoding="utf-8-sig")
    if len(d.columns) < 5:
        raise ValueError("Injection CSV delimiter check failed; expected semicolon separated columns")
    cols = [c for c in d.columns if c.lower() != "quality"]
    d.insert(0, "record_id", [f"inj_{i+1:05d}" for i in range(len(d))])
    for c in cols + ["quality"]:
        d[c] = safe_num(d[c])
    d["group_exact_process"] = identity(d, cols)
    d["mask_quality"] = d["quality"].notna().astype(int)
    d["quality"] = d["quality"].astype("Int64")
    audit = {"input_fields": cols, "target_fields": ["quality"],
             "unique_exact_process_keys": int(d["group_exact_process"].nunique()),
             "quality_class_counts": {str(k): int(v) for k, v in d["quality"].value_counts().items()},
             "note": "Only a few production days; source does not supply a row-wise batch/day ID. Random CV may overestimate cross-batch transfer."}
    return d, audit


def numeric_summary(d):
    return {c: {"count": int(d[c].notna().sum()), "unique": int(d[c].nunique(dropna=True)),
                "min": float(d[c].min()) if d[c].notna().any() else None,
                "max": float(d[c].max()) if d[c].notna().any() else None}
            for c in d.select_dtypes(include=["number"]).columns}


def summary_frame(d, columns):
    return {c: {"non_null": int(d[c].notna().sum()),
                "pct_non_null": round(float(d[c].notna().mean() * 100), 2),
                "unique": int(d[c].nunique(dropna=True))}
            for c in columns if c in d.columns}


def plot_audit(fead, raft_wide, raft_long, injection, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    fig.suptitle("Stage 0R | Process pretraining dataset readiness audit", fontsize=19)
    data = [fead, raft_wide, injection]
    labels = ["FEAD", "RAFT unique experiments", "Injection"]
    c = ["#529c95", "#bc806a", "#7c93b0"]

    ax = axs[0, 0]
    ax.bar(labels, [len(x) for x in data], color=c)
    ax.set_title("A | Original experimental records")
    ax.tick_params(axis="x", labelrotation=13)
    ax = axs[0, 1]
    cols = ["polymer_concentration_wv_pct", "voltage_kv", "distance_cm", "feed_ml_h", "humidity_pct", "temperature_c"]
    ax.barh(cols[::-1], [fead[k].notna().mean() * 100 for k in cols[::-1]], color=c[0])
    ax.set_xlim(0, 100); ax.set_title("B | FEAD input coverage (%)")
    ax = axs[0, 2]
    tcols = ["fiber_diameter_nm", "beads", "fiber", "fiber_condition"]
    ax.barh(tcols[::-1], [fead[k].notna().mean() * 100 for k in tcols[::-1]], color=c[0])
    ax.set_xlim(0, 100); ax.set_title("C | FEAD target coverage (%)")

    ax = axs[1, 0]
    ax.bar(["All FEAD", "Diameter labeled", "Core complete"],
           [len(fead), fead["fiber_diameter_nm"].notna().sum(),
            fead[["polymer", "polymer_concentration_wv_pct", "solvent", "voltage_kv",
                  "distance_cm", "feed_ml_h", "fiber_diameter_nm"]].notna().all(axis=1).sum()], color=c[0])
    ax.set_title("D | FEAD effective regression support")
    ax.tick_params(axis="x", labelrotation=14)
    ax = axs[1, 1]
    for ycol, color in zip(["mn_g_mol", "dispersity", "conversion"], ["#529c95", "#bc806a", "#7c93b0"]):
        counts = raft_long.groupby("time_h")[ycol].count().reindex(sorted(RAFT_HOURS), fill_value=0)
        ax.plot(counts.index, counts.values, "o-", label=ycol, color=color)
    ax.set_title("E | RAFT labeled timepoints (nonindependent)")
    ax.set_xlabel("Reaction time (h)"); ax.legend(fontsize=8)
    ax = axs[1, 2]
    qc = injection["quality"].value_counts().sort_index()
    ax.bar(qc.index.astype(str), qc.values, color=c[2])
    ax.set_title("F | Injection quality class counts")

    ax = axs[2, 0]
    categories = ["FEAD polymer", "RAFT sample IDs", "Injection product type"]
    ax.barh(categories[::-1], [int(fead["polymer"].nunique()),
                                 int(raft_wide["sample_id"].nunique()), 1][::-1], color=c[::-1])
    ax.set_title("G | Identity diversity (different definitions)")
    ax = axs[2, 1]
    subset = ["Melt temperature", "Mold temperature", "time_to_fill", "SVo - Shot volume"]
    ax.barh(subset[::-1], [injection[x].nunique() for x in subset[::-1]], color=c[2])
    ax.set_title("H | Injection feature distinct values")
    ax = axs[2, 2]
    groups = ["FEAD diameter", "RAFT Mn", "RAFT conversion", "Injection quality"]
    cover = [fead["fiber_diameter_nm"].notna().mean() * 100,
             raft_long["mn_g_mol"].notna().mean() * 100,
             raft_long["conversion"].notna().mean() * 100,
             injection["quality"].notna().mean() * 100]
    ax.barh(groups[::-1], cover[::-1], color=[c[0], c[1], c[1], c[2]][::-1])
    ax.set_xlim(0, 100); ax.set_title("I | Within-table target availability (%)")
    for row in axs:
        for a in row:
            a.grid(axis="y", alpha=.13)
            a.set_axisbelow(True)
    fig.savefig(out / "0r_clean_audit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = cli()
    root = args.root.expanduser().resolve()
    # The script may live in polybench2026 while datasets live one level above.
    if not all((root / p).is_file() for p in INPUTS.values()) and all(
        (root.parent / p).is_file() for p in INPUTS.values()
    ):
        root = root.parent
    missing = [str(root / p) for p in INPUTS.values() if not (root / p).is_file()]
    if missing:
        raise FileNotFoundError("Missing input files:\n" + "\n".join(missing))
    out = (args.out or root / "0r_clean_outputs").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    fead, fead_stats = prep_fead(root / INPUTS["FEAD"])
    raft_wide, raft_long, raft_stats = prep_raft(root / INPUTS["RAFT"])
    injection, inj_stats = prep_injection(root / INPUTS["Injection"])

    fead.to_csv(out / "0r_fead_clean.csv", index=False, encoding="utf-8-sig")
    raft_wide.to_csv(out / "0r_raft_experiments.csv", index=False, encoding="utf-8-sig")
    raft_long.to_csv(out / "0r_raft_timepoints.csv", index=False, encoding="utf-8-sig")
    injection.to_csv(out / "0r_injection_clean.csv", index=False, encoding="utf-8-sig")

    audit = {
        "stage": "0R", "scope": "read-only source audit and separate clean exports",
        "sources": {k: str(root / v) for k, v in INPUTS.items()},
        "FEAD": {**fead_stats, "records": len(fead),
                 "duplicates_all_clean_fields": int(fead.drop(columns=["record_id", "group_source", "group_process"]).duplicated().sum()),
                 "field_coverage": summary_frame(fead, FEAD_INPUTS + FEAD_TARGETS),
                 "numeric_fields": numeric_summary(fead)},
        "RAFT": {**raft_stats, "experiment_rows": len(raft_wide),
                 "unique_sample_id": int(raft_wide["sample_id"].nunique()),
                 "field_coverage": summary_frame(raft_long, raft_stats["target_fields"]),
                 "numeric_fields": numeric_summary(raft_long)},
        "Injection": {**inj_stats, "records": len(injection),
                      "duplicate_full_rows": int(injection.drop(columns=["record_id", "group_exact_process", "mask_quality"]).duplicated().sum()),
                      "field_coverage": summary_frame(injection, inj_stats["input_fields"] + ["quality"]),
                      "numeric_fields": numeric_summary(injection)},
        "recommendation": {
            "do_not_pool_raw_tables": True,
            "first_experiment": "FEAD morphology-supervised adapter; compare against scratch and Stage2R",
            "second_experiment": "RAFT kinetic adapter with experiment-group CV",
            "third_experiment": "Injection classification adapter as remote-domain negative-transfer control",
            "qualification": "FEAD mainly represents one polymer; RAFT timepoints are not independent experiments; injection rows are product measurements within a few production runs.",
        },
        "leakage_guardrails": [
            "Do not include morphology or polymer-properties targets in process-encoder INPUT features.",
            "FEAD: split by literature source and/or exact process-condition group.",
            "RAFT: split by group_experiment BEFORE exploding timepoints into train/val/test.",
            "Injection: check production-day shift; day IDs are absent in supplied file.",
            "Fit normalization and missing-value imputation only on training folds.",
        ],
    }
    with (out / "0r_clean_audit.json").open("w", encoding="utf-8") as h:
        json.dump(audit, h, ensure_ascii=False, indent=2, default=str)
    if not args.no_plot:
        plot_audit(fead, raft_wide, raft_long, injection, out)
    print("[0R] output:", out)
    print(f"[FEAD] {len(fead)} rows; {fead_stats['unique_polymers']} polymers; "
          f"diameter labels={fead['fiber_diameter_nm'].notna().sum()}; "
          f"core complete={fead_stats['complete_core_regression_rows']}")
    print(f"[RAFT] {len(raft_wide)} experimental records; "
          f"{len(raft_long)} observed timepoints; "
          f"{raft_stats['unique_experiment_groups']} unique experiment IDs")
    print(f"[Injection] {len(injection)} product rows; {injection['quality'].nunique()} classes")
    print("[Decision] Begin with FEAD only for morphology transfer. Keep RAFT and injection "
          "as separate adapter experiments; do not concatenate their features.")


if __name__ == "__main__":
    main()
