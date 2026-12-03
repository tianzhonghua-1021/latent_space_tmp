"""Read-only audit of the Jafari et al. FTIR permeability benchmark.

Usage: python 2_spec_0_audit.py
Emits only a JSON report; never edits original datasets.
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "bath1709"
PRIOR = ROOT / "sources" / "ftir_prior"
OUT = ROOT / "outputs" / "2_spec_0_audit.json"


def main() -> None:
    meta = pd.read_csv(DATA / "Dataset.csv")
    mapping = pd.read_csv(DATA / "graphs.csv", header=None, names=["new_key", "Item"])
    old_mapping = pd.read_csv(PRIOR / "graphs.csv", header=None, names=["new_key", "Item"])
    files = {int(p.stem) for p in (PRIOR / "data").glob("*.csv") if p.stem.isdigit()}
    mapping_ids = set(mapping.new_key.astype(int))
    old_ids = set(old_mapping.new_key.astype(int))
    valid = mapping.merge(meta, on="Item", how="left", indicator=True)
    targets = ["CO2", "H2", "N2", "O2", "CH4", "He (Barrer)"]
    report = {
        "benchmark": "Jafari et al. (2026), Journal of Membrane Science, 760, 126184",
        "source": {
            "bath": "https://researchdata.bath.ac.uk/1709/",
            "ftir": "https://github.com/gorkemanil/Temperature-Prediction-of-Polymers-using-IR-Spectra-and-Fingerprint-Method",
        },
        "n_metadata_rows": len(meta),
        "n_unique_metadata_polymers": int(meta.Item.nunique()),
        "n_mapping_rows": len(mapping),
        "n_unique_mapped_spectra": len(mapping_ids),
        "n_ftir_csv": len(files),
        "n_common_spectrum_ids": len(mapping_ids & files),
        "n_missing_spectrum_ids": len(mapping_ids - files),
        "n_prior_mapping_ids": len(old_ids),
        "n_mapping_id_overlap_with_prior": len(mapping_ids & old_ids),
        "n_mapping_polymer_assignment_disagreement": int((mapping.merge(old_mapping, on="new_key", suffixes=("_new", "_old"), how="inner").eval("Item_new != Item_old")).sum()),
        "n_unmatched_polymer_records": int((valid._merge != "both").sum()),
        "n_missing_smiles": int(meta.SMILES.isna().sum()),
        "n_polymer_id_duplicates": int(meta.Item.duplicated().sum()),
        "target_coverage": {},
        "methodology_warnings": [
            "Published notebook fits PCA to all spectra before cross-validation; strict pipeline must fit PCA within each training fold.",
            "Published notebook uses KFold rather than explicit GroupKFold on polymer identity; test leakage must be audited.",
            "Paper's reported applicability-domain score is not directly equivalent to full out-of-fold evaluation.",
            "SMILES strings may need normalization before Stage1 tokenizer compatibility is established.",
        ],
    }
    for target in targets:
        rows = valid[valid[target].notna() & (valid._merge == "both")]
        report["target_coverage"][target] = {
            "spectral_records": int(len(rows)),
            "unique_polymers": int(rows.Item.nunique()),
        }
    # Verify spectra are numeric without loading the full matrix into memory.
    bad_samples = []
    for sid in sorted(files):
        try:
            arr = np.loadtxt(PRIOR / "data" / f"{sid}.csv", delimiter=",")
            if arr.ndim != 2 or arr.shape[1] != 2 or not np.isfinite(arr).all():
                bad_samples.append(sid)
        except Exception:
            bad_samples.append(sid)
    report["invalid_ftir_csv_ids"] = bad_samples
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(OUT), "n_spectra": len(files), "n_bad": len(bad_samples)}))


if __name__ == "__main__":
    main()
