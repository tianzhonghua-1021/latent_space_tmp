#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 2B.1 | Hierarchical BigSMILES -> repeat-unit-set adapter audit.

Scientific scope: VALIDATE ONLY. This does not train a model, write converted
datasets, or claim lossless BigSMILES-to-PSMILES equivalence. A block is a set
of repeat-unit candidates plus bonding/end-group/exterior metadata.

Place this file beside 2_b_adapter_validation.py (Stage 2B.0 parser).

Windows PowerShell:
  python 2_b_1_hierarchical_adapter.py --input "D:\\TJU\\Automatic experiment\\meso_encoder\\BCPs.xlsx"
  python 2_b_1_hierarchical_adapter.py --input "D:\\TJU\\Automatic experiment\\meso_encoder\\BCPs.xlsx" --stage1-checkpoint "D:\\path\\1_3_P2_MD5_256_best.pt"

Output: exactly ONE JSON and ONE multi-panel PNG in stage2b_1_outputs.
Dependencies: pandas, numpy, matplotlib, rdkit, openpyxl; torch only if
--stage1-checkpoint is supplied. Checkpoint stays untouched.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PARSER = HERE / "2_b_adapter_validation.py"
if not PARSER.is_file():
    raise FileNotFoundError(
        f"Stage 2B.0 parser missing: {PARSER}. Place 2_b_adapter_validation.py beside this script."
    )
spec = importlib.util.spec_from_file_location("stage2b0_parser", PARSER)
b0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b0)

SPECIAL_ARCH = "[ARCH_HOMO]"
SPECIAL_MONOMER = "[M1]"
SPECIAL_RATIO = "[R100]"
PHASE_ALIASES = {"": "<missing>", "nan": "<missing>", "none": "<missing>"}


def get_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=None)
    ap.add_argument("--sheet", default="diblock")
    ap.add_argument("--header-row", type=int, default=1)
    ap.add_argument("--stage1-checkpoint", type=Path, default=None,
                    help="Exact Stage1.3 PT with vocab/model_config; strongly recommended")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--max-len", type=int, default=None,
                    help="Override checkpoint max_len; default 256 if checkpoint absent")
    ap.add_argument("--max-json-examples", type=int, default=12)
    return ap.parse_args()


def safe_ratio(value):
    try:
        v = float(value)
        return v if np.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def semantic_signature(parsed):
    """Store all metadata; intentionally no assertion of chemical equivalence."""
    if not parsed["parse_ok"]:
        return {"status": parsed["full_conversion_status"], "blocks": [],
                "outside": parsed.get("external_fragments", [])}
    blocks = []
    for blk in parsed["blocks"]:
        grammar = blk["grammar"]
        blocks.append({
            "grammar_ok": bool(grammar.get("ok")),
            "left_terminal": grammar.get("terminal_left"),
            "right_terminal": grammar.get("terminal_right"),
            "repeat_unit_count": len(grammar.get("repeat_units_raw", [])),
            "repeat_units_raw": grammar.get("repeat_units_raw", []),
            "internal_endgroups_raw": grammar.get("endgroups_raw", []),
            "repeat_unit_bonding_descriptors": [
                unit.get("descriptors", []) for unit in blk["repeat_unit_candidates"]
            ],
            "psmiles_candidates": [
                unit.get("canonical_candidate") for unit in blk["repeat_unit_candidates"]
            ],
            "candidate_statuses": [unit["status"] for unit in blk["repeat_unit_candidates"]],
        })
    return {"status": parsed["full_conversion_status"],
            "blocks": blocks, "outside": parsed.get("external_fragments", [])}


def inspect_unique(text, vocab, max_len):
    parsed = b0.evaluate_unique_bigsmiles(text, vocab)
    semantic = semantic_signature(parsed)
    if not parsed["parse_ok"] or len(semantic["blocks"]) != 2:
        status = "blocked_bigsmiles_grammar"
    elif not all(blk["grammar_ok"] for blk in semantic["blocks"]):
        status = "blocked_block_grammar"
    elif not all(
        c is not None for blk in semantic["blocks"] for c in blk["psmiles_candidates"]
    ):
        status = "blocked_unit_candidate"
    else:
        status = "candidate_hierarchy_available"

    token_rows = []
    for block_i, blk in enumerate(semantic["blocks"]):
        for unit_i, ps in enumerate(blk["psmiles_candidates"]):
            if ps is None:
                continue
            smiles_tokens = b0.STAGE1_SMILES_REGEX.findall(ps)
            # Stage 1's exact training template for a single repeat unit,
            # using homopolymer/100% as a TOKENIZATION PROXY, not a physical
            # assertion about composition/architecture of a BCP block.
            tokens = ["[CLS]", SPECIAL_ARCH, SPECIAL_MONOMER, SPECIAL_RATIO]
            tokens.extend(smiles_tokens)
            tokens.append("[SEP]")
            unknown = Counter(t for t in tokens if vocab is not None and t not in vocab)
            token_rows.append({
                "block_index": block_i, "unit_index": unit_i,
                "psmiles": ps, "n_tokens": len(tokens),
                "roundtrip_ok": "".join(smiles_tokens) == ps,
                "exceeds_max_len": len(tokens) > max_len,
                "unknown_tokens": dict(unknown) if vocab is not None else None,
                "n_unknown": sum(unknown.values()) if vocab is not None else None,
            })

    if status == "candidate_hierarchy_available":
        if any(t["exceeds_max_len"] for t in token_rows):
            status = "blocked_stage1_truncation"
        elif any(not t["roundtrip_ok"] for t in token_rows):
            status = "blocked_token_roundtrip"
        elif vocab is None:
            status = "candidate_hierarchy_vocab_unchecked"
        elif any(t["n_unknown"] for t in token_rows):
            status = "candidate_hierarchy_with_oov"
        else:
            status = "candidate_hierarchy_token_compatible"

    descriptor_count = sum(
        len(desc) for blk in semantic["blocks"]
        for desc in blk["repeat_unit_bonding_descriptors"]
    )
    return {
        "bigsmiles": text,
        "stage2b1_status": status,
        "stage2b0_status": semantic["status"],
        "hierarchical_candidate": semantic,
        "unit_token_audit": token_rows,
        "n_blocks": len(semantic["blocks"]),
        "n_repeat_units": sum(blk["repeat_unit_count"] for blk in semantic["blocks"]),
        "n_bonding_descriptors_preserved": descriptor_count,
        "has_exterior_text": any(str(t).strip() for t in semantic["outside"]),
        "has_internal_endgroups": any(blk["internal_endgroups_raw"] for blk in semantic["blocks"]),
        "ready_for_manual_chemistry_review": status.startswith("candidate_hierarchy_"),
        "lossless_equivalence_proven": False,
    }


def status_for_rows(df, by_structure):
    statuses = Counter()
    target_by_status = defaultdict(Counter)
    groups = defaultdict(set)
    for smi, label in zip(df["BigSMILES"], df["phase1"]):
        status = by_structure[smi]["stage2b1_status"]
        statuses[status] += 1
        p = str(label).strip().lower()
        target_by_status[status][PHASE_ALIASES.get(p, p)] += 1
        groups[smi].add(p)
    return statuses, target_by_status, groups


def numeric_quality(df):
    result = {}
    for field in ["f1", "f2", "Mn", "T", "T_anneal", "N", "D"]:
        if field not in df:
            continue
        vals = pd.to_numeric(df[field], errors="coerce")
        finite = vals[np.isfinite(vals)]
        result[field] = {
            "observed": int(finite.size),
            "observed_fraction": float(finite.size / len(df)),
            "min": float(finite.min()) if len(finite) else None,
            "median": float(finite.median()) if len(finite) else None,
            "max": float(finite.max()) if len(finite) else None,
        }
    return result


def weighted_quantiles(values, weights, percentiles):
    pairs = sorted(zip(values, weights))
    if not pairs:
        return []
    xs, ws = map(np.asarray, zip(*pairs))
    cum = np.cumsum(ws) / np.sum(ws)
    return [float(xs[np.searchsorted(cum, p, side="left")]) for p in percentiles]


def plot_audit(result, df, by_structure, frequencies, image_path):
    fig, axes = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    a = axes.ravel()
    fig.suptitle("Stage 2B.1 | Hierarchical repeat-unit adapter readiness", fontsize=19)

    row_status = Counter(result["row_status_counts"])
    vals = row_status.most_common()
    labels = [k.replace("candidate_hierarchy_", "candidate: ").replace("blocked_", "blocked: ").replace("_", " ")[:28] for k, _ in vals]
    a[0].barh(range(len(vals)), [v for _, v in vals], color="#439f97")
    a[0].set_yticks(range(len(vals)), labels)
    a[0].invert_yaxis()
    a[0].set_title("A | Sample coverage by hierarchy status")

    nblock = Counter(r["n_blocks"] for r in by_structure.values())
    a[1].bar([str(k) for k in sorted(nblock)], [nblock[k] for k in sorted(nblock)], color="#dc9945")
    a[1].set_title("B | Top-level blocks / BigSMILES")
    a[1].set_xlabel("Number of blocks")

    multip = Counter()
    for v in by_structure.values():
        for block in v["hierarchical_candidate"]["blocks"]:
            multip[block["repeat_unit_count"]] += 1
    a[2].bar([str(k) for k in sorted(multip)], [multip[k] for k in sorted(multip)], color="#729e9b")
    a[2].set_title("C | Repeat units / block (unique structures)")

    ex = sum(int(v["has_exterior_text"]) for v in by_structure.values())
    end = sum(int(v["has_internal_endgroups"]) for v in by_structure.values())
    a[3].bar(["Exterior text", "Internal endgroups", "Neither"],
             [ex, end, sum(not v["has_exterior_text"] and not v["has_internal_endgroups"] for v in by_structure.values())],
             color=["#c98773", "#dfb36f", "#6ca68b"])
    a[3].set_title("D | Structural metadata requiring preservation")
    a[3].tick_params(axis="x", rotation=15)

    lengths = [t["n_tokens"] for v in by_structure.values() for t in v["unit_token_audit"]]
    a[4].hist(lengths, bins=min(20, max(5, len(set(lengths)))), color="#a483b0")
    a[4].axvline(result["stage1"]["effective_max_len"], color="#d77c45", linestyle="--", label="max_len")
    a[4].legend()
    a[4].set_xlabel("Tokens incl. Stage 1 proxy prefix")
    a[4].set_title("E | Stage 1 input length")

    if result["stage1"]["vocab_checked"]:
        oov = Counter()
        for v in by_structure.values():
            for tok in v["unit_token_audit"]:
                oov.update(tok["unknown_tokens"] or {})
        common = oov.most_common(10)
        if common:
            a[5].bar(range(len(common)), [z for _, z in common], color="#ce8870")
            a[5].set_xticks(range(len(common)), [t for t, _ in common], rotation=35, ha="right")
        else:
            a[5].text(.5, .5, "0 OOV in candidates", ha="center", va="center", transform=a[5].transAxes)
        a[5].set_title("F | Exact Stage 1 vocabulary OOV tokens")
    else:
        a[5].text(.5, .5, "UNCHECKED\nPass --stage1-checkpoint", ha="center", va="center", transform=a[5].transAxes, fontsize=14)
        a[5].set_title("F | Stage 1 vocabulary check")

    phase = Counter(df["phase1"].fillna("<missing>").astype(str).str.lower().str.strip())
    common_phase = phase.most_common(8)
    a[6].bar(range(len(common_phase)), [n for _, n in common_phase], color="#5f9bb7")
    a[6].set_xticks(range(len(common_phase)), [p for p, _ in common_phase], rotation=27, ha="right")
    a[6].set_title("G | Phase-class imbalance")

    statuses = ["candidate_hierarchy_token_compatible", "candidate_hierarchy_with_oov",
                "candidate_hierarchy_vocab_unchecked", "blocked_bigsmiles_grammar",
                "blocked_block_grammar", "blocked_unit_candidate", "blocked_stage1_truncation",
                "blocked_token_roundtrip"]
    in_scope = [s for s in statuses if row_status[s] > 0]
    accepted = sum(v for k, v in row_status.items() if k.startswith("candidate_hierarchy_"))
    a[7].bar(["Candidate hierarchy", "Blocked"], [accepted, len(df)-accepted], color=["#459d92", "#c8857a"])
    a[7].set_title("H | Rows retained for chemistry review")

    xt = [r["n_repeat_units"] for r in by_structure.values()]
    wt = [int(frequencies[r["bigsmiles"]]) for r in by_structure.values()]
    counts = Counter()
    for x, w in zip(xt, wt):
        counts[x] += w
    a[8].bar([str(k) for k in sorted(counts)], [counts[k] for k in sorted(counts)], color="#91a96e")
    a[8].set_xlabel("Total repeat-unit candidates / BigSMILES")
    a[8].set_title("I | Repeat-unit multiplicity (weighted by rows)")

    for axis in a:
        axis.grid(axis="y", alpha=.12)
    fig.savefig(image_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    args = get_args()
    source = b0.locate_input(args.input)
    out = (args.output or HERE / "stage2b_1_outputs").resolve()
    out.mkdir(parents=True, exist_ok=True)
    json_out = out / "2_b_1_hierarchical_adapter.json"
    png_out = out / "2_b_1_hierarchical_adapter.png"

    df = pd.read_excel(source, sheet_name=args.sheet, header=args.header_row)
    df.columns = [str(c).strip() for c in df.columns]
    required = ["BigSMILES", "phase1", "f1", "f2", "Mn", "T"]
    absent = [x for x in required if x not in df.columns]
    if absent:
        raise ValueError(f"Missing required columns: {absent}")
    total_rows = len(df)
    df = df.loc[df["BigSMILES"].notna()].copy()
    df["BigSMILES"] = df["BigSMILES"].astype(str).str.strip()
    df = df.loc[df["BigSMILES"].ne("")].copy()
    freq = df["BigSMILES"].value_counts()

    ckpt_meta, vocab = b0.stage1_vocab(args.stage1_checkpoint)
    checkpoint_len = (ckpt_meta.get("model_config") or {}).get("max_len") if ckpt_meta["status"] == "ok" else None
    max_len = int(args.max_len or checkpoint_len or 256)
    print(f"[DATA] {len(df):,}/{total_rows:,} rows, {len(freq)} unique BigSMILES", flush=True)
    print(f"[STAGE1] checkpoint={ckpt_meta['status']}, max_len={max_len}", flush=True)
    if args.stage1_checkpoint is not None and vocab is None:
        raise RuntimeError(f"Stage 1 checkpoint provided but could not be loaded: {ckpt_meta}")
    if args.max_len is not None and checkpoint_len is not None and args.max_len != checkpoint_len:
        print("[WARN] Overriding checkpoint length; pretrained positional embeddings may not support this length.", flush=True)

    parsed = {}
    for i, text in enumerate(freq.index):
        parsed[text] = inspect_unique(text, vocab, max_len)
        if (i + 1) % 20 == 0:
            print(f"[PARSE] {i+1}/{len(freq)}", flush=True)
    row_counts, phase_by_status, chemical_phase = status_for_rows(df, parsed)
    unique_counts = Counter(x["stage2b1_status"] for x in parsed.values())
    candidate_unique = sum(p["ready_for_manual_chemistry_review"] for p in parsed.values())
    candidate_rows = sum(int(freq[k]) for k, v in parsed.items() if v["ready_for_manual_chemistry_review"])
    units = [t for p in parsed.values() for t in p["unit_token_audit"]]
    oov = Counter()
    if vocab is not None:
        for u in units:
            oov.update(u["unknown_tokens"])
    ambiguous_chemistry = [
        {"bigsmiles": s, "rows": int(freq[s]), "phases": sorted(phases)}
        for s, phases in chemical_phase.items() if len(phases) > 1
    ]

    composition = {}
    f1 = pd.to_numeric(df["f1"], errors="coerce")
    f2 = pd.to_numeric(df["f2"], errors="coerce")
    both = f1.notna() & f2.notna()
    if both.any():
        deviation = (f1[both] + f2[both] - 1).abs()
        composition = {"n_valid_pairs": int(both.sum()),
                       "n_abs_sum_minus_1_gt_0p05": int((deviation > .05).sum()),
                       "maximum_abs_sum_minus_1": float(deviation.max())}

    report = {
        "stage": "2B.1_hierarchical_repeat_unit_adapter_audit",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"path": str(source), "sha256": b0.sha256(source), "sheet": args.sheet,
                  "header_row": args.header_row, "original_rows": total_rows, "retained_rows": len(df)},
        "parser_dependency": {"path": str(PARSER), "sha256": b0.sha256(PARSER)},
        "stage1": {**ckpt_meta, "effective_max_len": max_len, "vocab_checked": vocab is not None,
                   "single_unit_proxy_prefix": ["[CLS]", SPECIAL_ARCH, SPECIAL_MONOMER, SPECIAL_RATIO],
                   "proxy_note": "HOMO/100% prefix is used ONLY for checking a single unit against Stage 1's training template; not an assertion about diblock composition."},
        "summary": {
            "unique_bigsmiles": len(freq), "unique_status_counts": dict(unique_counts),
            "row_status_counts": dict(row_counts),
            "candidate_unique": candidate_unique, "candidate_rows": candidate_rows,
            "candidate_fraction_rows": candidate_rows / max(1, len(df)),
            "hierarchy_candidate_count_is_not_lossless_conversion": True,
            "lossless_bigsmiles_to_psmiles_certified": 0,
            "total_repeat_unit_occurrences_unique_structures": len(units),
            "unit_token_lengths": {"min": min((u["n_tokens"] for u in units), default=None),
                                   "median": float(np.median([u["n_tokens"] for u in units])) if units else None,
                                   "max": max((u["n_tokens"] for u in units), default=None)},
            "unit_token_roundtrip_failures": sum(not u["roundtrip_ok"] for u in units),
            "unit_sequence_truncation_count": sum(u["exceeds_max_len"] for u in units),
            "vocabulary_checked": vocab is not None,
            "unknown_token_total_unique_structure_units": sum(oov.values()) if vocab is not None else None,
            "unknown_token_counts": dict(oov) if vocab is not None else None,
            "structures_with_exterior_fragments": sum(v["has_exterior_text"] for v in parsed.values()),
            "structures_with_internal_endgroups": sum(v["has_internal_endgroups"] for v in parsed.values()),
            "chemical_structures_with_multiple_phase_labels": len(ambiguous_chemistry),
        },
        "row_status_counts": dict(row_counts),
        "phase_distribution": dict(Counter(df["phase1"].fillna("<missing>").astype(str).str.lower().str.strip())),
        "phase_counts_by_hierarchical_status": {k: dict(v) for k, v in phase_by_status.items()},
        "numeric_condition_quality": numeric_quality(df),
        "composition_validation": composition,
        "phase_variation_within_same_bigsmiles": ambiguous_chemistry,
        "full_unique_hierarchy_audit": [
            {**parsed[k], "n_experimental_rows": int(freq[k])} for k in freq.index
        ],
        "proposed_stage2_encoder_contract": {
            "block_A": "variable-length set of candidate repeat-unit PSMILES with explicit descriptors and endgroups",
            "block_B": "variable-length set of candidate repeat-unit PSMILES with explicit descriptors and endgroups",
            "unit_encoder": "shared Stage1 encoder weights with exact vocab; each unit individually tokenized",
            "block_pooling": "permutation-invariant mean/attention; unknown physical unit fractions must not be assumed uniform",
            "preserve": ["original BigSMILES", "block order", "raw bonding descriptors", "terminal descriptors", "exterior fragments", "internal endgroups", "candidate uncertainty flags"],
            "conditions": ["f1", "f2", "Mn", "T"],
            "target": "phase1",
            "caution": "Stage 2B.1 only audits feasibility; downstream encoder and supervised training are Stage 2B.2.",
        },
        "limitations": [
            "A parseable repeat unit with two wildcard attachment atoms is only a candidate PSMILES, never proof of equivalent BigSMILES polymer microstructure.",
            "Sequence/stochastic alternatives and directional/typed bonding descriptors are preserved as metadata, NOT encoded by the Stage 1 model in this audit.",
            "Any known endgroups and exterior fragments require chemistry review before model design; retaining raw text does not imply physical semantics are learned.",
            "Unseen tokens in a pretrained vocabulary cannot safely be silently mapped to [UNK] without recording the loss.",
            "No train/validation/test split or benchmark score is generated. Chemistry-disjoint splitting is mandatory for Stage 2B.2.",
            "The Stage 1 proxy uses single-unit [ARCH_HOMO]/[R100] tokens; this domain shift must be compared against alternatives in Stage 2B.2.",
        ],
        "outputs": {"json": json_out.name, "png": png_out.name},
    }
    plot_audit(report, df, parsed, freq, png_out)
    json_out.write_text(json.dumps(b0.sanitize_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[CANDIDATE] {candidate_unique}/{len(freq)} unique, {candidate_rows}/{len(df)} rows", flush=True)
    print(f"[TOKEN] {len(units)} unit occurrences; OOV={sum(oov.values()) if vocab is not None else 'NOT CHECKED'}", flush=True)
    print(f"[DONE] {json_out}", flush=True)
    print(f"[DONE] {png_out}", flush=True)


if __name__ == "__main__":
    main()
