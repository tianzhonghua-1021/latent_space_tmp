#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Stage 2B.0 | BigSMILES → PSMILES candidate adapter reliability audit.

Read-only: ONE detailed JSON and ONE 3x3 multi-panel PNG, no CSV/weights.
This script generates repeat-unit PSMILES *candidates*, NOT lossless polymer
conversions. It never silently drops end groups or stochastic alternatives.

PowerShell:
  conda activate polybench26
  python 2_b_adapter_validation.py
  python 2_b_adapter_validation.py --input "D:\TJU\Automatic experiment\meso_encoder\BCPs.xlsx"

Optional exact Stage 1 token vocabulary validation (requires torch):
  python 2_b_adapter_validation.py --stage1-checkpoint "D:\path\to\1_3_P1_SIX_256_best.pt"

Dependencies: pandas numpy matplotlib rdkit openpyxl.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.error")
except ImportError as e:
    raise ImportError("RDKit is required: conda install -c conda-forge rdkit") from e


DESCRIPTORS = {"[]", "[$]", "[>]", "[<]"}
DESC_PATTERN = re.compile(r"\[(?:\$\d*|>\d*|<\d*|)\]")
STAGE1_SMILES_REGEX = re.compile(r"\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Al|Ca|Fe|Zn|Cu|Sn|Ag|Au|@@?|%\d{2}|\d|\(|\)|\.|=|#|-|\+|\\|/|:|~|\*|\$|[A-Za-z]|[^\s]")


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=None, help="Path to BCPs.xlsx")
    p.add_argument("--sheet", default="diblock")
    p.add_argument("--header-row", type=int, default=1, help="Zero-based pandas header row (BCPs uses 1)")
    p.add_argument("--output", type=Path, default=None, help="Default: script folder/stage2b_0_outputs")
    p.add_argument("--stage1-checkpoint", type=Path, default=None,
                   help="Optional Stage 1.3 .pt with vocab + model_config; never modifies weights")
    return p.parse_args()


def locate_input(provided):
    if provided is not None:
        if not provided.is_file():
            raise FileNotFoundError(provided)
        return provided.resolve()
    here = Path(__file__).resolve().parent
    for p in (here / "BCPs.xlsx", here.parent / "BCPs.xlsx", Path.cwd() / "BCPs.xlsx"):
        if p.is_file():
            return p.resolve()
    raise FileNotFoundError("Cannot locate BCPs.xlsx. Specify --input with full path.")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_json(value):
    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [sanitize_json(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.floating):
        return sanitize_json(float(value))
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def get_bracket_sections(s):
    """Parse top-level stochastic objects; retain ALL exterior segments."""
    blocks = []
    outside = []
    depth = 0
    start = None
    previous = 0
    for pos, char in enumerate(s):
        if char == "{":
            if depth == 0:
                outside.append(s[previous:pos])
                start = pos
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return {"ok": False, "reason": "unexpected_closing_brace", "blocks": [], "outside": []}
            if depth == 0:
                blocks.append(s[start + 1:pos])
                previous = pos + 1
    if depth != 0:
        return {"ok": False, "reason": "unclosed_stochastic_object", "blocks": [], "outside": []}
    if not blocks:
        return {"ok": False, "reason": "no_stochastic_objects", "blocks": [], "outside": [s]}
    outside.append(s[previous:])
    return {"ok": True, "blocks": blocks, "outside": outside, "reason": None}


def split_top_level(s, sep=","):
    """Split repeat-unit alternatives without splitting branches/brackets."""
    parts = []
    round_depth = 0
    square_depth = 0
    brace_depth = 0
    start = 0
    for i, c in enumerate(s):
        if c == "(":
            round_depth += 1
        elif c == ")":
            round_depth -= 1
        elif c == "[":
            square_depth += 1
        elif c == "]":
            square_depth -= 1
        elif c == "{":
            brace_depth += 1
        elif c == "}":
            brace_depth -= 1
        elif c == sep and round_depth == square_depth == brace_depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


def descriptor_from_start(s):
    m = DESC_PATTERN.match(s)
    return m.group(0) if m else None


def descriptor_from_end(s):
    matches = list(DESC_PATTERN.finditer(s))
    return matches[-1].group(0) if matches and matches[-1].end() == len(s) else None


def split_object(obj):
    """Remove exactly one terminal descriptor on each side, record details.

    BigSMILES terminal descriptors bound the stochastic object. Repeat-unit
    attachment descriptors remain inside the body and are not discarded.
    """
    left = descriptor_from_start(obj)
    if left is None:
        return {"ok": False, "reason": "missing_left_terminal_descriptor"}
    rem = obj[len(left):]
    right = descriptor_from_end(rem)
    if right is None:
        return {"ok": False, "reason": "missing_right_terminal_descriptor"}
    body = rem[:-len(right)]
    units_and_endgroups = split_top_level(body, ";")
    if len(units_and_endgroups) > 2:
        return {"ok": False, "reason": "too_many_semicolon_sections"}
    unit_strings = split_top_level(units_and_endgroups[0])
    endgroups = split_top_level(units_and_endgroups[1]) if len(units_and_endgroups) == 2 else []
    if not unit_strings or any(not s for s in unit_strings):
        return {"ok": False, "reason": "empty_repeat_unit"}
    return {"ok": True, "terminal_left": left, "terminal_right": right,
            "repeat_units_raw": unit_strings, "endgroups_raw": endgroups,
            "contains_alternatives": len(unit_strings) > 1,
            "has_internal_endgroups": bool(endgroups)}


def map_unit_to_psmiles(raw):
    """Site-marked PSMILES candidate, not lossless BigSMILES translation.

    All descriptors (including numbered variants) are recorded before mapping.
    Only units with exactly two supported external attachment descriptors and
    no unexplained bracket/bonding syntax are deemed candidate-valid.
    """
    matches = list(DESC_PATTERN.finditer(raw))
    descriptors = [m.group(0) for m in matches]
    if len(descriptors) != 2:
        return {"status": "ambiguous_attachment_count", "n_sites": len(descriptors),
                "descriptors": descriptors, "candidate": None, "rdkit_valid": False}
    if any(d == "[]" for d in descriptors):
        return {"status": "empty_repeat_unit_descriptor", "n_sites": len(descriptors),
                "descriptors": descriptors, "candidate": None, "rdkit_valid": False}
    if any(re.search(r"\d", d) for d in descriptors):
        return {"status": "numbered_descriptor_manual_review", "n_sites": len(descriptors),
                "descriptors": descriptors, "candidate": None, "rdkit_valid": False}
    candidate = DESC_PATTERN.sub("*", raw)
    mol = Chem.MolFromSmiles(candidate)
    if mol is None:
        return {"status": "rdkit_parse_failed", "n_sites": len(descriptors),
                "descriptors": descriptors, "candidate": candidate, "rdkit_valid": False}
    if sum(a.GetAtomicNum() == 0 for a in mol.GetAtoms()) != 2:
        return {"status": "rdkit_not_two_wildcards", "n_sites": len(descriptors),
                "descriptors": descriptors, "candidate": candidate, "rdkit_valid": False}
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return {"status": "candidate_parseable", "n_sites": len(descriptors),
            "descriptors": descriptors, "candidate": candidate,
            "canonical_candidate": canonical, "rdkit_valid": True}


def stage1_vocab(path):
    if path is None:
        return {"status": "not_provided", "message": "Supply --stage1-checkpoint to validate exact Stage 1 vocabulary"}, None
    if not path.is_file():
        return {"status": "checkpoint_not_found", "path": str(path)}, None
    try:
        import torch
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        vocab = checkpoint["vocab"]
        config = checkpoint["model_config"]
        if not isinstance(vocab, dict):
            raise TypeError("checkpoint vocab is not a dict")
        return {"status": "ok", "path": str(path), "sha256": sha256(path),
                "vocab_size": len(vocab), "model_config": config}, vocab
    except Exception as exc:
        return {"status": "checkpoint_read_failed", "error": str(exc)}, None


def candidate_token_audit(candidate, vocab):
    tokens = STAGE1_SMILES_REGEX.findall(candidate)
    roundtrip = "".join(tokens) == candidate
    unknown = [token for token in tokens if vocab is not None and token not in vocab]
    return {"token_count": len(tokens), "roundtrip": roundtrip,
            "unknown_tokens": sorted(set(unknown)),
            "unknown_count": len(unknown),
            "vocab_check": "checked" if vocab is not None else "not_checked"}


def evaluate_unique_bigsmiles(text, vocab):
    parsed = get_bracket_sections(text)
    result = {"input": text, "parse_ok": parsed["ok"],
              "external_fragments": parsed.get("outside", []),
              "blocks": [], "full_conversion_status": None,
              "two_block_candidates": None}
    if not parsed["ok"]:
        result["full_conversion_status"] = parsed["reason"]
        return result
    result["n_stochastic_objects"] = len(parsed["blocks"])
    external = [s for s in parsed["outside"] if s.strip()]
    result["has_external_fragments"] = bool(external)
    result["external_nonempty"] = external
    all_units_valid = True
    has_alternatives = False
    has_internal_endgroups = False
    one_per_block = True
    for raw in parsed["blocks"]:
        info = split_object(raw)
        block = {"raw": raw, "grammar": info, "repeat_unit_candidates": []}
        if info["ok"]:
            has_alternatives |= bool(info["contains_alternatives"])
            has_internal_endgroups |= bool(info["has_internal_endgroups"])
            one_per_block &= len(info["repeat_units_raw"]) == 1
            for unit in info["repeat_units_raw"]:
                candidate = map_unit_to_psmiles(unit)
                if candidate["rdkit_valid"]:
                    candidate["stage1_tokenizer"] = candidate_token_audit(candidate["candidate"], vocab)
                else:
                    all_units_valid = False
                block["repeat_unit_candidates"].append(candidate)
        else:
            all_units_valid = False
        result["blocks"].append(block)

    result["has_alternative_repeat_units"] = has_alternatives
    result["has_internal_endgroups"] = has_internal_endgroups
    result["all_repeat_units_rdkit_valid"] = all_units_valid
    result["single_repeat_unit_per_block"] = one_per_block
    two_blocks = len(result["blocks"]) == 2
    if not two_blocks:
        status = "not_two_stochastic_blocks"
    elif not all_units_valid:
        status = "repeat_unit_conversion_failed"
    elif has_alternatives:
        status = "multiple_repeat_unit_alternatives"
    elif has_internal_endgroups:
        status = "internal_endgroups_manual_review"
    elif external:
        status = "external_fragments_manual_review"
    elif not one_per_block:
        status = "non_single_repeat_unit"
    else:
        status = "two_block_psmiles_candidates_require_chemistry_review"
    result["full_conversion_status"] = status
    if two_blocks and all_units_valid and one_per_block:
        result["two_block_candidates"] = [b["repeat_unit_candidates"][0]["canonical_candidate"]
                                          for b in result["blocks"]]
    result["warning"] = "Plausible site-marked repeat-unit candidates are not validated full-polymer equivalences; original bonding orientation/sequence and end groups remain essential."
    return result


def analyze_rows(df, conversion):
    statuses = Counter()
    phase_distribution = Counter()
    per_status_phases = defaultdict(Counter)
    by_structure = defaultdict(set)
    row_validity = Counter()
    for row in df[["BigSMILES", "phase1"]].itertuples(index=False):
        bigsmiles = str(row.BigSMILES)
        phase = str(row.phase1).strip().lower()
        status = conversion[bigsmiles]["full_conversion_status"]
        statuses[status] += 1
        phase_distribution[phase] += 1
        per_status_phases[status][phase] += 1
        by_structure[bigsmiles].add(phase)
    for field in ("f1", "f2", "Mn", "T", "T_anneal", "D", "N"):
        if field in df:
            val = pd.to_numeric(df[field], errors="coerce")
            row_validity[field] = int(val.notna().sum())
    composition = {}
    if "f1" in df and "f2" in df:
        f1 = pd.to_numeric(df.f1, errors="coerce")
        f2 = pd.to_numeric(df.f2, errors="coerce")
        valid = f1.notna() & f2.notna()
        sums = f1[valid] + f2[valid]
        composition = {"n_both": int(valid.sum()), "mean_f1_plus_f2": float(sums.mean()),
                       "fraction_abs_sum_minus_one_gt_0p05": float(((sums - 1).abs() > .05).mean()),
                       "fraction_outside_0_to_1": float(((f1[valid] < 0) | (f1[valid] > 1) |
                                                         (f2[valid] < 0) | (f2[valid] > 1)).mean())}
    return {"n_rows": len(df), "n_unique_bigsmiles": len(conversion),
            "row_status_counts": dict(statuses),
            "phase1_distribution": dict(phase_distribution),
            "phase_by_conversion_status": {s: dict(v) for s, v in per_status_phases.items()},
            "phase_diversity": {"n_structures_with_multiple_phase1": sum(len(v) > 1 for v in by_structure.values()),
                                "fraction_structures_with_multiple_phase1": sum(len(v) > 1 for v in by_structure.values()) / max(1, len(by_structure))},
            "numeric_condition_observation_counts": dict(row_validity),
            "composition_validation": composition}


def summary_table(conversion, frequencies):
    return [
        {"bigsmiles": text, "rows": int(frequencies[text]),
         "status": result["full_conversion_status"],
         "n_blocks": result.get("n_stochastic_objects", 0),
         "block_repeat_units": [len(b["grammar"].get("repeat_units_raw", [])) for b in result["blocks"]],
         "external_fragments": result.get("external_nonempty", []),
         "psmiles_candidates": result.get("two_block_candidates"),
         "manual_review_required": True}
        for text, result in conversion.items()
    ]


def visualization(conversion, frequencies, rows, checkpoint_audit, out):
    fig, axes = plt.subplots(3, 3, figsize=(19, 14), constrained_layout=True)
    ax = axes.ravel()
    fig.suptitle("Stage 2B.0 | BigSMILES adapter reliability", fontsize=18)
    statuses = Counter(r["full_conversion_status"] for r in conversion.values())
    ordered = statuses.most_common()
    short = [name.replace("_", " ")[:29] for name, _ in ordered]
    ax[0].barh(range(len(ordered)), [v for _, v in ordered], color="#4b91ad")
    ax[0].set_yticks(range(len(ordered)), short)
    ax[0].invert_yaxis()
    ax[0].set_title("A | Unique BigSMILES by conversion status")

    # B number of blocks
    block_counts = Counter(r.get("n_stochastic_objects", 0) for r in conversion.values())
    ax[1].bar([str(x) for x in sorted(block_counts)], [block_counts[x] for x in sorted(block_counts)], color="#dfa04b")
    ax[1].set_xlabel("Top-level stochastic blocks")
    ax[1].set_title("B | Parsed block count")

    # C repeat-unit multiplicity
    repeat_counts = Counter()
    for result in conversion.values():
        for block in result["blocks"]:
            if block["grammar"].get("ok"):
                repeat_counts[len(block["grammar"]["repeat_units_raw"])] += 1
    ax[2].bar([str(k) for k in sorted(repeat_counts)], [repeat_counts[k] for k in sorted(repeat_counts)], color="#75a7a0")
    ax[2].set_xlabel("Alternative repeat units per block")
    ax[2].set_title("C | Stochastic alternatives")

    # D external fragments
    outside = sum(r.get("has_external_fragments", False) for r in conversion.values())
    ax[3].bar(["No external", "Has external"], [len(conversion)-outside, outside], color=["#6ea78b", "#c98773"])
    ax[3].set_title("D | Non-stochastic exterior fragments")

    # E repeat-unit RDKit parser status
    statuses_units = Counter()
    for result in conversion.values():
        for b in result["blocks"]:
            for c in b["repeat_unit_candidates"]:
                statuses_units[c["status"]] += 1
    labels = [k.replace("_", " ")[:24] for k, _ in statuses_units.most_common()]
    ax[4].barh(range(len(labels)), [v for _, v in statuses_units.most_common()], color="#a283b4")
    ax[4].set_yticks(range(len(labels)), labels)
    ax[4].invert_yaxis()
    ax[4].set_title("E | Repeat-unit candidate checks")

    # F phase distribution
    phase = Counter(rows["phase1_distribution"])
    common = phase.most_common(8)
    ax[5].bar(range(len(common)), [v for _, v in common], color="#599eb4")
    ax[5].set_xticks(range(len(common)), [k[:10] for k, _ in common], rotation=25, ha="right")
    ax[5].set_title("F | BCP phase1 row counts")

    # G sample frequency
    ax[6].hist(list(frequencies.values), bins=20, color="#92a56c")
    ax[6].set_xlabel("Rows / unique BigSMILES")
    ax[6].set_title("G | Repeated structures")

    # H conversion coverage by rows
    st = Counter(rows["row_status_counts"])
    top = st.most_common(8)
    ax[7].barh(range(len(top)), [v for _, v in top], color="#e3a351")
    ax[7].set_yticks(range(len(top)), [x.replace("_", " ")[:26] for x, _ in top])
    ax[7].invert_yaxis()
    ax[7].set_title("H | Affected experimental rows")

    # I exact pretrained tokenizer OOV
    length = []
    oov = []
    for result in conversion.values():
        for b in result["blocks"]:
            for u in b["repeat_unit_candidates"]:
                info = u.get("stage1_tokenizer")
                if info:
                    length.append(info["token_count"])
                    if info["vocab_check"] == "checked":
                        oov.append(info["unknown_count"])
    if checkpoint_audit["status"] == "ok" and oov:
        ax[8].hist(oov, bins=range(0, max(oov)+2), color="#679ab7")
        ax[8].set_xlabel("Unknown tokens / candidate")
    elif length:
        ax[8].hist(length, bins=18, color="#679ab7")
        ax[8].set_xlabel("Tokens / candidate (vocab unchecked)")
    else:
        ax[8].text(.5, .5, "No parseable candidates", ha="center", transform=ax[8].transAxes)
    ax[8].set_title("I | Stage 1 tokenizer compatibility")

    fig.savefig(out, dpi=175, bbox_inches="tight")
    plt.close(fig)


def main():
    args = args_parser()
    source = locate_input(args.input)
    output_dir = (args.output or Path(__file__).resolve().parent / "stage2b_0_outputs").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_out = output_dir / "2_b_adapter_validation.json"
    png_out = output_dir / "2_b_adapter_validation.png"
    data = pd.read_excel(source, sheet_name=args.sheet, header=args.header_row)
    data.columns = [str(c).strip() for c in data.columns]
    missing = [col for col in ("BigSMILES", "phase1") if col not in data.columns]
    if missing:
        raise ValueError(f"BCPs sheet missing fields: {missing}; first columns={data.columns[:20].tolist()}")
    n_original = len(data)
    data = data.loc[data.BigSMILES.notna()].copy()
    data["BigSMILES"] = data.BigSMILES.astype(str).str.strip()
    frequency = data.BigSMILES.value_counts()
    ckpt_info, vocab = stage1_vocab(args.stage1_checkpoint)
    print(f"[DATA] {len(data):,}/{n_original:,} rows; {len(frequency)} unique BigSMILES", flush=True)
    print(f"[STAGE1] Vocabulary: {ckpt_info['status']}", flush=True)
    conversion = {}
    for idx, text in enumerate(frequency.index):
        conversion[text] = evaluate_unique_bigsmiles(text, vocab)
        if (idx + 1) % 20 == 0:
            print(f"[ADAPTER] audited {idx+1}/{len(frequency)} unique structures", flush=True)
    rows = analyze_rows(data, conversion)
    summary = summary_table(conversion, frequency)
    status_unique = dict(Counter(item["status"] for item in summary))
    n_candidates = sum(v.get("two_block_candidates") is not None for v in conversion.values())
    n_strict = status_unique.get("two_block_psmiles_candidates_require_chemistry_review", 0)
    token_candidates = [u["stage1_tokenizer"] for r in conversion.values() for b in r["blocks"]
                        for u in b["repeat_unit_candidates"] if "stage1_tokenizer" in u]
    result = {
        "stage": "2B.0_bigsmiles_adapter_validation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"file": str(source), "sha256": sha256(source), "sheet": args.sheet,
                  "header_row": args.header_row, "rows_all": n_original},
        "stage1_checkpoint": ckpt_info,
        "summary": {"unique_structures": len(frequency), "unique_status_counts": status_unique,
                    "two_block_candidate_structures": n_candidates,
                    "strict_simple_case_candidates_need_manual_review": n_strict,
                    "candidate_coverage_fraction_unique": n_candidates / len(frequency),
                    "candidate_coverage_fraction_rows": sum(int(frequency[k]) for k,r in conversion.items()
                                                             if r.get("two_block_candidates") is not None) / len(data),
                    "tokenizer_candidate_count": len(token_candidates),
                    "tokenizer_unknown_count": sum(v["unknown_count"] for v in token_candidates) if vocab is not None else None,
                    "tokenizer_checked": vocab is not None,
                    "full_polymer_lossless_conversion_count": 0,
                    "full_conversion_claim": "NOT VERIFIED: no automatic lossless BigSMILES-to-PSMILES equivalence is asserted."},
        "experimental_rows": rows,
        "mapping_summary": summary,
        "complete_unique_structure_audit": list(conversion.values()),
        "warnings": [
            "BigSMILES encodes stochastic ensemble and bonding constraints; two site-marked repeat-unit candidates cannot recover full chain ensemble.",
            "Do not discard exterior structures/end groups, alternative repeat units, or descriptor polarity without a justified mapping.",
            "RDKit parses PSMILES candidates but cannot certify chemically equivalent polymer ensemble.",
            "Do not train Stage 2B on manual-review cases until chemistry validation or an alternative native BigSMILES encoder is established.",
            "Stage 1 tokenizer vocabulary cannot be certified without --stage1-checkpoint.",
        ],
        "outputs": {"json": json_out.name, "png": png_out.name},
    }
    visualization(conversion, frequency, rows, ckpt_info, png_out)
    json_out.write_text(json.dumps(sanitize_json(result), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[SUMMARY] two-block PSMILES candidate structures: {n_candidates}/{len(frequency)}", flush=True)
    print(f"[SUMMARY] simple candidates requiring chemistry review: {n_strict}/{len(frequency)}", flush=True)
    print(f"[DONE] {json_out}", flush=True)
    print(f"[DONE] {png_out}", flush=True)


if __name__ == "__main__":
    main()
