#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 0.5 | Deep data / structure / task-grain audit before Stage1 retraining.

Read-only inspection of BCPs.xlsx, SelfAssembly.csv, and SpinDB.csv. No model
weights, no training, no modification of originals, no invented PSMILES.
Output: one JSON + 3x3 PNG; optional candidate review manifest CSV.
Works on local CPU with numpy, pandas, matplotlib, openpyxl; RDKit optional.
The audit is intentionally independent of PyTorch / Stage1 checkpoint.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib,importlib.util,json,re,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
except ImportError:
    Chem=None;rdFingerprintGenerator=None

HERE=Path(__file__).resolve().parent
def load_c0():
    path=HERE/"2_c_0_multidataset_audit.py"
    if not path.is_file():raise FileNotFoundError(f"Put previous companion {path.name} beside this script")
    spec=importlib.util.spec_from_file_location("stage05_c0",path)
    mod=importlib.util.module_from_spec(spec);sys.modules["stage05_c0"]=mod
    spec.loader.exec_module(mod);return mod
c0=load_c0()
NAMES=("BCPs","SelfAssembly","SpinDB")
FIELDS={"BCPs":["f1","f2","Mn","T"],
        "SelfAssembly":list(c0.SELF_PROCESSES),"SpinDB":list(c0.SPIN_PROCESSES)}
TARGETS={"BCPs":["phase1"],"SelfAssembly":list(c0.SELF_TARGETS),
         "SpinDB":list(c0.SPIN_TARGETS)}
STRUCT={"BCPs":["BigSMILES"],"SelfAssembly":["Polymer_A","Polymer_B"],
        "SpinDB":["polymer(s)"]}
EXPECTED_GROUP={"BCPs":"BigSMILES","SelfAssembly":"Polymer_A+Polymer_B",
                "SpinDB":"polymer(s)"}

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--bcp",type=Path,default=None)
    p.add_argument("--self-assembly",type=Path,default=None)
    p.add_argument("--spindb",type=Path,default=None)
    p.add_argument("--bcp-sheet",default="diblock")
    p.add_argument("--bcp-header-row",type=int,default=1)
    p.add_argument("--output",type=Path,default=HERE/"stage0_5_outputs")
    p.add_argument("--max-raw-length",type=int,default=256,
                   help="Stage1 previous max tokenizer length; here only a lower-bound text-length proxy")
    p.add_argument("--min-group-size",type=int,default=5)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--save-review-csv",action="store_true",help="Optional unresolved names/structures review CSV")
    return p.parse_args()

def finite(x):
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.floating,)):return finite(float(x))
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,float) and not np.isfinite(x):return None
    if isinstance(x,dict):return {str(k):finite(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [finite(v) for v in x]
    return x

def norm(x):
    if pd.isna(x):return "<MISSING>"
    s=re.sub(r"\s+"," ",str(x).strip()).upper()
    return s if s else "<MISSING>"

def entropy(counts):
    x=np.asarray(list(counts),dtype=float)
    if not x.size or x.sum()<=0:return None
    p=x[x>0]/x.sum();return float(np.exp(-np.sum(p*np.log(p))))

def group_keys(name,f):
    if name=="BCPs":return f["BigSMILES"].map(norm)
    if name=="SelfAssembly":return f["Polymer_A"].map(norm)+" || "+f["Polymer_B"].map(norm)
    return f["polymer(s)"].map(norm)

def coverage(s):
    return float(c0.is_present(s).mean())

def longest_raw(s):
    return int(s.astype("string").fillna("").str.len().max()) if len(s) else 0

def bigsmiles_syntax(text):
    """Lexical sanity ONLY; balanced delimiters do not imply BigSMILES validity."""
    if text=="<MISSING>":return "missing"
    if "{" not in text or "}" not in text:return "no_stochastic_object"
    counts=(("{","}"),("[","]"),("(",")"))
    for left,right in counts:
        balance=0
        for ch in text:
            if ch==left:balance+=1
            elif ch==right:balance-=1
            if balance<0:return "unbalanced_delimiters"
        if balance:return "unbalanced_delimiters"
    if text.count("{")!=2:return "non_two_stochastic_objects"
    return "two_object_lexically_balanced_not_grammar_verified"

def named_polymer_inventory(name,f):
    rows=[]
    if name=="BCPs":return rows
    for col in STRUCT[name]:
        for val,ct in f[col].map(norm).value_counts().items():
            original=val
            meta=c0.mapping_for_name(val,name)
            rows.append({"dataset":name,"column":col,"name":original,"rows":int(ct),
                         "candidate":meta["psmiles_candidate"],
                         "status":meta["mapping_status"],"issue":meta["issue"],
                         "approved_for_training":False})
    return rows

def numeric_diagnostics(f,columns):
    result={}
    for col in columns:
        if col not in f:result[col]={"available":False};continue
        # Pandas nullable/NumPy bool targets (e.g. SpinDB formation_stable)
        # must be converted to float before percentile interpolation.
        v=pd.to_numeric(f[col],errors="coerce").astype("float64")
        valid=v[np.isfinite(v)].to_numpy(dtype=np.float64)
        numeric_rate=float(len(valid)/max(len(f),1))
        if len(valid)>=4:
            q1,q3=np.quantile(valid,[.25,.75]);iqr=q3-q1
            out=int(((valid<q1-3*iqr)|(valid>q3+3*iqr)).sum()) if iqr>0 else 0
        else:out=0
        result[col]={"available":True,"numeric_fraction":numeric_rate,
                     "distinct_numeric":int(np.unique(valid).size),"outlier_3IQR":out,
                     "quantiles":[float(v) for v in np.quantile(valid,[0,.05,.25,.5,.75,.95,1])] if len(valid) else None,
                     "nonpositive":int((valid<=0).sum())}
    return result

def audit(name,f):
    missing_columns=[c for c in STRUCT[name]+TARGETS[name]+FIELDS[name] if c not in f]
    if missing_columns:raise KeyError(f"{name}: missing required columns {missing_columns}")
    keys=group_keys(name,f);ct=keys.value_counts()
    col_coverage={str(k):coverage(f[k]) for k in f.columns}
    input_columns=list(dict.fromkeys(STRUCT[name]+FIELDS[name]))
    full=f.astype("string").fillna("<NA>").apply(lambda col:col.str.strip())
    duplicates_exact=int(full.duplicated().sum())
    feature=f[input_columns].astype("string").fillna("<NA>").apply(lambda col:col.str.strip())
    unique_input=int(len(feature.drop_duplicates()))
    # Targets have separate semantics across datasets; never conflate units.
    target_diag=numeric_diagnostics(f,TARGETS[name])
    process_diag=numeric_diagnostics(f,FIELDS[name])
    scalar=[]
    for c in TARGETS[name]:
        if c in f:
            vals=pd.to_numeric(f[c],errors="coerce").astype("float64")
            if vals.notna().sum()>0:scalar.append(c)
    # Same input with conflicting labels may represent true technical repeats;
    # flag for provenance, do not automatically deduplicate.
    conflict={}
    hashed=pd.util.hash_pandas_object(feature,index=False)
    for c in scalar:
        y=pd.to_numeric(f[c],errors="coerce").astype("float64")
        grouped=pd.DataFrame({"key":hashed,"y":y}).groupby("key")["y"]
        ranges=grouped.max()-grouped.min()
        conflict[c]={"n_input_configs_with_nonzero_target_range":int((ranges>1e-10).sum()),
                     "largest_target_range":float(ranges.max()) if ranges.notna().any() else None}
    source_info={"rows":len(f),"columns":len(f.columns),
          "all_columns":list(f.columns),"required_column_coverage":{c:col_coverage[c] for c in input_columns+TARGETS[name]},
          "overall_exact_duplicate_rows":duplicates_exact,
          "unique_input_configurations":unique_input,
          "duplicate_input_rows":int(len(f)-unique_input),
          "same_input_different_target":conflict,
          "structure_groups":int(len(ct)),"group_label":EXPECTED_GROUP[name],
          "largest_group_rows":int(ct.max()),"largest_group_fraction":float(ct.max()/len(f)),
          "singletons":int((ct==1).sum()),"groups_with_at_least_min_rows":int((ct>=5).sum()),
          "effective_group_count":entropy(ct.values),
          "top_groups":[{"key":str(k)[:140],"n":int(v)} for k,v in ct.head(10).items()],
          "structure_column_unique_values":{c:int(f[c].map(norm).nunique()) for c in STRUCT[name]},
          "group_row_counts":ct.tolist(),
          "target_statistics":target_diag,"process_statistics":process_diag,
          "group_keys":keys.tolist()}
    if name=="BCPs":
        raw=f["BigSMILES"].map(norm)
        syntax=raw.map(bigsmiles_syntax)
        source_info["structure_lexical_audit"]={
            "counts":{k:int(v) for k,v in syntax.value_counts().items()},
            "max_raw_chars":longest_raw(f["BigSMILES"]),
            "chars_exceed_256":int((f["BigSMILES"].astype("string").str.len()>256).sum()),
            "warning":"Not a true grammar parse or Stage1 token-length test; requires authoritative BigSMILES adapter"}
    else:
        inv=named_polymer_inventory(name,f)
        source_info["name_mapping_inventory"]=inv
        mapped=sum(r["rows"] for r in inv if r["candidate"] is not None)
        all_count=sum(r["rows"] for r in inv)
        source_info["provisional_name_to_psmiles_row_slot_rate"]=float(mapped/all_count) if all_count else 0
        source_info["warning"]="Candidate mapping not chemically reviewed; do not treat provisional mapping as ground truth"
    return source_info

def split_risk(name,info):
    n=info["rows"];sizes=np.array(info["group_row_counts"],dtype=int)
    frac=sizes/n
    # Expected probability two distinct random rows share group identity.
    same=float(np.sum(sizes*(sizes-1))/(n*(n-1))) if n>1 else None
    # If split is row-wise, groups spanning train and test are common.
    expected_leak=0.
    for s in sizes:
        expected_leak+=(s/n)*(1-.8**max(0,s-1))
    return {"random_two_rows_share_group":same,
            "approx_fraction_rows_with_same_group_on_other_side_80_20":float(expected_leak),
            "group_disjoint_split_required":True,
            "five_fold_group_split_possible":int(len(sizes))>=5,
            "small_group_warning":int((sizes<5).sum()),
            "interpretation":"Heuristic probability, not an actual stratified/group-held-out fold"}

def stage1_readiness(info,name):
    issues=[];raw=info["rows"]
    coverage_min=min(info["required_column_coverage"][k] for k in STRUCT[name])
    if coverage_min<.95:issues.append({"severity":"high","issue":"structure_field_missingness","fraction":1-coverage_min})
    if info["effective_group_count"]<10:
        issues.append({"severity":"high","issue":"low_effective_structural_diversity",
                       "effective_groups":info["effective_group_count"]})
    if info["largest_group_fraction"]>.4:
        issues.append({"severity":"high","issue":"dominant_chemistry_overrepresented",
                       "fraction":info["largest_group_fraction"]})
    if name=="BCPs":
        lex=info["structure_lexical_audit"]["counts"]
        good=lex.get("two_object_lexically_balanced_not_grammar_verified",0)
        if good<raw*.95:issues.append({"severity":"high","issue":"BigSMILES_lexical_or_architecture_issues",
                                       "rough_candidate_fraction":good/max(raw,1)})
    else:
        if info["provisional_name_to_psmiles_row_slot_rate"]<.95:
            issues.append({"severity":"high","issue":"name_to_repeat_unit_mapping_incomplete",
                           "mapping_rate":info["provisional_name_to_psmiles_row_slot_rate"]})
        issues.append({"severity":"medium","issue":"candidate_repeat_units_not_chemistry_approved"})
    if info["duplicate_input_rows"]>0:
        issues.append({"severity":"medium","issue":"repeated_input_configs",
                       "n":info["duplicate_input_rows"]})
    return {"status":"HOLD_FOR_REVIEW" if any(e["severity"]=="high" for e in issues)
                     else "PROVISIONAL_REVIEW_REQUIRED", "issues":issues,
            "cannot_certify":{"BigSMILES_full_grammar":True,"Stage1_token_OOV":True,
                              "chemical_repeat_unit_correctness":True}}

def plot(audits,readiness,out):
    fig,ax=plt.subplots(3,3,figsize=(19,14.6),constrained_layout=True)
    fig.suptitle("Stage 0.5 | Data integrity & Stage1 pretraining readiness",fontsize=19)
    colors=["#4e91a8","#82a797","#d79b55"]
    def bars(axis,values,title):
        axis.bar(NAMES,values,color=colors);axis.set_title(title)
    bars(ax[0,0],[audits[n]["rows"] for n in NAMES],"A | Rows / observations")
    bars(ax[0,1],[audits[n]["structure_groups"] for n in NAMES],"B | Unique structural identity proxies")
    bars(ax[0,2],[audits[n]["effective_group_count"] for n in NAMES],"C | Effective number of structure groups")
    bars(ax[1,0],[audits[n]["largest_group_fraction"] for n in NAMES],"D | Largest-chemistry row fraction")
    ax[1,0].set_ylim(0,1)
    bars(ax[1,1],[audits[n]["duplicate_input_rows"]/max(1,audits[n]["rows"]) for n in NAMES],
         "E | Repeated input-configuration row fraction")
    ax[1,1].set_ylim(0,1)
    cover=np.array([[min(audits[n]["required_column_coverage"][k] for k in STRUCT[n]),
                     np.mean([audits[n]["required_column_coverage"][k] for k in FIELDS[n]]),
                     np.mean([audits[n]["required_column_coverage"][k] for k in TARGETS[n]])] for n in NAMES])
    h=ax[1,2].imshow(cover,vmin=0,vmax=1,aspect="auto",cmap="YlGnBu")
    ax[1,2].set_xticks(range(3),["Structures","Processes","Targets"])
    ax[1,2].set_yticks(range(3),NAMES)
    for i in range(3):
        for j in range(3):ax[1,2].text(j,i,f"{cover[i,j]:.2f}",ha="center",va="center",fontsize=10)
    ax[1,2].set_title("F | Required field coverage")
    bars(ax[2,0],[audits[n]["split_risk"]["approx_fraction_rows_with_same_group_on_other_side_80_20"]
                  for n in NAMES],"G | Estimated row-split chemical leakage risk")
    ax[2,0].set_ylim(0,1)
    ax[2,1].bar(NAMES,[sum(e["severity"]=="high" for e in readiness[n]["issues"])
                             for n in NAMES],color=colors)
    ax[2,1].set_title("H | High-severity readiness flags")
    mapped=[]
    for n in NAMES:
        if n=="BCPs":
            x=audits[n]["structure_lexical_audit"]["counts"]
            mapped.append(x.get("two_object_lexically_balanced_not_grammar_verified",0)/audits[n]["rows"])
        else:mapped.append(audits[n]["provisional_name_to_psmiles_row_slot_rate"])
    bars(ax[2,2],mapped,"I | Rough structure bridge coverage (NOT validated)")
    ax[2,2].set_ylim(0,1)
    for axis in ax.flat:axis.grid(axis="y",alpha=.14)
    fig.savefig(out,dpi=165,bbox_inches="tight");plt.close(fig)

def main():
    args=cli()
    options={"BCPs":args.bcp,"SelfAssembly":args.self_assembly,"SpinDB":args.spindb}
    paths={n:c0.locate_file(n,options[n],args.data_dir) for n in NAMES}
    frames={"BCPs":pd.read_excel(paths["BCPs"],sheet_name=args.bcp_sheet,
                                  header=args.bcp_header_row),
            "SelfAssembly":pd.read_csv(paths["SelfAssembly"],sep=";",low_memory=False),
            "SpinDB":pd.read_csv(paths["SpinDB"],sep=",",low_memory=False)}
    for df in frames.values():df.columns=[str(c).strip() for c in df.columns]
    audits={};readiness={};review=[]
    for n in NAMES:
        audits[n]=audit(n,frames[n])
        audits[n]["split_risk"]=split_risk(n,audits[n])
        readiness[n]=stage1_readiness(audits[n],n)
        review.extend(audits[n].get("name_mapping_inventory",[]))
        print(f"[AUDIT] {n}: rows={audits[n]['rows']} "
              f"structure_groups={audits[n]['structure_groups']} "
              f"effective={audits[n]['effective_group_count']:.2f} "
              f"status={readiness[n]['status']}",flush=True)
    for n in NAMES:
        audits[n].pop("group_keys",None) # keep report lightweight
        audits[n].pop("group_row_counts",None)
    output=args.output.expanduser().resolve();output.mkdir(parents=True,exist_ok=True)
    js=output/"0_5_pretraining_readiness_audit.json"
    png=output/"0_5_pretraining_readiness_audit.png"
    report={"stage":"0.5","created_utc":datetime.now(timezone.utc).isoformat(),
        "purpose":"Pre-Stage1 GPU retraining readiness; read-only and no target leakage", 
        "files":{n:{"path":str(paths[n]),"sha256":c0.sha256(paths[n])} for n in NAMES},
        "audits":audits,"readiness":readiness,
        "high_priority_next_actions":[
            "Validate BigSMILES grammar and stochastic connectivity with the existing hierarchical parser, not delimiter counts",
            "Chemist-approve named-polymer-to-repeat-unit candidates; retain unresolved identities as missing",
            "Deduplicate only genuine duplicate records, retain legitimate repeated measurements with provenance",
            "Define chemical group-disjoint splits before Stage1 training and Stage2 evaluation",
            "Compute Stage1 tokenizer OOV, sequence truncation and masked-token coverage once actual vocab/config is available",
            "Pre-register Stage1 representation probes (effective rank, nearest-group retrieval, linear probe and random-encoder control)"],
        "limitations":["Distinct group count is a proxy, not molecular fingerprint diversity",
                       "Named-polymer mapping is provisional and not certified",
                       "Structural syntax check is lexical, not a BigSMILES parser",
                       "Output does not decide by itself whether a structure is chemically correct",
                       "No Stage1 checkpoint is loaded, so no OOV or actual representation-rank claims"]}
    js.write_text(json.dumps(finite(report),indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    plot(audits,readiness,png)
    if args.save_review_csv:
        csv=output/"0_5_manual_structure_review.csv"
        pd.DataFrame(review).to_csv(csv,index=False,encoding="utf-8-sig")
        print(f"[REVIEW] {csv}",flush=True)
    print(f"[DONE] JSON={js}\n       PNG={png}\n       No source files changed",flush=True)

if __name__=="__main__":main()
