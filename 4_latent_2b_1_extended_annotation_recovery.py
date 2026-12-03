#!/usr/bin/env python
'''Bath structure recovery, stage 4_latent_2b_1.
Consumes the previous Stage 2b JSON (all metadata, not target-driven repair).
Uses Stage 2b RDKit / tokenizer helpers. Writes one JSON and one PNG only.
No source mutation. Name-derived candidates are NOT verified specimen identities.
'''
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, math, re, sys
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem, rdBase

# Exact source-name templates curated from Stage 2b's record snapshot.
# Name guard prevents accidental application to different datasets/renumbered IDs.
# Rationale: ordinary constitutional repeat unit; no tacticity implied.
TEMPLATES = {'Poly(1,2-ethylene carbonate)': '*OCCOC(=O)*',
 'Poly(1,2-propylene carbonate) , PPC': '*OCC(C)OC(=O)*',
 'Poly(1,4-butylene adipate)': '*OCCCCOC(=O)CCCCC(=O)*',
 'Poly(1,4-cyohexanecarbonate)': '*OC1CCC(OC(=O)*)CC1',
 'Poly(1,4-phenyl ether), PPE': '*Oc1ccc(*)cc1',
 'Poly(1,4-phenylene ether ether sulfone), PEE': '*Oc1ccc(Oc2ccc(S(=O)(=O)c3ccc(*)cc3)cc2)cc1',
 'Poly(1,4-phenylene ether-sulfone), PES': '*Oc1ccc(S(=O)(=O)c2ccc(*)cc2)cc1',
 'Poly(1,4-phenylene sulfide), PPS': '*Sc1ccc(*)cc1',
 'Poly(1,5-pentylene carbonate)': '*OCCCCCOC(=O)*',
 'Poly(1,6-hexylene carbonate)': '*OCCCCCCOC(=O)*',
 'Poly(1,8-octylene carbonate)': '*OCCCCCCCCOC(=O)*',
 'Poly(1-chloromethyl)ethylene oxide)': '*CC(CCl)O*',
 'Poly(2,2,3,3-tetrafluoropropyl acrylate)': '*CC(C(=O)OCC(F)(F)C(F)F)*',
 'Poly(2,2,3,3-tetrafluoropropyl methacrylate)': '*CC(C)(C(=O)OCC(F)(F)C(F)F)*',
 'Poly(2,6-dimethyl-p-phenylene oxide), PPO': '*Oc1c(C)cc(*)cc1C',
 'Poly(2,6-diphenyl-p-phenylene oxide)': '*Oc1c(-c2ccccc2)cc(*)cc1-c3ccccc3',
 'Poly(2-chloro-p-xylylene)': '*Cc1c(Cl)cc(C*)cc1',
 'Poly(2-cyanobutyl acrylate)': '*CC(C(=O)OCC(C#N)CC)*',
 'Poly(2-hydroxypropyl methacrylate)': '*CC(C)(C(=O)OCC(O)C)*',
 'Poly(2-phenylethyl methacrylate)': '*CC(C)(C(=O)OCCc1ccccc1)*',
 "Poly(4,4'-thiodiphenylene carbonate)": '*Oc1ccc(Sc2ccc(OC(=O)*)cc2)cc1',
 'Poly(4-chlorophenyl vinyl ketone)': '*CC(C(=O)c1ccc(Cl)cc1)*',
 'Poly(4-cyanobutyl acrylate)': '*CC(C(=O)OCCCCC#N)*',
 'Poly(4-hydroxystyrene), PVAc, PVA': '*CC(c1ccc(O)cc1)*',
 'Poly(4-methoxy-2-methylstyrene)': '*CC(c1c(C)cc(OC)cc1)*',
 'Poly(4-methylpent-1-ene)': '*CC(CC(C)C)*',
 'Poly(4-tert-butylcyohexyl methacrylate)': '*CC(C)(C(=O)OC1CCC(C(C)(C)C)CC1)*',
 'Poly(8-aminooctanoic acid), Nylon 8': '*NCCCCCCCC(=O)*',
 'Poly(?-dodecanamide), Nylon 12': '*NCCCCCCCCCCCC(=O)*',
 'Poly(?-undecanamide), Nylon 11': '*NCCCCCCCCCCC(=O)*',
 'Poly(Bisphenol A carbonate)': '*Oc1ccc(C(C)(C)c2ccc(OC(=O)*)cc2)cc1',
 'Poly(Bisphenol A terephthalate)': '*Oc1ccc(C(C)(C)c2ccc(OC(=O)c3ccc(C(=O)*)cc3)cc2)cc1',
 'Poly(a-methylstyrene), PaMS': '*CC(C)(c1ccccc1)*',
 'Poly(butyl vinyl ether)': '*CC(OCCCC)*',
 'Poly(butyl vinyl thioether)': '*CC(SCCCC)*',
 'Poly(caprolactam), Nylon 6': '*NCCCCCC(=O)*',
 'Poly(cyanomethyl acrylate)': '*CC(C(=O)OCC#N)*',
 'Poly(cyohexyl acrylate)': '*CC(C(=O)OC1CCCCC1)*',
 'Poly(cyohexyl methacrylate)': '*CC(C)(C(=O)OC1CCCCC1)*',
 'Poly(cyohexylethene)': '*CC(C1CCCCC1)*',
 'Poly(decamethylene terephthalate)': '*OCCCCCCCCCCOC(=O)c1ccc(C(=O)*)cc1',
 'Poly(diethyl fumarate)': '*C(C(=O)OCC)C(C(=O)OCC)*',
 'Poly(dimethyl fumarate)': '*C(C(=O)OC)C(C(=O)OC)*',
 'Poly(dimethyl itaconate), PDMI': '*CC(C(=O)OC)(CC(=O)OC)*',
 'Poly(dipropyl fumarate)': '*C(C(=O)OCCC)C(C(=O)OCCC)*',
 'Poly(epichlorohydrin)': '*CC(CCl)O*',
 'Poly(ethyl vinyl thioether)': '*CC(SCC)*',
 'Poly(ethylene phthalate)': '*OCCOC(=O)c1ccccc1C(=O)*',
 'Poly(ethylene sulfide)': '*CCS*',
 'Poly(glycidyl methacrylate)': '*CC(C)(C(=O)OCC1CO1)*',
 'Poly(hexamethylene adipamide), Nylon 6,6': '*NCCCCCCNC(=O)CCCCC(=O)*',
 'Poly(hexamethylene sebacamide), Nylon 6,10': '*NCCCCCCNC(=O)CCCCCCCCC(=O)*',
 'Poly(hexamethylene terephthalate)': '*OCCCCCCOC(=O)c1ccc(C(=O)*)cc1',
 'Poly(hexyl vinyl ether)': '*CC(OCCCCCC)*',
 'Poly(iminoadipoyliminoheptamethylene), Nylon 7,6': '*NCCCCCCCNC(=O)CCCCC(=O)*',
 'Poly(iminosebacoyliminodecamethylene), Nylon 10,10': '*NCCCCCCCCCCNC(=O)CCCCCCCCC(=O)*',
 'Poly(isopropyl vinyl ether)': '*CC(OC(C)C)*',
 'Poly(m-phenylene terephthalamide), Nomex MPDI': '*Nc1cccc(NC(=O)c2ccc(C(=O)*)cc2)c1',
 'Poly(methyl isopropenyl ketone)': '*CC(C)(C(=O)C)*',
 'Poly(methyl vinyl thioether)': '*CC(SC)*',
 'Poly(neopentyl glycol succinate)': '*OCC(C)(C)COC(=O)CCC(=O)*',
 'Poly(nonamethylene terephthalate)': '*OCCCCCCCCCOC(=O)c1ccc(C(=O)*)cc1',
 'Poly(octyl vinyl ether)': '*CC(OCCCCCCCC)*',
 'Poly(p-phenylene terephthalamide), Kevlar, PPTA': '*Nc1ccc(NC(=O)c2ccc(C(=O)*)cc2)cc1',
 'Poly(p-phenylene), PPP': '*c1ccc(*)cc1',
 'Poly(phenoxyethyl acrylate)': '*CC(C(=O)OCCOc1ccccc1)*',
 'Poly(phenyl vinyl ketone)': '*CC(C(=O)c1ccccc1)*',
 'Poly(propyl vinyl ether)': '*CC(OCCC)*',
 'Poly(propylene sulfide), PPS': '*CC(C)S*',
 'Poly(tetrahydro furfuryl acrylate)': '*CC(C(=O)OCC1CCCO1)*',
 'Poly(tetrahydrofuran), PTHF, PTMG': '*CCCCO*',
 'Poly(tetrahydrofurfuryl methacrylate)': '*CC(C)(C(=O)OCC1CCCO1)*',
 'Poly(trimethylene glycol)': '*CCCO*',
 'Poly(vinyl acetate), PVAc, PVA': '*CC(OC(=O)C)*',
 'Poly(vinyl alcohol), PVOH, PVA': '*CC(O)*',
 'Poly(vinyl ethyl ketone)': '*CC(C(=O)CC)*',
 'Poly(vinyl formate)': '*CC(OC=O)*',
 'Poly(vinyl methyl ketone)': '*CC(C(=O)C)*',
 'Poly(vinyl phenyl sulfide)': '*CC(Sc1ccccc1)*',
 'Poly(vinyl stearate)': '*CC(OC(=O)CCCCCCCCCCCCCCCCC)*',
 'Poly[(ethylene glycol)-alt-(hexamethylene diisocyanate)],PEG 50 - HMDI': '*OCCOC(=O)NCCCCCCNC(=O)*',
 'Poly[(tetramethylene isophthalate)': '*OCCCCOC(=O)c1cccc(C(=O)*)c1',
 'Poly[(tetramethylene terephthalate)': '*OCCCCOC(=O)c1ccc(C(=O)*)cc1',
 'Poly[1-(tert-butyl)ethene]': '*CC(C(C)(C)C)*',
 'Poly[di(n-propyl) itaconate]': '*CC(C(=O)OCCC)(CC(=O)OCCC)*',
 'Polyacetal, Poly(methylene oxide), POM': '*CO*',
 'Polychloroprene, Neoprene': '*CC(Cl)=CC*',
 'Teflon, PTFE': '*C(F)(F)*'}
# Explicitly keep these cases outside automatic candidate acceptance.
REVIEW = {7:'1,4-addition assumed; microstructure/cis-trans not specified',
 116:'malformed name; epichlorohydrin constitution is plausible, verify source',
 65:'tetrachloro substitution locants require source verification; do not strip empty branches',
 101:'tetrachloro substitution locants unspecified; do not strip empty branches',
 95:'explicit (R) in name; constitutional match cannot establish stereochemical identity',
 82:'norbornene addition versus ROMP architecture not specified',
 108:'PEKK terephthalic/isophthalic sequence unspecified',
 163:'poly(p-xylene) naming/attachment topology ambiguous',
 210:'polyvinyl butyral degree of acetalization and copolymer composition unspecified',
 146:'isodecyl can denote a mixture of branched isomers',
 24:'isobornyl stereochemistry requires verification',144:'isobornyl stereochemistry requires verification',
 125:'ethylene ketone naming ambiguous; do not infer from target'}

def load_helper(root):
    p=root/'4_latent_2b_structure_annotation_audit.py'
    if not p.is_file(): raise FileNotFoundError(p)
    spec=importlib.util.spec_from_file_location('audit2b',p);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);return mod

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def token_ok(t):return None if t is None else not (t.get('error') or t.get('oov_tokens') or t.get('truncated'))

def compare(a,b,helper):
    '''Three states: True/False/None under bounded linear constitutional comparison.
    Negative result only if valid graphs and successful equal-size cycle comparison,
    or incompatible elemental ratios. Not a stereo or architecture equivalence test.'''
    if not (a['valid_linear_psmiles'] and b['valid_linear_psmiles']):return None,'invalid_or_missing_graph'
    if a.get('canonical_unmapped') and a.get('canonical_unmapped')==b.get('canonical_unmapped'):return True,'canonical_exact'
    ac,bc=a['element_counts'],b['element_counts'];na,nb=sum(ac.values()),sum(bc.values())
    if not na or not nb:return None,'empty_graph'
    if any(ac.get(k,0)*nb!=bc.get(k,0)*na for k in set(ac)|set(bc)):return False,'different_element_ratios'
    if a.get('periodic_constitution_key') and a.get('periodic_constitution_key')==b.get('periodic_constitution_key'):return True,'periodic_trimer_match'
    # Equalize atom counts, choose at least 3 repeats to avoid closure artifacts.
    n=math.lcm(na,nb);ra,rb=n//na,n//nb;mult=max(math.ceil(3/ra),math.ceil(3/rb));ra*=mult;rb*=mult
    if max(ra,rb)>18 or n*mult>600:return None,'bounded_comparison_limit'
    try:
        with rdBase.BlockLogs():
            ka=helper.periodic_key(Chem.MolFromSmiles(a['smiles']),ra);kb=helper.periodic_key(Chem.MolFromSmiles(b['smiles']),rb)
        return ka==kb,'equal_size_periodic_graph_match' if ka==kb else 'different_equal_size_periodic_graphs'
    except Exception as exc:return None,'periodic_comparison_failed:'+type(exc).__name__

# Broad indicators; count prefixes are lower-bound alerts, not always exact repeat counts.
# Exclude fluoropolymer family/category descriptions: use chemical name only.
def constraints(name,s,helper):
    n=helper.normalized_name(name);out=[]
    m=Chem.MolFromSmiles(s) if s else None
    # Functional groups can cross the repeat-unit boundary (e.g. nylon N–C=O).
    # Use the closed periodic trimer for the SMARTS check if it can be built.
    qm=m
    if m is not None:
        try:
            key=helper.inspect(s).get('periodic_constitution_key')
            if key:qm=Chem.MolFromSmiles(key) or m
        except Exception:pass
    elements=collections.Counter(a.GetSymbol() for a in m.GetAtoms()) if m else {}
    for el,word in [('Cl','chloro'),('Br','bromo'),('F','fluoro'),('I','iodo')]:
        hits=list(re.finditer(r'(tetra|tri|di|penta|hexa|hepta|octa)?'+word,n))
        if el=='Cl' and ('epichlorohydrin' in n or 'neoprene' in n or 'polychloroprene' in n): hits=hits or [None]
        if not hits:continue
        count=sum({'di':2,'tri':3,'tetra':4,'penta':5,'hexa':6,'hepta':7,'octa':8}.get(h.group(1),1) if h else 1 for h in hits)
        out.append({'constraint':el,'expected_min_per_named_repeat':count,'observed':elements.get(el,0) if m else None,'status':'unknown' if m is None else ('absent' if not elements.get(el,0) else 'count_review' if elements.get(el,0)<count else 'present')})
    for label,pat,smarts in [('cyano','cyano|nitrile','[C]#[N]'),('sulfone','sulfone','S(=O)(=O)'),('phenyl','phenyl|styrene|xylylene','c1ccccc1'),('ester','acrylate|terephthalate|isophthalate','C(=O)O'),('amide','amide|nylon|lactam','C(=O)N')]:
        if re.search(pat,n):
            ok=qm.HasSubstructMatch(Chem.MolFromSmarts(smarts)) if qm is not None else None
            out.append({'constraint':label,'status':'unknown' if ok is None else 'present' if ok else 'absent'})
    return out

def grouping(rows,key):
    d=collections.defaultdict(list)
    for r in rows:
        k=key(r)
        if k:d[k].append(r['Item'])
    return [sorted(v) for v in d.values() if len(v)>1]

def audit(args,root,helper,prev):
    ck=Path(args.checkpoint).resolve() if args.checkpoint else root/'weight/1r_a_polymer_encoder.pt'
    if args.skip_token_audit:token,token_meta=None,{'status':'not_requested'}
    else:token,token_meta=helper.token_checker(root,ck)
    src_rows=prev['records'];seen=set();rows=[]
    @lru_cache(None)
    def inspect(s):return helper.inspect(s or '')
    for old in src_rows:
        i=int(old['Item']);name=old['name'];orig=old['original']['smiles'];o=inspect(orig)
        if i in seen:raise ValueError(f'duplicate Item {i}')
        seen.add(i)
        candidate=TEMPLATES.get(name);method='curated_exact_name_template' if candidate else None
        # Prior chemical (not syntax-only) hypotheses retained, including comparisons.
        if not candidate and old.get('candidate') and old['status'] in ('consistent_constitution','name_candidate_mismatch','name_candidate_rescue'):
            candidate=old['candidate']['smiles'];method='stage2b_name_template'
        c=inspect(candidate) if candidate else None
        if c and not c['valid_linear_psmiles']:raise ValueError(f'Invalid curated template {i}: {candidate}')
        with rdBase.BlockLogs():
            oc=constraints(name,orig,helper);cc=constraints(name,candidate,helper) if candidate else []
        conflict_orig=any(x['status']=='absent' for x in oc)
        conflict_candidate=any(x['status']=='absent' for x in cc)
        eq,why=compare(o,c,helper) if c else (None,'no_name_template')
        review=REVIEW.get(i);name_stereo=bool(re.search(r'\([rsez]\)|\b(?:cis|trans|isotactic|syndiotactic|atactic)\b',name,re.I))
        if o['explicit_stereo'] and eq is not True:review=review or 'original explicit stereochemistry; replacement may erase it'
        if name_stereo:review=review or 'name specifies stereochemistry; not resolved by constitution-only comparison'
        approved=old.get('approved_psmiles')
        chosen=orig if o['valid_linear_psmiles'] else None
        if approved:
            if not inspect(approved)['valid_linear_psmiles']:raise ValueError(f'invalid previous approved override: {i}')
            chosen=approved;grade='A';status='previously_human_approved'
        elif c and not conflict_candidate and eq is True and not conflict_orig:
            grade='C' if review else 'A';status='constitution_consistent_review' if review else 'constitution_consistent'
        elif c and not conflict_candidate and (eq is False or not o['valid_linear_psmiles']):
            # Retain candidate as exploratory overlay even for explicit review cases,
            # D candidates are recorded for coverage, but blocked from alignment and default overrides.
            if review:chosen=candidate;grade='D';status='candidate_requires_review'
            else:chosen=candidate;grade='B';status='name_recovery' if not o['valid_linear_psmiles'] else 'name_mismatch_recovery'
        elif conflict_orig or not o['valid_linear_psmiles'] or conflict_candidate or (c and eq is not True):
            grade='D';status='unresolved_conflict_or_invalid'
        else:grade='C';status='valid_unresolved'
        # A name-specific review cannot silently pass a structure with missing functional group.
        if review and grade=='A' and not approved:grade='C';status='constitution_consistent_review'
        chosen_a=inspect(chosen) if chosen else None
        # Retain separate candidate audit even if not selected. For D, never use for alignment.
        ot=token(orig) if token and orig else None;ct=token(candidate) if token and candidate else None;st=token(chosen) if token and chosen else None
        if st is not None and token_ok(st) is False:grade='D';status='selected_token_incompatible'
        if token and chosen and token_ok(st) is not True:grade='D';status='selected_token_incompatible'
        eligible=bool(old['target_and_spectra_eligible'])
        listed=set(re.findall(r'\b[A-Z][a-z]?\b',str(old['source_metadata'].get('Atoms',''))))-{'H'}
        metadata_check={'listed_heavy_elements':sorted(listed),'original_difference':sorted(listed.symmetric_difference(o['element_counts'])) if listed and o['canonical_isomeric'] else None,'candidate_difference':sorted(listed.symmetric_difference(c['element_counts'])) if listed and c else None,'note':'Atoms metadata may itself be corrupted; advisory only'}
        rows.append(dict(Item=i,name=name,polyinfo_name=old.get('polyinfo_name',''),source_metadata=old['source_metadata'],n_spectra=old['n_spectra'],spectrum_ids=old['spectrum_ids'],target_value=old['target_value'],target_and_spectra_eligible=eligible,stage2_complete_case=old['stage2_complete_case'],previous_status=old['status'],previous_provisional_psmiles=old['provisional_psmiles'],original_psmiles=orig,original_structure_audit=o,original_name_constraints=oc,atoms_metadata_check=metadata_check,name_candidate_psmiles=candidate,candidate_structure_audit=c,candidate_name_constraints=cc,candidate_method=method,constitution_match=eq,constitution_comparison=why,review_reason=review,grade=grade,status=status,selected_psmiles=chosen,selected_structure_audit=chosen_a,original_tokens=ot,candidate_tokens=ct,selected_tokens=st,alignment_eligible=bool(grade!='D' and chosen and chosen_a['valid_linear_psmiles'] and token_ok(st) is not False),human_approved=bool(approved)))
    # Collision detection includes all exact/canonical/token groups and bounded periodic pair checks.
    def collision(rs,field):
        good=[r for r in rs if r[field] and r[field]['valid_linear_psmiles']];parent={r['Item']:r['Item'] for r in good}
        def find(i):
            while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
            return i
        unknown=0
        for j,a in enumerate(good):
            for b in good[j+1:]:
                e,_=compare(a[field],b[field],helper)
                if e is True:parent[find(a['Item'])]=find(b['Item'])
                elif e is None:unknown+=1
        return grouping(good,lambda r:str(find(r['Item']))),unknown
    elig=[r for r in rows if r['target_and_spectra_eligible']]
    all_coll={}
    for label,rs in [('all_source',rows),('eligible',elig)]:
        before,ub=collision(rs,'original_structure_audit');after,ua=collision(rs,'selected_structure_audit')
        all_coll[label]={'original_periodic':before,'selected_periodic':after,'unknown_pair_comparisons_before':ub,'unknown_pair_comparisons_after':ua,'original_literal':grouping(rs,lambda r:r['original_psmiles'].strip()),'selected_literal':grouping(rs,lambda r:r['selected_psmiles']),'original_token':grouping(rs,lambda r:(r['original_tokens'] or {}).get('token_sha256')) if token else None,'selected_token':grouping(rs,lambda r:(r['selected_tokens'] or {}).get('token_sha256')) if token else None}
    # Unknown names in a remaining collision may hide wrong identity: gate those
    # pairs, not the FTIR samples themselves. Keep A/B where chemistry supported.
    byid={r['Item']:r for r in rows}
    for g in all_coll['all_source']['selected_periodic']:
        if len({byid[i]['name'] for i in g})>1:
            for i in g:
                r=byid[i]
                if r['grade']=='C':r['alignment_eligible']=False;r['review_reason']=r['review_reason'] or 'remaining same-constitution/different-name group; verify identity'
    # Different constitutional graphs collapsing to the same token ID sequence
    # must not be treated as reliable structure anchors.
    for g in all_coll['all_source']['selected_token'] or []:
        for j,i in enumerate(g):
            for k in g[j+1:]:
                x,y=byid[i],byid[k]
                q,_=compare(x['selected_structure_audit'],y['selected_structure_audit'],helper)
                if q is not True:
                    for r in (x,y):
                        r['alignment_eligible']=False;r['review_reason']=r['review_reason'] or 'token collision between distinct or unresolved constitutions'
    def coverage(rs):
        count=lambda f:sum(bool(f(r)) for r in rs)
        return {'items':len(rs),'spectra':sum(r['n_spectra'] for r in rs),'grade_counts':dict(collections.Counter(r['grade'] for r in rs)),'grade_spectra':{g:sum(r['n_spectra'] for r in rs if r['grade']==g) for g in 'ABCD'},'previous_unresolved_names':count(lambda r:r['previous_status']=='unresolved_name'),'with_name_candidate':count(lambda r:r['name_candidate_psmiles']),'selected_valid_items':count(lambda r:r['selected_structure_audit'] and r['selected_structure_audit']['valid_linear_psmiles']),'selected_valid_spectra':sum(r['n_spectra'] for r in rs if r['selected_structure_audit'] and r['selected_structure_audit']['valid_linear_psmiles']),'alignment_eligible_items':count(lambda r:r['alignment_eligible']),'alignment_eligible_spectra':sum(r['n_spectra'] for r in rs if r['alignment_eligible']),'selected_changes':count(lambda r:r['selected_psmiles'] and r['selected_psmiles']!=r['original_psmiles']),'review_required':count(lambda r:r['review_reason'] or r['grade']=='D')}
    pairs=[]
    for a,b in [(78,80),(142,143),(149,150),(170,171),(178,179),(7,80),(116,202),(117,119),(161,163),(211,213),(153,154),(205,208),(65,68),(99,101)]:
        if a not in byid or b not in byid:continue
        x,y=byid[a],byid[b];p,q=x['selected_structure_audit'],y['selected_structure_audit'];e,reason=compare(p,q,helper) if p and q else (None,'no_selected_structure')
        pairs.append({'items':[a,b],'names':[x['name'],y['name']],'selected':[x['selected_psmiles'],y['selected_psmiles']],'selected_constitution_match':e,'comparison':reason,'candidate':[x['name_candidate_psmiles'],y['name_candidate_psmiles']],'eligible':[x['target_and_spectra_eligible'],y['target_and_spectra_eligible']]})
    overrides={str(r['Item']):{'original_smiles':r['original_psmiles'],'candidate_psmiles':r['selected_psmiles'],'grade':r['grade'],'approved':r['human_approved'],'name':r['name'],'method':r['candidate_method']} for r in rows if r['grade'] in ('A','B') and r['alignment_eligible'] and r['selected_psmiles'] and r['selected_psmiles']!=r['original_psmiles']}
    return {'stage':'4_latent_2b_1_extended_annotation_recovery','target':prev['target'],'source_csv_sha256':prev['source_csv_sha256'],'graphs_csv_sha256':prev['graphs_csv_sha256'],'tokenizer':token_meta,'rdkit_version':rdBase.rdkitVersion,'all_source_coverage':coverage(rows),'eligible_coverage':coverage(elig),'previous_eligible_coverage':prev['eligible_coverage'],'collisions':all_coll,'tracked_pairs':pairs,'candidate_overrides_for_exploratory_2c':overrides,'review_only_candidate_overrides':{str(r['Item']):{'original_smiles':r['original_psmiles'],'candidate_psmiles':r['name_candidate_psmiles'],'review_reason':r['review_reason'],'approved':False} for r in rows if r['grade']=='D' and r['name_candidate_psmiles']},'all_selected_psmiles':{str(r['Item']):r['selected_psmiles'] for r in rows},'alignment_eligible_by_item':{str(r['Item']):r['alignment_eligible'] for r in rows},'review_candidates':[r['Item'] for r in rows if r['review_reason'] or r['grade']=='D'],'records':rows,'limitations':['Templates are name-based constitutional hypotheses, not externally verified sample identities. No labels or spectra used to select structures.','A = name consistency or explicit prior approval, not absolute identity validation; B = exploratory repair; C = unresolved but usable subject to collision gate; D = do not align.','No numeric reliability weights estimated. Missing stereo or architecture is not inferred. Name constraints are heuristics.','Bounded cyclic graph comparisons ignore stereochemistry; false means constitution differs under the tested comparison, null means not determined.','No FTIR file-level validation; spectrum counts refer to mapping. Token audit does not evaluate actual embeddings.','Records with blocked structure keep spectra and labels; selected PSMILES may be null or a review-only candidate. Always apply alignment_eligible_by_item; all_selected_psmiles is not a default approved mapping. No data is deleted.']}

def plot(report,path,dpi):
    plt.rcParams.update({'font.size':13,'axes.titlesize':15,'axes.labelsize':13,'axes.linewidth':1.5,'xtick.major.width':1.4,'ytick.major.width':1.4,'font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(2,3,figsize=(18,10),layout='constrained');ax=axes.ravel();cols=['#278878','#426F9E','#D09A50','#B85C61'];e=report['eligible_coverage'];a=report['all_source_coverage'];p=report['previous_eligible_coverage'];rs=report['records'];er=[r for r in rs if r['target_and_spectra_eligible']]
    x=np.arange(4);ax[0].bar(x-.2,[a['grade_counts'].get(g,0) for g in 'ABCD'],.4,color='#426F9E',label='All source');ax[0].bar(x+.2,[e['grade_counts'].get(g,0) for g in 'ABCD'],.4,color='#278878',label='Eligible');ax[0].set(xticks=x,xticklabels=list('ABCD'),ylabel='Items',title='a  Evidence grades');ax[0].legend(frameon=False)
    labs=['Stage 2\nnonempty','2b valid\ncandidate','Extended\nvalid graph','Alignment\nallowed'];vals=[p['stage2_complete_case_items'],p['provisional_valid_items'],e['selected_valid_items'],e['alignment_eligible_items']];bars=ax[1].bar(labs,vals,color=cols);ax[1].bar_label(bars,padding=3);ax[1].set(ylabel='Items',title='b  Eligible coverage',ylim=(0,e['items']*1.16))
    vals=[p['stage2_complete_case_spectra'],p['provisional_valid_spectra'],e['selected_valid_spectra'],e['alignment_eligible_spectra']];bars=ax[2].bar(labs,vals,color=cols);ax[2].bar_label(bars,padding=3);ax[2].set(ylabel='Mapped spectra',title='c  Spectrum coverage',ylim=(0,e['spectra']*1.16))
    co=report['collisions']['eligible'];keys=['literal','periodic','token'];xx=np.arange(3)
    for f,offset,col in [('original',-.19,cols[1]),('selected',.19,cols[0])]:
        counts=[len(co[f+'_'+k]) if co[f+'_'+k] is not None else np.nan for k in keys];ax[3].bar(xx+offset,counts,.36,label=f.title(),color=col)
    ax[3].set(xticks=xx,xticklabels=keys,ylabel='Groups',title='d  Eligible structure collisions');ax[3].legend(frameon=False)
    ps=report['tracked_pairs'];xx=np.arange(len(ps));vv=[1 if q['selected_constitution_match'] is True else 0 if q['selected_constitution_match'] is False else .5 for q in ps];ax[4].scatter(xx,vv,c=[cols[3] if v==1 else cols[0] if v==0 else cols[2] for v in vv],s=60);ax[4].set(xticks=xx,xticklabels=['/'.join(map(str,q['items'])) for q in ps],yticks=[0,.5,1],yticklabels=['Different','Unknown','Equivalent'],ylim=(-.25,1.25),title='e  Tracked pair audit');ax[4].tick_params(axis='x',rotation=65,labelsize=9)
    statuses=collections.Counter(r['status'] for r in er);keys=list(statuses);ax[5].barh(range(len(keys)),[statuses[k] for k in keys],color=cols[1]);ax[5].set(yticks=range(len(keys)),yticklabels=[k.replace('_',' ') for k in keys],xlabel='Items',title='f  Extended decision status');ax[5].tick_params(axis='y',labelsize=10)
    for z in ax:z.spines[['top','right']].set_visible(False);z.grid(alpha=.14,axis='y' if z!=ax[5] else 'x');z.set_axisbelow(True)
    fig.suptitle(f"4_latent_2b_1 | {report['target']} | name-based recovery ≠ verified identity",fontsize=20,fontweight='bold');fig.savefig(path,dpi=dpi);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root');p.add_argument('--target',default='CO2');p.add_argument('--audit-json');p.add_argument('--checkpoint');p.add_argument('--skip-token-audit',action='store_true');p.add_argument('--snapshot-only',action='store_true',help='Allow testing from previous audit snapshot without original CSV files');p.add_argument('--dataset-csv');p.add_argument('--graphs-csv');p.add_argument('--output-dir');p.add_argument('--dpi',type=int,default=600);args=p.parse_args()
    root=Path(args.root).resolve() if args.root else Path(__file__).resolve().parent;helper=load_helper(root)
    auditpath=Path(args.audit_json).resolve() if args.audit_json else root/'4_latent_2b_outputs'/f'4_latent_2b_{args.target.lower()}_structure_annotation_audit.json'
    if not auditpath.is_file():raise FileNotFoundError(f'{auditpath}; provide --audit-json')
    prev=json.loads(auditpath.read_text(encoding='utf-8-sig'))
    if prev['stage']!='4_latent_2b_structure_annotation_audit' or prev['target']!=args.target:raise ValueError('Wrong stage or target in input audit')
    if not args.snapshot_only:
        src=Path(args.dataset_csv).resolve() if args.dataset_csv else helper.locate(argparse.Namespace(dataset_csv=None,input_dir=None),root);graphs=Path(args.graphs_csv).resolve() if args.graphs_csv else src.parent/'graphs.csv'
        if digest(src)!=prev['source_csv_sha256'] or digest(graphs)!=prev['graphs_csv_sha256']:raise ValueError('Source hash changed; rerun stage 2b before extending')
        provenance='local_source_hashes_verified'
    else:provenance='snapshot_only_source_hashes_not_reverified'
    report=audit(args,root,helper,prev);report.update({'input_audit_json':str(auditpath),'input_audit_sha256':digest(auditpath),'source_verification':provenance})
    out=Path(args.output_dir).resolve() if args.output_dir else root/'4_latent_2b_1_outputs';out.mkdir(parents=True,exist_ok=True);stem=f'4_latent_2b_1_{args.target.lower()}_extended_annotation_recovery';png=out/(stem+'.png');js=out/(stem+'.json');plot(report,png,args.dpi);js.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps({'png':str(png),'json':str(js),'eligible_coverage':report['eligible_coverage'],'source_verification':provenance},indent=2))
if __name__=='__main__':main()
