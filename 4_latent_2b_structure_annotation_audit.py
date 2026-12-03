#!/usr/bin/env python
"""Bath polymer structure annotation audit and conservative PSMILES proposals.
Run in polybench2026 root. No input is modified. Exactly one PNG and one JSON.
Dependencies: numpy, pandas, matplotlib, rdkit. Optional checkpoint token audit.
Candidate structures are name-derived constitutional hypotheses, not verified labels.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, math, re, sys, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

PAIRS=((78,80),(142,143),(149,150),(170,171),(178,179))
GASES=('CO2','H2','N2','O2','CH4','He')
GAS_COL={'He':'He (Barrer)',**{k:k for k in GASES if k!='He'}}
# Alkyl fragments are written beginning with the atom attached to ester oxygen.
ALKYL={k:'C'*n for k,n in [('methyl',1),('ethyl',2),('propyl',3),('butyl',4),('pentyl',5),('amyl',5),('hexyl',6),('heptyl',7),('octyl',8),('nonyl',9),('decyl',10),('undecyl',11),('dodecyl',12),('lauryl',12),('tridecyl',13),('tetradecyl',14),('myristyl',14),('pentadecyl',15),('hexadecyl',16),('cetyl',16),('heptadecyl',17),('octadecyl',18),('stearyl',18),('nonadecyl',19),('eicosyl',20)]}
ALKYL.update({'isopropyl':'C(C)C','isobutyl':'CC(C)C','sec-butyl':'C(C)CC','tert-butyl':'C(C)(C)C','neopentyl':'CC(C)(C)C','2-ethylhexyl':'CC(CC)CCCC','cyclopentyl':'C1CCCC1','cyclohexyl':'C1CCCCC1','benzyl':'Cc1ccccc1','phenyl':'c1ccccc1','2-hydroxyethyl':'CCO','2-methoxyethyl':'CCOC','2-ethoxyethyl':'CCOCC','2,2,2-trifluoroethyl':'CC(F)(F)F','trifluoroethyl':'CC(F)(F)F','2-cyanoethyl':'CCC#N'})
# Unqualified n-alkyl names are interpreted as straight-chain; record this assumption.
EXACT={
 'ethylene':'*CC*','ethene':'*CC*','propylene':'*CC(C)*','propene':'*CC(C)*',
 'isobutylene':'*CC(C)(C)*','isobutene':'*CC(C)(C)*','1-butene':'*CC(CC)*','1-pentene':'*CC(CCC)*','1-hexene':'*CC(CCCC)*','1-octene':'*CC(CCCCCC)*',
 'vinyl chloride':'*CC(Cl)*','vinyl fluoride':'*CC(F)*','vinylidene chloride':'*CC(Cl)(Cl)*','vinylidene fluoride':'*CC(F)(F)*','tetrafluoroethylene':'*C(F)(F)C(F)(F)*','chlorotrifluoroethylene':'*C(F)(F)C(F)(Cl)*','trifluoroethylene':'*C(F)C(F)(F)*',
 'acrylonitrile':'*CC(C#N)*','methacrylonitrile':'*CC(C)(C#N)*','acrylic acid':'*CC(C(=O)O)*','methacrylic acid':'*CC(C)(C(=O)O)*','acrylamide':'*CC(C(=O)N)*','methacrylamide':'*CC(C)(C(=O)N)*','n,n-dimethylacrylamide':'*CC(C(=O)N(C)C)*','n,n-dimethyl acrylamide':'*CC(C(=O)N(C)C)*',
 'styrene':'*CC(c1ccccc1)*','1,2-butadiene':'*CC(C=C)*','1,4-butadiene':'*CC=CC*','1,4-isoprene':'*CC(C)=CC*','1,2-isoprene':'*CC(C)(C=C)*','3,4-isoprene':'*CC(C(=C)C)*',
 'ethylene oxide':'*CCO*','ethylene glycol':'*CCO*','propylene oxide':'*CC(C)O*','propylene glycol':'*CC(C)O*','tetramethylene oxide':'*CCCCO*','tetrahydrofuran':'*CCCCO*','oxymethylene':'*CO*','formaldehyde':'*CO*',
 'vinyl alcohol':'*CC(O)*','vinyl acetate':'*CC(OC(=O)C)*','vinyl propionate':'*CC(OC(=O)CC)*','vinyl butyrate':'*CC(OC(=O)CCC)*','vinyl benzoate':'*CC(OC(=O)c1ccccc1)*',
 'ethylene terephthalate':'*OCCOC(=O)c1ccc(C(=O)*)cc1','butylene terephthalate':'*OCCCCOC(=O)c1ccc(C(=O)*)cc1','trimethylene terephthalate':'*OCCCOC(=O)c1ccc(C(=O)*)cc1',
 'ethylene adipate':'*OCCOC(=O)CCCCC(=O)*','ethylene succinate':'*OCCOC(=O)CCC(=O)*','ethylene carbonate':'*OCCOC(=O)*','propylene carbonate':'*OCC(C)OC(=O)*',
 'glycolide':'*OCC(=O)*','glycolic acid':'*OCC(=O)*','lactic acid':'*OC(C)C(=O)*','lactide':'*OC(C)C(=O)*','epsilon-caprolactone':'*OCCCCCC(=O)*','caprolactone':'*OCCCCCC(=O)*','caprolactam':'*NCCCCCC(=O)*',
 'dimethylsiloxane':'*O[Si](C)(C)*','phenylmethylsiloxane':'*O[Si](C)(c1ccccc1)*','methylphenylsiloxane':'*O[Si](C)(c1ccccc1)*','p-phenylene sulfide':'*Sc1ccc(*)cc1',
 'vinyl methyl ether':'*CC(OC)*','methyl vinyl ether':'*CC(OC)*','vinyl ethyl ether':'*CC(OCC)*','ethyl vinyl ether':'*CC(OCC)*','vinyl isobutyl ether':'*CC(OCC(C)C)*','isobutyl vinyl ether':'*CC(OCC(C)C)*',
 '2,6-dimethyl-1,4-phenylene oxide':'*Oc1c(C)cc(*)cc1C','2,6-dimethylphenylene oxide':'*Oc1c(C)cc(*)cc1C',
}
ALIASES={'polystyrene':'styrene','polyethylene':'ethylene','polypropylene':'propylene','polyisobutylene':'isobutylene','polyisobutene':'isobutylene','polyacrylonitrile':'acrylonitrile','polyacrylamide':'acrylamide','polyoxymethylene':'oxymethylene','polyvinyl alcohol':'vinyl alcohol','polyvinyl acetate':'vinyl acetate','polyvinyl chloride':'vinyl chloride','polyvinyl fluoride':'vinyl fluoride','polytetrafluoroethylene':'tetrafluoroethylene','polyethylene oxide':'ethylene oxide','polypropylene oxide':'propylene oxide','polyethylene glycol':'ethylene glycol','polyethylene terephthalate':'ethylene terephthalate','polymethyl methacrylate':'methyl methacrylate','pmma':'methyl methacrylate','ps':'styrene','pe':'ethylene','pp':'propylene','pvc':'vinyl chloride','ptfe':'tetrafluoroethylene','pvdf':'vinylidene fluoride','pet':'ethylene terephthalate','peg':'ethylene glycol','peo':'ethylene oxide','pdms':'dimethylsiloxane','nylon 6':'caprolactam','nylon-6':'caprolactam','nylon 6,6':'nylon 6,6','nylon-6,6':'nylon 6,6','nylon 66':'nylon 6,6'}
EXACT['nylon 6,6']='*NCCCCCCNC(=O)CCCCC(=O)*'
SUB={'fluoro':'F','chloro':'Cl','bromo':'Br','iodo':'I','methyl':'C','ethyl':'CC','isopropyl':'C(C)C','propyl':'CCC','tert-butyl':'C(C)(C)C','methoxy':'OC','ethoxy':'OCC','hydroxy':'O','cyano':'C#N','trifluoromethyl':'C(F)(F)F','phenyl':'c2ccccc2','vinyl':'C=C'}
AMBIG=re.compile(r'\b(?:copolymer|terpolymer|blend|graft|random|block|alternating|cross[- ]?linked|tactic|isotactic|syndiotactic|atactic|cis|trans|racemic|enantiomer|mixture)\b|(?:-co-|-b-|-g-)|\b(?:d|l|dl)[- ](?:lactide|lactic)',re.I)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def number(x):
    try:v=float(x);return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None

def normalized_name(s):
    s=unicodedata.normalize('NFKC',str(s)).strip().lower().replace('–','-').replace('−','-').replace('ε','epsilon-')
    s=re.sub(r'^poiy(?=\s*\()', 'poly',s) # observed typo, name only
    return re.sub(r'\s+',' ',s)

def name_core(s):
    n=normalized_name(s)
    # Strip only a trailing abbreviation after a balanced polymer name, not commas in locants.
    n=re.sub(r',\s*[a-z][a-z0-9-]{1,12}\s*$','',n)
    if n in ALIASES:return ALIASES[n]
    if n.startswith('poly(') and n.endswith(')'):return n[5:-1].strip()
    if n.startswith('poly[') and n.endswith(']'):return n[5:-1].strip()
    if n.startswith('poly '):return n[5:].strip()
    if n.startswith('poly') and len(n)>4:return n[4:].strip()
    return n

def name_candidate(name):
    core=name_core(name)
    if not core:return None,'empty_name',[]
    if AMBIG.search(normalized_name(name)):return None,'architecture_or_stereochemistry_ambiguous',[]
    if core in EXACT:return EXACT[core],'exact_constitution_template',["constitution only; tacticity and stereochemistry not inferred"]
    m=re.fullmatch(r'(?:n-)?(.+?)\s+(methacrylate|acrylate|2-cyanoacrylate|cyanoacrylate)', core)
    if m and m[1] in ALKYL:
        r=ALKYL[m[1]]; b={'methacrylate':'(C)','acrylate':'','2-cyanoacrylate':'(C#N)','cyanoacrylate':'(C#N)'}[m[2]]
        return f'*CC{b}(C(=O)O{r})*','alkyl_ester_addition_template',['alkyl name interpreted as standard constitutional isomer; no tacticity inferred']
    m=re.fullmatch(r'([234]|ortho|meta|para|o|m|p)[ -](.+?)styrene',core)
    if m and m[2] in SUB:
        pos={'2':2,'3':3,'4':4,'ortho':2,'meta':3,'para':4,'o':2,'m':3,'p':4}[m[1]]
        ar='c1'+''.join('c('+SUB[m[2]]+')' if j==pos else 'c' for j in range(2,7))+'1'
        return '*CC('+ar+')*','locanted_styrene_template',['ring substituent position explicit in name; no tacticity inferred']
    m=re.fullmatch(r'(?:nylon|polyamide)[ -]?(\d+)[, -](\d+)',core)
    if m and 2<=int(m[1])<=20 and 3<=int(m[2])<=22:
        a,b=int(m[1]),int(m[2]);return '*N'+'C'*a+'NC(=O)'+'C'*(b-2)+'C(=O)*','nylon_diamine_diacid_template',['numbers interpreted as diamine and diacid carbon counts']
    return None,'unsupported_or_ambiguous_name',[]

def periodic_key(m, repeats):
    m=Chem.Mol(m)
    for a in m.GetAtoms():a.SetAtomMapNum(0)
    d=[a for a in m.GetAtoms() if a.GetAtomicNum()==0];left,right=[a.GetIdx() for a in d]
    l,r=[a.GetNeighbors()[0].GetIdx() for a in d];n=m.GetNumAtoms()
    c=Chem.Mol(m)
    for _ in range(repeats-1):c=Chem.CombineMols(c,m)
    rw=Chem.RWMol(c)
    for i in range(repeats):rw.AddBond(i*n+r,((i+1)%repeats)*n+l,Chem.BondType.SINGLE)
    for ix in sorted([i*n+j for i in range(repeats) for j in (left,right)],reverse=True):rw.RemoveAtom(ix)
    cyc=rw.GetMol();Chem.SanitizeMol(cyc);Chem.RemoveStereochemistry(cyc)
    return Chem.MolToSmiles(cyc,isomericSmiles=False)

def inspect(s):
    out={'smiles':s,'valid_linear_psmiles':False,'canonical_isomeric':None,'periodic_constitution_key':None,'formula':None,'element_counts':{},'attachment_count':None,'flags':[],'explicit_stereo':False}
    if not s.strip():out['flags']=['missing_smiles'];return out
    with rdBase.BlockLogs():m=Chem.MolFromSmiles(s.strip())
    if m is None:out['flags']=['rdkit_parse_failed'];return out
    out['canonical_isomeric']=Chem.MolToSmiles(m,isomericSmiles=True)
    # Ignore atom maps and wildcard labels only for equivalence keys.
    m=Chem.Mol(m)
    for a in m.GetAtoms():a.SetAtomMapNum(0)
    d=[a for a in m.GetAtoms() if a.GetAtomicNum()==0];out['attachment_count']=len(d)
    out['explicit_stereo']=any(a.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED for a in m.GetAtoms()) or any(b.GetStereo()!=Chem.BondStereo.STEREONONE for b in m.GetBonds())
    out['element_counts']=dict(collections.Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetAtomicNum() not in (0,1)))
    out['formula']=rdMolDescriptors.CalcMolFormula(m)
    out['canonical_unmapped']=Chem.MolToSmiles(m,isomericSmiles=True)
    if len(Chem.GetMolFrags(m))!=1:out['flags'].append('disconnected_structure')
    if len(d)!=2:out['flags'].append('expected_two_attachment_atoms')
    if any(a.GetDegree()!=1 for a in d):out['flags'].append('attachment_degree_not_one')
    if any(b.GetBondType()!=Chem.BondType.SINGLE for a in d for b in a.GetBonds()):out['flags'].append('non_single_attachment_bond')
    if out['flags']:return out
    out['valid_linear_psmiles']=True
    # Cyclic 3-repeat graph: constitutional equivalence despite different repeat boundaries.
    # Not a general polymer equivalence proof (repeat-unit equivalence edge cases, head-tail ambiguity,
    # tacticity, branching not encoded, etc.). Deliberately stereochemistry-free.
    try:
        out['periodic_constitution_key']=periodic_key(m,3)
    except Exception as e:out['flags'].append('periodic_key_failed:'+type(e).__name__)
    return out

def equivalent(a,b):
    if a.get('canonical_unmapped') and a.get('canonical_unmapped')==b.get('canonical_unmapped'):return 'canonical_exact'
    if a.get('periodic_constitution_key') and a.get('periodic_constitution_key')==b.get('periodic_constitution_key'):return 'periodic_constitution_match'
    # Different repeat multiples: compare a common-sized periodic oligomer,
    # only if heavy-element compositions are exactly proportional. Cap size.
    if a.get('valid_linear_psmiles') and b.get('valid_linear_psmiles'):
        ca,cb=a['element_counts'],b['element_counts'];na,nb=sum(ca.values()),sum(cb.values())
        if na and nb and na!=nb and all(ca.get(k,0)*nb==cb.get(k,0)*na for k in set(ca)|set(cb)):
            L=math.lcm(na,nb)*3;ra,rb=L//na,L//nb
            if max(ra,rb)<=15 and L<=450:
                try:
                    with rdBase.BlockLogs():
                        ma=Chem.MolFromSmiles(a['smiles']);mb=Chem.MolFromSmiles(b['smiles'])
                        if periodic_key(ma,ra)==periodic_key(mb,rb):return 'periodic_repeat_multiple_match'
                except Exception:pass
    return None

def locate(args,root):
    if args.dataset_csv:return Path(args.dataset_csv).expanduser().resolve()
    candidates=[Path(args.input_dir).expanduser()] if args.input_dir else [root/'2_spec_stage1_reproduction',root/'2_spec_stage0_preparation',root]
    for p in candidates:
        for c in (p/'data/bath1709/Dataset.csv',p/'Dataset.csv'):
            if c.is_file():return c.resolve()
    raise FileNotFoundError('Dataset.csv not found; pass --dataset-csv or --input-dir')

def token_checker(root,checkpoint):
    # Optional; use actual Stage2 reconstruction, no neural training, no labels.
    if checkpoint is None:return None,{'status':'not_requested'}
    import torch
    def load(path,name):
        spec=importlib.util.spec_from_file_location(name,path)
        if spec is None or not path.is_file():raise FileNotFoundError(path)
        mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
    a2=load(root/'4_latent_2_alignment_strength_sweep.py','a2_token_audit')
    legacy=load(root/'1_3_transformer_pretraining.py','legacy_token_audit')
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    def check(s):
        t=a2.tokenize(s,legacy,ck['vocab'],ck['model_config']['max_len'],'indexed')
        return {k:t[k] for k in ('token_sha256','oov_tokens','truncated','error','adapted_tokens')}
    return check,{'status':'enabled','checkpoint':str(checkpoint),'sha256':sha(checkpoint),'attachment_mode':'indexed','scope':'tokenizer compatibility only, not actual embedding validation'}

def groups(rows,fn):
    d=collections.defaultdict(list)
    for r in rows:
        k=fn(r)
        if k:d[k].append(r)
    return [v for v in d.values() if len(v)>1]

def summarize_groups(gr):
    out=[]
    for g in gr:
        vals=[r['target_value'] for r in g if r['target_value'] is not None and r['target_value']>0]
        out.append({'items':[r['Item'] for r in g],'names':[r['name'] for r in g],'original_smiles':[r['original']['smiles'] for r in g],'candidate_smiles':[r['candidate']['smiles'] if r['candidate'] else None for r in g],'target_values':[r['target_value'] for r in g],'target_fold_range':max(vals)/min(vals) if len(vals)>1 else None,'statuses':[r['status'] for r in g]})
    return out

def audit(args):
    root=Path(args.root).expanduser().resolve() if args.root else Path(__file__).resolve().parent
    p=locate(args,root);df=pd.read_csv(p,dtype=str,keep_default_na=False,encoding='utf-8-sig')
    required={'Item','Polymer','SMILES',GAS_COL[args.target]}
    if not required.issubset(df.columns):raise ValueError(f'Missing columns {required-set(df.columns)}')
    df['Item']=pd.to_numeric(df.Item,errors='raise').astype(int)
    if df.Item.duplicated().any():raise ValueError('Duplicate Item IDs in source metadata; resolve before audit')
    gp=Path(args.graphs_csv).expanduser().resolve() if args.graphs_csv else p.parent/'graphs.csv'
    if not gp.is_file():raise FileNotFoundError(f'{gp}; use --graphs-csv')
    gm=pd.read_csv(gp,header=None,names=['sid','Item'],dtype=str,keep_default_na=False)
    gm=gm.apply(pd.to_numeric,errors='raise').astype(int)
    counts=gm.groupby('Item').sid.nunique().to_dict();sid_map=gm.groupby('Item').sid.agg(list).to_dict()
    token,token_audit=token_checker(root,Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None)
    records=[]
    for row in df.to_dict('records'):
        i=int(row['Item']);name=row['Polymer'];other=row.get('Polyinfo name','');orig=inspect(row['SMILES']);v=number(row[GAS_COL[args.target]])
        candidates=[];name_checks=[]
        for field,n in [('Polymer',name),('Polyinfo name',other)]:
            if not n.strip():continue
            s,rule,assumptions=name_candidate(n);obj=inspect(s) if s else None
            name_checks.append({'field':field,'name':n,'normalized_core':name_core(n),'rule':rule,'candidate':obj,'assumptions':assumptions})
            if obj and obj['valid_linear_psmiles']:candidates.append((field,obj,rule))
        cand=None;status='unresolved_name';reason=[];match=None
        ambiguous_names=[q['field'] for q in name_checks if q['rule']=='architecture_or_stereochemistry_ambiguous']
        if candidates:
            field,cand,rule=candidates[0]
            if any(not equivalent(cand,b) for _,b,_ in candidates[1:]):status='name_sources_conflict';cand=None;reason.append('name-derived candidates disagree')
            elif ambiguous_names:status='ambiguous_name_review';reason.append('another name contains stereochemical/architecture qualifiers; do not infer lossless correction')
            else:
                match=equivalent(orig,cand)
                if match:status='consistent_constitution';reason.append(match)
                elif orig['explicit_stereo']:status='stereo_sensitive_review';reason.append('original contains explicit stereochemistry; do not overwrite with stereo-free candidate')
                elif not orig['valid_linear_psmiles']:status='name_candidate_rescue';reason.append('missing or invalid original linear PSMILES')
                else:
                    status='name_candidate_mismatch';reason.append('name template disagrees with original constitutional graph')
                    if orig['element_counts']!=cand['element_counts']:reason.append('heavy element counts differ (possible repeat length or substituent mismatch)')
        elif ambiguous_names:status='ambiguous_name_review'
        elif not orig['valid_linear_psmiles']:
            status='invalid_or_missing_unresolved'
            # Empty branches occur in source. Only offer separate syntax rescue, never treat as validated identity.
            stripped=re.sub(r'\(\s*\)','',row['SMILES'])
            if stripped!=row['SMILES']:
                repair=inspect(stripped)
                if repair['valid_linear_psmiles']:cand=repair;status='syntax_only_candidate';reason.append('empty parentheses removed; chemical identity still unverified')
        atom_field=row.get('Atoms','');listed=set(re.findall(r'\b[A-Z][a-z]?\b',atom_field))-{'H'}
        actual=set(orig['element_counts']);element_disagreement=bool(listed and orig['canonical_isomeric'] and listed!=actual)
        if element_disagreement:reason.append('Atoms metadata disagrees with SMILES heavy-element set; metadata may also be wrong')
        original_tokens=token(orig['smiles']) if token and orig['smiles'].strip() else None
        candidate_tokens=token(cand['smiles']) if token and cand else None
        if candidate_tokens and (candidate_tokens['oov_tokens'] or candidate_tokens['truncated'] or candidate_tokens['error']):reason.append('candidate encoder token compatibility warning')
        r={'Item':i,'name':name,'polyinfo_name':other,'source_metadata':row,'n_spectra':int(counts.get(i,0)),'spectrum_ids':sid_map.get(i,[]),'target_value':v,'target_and_spectra_eligible':bool(v is not None and v>0 and counts.get(i,0)>0),'stage2_complete_case':bool(v is not None and v>0 and counts.get(i,0)>0 and row['SMILES'].strip()),'original':orig,'name_checks':name_checks,'candidate':cand,'candidate_sources':[f for f,_,_ in candidates],'status':status,'reasons':reason,'constitution_match':match,'atoms_field_disagreement':element_disagreement,'original_tokens':original_tokens,'candidate_tokens':candidate_tokens,'validated_identity':False}
        records.append(r)
    # No label or spectral features are used to choose a structure. These are descriptive audit data only.
    eligible=[r for r in records if r['target_and_spectra_eligible']]
    original_groups={'literal':groups(records,lambda r:r['original']['smiles'] if r['original']['smiles'].strip() else None),'stripped_literal':groups(records,lambda r:r['original']['smiles'].strip()),'canonical':groups(records,lambda r:r['original'].get('canonical_unmapped')),'periodic_constitution':groups(records,lambda r:r['original'].get('periodic_constitution_key'))}
    if token:original_groups['encoder_token']=groups(records,lambda r:(r['original_tokens'] or {}).get('token_sha256'))
    collision_items={r['Item'] for gr in original_groups.values() for g in gr for r in g}
    for r in records:
        r['original_collision_member']=r['Item'] in collision_items
    propose={str(r['Item']):{'original_smiles':r['original']['smiles'],'candidate_psmiles':r['candidate']['smiles'],'name':r['name'],'status':r['status'],'reason':r['reasons'],'approved':False} for r in records if r['candidate'] and r['status'] in ('name_candidate_mismatch','name_candidate_rescue','syntax_only_candidate')}
    # Optional human-curated inputs: exact source provenance + reviewer + evidence, and valid linear repeat.
    approved={};byid={r['Item']:r for r in records}
    if args.approved_json:
        ap=json.loads(Path(args.approved_json).read_text(encoding='utf-8'))
        if ap.get('source_csv_sha256')!=sha(p):raise ValueError('Approval file source CSV hash mismatch')
        for k,q in ap['approved_overrides'].items():
            i=int(k);r=byid[i]
            if q.get('original_smiles')!=r['original']['smiles'] or q.get('approved') is not True or not str(q.get('reviewer','')).strip() or not str(q.get('evidence','')).strip():raise ValueError(f'Invalid approval provenance for {i}')
            new=inspect(q['candidate_psmiles'])
            if not new['valid_linear_psmiles']:raise ValueError(f'Invalid approved PSMILES for {i}')
            ct=token(new['smiles']) if token else None
            if ct and (ct['error'] or ct['truncated'] or ct['oov_tokens']):raise ValueError(f'Approved candidate {i} fails tokenizer compatibility')
            approved[str(i)]={**q,'structure_audit':new,'token_audit':ct}
    for r in records:
        i=str(r['Item']);r['approved_psmiles']=approved[i]['candidate_psmiles'] if i in approved else None
        r['original_or_approved_psmiles']=r['approved_psmiles'] or r['original']['smiles']
        r['provisional_psmiles']=propose[i]['candidate_psmiles'] if i in propose else r['original_or_approved_psmiles']
        if i in approved:r['provisional_psmiles']=r['approved_psmiles']
        r['provisional_structure_audit']=inspect(r['provisional_psmiles'])
    prov_groups=groups(records,lambda r:r['provisional_structure_audit'].get('periodic_constitution_key'))
    known=[]
    for a,b in PAIRS:
        if a not in byid or b not in byid:continue
        ra,rb=byid[a],byid[b];ea=ra['provisional_structure_audit'];eb=rb['provisional_structure_audit']
        known.append({'pair':[a,b],'names':[ra['name'],rb['name']],'original_exact_equal':ra['original']['smiles']==rb['original']['smiles'],'original_psmiles':[ra['original']['smiles'],rb['original']['smiles']],'provisional_psmiles':[ra['provisional_psmiles'],rb['provisional_psmiles']],'provisional_constitution_match':equivalent(ea,eb),'both_provisional_valid':ea['valid_linear_psmiles'] and eb['valid_linear_psmiles'],'statuses':[ra['status'],rb['status']],'target_values':[ra['target_value'],rb['target_value']]})
    def coverage(rs):
        return {'items':len(rs),'spectra_mapped':sum(r['n_spectra'] for r in rs),'stage2_complete_case_items':sum(r['stage2_complete_case'] for r in rs),'stage2_complete_case_spectra':sum(r['n_spectra'] for r in rs if r['stage2_complete_case']),'original_valid_items':sum(r['original']['valid_linear_psmiles'] for r in rs),'original_valid_spectra':sum(r['n_spectra'] for r in rs if r['original']['valid_linear_psmiles']),'provisional_valid_items':sum(r['provisional_structure_audit']['valid_linear_psmiles'] for r in rs),'provisional_valid_spectra':sum(r['n_spectra'] for r in rs if r['provisional_structure_audit']['valid_linear_psmiles']),'proposed_changes':sum(str(r['Item']) in propose for r in rs),'approved_changes':sum(str(r['Item']) in approved for r in rs),'status_counts':dict(collections.Counter(r['status'] for r in rs))}
    report={'stage':'4_latent_2b_structure_annotation_audit','source_csv':str(p),'source_csv_sha256':sha(p),'graphs_csv':str(gp),'graphs_csv_sha256':sha(gp),'target':args.target,'rdkit_version':rdBase.rdkitVersion,'encoder_token_audit':token_audit,'all_source_coverage':coverage(records),'eligible_coverage':coverage(eligible),'original_collision_groups':{k:summarize_groups(v) for k,v in original_groups.items()},'provisional_periodic_collision_groups':summarize_groups(prov_groups),'known_five_pairs':known,'candidate_overrides_unapproved':propose,'approved_overrides':approved,'records':records,'mapping_warnings':{'duplicate_sid_rows':int(gm.sid.duplicated().sum()),'mapping_items_missing_metadata':sorted(set(gm.Item)-set(df.Item))},'limitations':['Name-derived candidates are constitutional hypotheses, not externally verified experimental identity. No network lookup.','A valid RDKit graph is not proof that the polymer identity or property pairing is correct.','Periodic trimer equivalence is a diagnostic only, not general polymer canonicalization. Bounded repeat-multiple comparison is used for name/original matching only. Stereochemistry, tacticity, architecture and other alternate repeat multiples require manual review.','No property or FTIR data are used to decide candidates. Target values are reported only for audit context. Spectra counts are based on mapping, not file-level spectral validity.','Candidate templates cover selected common families. Absence of a mismatch or unsupported name does not imply correctness.','Unqualified alkyl and polymer names can be ambiguous. Review all proposed changes, especially syntax-only repairs, before downstream use.','All original rows remain intact; provisional_psmiles is an exploratory overlay only. Approved overrides require explicit reviewer and evidence.']}
    return report

def plot(report,path,dpi):
    plt.rcParams.update({'font.size':12,'axes.labelsize':12,'axes.titlesize':13,'axes.linewidth':1.4,'xtick.major.width':1.3,'ytick.major.width':1.3,'font.family':'DejaVu Sans','savefig.facecolor':'white'})
    fig,axs=plt.subplots(2,3,figsize=(17,10),layout='constrained');ax=axs.ravel();colors=['#426F9E','#299186','#D09A50','#A76D9A','#C75A60','#687984']
    r=report['records'];elig=[q for q in r if q['target_and_spectra_eligible']];a=report['all_source_coverage'];e=report['eligible_coverage']
    keys=sorted(a['status_counts']);x=np.arange(len(keys));ax[0].barh(x-.18,[a['status_counts'][k] for k in keys],.35,label='All source',color=colors[0]);ax[0].barh(x+.18,[e['status_counts'].get(k,0) for k in keys],.35,label='Target + spectrum',color=colors[1]);ax[0].set(yticks=x,yticklabels=[k.replace('_',' ') for k in keys],xlabel='Items',title='a  Annotation audit');ax[0].legend(fontsize=9)
    fields=['stage2_complete_case_items','original_valid_items','provisional_valid_items'];labels=['Stage2\nnonempty','Original\nvalid graph','Provisional\nvalid graph'];ax[1].bar(labels,[e[k] for k in fields],color=colors[:3]);ax[1].set(title='b  Eligible Item retention',ylabel='Items',ylim=(0,max(1,e['items'])*1.15));
    for j,k in enumerate(fields):ax[1].text(j,e[k],str(e[k]),ha='center',va='bottom')
    fields=['stage2_complete_case_spectra','original_valid_spectra','provisional_valid_spectra'];ax[2].bar(labels,[e[k] for k in fields],color=colors[:3]);ax[2].set(title='c  Mapped spectrum retention',ylabel='Spectra');
    for j,k in enumerate(fields):ax[2].text(j,e[k],str(e[k]),ha='center',va='bottom')
    g=report['original_collision_groups'];keys=list(g)+['provisional_periodic'];vals=[len(g[k]) for k in g]+[len(report['provisional_periodic_collision_groups'])];ax[3].barh(range(len(keys)),vals,color=[colors[i%len(colors)] for i in range(len(keys))]);ax[3].set(yticks=range(len(keys)),yticklabels=[k.replace('_',' ') for k in keys],xlabel='Collision groups',title='d  Duplicate / periodic collisions')
    known=report['known_five_pairs'];xx=np.arange(len(known));before=[q['original_exact_equal'] for q in known];after=[bool(q['provisional_constitution_match']) if q['both_provisional_valid'] else np.nan for q in known];ax[4].scatter(xx-.10,before,s=70,label='Original literal match',color=colors[0]);ax[4].scatter(xx+.10,after,s=70,label='Provisional constitution match',color=colors[1],marker='s');ax[4].set(xticks=xx,xticklabels=['/ '.join(map(str,q['pair'])) for q in known],yticks=[0,1],yticklabels=['Distinct','Same'],ylim=(-.25,1.25),title='e  Five previously identified pairs');ax[4].legend(fontsize=9,loc='center')
    classes=['name mismatch','name rescue','syntax only','human approved'];pro=report['candidate_overrides_unapproved'];values=[sum(q['status']==s for q in pro.values()) for s in ('name_candidate_mismatch','name_candidate_rescue','syntax_only_candidate')]+[len(report['approved_overrides'])];ax[5].barh(range(4),values,color=colors[:4]);ax[5].set(yticks=range(4),yticklabels=classes,xlabel='Items',title='f  Proposed vs approved repairs');
    for a0 in ax:a0.spines[['top','right']].set_visible(False);a0.grid(axis='x' if a0 in (ax[0],ax[3],ax[5]) else 'y',alpha=.16)
    fig.suptitle(f"4_latent_2b | {report['target']} | Structure annotation audit | candidate ≠ verified identity",fontsize=19,fontweight='bold');fig.savefig(path,dpi=dpi);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root');p.add_argument('--input-dir');p.add_argument('--dataset-csv');p.add_argument('--graphs-csv');p.add_argument('--output-dir');p.add_argument('--target',choices=GASES,default='CO2');p.add_argument('--checkpoint',help='Optional Stage1R-A checkpoint for exact token compatibility audit');p.add_argument('--approved-json',help='Optional reviewed override JSON, see report approved_overrides');p.add_argument('--dpi',type=int,default=600);args=p.parse_args()
    if args.dpi<72:p.error('--dpi must be >=72')
    root=Path(args.root).expanduser().resolve() if args.root else Path(__file__).resolve().parent
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/'4_latent_2b_outputs';out.mkdir(parents=True,exist_ok=True)
    report=audit(args);stem=f'4_latent_2b_{args.target.lower()}_structure_annotation_audit';png=out/(stem+'.png');js=out/(stem+'.json');plot(report,png,args.dpi);js.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'png':str(png),'json':str(js),'eligible_coverage':report['eligible_coverage'],'known_pairs':report['known_five_pairs']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
