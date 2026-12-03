#!/usr/bin/env python3
"""21c1: attachment-aware atom-edit localization. No spectral/property fitting.
Run from polybench2026; reads 21b1 JSON only. Requires rdkit, numpy,
networkx, matplotlib, tqdm. Atom indices refer to the saved canonical SMILES
parsed by RDKit (0-based). See output limitations for interpretation.
"""
import argparse, collections, hashlib, itertools, json, os, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STEM='4_latent_21c1_chemical_edit_localization_audit'
REF='4_latent_21b1_controlled_chemical_pair_audit'
LEVELS=['L0','L1','L2','L3+','Ambiguous','No reference','Unresolved','FG changed']
# Query atom indices defining the actual motif, excluding contextual atoms.
# Motifs are not mutually exclusive; redundant nested cores removed for nearest-reference summary.
MOTIFS={
 'imide':('[#7]([CX3](=[OX1]))[CX3](=[OX1])',None),
 'carbonate':('[OX2][CX3](=[OX1])[OX2]',None),
 'ester':('[CX3](=[OX1])[OX2][#6,#0]',(0,1,2)),
 'acid':('[CX3](=[OX1])[OX2H1]',None),
 'amide':('[CX3](=[OX1])[#7]',None),
 'carbonyl':('[CX3]=[OX1]',None),
 'ether':('[#6,#0;!$(C=O)][OX2][#6,#0;!$(C=O)]',(1,)),
 'OH':('[OX2H1][#6;!$(C=O)]',(0,)),
 'NH':('[N;!H0]',None),
 'CF':('[#6]-[F]',None),
 'sulfone':('[SX4](=[OX1])(=[OX1])',None),
 'nitrile':('[CX2]#[NX1]',None),
 'siloxane':('[Si]-[OX2]-[Si]',None),
 'thioether':('[#6,#0][SX2][#6,#0]',(1,)),
}

def args():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--target',choices=['CO2'],default='CO2',help='Cohort label only; no target values read')
 p.add_argument('--threads',type=int,default=4)
 p.add_argument('--cohort-json',type=Path,default=ROOT/'4_latent_21b1_outputs'/(REF+'.json'))
 p.add_argument('--out-dir',type=Path,default=ROOT/'4_latent_21c1_outputs')
 p.add_argument('--mcs-timeout',type=int,default=5)
 p.add_argument('--max-matches',type=int,default=256)
 p.add_argument('--max-mappings',type=int,default=20000)
 p.add_argument('--dpi',type=int,default=600)
 p.add_argument('--self-test',action='store_true');p.add_argument('--plot-only',action='store_true')
 return p.parse_args()

def load_modules():
 global Chem,rdFMCS,rdBase,np,nx,plt,tqdm
 from rdkit import Chem,rdBase
 from rdkit.Chem import rdFMCS
 import numpy as np,networkx as nx
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from tqdm import tqdm

def smi(m):return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)
def level(d):return 'L'+str(d) if d<3 else 'L3+'
def stars(m):return {a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()==0}
def parse(s):
 m=Chem.MolFromSmiles(s)
 if m is None or len(stars(m))!=2:raise ValueError('Invalid two-attachment SMILES: '+s)
 return m

def motifs(m):
 out={}
 for k,(pat,inds) in MOTIFS.items():
  q=Chem.MolFromSmarts(pat)
  if q is None:raise ValueError('Invalid motif SMARTS: '+k)
  out[k]=sorted({tuple(sorted(z[i] for i in inds)) if inds is not None else tuple(sorted(z)) for z in m.GetSubstructMatches(q)})
 out['aromatic_ring']=sorted({tuple(sorted(r)) for r in m.GetRingInfo().AtomRings() if all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r)})
 return {k:v for k,v in out.items() if v}

def primary_refs(ms):
 # Avoid counting nested carbonyl/NH or carbonate/ester as independent references.
 nonar=[(k,t) for k,vs in ms.items() if k!='aromatic_ring' for t in vs]
 selected=[(k,t) for k,t in nonar if not any(set(t)<set(u) for l,u in nonar if l!=k)]
 return selected or [('aromatic_ring',t) for t in ms.get('aromatic_ring',[])]

def atom_sig(a):return (a.GetAtomicNum(),a.GetIsotope(),a.GetFormalCharge(),a.GetIsAromatic())
def bond_sig(b):return (str(b.GetBondType()),b.GetIsAromatic())

def changed_sites(a,b,mapping):
 """Mapped atoms with changed local adjacency or H count; unmatched atoms audited separately."""
 rev={j:i for i,j in mapping.items()};ea=set();eb=set()
 for i,j in mapping.items():
  ai,aj=a.GetAtomWithIdx(i),b.GetAtomWithIdx(j)
  if atom_sig(ai)!=atom_sig(aj):return None
  na={mapping[x.GetIdx()]:bond_sig(a.GetBondBetweenAtoms(i,x.GetIdx())) for x in ai.GetNeighbors() if x.GetIdx() in mapping}
  nb={x.GetIdx():bond_sig(b.GetBondBetweenAtoms(j,x.GetIdx())) for x in aj.GetNeighbors() if x.GetIdx() in rev}
  # Require induced graph equivalence on common atoms; MCS can omit edges.
  if na!=nb:return None
  if ai.GetTotalNumHs()!=aj.GetTotalNumHs() or any(x.GetIdx() not in mapping for x in ai.GetNeighbors()) or any(x.GetIdx() not in rev for x in aj.GetNeighbors()):
   ea.add(i);eb.add(j)
 return ea-stars(a),eb-stars(b),set(range(a.GetNumAtoms()))-set(mapping),set(range(b.GetNumAtoms()))-set(rev)

def mcs_routes(a,b,cfg):
 par=rdFMCS.MCSParameters();par.Timeout=cfg.mcs_timeout;par.MaximizeBonds=True;par.StoreAll=True
 par.AtomTyper=rdFMCS.AtomCompare.CompareElements;par.BondTyper=rdFMCS.BondCompare.CompareOrderExact
 par.AtomCompareParameters.RingMatchesRingOnly=True;par.BondCompareParameters.RingMatchesRingOnly=True
 par.BondCompareParameters.CompleteRingsOnly=True;par.AtomCompareParameters.MatchFormalCharge=True
 r=rdFMCS.FindMCS([a,b],par)
 if r.canceled:return [],'MCS timeout',{}
 queries=list(r.degenerateSmartsQueryMolDict.values())
 if not queries and r.queryMol is not None:queries=[r.queryMol]
 if not queries:return [],'No MCS query',{}
 routes=[];seen=set();tested=0;truncated=False
 for q in queries:
  ma=a.GetSubstructMatches(q,uniquify=False,maxMatches=cfg.max_matches+1)
  mb=b.GetSubstructMatches(q,uniquify=False,maxMatches=cfg.max_matches+1)
  if len(ma)>cfg.max_matches or len(mb)>cfg.max_matches:truncated=True
  ma=[x for x in ma[:cfg.max_matches] if stars(a)<=set(x)]
  mb=[x for x in mb[:cfg.max_matches] if stars(b)<=set(x)]
  for x,y in itertools.product(ma,mb):
   tested+=1
   if tested>cfg.max_mappings:truncated=True;break
   mp=dict(zip(x,y));key=tuple(sorted(mp.items()))
   if key in seen:continue
   seen.add(key)
   if {mp[i] for i in stars(a)}!=stars(b):continue
   edit=changed_sites(a,b,mp)
   if edit is None or not (edit[0] or edit[1]):continue
   # For a strict pendant edit, the unchanged polymer attachment neighbors must map.
   if any(mp.get(a.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx())!=b.GetAtomWithIdx(mp[i]).GetNeighbors()[0].GetIdx() for i in stars(a)):continue
   routes.append((mp,*edit))
  if tested>cfg.max_mappings:break
 return routes,('Mapping enumeration truncated' if truncated else None if routes else 'No attachment-preserving induced maximum mapping'),{'mcs_atoms':r.numAtoms,'mcs_bonds':r.numBonds,'queries':len(queries),'mapping_attempts':tested}

def homolog_routes(a,b,p,cfg):
 # Re-enumerate contiguous CH2 segments, not just the arbitrary primary deletion.
 d=int(p['primary']['delta_CH2']);swap=p['primary']['longer']==p['groups'][0]
 small,big=(b,a) if swap else (a,b)
 g=nx.Graph();g.add_nodes_from(range(big.GetNumAtoms()));g.add_edges_from((x.GetBeginAtomIdx(),x.GetEndAtomIdx()) for x in big.GetBonds())
 elig={x.GetIdx() for x in big.GetAtoms() if x.GetAtomicNum()==6 and not x.IsInRing() and not x.GetIsotope() and x.GetDegree()==2 and x.GetTotalNumHs()==2 and all(z.GetBondType()==Chem.BondType.SINGLE for z in x.GetBonds())}
 segments=set()
 for i in elig:
  for n in g[i]:
   seq=[i];prev=n;cur=i
   while len(seq)<d:
    nxt=[z for z in g[cur] if z!=prev and z in elig and z not in seq]
    if len(nxt)!=1:break
    prev,cur=cur,nxt[0];seq.append(cur)
   if len(seq)==d:segments.add(tuple(sorted(seq)))
 routes=[];truncated=False;boundary=False
 for seq in sorted(segments):
  rem=g.copy();rem.remove_nodes_from(seq)
  if nx.has_path(rem,*sorted(stars(big))):continue
  ends=[j for i in seq for j in g[i] if j not in seq]
  if len(ends)!=2 or ends[0]==ends[1] or g.has_edge(*ends):continue
  rw=Chem.RWMol(big);rw.AddBond(*ends,Chem.BondType.SINGLE)
  for i in reversed(seq):rw.RemoveAtom(i)
  z=rw.GetMol()
  try:Chem.SanitizeMol(z)
  except Exception:continue
  if smi(z)!=smi(small):continue
  kept=[i for i in range(big.GetNumAtoms()) if i not in seq]
  matches=small.GetSubstructMatches(z,uniquify=False,maxMatches=cfg.max_matches+1)
  if len(matches)>cfg.max_matches:truncated=True
  for match in matches[:cfg.max_matches]:
   mp={j:kept[i] for i,j in enumerate(match)}
   if {mp[i] for i in stars(small)}!=stars(big):continue
   if any(atom_sig(small.GetAtomWithIdx(i))!=atom_sig(big.GetAtomWithIdx(j)) for i,j in mp.items()):continue
   rev={j:i for i,j in mp.items()};e_big=set(ends)-stars(big);e_small={rev[i] for i in ends}-stars(small)
   boundary|=bool(set(ends)&stars(big))
   if swap:routes.append((rev,e_big,e_small,set(seq),set()))
   else:routes.append((mp,e_small,e_big,set(),set(seq)))
 return routes,('Mapping enumeration truncated' if truncated else None if routes else 'No exact CH2 compression route'),{'candidate_segments':len(segments),'touches_repeat_boundary_any':boundary}

def distance_to(dm,sites,core):return min((int(dm[i,j]) for i in sites for j in core),default=None)

def route_info(a,b,ma,mb,route,da,db):
 mp,ea,eb,ua,ub=route
 data={};details=[];primary=[];primary_a=set(primary_refs(ma));primary_b=set(primary_refs(mb))
 for k in sorted(set(ma)|set(mb)):
  bcores=set(mb.get(k,[]));used=set();ds=[];changed=[]
  for ta in ma.get(k,[]):
   tb=tuple(sorted(mp[i] for i in ta)) if all(i in mp for i in ta) else None
   if tb not in bcores:
    changed.append(list(ta));continue
   used.add(tb);d1=distance_to(da,ea,ta);d2=distance_to(db,eb,tb)
   if d1 is None or d2 is None:continue
   ds.append(min(d1,d2));details.append({'motif':k,'A':list(ta),'B':list(tb),'d_A':d1,'d_B':d2})
   if (k,ta) in primary_a and (k,tb) in primary_b:primary.append((min(d1,d2),k))
  missing_b=bcores-used
  data[k]={'nearest':min(ds) if ds else None,'lost_or_unmapped':len(changed),'gained_or_unmapped':len(missing_b),'conserved_instances':len(ds)}
 mind=min((x[0] for x in primary),default=None)
 return {'site_A':sorted(ea),'site_B':sorted(eb),'unmatched_A':sorted(ua),'unmatched_B':sorted(ub),'nearest_primary':mind,'nearest_motifs':sorted({k for d,k in primary if d==mind}),'motif_results':data,'instances':details,'mapping_A_to_B':[[i,j] for i,j in sorted(mp.items())]}

def localize(p,cfg):
 a,b=map(parse,p['smiles']);ma,mb=motifs(a),motifs(b);method=p['primary']['method']
 base={k:p[k] for k in ['pair_id','groups','items','smiles','spectra','available_spectra','same_FG_counts','fg_delta_B_minus_A','primary']}
 base['motifs_A']=ma;base['motifs_B']=mb
 base['reference_motif_count_delta']={k:len(mb.get(k,[]))-len(ma.get(k,[])) for k in sorted(set(ma)|set(mb)) if len(mb.get(k,[]))!=len(ma.get(k,[]))}
 if method=='Backbone CH2 homolog':routes,issue,meta=homolog_routes(a,b,p,cfg)
 elif method=='Aromatic site relocation':routes,issue,meta=[], 'Aromatic relocation reserved for explicit site mapping/manual review',{}
 else:routes,issue,meta=mcs_routes(a,b,cfg)
 da=Chem.GetDistanceMatrix(a);db=Chem.GetDistanceMatrix(b)
 infos=[route_info(a,b,ma,mb,r,da,db) for r in routes]
 # Compress equivalent atom-localization outcomes; retain representative mapping and counts.
 uniq={}
 for r in infos:
  key=json.dumps({k:v for k,v in r.items() if k not in ('mapping_A_to_B',)},sort_keys=True)
  if key in uniq:uniq[key]['equivalent_mapping_count']+=1
  else:uniq[key]={**r,'equivalent_mapping_count':1}
 infos=list(uniq.values());dist=sorted({r['nearest_primary'] for r in infos if r['nearest_primary'] is not None});lev=sorted({level(d) for d in dist})
 # Do not silently resolve inconsistent motif conservation, near/far mapping, or timeout.
 ref_types=sorted({k for r in infos for k in r['nearest_motifs']})
 missing=any(r['nearest_primary'] is None for r in infos)
 motif_summary={}
 for k in sorted(set(ma)|set(mb)):
  ds=sorted({r['motif_results'][k]['nearest'] for r in infos if r['motif_results'][k]['nearest'] is not None})
  conserved=bool(infos) and all(r['motif_results'][k]['lost_or_unmapped']==0 and r['motif_results'][k]['gained_or_unmapped']==0 and r['motif_results'][k]['nearest'] is not None for r in infos)
  ls=sorted({level(d) for d in ds});status='Unresolved' if issue else ('Conserved' if conserved and len(ls)==1 else 'Ambiguous / not fully conserved')
  motif_summary[k]={'distances':ds,'levels':ls,'status':status,'level':ls[0] if status=='Conserved' else None}
 if not p['same_FG_counts']:category='FG changed'
 elif issue:category='Unresolved'
 elif not dist:category='No reference' if not ma and not mb else 'Ambiguous'
 elif missing or len(lev)!=1 or not all(any(motif_summary.get(k,{}).get('status')=='Conserved' for k in r['nearest_motifs']) for r in infos):category='Ambiguous'
 else:category=lev[0]
 # Family assignment is independent of spectra and preserves overlap.
 return {**base,'category':category,'candidate_levels':lev,'candidate_distances':dist,'nearest_motif_types':ref_types,'motif_summary':motif_summary,'mapping_issue':issue,'mapping_metadata':meta,'n_mappings':len(routes),'n_distinct_localizations':len(infos),'localizations':infos[:30],'localizations_truncated_for_json':len(infos)>30}

def summarize(rows,structures,items,families):
 groups={g for p in rows for g in p['groups']};g=nx.Graph();g.add_edges_from(tuple(p['groups']) for p in rows)
 # Each endpoint needs >=2 graphs within at least one Item, not pooled singletons.
 def multi(p):return all(any(len(items[i]['available_graph_ids'])>=2 for i in structures[k]['items']) for k in p['groups'])
 repeated=[p for p in rows if multi(p)];gg=nx.Graph();gg.add_edges_from(tuple(p['groups']) for p in repeated)
 fs={f['family_id'] for p in rows for f in families if set(p['groups'])<=set(f['strict_members'])}
 def match(x):return sorted([sorted(z) for z in nx.max_weight_matching(x,maxcardinality=True)])
 m=match(g);mm=match(gg)
 return {'pairs':len(rows),'structures':len(groups),'items':sum(structures[k]['n_items'] for k in groups),'available_spectra':sum(structures[k]['n_available_spectra'] for k in groups),'max_disjoint_pairs':len(m),'example_matching':m,'both_endpoints_within_item_support_pairs':len(repeated),'max_disjoint_within_item_support':len(mm),'example_supported_matching':mm,'candidate_scaffold_families':len(fs),'family_ids':sorted(fs),'connected_component_sizes':sorted([len(c) for c in nx.connected_components(g)],reverse=True)}

def audit(j,cfg):
 structures={s['group_id']:s for s in j['structures']};items={i['Item']:i for i in j['items']}
 families=[{'family_id':f'F{i:03d}',**f} for i,f in enumerate(j['scaffold_families'],1)]
 rows=[]
 for p in tqdm(j['strict_pairs'],desc='Localize chemical edits',unit='pair'):
  r=localize(p,cfg);r['family_ids']=[f['family_id'] for f in families if set(p['groups'])<=set(f['strict_members'])]
  r['available_graph_ids_by_item']=[{i:items[i]['available_graph_ids'] for i in ids} for ids in p['items']]
  rows.append(r)
 same=[p for p in rows if p['same_FG_counts']]
 summary={k:summarize([p for p in rows if p['category']==k],structures,items,families) for k in LEVELS}
 motif_names=list(MOTIFS)+['aromatic_ring'];motif_support={k:{l:summarize([p for p in same if p['motif_summary'].get(k,{}).get('level')==l],structures,items,families) for l in LEVELS[:4]} for k in motif_names};motif_counts={k:{l:v['pairs'] for l,v in by_level.items()} for k,by_level in motif_support.items()}
 checks={p['pair_id']:p for p in rows if p['pair_id'] in ['E0941','E0949','E1054','E1074','E0977']}
 return {'experiment':STEM,'revision':'v1.0','settings':{'RDKit_version':rdBase.rdkitVersion,'motifs':MOTIFS,'mcs_timeout':cfg.mcs_timeout,'max_matches':cfg.max_matches,'max_mappings':cfg.max_mappings,'threads':cfg.threads,'target_label':cfg.target},'cohort':{'original_items':j['summary']['source_items'],'original_spectra':j['summary']['source_spectra'],'strict_pairs':len(rows),'same_FG_pairs':len(same),'changed_FG_pairs':len(rows)-len(same)},'summary':summary,'motif_level_counts_same_FG':motif_counts,'motif_level_support_same_FG':motif_support,'same_historical_FG_but_reference_motif_counts_changed':[p['pair_id'] for p in same if p['reference_motif_count_delta']],'same_FG_support':summarize(same,structures,items,families),'candidate_scaffold_families':families,'pairs':rows,'validation_examples':{k:{'items':p['items'],'category':p['category'],'ester':p['motif_summary'].get('ester'),'candidate_distances':p['candidate_distances']} for k,p in checks.items()},'limitations':[
 'L0 = edited mapped atom overlaps a conserved reference motif, not necessarily changed functional group identity. Historical changed-FG-count pairs are a separate control, not automatically L0. SMARTS are repeat-unit proxies; aromatic rings used as primary reference only when no other motif exists.',
 'Pendant pairs use all enumerated maximum common induced atom mappings preserving both attachment atoms and their neighbors; mapped atoms with changed hydrogen count or unmatched adjacent atoms define edit sites. Maximum common graph need not uniquely recover a chemical edit; alternate mappings and truncation are flagged. No ring-relocation inference in this version.',
 'CH2 homolog pairs enumerate exact contiguous segment compressions. Flanking mapped atoms define the edit boundary; alternative insertion positions and repeat-boundary routes are recorded. For long alkyl homologs an insertion site can be fundamentally nonidentifiable.',
 'Distances are shortest bond counts in finite repeat-unit graphs, not spatial distance or periodic-chain distance. Nearest-reference level is descriptive; use motif-specific rows for chemistry. Motif-specific status requires all mappings conserve all instances and agree on level.',
 'Candidate scaffold family coverage counts co-membership of pair endpoints among the 21b1 strict members (not necessarily the exact same cut route). Families overlap; node-disjoint matching is not experimental or statistical independence. Graph availability from 21b1 does not guarantee spectral quality or same preparation. No FTIR values or CO2 labels used.',
 'Per-pair representative mapping outcomes capped at 30 for JSON size, but summary uses all enumerated routes. MCS limits are conservative; unresolved pairs should not enter downstream level comparisons.' ]}

def draw(r,path,dpi):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.linewidth':.85})
 fig,axs=plt.subplots(2,2,figsize=(12.8,9.1),constrained_layout=True);s=r['summary'];co=r['cohort'];colors=['#4b83b5','#4b83b5','#4b83b5','#4b83b5','#c78059','#999999','#999999','#2c897f'];labels=['L0: overlap','L1: adjacent','L2: two bonds','L3+: remote','Ambiguous','No reference','Unresolved','FG count changed']
 ax=axs[0,0];v=[s[k]['pairs'] for k in LEVELS];y=np.arange(len(v));ax.barh(y,v,color=colors);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,max(v+[1])*1.22);ax.set_xlabel('Distinct structure pairs');ax.set_title('a | Edit localization coverage',loc='left',fontweight='bold')
 for i,z in enumerate(v):ax.text(z+max(v+[1])*.025,i,str(z),va='center')
 ax=axs[0,1];keys=LEVELS[:4]+['Ambiguous','Unresolved'];y=np.arange(len(keys));a=[s[k]['max_disjoint_pairs'] for k in keys];b=[s[k]['max_disjoint_within_item_support'] for k in keys];ax.barh(y-.17,a,.32,color='#4b83b5',label='All');ax.barh(y+.17,b,.32,color='#2c897f',label='Both endpoints ≥2 spectra in an Item');ax.set_yticks(y,keys);ax.invert_yaxis();ax.set_xlabel('Maximum node-disjoint pairs');ax.set_title('b | Structural and spectral support',loc='left',fontweight='bold');ax.legend(fontsize=8)
 ax=axs[1,0];mc=r['motif_level_counts_same_FG'];ks=[k for k,v in mc.items() if sum(v.values())];ks=ks or ['No resolved motifs'];arr=np.array([[mc.get(k,{}).get(l,0) for l in LEVELS[:4]] for k in ks]);im=ax.imshow(arr,aspect='auto',cmap='Blues',vmin=0,vmax=max(1,arr.max()));ax.set_xticks(range(4),LEVELS[:4]);ax.set_yticks(range(len(ks)),ks);ax.set_title('c | Conserved motif-specific levels (same FG)',loc='left',fontweight='bold')
 for i,j in np.ndindex(arr.shape):ax.text(j,i,str(arr[i,j]),ha='center',va='center',color='white' if arr[i,j]>.55*max(1,arr.max()) else '#222',fontsize=9)
 fig.colorbar(im,ax=ax,shrink=.85,label='Pair count (overlapping motifs)')
 ax=axs[1,1];keys=LEVELS[:4]+['Ambiguous','Unresolved'];y=np.arange(len(keys));v=[s[k]['candidate_scaffold_families'] for k in keys];ax.barh(y,v,color='#2c897f');ax.set_yticks(y,keys);ax.invert_yaxis();ax.set_xlim(0,max(v+[1])*1.23);ax.set_xlabel('Overlapping 21b1 scaffold co-memberships');ax.set_title('d | Chemical series coverage',loc='left',fontweight='bold')
 for i,z in enumerate(v):ax.text(z+max(v+[1])*.025,i,str(z),va='center')
 for ax in [axs[0,0],axs[0,1],axs[1,1]]:ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
 fig.suptitle(f'4_latent_21c1 | Chemical edit localization audit\n{co["strict_pairs"]} strict pairs · {co["same_FG_pairs"]} same-FG · no FTIR or property fitting',fontsize=15,fontweight='bold');fig.savefig(path,dpi=dpi,bbox_inches='tight');plt.close(fig)

def self_test(cfg):
 def test(sa,sb,expected):
  p={'pair_id':'test','groups':['A','B'],'items':[['a'],['b']],'smiles':[sa,sb],'spectra':[2,2],'available_spectra':[2,2],'same_FG_counts':True,'fg_delta_B_minus_A':{},'primary':{'method':'Pendant / H substitution'}}
  r=localize(p,cfg);print(sa,sb,r['category'],r['motif_summary'].get('ester'));assert r['motif_summary']['ester']['level']==expected,r
 test('*CC(*)(C)C(=O)OCCCC','*CC(*)(C)C(=O)OCC(C)C','L2')
 test('*CC(*)(C)C(=O)OCCCC','*CC(*)(C)C(=O)OC(C)(C)C','L1')
 test('*CC(*)(C)C(=O)OCCC','*CC(*)(C)C(=O)OC(C)C','L1')
 test('*CC(*)(C)C(=O)OCCCCCCCCCC','*CC(*)(C)C(=O)OCCCCCCCC(C)C','L3+')
 print('Self-test passed')

def main():
 cfg=args()
 if cfg.threads<1 or cfg.max_matches<1 or cfg.max_mappings<1 or cfg.mcs_timeout<1:raise ValueError('Positive computational limits required')
 for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]=str(cfg.threads)
 load_modules();cfg.out_dir.mkdir(parents=True,exist_ok=True);jp=cfg.out_dir/(STEM+'.json');png=cfg.out_dir/(STEM+'.png')
 if cfg.self_test:self_test(cfg);return
 if cfg.plot_only:draw(json.loads(jp.read_text(encoding='utf-8')),png,cfg.dpi);print(png);return
 if not cfg.cohort_json.is_file():raise FileNotFoundError(f'21b1 JSON not found: {cfg.cohort_json}; use --cohort-json PATH')
 start=time.time();raw=cfg.cohort_json.read_bytes();j=json.loads(raw.decode('utf-8-sig'))
 if j.get('experiment')!=REF:raise ValueError('Expected 21b1 controlled chemical pair audit JSON')
 r=audit(j,cfg);r['source']={'21b1_json':str(cfg.cohort_json),'sha256':hashlib.sha256(raw).hexdigest()};r['elapsed_seconds']=time.time()-start
 payload=json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False)
 if len(payload.encode('utf-8'))>10_000_000:raise ValueError('JSON >10 MB; reduce stored localizations (do not change mapping search)')
 jp.write_text(payload,encoding='utf-8');draw(r,png,cfg.dpi)
 print('Cohort:',r['cohort']);print('Level | pairs | disjoint | supported disjoint | scaffold families')
 for k,v in r['summary'].items():print(k,v['pairs'],v['max_disjoint_pairs'],v['max_disjoint_within_item_support'],v['candidate_scaffold_families'])
 print('Validation examples:',json.dumps(r['validation_examples'],ensure_ascii=False));print(jp,png,sep='\n')
if __name__=='__main__':main()
