#!/usr/bin/env python3
"""21b1: label-free audit of controlled repeat-unit graph edits in the original 129 Items.
No encoder, model fit, CO2 labels, FTIR descriptors or Stage 20 dependencies.
Default uses 21b JSON ONLY as the original cohort/graph-ID manifest, not the
114-Item cleaned subset. Dataset.csv and graphs.csv are checked by SHA256 and
explicit IDs. All raw FTIR files are counted, not read.

Strict candidates: exact one-site pendant/H substitutions, single contiguous
backbone CH2 insertions/deletions, or one aromatic attachment relocation.
These are graph-level candidates, not proof of controlled experimental samples.
"""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, os, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STEM='4_latent_21b1_controlled_chemical_pair_audit'
REF='4_latent_21b_intensity_shape_substitution_audit'
FG={'carbonyl':'[CX3]=[OX1]','ester':'[CX3](=[OX1])[OX2][#6]',
    'amide':'[CX3](=[OX1])[#7]','imide':'[#7]([CX3](=[OX1]))[CX3](=[OX1])',
    'carbonate':'[OX2][CX3](=[OX1])[OX2]','acid':'[CX3](=[OX1])[OX2H1]',
    'ether':'[#6;!$(C=O)][OX2][#6;!$(C=O)]','OH':'[OX2H1][#6;!$(C=O)]',
    'NH':'[N;!H0]','CF':'[#6]-[F]','sulfone':'[SX4](=[OX1])(=[OX1])',
    'nitrile':'[CX2]#[NX1]','siloxane':'[Si]-[OX2]-[Si]','aromatic':'[a]'}
MARK=777
METHODS=['Pendant / H substitution','Backbone CH2 homolog','Aromatic site relocation']

def parse():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--dataset',type=Path);p.add_argument('--graphs',type=Path);p.add_argument('--data-dir',type=Path)
    p.add_argument('--cohort-json',type=Path,default=ROOT/(REF+'_outputs')/(REF+'.json'))
    p.add_argument('--out-dir',type=Path,default=ROOT/(STEM.replace('_controlled_chemical_pair_audit','')+'_outputs'))
    p.add_argument('--min-core-fraction',type=float,default=.60);p.add_argument('--max-pendant-heavy',type=int,default=6)
    p.add_argument('--max-ch2',type=int,default=8);p.add_argument('--dpi',type=int,default=600)
    p.add_argument('--self-test',action='store_true');p.add_argument('--plot-only',nargs='?',const='',default=None)
    a=p.parse_args()
    if not 0<a.min_core_fraction<=1 or min(a.threads,a.max_pendant_heavy,a.max_ch2,a.dpi)<1:p.error('Invalid parameters')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]=str(a.threads)
    return a

def imports():
    global Chem, rdMolDescriptors, nx, plt, tqdm, rdBase
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors
    import networkx as nx
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tqdm import tqdm

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def idstr(v):
    f=float(str(v).strip())
    if not f.is_integer():raise ValueError('Noninteger ID: '+str(v))
    return str(int(f))
def read_graphs(p):
    out={}
    with p.open(encoding='utf-8-sig',newline='') as f:
        for k,r in enumerate(csv.reader(f)):
            if not r or not any(x.strip() for x in r):continue
            if len(r)!=2:raise ValueError(f'{p}:{k+1}: expected Graph,Item')
            try:g,i=map(idstr,r)
            except ValueError:
                if k==0 and 'item' in r[1].lower():continue
                raise
            if g in out:raise ValueError('Duplicate Graph '+g)
            out[g]=i
    return out

def load(a):
    ref=json.loads(a.cohort_json.read_text(encoding='utf-8-sig'))
    if ref.get('experiment')!=REF or ref.get('parameters',{}).get('target')!=a.target:raise ValueError('Expected CO2 21b result JSON')
    c=ref['cohort'];rs=ref['representation_source'];old={idstr(g):idstr(i) for g,i in c['graph_item_pairs']}
    if len(old)!=len(c['graph_item_pairs']) or len(old)!=854 or len(set(old.values()))!=129 or c['source_items']!=129:raise ValueError('Original 129/854 cohort manifest failed')
    bath=ROOT/'2_spec_stage1_reproduction';ds=a.dataset or bath/'data'/'bath1709'/'Dataset.csv';gp=a.graphs or bath/'data'/'bath1709'/'graphs.csv';data=a.data_dir or bath/'sources'/'ftir_prior'/'data'
    for p,k in [(ds,'Dataset_sha256'),(gp,'graphs_sha256')]:
        if sha(p)!=rs[k]:raise ValueError(f'{p}: SHA256 differs from 21b; verify source, do not bypass')
    mp=read_graphs(gp);ids=set(old.values());actual={g:i for g,i in mp.items() if i in ids}
    if old!=actual:raise ValueError('Original Graph→Item mapping differs')
    if not data.is_dir():raise FileNotFoundError(data)
    with ds.open(encoding='utf-8-sig',newline='') as f:
        table={}
        for r in csv.DictReader(f):
            i=idstr(r['Item'])
            if i in table:raise ValueError('Duplicate Dataset Item '+i)
            table[i]=r
    if not ids<=set(table):raise ValueError('Missing Dataset Items')
    graph=defaultdict(list)
    for g,i in sorted(old.items(),key=lambda x:int(x[0])):graph[i].append(g)
    rows=[{'Item':i,'SMILES':table[i]['SMILES'],'graph_ids':graph[i],'available_graph_ids':[g for g in graph[i] if (data/(g+'.csv')).is_file()]} for i in sorted(ids,key=int)]
    return rows,{'cohort_json':str(a.cohort_json),'cohort_json_sha256':sha(a.cohort_json),'Dataset':str(ds),'Dataset_sha256':sha(ds),'graphs':str(gp),'graphs_sha256':sha(gp),'raw_directory':str(data),'cohort_rule':'all original graph_item_pairs, not retained_item_ids'}

def smi(m):return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)
def heavy(m):return sum(x.GetAtomicNum()>1 for x in m.GetAtoms())
def stars(m):return [x.GetIdx() for x in m.GetAtoms() if x.GetAtomicNum()==0 and x.GetIsotope()!=MARK]
def marker(m):return [x.GetIdx() for x in m.GetAtoms() if x.GetAtomicNum()==0 and x.GetIsotope()==MARK]
def mol(s):
    if not s or not str(s).strip():return None
    m=Chem.MolFromSmiles(str(s))
    if m is not None:
        for at in m.GetAtoms():at.SetAtomMapNum(0)
    return m

def fg(m,qs):return {k:len(m.GetSubstructMatches(q)) for k,q in qs.items()}
def signature(d):return tuple(d[k] for k in FG)
def structural_status(m):
    if m is None:return 'invalid SMILES'
    if len(Chem.GetMolFrags(m))!=1:return 'disconnected'
    if len(stars(m))!=2:return 'not two attachment atoms'
    if any(m.GetAtomWithIdx(i).GetDegree()!=1 for i in stars(m)):return 'nonterminal attachment'
    if marker(m):return 'reserved isotope collision'
    if any(x.GetAtomicNum()==1 for x in m.GetAtoms()):return 'explicit hydrogen atom'
    if any(x.GetNumRadicalElectrons() or x.GetFormalCharge() for x in m.GetAtoms()):return 'charged/radical (manual review)'
    if any(x.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED for x in m.GetAtoms()) or any(x.GetStereo()!=Chem.BondStereo.STEREONONE for x in m.GetBonds()):return 'stereochemical graph (manual review)'
    return 'eligible'

def sanitize(m):
    try:
        Chem.SanitizeMol(m);return m
    except Exception:return None

def anchor_h(m,i):
    """Replace one attached hydrogen with a labeled cut-site dummy."""
    a=m.GetAtomWithIdx(i)
    if a.GetAtomicNum() not in (6,7,8,16) or a.GetTotalNumHs()<1 or a.GetFormalCharge():return None
    if a.GetIsAromatic() and a.GetAtomicNum()!=6:return None
    rw=Chem.RWMol(m);x=rw.GetAtomWithIdx(i)
    if x.GetNumExplicitHs():x.SetNumExplicitHs(x.GetNumExplicitHs()-1)
    d=Chem.Atom(0);d.SetIsotope(MARK);j=rw.AddAtom(d);rw.AddBond(i,j,Chem.BondType.SINGLE)
    return sanitize(rw.GetMol())

def cap(m):
    ix=marker(m)
    if len(ix)!=1:return None
    rw=Chem.RWMol(m);rw.RemoveAtom(ix[0]);return sanitize(rw.GetMol())

def aromatic_site(m):
    x=marker(m)
    return len(x)==1 and m.GetAtomWithIdx(x[0]).GetNeighbors()[0].GetIsAromatic()

def pendant_variants(m):
    # key=exact attachment-aware common scaffold. Original polymer stars survive.
    pend=[];rel=[]
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType()!=Chem.BondType.SINGLE or min(b.GetBeginAtom().GetAtomicNum(),b.GetEndAtom().GetAtomicNum())==0:continue
        cut=Chem.FragmentOnBonds(m,[b.GetIdx()],dummyLabels=[(MARK,MARK)])
        try:fs=Chem.GetMolFrags(cut,asMols=True,sanitizeFrags=True)
        except Exception:continue
        if len(fs)!=2:continue
        for core,frag in (fs,fs[::-1]):
            ns,nf=len(stars(core)),len(stars(frag))
            if ns==2 and nf==0:
                pend.append((smi(core),smi(frag),heavy(core),heavy(frag),b.GetIdx()))
            # Also allow a single ring attachment relocation in the backbone.
            # Both capped core and detached fragment must be exactly equal.
            if (ns,nf) in ((2,0),(1,1)) and aromatic_site(core):
                c=cap(core)
                if c is not None:
                    rel.append((smi(c),smi(frag),smi(core),heavy(core),heavy(frag),b.GetIdx(),ns))
    for at in m.GetAtoms():
        core=anchor_h(m,at.GetIdx())
        if core is not None:pend.append((smi(core),'H',heavy(m),0,-at.GetIdx()-1))
    return pend,rel

def eligible_ch2(m,i):
    a=m.GetAtomWithIdx(i)
    return a.GetAtomicNum()==6 and not a.IsInRing() and not a.GetIsAromatic() and not a.GetIsotope() and a.GetDegree()==2 and a.GetTotalNumHs()==2 and all(b.GetBondType()==Chem.BondType.SINGLE for b in a.GetBonds())

def backbone_variants(m,max_ch2):
    # A removed contiguous segment must separate the two original stars.
    g=nx.Graph();g.add_nodes_from(range(m.GetNumAtoms()));g.add_edges_from((b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in m.GetBonds())
    eligible={i for i in g if eligible_ch2(m,i)};s=stars(m);seen=set();out=[]
    for start in sorted(eligible):
        for nxt in sorted(g[start]):
            seq=[start];prev=nxt;cur=start
            for _ in range(max_ch2):
                key=tuple(sorted(seq))
                if key not in seen:
                    seen.add(key);remaining=g.copy();remaining.remove_nodes_from(seq)
                    if not nx.has_path(remaining,*s):
                        edges=[(i,j) for i in seq for j in g[i] if j not in seq]
                        if len(edges)==2:
                            a,b=edges[0][1],edges[1][1]
                            if a!=b and not g.has_edge(a,b) and not (a in s and b in s):
                                rw=Chem.RWMol(m);rw.AddBond(a,b,Chem.BondType.SINGLE)
                                for i in sorted(seq,reverse=True):rw.RemoveAtom(i)
                                z=sanitize(rw.GetMol())
                                if z is not None:out.append((smi(z),len(seq),tuple(seq),a in s or b in s))
                ns=[j for j in g[cur] if j!=prev]
                if len(ns)!=1 or ns[0] not in eligible or ns[0] in seq:break
                prev,cur=cur,ns[0];seq.append(cur)
    return out

def max_disjoint(edges):
    g=nx.Graph();g.add_edges_from(edges)
    return [list(sorted(x)) for x in sorted(tuple(sorted(x)) for x in nx.max_weight_matching(g,maxcardinality=True))]

def pairkey(x,y):return tuple(sorted((x,y)))

def audit(rows,a,source):
    qs={k:Chem.MolFromSmarts(v) for k,v in FG.items()};groups={};invalid=[];rowlog=[];mols={}
    for r in rows:
        m=mol(r['SMILES']);status=structural_status(m);cs=smi(m) if m is not None else None
        q={**r,'canonical_smiles':cs,'status':status};rowlog.append(q)
        if cs is None:invalid.append(q);continue
        if cs not in groups:
            groups[cs]={'canonical_smiles':cs,'status':status,'items':[],'graph_ids':[],'available_graph_ids':[],'heavy_atoms':heavy(m),'fg_counts':fg(m,qs),'formula':rdMolDescriptors.CalcMolFormula(m)};mols[cs]=m
        z=groups[cs];z['items'].append(r['Item']);z['graph_ids']+=r['graph_ids'];z['available_graph_ids']+=r['available_graph_ids']
    gl=sorted(groups.values(),key=lambda r:min(map(int,r['items'])));by={};by_smi={}
    for k,r in enumerate(gl,1):
        r['group_id']=f'P{k:03d}';r['n_items']=len(r['items']);r['n_spectra']=len(r['graph_ids']);r['n_available_spectra']=len(r['available_graph_ids']);by[r['group_id']]=r;by_smi[r['canonical_smiles']]=r['group_id']
    eligible={k:r for k,r in by.items() if r['status']=='eligible'}
    pend=defaultdict(list);rel=defaultdict(list);edges=defaultdict(list);family_records={}
    for k,r in tqdm(eligible.items(),desc='Enumerate exact graph edits',unit='structure'):
        m=mols[r['canonical_smiles']];pv,rv=pendant_variants(m)
        for core,frag,hc,hf,site in pv:pend[core].append((k,frag,hc,hf,site))
        for capcore,frag,core,hc,hf,site,ns in rv:rel[(capcore,frag,ns)].append((k,core,hc,hf,site))
        for smaller,n,site,boundary in backbone_variants(m,a.max_ch2):
            j=by_smi.get(smaller)
            if j not in eligible or j==k:continue
            pk=pairkey(j,k);frac=by[j]['heavy_atoms']/max(by[k]['heavy_atoms'],1)
            edges[pk].append({'method':METHODS[1],'strict':bool(frac>=a.min_core_fraction and by[j]['heavy_atoms']>=3),'core_fraction':frac,'core':smaller,'longer':k,'shorter':j,'delta_CH2':n,'atom_indices':list(site),'touches_repeat_boundary':boundary})
    for core,entries in pend.items():
        # Collapse symmetry duplicates at the same exact cut signature.
        unique={ (k,f):(k,f,hc,hf) for k,f,hc,hf,_ in entries};members=set();strict_pairs=set()
        for x,y in itertools.combinations(unique.values(),2):
            k,f,hc,hf=x;j,g,_,hg=y
            if k==j or f==g:continue
            pk=pairkey(k,j);frac=hc/max(by[k]['heavy_atoms'],by[j]['heavy_atoms'],1)
            strict=hc>=3 and frac>=a.min_core_fraction and max(hf,hg)<=a.max_pendant_heavy
            ed={'method':METHODS[0],'strict':bool(strict),'core_fraction':frac,'core':core,'fragment_by_group':{k:f,j:g},'fragment_heavy_by_group':{k:hf,j:hg}}
            edges[pk].append(ed);members.update(pk)
            if strict:strict_pairs.add(pk)
        if len(members)>=3 and strict_pairs:
            family_records[core]={'core':core,'members':sorted(members),'n_members':len(members),'n_strict_pairs':len(strict_pairs),'strict_members':sorted({k for p in strict_pairs for k in p}),'n_disjoint_strict_pairs':len(max_disjoint(strict_pairs))}
    for (cc,f,ns),entries in rel.items():
        unique={(k,core):(k,core,hc,hf) for k,core,hc,hf,_ in entries}
        for x,y in itertools.combinations(unique.values(),2):
            k,c,hc,hf=x;j,d,_,_=y
            if k==j or c==d or by[k]['formula']!=by[j]['formula']:continue
            pk=pairkey(k,j);frac=hc/max(by[k]['heavy_atoms'],by[j]['heavy_atoms'],1)
            # aromatic relocation is an exact one-site edit, regardless of
            # whether the transferred connector is large. Still flag low core.
            edges[pk].append({'method':METHODS[2],'strict':bool(frac>=a.min_core_fraction and hc>=3),'core_fraction':frac,'core':cc,'fragment':f,'anchored_core_by_group':{k:c,j:d},'backbone_connector':ns==1})
    pairs=[];priority={METHODS[1]:0,METHODS[2]:1,METHODS[0]:2}
    for pk,es in sorted(edges.items()):
        # Exact candidate alternatives retained; avoid inflated pair counts.
        es=list({json.dumps(e,sort_keys=True):e for e in es}.values())
        es.sort(key=lambda e:(not e['strict'],-e['core_fraction'],priority[e['method']],json.dumps(e,sort_keys=True)))
        e=es[0];x,y=map(by.get,pk);delta={k:y['fg_counts'][k]-x['fg_counts'][k] for k in FG if y['fg_counts'][k]!=x['fg_counts'][k]}
        # Multiple exact edit routes are not necessarily distinct mechanisms.
        # Report alternative methods and primary edit; no claim of unique assignment.
        pairs.append({'pair_id':f'E{len(pairs)+1:04d}','groups':list(pk),'items':[x['items'],y['items']],'smiles':[x['canonical_smiles'],y['canonical_smiles']],'spectra':[x['n_spectra'],y['n_spectra']],'available_spectra':[x['n_available_spectra'],y['n_available_spectra']],'fg_delta_B_minus_A':delta,'same_FG_counts':not bool(delta),'primary':e,'n_exact_edit_routes':len(es),'alternative_methods':sorted(set(z['method'] for z in es)),'alternative_edits':es[1:4]})
    strict=[p for p in pairs if p['primary']['strict']];broad=[p for p in pairs if not p['primary']['strict']];strict_available=[p for p in strict if min(p['available_spectra'])>=1];strict_multi=[p for p in strict if min(p['available_spectra'])>=2]
    pairmap={tuple(p['groups']):p for p in pairs};matched=defaultdict(list)
    for k,r in eligible.items():matched[signature(r['fg_counts'])].append(k)
    fgonly=[]
    for ms in matched.values():
        for p in itertools.combinations(sorted(ms),2):
            if p not in pairmap:fgonly.append(list(p))
    strict_ids={k for p in strict for k in p['groups']};strict_av_ids={k for p in strict_available for k in p['groups']}
    def subset_summary(ps):
        nodes={k for p in ps for k in p['groups']};disjoint=max_disjoint(tuple(p['groups']) for p in ps)
        return {'pairs':len(ps),'structures':len(nodes),'items':sum(by[k]['n_items'] for k in nodes),'spectra':sum(by[k]['n_spectra'] for k in nodes),'max_disjoint_pairs':len(disjoint),'example_max_disjoint_matching':disjoint}
    fam=sorted(family_records.values(),key=lambda f:(-f['n_strict_pairs'],-f['n_members'],f['core']))
    duplicates=[r['group_id'] for r in gl if r['n_items']>1]
    summary={'source_items':len(rows),'source_spectra':sum(len(r['graph_ids']) for r in rows),'available_spectra':sum(len(r['available_graph_ids']) for r in rows),'invalid_smiles_items':len(invalid),'valid_unique_structures':len(gl),'eligible_unique_structures':len(eligible),'eligible_items':sum(r['n_items'] for r in eligible.values()),'duplicate_structure_groups':len(duplicates),'duplicate_extra_items':sum(by[k]['n_items']-1 for k in duplicates),'strict':subset_summary(strict),'strict_available':subset_summary(strict_available),'strict_multiple_spectra_each':subset_summary(strict_multi),'broad_only':subset_summary(broad),'FG_count_only_pairs':len(fgonly),'FG_count_only_structures':len({k for p in fgonly for k in p}),'strict_same_FG':subset_summary([p for p in strict if p['same_FG_counts']]),'strict_changed_FG':subset_summary([p for p in strict if not p['same_FG_counts']]),'strict_by_method':{m:subset_summary([p for p in strict if p['primary']['method']==m]) for m in METHODS},'strict_family_candidates':len(fam),'ineligible_status_counts':dict(Counter(r['status'] for r in rowlog if r['status']!='eligible'))}
    return {'experiment':STEM,'revision':'v1.0','source':source,'settings':{'min_core_fraction':a.min_core_fraction,'max_pendant_heavy':a.max_pendant_heavy,'max_CH2':a.max_ch2,'min_core_heavy_atoms':3,'FG_SMARTS':FG,'RDKit_version':rdBase.rdkitVersion},'summary':summary,'items':rowlog,'structures':gl,'strict_pairs':strict,'broad_only_pairs':broad,'FG_count_only_pairs':fgonly,'duplicate_group_ids':duplicates,'scaffold_families':fam,'limitations':['Exact repeat-unit graph edits are candidate structural controls, not matched experimental conditions. No FTIR quality/CO2 labels used. Spectrum availability means CSV exists, not valid or independent replicate.','Two terminal polymer attachment atoms retained. Atom map labels ignored; original isotope labels retained. No repeat-unit boundary normalization or repeat expansion. Exact canonical SMILES duplicates can still differ in morphology, stereoregularity, molecular weight and measurements.','Pendant/H substitution uses exact single-bond-cut anchored common core; strict cutoff is >=3 conserved heavy atoms, >=min_core_fraction of larger structure, and <=max_pendant_heavy per changed fragment. Backbone homolog uses contiguous nonring CH2 removal separating two original stars; cutoff on conserved fraction and >=3 atoms. Aromatic relocation requires equal capped core, detached fragment, formula and unequal anchored core. Strict means rule-qualified, not independently chemically validated.','Charged/radical, non-two-terminal, disconnected and explicit stereochemical graphs kept in coverage audit but excluded from automatic edit enumeration. No arbitrary MCS matches called controlled pairs; complex/multi-site edits can be missed.','Primary edit chosen by strict eligibility then highest conserved fraction; multiple graph edits may explain a pair. Families and pair counts overlap; maximum node-disjoint matching is a more conservative count of structurally nonoverlapping contrasts, not statistical independence.','SMARTS counts overlap and depend on repeat-unit conventions; same count is not chemical equivalence. FG-only pairs are not strict or broad graph-edit candidates. Manual verification of candidate structures and raw spectra required before chemical interpretation.']}

def draw(r,path,dpi):
    s=r['summary'];plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'axes.linewidth':.85})
    fig,ax=plt.subplots(2,2,figsize=(12.8,8.4),constrained_layout=True)
    blue='#4b83b5';green='#2c897f';orange='#c78059';grey='#999999'
    def bars(a,labels,vals,colors,title,xlabel):
        ys=list(range(len(labels)));a.barh(ys,vals,color=colors,height=.64);a.set_yticks(ys,labels);a.invert_yaxis();a.set_title(title,loc='left',fontweight='semibold');a.set_xlabel(xlabel);a.grid(axis='x',alpha=.15);a.set_axisbelow(True);a.set_xlim(0,max(vals+[1])*1.25)
        for y,v in zip(ys,vals):a.text(v+max(vals+[1])*.025,y,str(v),va='center',fontsize=10)
        a.spines[['top','right']].set_visible(False)
    bars(ax[0,0],['Original Items','Valid unique structures','Eligible unique structures','Strict-pair structures','Strict-pair Items'],[s['source_items'],s['valid_unique_structures'],s['eligible_unique_structures'],s['strict']['structures'],s['strict']['items']],[grey,blue,blue,green,green],'a | Cohort & structural coverage','Count')
    a=ax[0,1];lab=['Strict local edits','Broad graph edits','FG-count only'];v=[s['strict']['pairs'],s['broad_only']['pairs'],s['FG_count_only_pairs']];bars(a,lab,v,[green,orange,grey],'b | Distinct canonical-structure pairs','Pair count (overlapping)')
    a=ax[1,0];lab=['Pendant / H','Backbone CH₂','Aromatic relocation'];v=[s['strict_by_method'][m]['pairs'] for m in METHODS];bars(a,lab,v,[blue,green,orange],'c | Strict pair types (primary edit)','Pair count')
    a=ax[1,1];lab=['All strict','Same FG counts','Changed FG counts','Both ≥1 spectrum','Both ≥2 spectra'];keys=['strict','strict_same_FG','strict_changed_FG','strict_available','strict_multiple_spectra_each'];v=[s[k]['max_disjoint_pairs'] for k in keys];bars(a,lab,v,[green,blue,orange,green,green],'d | Nonoverlapping structural contrasts','Maximum node-disjoint pairs')
    fig.suptitle('4_latent_21b1 | Controlled chemical structure pair audit\n'+f"{s['source_items']} Items / {s['source_spectra']} mapped spectra · {s['strict_family_candidates']} candidate scaffold families · no property or spectral fitting",fontsize=15,fontweight='bold')
    fig.savefig(path,dpi=dpi,facecolor='white');plt.close(fig)

def save(r,out,dpi):
    out.mkdir(parents=True,exist_ok=True);p=out/(STEM+'.json');q=out/(STEM+'.png')
    data=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(data)>10_000_000:raise ValueError('JSON exceeds 10 MB; tighten candidate thresholds or compact alternatives')
    draw(r,q,dpi);p.write_bytes(data);print('PNG:',q,'\nJSON:',p,f'({len(data)/1e6:.3f} MB)')

def selftest(a):
    import tempfile
    ss=['*CC(*)c1ccccc1','*CC(*)c1ccc(F)cc1','*CC(*)c1cc(F)ccc1','*CC(*)c1ccc(Cl)cc1','*CC(*)c1ccccc1','*CCCCO*','*CCCO*','*CCO*','*CC(*)C(=O)OC','*CC(*)(C)C(=O)OC','badSMILES','*CC(O)C','*Nc1cccc(NC(=O)c2ccc(C(*)=O)cc2)c1','*Nc1ccc(NC(=O)c2ccc(C(*)=O)cc2)cc1']
    rows=[{'Item':str(i+1),'SMILES':x,'graph_ids':[str(2*i+1),str(2*i+2)],'available_graph_ids':[str(2*i+1),str(2*i+2)]} for i,x in enumerate(ss)]
    r=audit(rows,a,{'synthetic':True});lookup={tuple(sorted([i for x in p['items'] for i in x],key=int)):p for p in r['strict_pairs']+r['broad_only_pairs']}
    def get(i,j):
        return next(p for p in r['strict_pairs']+r['broad_only_pairs'] if any(i in z for z in p['items']) and any(j in z for z in p['items']))
    assert r['summary']['source_items']==14 and r['summary']['duplicate_extra_items']==1 and r['summary']['invalid_smiles_items']==1
    assert get('1','2')['primary']['method']==METHODS[0] and get('1','2')['primary']['strict']
    assert METHODS[2] in get('2','3')['alternative_methods'] and get('2','3')['primary']['strict']
    assert METHODS[1] in get('6','7')['alternative_methods'] and get('6','7')['primary']['strict']
    assert METHODS[0] in get('9','10')['alternative_methods']
    assert METHODS[2] in get('13','14')['alternative_methods']
    assert r['summary']['strict']['max_disjoint_pairs']<=r['summary']['strict']['structures']//2
    with tempfile.TemporaryDirectory() as tmp:save(r,Path(tmp),min(a.dpi,120))
    print('SELF-TEST PASSED (synthetic structures, no project outputs).')

def main():
    a=parse();imports();start=time.time()
    if a.self_test:return selftest(a)
    if a.plot_only is not None:
        p=Path(a.plot_only) if a.plot_only else a.out_dir/(STEM+'.json');r=json.loads(p.read_text(encoding='utf-8-sig'))
        if r.get('experiment')!=STEM:raise ValueError('Wrong JSON')
        a.out_dir.mkdir(parents=True,exist_ok=True);draw(r,a.out_dir/(STEM+'.png'),a.dpi);print('PNG redrawn; JSON unchanged');return
    rows,source=load(a);r=audit(rows,a,source);r['elapsed_seconds']=time.time()-start;save(r,a.out_dir,a.dpi);s=r['summary']
    print(json.dumps(s,ensure_ascii=False,indent=2));print('\nTOP candidate scaffold families:')
    for f in r['scaffold_families'][:10]:print(f"  {f['n_strict_pairs']:3d} strict pairs / {len(f['strict_members']):2d} strict member structures | {f['core']}")

if __name__=='__main__':main()
