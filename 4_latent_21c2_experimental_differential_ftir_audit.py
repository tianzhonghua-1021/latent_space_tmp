#!/usr/bin/env python3
"""21c2 | Experimental differential FTIR of conserved ester local edits.
No model training. CO2 is only the historical cohort label. Run in polybench2026.
Requires 21c1 and 21b1 JSONs plus the native FTIR CSVs and matching graphs.csv.
No dependency on earlier scripts, encoder checkpoints, or Stage 20.
"""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, os, time
from pathlib import Path
from collections import Counter, defaultdict
ROOT = Path(__file__).resolve().parent
STEM = '4_latent_21c2_experimental_differential_ftir_audit'
C1 = '4_latent_21c1_chemical_edit_localization_audit.json'
B1 = '4_latent_21b1_controlled_chemical_pair_audit.json'
LEVELS = ('L1','L2','L3+')
WINDOWS = {'1120-1200':(1060,1250), '1740-1800':(1650,1850), '3200-3400':(3050,3650), '1680-1800':(1650,1850)}
METHODS = ('ALS 1e4','ALS 1e5','Local endpoints')
PRIMARY = METHODS[0]
COLORS = ('#4b83b5','#2c897f','#c78059')
# Predeclared from 21b3, not selected from 21c2 outcomes; sign = second Item minus first.
EXAMPLES = [('E0941','136','145','Butyl n → iso'), ('E0949','136','156','Butyl n → tert'), ('E1074','155','147','Propyl n → iso'), ('E0977','138','146','Decyl remote')]
FAMILIES = ('Methacrylate','Acrylate','Vinyl ester','Other ester')
EDIT_TYPES = ('Same-formula isomer','H ↔ fragment','Other replacement')

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2'); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--reference-21c1',type=Path,default=ROOT/'4_latent_21c1_outputs'/C1)
    p.add_argument('--reference-21b1',type=Path,default=ROOT/'4_latent_21b1_outputs'/B1)
    p.add_argument('--data-dir',type=Path); p.add_argument('--graphs',type=Path); p.add_argument('--out-dir',type=Path)
    p.add_argument('--ordinate',choices=['absorbance','transmittance-percent','transmittance-fraction'],default='absorbance')
    p.add_argument('--step',type=float,default=5.); p.add_argument('--min-area-snr',type=float,default=1.)
    p.add_argument('--max-gap-steps',type=float,default=None); p.add_argument('--dpi',type=int,default=600)
    p.add_argument('--check-inputs',action='store_true',help='Verify cohort and graph mapping only; no spectral extraction')
    p.add_argument('--self-test',action='store_true'); p.add_argument('--plot-only',nargs='?',const='',default=None,metavar='JSON')
    a=p.parse_args()
    if not (a.threads>0 and a.dpi>0 and 0<a.step<=10 and a.min_area_snr>0 and (a.max_gap_steps is None or a.max_gap_steps>=1)):
        p.error('Invalid settings')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]=str(a.threads)
    return a

def imports():
    global np, nx, plt, Chem, rdMolDescriptors, cdist, tqdm, threadpool_limits
    import numpy as np
    import networkx as nx
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from scipy.spatial.distance import cdist
    from tqdm import tqdm
    from threadpoolctl import threadpool_limits

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float):return x if np.isfinite(x) else None
    if isinstance(x,Path):return str(x)
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x

def idstr(v):
    f=float(str(v).strip())
    if not np.isfinite(f) or f!=int(f):raise ValueError('Noninteger ID: '+str(v))
    return str(int(f))

def read_graphs(p):
    out={}
    with Path(p).open(encoding='utf-8-sig',newline='') as f:
        for k,r in enumerate(csv.reader(f)):
            if not r or not any(v.strip() for v in r):continue
            if len(r)!=2:raise ValueError(f'{p}:{k+1}: expected Graph, Item columns')
            try:g,i=map(idstr,r)
            except ValueError:
                if k==0 and 'item' in r[1].lower():continue
                raise
            if g in out:raise ValueError('Duplicate Graph ID '+g)
            out[g]=i
    if not out:raise ValueError('Empty graphs mapping')
    return out

def raw_paths(a,expected_hash):
    data=Path(a.data_dir or ROOT/'2_spec_stage1_reproduction'/'sources'/'ftir_prior'/'data').resolve()
    if not data.is_dir():raise FileNotFoundError(f'Raw spectra directory {data}; pass --data-dir')
    if a.graphs:found=[a.graphs.resolve()]
    else:
        found=list(dict.fromkeys(p.resolve() for p in (data/'graphs.csv',data.parent/'graphs.csv',data.parent.parent/'graphs.csv',ROOT/'2_spec_stage1_reproduction'/'data'/'bath1709'/'graphs.csv') if p.is_file()))
        if not found:found=list((ROOT/'2_spec_stage1_reproduction').rglob('graphs.csv'))
    matches=[p for p in found if p.is_file() and sha(p)==expected_hash]
    if not matches:raise ValueError(f'No graphs.csv matches 21b1 SHA256 {expected_hash}; use --graphs. Candidates: {found}')
    return data,matches[0]

def family(m):
    # Explicit repeat-unit motifs; intentionally coarse, not independent scaffold families.
    for title,s in [('Methacrylate','[#0]-[CH2]-[C;X4]([#0])([CH3])-[CX3](=[OX1])-[OX2]'),('Acrylate','[#0]-[CH2]-[CH;X4]([#0])-[CX3](=[OX1])-[OX2]'),('Vinyl ester','[#0]-[CH2]-[CH;X4]([#0])-[OX2]-[CX3](=[OX1])')]:
        if m.HasSubstructMatch(Chem.MolFromSmarts(s)):return title
    return 'Other ester'

def select(c,b):
    strict={p['pair_id']:p for p in b['strict_pairs']}; groups={g['group_id']:g for g in b['structures']}; items={str(q['Item']):q for q in b['items']}
    design=[]; excluded=[]; seen=set()
    for p in c['pairs']:
        es=p.get('motif_summary',{}).get('ester',{}); level=es.get('level'); pid=p['pair_id']
        if not p['same_FG_counts'] or es.get('status')!='Conserved' or level not in LEVELS or p.get('mapping_issue'):
            excluded.append(pid); continue
        if pid in seen:raise ValueError('Duplicate pair '+pid)
        seen.add(pid); old=strict[pid]; gs=list(p['groups']); ss=list(p['smiles']); ii=[list(map(str,s)) for s in p['items']]
        if not old['same_FG_counts'] or list(old['groups'])!=gs:raise ValueError('Pair identity mismatch '+pid)
        for k,g in enumerate(gs):
            if groups[g]['canonical_smiles']!=ss[k] or set(map(str,groups[g]['items']))!=set(ii[k]):raise ValueError('Structure mismatch '+pid)
            for i in ii[k]:
                if set(map(str,items[i]['available_graph_ids']))!=set(map(str,p['available_graph_ids_by_item'][k][i])):raise ValueError('Available Graph IDs mismatch '+pid+'/'+i)
        mols=[Chem.MolFromSmiles(s) for s in ss]
        if any(m is None for m in mols):raise ValueError('Invalid SMILES '+pid)
        fs=[family(m) for m in mols]; fam=fs[0] if fs[0]==fs[1] else 'Cross family'
        formulas=[rdMolDescriptors.CalcMolFormula(m) for m in mols]; heavy=[sum(x.GetAtomicNum()>1 for x in m.GetAtoms()) for m in mols]
        frag=p['primary'].get('fragment_by_group',{}); fsize=p['primary'].get('fragment_heavy_by_group',{}); ff=[frag.get(g) for g in gs]
        et=EDIT_TYPES[0] if formulas[0]==formulas[1] else EDIT_TYPES[1] if 'H' in ff else EDIT_TYPES[2]
        design.append(dict(pair_id=pid,groups=gs,items=ii,smiles=ss,level=level,ester_distances=es['distances'],family_ids=p['family_ids'],family=fam,endpoint_families=fs,edit_type=et,family_edit_type=fam+' | '+et,formula=formulas,heavy_atoms=heavy,abs_heavy_atom_change=abs(heavy[1]-heavy[0]),fragment_heavy_total=sum(fsize.values()) if len(fsize)==2 else None,fragments=ff,method=p['primary']['method'],available_graph_ids_by_item=p['available_graph_ids_by_item']))
    if not design:raise ValueError('No conserved ester L1–L3+ pairs')
    expected=c.get('motif_level_counts_same_FG',{}).get('ester',{})
    observed=Counter(p['level'] for p in design)
    if any(observed[l]!=expected.get(l) for l in LEVELS):raise ValueError(f'Ester-specific count mismatch: {observed} vs {expected}')
    return design,items,excluded

def mapping_rows(design,items,mapping):
    want=sorted({i for p in design for s in p['items'] for i in s},key=int); rows=[]
    for i in want:
        expected=set(map(str,items[i]['graph_ids'])); actual={g for g,k in mapping.items() if k==i}
        if expected!=actual:raise ValueError(f'Graph mapping mismatch Item {i}')
        rows.extend((g,i) for g in sorted(expected,key=int))
    return rows

def read_spectrum(p,ordinate):
    try:q=np.loadtxt(p,delimiter=',',ndmin=2,encoding='utf-8-sig')
    except ValueError:
        with Path(p).open(encoding='utf-8-sig') as f:head=f.readline().lower()
        if not any(k in head for k in ('wave','absorb','frequency','transmittance')):raise
        q=np.loadtxt(p,delimiter=',',ndmin=2,skiprows=1,encoding='utf-8-sig')
    if q.shape[1]!=2 or len(q)<8 or not np.isfinite(q).all():raise ValueError('Invalid two-column finite spectrum')
    x,y=q[np.argsort(q[:,0])].T
    if np.any(np.diff(x)<=0):raise ValueError('Duplicate wavenumbers')
    if ordinate!='absorbance':
        t=y/(100 if ordinate=='transmittance-percent' else 1)
        if np.any(t<=0) or np.any(t>1.000001):raise ValueError('Invalid transmittance range')
        y=-np.log10(t)
    return x,y

def als(x,y,lam):
    # Same irregular-native-grid penalty and asymmetry as 21a/21b3.
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    h=np.diff(x)/np.median(np.diff(x));l,r=h[:-1],h[1:];n=len(x)
    d=diags([2/(l*(l+r)),-2/(l*r),2/(r*(l+r))],[0,1,2],shape=(n-2,n),format='csc');pen=lam*(d.T@d);w=np.ones(n)
    for _ in range(15):
        z=spsolve(diags(w,format='csc')+pen,w*y);new=np.where(y>z,.01,.99)
        if np.array_equal(new,w):return z,True
        w=new
    return z,False

def weights(x):
    d=np.diff(x);return np.r_[d[0]/2,(d[1:]+d[:-1])/2,d[-1]/2]
def grids(step):
    return {w:np.linspace(float(w.split('-')[0]),float(w.split('-')[1]),int(np.ceil((float(w.split('-')[1])-float(w.split('-')[0]))/step))+1) for w in WINDOWS}

def profiles(x,y,gg,a):
    bases={m:als(x,y,l) for m,l in zip(METHODS[:2],(1e4,1e5))};out={};qc={}
    for w,sup in WINDOWS.items():
        gx=gg[w];lo,hi=gx[[0,-1]]; mask=(x>=sup[0])&(x<=sup[1]);xx=x[mask];core=(xx>=lo)&(xx<=hi)
        r={};out[w]=r;info={};qc[w]=info
        if len(xx)<8 or core.sum()<5 or x[0]>sup[0] or x[-1]<sup[1]:info['reason']='insufficient window/support coverage';continue
        dx=np.median(np.diff(xx));edges=(x[:-1]<hi)&(x[1:]>lo);gap=float(np.max(np.diff(x)[edges])/dx);info['native_gap_steps']=gap
        if a.max_gap_steps is not None and gap>a.max_gap_steps:info['reason']='native gap threshold';continue
        yl,yh=np.interp([lo,hi],x,y);local=yl+(yh-yl)*(x-lo)/(hi-lo)
        for m in METHODS:
            base,conv=(local,True) if m==METHODS[2] else bases[m];z=y-base;zz=z[mask];status={'converged':bool(conv)};info[m]=status
            if not np.isfinite(z).all():status['reason']='nonfinite baseline';continue
            # Historical area QC, not a calibrated integrated-area SNR.
            d=zz[1:-1]-(zz[:-2]+(zz[2:]-zz[:-2])*(xx[1:-1]-xx[:-2])/(xx[2:]-xx[:-2]));noise=1.4826*np.median(abs(d-np.median(d)))/np.sqrt(1.5)
            v=np.maximum(np.interp(gx,x,z),0);area=float(v@weights(gx));status['area']=area
            if area<=max(a.min_area_snr*noise*dx,1e-12):status['reason']='low positive area';continue
            r[m]=v
    return out,qc

def extract(a,data,rows,gg):
    records=[]
    for g,i in tqdm(rows,desc='Ester contrasts: raw FTIR',unit='spectrum'):
        r={'Graph':g,'Item':i,'profiles':{}}
        try:
            p=data/(g+'.csv');x,y=read_spectrum(p,a.ordinate);r['sha256']=sha(p);r['profiles'],r['qc']=profiles(x,y,gg,a)
        except (OSError,ValueError,ArithmeticError) as e:r['error']=str(e)
        records.append(r)
    return records

def within(A,metric):
    return float(np.median(metric(A,A)[np.triu_indices(len(A),1)])) if len(A)>=2 else np.nan

def contrast(p,F,metric):
    sides=p['items'];valid=[{i:len(F[i]) if i in F else 0 for i in side} for side in sides]
    result={'valid_spectra_per_item':valid,'all_items_present':all(n>0 for side in valid for n in side.values()),'complete_within_reference':False,'between':None,'within_A':None,'within_B':None,'within_max':None,'Q':None,'log2_Q':None,'delta':None,'mean_A':None,'mean_B':None,'within_by_item':None}
    # Do not silently switch to a subset of duplicate canonical Items.
    if not result['all_items_present']:return result
    A,B=[[F[i] for i in side] for side in sides];means=[np.mean([v.mean(0) for v in seq],axis=0) for seq in (A,B)]
    between=float(np.median([np.median(metric(u,v)) for u in A for v in B]));wb=[{i:within(F[i],metric) for i in side} for side in sides]
    ok=all(np.isfinite(x) for side in wb for x in side.values());result.update(between=between,mean_A=means[0],mean_B=means[1],delta=means[1]-means[0],within_by_item=wb,complete_within_reference=ok)
    if ok:
        wa,wbm=[float(np.median(list(side.values()))) for side in wb];den=max(wa,wbm);q=between/den if den>1e-14 else None
        result.update(within_A=wa,within_B=wbm,within_max=den,Q=q,log2_Q=float(np.log2(q)) if q is not None and q>0 else None)
    return result

def analyze(gg,records,design):
    results={};coverage={};means={}
    for w,gx in gg.items():
        wt=weights(gx);results[w]={};coverage[w]={};means[w]={}
        for meth in METHODS+('ALS 1e4 all-valid',):
            use=PRIMARY if meth.endswith('all-valid') else meth;matched=not meth.endswith('all-valid')
            valid=[r for r in records if use in r['profiles'].get(w,{}) and (not matched or all(m in r['profiles'][w] for m in METHODS))]
            by=defaultdict(list);byid=defaultdict(list)
            for r in valid:by[r['Item']].append(r['profiles'][w][use]);byid[r['Item']].append(r['Graph'])
            P={i:np.stack(v) for i,v in by.items()};areas={i:v@wt for i,v in P.items()};I={i:np.log(v)[:,None] for i,v in areas.items()};S={i:v/areas[i][:,None] for i,v in P.items()}
            metrics={'Intensity':(I,lambda A,B:cdist(A,B,'cityblock')),'Shape':(S,lambda A,B:.5*cdist(A*wt,B*wt,'cityblock'))}
            details={}
            for p in design:
                d={k:contrast(p,F,metric) for k,(F,metric) in metrics.items()}
                d['graph_ids_by_item']=[{i:byid.get(i,[]) for i in side} for side in p['items']]
                # Full nonnegative corrected profile difference, on the same oriented endpoints.
                if d['Shape']['all_items_present']:
                    u,v=[np.mean([P[i].mean(0) for i in side],axis=0) for side in p['items']];d['profile_delta']=v-u
                else:d['profile_delta']=None
                details[p['pair_id']]=d
            results[w][meth]=details;coverage[w][meth]={'valid_graphs':len(valid),'valid_items':len(P),'graph_ids_by_item':dict(byid)}
            # Endpoint means for future splits; shape = mean of individual normalized spectra.
            means[w][meth]={i:{'mean_shape':S[i].mean(0),'mean_log_area':float(I[i].mean()),'mean_profile':P[i].mean(0),'n':len(P[i])} for i in P}
    return results,coverage,means

def matching(ps):
    g=nx.Graph();g.add_edges_from(tuple(p['groups']) for p in ps)
    m=nx.max_weight_matching(g,maxcardinality=True);return sorted([sorted(e) for e in m])
def support(ps):
    m=matching(ps);return {'pairs':len(ps),'structures':len({g for p in ps for g in p['groups']}),'items':len({i for p in ps for s in p['items'] for i in s}),'max_node_disjoint':len(m),'example_matching':m,'overlapping_scaffold_ids':sorted({f for p in ps for f in p['family_ids']})}
def validq(d):return d['Q'] is not None and np.isfinite(d['Q'])
def summary(design,results):
    out={}
    for w,ms in results.items():
        out[w]={}
        for m,rs in ms.items():
            o={};out[w][m]=o
            for lev in LEVELS+('All',):
                ps=[p for p in design if lev=='All' or p['level']==lev];o[lev]={'candidate':support(ps),'delta_valid':support([p for p in ps if rs[p['pair_id']]['Shape']['delta'] is not None])}
                for kind in ('Shape','Intensity'):
                    pp=[p for p in ps if validq(rs[p['pair_id']][kind])];q=np.array([rs[p['pair_id']][kind]['Q'] for p in pp]);o[lev][kind]={**support(pp),'median_Q':float(np.median(q)) if len(q) else None,'n_Q_gt_1':int((q>1).sum()),'n_Q_gt_2':int((q>2).sum()),'n_Q_zero':int((q==0).sum()),'q_values':q}
            # Cross-level family and edit-type support; no pooled hypothesis test.
            o['strata']={}
            for attr in ('family','edit_type','abs_heavy_atom_change','family_edit_type'):
                t={};o['strata'][attr]=t
                for val in sorted({p[attr] for p in design}):
                    t[str(val)]={}
                    for lev in LEVELS:
                        pp=[p for p in design if p[attr]==val and p['level']==lev and validq(rs[p['pair_id']]['Shape'])];q=[rs[p['pair_id']]['Shape']['Q'] for p in pp];t[str(val)][lev]={**support(pp),'median_Q':float(np.median(q)) if q else None}
    return out

def draw(j,path,dpi):
    de=j['design'];sp=j['spectral'];su=j['summary'];gg=j['grids'];fig,ax=plt.subplots(3,2,figsize=(15,14),constrained_layout=True);a,b,c,d,e,f=ax.flat
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig.get_layout_engine().set(rect=(0,.032,1,.968))
    for aa in ax.flat:
        aa.spines['top'].set_visible(False);aa.spines['right'].set_visible(False)
    x=np.arange(3);s=su['1120-1200'][PRIMARY]
    for k,(label,vals,col) in enumerate([('Candidates',[s[l]['candidate']['pairs'] for l in LEVELS],'#999999'),('Complete Q',[s[l]['Shape']['pairs'] for l in LEVELS],COLORS[0]),('Node-disjoint Q',[s[l]['Shape']['max_node_disjoint'] for l in LEVELS],COLORS[1])]):
        bar=a.bar(x+(k-1)*.25,vals,.24,label=label,color=col);a.bar_label(bar,padding=2,fontsize=9)
    a.set_xticks(x,LEVELS);a.set_ylabel('Pair count');a.set_title('a | Ester edit support (1120–1200)',loc='left',fontweight='bold');a.legend(frameon=False,fontsize=9);a.set_ylim(0,max([s[l]['candidate']['pairs'] for l in LEVELS])*1.24)
    def scatter_panel(ax,kind):
        for wi,w in enumerate(WINDOWS):
            for li,l in enumerate(LEVELS):
                ps=[p for p in de if p['level']==l];qs=[sp[w][PRIMARY][p['pair_id']][kind]['log2_Q'] for p in ps];v=np.asarray([q for q in qs if q is not None],float);pos=wi+(li-1)*.22
                if len(v):
                    jitter=np.linspace(-.075,.075,len(v)) if len(v)>1 else np.zeros(1);ax.scatter(pos+jitter,v,s=18,color=COLORS[li],alpha=.55);ax.plot([pos-.09,pos+.09],[np.median(v)]*2,color=COLORS[li],lw=3)
                ax.text(pos,.02,str(len(v)),transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=8,color=COLORS[li])
        ax.axhline(0,color='#777777',lw=1,ls='--');ax.set_xticks(range(len(WINDOWS)),[w.replace('-','–') for w in WINDOWS],rotation=15);ax.set_ylabel('log₂ Q');ax.grid(axis='y',alpha=.15);ax.margins(y=.13)
        for l,col in zip(LEVELS,COLORS):ax.scatter([],[],color=col,label=l,s=24)
        ax.legend(frameon=False,fontsize=9,ncol=3,loc='upper right')
    scatter_panel(b,'Shape');b.set_title('b | Shape response vs within-Item variation',loc='left',fontweight='bold')
    scatter_panel(c,'Intensity');c.set_title('c | Intensity response vs within-Item variation',loc='left',fontweight='bold')
    for li,l in enumerate(LEVELS):
        for p in [p for p in de if p['level']==l]:
            v=[sp['1120-1200'][m][p['pair_id']]['Shape']['log2_Q'] for m in METHODS]
            if all(q is not None for q in v):d.plot(np.arange(3)+(li-1)*.06,v,'o-',ms=3,lw=.8,color=COLORS[li],alpha=.28)
        vals=[]
        for m in METHODS:
            v=[sp['1120-1200'][m][p['pair_id']]['Shape']['log2_Q'] for p in de if p['level']==l];v=[q for q in v if q is not None];vals.append(np.median(v) if v else np.nan)
        d.plot(np.arange(3)+(li-1)*.06,vals,'o-',lw=2.6,color=COLORS[li],label=l)
    d.axhline(0,color='#777777',ls='--',lw=1);d.set_xticks(range(3),METHODS);d.set_ylabel('log₂ Q');d.set_title('d | Baseline sensitivity (same Graph IDs)',loc='left',fontweight='bold');d.legend(frameon=False);d.grid(axis='y',alpha=.15)
    look={p['pair_id']:p for p in de};w='1120-1200';gx=np.asarray(gg[w]);example_cols=['#4b83b5','#c78059','#775a9e','#a28d3b']
    for (pid,i,k,label),col in zip(EXAMPLES,example_cols):
        if pid not in look:continue
        p=look[pid];r=sp[w][PRIMARY][pid]['Shape'];v=r['delta']
        if v is None:continue
        sign=1 if i in p['items'][0] and k in p['items'][1] else -1 if k in p['items'][0] and i in p['items'][1] else None
        if sign is None:raise ValueError('Example orientation mismatch '+pid)
        e.plot(gx,sign*np.asarray(v)*(gx[-1]-gx[0]),label=f'{label} ({p["level"]})'+(' *' if not r['complete_within_reference'] else ''),color=col,lw=1.8)
    e.axhline(0,color='#777777',lw=1);e.invert_xaxis();e.set_xlabel('Wavenumber (cm⁻¹)');e.set_ylabel('Window width × Δshape');e.set_title('e | Predeclared chemical contrasts',loc='left',fontweight='bold')
    if e.lines and len(e.lines)>1:e.legend(frameon=False,fontsize=9)
    # Descriptive medians of positive Q including zeros, stratified by chemical edit type.
    st=s['strata']; rows=[]
    for attr,labels in [('family',list(FAMILIES)+['Cross family']),('edit_type',list(EDIT_TYPES))]:
        for label in labels:
            if label in st[attr]:rows.append((label,st[attr][label]))
    for label in ('Methacrylate | H ↔ fragment','Methacrylate | Same-formula isomer','Acrylate | H ↔ fragment'):
        if label in st['family_edit_type']:rows.append((label.replace('Methacrylate','MA').replace('Acrylate','Acryl.'),st['family_edit_type'][label]))
    mat=np.full((len(rows),3),np.nan);counts=np.zeros_like(mat,int);dis=np.zeros_like(mat,int)
    for i,(_,r) in enumerate(rows):
        for k,l in enumerate(LEVELS):
            z=r[l];counts[i,k]=z['pairs'];dis[i,k]=z['max_node_disjoint'];q=z['median_Q'];mat[i,k]=np.log2(q) if q is not None and q>0 else np.nan
    if len(rows):
        im=f.imshow(mat,aspect='auto',vmin=-3,vmax=3,cmap='RdBu_r');f.set_xticks(range(3),LEVELS);f.set_yticks(range(len(rows)),[r[0] for r in rows]);fig.colorbar(im,ax=f,shrink=.75,label='log₂ median Q')
        for i,k in np.ndindex(mat.shape):f.text(k,i,(f'{mat[i,k]:.2f}\n{counts[i,k]}/{dis[i,k]}' if np.isfinite(mat[i,k]) else f'—\n{counts[i,k]}/{dis[i,k]}'),ha='center',va='center',fontsize=9,color='white' if np.isfinite(mat[i,k]) and abs(mat[i,k])>2 else '#222222')
    else:f.text(.5,.5,'No valid strata',ha='center',va='center',transform=f.transAxes)
    f.set_title('f | Chemical strata (pairs / node-disjoint)',loc='left',fontweight='bold')
    fig.suptitle(f'4_latent_21c2 | Experimental differential FTIR\n{len(de)} conserved ester contrasts · {len(j["spectra"])} mapped spectra · descriptive only · no property fitting',fontsize=19,fontweight='bold')
    fig.text(.5,.003,'Q = median cross-Item distance / max side median within-Item distance. Counts overlap; * incomplete within reference. No inferential p-values.',ha='center',fontsize=9)
    fig.savefig(path,dpi=dpi,bbox_inches='tight',facecolor='white');plt.close(fig)

def build(a,design,records,gg,source,excluded):
    sp,cov,means=analyze(gg,records,design);return dict(experiment=STEM,revision='v1.0',settings=vars(a),source=source,design=design,excluded_pair_ids=excluded,grids=gg,spectra=records,spectral=sp,coverage=cov,item_means=means,summary=summary(design,sp),limitations=[
      'Ester-specific conserved motif levels from 21c1; not generic nearest-FG label. Other motifs excluded. 3200–3400 is a comparison window, not a chemically inert negative control. 1680–1800 overlaps 1740–1800 and is a sensitivity window, not an independent test.',
      'Primary contrasts use identical valid Graph IDs across three baseline methods separately per window. ALS-only all-valid sensitivity stored separately. Nonconverged ALS retained and logged for parity with 21b3. Native gaps logged; optional hard threshold. Positive-area QC matches 21b; not a calibrated SNR. Grid interpolation does not increase resolution.',
      'All canonical Items must have valid spectra for a delta; every Item on both sides must have at least two spectra for Q. Item means are equally weighted. Between = median of cross-Item median distances; within side = median of within-Item medians; Q uses max of two sides. Zero denominator undefined. Shape uses total variation; Intensity uses absolute natural-log-area difference. Signed delta is B minus A as ordered in design.',
      'Pair counts and scaffold memberships overlap; maximum node-disjoint matching removes shared structures within a subset, not experimental or statistical dependence. Different levels can reuse structures. No significance testing or proof of distance effect. Edit type, chemistry family and absolute heavy-atom change are descriptive controls; they are not matched causal factors.',
      'Spectra can differ in preparation or measurement; absorbance units assumed as supplied. No absolute oscillator strengths, specific mode assignment, CO2 label fitting, or causal claims. Future backmapping must hold out both endpoints and preferably chemical families; do not train on pairwise splits.',
      'L3+ contains different exact distances. Formula-matched isomers and composition-changing edits not assumed equivalent. Representative 21b3 contrasts predeclared; not independent validation.'])

def save(j,dst,dpi):
    dst.mkdir(parents=True,exist_ok=True);p=dst/(STEM+'.json');s=json.dumps(clean(j),ensure_ascii=False,allow_nan=False,separators=(',',':'));size=len(s.encode('utf-8'))
    if size>10_000_000:raise ValueError(f'JSON exceeds 10 MB ({size}); use coarser --step if scientifically suitable')
    p.write_text(s,encoding='utf-8');draw(read(p),dst/(STEM+'.png'),dpi);print(f'Saved {p} ({size:,} bytes)')

def self_test(a):
    # Three synthetic spectra per endpoint; two bands have controlled shape change.
    from types import SimpleNamespace
    from tempfile import TemporaryDirectory
    x=np.arange(1000.,3801.,5.);gg=grids(5.);p={'pair_id':'E0949','groups':['P1','P2'],'items':[['136'],['156']],'level':'L1','family':'Methacrylate','edit_type':EDIT_TYPES[0],'family_edit_type':'Methacrylate | '+EDIT_TYPES[0],'abs_heavy_atom_change':0,'family_ids':['F1']};rec=[]
    for k,i in enumerate(('136','156')):
        for n in range(3):
            y=.03+.00001*(x-1000)+np.exp(-((x-(1150-15*k+n))/18)**2)+.5*np.exp(-((x-(1735+4*k+n))/22)**2)+.2*np.exp(-((x-(3310+10*k+n))/55)**2)
            pr,qc=profiles(x,y,gg,SimpleNamespace(max_gap_steps=None,min_area_snr=1.));rec.append({'Item':i,'Graph':str(k*3+n),'profiles':pr,'qc':qc})
    z=build(a,[p],rec,gg,{},[]);r=z['spectral']['1120-1200'][PRIMARY]['E0949']['Shape'];assert r['Q']>1 and abs(weights(gg['1120-1200'])@r['delta'])<1e-9
    assert np.allclose(r['delta'],r['mean_B']-r['mean_A']);assert z['summary']['1120-1200'][PRIMARY]['L1']['Shape']['max_node_disjoint']==1
    assert all(z['coverage']['1120-1200'][m]['valid_graphs']==6 for m in METHODS)
    r2=contrast(p,{'136':np.ones((1,1)),'156':np.ones((2,1))},lambda A,B:cdist(A,B,'cityblock'));assert r2['delta'] is not None and r2['Q'] is None
    with TemporaryDirectory() as t:save(z,Path(t),75)
    print('Synthetic extraction, signed deltas, Q, missing support and plotting: PASS')

def main():
    a=parse();imports();dst=a.out_dir or ROOT/'4_latent_21c2_outputs'
    if a.plot_only is not None:
        p=Path(a.plot_only) if a.plot_only else dst/(STEM+'.json');dst.mkdir(parents=True,exist_ok=True);draw(read(p),dst/(STEM+'.png'),a.dpi);return
    if a.self_test:self_test(a);return
    start=time.time();c=read(a.reference_21c1);b=read(a.reference_21b1)
    if c['source']['sha256']!=sha(a.reference_21b1):raise ValueError('21b1 JSON hash differs from 21c1 source; use the exact source file')
    design,items,excluded=select(c,b);print('Ester-specific candidates:',dict(Counter(p['level'] for p in design)),flush=True)
    print('Unique structures:',len({g for p in design for g in p['groups']}),'Items:',len({i for p in design for side in p['items'] for i in side}),flush=True)
    data,gp=raw_paths(a,b['source']['graphs_sha256']);rows=mapping_rows(design,items,read_graphs(gp));print('Mapped spectra:',len(rows),'graphs.csv:',gp,flush=True)
    if a.check_inputs:return
    gg=grids(a.step);source={'21c1_json':a.reference_21c1,'21c1_sha256':sha(a.reference_21c1),'21b1_json':a.reference_21b1,'21b1_sha256':sha(a.reference_21b1),'graphs':gp,'graphs_sha256':sha(gp),'raw_directory':data,'graph_item_pairs':rows}
    with threadpool_limits(limits=a.threads):records=extract(a,data,rows,gg);j=build(a,design,records,gg,source,excluded)
    j['elapsed_seconds']=time.time()-start
    for w in WINDOWS:
        print(w,'matched spectra',j['coverage'][w][PRIMARY]['valid_graphs'],'complete Q / node-disjoint:',[(l,j['summary'][w][PRIMARY][l]['Shape']['pairs'],j['summary'][w][PRIMARY][l]['Shape']['max_node_disjoint']) for l in LEVELS],flush=True)
    if not any(j['coverage'][w][PRIMARY]['valid_graphs'] for w in WINDOWS):raise ValueError('No matched valid spectra; check data directory, ordinate and QC')
    save(j,dst,a.dpi)
if __name__=='__main__':main()
