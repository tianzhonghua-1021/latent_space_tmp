#!/usr/bin/env python3
"""21b2: predefined chemical contrasts, no model training or CO2 analysis.
Requires 21b1 JSON, 21a/21b helpers and the successful 19a/18c representation loader.
Run in polybench2026. Per-band spectral QC, not the 21b complete-case cohort.
"""
from __future__ import annotations
import argparse, itertools, json, os, sys, time, warnings, importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STEM='4_latent_21b2_chemical_response_consistency_audit'
WINDOWS=('1120-1200','1740-1800','3200-3400')
SPACES=('RDKit','Polymer','Chain')
# Ordered, fixed before looking at spectra/latents. ID 149 represents the canonical
# group containing both 149 and 150. All associated Items are handled separately.
DESIGN=[('A','Side-chain length','149','140','C1 → C2'),('A','Side-chain length','140','155','C2 → C3'),('A','Side-chain length','155','136','C3 → C4'),('A','Side-chain length','136','154','C4 → C5'),('B','Butyl branching','136','145','n → iso'),('B','Butyl branching','136','156','n → tert'),('B','Butyl branching','145','156','iso → tert'),('C','Polyamide backbone','46','45','+2 CH₂'),('C','Polyamide backbone','45','54','+3 CH₂'),('C','Polyamide backbone','54','53','+1 CH₂'),('D','Backbone methylation','118','119','polyether'),('D','Backbone methylation','159','160','nitrile'),('D','Backbone methylation','27','149','acrylate')]

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--dpi',type=int,default=600);p.add_argument('--out-dir',type=Path);p.add_argument('--cohort-json',type=Path,default=ROOT/'4_latent_21b1_outputs'/'4_latent_21b1_controlled_chemical_pair_audit.json')
    p.add_argument('--plot-only',nargs='?',const='',default=None);p.add_argument('--self-test',action='store_true');p.add_argument('--check-inputs',action='store_true')
    p.add_argument('--data-dir',type=Path);p.add_argument('--graphs',type=Path);p.add_argument('--dataset');p.add_argument('--reference-21a');p.add_argument('--reference-21b');p.add_argument('--ordinate',choices=['absorbance','transmittance-percent','transmittance-fraction'],default='absorbance');p.add_argument('--step',type=float,default=5.);p.add_argument('--min-area-snr',type=float,default=1.);p.add_argument('--max-gap-steps',type=float,default=None);p.add_argument('--min-coordinate-overlap',type=float,default=.8)
    for k in ('input-dir','reference-script','reference-14e','reference-14f','manifest','reference-16a','reference-17e','reference-18c','reference-19a','reference-19b','reference-19g','reference-19h','reference-19g-json','checkpoint','embedding-npz','polymer-embeddings'):p.add_argument('--'+k)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_')
    a=p.parse_args();a.allow_no_manifest=False;a.permutations=200;a.learning_repeats=3;a.seeds=[40,42,123,2025,2026];a.outer_folds=5;a.inner_folds=3;a.bootstrap=2000
    if min(a.threads,a.dpi)<1 or not 0<a.step<=10 or not a.min_area_snr>0 or not 0<a.min_coordinate_overlap<=1 or (a.max_gap_steps is not None and a.max_gap_steps<1):p.error('Invalid settings')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]=str(a.threads)
    return a

def imports():
    global np,plt,tqdm,cdist,threadpool_limits
    import numpy as np
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tqdm import tqdm
    from scipy.spatial.distance import cdist
    from threadpoolctl import threadpool_limits

def module(p,name):
    p=Path(p).resolve()
    if not p.is_file():raise FileNotFoundError(f'Missing {p}; provide --reference path')
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float):return x if np.isfinite(x) else None
    if isinstance(x,Path):return str(x)
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x

def resolve_design(j):
    lookup={str(i):g for g in j['structures'] for i in g['items']};edges={frozenset(p['groups']):p for p in j['strict_pairs']};rows=[]
    for fam,title,i,k,label in DESIGN:
        A,B=lookup[i],lookup[k];edge=edges.get(frozenset((A['group_id'],B['group_id'])))
        if not edge:raise ValueError(f'Predeclared pair {i}/{k} not verified by 21b1; review design')
        if A['group_id']==B['group_id']:raise ValueError('Identical structures in contrast')
        rows.append(dict(family=fam,family_name=title,anchors=[i,k],label=label,groups=[A['group_id'],B['group_id']],items=[A['items'],B['items']],smiles=[A['canonical_smiles'],B['canonical_smiles']],pair_id=edge['pair_id'],edit=edge['primary'],same_FG_counts=edge['same_FG_counts']))
    return rows

def finite_mean(X):
    X=np.asarray(X,float);n=np.isfinite(X).sum(0);return np.divide(np.nansum(np.where(np.isfinite(X),X,np.nan),axis=0),n,out=np.full(X.shape[1],np.nan),where=n>0)

def standardize(X):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);sd=np.nanstd(X,axis=0);mu=np.nanmean(X,axis=0)
    keep=np.isfinite(sd)&(sd>1e-10)&(np.isfinite(X).sum(0)>=max(3,int(.5*len(X))))
    return (X[:,keep]-mu[keep])/sd[keep],np.flatnonzero(keep)

def distance(u,v,min_overlap):
    k=np.isfinite(u)&np.isfinite(v)
    if len(k)==0 or k.mean()<min_overlap:return np.nan,int(k.sum())
    return float(np.sqrt(np.mean((u[k]-v[k])**2))),int(k.sum())

def cosine(u,v,min_overlap):
    k=np.isfinite(u)&np.isfinite(v)
    if len(k)==0 or k.mean()<min_overlap:return np.nan
    n=np.linalg.norm(u[k])*np.linalg.norm(v[k]);return float(np.dot(u[k],v[k])/n) if n>1e-15 else np.nan

def latent_analysis(X,ids,structures,design,a):
    loc={str(x):i for i,x in enumerate(ids)};out={};directions={}
    for s in SPACES:
        G=[g for g in structures if all(str(i) in loc for i in g['items'])];names=[g['group_id'] for g in G]
        means=np.stack([finite_mean(X[s][[loc[str(i)] for i in g['items']]]) for g in G]);Z,cols=standardize(means);z=dict(zip(names,Z))
        ref=np.array([distance(u,v,a.min_coordinate_overlap)[0] for u,v in itertools.combinations(Z,2)]);ref=ref[np.isfinite(ref)]
        details={};dirs={}
        for p in design:
            u,v=[z[g] for g in p['groups']];d,n=distance(u,v,a.min_coordinate_overlap);pct=100*(np.sum(ref<d)+.5*np.sum(ref==d))/len(ref) if len(ref) and np.isfinite(d) else np.nan
            details[p['pair_id']]={'distance_RMS_z':d,'global_pair_percentile':pct,'shared_coordinates':n};dirs[p['pair_id']]=v-u
        out[s]={'reference_structures':names,'reference_pairs':len(ref),'reference_distance_quantiles':np.quantile(ref,[.05,.25,.5,.75,.95]) if len(ref) else [],'retained_columns':cols,'contrasts':details};directions[s]=dirs
    return out,directions

def weights(x):
    d=np.diff(x);return np.r_[d[0]/2,(d[1:]+d[:-1])/2,d[-1]/2]

def get_spectra(a,h,b,j,design):
    data,gp=h.raw_paths(a,j['source']['graphs_sha256']);assert h.sha(gp)==j['source']['graphs_sha256'],'Graph mapping hash mismatch'
    mapping=h.read_graphs(gp);items={str(r['Item']):r for r in j['items']};wanted={str(i) for p in design for side in p['items'] for i in side};rows=[]
    for i in sorted(wanted,key=int):
        exp=set(map(str,items[i]['graph_ids']));actual={g for g,k in mapping.items() if k==i}
        if actual!=exp:raise ValueError(f'Graph mapping mismatch Item {i}')
        rows.extend((g,i) for g in sorted(exp,key=int))
    gg=b.grids(a);V={w:{} for w in WINDOWS};audit=[]
    for gid,i in tqdm(rows,desc='Controlled-series FTIR',unit='spectrum'):
        try:
            p=data/(gid+'.csv');x,y=h.read_spectrum(p,a.ordinate);prof,why,gaps,conv=b.raw_profiles(a,h,x,y,gg)
            for w,v in prof.items():V[w].setdefault(i,[]).append((gid,v))
            audit.append({'Graph':gid,'Item':i,'valid_windows':list(prof),'reasons':why,'native_gap_steps':gaps,'ALS_converged':bool(conv),'sha256':h.sha(p)})
        except (OSError,ValueError,ArithmeticError) as e:audit.append({'Graph':gid,'Item':i,'valid_windows':[],'reasons':str(e)})
    return gg,V,audit

def within(A,metric):
    if len(A)<2:return np.nan
    D=metric(A,A);return float(np.median(D[np.triu_indices(len(A),1)]))

def spectral_analysis(gg,V,design):
    out={};directions={}
    for w in WINDOWS:
        wt=weights(gg[w]);profiles={i:np.stack([v for _,v in arr]) for i,arr in V[w].items() if arr};areas={i:p@wt for i,p in profiles.items()};I={i:np.log(v)[:,None] for i,v in areas.items()};S={i:p/areas[i][:,None] for i,p in profiles.items()}
        # Within-item only; distinct Items of identical canonical SMILES are not pooled as repeats.
        metrics={'Intensity':(I,lambda A,B:cdist(A,B,'cityblock')),'Shape':(S,lambda A,B:.5*cdist(A*wt,B*wt,'cityblock'))};details={};directions[w]={}
        for p in design:
            sides=[[str(i) for i in side if str(i) in profiles] for side in p['items']];counts=[{i:len(profiles[i]) for i in side} for side in sides];row={'valid_spectra_per_item':counts,'graph_ids':[{i:[g for g,_ in V[w][i]] for i in side} for side in sides]}
            for kind,(F,metric) in metrics.items():
                d={'between':np.nan,'within_A':np.nan,'within_B':np.nan,'within_max':np.nan,'excess':np.nan,'log2_ratio':np.nan,'signed_log_area_change':np.nan,'mean_A':None,'mean_B':None,'delta':None,'within_by_item':[],'complete_within_reference':False}
                if all(sides):
                    AA,BB=[np.mean([F[i].mean(0) for i in side],axis=0) for side in sides];cross=[float(np.median(metric(F[i],F[k]))) for i in sides[0] for k in sides[1]];d['between']=float(np.median(cross));d['mean_A']=AA;d['mean_B']=BB;d['delta']=BB-AA
                    wb=[{i:within(F[i],metric) for i in side} for side in sides];d['within_by_item']=wb
                    med=[float(np.median([v for v in z.values() if np.isfinite(v)])) if any(np.isfinite(v) for v in z.values()) else np.nan for z in wb];d['within_A'],d['within_B']=med
                    # Require every represented Item on both sides to have a within-Item comparator.
                    d['complete_within_reference']=all(sides[k]==list(map(str,p['items'][k])) and all(np.isfinite(v) for v in wb[k].values()) for k in (0,1))
                    if np.isfinite(med).all():
                        d['within_max']=max(med);d['excess']=d['between']-d['within_max']
                        if d['within_max']>1e-12 and d['between']>1e-12:d['log2_ratio']=float(np.log2(d['between']/d['within_max']))
                    if kind=='Intensity':d['signed_log_area_change']=float((BB-AA)[0])
                    else:directions[w][p['pair_id']]=(BB-AA)*np.sqrt(wt)
                row[kind]=d
            details[p['pair_id']]=row
        out[w]={'grid':gg[w],'valid_spectra_by_item':{i:len(p) for i,p in profiles.items()},'contrasts':details}
    return out,directions

def direction_analysis(design,ld,sd,a):
    dd=[p for p in design if p['family']=='D'];out=[]
    for A,B in itertools.combinations(dd,2):
        i,k=A['pair_id'],B['pair_id'];v={s:cosine(ld[s][i],ld[s][k],a.min_coordinate_overlap) for s in SPACES}
        for w in WINDOWS:v[w]=cosine(sd[w][i],sd[w][k],1.) if i in sd[w] and k in sd[w] else np.nan
        out.append({'contrast_pair':[i,k],'label':A['label']+' / '+B['label'],'cosines':v})
    return out

def draw(j,path,dpi):
    design=j['design'];lat=j['latent'];spec=j['spectral'];dirs=j['methylation_direction'];labels=[f"{p['family']} | {p['label']} ({'/'.join(p['anchors'])})" for p in design]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'axes.labelsize':9,'axes.linewidth':.8});fig,ax=plt.subplots(3,2,figsize=(13.2,12.0),layout='constrained');fig.suptitle('4_latent_21b2 | Controlled chemical response consistency\nPredeclared contrasts · within-Item FTIR reference · no property fitting',fontsize=15,fontweight='bold')
    def hm(a,vals,cols,rows,title,cmap,lo,hi,fmt='.2f',weak=None,bar=''):
        vals=np.array([[np.nan if x is None else x for x in r] for r in vals],float);cm=plt.get_cmap(cmap).copy();cm.set_bad('#eeeeee');im=a.imshow(np.ma.masked_invalid(vals),aspect='auto',cmap=cm,vmin=lo,vmax=hi);a.set_xticks(range(len(cols)),cols);a.set_yticks(range(len(rows)),rows,fontsize=8);a.set_title(title,loc='left',fontweight='semibold');fig.colorbar(im,ax=a,shrink=.85,pad=.025,label=bar)
        for i,k in np.ndindex(vals.shape):
            v=vals[i,k];txt=format(v,fmt) if np.isfinite(v) else '—';txt+= '*' if weak is not None and weak[i][k] and np.isfinite(v) else '';a.text(k,i,txt,ha='center',va='center',fontsize=8,color='white' if np.isfinite(v) and abs((v-(lo+hi)/2)/(hi-lo))>.34 else '#222222')
        if len(rows)==len(design):
            for i in range(1,len(design)):
                if design[i]['family']!=design[i-1]['family']:a.axhline(i-.5,color='white',lw=2)
    hm(ax[0,0],[[lat[s]['contrasts'][p['pair_id']]['global_pair_percentile'] for s in SPACES] for p in design],SPACES,labels,'a | Latent response relative to all structure pairs','Blues',0,100,'.0f',bar='Distance percentile (%)')
    def table(kind,key):return [[spec[w]['contrasts'][p['pair_id']][kind][key] for w in WINDOWS] for p in design]
    weak=[[not x for x in row] for row in table('Shape','complete_within_reference')]
    hm(ax[0,1],table('Shape','log2_ratio'),WINDOWS,labels,'b | Shape difference / within-Item variation','RdBu_r',-3,3,weak=weak,bar='log₂(between / max within)')
    hm(ax[1,0],table('Intensity','signed_log_area_change'),WINDOWS,labels,'c | Direction of integrated absorption change','RdBu_r',-2,2,bar='Δ mean log(area), B − A')
    hm(ax[1,1],table('Intensity','log2_ratio'),WINDOWS,labels,'d | Intensity difference / within-Item variation','RdBu_r',-3,3,weak=weak,bar='log₂(between / max within)')
    # Show the full shape difference for n-butyl vs iso/tert, plus within-Item scale in JSON.
    E=ax[2,0];colors=['#4b83b5','#2c897f','#c78059'];xx=0;xt=[];xl=[]
    for wi,w in enumerate(WINDOWS):
        g=np.asarray(spec[w]['grid']);width=g[-1]-g[0];x=xx+(g-g[0])/width
        for ci,p in enumerate([p for p in design if p['family']=='B']):
            d=spec[w]['contrasts'][p['pair_id']]['Shape']['delta']
            if d is not None:E.plot(x,np.asarray(d)*width,color=colors[ci],lw=1.3,label=p['label'] if wi==0 else None)
        xt.append(xx+.5);xl.append(w);xx+=1.16
        if wi<2:E.axvline(xx-.08,color='.8',lw=.7)
    E.axhline(0,color='.5',lw=.7);E.set_xticks(xt,xl);E.set_ylabel('Window width × Δ unit-area shape');E.set_title('e | Butyl isomers: measured shape differences',loc='left',fontweight='semibold');E.legend(frameon=False,fontsize=8);E.set_xlabel('Wavenumber within each window (increasing)')
    hm(ax[2,1],[[r['cosines'][s] for s in (*SPACES,*WINDOWS)] for r in dirs],[*SPACES,*WINDOWS],[r['label'] for r in dirs],'f | Same methylation: directional consistency','RdBu_r',-1,1,bar='Cosine similarity');ax[2,1].tick_params(axis='x',labelrotation=30)
    fig.supxlabel('* incomplete within-Item comparator (some Items lack ≥2 valid spectra); — undefined. Descriptive contrasts, not independent experiments.',fontsize=9)
    fig.savefig(path,dpi=dpi,facecolor='white');plt.close(fig)

def save(j,dst,dpi):
    dst.mkdir(parents=True,exist_ok=True);p=dst/(STEM+'.json');data=json.dumps(clean(j),ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(data)>10_000_000:raise ValueError('JSON exceeds 10 MB')
    p.write_bytes(data);draw(clean(j),dst/(STEM+'.png'),dpi);print(f'PNG + JSON: {dst}',flush=True)

def selftest(a):
    rng=np.random.default_rng(4);gg={w:np.linspace(*map(float,w.split('-')),17) for w in WINDOWS};ids=sorted({i for d in DESIGN for i in d[2:4]},key=int);st=[{'group_id':'G'+i,'items':[i],'canonical_smiles':'synthetic '+i} for i in ids];edges=[{'groups':['G'+d[2],'G'+d[3]],'pair_id':f'E{k}','primary':{},'same_FG_counts':True} for k,d in enumerate(DESIGN)];de=resolve_design({'structures':st,'strict_pairs':edges});X={s:rng.normal(size=(len(ids),8)) for s in SPACES};V={w:{i:[(f'{i}-{k}',np.exp(-((gg[w]-gg[w].mean())/(gg[w][-1]-gg[w][0])*(3+k*.05))**2)*rng.uniform(.5,2)) for k in range(3)] for i in ids} for w in WINDOWS};V[WINDOWS[0]][ids[0]]=V[WINDOWS[0]][ids[0]][:1]
    lat,ld=latent_analysis(X,ids,st,de,a);sp,sd=spectral_analysis(gg,V,de);di=direction_analysis(de,ld,sd,a)
    assert len(de)==13 and len(di)==3 and len(lat['Chain']['contrasts'])==13
    import tempfile
    with tempfile.TemporaryDirectory() as t:save({'design':de,'latent':lat,'spectral':sp,'methylation_direction':di},Path(t),100)
    print('SELF-TEST PASSED (synthetic only)')

def main():
    a=parse();imports();t=time.time();dst=Path(a.out_dir or ROOT/'4_latent_21b2_outputs')
    if a.plot_only is not None:
        j=read(a.plot_only or dst/(STEM+'.json'));assert j['experiment']==STEM;dst.mkdir(parents=True,exist_ok=True);draw(j,dst/(STEM+'.png'),a.dpi);return
    with threadpool_limits(limits=a.threads):
        if a.self_test:return selftest(a)
        j=read(a.cohort_json);assert j['experiment']=='4_latent_21b1_controlled_chemical_pair_audit';design=resolve_design(j)
        h=module(a.reference_21a or ROOT/'4_latent_21a_calculated_ftir_descriptor_learnability.py','stage21b2_21a');h.imports();b=module(a.reference_21b or ROOT/'4_latent_21b_intensity_shape_substitution_audit.py','stage21b2_21b');b.imports()
        gg,V,audit=get_spectra(a,h,b,j,design);print('Verified contrasts:',len(design),'spectra read:',len(audit),flush=True)
        if a.check_inputs:
            dst.mkdir(parents=True,exist_ok=True);(dst/(STEM+'_input_audit.json')).write_text(json.dumps(clean({'design':design,'spectra':audit}),ensure_ascii=False,allow_nan=False),encoding='utf-8');return
        m=module(a.reference_19a or ROOT/'4_latent_19a_property_learnability_audit.py','stage21b2_19a');_,raw,cache=m.load(a,ROOT);source=raw['source'];ids=[h.idstr(x) for x in raw['ids']];expected={str(x['Item']) for x in j['items']}
        if len(ids)!=len(set(ids)) or set(ids)!=expected:raise ValueError('Representation loader Item IDs differ from 21b1 cohort')
        for k in ('Dataset_sha256','graphs_sha256'):
            if source.get(k)!=j['source'][k]:raise ValueError('Representation source hash mismatch '+k)
        ds=Path(a.dataset or Path(source['Bath_root'])/'data'/'bath1709'/'Dataset.csv');canonical=h.canonical(ds,ids);by=dict(zip(ids,canonical))
        for g in j['structures']:
            for i in g['items']:
                if by[str(i)]!=g['canonical_smiles']:raise ValueError('Canonical structure mismatch '+str(i))
        blocks=m.blocks(raw);cols=np.unique(np.r_[m.groups()['N3'],m.groups()['N5']]).astype(int);assert len(cols)==194;X={'RDKit':blocks['RDKit'],'Polymer':blocks['Polymer'],'Chain':blocks['Chain'][:,cols]}
        lat,ld=latent_analysis(X,ids,j['structures'],design,a);sp,sd=spectral_analysis(gg,V,design);di=direction_analysis(design,ld,sd,a)
        report={'experiment':STEM,'revision':'v1.0','parameters':vars(a),'source_hashes':{'21b1_json':h.sha(a.cohort_json),'21a':h.sha(h.__file__),'21b':h.sha(b.__file__),'19a':h.sha(m.__file__)},'representation_source':source,'representation_cache':cache,'design':design,'latent':lat,'spectral':sp,'methylation_direction':di,'spectral_audit':audit,'limitations':['No target labels used in analysis; target CO2 selects legacy cohort only. No training, CV or property fitting.','Global latent scaling is descriptive, one mean vector per canonical structure; distances are RMS standardized differences over jointly observed coordinates, with minimum overlap. Percentiles are relative to all eligible canonical pairs in that space, not significance or cross-space absolute distances.','FTIR uses 21b native ALS, positive area, fixed 5 cm−1 grid (interpolation does not add resolution); per-window valid spectra retained without imputation. Different windows may have different coverage.','Intensity distance = absolute log-area difference; Shape distance = half integrated absolute difference between unit-area profiles. Between = median of Item-pair median cross-spectrum distances. Within = median of per-Item median within-spectrum distances, then maximum across the two sides. Positive ratio means larger than this descriptive comparator, not a statistical test. Ratios with zero denominators or missing within reference undefined. Asterisk denotes incomplete within reference.','Canonical duplicate Items have equal weight in direction estimates and reference vectors; within-spectrum comparisons are restricted to same Item. Spectra may be from different experimental conditions, not true replicates. No pseudoreplicate p-values.','D contrasts oriented H to CH3; cosine measures alignment of signed differences, not causality; three contrasts only. Shared structures and families make pair results dependent. No mechanistic assignment or proof of extra Chain information.','Selected series are predefined from 21b1 chemical rules; not an exhaustive search. Side-chain and backbone variations may alter several physical properties simultaneously.'], 'elapsed_seconds':time.time()-t}
        save(report,dst,a.dpi)
if __name__=='__main__':main()
