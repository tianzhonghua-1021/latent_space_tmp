#!/usr/bin/env python
"""11a | Polymer physical information audit (no model fitting).
Reuses exact 10f cohort and 2c conservative union groups; does not need encoder
weights or raw spectra. Audits Bath Dataset.csv and original FTIR metadata.
Important: disagreements are reported, never silently repaired or filled.
One PNG + one JSON (<10 MB). See --help for source-path overrides.
"""
from __future__ import annotations
import argparse, hashlib, json, math, re, unicodedata, warnings
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_11a_polymer_physical_information_audit'
REF10='4_latent_10f_carbonyl_spectral_fine_structure_audit.json'
REF2='4_latent_2c_co2_corrected_structure_ablation.json'
AUDIT='4_latent_2b_1_co2_extended_annotation_recovery.json'
LIMIT=10_000_000
# Explicit header aliases only, never infer units from magnitudes or infer physical
# state from the repeat-unit representation. Unrecognized columns are inventoried.
FIELDS={
 'Tg_K':('K',['Tg (K)','Tg(K)','Tg_K']),
 'Tm_K':('K',['Tm (K)','Tm(K)','Tm_K']),
 'Td_K':('K',['Thermal Decompostion\nTemperature (K)','Thermal Decomposition Temperature (K)','Td (K)','Td_K']),
 'tensile_MPa':('MPa',['Tensile Strength (MPa)','Tensile_MPa']),
 'young_MPa':('MPa',["Young's Modulus (MPa)",'Young Modulus (MPa)','Young_MPa']),
 'density_g_cm3':('g/cm3',['Density (g/cm3)','Density (g/cm^3)','Density (g/cm³)','density_g_cm3']),
 'FFV_fraction':('fraction',['FFV (fraction)','Free Volume Fraction (fraction)','FFV_fraction']),
 'FFV_pct':('%',['FFV (%)','Free Volume Fraction (%)']),
 'Mn_g_mol':('g/mol',['Mn (g/mol)','Mn_g_mol']),
 'Mw_g_mol':('g/mol',['Mw (g/mol)','Mw_g_mol']),
 'DP':('dimensionless',['Degree of Polymerization','DP','DPn']),
 'crystallinity_pct':('%',['Crystallinity (%)','Degree of Crystallinity (%)','crystallinity_pct']),
}
MISSING={'','nan','none','na','n/a','null','-','--','not available','unknown','nd'}
GAS=['CO2','H2','He (Barrer)','O2','N2','CH4']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [plain(v) for v in x]
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
    if isinstance(x,(np.bool_,)):return bool(x)
    if x is pd.NA or pd.isna(x):return None
    if isinstance(x,(str,int,bool)) or x is None:return x
    return str(x)
def norm(v):
    if pd.isna(v):return ''
    return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',str(v)).strip()).casefold()
def namekey(v):return re.sub(r'[^\w]','',norm(v))
def textval(v):
    if norm(v) in MISSING:return None
    return re.sub(r'\s+',' ',str(v).strip())
def num(v,key):
    if norm(v) in MISSING:return None,'missing'
    try:x=float(v)
    except (TypeError,ValueError):return None,'non_numeric'
    if not np.isfinite(x):return None,'nonfinite'
    if key in ('FFV_fraction','FFV_pct','crystallinity_pct'):
        hi=1 if key=='FFV_fraction' else 100
        if not 0<=x<=hi:return None,'out_of_range'
    elif x<=0:return None,'zero_or_negative'
    return x,'valid'
def find_field(df,aliases):
    m=[c for c in df if norm(c) in {norm(a) for a in aliases}]
    if len(m)>1:raise ValueError(f'Ambiguous columns {m}; choose explicit source column before audit')
    return m[0] if m else None

def index(df,col):
    v=pd.to_numeric(df[col],errors='coerce')
    if v.isna().any() or (v%1!=0).any() or v.duplicated().any():raise ValueError(f'{col}: missing/noninteger/duplicate IDs')
    df=df.copy();df[col]=v.astype(int);return df.set_index(col,drop=False)
def locate(root,explicit,candidates,required=True):
    if explicit:
        p=Path(explicit).expanduser().resolve()
        if not p.is_file():raise FileNotFoundError(p)
        return p
    for c in candidates:
        p=root/c
        if p.is_file():return p
    if required:raise FileNotFoundError(f'No file found: {candidates}; see --help')
    return None

def morph(v):
    z=norm(v).replace('–','-').replace(' ','')
    if z=='amorphous':return 'Amorphous'
    if z in ('semi-crystalline','semicrystalline'):return 'Semi-crystalline'
    return None

def close(a,b,tol):return a is not None and b is not None and abs(a-b)<=tol

def describe(x):
    z=np.asarray([v for v in x if v is not None],float)
    return {'n':len(z),'min':np.min(z) if len(z) else None,'median':np.median(z) if len(z) else None,'max':np.max(z) if len(z) else None,'IQR':np.percentile(z,75)-np.percentile(z,25) if len(z) else None}
def read_graph(p):
    d=pd.read_csv(p,header=None,names=['spectrum','item']);s=pd.to_numeric(d.spectrum,errors='raise');i=pd.to_numeric(d.item,errors='raise');
    if (s%1!=0).any() or (i%1!=0).any() or s.duplicated().any():raise ValueError(f'Invalid graph IDs: {p}')
    return dict(zip(s.astype(int),i.astype(int)))
def correlation(x,y,fam,bootstrap,seed,minfam):
    x=np.array([np.nan if v is None else v for v in x],float);y=np.asarray(y,float); fam=np.asarray(fam,object)
    ok=np.isfinite(x)&np.isfinite(y); xx=x[ok]; yy=y[ok]; ff=fam[ok]
    def rho(a,b):
        if len(a)<5 or np.ptp(a)==0 or np.ptp(b)==0:return np.nan
        u=rankdata(a);v=rankdata(b);u-=u.mean();v-=v.mean();return float(u@v/np.sqrt((u@u)*(v@v)))
    r=rho(xx,yy);rng=np.random.default_rng(seed);vals=[]
    if np.isfinite(r):
        for _ in range(bootstrap):
            ii=rng.integers(len(xx),size=len(xx));v=rho(xx[ii],yy[ii]);
            if np.isfinite(v):vals.append(v)
    per={};rx=[];ry=[]
    for f,n in Counter(ff).items():
        if f is None or norm(f) in ('other','mixed','unknown','') or n<minfam:continue
        m=ff==f;v=rho(xx[m],yy[m]);per[f]={'n':n,'rho':v}
        if np.isfinite(v):
            a=rankdata(xx[m]);b=rankdata(yy[m]);rx.extend((a-a.mean())/a.std());ry.extend((b-b.mean())/b.std())
    return {'n':len(xx),'rho':r,'bootstrap95':np.quantile(vals,[.025,.975]).tolist() if vals else [None,None], 'bootstrap_valid':len(vals), 'within_family_rank_r':float(np.corrcoef(rx,ry)[0,1]) if len(rx)>=5 else None,'within_family_n':len(rx),'families':per}

def aggregate(vals):
    v=[float(x) for x in vals if x is not None];return {'available_members':len(v),'total_members':len(vals),'mean_all_members':float(np.mean(v)) if len(v)==len(vals) and v else None,'mean_available_descriptive':float(np.mean(v)) if v else None,'range':max(v)-min(v) if v else None}

def audit(b,x,m,ref,groupmap,gb,gp,a):
    fields={k:{'unit':unit,'bath_column':find_field(b,aliases),'prior_column':find_field(x,aliases) if x is not None else None} for k,(unit,aliases) in FIELDS.items()}
    ids=[int(i) for i in ref['coverage']['common_item_ids']];groups=[int(g) for g in ref['group_ids']];ys=np.asarray(ref['CO2_log10_reference'],float)
    if len(set(ids))!=len(ids) or len(set(groups))!=len(groups) or len(ys)!=len(groups) or not np.isfinite(ys).all():raise ValueError('Invalid 10f cohort')
    if not set(ids)<=set(b.index) or not set(ids)<=set(groupmap):raise ValueError('Missing cohort item or group mapping')
    if set(groupmap[i] for i in ids)!=set(groups):raise ValueError('Union groups do not match 10f')
    idset=set(ids);records={}; shifts={k:[] for k in ('Tg_K','Tm_K')}; mismatched_graph=Counter(); total_graph=Counter()
    if gb is not None and gp is not None:
        for s,i in gb.items():
            total_graph[i]+=1
            if gp.get(s)!=i:mismatched_graph[i]+=1
    for i,row in b.iterrows():
        i=int(i);p=x.loc[i] if x is not None and i in x.index else None;mm=m.loc[i] if m is not None and i in m.index else None
        name_match=bool(p is not None and namekey(row.get('Polymer')) and namekey(row.get('Polymer'))==namekey(p.get('Material')))
        rec={'item':i,'group':groupmap.get(i) if i in idset else None,'in_cohort':i in idset,'bath_name':textval(row.get('Polymer')),'prior_name':textval(p.get('Material')) if p is not None else None,'id_name_match':name_match,'family':textval(row.get('Chemical Family')),'morphology':morph(row.get('Category')),'morphology_raw':textval(row.get('Category')),'spectrum_count':sum(v==i for v in gb.values()) if gb else None,'cross_source_graph_disagreements':mismatched_graph[i] if gb is not None and gp is not None else None,'fields':{}}
        for k,f in fields.items():
            bv,bs=num(row[f['bath_column']],k) if f['bath_column'] else (None,'absent_column');pv,ps=num(p[f['prior_column']],k) if p is not None and f['prior_column'] else (None,'absent_source_or_column');mv,ms=num(mm[k],k) if mm is not None and k in ('Tg_K','Tm_K') else (None,'absent_source_or_column')
            tol=a.temp_tolerance if k in ('Tg_K','Tm_K') else 0.0
            agreement=close(bv,pv,tol); meta_ok=close(pv,mv,0.) if k in ('Tg_K','Tm_K') else None
            # Conservative tier. Agreement across related files is not independent ground truth.
            verified=bv if agreement and name_match and (meta_ok if k in ('Tg_K','Tm_K') and m is not None else True) else None
            rec['fields'][k]={'bath':bv,'bath_status':bs,'prior':pv,'prior_status':ps,'meta':mv,'meta_status':ms,'bath_prior_delta':bv-pv if bv is not None and pv is not None else None,'within_tolerance':agreement if bv is not None and pv is not None else None,'prior_meta_exact':meta_ok if pv is not None and mv is not None else None,'agreement_candidate':verified}
        rec['gas_comparison']={}
        for g in GAS:
            bg,_=num(row.get(g),g);pg,_=num(p.get('He' if g=='He (Barrer)' else g),g) if p is not None else (None,'missing');rec['gas_comparison'][g]={'bath':bg,'prior':pg,'equal':bool(np.isclose(bg,pg,rtol=1e-6,atol=1e-12)) if bg is not None and pg is not None else None}
        records[i]=rec
    rr=[records[i] for i in ids];calc=[];gr=[]
    for g in groups:
        members=[r for r in rr if r['group']==g];vv=[r['gas_comparison']['CO2']['bath'] for r in members];
        if any(v is None for v in vv):raise ValueError('Nonpositive or missing CO2 in reference cohort')
        calc.append(float(np.log10(vv).mean())); fam={r['family'] for r in members};cat={r['morphology'] for r in members};
        q={'group':g,'items':[r['item'] for r in members],'n_items':len(members),'family':next(iter(fam)) if len(fam)==1 else 'Mixed','morphology':next(iter(cat)) if len(cat)==1 else None,'fields':{}}
        for k in fields:
            q['fields'][k]={}
            for s in ('bath','prior','meta','agreement_candidate'):
                v=[r['fields'][k][s] if s in ('bath','meta') or r['id_name_match'] else None for r in members];q['fields'][k][s]=aggregate(v)
            z=q['fields'][k]['agreement_candidate'];z['conservative_value']=z['mean_all_members'] if z['range'] is not None and z['range']<=(a.temp_tolerance if k in ('Tg_K','Tm_K') else 0.) else None
        gr.append(q)
    if not np.allclose(calc,ys,atol=1e-10,rtol=0):raise ValueError('Group-mean log10 CO2 differs from 10f. Stop: identity/label mismatch.')
    for r,y in zip(gr,ys):r['CO2_log10_reference']=y
    coverage={};assoc={};family=[g['family'] for g in gr];
    for k in fields:
        v={s:[g['fields'][k][s]['mean_all_members'] for g in gr] for s in ('bath','prior','meta')};v['agreement']=[g['fields'][k]['agreement_candidate']['conservative_value'] for g in gr]
        coverage[k]={'items':{s:sum(r['fields'][k][s] is not None and (s!='prior' or r['id_name_match']) for r in rr) for s in ('bath','prior','meta','agreement_candidate')},'groups':{s:describe(z) for s,z in v.items()},'source_status':{s:dict(Counter(r['fields'][k][s+'_status'] for r in rr)) for s in ('bath','prior','meta')}, 'group_partial_coverage':{s:sum(0<g['fields'][k][s]['available_members']<g['n_items'] for g in gr) for s in ('bath','prior','meta')},'agreement_groups_excluded_spread':sum(g['fields'][k]['agreement_candidate']['mean_all_members'] is not None and g['fields'][k]['agreement_candidate']['conservative_value'] is None for g in gr)}
        assoc[k]={s:correlation(z,ys,family,a.bootstrap,a.seeds[0],a.min_family) if sum(t is not None for t in z)>=5 else {'n':sum(t is not None for t in z),'rho':None,'bootstrap95':[None,None],'within_family_rank_r':None,'within_family_n':0,'families':{}} for s,z in v.items() if s!='meta'}
    def compare(recs,k):
        both=[r for r in recs if r['fields'][k]['bath_prior_delta'] is not None];d=[r['fields'][k]['bath_prior_delta'] for r in both];return {'both':len(both),'exact':sum(v==0 for v in d),'within_tolerance':sum(abs(v)<=a.temp_tolerance for v in d),'only_bath':sum(r['fields'][k]['bath'] is not None and r['fields'][k]['prior'] is None for r in recs),'only_prior':sum(r['fields'][k]['bath'] is None and r['fields'][k]['prior'] is not None for r in recs),'neither':sum(r['fields'][k]['bath'] is None and r['fields'][k]['prior'] is None for r in recs),'median_abs_difference':float(np.median(np.abs(d))) if d else None,'id_and_name_joint':sum(r['id_name_match'] for r in both),'id_and_name_within_tolerance':sum(r['id_name_match'] and abs(r['fields'][k]['bath_prior_delta'])<=a.temp_tolerance for r in both),'prior_meta_joint':sum(r['fields'][k]['prior_meta_exact'] is not None for r in recs),'prior_meta_exact':sum(r['fields'][k]['prior_meta_exact'] is True for r in recs),'disagreement_items':[r['item'] for r in both if abs(r['fields'][k]['bath_prior_delta'])>a.temp_tolerance]}
    compare_temp={k:{'all_bath_items':compare(list(records.values()),k),'cohort_items':compare(rr,k)} for k in ('Tg_K','Tm_K')}
    # Diagnostic only: compare Bath value with prior table item +/- k; no automatic shift or relabel.
    if x is not None:
        for k in shifts:
            col=fields[k]['prior_column'];
            if col:
                for delta in range(-12,13):
                    pairs=[]
                    for r in records.values():
                        i=r['item'];bv=r['fields'][k]['bath'];pv,_=num(x.loc[i+delta,col],k) if i+delta in x.index else (None,'missing')
                        if bv is not None and pv is not None:pairs.append((bv,pv))
                    shifts[k].append({'offset_prior_item_minus_bath_item':delta,'n':len(pairs),'exact_fraction':sum(v==w for v,w in pairs)/len(pairs) if pairs else None})
    gas_ag={g:{'joint':sum(r['gas_comparison'][g]['equal'] is not None for r in rr),'equal':sum(r['gas_comparison'][g]['equal'] is True for r in rr)} for g in GAS}
    morphstats={c:describe([y for g,y in zip(gr,ys) if g['morphology']==c]) for c in ('Amorphous','Semi-crystalline',None)}
    tm_by_morph={str(c):{s:sum(g['fields']['Tm_K'][s]['mean_all_members'] is not None for g in gr if g['morphology']==c) for s in ('bath','prior')} for c in ('Amorphous','Semi-crystalline',None)}
    return {'fields':fields,'coverage':coverage,'temperature_agreement':compare_temp,'offset_diagnostic':shifts,'gas_agreement':gas_ag,'morphology_stats':morphstats,'Tm_by_morphology':tm_by_morph,'group_family_counts':dict(Counter(family)),'association':assoc,'item_records':rr,'group_records':gr,'all_source_conflicts':[{'item':i,'name':r['bath_name'],'prior_name':r['prior_name'],'name_match':r['id_name_match'],'Tg_bath':r['fields']['Tg_K']['bath'],'Tg_prior':r['fields']['Tg_K']['prior'],'Tm_bath':r['fields']['Tm_K']['bath'],'Tm_prior':r['fields']['Tm_K']['prior']} for i,r in records.items()], 'graph_comparison':{'bath_spectra':len(gb) if gb is not None else None,'prior_spectra':len(gp) if gp is not None else None,'joint_spectrum_ids':len(set(gb)&set(gp)) if gb is not None and gp is not None else None,'same_item':sum(gp.get(s)==i for s,i in gb.items()) if gb is not None and gp is not None else None,'cohort_item_name_matches':sum(r['id_name_match'] for r in rr),'cohort_item_count':len(rr)},'checks':{'group_ids_match':True,'item_ids_match':True,'CO2_group_log_mean_matches_10f':True,'no_label_repair':True},'group_ids':groups,'CO2_log10_reference':ys}

def plot(r,path,dpi):
    fig,axs=plt.subplots(3,4,figsize=(20,13),constrained_layout=True); ax=axs.ravel();
    titles=['Cohort and identity','Physical label coverage | groups','Tg / Tm | source agreement','Temperature differences by Item','Offset diagnostic | not correction','CO2 / gases | source comparison','Morphology and Tm availability','Tg vs log10 CO2','Physical label association | pooled','Within-family rank association','Candidate labels for 11b','Protocol and limitations']
    for i,(q,t) in enumerate(zip(ax,titles)):q.set_title(chr(97+i)+'  '+t,loc='left',fontsize=11,fontweight='bold')
    colors=['#406D9B','#228577','#BE8844'];cov=r['coverage'];gr=r['group_records'];rr=r['item_records'];N=len(gr);g=r['graph_comparison'];ys=np.asarray(r['CO2_log10_reference']);keys=list(FIELDS);names=['Tg','Tm','Td','Tensile','Young','Density','FFV frac','FFV %','Mn','Mw','DP','Cryst. %'];
    ax[0].bar(['Bath\nitems','Cohort\nitems','Groups','ID+name\nmatched'],[r['source']['bath_rows'],len(rr),N,g['cohort_item_name_matches']],color=[colors[0],colors[0],colors[1],colors[2]]);ax[0].set_ylabel('Count')
    p=np.arange(len(keys));
    for i,s in enumerate(['bath','prior','agreement']):ax[1].barh(p+(i-1)*.23,[cov[k]['groups'][s]['n'] for k in keys],height=.22,label=s,color=colors[i]);
    ax[1].set_yticks(p,names);ax[1].invert_yaxis();ax[1].set_xlim(0,max(1,N)*1.05);ax[1].legend(fontsize=8);ax[1].set_xlabel('All-member valid groups')
    for k,lab,c in [('Tg_K','Tg',colors[0]),('Tm_K','Tm',colors[1])]:
        v=[(z['fields'][k]['bath'],z['fields'][k]['prior']) for z in rr if z['fields'][k]['bath_prior_delta'] is not None];
        if v:
            v=np.asarray(v);ax[2].scatter(v[:,0],v[:,1],s=14,alpha=.65,label=lab,color=c)
    lim=ax[2].get_xlim();lo=min(lim[0],ax[2].get_ylim()[0]);hi=max(lim[1],ax[2].get_ylim()[1]);ax[2].plot([lo,hi],[lo,hi],'k--',lw=.8);ax[2].set_xlabel('Bath (K)');ax[2].set_ylabel('Prior Excel (K)');ax[2].legend(fontsize=8)
    for k,lab,c in [('Tg_K','Tg',colors[0]),('Tm_K','Tm',colors[1])]:
        v=[(z['item'],z['fields'][k]['bath_prior_delta']) for z in rr if z['fields'][k]['bath_prior_delta'] is not None];
        if v:
            v=np.asarray(v);ax[3].scatter(v[:,0],v[:,1],s=15,alpha=.7,label=lab,color=c)
    ax[3].axhline(0,color='gray',lw=.8);ax[3].axhspan(-r['config']['temp_tolerance'],r['config']['temp_tolerance'],color='gray',alpha=.12);ax[3].set_xlabel('Bath Item ID');ax[3].set_ylabel('Bath − prior (K)');ax[3].legend(fontsize=8)
    for k,lab,c in [('Tg_K','Tg',colors[0]),('Tm_K','Tm',colors[1])]:
        v=r['offset_diagnostic'][k];ax[4].plot([z['offset_prior_item_minus_bath_item'] for z in v],[np.nan if z['exact_fraction'] is None else z['exact_fraction'] for z in v],'.-',label=lab,color=c)
    ax[4].axvline(0,color='gray',lw=.8);ax[4].set_ylim(0,1);ax[4].set_xlabel('Prior Item − Bath Item');ax[4].set_ylabel('Exact agreement fraction');ax[4].legend(fontsize=8)
    gas=r['gas_agreement'];p=np.arange(len(GAS));ax[5].bar(p,[gas[k]['joint'] for k in GAS],color='#D7DCE2',label='Both valid');ax[5].bar(p,[gas[k]['equal'] for k in GAS],color=colors[1],label='Equal');ax[5].set_xticks(p,['CO2','H2','He','O2','N2','CH4']);ax[5].set_ylabel('Cohort items');ax[5].legend(fontsize=8)
    cats=['Amorphous','Semi-crystalline','None'];p=np.arange(3);ax[6].bar(p-.24,[r['morphology_stats'][c]['n'] for c in cats],.23,label='Groups',color='#C7CED6');
    for i,s in enumerate(['bath','prior']):ax[6].bar(p+i*.24,[r['Tm_by_morphology'][c][s] for c in cats],.23,label='Tm '+s,color=colors[i]);
    ax[6].set_xticks(p,['Amorphous','Semi-cryst.','Unknown']);ax[6].legend(fontsize=8);ax[6].set_ylabel('Groups')
    for i,s in enumerate(['bath','prior','agreement']):
        v=[z['fields']['Tg_K']['agreement_candidate']['conservative_value'] if s=='agreement' else z['fields']['Tg_K'][s]['mean_all_members'] for z in gr];v=np.asarray([np.nan if t is None else t for t in v]);ok=np.isfinite(v);ax[7].scatter(v[ok],ys[ok],s=16,alpha=.55,label=s,color=colors[i],marker=['o','x','^'][i]);
    ax[7].set_xlabel('Tg (K)');ax[7].set_ylabel('log10 CO2 (Barrer)');ax[7].legend(fontsize=8)
    for j,metric in [(8,'rho'),(9,'within_family_rank_r')]:
        use=[k for k in keys if any(r['association'][k][s][metric] is not None and np.isfinite(r['association'][k][s][metric]) for s in ['bath','prior','agreement'])];p=np.arange(len(use));
        for i,s in enumerate(['bath','prior','agreement']):
            for x,k in zip(p,use):
                z=r['association'][k][s];v=z[metric];
                if v is None or not np.isfinite(v):continue
                yy=x+(i-1)*.22;ax[j].scatter(v,yy,s=22,color=colors[i],label=s if x==p[0] else None)
                if j==8 and z['bootstrap95'][0] is not None:ax[j].hlines(yy,*z['bootstrap95'],color=colors[i],lw=1)
        ax[j].set_yticks(p,[names[keys.index(k)] for k in use]);ax[j].invert_yaxis();ax[j].axvline(0,color='gray',lw=.8);ax[j].set_xlim(-1,1);ax[j].set_xlabel('Spearman rho' if j==8 else 'Within-family standardized rank r');
        from matplotlib.lines import Line2D
        ax[j].legend(handles=[Line2D([0],[0],marker='o',color=c,lw=0,label=s) for c,s in zip(colors,['bath','prior','agreement'])],fontsize=8)
    ax[10].axis('off');lines=['Label       Bath / prior / agreement groups']+[f"{n:11s} {cov[k]['groups']['bath']['n']:3d} / {cov[k]['groups']['prior']['n']:3d} / {cov[k]['groups']['agreement']['n']:3d}" for k,n in zip(keys,names)];lines+=['','Morphology: Bath category only.', 'Prior-only Td / mechanics: provisional.', 'No independent sample-state evidence.'];ax[10].text(0,.96,'\n'.join(lines),va='top',family='monospace',fontsize=9,linespacing=1.45,transform=ax[10].transAxes)
    ax[11].axis('off');t=r['temperature_agreement'];lines=[f"10f: {N} groups / {len(rr)} items, target verified",f"Tg exact: {t['Tg_K']['cohort_items']['exact']}/{t['Tg_K']['cohort_items']['both']} paired items",f"Tg ±{r['config']['temp_tolerance']:g} K: {t['Tg_K']['cohort_items']['within_tolerance']} items",f"Tm exact: {t['Tm_K']['cohort_items']['exact']}/{t['Tm_K']['cohort_items']['both']} paired items",f"Graph assignment agreement: {g['same_item']}/{g['joint_spectrum_ids']}",'2c union groups; no identity regrouping.','No label shifting, filling or model fitting.','Prior by ID + normalized name; source-related.','Tg/Tm agreement is not independent validation.','Other/mixed families excluded in within-family r.','Bootstrap exploratory; no multiplicity adjustment.','No same-specimen physical/spectral verification.'];ax[11].text(0,.96,'\n'.join(lines),fontsize=9,va='top',linespacing=1.55,transform=ax[11].transAxes)
    fig.suptitle('4_latent_11a | Polymer physical information audit',fontsize=18,fontweight='bold');fig.savefig(path,dpi=dpi,bbox_inches='tight');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','input-dir','output-dir','reference-10f','reference-2c','audit-json','bath-csv','bath-graphs','prior-xlsx','prior-meta','prior-graphs'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--seeds',type=int,nargs='+',default=[40,42,123,2025,2026]);p.add_argument('--device',choices=['cpu','auto','cuda'],default='cpu',help='Compatibility only: no accelerator or model needed');p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--temp-tolerance',type=float,default=10.);p.add_argument('--min-family',type=int,default=5);p.add_argument('--dpi',type=int,default=200);a=p.parse_args()
    if a.bootstrap<1 or a.temp_tolerance<0 or a.min_family<5 or a.dpi<50: p.error('Invalid audit settings')
    root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent
    src=Path(a.input_dir).resolve() if a.input_dir else next((q for q in [root/'2_spec_stage1_reproduction',root/'2_spec_stage0_preparation',root] if (q/'data/bath1709/Dataset.csv').is_file()),root)
    refp=locate(root,a.reference_10f,['4_latent_10f_outputs/'+REF10,REF10]);gmp=locate(root,a.reference_2c,['4_latent_2c_outputs/'+REF2,REF2]);ap=locate(root,a.audit_json,['4_latent_2b_1_outputs/'+AUDIT,AUDIT],False)
    bp=locate(src,a.bath_csv,['data/bath1709/Dataset.csv','Dataset.csv']);bgp=locate(src,a.bath_graphs,['data/bath1709/graphs.csv'],False)
    xp=locate(src,a.prior_xlsx,['sources/ftir_prior/Polymer_Dataset.xlsx','Polymer_Dataset.xlsx'],False);mp=locate(src,a.prior_meta,['sources/ftir_prior/meta.csv'],False);pgp=locate(src,a.prior_graphs,['sources/ftir_prior/graphs.csv'],False)
    ref=readj(refp);gm=readj(gmp);expect=ref.get('source',{}).get('label_source',{}).get('sha256');audit_hash=ref.get('source',{}).get('audit_sha256');
    if not expect or sha(bp)!=expect:raise ValueError('Bath Dataset.csv SHA256 differs from 10f; use exact original file')
    if not audit_hash or gm.get('audit_sha256')!=audit_hash:raise ValueError('2c grouping audit hash differs from 10f')
    if ap is not None:
        if sha(ap)!=audit_hash:raise ValueError('2b_1 structure audit hash differs from 10f')
        aj=readj(ap)
        if bgp is not None and aj.get('graphs_csv_sha256')!=sha(bgp):raise ValueError('Bath graphs.csv hash mismatch')
    b=index(pd.read_csv(bp),'Item');x=None;m=None;sheet_inventory={}
    if xp is not None:
        with pd.ExcelFile(xp) as xf:
            for s in xf.sheet_names:sheet_inventory[s]=[str(c) for c in pd.read_excel(xf,sheet_name=s,nrows=0).columns]
            if 'Sheet1' not in xf.sheet_names:raise ValueError('Expected Sheet1 in original Polymer_Dataset.xlsx')
            x=index(pd.read_excel(xf,sheet_name='Sheet1'),'Material Label')
    else:warnings.warn('Prior Excel unavailable: source comparison unavailable; no fallback labels invented')
    if mp is not None:m=index(pd.read_csv(mp,header=None,names=['Item','Tg_K','Tm_K']),'Item')
    else:warnings.warn('Prior meta.csv unavailable; thermal agreement not checked against meta.csv')
    gb=read_graph(bgp) if bgp else None;gp=read_graph(pgp) if pgp else None
    print(f'[11a] Bath rows={len(b)}; 10f items={len(ref["coverage"]["common_item_ids"])}; groups={len(ref["group_ids"])}; no model training',flush=True)
    r=audit(b,x,m,ref,{int(k):int(v) for k,v in gm['union_groups'].items()},gb,gp,a)
    paths={'reference_10f':refp,'reference_2c':gmp,'structure_audit':ap,'bath':bp,'bath_graphs':bgp,'prior_excel':xp,'prior_meta':mp,'prior_graphs':pgp}
    r.update(stage=STAGE,revision='v1.0',config=vars(a),source={'paths':{k:str(v) if v else None for k,v in paths.items()},'sha256':{k:sha(v) if v else None for k,v in paths.items()},'bath_rows':len(b),'prior_rows':len(x) if x is not None else None,'bath_columns':list(b.columns),'prior_sheets_columns':sheet_inventory,'prior_alternative_fields_not_used':['Tg(K).1','Tg +-','Tm +-','Td +-','TS +-','YM +-'],'provenance':'Bath gas permeability dataset and earlier FTIR thermal-property dataset are related sources, not independent validation. Exact archive files; no same specimen identification.'},reference_10f={'status':'matched cohort and source','partition_hashes_reference_only':ref.get('partition_hashes'),'seeds_reference':ref.get('config',{}).get('seeds'),'folds_reference':ref.get('config',{}).get('folds')},protocol={'cohort':'Exact 10f common Item IDs; archived 2c union groups with matching structure audit hash; equal Item weighting of log10 CO2 checked against 10f. No CV/model fitting in audit. Partition hashes carried for provenance only, not regenerated.','labels':'Explicit unit-bearing headers only; positive finite values except percentage/fraction can be zero. Missing/invalid values not imputed. Prior group label accepted only on ID + normalized exact polymer name. No fuzzy matches, label shifting or correction. Thermal agreement is both values within tolerance, with exact prior-meta agreement when available; group candidate additionally needs all members and within-group range <= tolerance. All variants remain separate. For other continuous fields comparison requires exact equality, typically absent. Bath and prior-only values provisional, not verified sample truth.','morphology':'Bath Category normalized; group label only when all members agree. Not quantitative crystallinity. Other or Mixed family excluded from within-family correlations. No assumed Tm for amorphous.','grouping':'Some union groups contain chemically distinct items grouped conservatively by previous collision audit. Group spread is flagged, not interpreted as measurement variation. All-member means descriptive; strict agreement candidate excludes excessive within-group range.','correlation':'Spearman on available group means; fixed group bootstrap percentile CI, descriptive and unadjusted. Within-family coefficient is pooled correlation of separately standardized within-family ranks for families with >= min-family and variable endpoints; not causal or predictive. Different source supports differ.','offset':'Diagnostic comparisons across candidate item offsets; not identity matching or relabeling. Gas comparison also not a replacement for historical CO2.','limitations':'No directly verified sample-level physics; no independent measurements; no FTIR/structure models trained. Missing density, FFV, MW, DP or crystallinity are explicitly unavailable unless recognized headers exist; no proxies claimed. No source repair from correlations. A reconciled label table is needed before 11b.'})
    r['checks'].update({'bath_hash_matches_10f':True,'2c_audit_hash_matches_10f':True,'structure_audit_verified':ap is not None,'bath_graph_verified':ap is not None and bgp is not None,'prior_excel_available':xp is not None,'prior_meta_available':mp is not None})
    out=Path(a.output_dir).resolve() if a.output_dir else root/'4_latent_11a_outputs';out.mkdir(parents=True,exist_ok=True);jpath=out/(STAGE+'.json');png=out/(STAGE+'.png');q=plain(r);payload=json.dumps(q,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8');
    if len(payload)>=LIMIT:raise ValueError(f'JSON exceeds 10 MB: {len(payload)} bytes; no oversized output written')
    tmp=jpath.with_suffix('.json.tmp');tmp.write_bytes(payload);tmp.replace(jpath);plot(q,png,a.dpi)
    t=q['temperature_agreement']['Tg_K']['cohort_items'];print(f"[11a] Tg exact={t['exact']}/{t['both']}, within {a.temp_tolerance:g} K={t['within_tolerance']}; agreement groups={q['coverage']['Tg_K']['groups']['agreement']['n']}",flush=True);print(f'[11a] Wrote {jpath.name} ({len(payload)/1e6:.3f} MB) and {png.name}',flush=True)
if __name__=='__main__':main()
