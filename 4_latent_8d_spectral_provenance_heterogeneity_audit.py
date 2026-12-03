#!/usr/bin/env python
"""8d: spectral provenance, within-item heterogeneity and grouped utility.
Run in polybench2026 beside 4_latent_7a/4b/5a. One PNG + JSON.
No network scraping, no guessed source IDs, no same-film causal inference.
Optional metadata CSV is keyed by the LOCAL integer spectrum_id; see --help.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys, warnings
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_8d_spectral_provenance_heterogeneity_audit'
EPS=1e-10
BANDS={'All':(600,3600),'Fingerprint':(900,1300),'Carbonyl':(1600,1800),'CH2':(2800,3000),'OH/NH':(3100,3600)}
FIELDS=('technique','supplier','batch','sample_form','instrument','tacticity','processing','source','mw','mn')
CAT=FIELDS[:-2]
ALPHAS=(1.,10.,100.,1000.)
COLORS=['#406D9B','#228577','#BE8844','#8D73AD','#A9A9A9']

def load(path,name):
    if not path.is_file():raise FileNotFoundError(path)
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compact(v):
    if isinstance(v,dict):return {str(k):compact(x) for k,x in v.items()}
    if isinstance(v,(tuple,list,np.ndarray)):return [compact(x) for x in v]
    if isinstance(v,np.generic):return compact(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v

def avg(x,axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanmean(x,axis=axis)

def med(x,axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanmedian(x,axis=axis)

def interval(x,draws):
    x=np.asarray(x,float);good=np.isfinite(x)
    if not good.any():return {'mean':np.nan,'lo95':np.nan,'hi95':np.nan,'groups':0}
    counts=draws@good.astype(float);b=np.divide(draws@np.where(good,x,0.),counts,out=np.full(len(draws),np.nan),where=counts>0)
    lo,hi=np.nanquantile(b,[.025,.975]);return {'mean':avg(x),'lo95':lo,'hi95':hi,'groups':int(good.sum())}

def meta_read(path,sids):
    """No numeric ID -> SpectraBase link inference. Explicit curated crosswalk only.
    CSV: spectrum_id,spectrabase_id,source_url,technique,supplier,batch,sample_form,
    instrument,tacticity,processing,source,mw,mn. Optional columns. mw/mn in g/mol.
    Entries must refer to actual spectrum records, not a generic polymer page.
    """
    base=pd.DataFrame({'spectrum_id':sids});info={'status':'no metadata CSV','file':None}
    if path and Path(path).is_file():
        p=Path(path);m=pd.read_csv(p,dtype=str,keep_default_na=False)
        if 'spectrum_id' not in m:raise ValueError('metadata CSV requires spectrum_id (local integer)')
        m['spectrum_id']=pd.to_numeric(m.spectrum_id,errors='raise').astype(int)
        if m.spectrum_id.duplicated().any():raise ValueError('Duplicate metadata spectrum_id')
        info={'status':'user-supplied metadata, source not independently verified','file':str(p),'sha256':sha(p),'unused_ids':sorted(set(m.spectrum_id)-set(sids))}
        base=base.merge(m[['spectrum_id']+[c for c in ('spectrabase_id','source_url',*FIELDS) if c in m]],on='spectrum_id',how='left',validate='one_to_one')
    elif path:raise FileNotFoundError(path)
    for c in ('spectrabase_id','source_url',*FIELDS):
        if c not in base:base[c]=''
        base[c]=base[c].fillna('').astype(str).str.strip()
        base.loc[base[c].str.lower().isin(['na','n/a','nan','none','unknown','not reported','-']),c]=''
    # Only technique explicitly supplied, not guessed from instrument/vendor or paper's README.
    def tech(x):
        z=x.lower();return 'ATR' if 'atr' in z and 'transmission' not in z else 'Transmission' if 'transmission' in z and 'atr' not in z else 'Other/ambiguous' if z else ''
    base['technique']=base.technique.map(tech)
    for c in CAT[1:]:base[c]=base[c].str.casefold()
    for c in ('mw','mn'):
        base[c]=pd.to_numeric(base[c].str.replace(',','',regex=False),errors='coerce');base.loc[base[c]<=0,c]=np.nan
    info['coverage']={c:int(base[c].notna().sum() if c in ('mw','mn') else base[c].ne('').sum()) for c in ('spectrabase_id','source_url',*FIELDS)}
    info['exact_id_duplicate_records']=int(base.loc[base.spectrabase_id.ne(''),'spectrabase_id'].duplicated(keep=False).sum())
    return base,info

def raw_grid(raw,g):
    M=np.full((len(raw),len(g)),np.nan);qc=[]
    for i,(xx,yy) in enumerate(raw):
        x,y=np.asarray(xx,float),np.asarray(yy,float);ok=np.isfinite(x)&np.isfinite(y);x,y=x[ok],y[ok];o=np.argsort(x);x,y=x[o],y[o];x,j=np.unique(x,return_index=True);y=y[j]
        if len(x)<5:raise ValueError('Invalid native spectrum at row '+str(i))
        M[i]=np.interp(g,x,y,left=np.nan,right=np.nan)
        q=np.quantile(y,[.05,.95]);qc.append([x[0],x[-1],len(x),np.median(np.diff(x)),np.mean(np.isfinite(M[i])),q[1]-q[0]])
    N=np.full_like(M,np.nan)
    for i,v in enumerate(M):
        ok=np.isfinite(v)
        if ok.sum()<5:continue
        q=np.quantile(v[ok],[.05,.95]);s=q[1]-q[0]
        if s>EPS:N[i,ok]=(v[ok]-q[0])/s
    return M,N,np.array(qc)

def band_obs(M,g):
    # Same endpoint baseline/moments as 8c, but require every bin covered and do
    # not infer presence of the functional group merely from nonzero band signal.
    ret=[];names=[]
    for f in ('Carbonyl','CH2','OH/NH','Fingerprint'):
        lo,hi=BANDS[f];mask=(g>=lo)&(g<=hi);w=g[mask];z=M[:,mask];valid=np.isfinite(z).all(1)
        y=np.maximum(z-z[:,:1]-(z[:,-1:]-z[:,:1])*(w-w[0])/(w[-1]-w[0]),0);mass=y@np.gradient(w);good=valid&(mass>EPS)
        centroid=np.divide(y@(np.gradient(w)*w),mass,out=np.full(len(M),np.nan),where=good)
        width=np.sqrt(np.divide(np.sum(y*np.gradient(w)*(w-centroid[:,None])**2,1),mass,out=np.full(len(M),np.nan),where=good))
        low=np.divide(y[:,w<=(lo+hi)/2]@np.gradient(w)[w<=(lo+hi)/2],mass,out=np.full(len(M),np.nan),where=good)
        ret.extend([np.where(valid,mass/(w[-1]-w[0]),np.nan),centroid,width,low]);names.extend([f+'|'+o for o in ('area','centroid','width','low_fraction')])
    return np.column_stack(ret),names

def group_items(x,items,rg,groups,method='mean'):
    result=[]
    for k in groups:
        blocks=[]
        for i in np.unique(items[rg==k]):
            v=x[items==i];blocks.append(med(v,0) if method=='median' else avg(v,0))
        result.append(avg(blocks,0))
    return np.stack(result)

def rms_distance(a,b,min_cover=.9):
    valid=np.isfinite(a)&np.isfinite(b)
    if valid.mean()<min_cover:return np.nan
    return float(np.sqrt(np.mean((a[valid]-b[valid])**2)))

def representatives(M,N,items):
    # No labels or cross-item data used; fixed rule on each item's observed spectra.
    # Retain >=3 spectra for robust trim. Entire test bag is allowed for these FTIR models.
    keep=np.ones(len(M),bool);medoid=np.zeros(len(M),bool);dist=np.full(len(M),np.nan)
    for i in np.unique(items):
        ix=np.flatnonzero(items==i);v=N[ix];center=med(v,0);d=np.array([rms_distance(row,center,.7) for row in v]);dist[ix]=d
        if np.isfinite(d).any():
            j=np.nanargmin(d);medoid[ix[j]]=True
            if len(ix)>=4:
                # fixed upper-quartile trimming sensitivity, not an outlier diagnosis
                order=ix[np.argsort(np.where(np.isfinite(d),d,np.inf),kind='stable')];keep[ix]=False;keep[order[:max(3,int(np.ceil(.75*len(ix))))]]=True
        else:medoid[ix[0]]=True
    return keep,medoid,dist

def dispersion(M,items,rg,groups,g):
    # Equal-weight item means inside structure group; equal-weight structure groups.
    vals=np.full((len(groups),len(BANDS)),np.nan);between=np.full(len(BANDS),np.nan);ratio=np.full(len(BANDS),np.nan);curve=[];means=[];ws=[]
    for i in np.unique(items):
        v=M[items==i];means.append(avg(v,0));w=np.full(len(g),np.nan)
        if len(v)>=2:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning);w=np.nanvar(v,axis=0,ddof=1)
        ws.append(w)
    ui=np.unique(items);means=np.array(means);ws=np.array(ws);ig=np.array([rg[np.flatnonzero(items==i)[0]] for i in ui]);gm=np.stack([avg(means[ig==k],0) for k in groups]);gw=np.stack([avg(ws[ig==k],0) for k in groups])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);bv=np.nanvar(gm,axis=0,ddof=1)
    wv=avg(gw,0)
    for j,(lo,hi) in enumerate(BANDS.values()):
        q=(g>=lo)&(g<=hi);vals[:,j]=avg(gw[:,q],1);between[j]=avg(bv[q]);w=avg(wv[q]);ratio[j]=w/(w+between[j]) if w+between[j]>EPS else np.nan
    # Within variance and between centroid variance refer to different estimands;
    # ratio is descriptive, not exact random-effects variance decomposition.
    return vals,between,ratio,wv,bv

def pair_audit(N,obs,items,rg,groups,meta,g,draws):
    idx={k:i for i,k in enumerate(groups)};bands=list(BANDS);pstats={};support={};rows=[]
    for item in np.unique(items):
        ix=np.flatnonzero(items==item)
        for j,u in enumerate(ix):
            for v in ix[j+1:]:
                ds=[rms_distance(N[u,(g>=lo)&(g<=hi)],N[v,(g>=lo)&(g<=hi)]) for lo,hi in BANDS.values()]
                rows.append((idx[rg[u]],int(item),u,v,ds))
    for field in CAT:
        # Only groups/items with both same and different pairs provide contrast.
        by={};vals=meta[field].to_numpy();n_same=n_diff=0
        for k,item,u,v,d in rows:
            if not vals[u] or not vals[v]:continue
            same=vals[u]==vals[v];n_same+=same;n_diff+=not same
            by.setdefault((k,item),[[],[]])[int(not same)].append(d)
        temp=[[] for _ in groups]
        for (k,item),(s,d) in by.items():
            if s and d:temp[k].append(avg(d,0)-avg(s,0))
        G=np.stack([avg(v,0) if v else np.full(len(bands),np.nan) for v in temp]);pstats[field]={b:interval(G[:,j],draws) for j,b in enumerate(bands)};support[field]={'same_pairs':int(n_same),'different_pairs':int(n_diff),'matched_items':sum(bool(s and d) for s,d in by.values())}
    mw={}
    for field in ('mw','mn'):
        v=meta[field].to_numpy(float);temp=[[] for _ in groups]
        by={}
        for k,item,i,j,d in rows:
            if np.isfinite(v[[i,j]]).all() and np.isfinite(d[0]):by.setdefault((k,item),[]).append([abs(np.log10(v[i]/v[j])),d[0]])
        for (k,item),pairs in by.items():
            a=np.asarray(pairs)
            if len(a)>=3 and np.ptp(a[:,0])>EPS and np.ptp(a[:,1])>EPS:temp[k].append(spearmanr(a[:,0],a[:,1]).statistic)
        mw[field]=interval([avg(v) if v else np.nan for v in temp],draws)
    # Exact/similar spectra are not proof of same physical sample.
    near=[(int(meta.spectrum_id.iloc[u]),int(meta.spectrum_id.iloc[v]),float(d[0])) for k,i,u,v,d in rows if np.isfinite(d[0]) and d[0]<.01]
    return {'categorical_difference':pstats,'support':support,'mw_distance_spearman':mw,'pair_count':len(rows),'near_duplicate_pairs_normalized_rms_lt_0p01':near}

def train_features(x,t,e,dim):
    # Train-only imputation, constant removal, optional PCA then scaling.
    tr,te=x[t].copy(),x[e].copy();valid=np.isfinite(tr).sum(0)>=2
    if not valid.any():return np.zeros((len(t),1)),np.zeros((len(e),1))
    tr,te=tr[:,valid],te[:,valid];mu=med(tr,0);tr=np.where(np.isfinite(tr),tr,mu);te=np.where(np.isfinite(te),te,mu);valid=tr.std(0)>EPS
    if not valid.any():return np.zeros((len(t),1)),np.zeros((len(e),1))
    tr,te=tr[:,valid],te[:,valid]
    if dim:
        p=PCA(n_components=min(dim,len(t)-1,tr.shape[1]),svd_solver='full').fit(tr);tr,te=p.transform(tr),p.transform(te)
    s=StandardScaler().fit(tr);tr,te=s.transform(tr),s.transform(te);scale=np.sqrt(tr.shape[1]);return tr/scale,te/scale

def cv(blocks,models,y,groups,outer,inner_folds,draws):
    # All model inputs aggregate at structure-group grain; group-balanced, fixed cohort.
    # Nested selection per model; no global PCA/scaling. No labels used for bag QC.
    scores={m:[] for m in models};errs={m:[] for m in models};base=[];params={m:Counter() for m in models}
    def features(t,e):return {k:train_features(v,t,e,dim) for k,(v,dim) in blocks.items()}
    def xy(f,ks):return tuple(np.column_stack([f[k][i] for k in ks]) for i in (0,1))
    for seed,folds in outer.items():
        pred={m:np.full(len(y),np.nan) for m in models};baseline=np.full(len(y),np.nan)
        for fi,(t,e) in enumerate(folds):
            assert not set(t)&set(e);baseline[e]=y[t].mean();inner=[]
            for a,b in KFold(min(inner_folds,len(t)),shuffle=True,random_state=seed+137*(fi+1)).split(t):inner.append((t[a],t[b],features(t[a],t[b])))
            ff=features(t,e)
            for m,ks in models.items():
                losses=np.zeros(len(ALPHAS))
                for a,b,f in inner:
                    x,z=xy(f,ks)
                    for j,alpha in enumerate(ALPHAS):losses[j]+=np.sum((Ridge(alpha=alpha).fit(x,y[a]).predict(z)-y[b])**2)
                alpha=ALPHAS[int(np.argmin(losses))];params[m][str(alpha)]+=1;x,z=xy(ff,ks);pred[m][e]=Ridge(alpha=alpha).fit(x,y[t]).predict(z)
        assert all(np.isfinite(v).all() for v in pred.values());base.append((baseline-y)**2)
        den=np.sum((y-y.mean())**2)
        for m,v in pred.items():errs[m].append((v-y)**2);scores[m].append({'R2':1-np.sum((v-y)**2)/max(den,EPS),'MAE':avg(abs(v-y))})
        print(f'Grouped property seed {seed} done',flush=True)
    base=np.array(base);errors={m:np.array(v) for m,v in errs.items()};den=base.sum(1);result={m:{'R2':avg([s['R2'] for s in v]),'MAE':avg([s['MAE'] for s in v]),'skill':avg(1-errors[m].sum(1)/np.maximum(den,EPS)),'per_seed':v,'selected_alpha':dict(params[m])} for m,v in scores.items()}
    contrast={};refs={'F_norm':'F_raw','F_median':'F_norm','F_trim':'F_norm','F_medoid':'F_norm','F_norm+disp':'F_norm','F_norm+count':'F_norm','C+F_norm':'C','C+F_trim':'C+F_norm','C+F_norm+disp':'C+F_norm','F_ATR':'F_norm'}
    for m,ref in refs.items():
        if m not in errors or ref not in errors:continue
        delta=errors[ref]-errors[m];x=delta@draws.T;d=base@draws.T;v=avg(np.divide(x,d,out=np.full_like(x,np.nan),where=d>EPS),0);contrast[m+' minus '+ref]={'mean':avg(delta.sum(1)/np.maximum(den,EPS)),'lo95':np.nanquantile(v,.025),'hi95':np.nanquantile(v,.975)}
    return {'metrics':result,'paired_skill_gain':contrast,'groups':len(y)}

def synth():
    rng=np.random.default_rng(814);n=30;g=np.arange(400,4001,5.);ids=np.arange(1,n+1);groups=ids.copy();C=rng.normal(size=(n,8));S=C+rng.normal(size=C.shape)*.3;y=C[:,0]+.3*C[:,1];raw=[];items=[];sids=[];meta=[]
    for i in range(n):
        for j in range(5):
            tech='ATR' if j<3 else 'Transmission';spec=.04*rng.normal(size=len(g))+np.exp(-.5*((g-(1700+8*C[i,0]+12*(j>=3)))/30)**2)+.5*np.exp(-.5*((g-2900)/40)**2);raw.append((g,spec));items.append(ids[i]);sids.append(len(sids)+1);meta.append((tech,str(j%2)))
    m=pd.DataFrame({'spectrum_id':sids,'technique':[x[0] for x in meta],'supplier':[x[1] for x in meta]})
    for f in ('spectrabase_id','source_url',*FIELDS):
        if f not in m:m[f]=np.nan if f in ('mw','mn') else ''
    return raw,np.array(items),np.array(sids),ids,groups,C,S,y,m

def plot(r,a,path):
    fig,axs=plt.subplots(3,4,figsize=(18,12),layout='constrained');ax=axs.ravel();bands=list(BANDS)
    def title(i,s):ax[i].set_title(chr(97+i)+'  '+s,loc='left',fontsize=10,fontweight='bold')
    title(0,'Spectra per nominal item');ax[0].hist(r['item_counts'],bins=np.arange(1,max(r['item_counts'])+2)-.5,color=COLORS[0]);ax[0].set_xlabel('Spectra / Item')
    title(1,'Metadata coverage');cov=r['metadata']['coverage'];ax[1].barh(list(cov),list(cov.values()),color=COLORS[1]);ax[1].set_xlim(0,r['records']);ax[1].tick_params(labelsize=7);ax[1].invert_yaxis()
    title(2,'Within / (within + between) | descriptive');x=np.arange(len(bands));ax[2].bar(x-.18,r['variance']['raw']['ratio'],.36,label='raw',color=COLORS[0]);ax[2].bar(x+.18,r['variance']['normalized']['ratio'],.36,label='norm',color=COLORS[1]);ax[2].set_xticks(x,bands,rotation=35,ha='right');ax[2].set_ylim(0,1);ax[2].legend(fontsize=8)
    title(3,'Within-item variance by wavenumber');ax[3].plot(r['grid'],r['variance']['normalized']['within_curve'],label='within',color=COLORS[0]);ax[3].plot(r['grid'],r['variance']['normalized']['between_curve'],label='between',color=COLORS[2]);ax[3].invert_xaxis();ax[3].legend(fontsize=8)
    q=r['observable_sd']
    # Avoid both legacy `labels` and newer `tick_labels`: explicit tick positions
    # work on old and new Matplotlib, including 3.11+ where labels was removed.
    for i, suffix, caption in ((4,'centroid','centroid'),(5,'width','width')):
        title(i,'Within-item '+caption+' SD (cm$^{-1}$)')
        keys=[k for k in q if k.endswith('|'+suffix)]
        positions=np.arange(1,len(keys)+1)
        for pos,k in zip(positions,keys):
            values=np.asarray(q[k],dtype=float)
            values=values[np.isfinite(values)]
            if values.size:
                ax[i].boxplot([values],positions=[pos],showfliers=False,manage_ticks=False)
            else:
                ax[i].text(pos,.05,'N/A',transform=ax[i].get_xaxis_transform(),ha='center',fontsize=8,color='.5')
        ax[i].set_xticks(positions)
        ax[i].set_xticklabels([k.split('|')[0] for k in keys],rotation=30)
        if len(positions):ax[i].set_xlim(.5,len(positions)+.5)
    title(6,'Metadata matched contrast | normalized RMS');p=r['pairs']['categorical_difference'];z=np.array([[p[k][b]['mean'] for b in bands] for k in p]);lim=max(.01,np.nanmax(abs(z)) if np.isfinite(z).any() else .01);im=ax[6].imshow(z,aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim);ax[6].set_xticks(range(len(bands)),bands,rotation=40,ha='right',fontsize=7);ax[6].set_yticks(range(len(p)),list(p),fontsize=8);fig.colorbar(im,ax=ax[6],fraction=.046); 
    if not np.isfinite(z).any():ax[6].text(.5,.5,'No matched metadata support',transform=ax[6].transAxes,ha='center',bbox={'facecolor':'white','alpha':.9,'edgecolor':'none'})
    title(7,'Fixed example | measured spectra');e=r['example'];
    for v in e['spectra']:ax[7].plot(r['grid'],v,lw=.7,alpha=.65)
    ax[7].set_xlabel(f"Item {e['item']} | normalized");ax[7].invert_xaxis()
    title(8,'CO2 grouped OOF R²');m=r['property']['metrics'];ax[8].bar(range(len(m)),[v['R2'] for v in m.values()],color=COLORS[0]);ax[8].set_xticks(range(len(m)),list(m),rotation=60,ha='right',fontsize=7);ax[8].axhline(0,color='.5',lw=.7)
    title(9,'Paired skill gains | group bootstrap');p=r['property']['paired_skill_gain'];
    for j,(k,v) in enumerate(p.items()):ax[9].plot([v['lo95'],v['hi95']],[j,j],color=COLORS[1]);ax[9].plot(v['mean'],j,'o',color=COLORS[1])
    ax[9].set_yticks(range(len(p)),list(p),fontsize=7);ax[9].invert_yaxis();ax[9].axvline(0,color='.5',lw=.7)
    title(10,'ATR-only matched cohort');p=r.get('atr_property');
    if p:
        mm=p['metrics'];ax[10].bar(list(mm),[v['R2'] for v in mm.values()],color=COLORS[2]);ax[10].tick_params(axis='x',rotation=35);ax[10].set_xlabel(f"Matched groups: {p['groups']}")
    else:ax[10].axis('off');ax[10].text(.05,.8,'Not evaluated: insufficient explicit ATR metadata',wrap=True,transform=ax[10].transAxes)
    title(11,'Scope and checks');ax[11].axis('off');ax[11].text(0,1,'\n'.join([f"Records {r['records']} | Items {r['items']} | Groups {r['groups']}",f"8c partition: {r['reference_8c']}",f"Near-duplicate pairs: {len(r['pairs']['near_duplicate_pairs_normalized_rms_lt_0p01'])}",'Metadata: explicit crosswalk only','No same-film permeability labels','NaN = unobserved; no extrapolation','Moments = window statistics, not peak fits','Equal item/group weighting','Fixed OOF group bootstrap; exploratory','No causal variance attribution']),va='top',fontsize=8,linespacing=1.5)
    fig.suptitle('4_latent_8d | Spectral provenance and within-polymer heterogeneity'+(' | SYNTHETIC' if a.self_test else ''),fontsize=16,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    here=Path(__file__).resolve().parent
    # Self-test deliberately independent of Torch/checkpoint/upstream files.
    extra=argparse.ArgumentParser(add_help=False)
    extra.add_argument('--metadata-csv',help='Curated spectrum-level crosswalk; local spectrum_id, optional spectrabase_id/source_url and '+','.join(FIELDS))
    extra.add_argument('--grid-step',type=float,default=5.)
    extra.add_argument('--audit-inner-folds',type=int,default=3)
    extra.add_argument('--min-atr-groups',type=int,default=25)
    e,rest=extra.parse_known_args()
    if '--self-test' in rest:
        p=argparse.ArgumentParser(parents=[extra]);p.add_argument('--self-test',action='store_true');p.add_argument('--output-dir');p.add_argument('--root');p.add_argument('--target',default='CO2');p.add_argument('--device',default='cpu');p.add_argument('--seeds',nargs='+',type=int,default=[40,42]);p.add_argument('--folds',type=int,default=3);p.add_argument('--bootstrap',type=int,default=100);p.add_argument('--threads',type=int,default=2);p.add_argument('--dpi',type=int,default=100);p.add_argument('--ftir-dim',type=int,default=8);p.add_argument('--poly-dim',type=int,default=8);a=p.parse_args();a.audit_inner_folds=2
    else:
        sys.argv=[sys.argv[0],*rest];u=load(here/'4_latent_7a_task_specific_latent_sensitivity.py','up7a8d');a=u.parse();vars(a).update(vars(e))
    if a.target!='CO2' or not (1<=a.grid_step<=10) or a.audit_inner_folds<2 or a.min_atr_groups<2*a.folds or a.bootstrap<20:raise ValueError('Invalid options: CO2, 1–10 cm-1 step, inner folds >=2, bootstrap >=20, adequate ATR groups required')
    root=Path(a.root).resolve() if a.root else here;out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_8d_self_test_outputs' if a.self_test else '4_latent_8d_outputs');out.mkdir(parents=True,exist_ok=True)
    source={};cov={};hashes={};ref='not checked';mapping_info={};cohort_items=None
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            raw,items,sids,ids,ig,C,S,y,meta=synth();rg=ig[np.searchsorted(ids,items)];groups=np.unique(ig);outer={seed:list(KFold(a.folds,shuffle=True,random_state=seed).split(groups)) for seed in a.seeds};mi={'status':'synthetic metadata','coverage':{f:int(meta[f].notna().sum() if f in ('mw','mn') else meta[f].ne('').sum()) for f in ('spectrabase_id','source_url',*FIELDS)}};source={'synthetic':True};cohort_items=ids.tolist()
            if a.metadata_csv:meta,mi=meta_read(a.metadata_csv,sids)
        else:
            b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','up4b8d');p=load(root/'4_latent_5a_chemical_latent_probing.py','up5a8d');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';ap=ap if ap.exists() or a.audit_json else root/ap.name;a.audit_json=str(ap)
            a.skip_historical=True
            d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a);common,cov=u.coverage(d,Y,a.gases)
            # 4b read() sorts retained rows by integer sid. Recover the same integer
            # map from the exact hash-validated source graphs, never guess web IDs.
            src=Path(source['source']);gp=src/'data/bath1709/graphs.csv';mp=pd.read_csv(gp,header=None,names=['spectrum_id','Item']);mp=mp.apply(pd.to_numeric,errors='raise').astype(int)
            if mp.spectrum_id.duplicated().any():raise ValueError('Nonunique local spectrum IDs')
            mp=mp[mp.Item.isin(d.ids)].sort_values('spectrum_id',kind='stable');assert len(mp)==len(d.raw) and np.array_equal(mp.Item.to_numpy(),d.items),'graphs.csv / 4b row map mismatch; refuse to attach metadata'
            rows=np.flatnonzero(np.isin(d.items,d.ids[common]));raw=[d.raw[i] for i in rows];items=d.items[rows];sids=mp.spectrum_id.to_numpy()[rows];rg=d.rg[rows];ids=d.ids[common];ig=d.groups[common];groups=np.unique(ig);C=np.asarray(X[common],float);S=np.asarray(d.emb[common],float);y=np.asarray(d.y[common],float);cohort_items=ids.tolist()
            if len(groups)<max(a.min_common_groups,3*a.folds):raise ValueError('Insufficient common trusted groups')
            # Additional row-level data-source check: compare exact local file content
            # to loaded native arrays whenever possible. IDs are not SpectraBase keys.
            mapping_info={'graphs_sha256':sha(gp),'local_sid_order_and_item_match':True,'prior_graphs':None}
            prior=src/'sources/ftir_prior/graphs.csv'
            if prior.is_file():
                pm=pd.read_csv(prior,header=None,names=['spectrum_id','prior_Item']).apply(pd.to_numeric,errors='raise').astype(int)
                if pm.spectrum_id.duplicated().any():raise ValueError('Duplicate prior spectrum ID')
                j=pd.DataFrame({'spectrum_id':sids,'Item':items}).merge(pm,on='spectrum_id',how='left',validate='one_to_one');mapping_info['prior_graphs']={'sha256':sha(prior),'missing':int(j.prior_Item.isna().sum()),'different_numeric_item_labels':int((j.prior_Item.notna()&(j.Item!=j.prior_Item)).sum()),'note':'Numeric label changes are not proof of chemical misassignment.'}
            path=a.metadata_csv or next((str(q) for q in (root/'4_latent_8d_metadata.csv',src/'sources/ftir_prior/spectral_provenance.csv') if q.is_file()),None);meta,mi=meta_read(path,sids)
            source['label_source']=lsrc;outer={};gindex={k:i for i,k in enumerate(groups)}
            for seed in a.seeds:
                H=hashlib.sha256();outer[seed]=[]
                for tr,te in b.splits(d.rg[rows],seed,a.folds):
                    H.update(np.asarray(rows[te],dtype='<i8').tobytes());gt=np.unique(rg[tr]);ge=np.unique(rg[te]);assert not set(gt)&set(ge);outer[seed].append((np.array([gindex[k] for k in gt]),np.array([gindex[k] for k in ge])))
                hashes[str(seed)]=H.hexdigest()
            rp=root/'4_latent_8c_outputs/4_latent_8c_local_chemical_environment_audit.json';rp=rp if rp.is_file() else root/rp.name
            if rp.is_file():
                prev=json.loads(rp.read_text(encoding='utf-8'));ref='matched' if prev.get('partition_hashes')==hashes and prev.get('coverage',{}).get('common_item_ids')==np.asarray(cov['common_item_ids']).tolist() else 'MISMATCH';mapping_info['reference_source_hash_match']={k:prev.get('source',{}).get(k)==source.get(k) for k in ('audit_sha256','checkpoint_sha256')}
        assert len(np.unique(sids))==len(sids) and len(raw)==len(items)==len(rg)==len(sids)
        # Fixed predeclared grid, no fitting on test spectra; include band endpoints.
        g=np.linspace(600,3600,int(round(3000/a.grid_step))+1);g=np.unique(np.r_[g,[v for q in BANDS.values() for v in q]])
        M,N,qc=raw_grid(raw,g);keep,medoid,dist=representatives(M,N,items);obs,names=band_obs(N,g)
        draws=np.random.default_rng(809).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=a.bootstrap).astype(float)
        var={};wv=None
        for key,z in [('raw',M),('normalized',N)]:
            vv,bv,rat,curve,bcurve=dispersion(z,items,rg,groups,g);var[key]={'within':avg(vv,0),'between':bv,'ratio':rat,'within_curve':curve,'between_curve':bcurve,'within_CI':{f:interval(vv[:,j],draws) for j,f in enumerate(BANDS)}}
            if key=='normalized':wv=vv
        # Use <=1 item group per bootstrap contribution, but show item-level SD distribution.
        ui=np.unique(items);obs_sd=[];obs_group=[]
        for i in ui:
            v=obs[items==i];s=np.full(len(names),np.nan)
            if len(v)>1:
                with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);s=np.nanstd(v,axis=0,ddof=1)
            obs_sd.append(s);obs_group.append(rg[np.flatnonzero(items==i)[0]])
        obs_sd=np.array(obs_sd);obs_group=np.array(obs_group);og=np.stack([avg(obs_sd[obs_group==k],0) for k in groups]);pair=pair_audit(N,obs,items,rg,groups,meta,g,draws)
        # Equal item weighting in all features; property labels remain nominal reference values.
        def group_field(x,method='mean',mask=None):
            mask=np.ones(len(items),bool) if mask is None else mask
            return group_items(x[mask],items[mask],rg[mask],groups,method)
        def item_field(x):return np.stack([avg(x[ig==k],0) for k in groups])
        yg=item_field(y);assert yg.ndim==1 and np.isfinite(yg).all()
        count=np.array([len(np.flatnonzero(items==i)) for i in ids]);ng_count=item_field(np.log1p(count)[:,None]);Fraw=group_field(M);Fnorm=group_field(N);Fmedian=group_field(N,'median');Ftrim=group_field(N,mask=keep);Fmedoid=group_field(N,mask=medoid)
        # Missing dispersion (single record or missing coverage) is explicit, not zero variance.
        ds=np.column_stack((wv,og));dis=np.column_stack((ds,np.isfinite(ds).astype(float)))
        blocks={'C':(item_field(C),0),'S':(item_field(S),a.poly_dim),'F_raw':(Fraw,a.ftir_dim),'F_norm':(Fnorm,a.ftir_dim),'F_median':(Fmedian,a.ftir_dim),'F_trim':(Ftrim,a.ftir_dim),'F_medoid':(Fmedoid,a.ftir_dim),'disp':(dis,0),'count':(ng_count,0)}
        models={k:(k,) for k in ('C','S','F_raw','F_norm','F_median','F_trim','F_medoid')};models.update({'F_norm+disp':('F_norm','disp'),'F_norm+count':('F_norm','count'),'C+F_norm':('C','F_norm'),'C+F_trim':('C','F_trim'),'C+F_norm+disp':('C','F_norm','disp')})
        prop=cv(blocks,models,yg,groups,outer,a.audit_inner_folds,draws)
        # ATR-only on exactly matched items AND groups with an explicit ATR record.
        # Every item in a group must qualify, so no change in group target composition.
        isatr=meta.technique.to_numpy()=='ATR';atrids=set(items[isatr]);eligible=np.array([all(i in atrids for i in ids[ig==k]) for k in groups]);atr=None
        if eligible.sum()>=max(a.min_atr_groups,3*a.folds):
            sub=np.flatnonzero(eligible);subgroups=groups[sub];aa=group_items(N[isatr],items[isatr],rg[isatr],subgroups);bb={'F_norm':(Fnorm[sub],a.ftir_dim),'F_ATR':(aa,a.ftir_dim)};oo={s:list(KFold(a.folds,shuffle=True,random_state=s).split(subgroups)) for s in a.seeds};dd=np.random.default_rng(912).multinomial(len(sub),np.full(len(sub),1/len(sub)),size=a.bootstrap).astype(float);atr=cv(bb,{k:(k,) for k in bb},yg[sub],subgroups,oo,a.audit_inner_folds,dd)
        # Fixed example: largest bag, ties sorted by ID, not extreme result selection.
        example_item=ui[np.argmax([np.sum(items==i) for i in ui])];ei=np.flatnonzero(items==example_item);records=[]
        for j,sid in enumerate(sids):
            mm={f:meta[f].iloc[j] for f in ('spectrabase_id','source_url',*FIELDS)};records.append({'spectrum_id':int(sid),'Item':int(items[j]),'group':str(rg[j]),'metadata':mm,'native_min':qc[j,0],'native_max':qc[j,1],'n_points':int(qc[j,2]),'median_step':qc[j,3],'grid_coverage':qc[j,4],'native_amplitude_p95_p05':qc[j,5],'normalized_distance_to_item_median':dist[j],'retained_trim':bool(keep[j]),'medoid':bool(medoid[j])})
        r={'stage':STAGE,'revision':'v1.1','config':vars(a),'source':source,'coverage':cov,'common_item_ids':cohort_items,'records':len(sids),'items':len(ui),'groups':len(groups),'item_counts':[int(np.sum(items==i)) for i in ui],'grid':g,'metadata':mi,'mapping':mapping_info,'partition_hashes':hashes,'reference_8c':ref,'variance':var,'observable_sd':{n:obs_sd[:,j] for j,n in enumerate(names)},'observable_group_mean_sd_CI':{n:interval(og[:,j],draws) for j,n in enumerate(names)},'pairs':pair,'property':prop,'atr_property':atr,'atr_eligible_groups':int(eligible.sum()),'example':{'item':int(example_item),'spectra':N[ei]},'record_manifest':records,'checks':{'group_isolation':True,'all_model_cohorts_matched':True,'one_target_per_item_by_construction':True,'label_grain':'nominal Item, not individual FTIR record','no_web_id_guessed':True},'protocol':{'grid':'Fixed 600–3600 cm^-1 linear interpolation; unobserved outside support NaN, no extrapolation. Normalize each spectrum by observed P05/P95. Units not independently verified.','variance':'Mean within-item sample variances (>=2 records) vs variance of group centroids, equal item and group weighting. Ratio is descriptive; not a causal or exact law-of-total-variance decomposition. Single-record items have undefined within variance.','moments':'8c endpoint baseline, nonnegative regional signal, full band coverage; centroid/RMS width in cm^-1, no chemically verified anchor here.','pairs':'Within-item different-minus-same metadata pair RMS; only items with both classes; average within item then group; fixed group bootstrap, confounding and missingness remain. MW/MN log ratio Spearman within item, exploratory.','prediction':'Matched groups; equal-weight items; nested Ridge alpha; imputer/PCA/scaler fit training only; medoid/trim use unlabeled measured spectra within item, including held-out bags. Not structure-only predictions. Count-only addition is a diagnostic of coverage confounding. Dispersion includes missingness. ATR-only uses a new matched subset split; compare within subset only. No 8c estimator equivalence claimed.','limits':'No sample-level permeability; no causal effects or separation of physical sample state versus acquisition without crossed repeated measurements. Metadata is optional curated local crosswalk, no automatic online retrieval or verification. No ID conversion by numeric index. No multiplicity correction, fixed OOF bootstrap not retraining. Local spectral arrays and entire upstream real pipeline must be checked on user machine.'}}
        png=out/(STAGE+'.png');js=out/(STAGE+'.json')
        # Persist numeric results first, atomically. A later plotting failure must
        # never discard completed grouped CV and bootstrap results.
        tmp=js.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8')
        tmp.replace(js)
        print(f'[saved results] {js} ({js.stat().st_size/1024:.1f} KiB)',flush=True)
        try:
            plot(r,a,png)
        except Exception:
            print(f'[plot failed] Numeric results are preserved in {js}',file=sys.stderr,flush=True)
            raise
        finally:
            plt.close('all')
        print(f'[done] {png}',flush=True)
if __name__=='__main__':main()
