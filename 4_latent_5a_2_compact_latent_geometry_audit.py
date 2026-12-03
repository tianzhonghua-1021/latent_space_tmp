#!/usr/bin/env python
"""Matched compact representation audit; frozen encoder, no fine-tuning.
Requires the preceding 4_latent_5a_1, 5a and 4b scripts and their project dependencies.
All prediction selection is nested by union structure group. One PNG and compact JSON.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STEM='4_latent_5a_2_co2_compact_latent_geometry_audit'
COL=['#406D9B','#228577','#BE8844','#8D73AD','#B75C61','#637580']
VIEWS=['S','FG','F','SF','SG','SGF','SGR']
JOINT=['SG','SGF','SGR']
EPS=1e-12

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['root','input-dir','checkpoint','audit-json','output-dir']:p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed')
    for k,v in {'seeds':[40,42,123,2025,2026],'dims':[2,4,6,8,12,16,20,24,28,32,36,40],'control-dims':[8,16,24],'block-dim':8}.items():
        p.add_argument('--'+k,type=int,default=v,**({} if isinstance(v,int) else {'nargs':'+'}))
    for k,v in {'folds':5,'inner-folds':4,'mapping-folds':4,'poly-dim':32,'ftir-dim':24,'threads':4,'batch-size':64,'dpi':600,'min-positive':5,'learning-repeats':1}.items():p.add_argument('--'+k,type=int,default=v)
    for k,v in {'alphas':[.1,1,10],'gammas':[.25,1,4],'fg-weights':[.1,.25,.5],'betas':[.25,.5,.75],'learning-fractions':[.25,.5,.75,1.]}.items():p.add_argument('--'+k,nargs='+',type=float,default=v)
    for k,v in {'mapping-alpha':10.,'mapping-rbf-alpha':.1,'mapping-rbf-gamma':1.,'probe-alpha':10.}.items():p.add_argument('--'+k,type=float,default=v)
    for k in ['self-test','skip-learning','skip-reload']:p.add_argument('--'+k,action='store_true')
    a=p.parse_args();a.skip_historical=True;a.skip_krr=False;a.iterations=400;a.alpha=10.;a.regressor='ridge'
    if min(a.folds,a.inner_folds,a.mapping_folds)<2 or min(a.dims+a.control_dims+[a.block_dim,a.learning_repeats,a.threads,a.min_positive,a.poly_dim,a.ftir_dim,a.dpi,a.batch_size])<1:p.error('Invalid dimensions or folds')
    if min(a.alphas+a.gammas+[a.mapping_alpha,a.probe_alpha,a.mapping_rbf_alpha,a.mapping_rbf_gamma])<=0 or not all(0<w<1 for w in a.fg_weights) or not all(0<w<=1 for w in a.learning_fractions):p.error('Invalid parameters')
    a.dims=sorted(set(a.dims));a.control_dims=sorted(set(a.control_dims));
    if not set(a.control_dims)<=set(a.dims):p.error('control-dims must be a subset of dims')
    a.learning_fractions=sorted(set(a.learning_fractions+[1.]));return a

def loc(d,f):return np.searchsorted(d.ids,f['ti']),np.searchsorted(d.ids,f['vi'])
def fnorm(x):return float(np.linalg.norm(x))
def rho(x,y):
    x=np.ravel(x);y=np.ravel(y);return float(spearmanr(x,y).statistic) if len(x)>2 and np.ptp(x)>EPS and np.ptp(y)>EPS else np.nan

def compare(D,E,k=5):
    k=min(k,D.shape[1]);i=np.argsort(D,axis=1,kind='stable')[:,:k];j=np.argsort(E,axis=1,kind='stable')[:,:k]
    return {'distance_rho':rho(D,E),'overlap':float(np.mean([len(set(a)&set(b))/k for a,b in zip(i,j)]))}

def geo(D,yt,ye):
    i=np.argsort(D,axis=1,kind='stable')[:,:min(5,D.shape[1])];gap=abs(ye[:,None]-yt[i]);return {'top1':float(gap[:,0].mean()),'top5':float(gap.mean()),'cliff':float((gap[:,0]>=1).mean())}

def build(b,p,q,d,f,X,Z,a,seed,small=False):
    it,ie=loc(d,f);groups=d.groups[it];assert not set(groups)&set(d.groups[ie])
    S=q.coords(b.scale(*f['s'],0));G=q.coords(p.columns(X,Z));F=q.coords(b.scale(*f['v'],1))
    _,res=q.crossfit(b,p,f,X,Z,groups,'ridge',a,seed+947);R=q.coords(b.scale(*res,1))
    def join(*blocks):return tuple(np.column_stack([np.sqrt(w)*v[j] for w,v in blocks]) for j in range(2))
    views={'S':S,'FG':G,'F':F,'SF':join((.75,S),(.25,F)),'SG':join((.6,S),(.4,G)),'SGF':join((.45,S),(.30,G),(.25,F)),'SGR':join((.45,S),(.30,G),(.25,R))}
    D={};fam=defaultdict(list);rep={};extra={}
    def add(name,pair,*families):
        D[name]=b.distance(*pair);rep[name]=pair
        for ff in families:fam[ff].append(name)
    for w in a.fg_weights:
        key=f'baseline/{w:g}';add(key,join((1-w,S),(w,G)),'baseline');D[key]=q.mix((1-w,b.distance(*S)),(w,b.distance(*G)))
    for name,pair in views.items():
        if small and name not in JOINT:continue
        add(f'{name}/full',pair,f'{name}/full')
        x,z=pair;pc=b.pca(x,min(len(x)-1,x.shape[1]));u,v=pc.transform(x),pc.transform(z);rank=int(np.sum(pc.singular_values_>max(EPS,pc.singular_values_[0]*1e-10)))
        extra[name]={'rank':rank,'explained_variance':pc.explained_variance_ratio_.tolist()}
        for k in a.dims:
            if k<=rank:
                families=[f'{name}/PCA/{k}',f'{name}/PCA_tuned']
                if name in JOINT and k in a.control_dims:families.append(f'{name}/PCA_control_tuned')
                add(f'{name}/PCA/{k}',(u[:,:k],v[:,:k]),*families)
        if small:continue
        if name in JOINT:
            rng=np.random.default_rng(seed+['SG','SGF','SGR'].index(name)*181+11)
            Q=np.linalg.qr(rng.normal(size=(x.shape[1],x.shape[1])))[0]
            for k in a.control_dims:
                if k>rank:continue
                # Equal output dimension and same original calibrated coordinates.
                add(f'{name}/RP/{k}',(x@Q[:,:k],z@Q[:,:k]),f'{name}/RP/{k}',f'{name}/RP_tuned')
                # PLS component extraction using parent train y only. Remove numerically
                # degenerate scores rather than treating them as independent components.
                model=PLSRegression(n_components=k,scale=False,max_iter=500)
                model.fit(x,f['yt']);t,e=model.transform(x),model.transform(z)
                if np.isfinite(t).all() and np.isfinite(e).all() and np.linalg.matrix_rank(t)>=k:
                    add(f'{name}/PLS/{k}',(t,e),f'{name}/PLS/{k}',f'{name}/PLS_tuned')
            k=a.block_dim
            if rank>=3*k:
                for label,start in [('high',0),('middle',(rank-k)//2),('low',rank-k)]:
                    add(f'{name}/block/{label}',(u[:,start:start+k],v[:,start:start+k]),f'{name}/block/{label}')
    return D,fam,rep,extra

def tune(b,a,inner):
    # Accumulate loss only for candidates available in every inner fold.
    common=set.intersection(*(set(D) for f,D,F in inner));fam=defaultdict(list)
    for family,ns in inner[0][2].items():fam[family]=[n for n in ns if n in common]
    loss=defaultdict(float)
    for f,D,F in inner:
        for n in common:
            for g in a.gammas:
                for al in a.alphas:
                    r=f['ye']-b.kp(D[n],f['yt'],g,al);loss[n,g,al]+=float(r@r)
    return {family:min(((n,g,al) for n in ns for g in a.gammas for al in a.alphas),key=lambda x:(round(loss[x],12),-x[2],str(x))) for family,ns in fam.items() if ns}

def pipe(b,p,q,d,X,a,tr,te,seed,small=False):
    f=d.features(tr,te,a,'item');it,ie=loc(d,f);D,F,R,E=build(b,p,q,d,f,X[it],X[ie],a,seed,small)
    inn=[]
    for j,(t,v) in enumerate(b.splits(d.rg[tr],seed,a.inner_folds)):
        tt,vv=tr[t],tr[v];assert not set(d.rg[tt])&set(d.rg[te]) and not set(d.rg[vv])&set(d.rg[te]);fi=d.features(tt,vv,a,'item');ii,iv=loc(d,fi)
        di,fa,_,_=build(b,p,q,d,fi,X[ii],X[iv],a,seed+7919*(j+1),small);inn.append((fi,di,fa))
    sel=tune(b,a,inn);sel={k:v for k,v in sel.items() if v[0] in D};return f,D,R,E,sel

def run(b,p,q,d,X,a):
    metrics=[];geos=[];probes=[];learning=[];hashes={};chosen=defaultdict(Counter);dimsets=defaultdict(list);embed_hash=hashlib.sha256(np.ascontiguousarray(d.emb).tobytes()).hexdigest();N=len(d.ids)
    for seed in a.seeds:
        preds={};decoded={};validmask=np.zeros_like(X,dtype=bool);geo_rows=defaultdict(list);lpred=defaultdict(dict);lsizes=defaultdict(list);h=hashlib.sha256()
        for fold,(tr,te) in enumerate(b.splits(d.rg,seed,a.folds)):
            assert not set(d.rg[tr])&set(d.rg[te]) and not set(d.items[tr])&set(d.items[te]);h.update(np.asarray(te,dtype='<i8').tobytes());s=seed+1009*(fold+1)
            f,D,R,extra,sel=pipe(b,p,q,d,X,a,tr,te,s);it,ie=loc(d,f);mask=d.trusted[ie];x=X[it]
            for k,(n,g,al) in sel.items():
                preds.setdefault(k,np.full(N,np.nan))[ie]=b.kp(D[n],f['yt'],g,al);chosen[k][n]+=1
            for name,e in extra.items():dimsets[name].append(e['rank'])
            # Fold-local probe labels, common validity mask across all representations.
            valid=(x.std(0)>EPS)&((x>EPS).sum(0)>=a.min_positive);valid[:len(p.SMARTS)]&=((x[:,:len(p.SMARTS)]<=EPS).sum(0)>=a.min_positive);validmask[ie]=valid
            for name in JOINT:
                for suffix in ['full','PCA_tuned','PCA/8','PCA/24','block/high','block/middle','block/low']:
                    k=f'{name}/{suffix}'
                    if k not in sel:continue
                    n=sel[k][0];u,v=p.columns(*R[n]);decoded.setdefault(k,np.full_like(X,np.nan))[ie]=Ridge(alpha=a.probe_alpha).fit(u,x).predict(v)
                    dd=D[n][1][mask];ref=D[f'{name}/full'][1][mask];m=geo(dd,f['yt'],f['ye'][mask]);m.update(compare(ref,dd));geo_rows[k].append((int(mask.sum()),m))
            # Geometry, not same-dimensional coordinate drift. Raw encoder embedding is untouched.
            raw=b.distance(d.emb[it],d.emb[ie])[1][mask]
            for name,n in [('raw_to_S_PCA','S/full'),('raw_to_SG','SG/full'),('raw_to_SGF','SGF/full'),('raw_to_SGF_compact',sel.get('SGF/PCA_tuned',('SGF/full',))[0])]:
                if n in D:geo_rows[name].append((int(mask.sum()),compare(raw,D[n][1][mask])))
            if not a.skip_learning:
                ug=np.unique(d.rg[tr]);rng=np.random.default_rng(s+93)
                for repeat in range(a.learning_repeats):
                    order=rng.permutation(ug)
                    for fraction in a.learning_fractions:
                        if fraction==1:sf,sd,ss=f,D,sel
                        else:
                            ng=max(a.inner_folds+2,int(np.ceil(len(ug)*fraction)));sub=tr[np.isin(d.rg[tr],order[:ng])]
                            sf,sd,_,_,ss=pipe(b,p,q,d,X,a,sub,te,s+repeat*101,True)
                        lsizes[fraction].append(len(sf['ti']))
                        for name in ['baseline','SG/PCA_tuned','SGF/PCA_tuned','SGR/PCA_tuned']:
                            if name not in ss:continue
                            n,g,al=ss[name];lpred[fraction,repeat].setdefault(name,np.full(N,np.nan))[ie]=b.kp(sd[n],sf['yt'],g,al)
            print(f'seed {seed} fold {fold+1}/{a.folds} | candidates {len(D)}',flush=True)
        hashes[str(seed)]=h.hexdigest();metrics.append({k:b.score(d.y[d.trusted],v[d.trusted]) for k,v in preds.items() if np.isfinite(v[d.trusted]).all()})
        pp={}
        for k,v in decoded.items():
            if not np.isfinite(v[d.trusted]).all():continue
            pp[k]={}
            for j,name in enumerate(p.NAMES):
                m=d.trusted&validmask[:,j]&np.isfinite(v[:,j]);pp[k][name]=b.score(X[m,j],v[m,j])['R2'] if m.sum()>=10 and (X[m,j]>EPS).sum()>=a.min_positive and np.ptp(X[m,j])>EPS else np.nan
        probes.append(pp);geos.append({k:{n:float(np.average([m[n] for w,m in v if np.isfinite(m[n])],weights=[w for w,m in v if np.isfinite(m[n])])) if any(np.isfinite(m[n]) for w,m in v) else np.nan for n in v[0][1]} for k,v in geo_rows.items()})
        if not a.skip_learning:
            lr={}
            for fraction in a.learning_fractions:
                for name in ['baseline','SG/PCA_tuned','SGF/PCA_tuned','SGR/PCA_tuned']:
                    vals=[b.score(d.y[d.trusted],v[name][d.trusted])['R2'] for (fr,re),v in lpred.items() if fr==fraction and name in v and np.isfinite(v[name][d.trusted]).all()]
                    if vals:lr[f'{fraction:g}/{name}']=float(np.mean(vals))
                lr[f'{fraction:g}/n']=float(np.mean(lsizes[fraction]))
            learning.append(lr)
            for name in ['baseline','SG/PCA_tuned','SGF/PCA_tuned','SGR/PCA_tuned']:
                if name in metrics[-1]:assert np.isclose(lr[f'1/{name}'],metrics[-1][name]['R2'])
    keys=set.intersection(*(set(m) for m in metrics));summ={k:{m:p.stat([r[k][m] for r in metrics]) for m in ['R2','MAE','RMSE']} for k in sorted(keys)}
    pairs={}
    for k in keys:
        if k.startswith(('SGF/','SGR/')):
            ref='SG/'+k.split('/',1)[1]
            if ref in keys:pairs[k+' minus '+ref]=(k,ref)
        if k.endswith('/PCA_tuned') or k in ['SGF/PCA/24','SGR/PCA/8']:
            if 'baseline' in keys:pairs[k+' minus baseline']=(k,'baseline')
    delta={k:{m:p.stat([r[u][m]-r[v][m] for r in metrics]) for m in ['R2','MAE']} for k,(u,v) in sorted(pairs.items())}
    def nested(rows):return {k:{n:p.stat([r.get(k,{}).get(n,np.nan) for r in rows]) for n in sorted(set.union(*(set(r.get(k,{})) for r in rows)))} for k in sorted(set.union(*(set(r) for r in rows)))}
    assert hashlib.sha256(np.ascontiguousarray(d.emb).tobytes()).hexdigest()==embed_hash
    return {'metrics':summ,'paired_delta':delta,'chemical_probes':nested(probes),'geometry':nested(geos),'learning_curve':{k:p.stat([r.get(k,np.nan) for r in learning]) for k in sorted(set.union(*(set(r) for r in learning)))} if learning else {},'selected_candidates':{k:dict(v) for k,v in chosen.items() if k in keys and (k.endswith('_tuned') or k=='baseline')},'rank_ranges':{k:[min(v),max(v)] for k,v in dimsets.items()},'checks':{'partition_hashes':hashes,'zero_group_overlap':True,'raw_embedding_sha256_unchanged':embed_hash,'learning_full_matches_baseline':not a.skip_learning}}

def reload_audit(d,other,source,source2):
    assert np.array_equal(d.ids,other.ids) and d.emb.shape==other.emb.shape
    if source.get('checkpoint_sha256')!=source2.get('checkpoint_sha256'):raise ValueError('Reload checkpoint changed')
    x,y=d.emb,other.emb;cos=(x*y).sum(1)/np.maximum(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1),EPS)
    # Same PCA basis for both sets: descriptive figure, never used in CV.
    pc=PCA(n_components=2).fit(x);xx,yy=pc.transform(x),pc.transform(y)
    return {'status':'same_checkpoint_reloaded','max_abs_difference':float(abs(x-y).max()),'relative_frobenius':fnorm(x-y)/max(fnorm(x),EPS),'mean_cosine':float(cos.mean()),'min_cosine':float(cos.min()),'embedding_shape':list(x.shape),'allclose_1e-6':bool(np.allclose(x,y,atol=1e-6,rtol=1e-6))},(xx,yy)

def plot(r,a,path,xy):
    M=r['metrics'];G=r['geometry'];P=r['chemical_probes'];L=r['learning_curve'];D=r['paired_delta'];plt.rcParams.update({'font.size':11,'axes.linewidth':1.15,'axes.labelsize':11,'legend.fontsize':9,'font.family':'DejaVu Sans'})
    fig,axs=plt.subplots(3,4,figsize=(20,13),layout='constrained');ax=axs.ravel()
    def val(k,m='R2'):return M[k][m]
    def curve(axis,keys,lab,c,metric='R2'):
        pairs=[(int(k.rsplit('/',1)[1]),val(k,metric)) for k in keys if k in M]
        if pairs:axis.errorbar([x for x,v in pairs],[v['mean'] for x,v in pairs],yerr=[v['sd'] for x,v in pairs],marker='o',capsize=2,color=c,label=lab)
    def bars(axis,keys,labels=None,metric='R2'):
        kk=[k for k in keys if k in M];labels=labels or keys
        if kk:axis.bar(range(len(kk)),[val(k,metric)['mean'] for k in kk],yerr=[val(k,metric)['sd'] for k in kk],color=[COL[i%6] for i in range(len(kk))],capsize=3);axis.set_xticks(range(len(kk)),[labels[keys.index(k)] for k in kk],rotation=35,ha='right')
    for i,name in enumerate(['S','FG','F','SF']):curve(ax[0],[f'{name}/PCA/{k}' for k in a.dims],name,COL[i])
    for i,name in enumerate(JOINT):
        curve(ax[1],[f'{name}/PCA/{k}' for k in a.dims],name,COL[i]);ax[1].axhline(val(f'{name}/full')['mean'],ls=':',color=COL[i],alpha=.6)
    ax[1].axhline(val('baseline')['mean'],ls='--',color='k',label='FG+S tuned')
    for i in [0,1]:ax[i].set(xlabel='PCA dimension',ylabel='Item OOF R²');ax[i].legend()
    keys=['baseline']+[f'{n}/{s}' for n in JOINT for s in ['full','PCA_tuned']];bars(ax[2],keys,['FG+S']+[f'{n} {s}' for n in JOINT for s in ['full','nested PCA']]);ax[2].set_ylabel('Item OOF R²')
    for i,n in enumerate(['SGF','SGR']):
        ks=[k for k in a.dims if f'{n}/PCA/{k} minus SG/PCA/{k}' in D];ss=[D[f'{n}/PCA/{k} minus SG/PCA/{k}']['R2'] for k in ks];ax[3].errorbar(ks,[s['mean'] for s in ss],yerr=[s['sd'] for s in ss],marker='o',color=COL[i],capsize=2,label=n+' − SG')
    ax[3].axhline(0,color='k',lw=.8);ax[3].set(xlabel='Matched PCA dimension',ylabel='Paired ΔR²');ax[3].legend()
    for i,n in enumerate(JOINT):
        keys=[f'{n}/block/{s}' for s in ['high','middle','low']];valid=[(j,val(k)) for j,k in enumerate(keys) if k in M];ax[4].bar([j+(i-1)*.24 for j,v in valid],[v['mean'] for j,v in valid],width=.23,yerr=[v['sd'] for j,v in valid],capsize=2,color=COL[i],label=n)
    ax[4].set_xticks(range(3),['High','Middle','Low']);ax[4].set_ylabel('Item OOF R²');ax[4].legend()
    for i,n in enumerate(JOINT):
        keys=[f'{n}/PCA_control_tuned',f'{n}/PLS_tuned',f'{n}/RP_tuned'];valid=[(j,val(k)) for j,k in enumerate(keys) if k in M];ax[5].bar([j+(i-1)*.24 for j,v in valid],[v['mean'] for j,v in valid],width=.23,yerr=[v['sd'] for j,v in valid],capsize=2,color=COL[i],label=n)
    ax[5].set_xticks(range(3),['PCA','PLS','Random']);ax[5].set_ylabel('Nested OOF R²');ax[5].legend()
    pk=[k for k in ['SG/full','SGF/full','SGR/full','SG/PCA_tuned','SGF/PCA_tuned','SGR/PCA_tuned','SGF/PCA/8','SGF/PCA/24','SGR/PCA/8','SGR/PCA/24','SGF/block/high','SGF/block/middle','SGF/block/low'] if k in P];pn=[n for n in ['ether','ester','carbonyl','amide','aliphatic_CH2','aromatic_atom_frac','conjugated_bond_frac','backbone_rotatable_frac','tpsa_per_heavy','hbd_per_heavy'] if any(n in P[k] for k in pk)]
    if pk and pn:
        arr=np.array([[P[k].get(n,{}).get('mean') if P[k].get(n,{}).get('mean') is not None else np.nan for n in pn] for k in pk]);im=ax[6].imshow(arr,aspect='auto',vmin=-1,vmax=1,cmap='RdBu_r');ax[6].set_xticks(range(len(pn)),pn,rotation=65,ha='right',fontsize=8);ax[6].set_yticks(range(len(pk)),pk,fontsize=8);fig.colorbar(im,ax=ax[6],shrink=.65,label='Decoding R²')
    kk=[k for k in [f'{n}/{s}' for n in JOINT for s in ['full','PCA_tuned']] if k in G];ax[7].bar(range(len(kk)),[G[k]['top1']['mean'] for k in kk],color=[COL[i%6] for i in range(len(kk))]);ax[7].set_xticks(range(len(kk)),kk,rotation=40,ha='right');ax[7].set_ylabel('Nearest property gap');t=ax[7].twinx();t.plot(range(len(kk)),[G[k]['cliff']['mean'] for k in kk],color='#B75C61',marker='o');t.set_ylabel('Cliff fraction')
    kk=[k for k in ['raw_to_S_PCA','raw_to_SG','raw_to_SGF','raw_to_SGF_compact'] if k in G];
    for i,n in enumerate(['distance_rho','overlap']):ax[8].bar(np.arange(len(kk))+(i-.5)*.34,[G[k][n]['mean'] for k in kk],width=.34,color=COL[i],label=n,yerr=[G[k][n]['sd'] for k in kk],capsize=2)
    ax[8].set_xticks(range(len(kk)),[k.replace('raw_to_','') for k in kk],rotation=30,ha='right');ax[8].set_ylabel('Raw embedding geometry agreement');ax[8].legend()
    for i,n in enumerate(['baseline','SG/PCA_tuned','SGF/PCA_tuned','SGR/PCA_tuned']):
        rows=[(L[f'{fr:g}/n']['mean'],L[f'{fr:g}/{n}']) for fr in a.learning_fractions if f'{fr:g}/{n}' in L]
        if rows:ax[9].errorbar([x for x,v in rows],[v['mean'] for x,v in rows],yerr=[v['sd'] for x,v in rows],marker='o',capsize=2,color=COL[i],label=n)
    if L:ax[9].legend();ax[9].set(xlabel='Training Items',ylabel='Item OOF R²')
    else:ax[9].text(.5,.5,'Learning curve skipped',transform=ax[9].transAxes,ha='center')
    for i,n in enumerate(JOINT):
        c=r['selected_candidates'].get(n+'/PCA_tuned',{});freq=[c.get(f'{n}/PCA/{k}',0) for k in a.dims];ax[10].plot(a.dims,freq,marker='o',color=COL[i],label=n)
    ax[10].set(xlabel='Dimension chosen in inner CV',ylabel='Outer-fold count');ax[10].legend()
    if xy is not None:
        x,y=xy;ax[11].scatter(x[:,0],x[:,1],s=24,facecolors='none',edgecolors=COL[0],label='Before task');ax[11].scatter(y[:,0],y[:,1],s=7,color=COL[1],label='Reload after task');ax[11].set(xlabel='Common reference PC1',ylabel='Common reference PC2');ax[11].legend();ax[11].text(.02,.02,'Same checkpoint; no fine-tuning\nmax |Δ| = %.2g'%r['encoder_reload']['max_abs_difference'],transform=ax[11].transAxes,fontsize=9)
    else:ax[11].text(.5,.5,'Reload not run\nNo encoder fine-tuning in pipeline',ha='center',va='center',transform=ax[11].transAxes)
    titles=['Single-view compression','Matched joint compression','Nested dimension selection','Conditional FTIR gain','Equal-size PC blocks','Compression controls','Held-out chemical probing','Compact property geometry','Raw vs task geometry','Grouped learning curves','Nested dimension frequency','Frozen checkpoint reload']
    for i,z in enumerate(ax):z.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='bold');z.spines[['top','right']].set_visible(False);z.grid(axis='y',alpha=.12) if i!=6 else None;z.set_axisbelow(True)
    fig.suptitle('4_latent_5a_2 | CO2 | Compact latent geometry audit\nD4 matched | A+B test | nested group CV | frozen encoder (no fine-tuning)'+(' | SYNTHETIC' if a.self_test else ''),fontsize=19,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','base4b52');p=load(root/'4_latent_5a_chemical_latent_probing.py','probe5a52');q=load(root/'4_latent_5a_1_chemically_anchored_alignment.py','anchor5a152')
    ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    if not ap.exists() and not a.audit_json:ap=root/ap.name
    a.audit_json=str(ap)
    if a.self_test:a.seeds=[40,42];a.folds=3;a.inner_folds=2;a.mapping_folds=2;a.poly_dim=5;a.ftir_dim=5;a.dims=[2,4,6,8];a.control_dims=[2,4];a.block_dim=2;a.alphas=[.1,1];a.gammas=[.5,1];a.fg_weights=[.1,.25];a.min_positive=2;a.learning_fractions=[.5,1.];a.dpi=100;a.threads=2
    with threadpool_limits(limits=a.threads):
        if a.self_test:d,X=p.self_data(b,a);source={'synthetic':True}
        else:d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids)
        r=run(b,p,q,d,X,a);xy=None
        if a.self_test:other,_=p.self_data(b,a);r['encoder_reload'],xy=reload_audit(d,other,source,source);r['encoder_reload']['status']='synthetic_repeat_not_real_checkpoint'
        elif not a.skip_reload:
            other,_,src2=b.read(a,root);r['encoder_reload'],xy=reload_audit(d,other,source,src2)
        else:r['encoder_reload']={'status':'skipped'}
    r.update(config=vars(a),source=source,coverage={'items':len(d.ids),'spectra':len(d.raw),'groups':len(np.unique(d.groups)),'AB':int(d.trusted.sum())},protocol={'geometry':'S tau0; F tau1; FG standardized; median distance normalize each block. SG .6/.4, SGF and SGR .45/.30/.25. SG relative S:FG same as triple. Baseline exact existing FG+S nested weight grid. PCA/rank choices inner only for tuned; fixed outer dimension curves exploratory. PLS supervised training y; random orthogonal projection one realization per fold; panel f uses common control-dims for PCA, PLS and RP (rank availability may differ). Fixed matched dimensions in JSON. Full PCA sweep uses separate broader grid.','residual':'Previous ridge crossfit in parent training PCA frame; no outer y usage. Limited mapping model, not PID.','probes':'Ridge fixed alpha, rare/constant training descriptor masks, pooled OOF on A+B. Diagnostic only; no probe-based feature selection.','encoder':'Raw embeddings loaded before task; checksum before/after KRR; reload same checkpoint and identical structures. Common PCA visualization descriptive only. Geometry after fold PCA/fusion compared on held-out to train distances. No encoder optimization or source task forgetting test.','limits':'Repeated seeds dependent; fixed historical cohort, not external test. C may train; source chemistry repairs provisional. Different dimension eligibility based on numerical train rank; only full OOF metrics retained. PCA not physical descriptor proof.'})
    ref=root/'4_latent_5a_1_outputs/4_latent_5a_1_co2_chemically_anchored_alignment.json'
    if not ref.exists():ref=root/ref.name
    if ref.exists() and not a.self_test:
        old=json.loads(ref.read_text());hh=old['checks']['partition_hashes'];matches={s:hh[s]==v for s,v in r['checks']['partition_hashes'].items() if s in hh};r['reference_check']={'matches':matches,'previous_baseline_R2':old['metrics']['FG+S']['R2']['mean']};
        if matches and not all(matches.values()):raise ValueError('Previous split hash mismatch')
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_5a_2_self_test_outputs' if a.self_test else '4_latent_5a_2_outputs');out.mkdir(parents=True,exist_ok=True);plot(r,a,out/(STEM+'.png'),xy);j=out/(STEM+'.json');j.write_text(json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False),encoding='utf-8');print(f'[done] {j} ({j.stat().st_size/1024:.1f} KiB)',flush=True)
if __name__=='__main__':main()
