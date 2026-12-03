#!/usr/bin/env python3
"""12b | Variance versus property relevance in frozen polymer embeddings.
Place beside 4_latent_11d_matched_polymer_property_delta_learning.py.
Requires real matching 11c/11d JSON and historical checkpoint/loader files.
No neural training, no test-fitted transforms. One PNG and compact JSON.
"""
from __future__ import annotations
import argparse, json, sys, importlib.util, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from sklearn.cross_decomposition import PLSRegression
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_12b_variance_property_relevance_audit'
UP='4_latent_11d_matched_polymer_property_delta_learning'
EPS=1e-12
ALPHAS=(.01,.1,1.,10.,100.)
COL=['#527da6','#238776','#b28b49','#85769f','#ac6261']

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','reference-11c','reference-11d','input-dir','checkpoint','audit-json','output-dir'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--band-width',type=int,default=8);p.add_argument('--ranks',nargs='+',type=int,default=[1,2,4,8,16,24,32,48,64]);p.add_argument('--probe-alpha',type=float,default=1.);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dpi',type=int,default=300);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    a.ranks=sorted(set(a.ranks));a.cached_geometry=False;a.grade_a_only=False
    if a.folds<3 or a.inner_folds<2 or min(a.ranks+[a.band_width,a.threads,a.bootstrap,a.dpi])<1 or a.probe_alpha<=0 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid configuration')
    return a

def load(p):
    s=importlib.util.spec_from_file_location('up11d12b',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m

def plain(x):
    if isinstance(x,np.ndarray):return plain(x.tolist())
    if isinstance(x,np.generic):return plain(x.item())
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    if isinstance(x,float):return round(x,8) if np.isfinite(x) else None
    return x

def rms(x):return max(float(np.sqrt(np.mean(np.sum(x*x,axis=1)))),EPS)

def center(x,z,delta):
    mu=np.zeros(x.shape[1]) if delta else x.mean(0)
    return x-mu,z-mu,mu

def ridge(x,z,y,al,delta):
    x,z,_=center(x,z,delta);mu=0. if delta else y.mean();sc=rms(x);x=x/sc;z=z/sc
    if x.shape[1]>len(x):w=x.T@np.linalg.solve(x@x.T+al*np.eye(len(x)),y-mu)
    else:w=np.linalg.solve(x.T@x+al*np.eye(x.shape[1]),x.T@(y-mu))
    return z@w+mu

def prep_target(X,t,v):
    # Impute only from training nodes; discard unavailable/constant columns.
    x=X[t].copy();z=X[v].copy();x[~np.isfinite(x)]=np.nan;z[~np.isfinite(z)]=np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(x,axis=0)
    keep=np.isfinite(med);ids=np.flatnonzero(keep);x=x[:,keep];z=z[:,keep];med=med[keep];x=np.where(np.isfinite(x),x,med);z=np.where(np.isfinite(z),z,med)
    good=np.std(x,axis=0)>1e-10;return x[:,good],z[:,good],ids[good]

def synthetic(a,u):
    rng=np.random.default_rng(1202);n=84;h=rng.normal(size=(n,36));h[:,0:8]*=8;h[:,8:16]*=3;h[:,24:]*=.2
    y=2.5*h[:,26]+1.6*h[:,30]+.15*rng.normal(size=n);C=np.c_[h[:,:8],h[:,26],h[:,30]]+.1*rng.normal(size=(n,10));grid=np.linspace(600,3600,151);F=h[:,[0,4,26,30]]@rng.normal(size=(4,len(grid)))+.2*rng.normal(size=(n,len(grid)));g=np.arange(n);E=np.array([(i,j) for i in range(n) for j in range(i+1,min(i+5,n))]);cells=[]
    for seed in a.seeds:
        cs,_=u.split_edges(E,a.folds,seed)
        for i,(tr,te,c) in enumerate(cs):cells.append({'seed':seed,'cell':c,'train_pairs':tr,'test_pairs':te,'inner_pairs':[{'train':x,'validation':z} for x,z in u.inner_splits(E,tr,a.inner_folds,seed*1000+i)]})
    return C,h,F,y,g,grid,E,cells,{'source_mode':'synthetic planted low-variance signal'},[f'concept_{i}' for i in range(C.shape[1])]

def read(a,root,u):
    C,S,F,D,y,g,grid,pairs,source=u.read_inputs(a,root)
    p=u.locate(root,a.reference_11d,'4_latent_11d_outputs',UP+'.json');j=json.loads(p.read_text(encoding='utf-8-sig'));E=np.array([[q['i'],q['j']] for q in pairs],int)
    assert j['stage']==UP and j['source']['sha256']==source['sha256'] and j['source']['source_mode']=='native pretrained S reload'
    assert g.tolist()==j['group_ids'] and np.array_equal(E,np.array([[q['i'],q['j']] for q in j['pairs']]))
    np.testing.assert_allclose(y[E[:,1]]-y[E[:,0]],j['observed_delta'],atol=3e-7,rtol=0)
    cells=[q for q in j['outer_cells'] if q['seed'] in a.seeds];assert set(a.seeds)==set(q['seed'] for q in cells)
    source['11d_sha256']=u.hashfile(p)
    # Read names only if an explicit length-matched string list is present.
    raw=json.loads(Path(source['reference_11c']).read_text(encoding='utf-8-sig'));names=None
    for k in ('rdkit_descriptor_names','rdkit_raw_descriptor_names','rdkit_feature_names','rdkit_names','chemical_descriptor_names','descriptor_names','chem_names','C_names','rdkit_columns'):
        v=raw.get(k)
        if isinstance(v,list) and len(v)==C.shape[1] and all(isinstance(s,str) for s in v):names=v;break
    source['chemical_names_available']=names is not None
    if names is None:names=[f'RDKit column {i}' for i in range(C.shape[1])]
    return C,S,F,y,g,grid,E,cells,source,names

def splits(a,y,E,cells,delta):
    if delta:
        for c in cells:
            tr=np.asarray(c['train_pairs'],int);te=np.asarray(c['test_pairs'],int);inn=[(np.asarray(v['train'],int),np.asarray(v['validation'],int)) for v in c['inner_pairs']]
            yield c['seed'],c['cell'],tr,te,inn
    else:
        for seed in a.seeds:
            for i,(tr,te) in enumerate(KFold(a.folds,shuffle=True,random_state=seed).split(y)):
                inn=[(tr[t],tr[v]) for t,v in KFold(a.inner_folds,shuffle=True,random_state=seed*1000+i).split(tr)]
                yield seed,i,tr,te,inn

def nodes(tr,te,E,delta):
    t=np.unique(E[tr]) if delta else tr;v=np.unique(E[te]) if delta else te
    assert len(np.intersect1d(t,v))==0
    return t,v

def obs(x,idx,n,E,delta):
    if not delta:return x
    e=np.searchsorted(n,E[idx]);assert np.array_equal(n[e],E[idx]);return x[e[:,1]]-x[e[:,0]]

def fold(S,C,F,y,E,tr,te,delta,a,seed,diagnostic):
    t,v=nodes(tr,te,E,delta);sx=S[t];sv=S[v];mu=sx.mean(0);sx=sx-mu;sv=sv-mu
    _,sing,V=np.linalg.svd(sx,full_matrices=False);rank=int(np.sum(sing>max(sing[0]*1e-8,1e-10)))
    if rank<3:raise ValueError('At least 3 effective PCA directions required')
    B=V[:rank].T;ev=sing[:rank]**2;ev=ev/ev.sum();pt=sx@B;pv=sv@B
    def convert(x,z):return obs(x,tr,t,E,delta),obs(z,te,v,E,delta)
    nt,nv=convert(sx,sv);P,Q=convert(pt,pv);yy=y[E[:,1]]-y[E[:,0]] if delta else y;yt=yy[tr];yv=yy[te]
    out={'Native':(nt,nv),'PCA_all':(P,Q)};sd=np.sqrt(np.mean(pt**2,0));out['Whiten_all']=(P/sd,Q/sd)
    k=min(a.band_width,rank//3);mid=(rank-k)//2;bands={'High':np.arange(k),'Middle':np.arange(mid,mid+k),'Low':np.arange(rank-k,rank)}
    def sub(ii):return P[:,ii],Q[:,ii]
    for name,ix in bands.items():out[name]=sub(ix);out['Drop_'+name]=sub(np.setdiff1d(np.arange(rank),ix))
    out['High+Middle']=sub(np.r_[bands['High'],bands['Middle']]);out['High+Low']=sub(np.r_[bands['High'],bands['Low']]);rng=np.random.default_rng(seed);rnd=rng.choice(np.setdiff1d(np.arange(rank),bands['High']),k,replace=False);out['High+RandomBand']=sub(np.r_[bands['High'],rnd])
    for k0 in a.ranks:
        kk=min(k0,rank);out[f'PCA{k0}']=sub(np.arange(kk))
        # Matched-dimension isotropic random orthonormal projection in train PCA span.
        R=np.linalg.qr(rng.normal(size=(rank,kk)))[0];out[f'Random{k0}']=(P@R,Q@R)
        # No intercept in delta: sign augmentation gives zero-mean training pairs.
        x=P if not delta else np.r_[P,-P];y0=yt if not delta else np.r_[yt,-yt];kpls=min(kk,len(x)-1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning);model=PLSRegression(n_components=kpls,scale=False,max_iter=500).fit(x,y0)
        rot=model.x_rotations_;out[f'PLS{k0}']=(P@rot,Q@rot)
    ct,cv,ci=prep_target(C,t,v);ft,fv,fi=prep_target(F,t,v)
    # C z-scored per descriptor; F PCA24 benchmark preserves intensity covariance.
    cstd=ct.std(0);out['RDKit']=convert((ct-ct.mean(0))/cstd,(cv-ct.mean(0))/cstd)
    fs=ft-ft.mean(0);fs2=fv-ft.mean(0);_,ss,fb=np.linalg.svd(fs,full_matrices=False);fk=min(24,int(np.sum(ss>max(ss[0]*1e-8,1e-10))));out['FTIR24']=convert(fs@fb[:fk].T,fs2@fb[:fk].T)
    if not diagnostic:return out,None
    # Single-PC fixed-alpha probe. Every PC is scaled using its own training RMS.
    # Vectorized individual one-dimensional Ridge (not multivariate coefficients).
    X,Z,_=center(P,Q,delta);xm=np.sqrt(np.mean(X**2,0));valid=xm>1e-10;X=X/np.where(valid,xm,1);Z=Z/np.where(valid,xm,1);den=(X*X).sum(0)+a.probe_alpha
    def probe(A,T):
        mt=np.zeros(A.shape[1]) if delta else A.mean(0);A=A-mt;T=T-mt
        coef=(X.T@A)/den[:,None];sse=(T*T).sum(0)[None,:]-2*coef*(Z.T@T)+(Z*Z).sum(0)[:,None]*coef**2
        return np.maximum(sse,0),(T*T).sum(0),coef
    ps,pd,_=probe(yt[:,None],yv[:,None]);cs,cd,_=probe(*convert(ct,cv));ss,sd0,coef=probe(*convert(ft,fv));
    # Standardize chemistry target error by train-target dispersion for comparable concepts.
    at,_=convert(ct,cv);am=at-at.mean(0) if not delta else at;scale=np.mean(am**2,0);ok=scale>1e-12
    cse=np.full((rank,C.shape[1]),np.nan);cbase=np.full(C.shape[1],np.nan);cse[:,ci[ok]]=cs[:,ok]/scale[ok];cbase[ci[ok]]=cd[ok]/scale[ok]
    # Raw-grid FTIR decoder response d(estimated FTIR)/d(standardized PC).
    # Squared unit response is orientation-invariant; not a property coefficient/causal peak.
    maps=np.zeros((rank,F.shape[1]));norm=(coef**2).sum(1);maps[:,fi]=coef**2/np.maximum(norm[:,None],EPS)
    info={'rank':rank,'ev':ev,'property_sse':ps[:,0],'property_base':float(pd[0]),'chem_sse':cse,'chem_base':cbase,'ftir_sse':ss.sum(1),'ftir_base':float(sd0.sum()),'maps':maps,'n_test':len(te),'valid':valid,'bands':{k0:[int(i)+1 for i in ix] for k0,ix in bands.items()}}
    return out,info

def audit(S,C,F,y,g,grid,E,cells,a,delta):
    label='delta' if delta else 'absolute';target=y[E[:,1]]-y[E[:,0]] if delta else y;n=len(target);ns=len(a.seeds);pred={};base=np.full((ns,n),np.nan);coverage=np.zeros((ns,n),int);records=[];pc=[]
    for num,(seed,cell,tr,te,inn) in enumerate(splits(a,y,E,cells,delta)):
        si=a.seeds.index(seed);nodes(tr,te,E,delta);loss={}
        for ii,(it,iv) in enumerate(inn):
            assert np.isin(it,tr).all() and np.isin(iv,tr).all();nodes(it,iv,E,delta)
            rep,_=fold(S,C,F,y,E,it,iv,delta,a,seed*10000+num*101+ii,False)
            for key,(x,z) in rep.items():
                if key not in loss:loss[key]=np.zeros(len(ALPHAS))
                for j,al in enumerate(ALPHAS):loss[key][j]+=np.sum((ridge(x,z,target[it],al,delta)-target[iv])**2)
        rep,info=fold(S,C,F,y,E,tr,te,delta,a,seed*10000+num*101+99,True);pc.append(info);chosen={};dims={}
        for key,(x,z) in rep.items():
            al=ALPHAS[int(np.argmin(loss[key]))];chosen[key]=al;dims[key]=x.shape[1]
            if key not in pred:pred[key]=np.full((ns,n),np.nan)
            pred[key][si,te]=ridge(x,z,target[tr],al,delta)
        base[si,te]=0 if delta else target[tr].mean();coverage[si,te]+=1;records.append({'seed':seed,'cell':cell,'n_train':len(tr),'n_test':len(te),'rank':info['rank'],'bands':info['bands'],'alpha':chosen,'dimensions':dims})
        if (num+1)%5==0:print(f'[12b {label}] {num+1} outer cells complete',flush=True)
    assert np.all(coverage==1) and all(np.isfinite(p).all() for p in pred.values())
    den=(target-base)**2;errors={k:(target-p)**2 for k,p in pred.items()};metrics={}
    for key,p in pred.items():
        sse=errors[key].sum(1);skill=1-sse/np.maximum(den.sum(1),EPS);r2=1-sse/max(((target-target.mean())**2).sum(),EPS)
        metrics[key]={'skill':float(skill.mean()),'skill_by_seed':skill,'R2':float(r2.mean()),'MAE':float(np.abs(p-target).mean()),'direction_accuracy':float(np.mean(np.sign(p[:,np.abs(target)>1e-10])==np.sign(target[np.abs(target)>1e-10]))) if delta and np.any(np.abs(target)>1e-10) else None}
    # Paired fixed-OOF bootstrap; seed averaging, groups/edge endpoints resampled, no refits.
    rng=np.random.default_rng(1202);unique=np.unique(E) if delta else np.arange(n);w=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=a.bootstrap)
    if delta:
        ix=np.searchsorted(unique,E);w=w[:,ix[:,0]]*w[:,ix[:,1]]
    denom=w@den.mean(0);gains={};comparisons=[('High+Low','High'),('High+Low','High+RandomBand'),('High+Middle','High'),('PCA_all','Drop_Low'),('PCA_all','Drop_High'),('Whiten_all','PCA_all')]+[(f'PLS{k}',f'PCA{k}') for k in a.ranks]+[(f'PLS{k}',f'Random{k}') for k in a.ranks]
    for k,b in comparisons:
        d=(errors[b]-errors[k]).mean(0);q=(w@d)/np.where(denom>EPS,denom,np.nan);gains[k+' - '+b]={'gain':float(d.sum()/max(den.mean(0).sum(),EPS)),'CI95':np.nanpercentile(q,[2.5,97.5])}
    # Aggregate rank-index diagnostics only on folds with that PC available; rank index is NOT axis identity.
    R=max(z['rank'] for z in pc);m=C.shape[1];nw=F.shape[1];ev=np.full(R,np.nan);prop=np.full(R,np.nan);chem=np.full((R,m),np.nan);ftir=np.full(R,np.nan);maps=np.zeros((R,nw));support=np.zeros(R,int);observations=np.zeros(R,int);prop_base=np.zeros(R);prop_sse=np.zeros(R);spec_base=np.zeros(R);spec_sse=np.zeros(R)
    for i in range(R):
        rows=[z for z in pc if z['rank']>i and z['valid'][i]];support[i]=len(rows);observations[i]=sum(z['n_test'] for z in rows)
        if not rows:continue
        ww=np.array([z['n_test'] for z in rows]);ev[i]=np.average([z['ev'][i] for z in rows],weights=ww);prop_base[i]=sum(z['property_base'] for z in rows);prop_sse[i]=sum(z['property_sse'][i] for z in rows);spec_base[i]=sum(z['ftir_base'] for z in rows);spec_sse[i]=sum(z['ftir_sse'][i] for z in rows);prop[i]=1-prop_sse[i]/max(prop_base[i],EPS);ftir[i]=1-spec_sse[i]/max(spec_base[i],EPS)
        b=np.nansum([z['chem_base'] for z in rows],0);s=np.nansum([z['chem_sse'][i] for z in rows],0);chem[i]=np.where(b>EPS,1-s/np.maximum(b,EPS),np.nan);maps[i]=np.average([z['maps'][i] for z in rows],axis=0,weights=ww)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);macro=np.nanmean(chem,axis=1)
    common=(support==len(pc)) & np.isfinite(prop);rho=float(spearmanr(ev[common],prop[common]).statistic) if common.sum()>2 else np.nan
    # Pick rank blocks by design, not by test performance, for FTIR response summary.
    B=min(a.band_width,max(1,int(common.sum())//3));r=int(common.sum());bands={'High':np.arange(B),'Middle':np.arange((r-B)//2,(r-B)//2+B),'Low':np.arange(r-B,r)};mapsum={k:maps[ix].mean(0) for k,ix in bands.items()}
    return {'task':label,'observed':target,'baseline':base,'predictions':pred,'metrics':metrics,'paired_gains':gains,'cells':records,'PC':{'index':np.arange(1,R+1),'explained_variance_ratio':ev,'property_skill':prop,'chemistry_macro_skill':macro,'chemistry_skill_by_concept':chem,'FTIR_skill':ftir,'FTIR_squared_unit_response':maps,'FTIR_band_response':mapsum,'response_band_PC_indices':{k:ix+1 for k,ix in bands.items()},'support_cells':support,'support_observations':observations,'n_cells':len(pc),'variance_property_spearman_common_support':rho,'property_sse':prop_sse,'property_baseline_sse':prop_base,'FTIR_sse':spec_sse,'FTIR_baseline_sse':spec_base},'checks':{'all_once_per_seed':True,'endpoint_or_group_disjoint':True,'inner_subset_outer_train':True,'finite_predictions':True}}

def plot(r,path,a):
    fig,axs=plt.subplots(4,3,figsize=(19,16),layout='constrained');ax=axs.ravel();fig.suptitle('4_latent_12b | Variance–property relevance in frozen Transformer'+(' | SYNTHETIC' if a.self_test else ''),fontsize=19,fontweight='bold')
    tasks=[r['absolute'],r['delta']];names=['Absolute log₁₀ P','Matched Δlog₁₀ P'];grid=np.asarray(r['spectral_grid'])
    def title(i,s):ax[i].set_title(chr(97+i)+'  '+s,loc='left',fontweight='bold')
    for j,t in enumerate(tasks):
        p=t['PC'];x=p['index'];full=p['support_cells']==p['n_cells'];lab=names[j];i=j
        title(i,lab+' | variance & property');a0=ax[i];a1=a0.twinx();a0.bar(x,p['explained_variance_ratio']*100,color='.68',width=.8,label='Variance');a1.plot(x,p['property_skill'],color=COL[1],lw=1.5,label='Single-PC skill');a1.axhline(0,color='.45',lw=.6);a0.set(xlabel='Fold-local PC rank',ylabel='Explained variance (%)');a1.set_ylabel('Held-out skill',color=COL[1]);a0.legend(loc='upper right',fontsize=8);a1.legend(loc='center right',fontsize=8)
        if np.any(~full):a0.axvspan(x[~full][0]-.5,x[-1]+.5,color='.5',alpha=.08,label='Partial support')
        a0.text(.98,.04,f"Common-support ρ = {p['variance_property_spearman_common_support']:.2f}",transform=a0.transAxes,ha='right',fontsize=8)
        i=3+j;title(i,lab+' | semantic & spectral probes');ax[i].plot(x,p['chemistry_macro_skill'],label='RDKit concepts (macro)',color=COL[0]);ax[i].plot(x,p['FTIR_skill'],label='FTIR raw-grid recovery',color=COL[2]);ax[i].plot(x,p['property_skill'],label='CO₂',color=COL[1],alpha=.75);ax[i].axhline(0,color='.5',lw=.6);ax[i].legend(fontsize=8);ax[i].set(xlabel='PC rank',ylabel='Held-out skill')
        if np.any(~full):ax[i].axvspan(x[~full][0]-.5,x[-1]+.5,color='.5',alpha=.08)
        i=6+j;title(i,lab+' | cumulative & supervised extraction');m=t['metrics'];ranks=a.ranks
        for k,c in zip(['PCA','PLS','Random'],COL):ax[i].plot(ranks,[m[f'{k}{q}']['skill'] for q in ranks],'o-',label=k,color=c,ms=4)
        for k,c in [('Native','.4'),('RDKit',COL[3]),('FTIR24',COL[2])]:ax[i].axhline(m[k]['skill'],ls='--',color=c,label=k,lw=1)
        ax[i].set(xlabel='Requested dimensions (clipped by train rank)',ylabel='Nested OOF skill');ax[i].legend(fontsize=8,ncol=2);ax[i].axhline(0,lw=.5,color='.5')
        i=9+j;title(i,lab+' | conditional contributions');pairs=['High+Low - High','High+Low - High+RandomBand','High+Middle - High','PCA_all - Drop_Low','PCA_all - Drop_High','Whiten_all - PCA_all'];gg=t['paired_gains'];
        for k,key in enumerate(pairs):v=gg[key];lo,hi=v['CI95'];ax[i].plot([lo,hi],[k,k],color=COL[1]);ax[i].plot(v['gain'],k,'o',color=COL[1],ms=4)
        ax[i].set_yticks(range(len(pairs)),[s.replace(' - ',' − ') for s in pairs],fontsize=8);ax[i].invert_yaxis();ax[i].axvline(0,color='.5',lw=.7);ax[i].set_xlabel('Paired skill gain (fixed OOF 95% CI)')
    title(2,'Equal-width rank bands');keys=['High','Middle','Low','PCA_all','Whiten_all','Native'];x=np.arange(len(keys));
    for j,t in enumerate(tasks):ax[2].bar(x+(j-.5)*.35,[t['metrics'][k]['skill'] for k in keys],.35,label=names[j],color=COL[j]);
    ax[2].set_xticks(x,keys,rotation=30,ha='right');ax[2].axhline(0,color='.5',lw=.6);ax[2].set_ylabel('Nested OOF skill');ax[2].legend(fontsize=8)
    title(5,'Chemical concepts | absolute PCs');p=tasks[0]['PC'];mat=p['chemistry_skill_by_concept'];score=np.nanmax(np.where(np.isfinite(mat),mat,-np.inf),axis=0);order=np.argsort(score)[::-1][:min(15,len(score))];im=ax[5].imshow(mat[:,order].T,aspect='auto',cmap='RdBu_r',vmin=-.5,vmax=1,extent=[.5,mat.shape[0]+.5,len(order)-.5,-.5]);ax[5].set_yticks(range(len(order)),[r['chemical_names'][k][:28] for k in order],fontsize=7);ax[5].set_xlabel('PC rank');fig.colorbar(im,ax=ax[5],fraction=.04,label='Skill (display clipped)')
    title(8,'FTIR response by PC rank bands');
    for k,c in zip(['High','Middle','Low'],COL):ax[8].plot(grid,tasks[0]['PC']['FTIR_band_response'][k],label=k,color=c,lw=1)
    ax[8].invert_xaxis();ax[8].set(xlabel='Wavenumber (cm⁻¹)',ylabel='Mean squared unit response');ax[8].legend(fontsize=8);ax[8].text(.03,.04,'Decoder response; not causal peak attribution',transform=ax[8].transAxes,fontsize=8)
    title(11,'Protocol & numerical support');ax[11].axis('off');lines=[f"Groups: {len(r['group_ids'])} | Native dim: {r['native_dim']}",f"Matched pairs: {len(r['pairs'])} | Seeds: {a.seeds}",f"Outer absolute / delta cells: {len(tasks[0]['cells'])} / {len(tasks[1]['cells'])}",f"Effective rank absolute: {min(c['rank'] for c in tasks[0]['cells'])}–{max(c['rank'] for c in tasks[0]['cells'])}",f"Effective rank delta: {min(c['rank'] for c in tasks[1]['cells'])}–{max(c['rank'] for c in tasks[1]['cells'])}",'All PCA / PLS / scaling train-only','Nested Ridge alpha; fixed single-PC probe','Gray region: incomplete PC support','PC rank ≠ shared physical axis','Absolute: training mean; delta: zero baseline','No fine-tuning; no test-set feature selection','Fixed OOF bootstrap; exploratory intervals'];ax[11].text(.02,.98,'\n'.join(lines),transform=ax[11].transAxes,va='top',fontsize=10,linespacing=1.5)
    fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_12b_self_test_outputs' if a.self_test else '4_latent_12b_outputs');out.mkdir(parents=True,exist_ok=True);u=load(root/(UP+'.py'))
    with threadpool_limits(limits=a.threads):
        C,S,F,y,g,grid,E,cells,source,names=synthetic(a,u) if a.self_test else read(a,root,u)
        C,S,F,y=np.asarray(C,float),np.asarray(S,float),np.asarray(F,float),np.asarray(y,float)
        assert len(g)==len(y)==len(S)==len(C)==len(F) and len(grid)==F.shape[1] and np.isfinite(S).all() and np.isfinite(y).all()
        print(f'[12b] {len(g)} groups | native dimension {S.shape[1]} | {len(E)} pairs | {source["source_mode"]}',flush=True)
        r={'stage':STAGE,'revision':'v1.0','config':vars(a),'source':source,'group_ids':g,'pairs':E,'spectral_grid':grid,'native_dim':S.shape[1],'chemical_names':names,'absolute':audit(S,C,F,y,g,grid,E,cells,a,False),'delta':audit(S,C,F,y,g,grid,E,cells,a,True),'protocol':{'inputs':'Original native embeddings reloaded and checked against 11c distances by 11d; no weight updates. 11c group raw descriptors and measured spectra, nominal group pairing.','splits':'Absolute: one row per group, seeded KFold. Delta: exact 11d outer and inner endpoint-disjoint cells; signed B-A, no intercept. All preprocessing fitted independently per inner/outer training partition.','rank':'Centered training-node SVD, relative singular cutoff 1e-8. Report all supported outer PCs; rank index is not a common direction. High/middle/low equal width=min(requested band width, effective rank//3) per fit; no test-selected PCs. Requested cumulative dimensions clipped to local effective rank, actual dimensions stored.','prediction':'Nested Ridge with common alpha grid, train block RMS scaling. PCA_all and Native should agree up to numerical precision. PLS fitted to training target (sign augmentation for delta) and applied with fixed rotations; random orthonormal projection within same train PCA span. All representations evaluated with Ridge. Single-PC property/chemistry/FTIR probes are fixed-alpha, train scalar RMS standardized.','metrics':'Skill relative to training mean for absolute, zero for delta. R2 separately conventional pooled OOF per seed; delta R2 depends on edge orientation. Per-PC pooled SSE/denominator across supported folds; per-concept standardized by training target variance, macro across supported concepts; FTIR skill pooled raw intensity energy, not normalized equally across wavelengths.','spectroscopy':'Each PC predicts original measured FTIR grid through a linear decoder. Squared unit coefficient response pooled over held-out support, insensitive to PC sign. These are direct raw-grid decoder responses (equivalent to a back-projected linear translator without FTIR PCA), not CO2 sensitivity, reconstructed physical spectra, or causal assignments. Aggregate response bands use common outer rank support, not same as cell-local prediction bands.','uncertainty':'Paired fixed OOF group bootstrap or endpoint multiplicity-product bootstrap, seed-averaged losses; no refit or multiple comparison correction. Exploratory.','limits':'Small reused cohort; fold-local PC rank is not physical identity. Low variance signal can be noisy; whitening can amplify noise. No demonstration of missing information or independent sample-state/causal attribution. RDKit fallback labels are unnamed column indices if metadata lacks names.'}}
        # Keep plot data; compact if unusually many original wavenumbers by omitting full per-PC spectral response matrix, preserving plotted band response.
        def serialize():return json.dumps(plain(r),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
        payload=serialize()
        if len(payload)>=10_000_000:
            for task in ('absolute','delta'):r[task]['PC'].pop('FTIR_squared_unit_response',None)
            r['protocol']['json_compaction']='Omitted unplotted per-PC raw-grid response matrix; retained plotted band profiles and metrics.';payload=serialize()
        if len(payload)>=10_000_000:raise ValueError(f'JSON {len(payload)} exceeds 10 MB; reduce seeds or ranks')
        png=out/(STAGE+'.png');path=out/(STAGE+'.json');plot(r,png,a);path.write_bytes(payload);print(f'[done] {png}\n[done] {path} ({len(payload)/1e6:.3f} MB)',flush=True)
if __name__=='__main__':main()
