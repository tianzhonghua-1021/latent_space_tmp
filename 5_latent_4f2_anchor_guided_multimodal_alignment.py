#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 4f: fold-local spectral anchor experiments. Requires unchanged Stage 3e."""
from __future__ import annotations
import argparse, importlib.util, itertools, json, warnings
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, cdist
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PARENT='5_latent_3e_property_aligned_latent_manifold.py'
COL=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#8491B4']; EPS=1e-12
BANDS=[(1120,1200),(1740,1800),(3200,3400)]; BL=['1120-1200','1740-1800','3200-3400','Joint']
SRC=['RDKit','Polymer','Chain']; COMB=[(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]
CN=['+'.join(SRC[i] for i in c) for c in COMB]

def parent():
    p=Path(__file__).resolve().with_name(PARENT)
    s=importlib.util.spec_from_file_location('stage3e',p);e=importlib.util.module_from_spec(s);s.loader.exec_module(e);return e

def args(e):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--input-1a',type=Path);p.add_argument('--input-3a',type=Path);p.add_argument('--out-dir',type=Path)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=e.SEEDS);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--alphas',nargs='+',type=float,default=e.ALPHAS);p.add_argument('--translator-alphas',nargs='+',type=float,default=[.01,.1,1.,10.]);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--scaling-mode',choices=['stable','original'],default='stable');p.add_argument('--scale-floor-relative',type=float,default=.001);p.add_argument('--z-limit',type=float,default=5.);p.add_argument('--plot-dpi',type=int,default=600);p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--reference-4e',type=Path);p.add_argument('--replot-json',type=Path)
    a=p.parse_args();a.root=a.root.resolve();a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json';a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json';a.out_dir=a.out_dir or a.root/('5_latent_'+STAGE+('_self_test_outputs' if a.self_test else '_outputs'))
    for k in ['alphas','translator_alphas']:
        v=sorted(set(getattr(a,k)));setattr(a,k,v)
        if not v or not np.isfinite(v).all() or min(v)<=0:p.error('Invalid '+k)
    if min(a.outer_folds,a.inner_folds)<2 or a.bootstrap<0 or a.threads<1 or a.plot_dpi<72 or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not 0<a.scale_floor_relative<=1 or a.z_limit<=0:p.error('Invalid parameters')
    return a

def data(a,e):
    if a.self_test:
        d=e.synthetic();wn=np.linspace(400,4400,401);rng=np.random.default_rng(31);u=d['A'][3][:,0];v=d['A'][5][:,0];d['A'][0]=rng.normal(0,.08,(len(u),len(wn)))+u[:,None]*np.exp(-((wn-1160)/30)**2)+v[:,None]*np.exp(-((wn-1770)/20)**2)+(u+v)[:,None]*np.exp(-((wn-3300)/55)**2)
    else:
        d=e.load(a);j=e.read(a.input_1a);wn=np.asarray(j['FTIR_grid_cm1'],float);ix={str(k):i for i,k in enumerate(j['cohort']['item_ids'])};rows=[ix[str(k)] for k in d['ids']]
        if not np.array_equal(np.asarray(j['reconstructed_Item_blocks']['FTIR'],float)[rows],d['A'][0],equal_nan=True):raise ValueError('FTIR row/column mapping mismatch')
    if wn.shape!=(d['A'][0].shape[1],) or not np.isfinite(wn).all() or np.any(np.diff(wn)<=0):raise ValueError('Invalid exact FTIR grid')
    bands=[np.flatnonzero((wn>=lo)&(wn<hi)) for lo,hi in BANDS]
    if min(map(len,bands))<3:raise ValueError('Too few anchor grid points')
    ref=a.reference_4e or a.root/'5_latent_4e_outputs/5_latent_4e_band_resolved_property_information_audit.json';audit={'status':'not supplied','path':str(ref)}
    if not a.self_test and (a.reference_4e or ref.is_file()):
        r=e.read(ref);c=r['cohort'];p=r['parameters'];same=(list(d['ids'])==c['item_ids'] and list(d['groups'])==c['canonical_groups'] and np.allclose(d['y'],c['CO2_log10_barrer'],atol=1e-8,rtol=0))
        if not same:raise ValueError('4e cohort mismatch')
        for k in ['seeds','outer_folds','inner_folds','scaling_mode','scale_floor_relative','z_limit']:
            if p[k]!=getattr(a,k):raise ValueError('4e setting mismatch: '+k)
        fold=np.full((len(a.seeds),len(d['y'])),-1,int)
        for s,seed in enumerate(a.seeds):
            for f,(_,te) in enumerate(e.splits(d['groups'],np.arange(len(d['y'])),a.outer_folds,seed)):fold[s,te]=f
        if not np.array_equal(fold,r['oof']['outer_fold_id']):raise ValueError('4e split mismatch')
        if not np.allclose(wn,r['spectral_grid']['wavenumbers_cm_inverse'],rtol=0,atol=1e-4):raise ValueError('4e grid mismatch')
        audit={'status':'cohort/grid/folds/settings matched','path':str(ref),'sha256':e.sha(ref),'source_hash_match':{k:r['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a']}}
        if not all(audit['source_hash_match'].values()):warnings.warn('4e source hashes differ; comparison is matched cohort/folds only')
    return d,wn,bands,audit

def gram(z,t):return z@z.T,t@z.T,np.sum(t*t,axis=1)
def center(k):
    K,C,d=k;m=K.mean(0);v=m.mean();return K-m[:,None]-m[None,:]+v,C-C.mean(1)[:,None]-m[None,:]+v,d-2*C.mean(1)+v

def unit(k):
    q=np.trace(k[0])/len(k[0]);return tuple(x/max(q,EPS) for x in k)
def mix(ks,weights=None):
    w=np.ones(len(ks))/len(ks) if weights is None else np.asarray(weights);return tuple(sum(v*k[j] for v,k in zip(w,ks)) for j in range(3))
def rbf(z,t):
    dis=pdist(z,'sqeuclidean');pos=dis[dis>EPS];gamma=1/max(np.median(pos) if len(pos) else 1.,EPS)
    return np.exp(-gamma*cdist(z,z,'sqeuclidean')),np.exp(-gamma*cdist(t,z,'sqeuclidean')),np.ones(len(t))
def eig(k):return np.linalg.eigh((k+k.T)/2)
def multi(k,yy,alpha):
    K,C,_=k;l,u=eig(K);m=yy.mean(0);dual=u@((u.T@(yy-m))/(np.maximum(l,0)[:,None]+alpha));return K@dual+m,C@dual+m

def path(k,y,a,e):return e.ridge_path(k[0],k[1],y,a.alphas)[0]
def source_kernels(d,tr,te,a,e):
    z=[e.prepare(d['A'][i],tr,te,d['coverage'][i],a)['hd'] for i in (3,4,5)]
    return [[unit(center(gram(*q))),unit(center(rbf(*q)))] for q in z]
def target(d,bands,tr,te,a,e):
    out=[]
    for ix in bands:
        q=e.prepare(d['A'][0][:,ix],tr,te,d['coverage'][0],a);z,t=q['hd'];_,s,V=np.linalg.svd(z,full_matrices=False);out.append((z,t,V,q['feature_indices'],s))
    return out

def ad_pct(k,g):
    K,C,diag=k;dist=np.maximum(0,np.diag(K)[:,None]+np.diag(K)[None,:]-2*K);dist[g[:,None]==g[None,:]]=np.inf;near=np.sqrt(dist.min(1));ref=np.sort([np.median(near[g==v]) for v in np.unique(g)]);test=np.sqrt(np.maximum(0,diag[:,None]+np.diag(K)[None,:]-2*C).min(1));return np.searchsorted(ref,test,side='right')/len(ref)

def ad_summary(y,P,AD,tail,e,ref=0,selected=-1):
    # P,AD [seed,context,model,item], same baseline masks for all model comparisons.
    ns,nc,nm,n=P.shape;cuts=np.array([.25,.5,.75,.9,.95,1.]);drops=[0,1,3,5,10];cov=np.zeros((ns,nc,len(cuts)));risk=np.full((ns,nc,nm,len(cuts),2),np.nan);quart=np.full((ns,nc,nm,4),np.nan);bias=np.full((ns,nc,nm,3),np.nan);rho=np.full((ns,nc,nm),np.nan);post=np.full((ns,nc,nm,len(drops)),np.nan);err=P-y;se=err**2;share=np.zeros((nc,nm,3));item=se.mean(0);item/=np.maximum(item.sum(-1,keepdims=True),EPS);top=np.argsort(-item[:,selected],axis=1)
    for s in range(ns):
        for c in range(nc):
            r=AD[s,c,ref];q=np.minimum((r*4).astype(int),3)
            for j,cut in enumerate(cuts):
                m=r<=cut;cov[s,c,j]=m.mean()
                for k in range(nm):
                    if m.sum()>=2:risk[s,c,k,j]=e.metrics(y[m],P[s,c,k,m])[:2]
            for k in range(nm):
                rho[s,c,k]=e.rho(AD[s,c,k],abs(err[s,c,k]))
                for j in range(4):
                    if (q==j).any():quart[s,c,k,j]=abs(err[s,c,k,q==j]).mean()
                for j in range(3):
                    m=tail[s]==j;share[c,k,j]+=se[s,c,k,m].sum()
                    if m.any():bias[s,c,k,j]=err[s,c,k,m].mean()
                for j,drop in enumerate(drops):
                    m=np.ones(n,bool);m[top[c,:drop]]=False
                    if m.sum()>1:post[s,c,k,j]=e.metrics(y[m],P[s,c,k,m])[0]
    share/=np.maximum(share.sum(-1,keepdims=True),EPS)
    return dict(cuts=cuts,coverage=e.mean_sd(cov),risk=e.mean_sd(risk),quartile_MAE=e.mean_sd(quart),target_SSE_share=share,target_bias=e.mean_sd(bias),AD_error_rho=e.mean_sd(rho),item_SSE_share=item,top_item_indices=top[:,:10],posthoc_drops=drops,posthoc_R2=e.mean_sd(post))

def base_result(d,wn,bands,a,e,ref,folds,tail):
    return dict(experiment=NAME,revision='1',target=a.target,source=d['source'],reference_4e=ref,parent_sha256=e.sha(Path(__file__).with_name(PARENT)),parameters={k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','alphas','translator_alphas','bootstrap','scaling_mode','scale_floor_relative','z_limit']},cohort=dict(item_ids=d['ids'],canonical_groups=d['groups'],CO2_log10_barrer=d['y'],n_items=len(d['y']),n_canonical_groups=len(np.unique(d['groups']))),spectral_grid=dict(wavenumbers_cm_inverse=wn,anchors=BANDS,indices=bands),oof=dict(outer_fold_id=folds,target_tail=tail))

def summary(P,y,g,e,a):
    met=np.array([[[e.metrics(y,p) for p in c] for c in s] for s in P]);delta=met[:,:,:,0]-met[:,:,0:1,0];ci=[e.group_boot(y,g,P[:,i],np.broadcast_to(P[:,i,0:1],P[:,i].shape),a.bootstrap) for i in range(P.shape[1])];return dict(metrics_per_seed=met,metrics=e.mean_sd(met),delta_R2=e.mean_sd(delta),ci95_vs_baseline=ci)

def heat(ax,z,xt,yt,title,fmt='.2f',cmap='RdBu_r',vmin=None,vmax=None):
    z=np.asarray(z,float);im=ax.imshow(z,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax);ax.set_xticks(range(len(xt)),xt,rotation=30,ha='right');ax.set_yticks(range(len(yt)),yt);ax.set_title(title,loc='left');ax.figure.colorbar(im,ax=ax,fraction=.04,pad=.02)
    for i,j in np.ndindex(z.shape):
        if np.isfinite(z[i,j]):ax.text(j,i,format(z[i,j],fmt),ha='center',va='center',fontsize=7,color='#222222',bbox=dict(facecolor='white',alpha=.45,edgecolor='none',pad=.4))
def plot_ad(ax,r,ctx,models):
    p=r['panel_data']['application_domain'];m=np.array(p['risk']['mean'],float);sd=np.array(p['risk']['sd'],float);cov=np.array(p['coverage']['mean'],float);c=ctx;colors=[COL[0],COL[2]];inds=[0,len(models)-1]
    for jj,k in enumerate(inds):
        for q in range(2):
            x=cov[c]*100;y=m[c,k,:,q];s=sd[c,k,:,q];ax[q].plot(x,y,'o-',color=colors[jj],label=models[k]);ax[q].fill_between(x,y-s,y+s,color=colors[jj],alpha=.12)
        ax[2].plot(np.arange(4),np.array(p['quartile_MAE']['mean'],float)[c,k], 'o-',color=colors[jj],label=models[k])
        ax[5].plot(p['posthoc_drops'],np.array(p['posthoc_R2']['mean'],float)[c,k], 'o-',color=colors[jj],label=models[k])
    for q,lab in enumerate(['Subset R$^2$','Subset MAE']):ax[q].set(xlabel='Retained coverage (%)',ylabel=lab);ax[q].legend();ax[q].set_title(f'AD | {lab}',loc='left')
    ax[2].set_xticks(range(4),['Q1 near','Q2','Q3','Q4 far']);ax[2].set(ylabel='MAE',title='AD | Error by reference distance');ax[2].legend()
    z=np.asarray(p['target_SSE_share'])[c,inds]*100;bottom=np.zeros(2)
    for j,l in enumerate(['Low tail','Central','High tail']):ax[3].bar(range(2),z[:,j],bottom=bottom,color=COL[[0,2,1][j]],label=l);bottom+=z[:,j]
    ax[3].set_xticks(range(2),[models[k] for k in inds]);ax[3].set(ylabel='SSE share (%)',title='Target extremes');ax[3].legend()
    ids=np.asarray(r['cohort']['item_ids']);top=np.asarray(p['top_item_indices'])[c];ax[4].bar(range(len(top)),np.asarray(p['item_SSE_share'])[c,-1,top]*100,color=COL[3]);ax[4].set_xticks(range(len(top)),ids[top],rotation=45);ax[4].set(ylabel='SSE share (%)',title='Largest-error Items | selected')
    ax[5].set(xlabel='Highest-error Items omitted (post hoc)',ylabel='Subset R$^2$',title='Error influence (not validation)');ax[5].legend()
    for q in [0,5]:ax[q].axhline(.7,color=COL[0],ls=':',lw=.8)

def main():
    e=parent();a=args(e);font=e.style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png');js=a.out_dir/(NAME+'.json')
    if a.replot_json:
        r=e.read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Wrong JSON experiment')
        draw(r,png,a);return
    with threadpool_limits(limits=a.threads):
        d,wn,bands,ref=data(a,e);r=fit(d,wn,bands,ref,a,e)
    r['plot_style']=dict(palette=COL,font_requested='Arial',font_actual=font,dpi=a.plot_dpi);r=e.clean(r);buf=json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(buf)>10_000_000:raise ValueError(f'JSON exceeds 10 MB: {len(buf)}')
    draw(r,png,a);js.write_bytes(buf);print(f'Wrote {png} and {js} ({len(buf):,} bytes)',flush=True)
STAGE='4f2';NAME='5_latent_4f2_anchor_guided_multimodal_alignment'
COMB=[(0,),(1,),(2,),(0,1,2)];CN=['RDKit','Polymer','Chain','All three']
MODELS=['Source HD','Y-axis soft','Control soft','Anchor only','Anchor soft','Nested selected']
# A common recipe is applied within each context; no separate per-space tuning in All three.
WEIGHTS=[.1,.25,.5,.75];KINDS=['Linear','RBF']

def control_plan(wn,bands):
    rng=np.random.default_rng(417);avoid=set(np.concatenate(bands).tolist());out=[]
    for ix in bands:
        pool=[k for k in range(len(wn)-len(ix)+1) if not any(i in avoid for i in range(k,k+len(ix)))];k=int(rng.choice(pool));j=np.arange(k,k+len(ix));avoid.update(j.tolist());out.append(j)
    return out

def specs(a):
    s=[]
    for k in range(2):s.append(dict(model=0,kernel=k,translator=0,alpha=0.,band=3,weight=0.))
    for family in [1,2,3,4]:
        for k,tt,al in itertools.product(range(2),range(2),a.translator_alphas):
            for band in ([3] if family==1 else range(4)):
                for w in ([1.] if family==3 else WEIGHTS):s.append(dict(model=family,kernel=k,translator=tt,alpha=al,band=band,weight=w))
    return s

def align_kernel(k,Y,al):
    U,V=multi(k,Y,al);mu=U.mean(0);U-=mu;V-=mu;K=gram(U,V);return unit(K)

def bank(d,bands,controls,tr,te,a,e,S):
    source=source_kernels(d,tr,te,a,e);tt=target(d,bands,tr,te,a,e);ct=target(d,controls,tr,te,a,e);Y=d['y'][tr,None];T=[[z for z,_,_,_,_ in v] for v in (tt,ct)];T=[v+[np.concatenate(v,axis=1)/np.sqrt(3)] for v in T];out={}
    for i in range(3):
        for k,al in itertools.product(range(2),a.translator_alphas):
            K=source[i][k];out[i,k,al,'y',3]=align_kernel(K,Y,al)
            for b in range(4):
                out[i,k,al,'anchor',b]=align_kernel(K,T[0][b],al);out[i,k,al,'control',b]=align_kernel(K,T[1][b],al)
    measured=[unit(gram(z,t)) for z,t,_,_,_ in tt];measured.append(mix(measured));return source,out,measured

def candidate(b,s,comb):
    source,out,_=b;k=s['kernel'];raw=mix([source[i][k] for i in comb]);f=s['model']
    if not f:return raw
    tag='y' if f==1 else 'control' if f==2 else 'anchor';K=mix([out[i,s['translator'],s['alpha'],tag,s['band']] for i in comb]);w=s['weight'];return mix([raw,K],[1-w,w])

def dist(k):
    K,C,diag=k;return np.sqrt(np.maximum(0,diag[:,None]+np.diag(K)[None,:]-2*C))

def fit(d,wn,bands,ref,a,e):
    controls=control_plan(wn,bands);S=specs(a);y,g=d['y'],d['groups'];n=len(y);ns=len(a.seeds);nc=len(COMB);nm=len(MODELS);na=len(a.alphas);P=np.full((ns,nc,nm,n),np.nan);AD=P.copy();folds=np.full((ns,n),-1,int);tail=folds.copy();records=[];geom=[];cliff=[];selection=np.zeros((nc,nm,len(S)),int);bmetrics=np.full((ns,a.outer_folds,nc,2,4),np.nan)
    groups=[np.array([i for i,s in enumerate(S) if s['model']==m]) for m in range(5)]
    # For fair comparison, nested family selection includes baseline, not the measured oracle.
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(e.splits(g,np.arange(n),a.outer_folds,seed)):
            loss=np.zeros((nc,len(S),na))
            for it,iv in e.splits(g,tr,a.inner_folds,seed*1009+fi*37+17):
                b=bank(d,bands,controls,it,iv,a,e,S)
                for c,comb in enumerate(COMB):
                    for j,s in enumerate(S):loss[c,j]+=np.sum((path(candidate(b,s,comb),y[it],a,e)-y[iv,None])**2,axis=0)
            b=bank(d,bands,controls,tr,te,a,e,S);folds[si,te]=fi;lo,hi=np.quantile(y[tr],[.1,.9]);tail[si,te]=np.where(y[te]<lo,0,np.where(y[te]>hi,2,1));record={'seed':seed,'fold':fi,'chosen':[]};gg=np.full((nc,nm,4),np.nan);cc=np.full((nc,nm),np.nan)
            for c,comb in enumerate(COMB):
                chosen=[]
                for m,ix in enumerate(groups+[np.arange(len(S))]):
                    jj,ai=np.unravel_index(loss[c,ix].argmin(),(len(ix),na));j=int(ix[jj]);s=S[j];k=candidate(b,s,comb);P[si,c,m,te]=e.ridge_path(k[0],k[1],y[tr],[a.alphas[ai]])[0][:,0];AD[si,c,m,te]=ad_pct(k,g[tr]);selection[c,m,j]+=1;chosen.append(dict(candidate=j,property_alpha=a.alphas[ai]));dd=dist(k)
                    for w,me in enumerate(b[2]):gg[c,m,w]=e.rho(dd.ravel(),dist(me).ravel())
                    # Diagnostic only: absolute property difference to nearest train item.
                    cc[c,m]=np.mean(abs(y[te]-y[tr][dd.argmin(1)]))
                record['chosen'].append(dict(context=CN[c],models=chosen))
            geom.append(gg);cliff.append(cc);records.append(record);print(f'[{STAGE}] seed {seed}, fold {fi+1}/{a.outer_folds}',flush=True)
    assert np.isfinite(P).all() and np.isfinite(AD).all()
    r=base_result(d,wn,bands,a,e,ref,folds,tail);r['control_windows']=[dict(indices=i,wavenumbers=wn[i]) for i in controls];r['candidates']=S;r['fold_records']=records;r['oof'].update(predictions=P,AD_percentiles=AD);paired=e.group_boot(y,g,P[:,:,4,:],P[:,:,2,:],a.bootstrap);r['panel_data']=dict(contexts=CN,models=MODELS,selection_counts=selection,alignment_rho=e.mean_sd(geom),alignment_rho_per_fold=geom,nearest_property_gap=e.mean_sd(cliff),nearest_property_gap_per_fold=cliff,anchor_minus_control_CI=paired,anchor_minus_control_delta=np.array([[e.metrics(y,p)[0]-e.metrics(y,q)[0] for p,q in zip(s[:,4],s[:,2])] for s in P]),**summary(P,y,g,e,a),application_domain=ad_summary(y,P,AD,tail,e,selected=4));r['limitations']=['Anchor metric is a learned multioutput Ridge/KRR map from structure to measured local spectra; training-only fitted map is applied consistently to train/test, with no test spectrum or test property used as input. It is a supervised kernel transform, not stacked cross-fitted spectral predictions.','Soft kernel is a convex mixture of trace-normalized original and translated kernels, retaining original HD geometry for weights below one. Anchor-only is a hard-map control; Y-axis uses a comparable rank-one target, not identical rank/capacity. RBF bandwidth fixed median; source kernels centered and normalized.','Control windows are predetermined disjoint equal-grid-count windows; not a randomization p-value. Joint bands equally normalized. All three uses equal modality weights and one common recipe.','Each family and all-candidate selection tuned solely in inner grouped folds. Fixed OOF bootstrap is conditional, not an independent confirmation. Geometry correlations use held-out-to-training distances with measured spectra only as evaluation; nearest-property gaps use held-out y only for audit.','AD threshold uses training other-group nearest distance reference; common source HD masks for coverage, own-metric percentiles for error correlation. Target-tail and highest-error omission use test labels and are diagnostic only.'];return r

def draw(r,png,a):
    p=r['panel_data'];fig,ax=plt.subplots(5,3,figsize=(16,19),constrained_layout=True);ax=ax.ravel();m=np.array(p['metrics']['mean']);s=np.array(p['metrics']['sd']);ci=np.asarray(p['ci95_vs_baseline'],float);x=np.arange(len(CN));w=.13
    for i,name in enumerate(MODELS):ax[0].bar(x+(i-2.5)*w,m[:,i,0],w,yerr=s[:,i,0],label=name,color=COL[i],capsize=2)
    ax[0].set_xticks(x,CN,rotation=20);ax[0].set(ylabel='OOF R$^2$',title='(a) Group prediction');ax[0].axhline(.7,color=COL[0],ls=':',lw=.8);ax[0].legend(fontsize=7,ncol=2)
    heat(ax[1],m[:,:,1],MODELS,CN,'(b) MAE',cmap='Blues_r');heat(ax[2],m[:,:,2],MODELS,CN,'(c) Spearman',vmin=0,vmax=1)
    for i in range(1,6):
        v=m[:,i,0]-m[:,0,0];xx=x+(i-3)*.14;ax[3].scatter(xx,v,color=COL[i],label=MODELS[i],s=16)
        if ci.ndim==3:ax[3].vlines(xx,ci[:,i,0],ci[:,i,1],color=COL[i],lw=1)
    ax[3].set_xticks(x,CN,rotation=20);ax[3].axhline(0,color=COL[3],lw=.6);ax[3].set(ylabel='Delta R$^2$',title='(d) Paired gain vs HD');ax[3].legend(fontsize=7,ncol=2)
    v=np.mean(p['anchor_minus_control_delta'],0);ax[4].bar(x,v,color=COL[2]);q=np.asarray(p['anchor_minus_control_CI'],float)
    if q.ndim==2:ax[4].vlines(x,q[:,0],q[:,1],color=COL[3]);ax[4].scatter(x,v,color=COL[3],s=10)
    ax[4].axhline(0,color=COL[3],lw=.6);ax[4].set_xticks(x,CN,rotation=20);ax[4].set(ylabel='Delta R$^2$',title='(e) Anchor soft vs equal-size control')
    z=np.asarray(p['alignment_rho']['mean']);heat(ax[5],z[-1],BL,MODELS,'(f) All | held-out spectral distance rho',vmin=-1,vmax=1)
    heat(ax[6],z[:,4,:]-z[:,0,:],BL,CN,'(g) Anchor soft minus HD alignment',vmin=-.5,vmax=.5);heat(ax[7],p['nearest_property_gap']['mean'],MODELS,CN,'(h) Nearest-train property gap',cmap='Blues_r')
    cnt=np.array(p['selection_counts']);sp=r['candidates'];b=np.zeros((len(CN),4));
    for i in range(len(CN)):
        for j,v in enumerate(cnt[i,4]):b[i,sp[j]['band']]+=v
    heat(ax[8],b,BL,CN,'(i) Anchor soft | selected band',fmt='.0f',cmap='Blues')
    # AD plots use anchor soft, not adaptive family, with common baseline masks.
    # Create a plotting-only view where the final model is anchor soft; original full panel_data stays intact.
    import copy
    rr=copy.deepcopy(r);ad=rr['panel_data']['application_domain'];keep=[0,4]
    for key in ['risk','quartile_MAE','posthoc_R2']:
        for k in ['mean','sd']:ad[key][k]=np.array(ad[key][k],float)[:,keep].tolist()
    for key in ['target_SSE_share','item_SSE_share']:ad[key]=np.array(ad[key])[:,keep].tolist()
    plot_ad(ax[9:15],rr,3,[MODELS[i] for i in keep]);
    for i,q in enumerate(ax[9:],9):q.set_title(f'({chr(97+i)}) '+q.get_title(),loc='left')
    fig.suptitle(f'5_latent | Stage 4f2: Spectral-anchor-guided structural metric | {r["cohort"]["n_items"]} Items / {r["cohort"]["n_canonical_groups"]} groups\nNested grouped CV | AD panels: all three spaces, HD vs anchor soft',fontweight='bold',fontsize=14);fig.savefig(png,dpi=a.plot_dpi);plt.close(fig)

if __name__=='__main__':main()
