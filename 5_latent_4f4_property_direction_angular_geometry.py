#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4f4: Does direction predict measured property gaps at comparable distance?
Requires unchanged Stage 3e and 4f3 scripts alongside this file. One PNG + JSON.
No fitting on outer test targets; all pairs are within one held-out fold and cross canonical groups.
"""
from __future__ import annotations
import argparse, importlib.util, json, warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAME='5_latent_4f4_property_direction_angular_geometry'
PARENT='5_latent_4f3_property_oriented_coordinate_system.py'
COL=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#8491B4']
EPS=1e-12

def load_parent():
    p=Path(__file__).resolve().with_name(PARENT)
    if not p.exists(): raise FileNotFoundError('Place unchanged 4f3 and 3e beside 4f4: '+str(p))
    s=importlib.util.spec_from_file_location('stage4f3',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m,m.parent()

def parse(e):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['input-1a','input-3a','reference-4f3','out-dir','replot-json']:p.add_argument('--'+k,type=Path)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seeds',nargs='+',type=int,default=e.SEEDS);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--teacher-folds',type=int,default=3)
    p.add_argument('--alphas',nargs='+',type=float,default=e.ALPHAS);p.add_argument('--gamma-factors',nargs='+',type=float,default=[.125,.5,1.,2.,8.]);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--random-directions',type=int,default=32);p.add_argument('--distance-bins',type=int,default=4)
    p.add_argument('--scaling-mode',choices=['stable','original'],default='stable');p.add_argument('--scale-floor-relative',type=float,default=.001);p.add_argument('--z-limit',type=float,default=5.)
    p.add_argument('--plot-dpi',type=int,default=600);p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--ignore-4f3-reference',action='store_true',help='Independent run; do not assert matching 4f3 data')
    a=p.parse_args();a.root=a.root.resolve();a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json';a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json';a.out_dir=a.out_dir or a.root/('5_latent_4f4_self_test_outputs' if a.self_test else '5_latent_4f4_outputs');a.alphas=sorted(set(a.alphas));a.gamma_factors=sorted(set(a.gamma_factors))
    if min(a.outer_folds,a.inner_folds,a.teacher_folds,a.distance_bins)<2 or a.bootstrap<1 or a.random_directions<4 or a.threads<1 or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not a.alphas or not a.gamma_factors or min(a.alphas+a.gamma_factors)<=0 or not np.isfinite(a.alphas+a.gamma_factors).all() or a.plot_dpi<72 or not 0<a.scale_floor_relative<=1 or a.z_limit<=0:p.error('Invalid configuration')
    if a.ignore_4f3_reference and a.reference_4f3:p.error('Conflicting reference options')
    return a

def reference(d,a,e):
    p=a.reference_4f3 or a.root/'5_latent_4f3_outputs'/ (PARENT[:-3]+'.json')
    if a.self_test or a.ignore_4f3_reference or not p.exists():
        if a.reference_4f3 and not p.exists():raise FileNotFoundError(p)
        return None,dict(status='independent run; no 4f3 match asserted',path=str(p))
    r=e.read(p);c=r['cohort'];q=r['parameters'];keys=['outer_folds','inner_folds','teacher_folds','alphas','gamma_factors','scaling_mode','scale_floor_relative','z_limit']
    ok=r['experiment']==PARENT[:-3] and r['target']==a.target and list(d['ids'])==c['item_ids'] and list(d['groups'])==c['canonical_groups'] and np.allclose(d['y'],c['CO2_log10_barrer'],atol=1e-10,rtol=0)
    ok=ok and all(q[k]==getattr(a,k) for k in keys) and set(a.seeds).issubset(q['seeds']) and all(r['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a'])
    ok=ok and r['parent_sha256']==e.sha(Path(__file__).with_name('5_latent_3e_property_aligned_latent_manifold.py'))
    if not ok:raise ValueError('4f3 input/settings mismatch. Use original files or --ignore-4f3-reference for independent audit.')
    return r,dict(status='4f3 input hashes/cohort/settings matched; fold and coordinate checks performed below',path=str(p),sha256=e.sha(p))

def corr(x,y,w=None):
    if len(x)<3:return np.nan
    w=np.ones(len(x)) if w is None else np.asarray(w,float);s=w.sum()
    if s<=EPS:return np.nan
    x=x-np.sum(w*x)/s;y=y-np.sum(w*y)/s;den=np.sqrt(np.sum(w*x*x)*np.sum(w*y*y))
    return float(np.sum(w*x*y)/den) if den>EPS else np.nan

def rho(x,y):return corr(rankdata(x),rankdata(y))

def pct(x):return (rankdata(x)-.5)/len(x)

def residual(x,z):
    x=x-x.mean();z=z-z.mean();return x-z*(x@z/max(z@z,EPS))

def stratify(dist,fold,nb):
    # Within-fold equal-count bins; equal distances are kept together.
    out=np.full(len(dist),-1,int);binidx=out.copy();i=0
    for f in np.unique(fold):
        ix=np.flatnonzero(fold==f);edges=np.unique(np.quantile(dist[ix],np.linspace(0,1,nb+1)[1:-1]));b=np.searchsorted(edges,dist[ix],side='right');binidx[ix]=b
        for k in np.unique(b):
            j=ix[b==k]
            if len(j)>=6:out[j]=i;i+=1
    return out,binidx

def adjusted(x,y,d,st):
    # Fixed within-stratum rank transforms + residualization on within-stratum distance rank.
    # Bootstrap conditions on these transforms and the fitted axes; it is not a refit CI.
    a=np.full(len(x),np.nan);b=a.copy();h=a.copy()
    for k in np.unique(st[st>=0]):
        ix=np.flatnonzero(st==k);u=pct(x[ix]);v=pct(y[ix]);z=pct(d[ix]);a[ix]=residual(u,z);b[ix]=residual(v,z);h[ix]=u
    return a,b,h

def boot_corr(x,y,g1,g2,multiplicity):
    m=np.isfinite(x)&np.isfinite(y);x=x[m];y=y[m];g1=g1[m];g2=g2[m];v=[]
    for c in multiplicity:v.append(corr(x,y,c[g1]*c[g2]))
    v=np.asarray(v);return np.nanquantile(v,[.025,.975]) if np.isfinite(v).sum()>=10 else [np.nan,np.nan]

def mean_sd(v):
    v=np.asarray(v,float);return [float(np.nanmean(v)),float(np.nanstd(v,ddof=1)) if np.isfinite(v).sum()>1 else 0.]

def summarize(P,randoms,ng,multi,a):
    # pair columns: fold, i, j, group i, group j, d, cos, parallel, perp, gap, PCA1 cosine, max AD, low-tail flag, random count not stored
    f,i,j,g1,g2=P[:,:5].astype(int).T;d,c,p,q,y,pc,ad,low=P[:,5:].T
    st,bn=stratify(d,f,a.distance_bins);x,z,h=adjusted(c,y,d,st);valid=np.isfinite(x)&np.isfinite(z)
    primary=corr(x[valid],z[valid]);ci=boot_corr(x,z,g1,g2,multi)
    pcx,_,_=adjusted(pc,y,d,st);pcstat=corr(pcx[valid],z[valid]);rnd=[]
    for k in range(randoms.shape[1]):
        u,_,_=adjusted(randoms[:,k],y,d,st);rnd.append(corr(u[valid],z[valid]))
    # Descriptive within-fold Spearman, averaged across folds; avoids pooling incomparable distances.
    dist_rho=[];seed_rho=[]
    for ff in np.unique(f):
        m=f==ff;dist_rho.append([rho(v[m],y[m]) for v in [d,p,q,c]])
    for s in range(len(a.seeds)):
        m=valid&(f//a.outer_folds==s);seed_rho.append(corr(x[m],z[m]))
    # Angle strata relative to each distance bin: tertiles, NOT universal degree thresholds.
    # Pair-weighted descriptive gap by angle tertile, raw degrees and distance for auditing.
    tert=np.full(len(P),-1,int);tables=[]
    for k in np.unique(st[st>=0]):
        ix=np.flatnonzero(st==k);v=h[ix];tert[ix]=np.minimum((v*3).astype(int),2)
    for k in range(a.distance_bins):
        row=[]
        for t in range(3):
            m=(bn==k)&(tert==t);row.append(dict(n=int(m.sum()),gap=float(np.mean(y[m])) if m.any() else np.nan,angle=float(np.mean(np.degrees(np.arccos(c[m])))) if m.any() else np.nan,distance=float(np.mean(d[m])) if m.any() else np.nan))
        tables.append(row)
    # Sensitivity: same fixed transforms, subsets only; exclude neither from primary.
    adstat=[]
    for k in range(4):
        m=valid&(np.minimum((ad*4).astype(int),3)==k);adstat.append(dict(n=int(m.sum()),rho=corr(x[m],z[m]),gap=float(np.mean(y[m])) if m.any() else np.nan))
    sens=[]
    for name,m in [('all',valid),('both AD <= .5',valid&(ad<=.5)),('no low tail',valid&(low==0)),('near & no low tail',valid&(ad<=.5)&(low==0))]:sens.append(dict(name=name,n=int(m.sum()),rho=corr(x[m],z[m])))
    # Conditional group-cluster bootstrap for a directly interpretable, distance-bin-adjusted gap contrast.
    # Remove linear within-bin distance effect from raw |dy| before contrasting angle tertiles.
    gap_res=np.full(len(y),np.nan)
    for k in np.unique(st[st>=0]):
        ix=np.flatnonzero(st==k);gap_res[ix]=residual(y[ix],np.log(np.maximum(d[ix],EPS)))
    def contrast(w):
        m1=valid&(tert==2);m0=valid&(tert==0);w1=w[m1];w0=w[m0]
        return (np.sum(w1*gap_res[m1])/w1.sum()-np.sum(w0*gap_res[m0])/w0.sum()) if min(w1.sum(),w0.sum())>EPS else np.nan
    delta=contrast(np.ones(len(y)));bc=np.asarray([contrast(v[g1]*v[g2]) for v in multi]);dci=np.nanquantile(bc,[.025,.975]) if np.isfinite(bc).sum()>=10 else [np.nan,np.nan]
    return dict(n_pairs=len(P),n_primary=int(valid.sum()),n_unique_item_pairs=len(set(zip(i,j))),n_unique_groups=len(set(g1)|set(g2)),partial_rank_rho=primary,partial_rank_CI=ci,seed_partial_rho=seed_rho,PCA1_partial_rho=pcstat,random_partial_rho=rnd,random_95_range=np.nanquantile(rnd,[.025,.975]),distance_metric_rho=np.nanmean(dist_rho,0),distance_metric_fold_rho=dist_rho,angle_by_distance=tables,adjusted_gap_high_minus_low=delta,adjusted_gap_CI=dci,AD_pair_quartiles=adstat,sensitivity=sens)

def fit(d,a,m,e):
    y=np.asarray(d['y']);g=np.asarray(d['groups']);ids=d['ids'];n=len(y);unique,gi=np.unique(g,return_inverse=True);ng=len(unique);ns=len(a.seeds);nc=len(e.SPACES);r,ref=reference(d,a,e)
    rng=np.random.default_rng(44004);multi=rng.multinomial(ng,np.ones(ng)/ng,size=a.bootstrap);pairs=[[] for _ in range(nc)];randoms=[[] for _ in range(nc)];folds=np.full((ns,n),-1,int);AD=np.full((ns,nc,n),np.nan);P=np.full((ns,nc,2,n),np.nan);tail=np.full((ns,n),-1,int);details=[]
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(e.splits(g,np.arange(n),a.outer_folds,seed)):
            if set(g[tr])&set(g[te]):raise AssertionError('Group leakage')
            folds[si,te]=fi;lo,hi=np.quantile(y[tr],[.1,.9]);tail[si,te]=np.where(y[te]<lo,0,np.where(y[te]>hi,2,1));inner=seed*1009+fi*37+17;f=si*a.outer_folds+fi
            rr=None if r is None else next(z for z in r['fold_records'] if z['seed']==seed and z['fold']==fi)
            if rr is not None and (not np.array_equal(tr,rr['train_indices']) or not np.array_equal(te,rr['test_indices'])):raise ValueError('4f3 fold mismatch')
            ii,jj=np.triu_indices(len(te),1);cross=g[te[ii]]!=g[te[jj]];ii=ii[cross];jj=jj[cross];i=te[ii];j=te[jj];gap=abs(y[i]-y[j]);low=(tail[si,i]==0)|(tail[si,j]==0)
            for k,X in enumerate(d['A']):
                cov=d['coverage'][k];views,meta=m.coordinates(X,y,g,tr,te,cov,a,e,inner,a.inner_folds);Z,T=views[0];w=meta['oriented_basis'][0];pca=meta['pca_basis'][0];delta=T[ii]-T[jj];dist=np.linalg.norm(delta,axis=1);keep=dist>EPS
                par=abs(delta@w);per=np.sqrt(np.maximum(dist**2-par**2,0));cs=np.clip(par/np.maximum(dist,EPS),0,1);pcs=np.clip(abs(delta@pca)/np.maximum(dist,EPS),0,1)
                ad,_,_=m.ad(Z,T,g[tr]);AD[si,k,te]=ad
                if rr is not None:
                    old=rr['spaces'][k]
                    if not np.array_equal(meta['feature_indices'],old['feature_indices']) or not np.allclose(meta['oriented_test'],old['oriented_test'],atol=2e-7,rtol=1e-6) or not np.allclose(w,np.asarray(old['oriented_basis'])[0],atol=2e-7,rtol=1e-6):raise ValueError('4f3 axis mismatch: '+e.SPACES[k])
                    ri=r['parameters']['seeds'].index(seed);P[si,k,0,te]=np.asarray(r['oof']['predictions'])[ri,k,0,te];P[si,k,1,te]=np.asarray(r['oof']['predictions'])[ri,k,2,te]
                    if not np.allclose(ad,np.asarray(r['oof']['AD_percentiles'])[ri,k,0,te],atol=1e-8):raise ValueError('4f3 AD mismatch')
                else:
                    # Independent run: same nested selection as 4f3 for the two relevant representations.
                    loss=np.zeros((2,1+len(a.gamma_factors),len(a.alphas)))
                    for ti,(it,iv) in enumerate(e.splits(g,tr,a.inner_folds,inner)):
                        vv,_=m.coordinates(X,y,g,it,iv,cov,a,e,seed*100003+fi*1009+ti*37+23,a.teacher_folds)
                        for h,v in enumerate([vv[0],vv[2]]):loss[h]+=np.sum((m.paths(*v,y[it],a,e)-y[iv][None,:,None])**2,axis=1)
                    for h,v in enumerate([views[0],views[2]]):
                        kk,aa=np.unravel_index(loss[h].argmin(),loss[h].shape);P[si,k,h,te]=m.pred(*v,y[tr],kk,aa,a,e)
                # Random unit axes within the training row span; no labels used. A new set per fold.
                _,sv,V=np.linalg.svd(Z,full_matrices=False);rank=int(np.sum(sv>sv[0]*max(Z.shape)*np.finfo(float).eps));V=V[:rank];rrng=np.random.default_rng(np.random.SeedSequence([44004,seed,fi,k]));Q=rrng.normal(size=(rank,a.random_directions));Q/=np.maximum(np.linalg.norm(Q,axis=0),EPS);rnd=np.clip(abs((delta@V.T)@Q)/np.maximum(dist[:,None],EPS),0,1)
                rows=np.column_stack([np.full(len(i),f),i,j,gi[i],gi[j],dist,cs,par,per,gap,pcs,np.maximum(ad[ii],ad[jj]),low]);pairs[k].append(rows[keep]);randoms[k].append(rnd[keep]);details.append(dict(seed=seed,fold=fi,space=e.SPACES[k],n_cross_group_pairs=int(len(i)),n_zero_distance=int((~keep).sum()),ridge_alpha=meta['ridge_alpha'],axis_energy=meta['axis_energy'][0],angle_to_PCA3_deg=meta['angle_to_PCA3_deg']))
            print(f'seed={seed} fold={fi+1}: {len(i)} cross-group pairs',flush=True)
    assert np.isfinite(P).all() and np.isfinite(AD).all() and (folds>=0).all()
    summaries=[];records=[]
    for k in range(nc):
        rows=np.concatenate(pairs[k]);summaries.append(summarize(rows,np.concatenate(randoms[k]),ng,multi,a));records.append(np.round(rows,10));print(e.SPACES[k],summaries[-1]['partial_rank_rho'],summaries[-1]['partial_rank_CI'],flush=True)
    # Difference in angle association between Fine full and Chain: matched group resampling.
    # Same resamples applied across spaces; CIs conditional on fitted axes and rank transforms.
    vals=[]
    for k in [2,5]:
        z=np.concatenate(pairs[k]);st,_=stratify(z[:,5],z[:,0].astype(int),a.distance_bins);x,b,_=adjusted(z[:,6],z[:,9],z[:,5],st);ok=np.isfinite(x)&np.isfinite(b);g1,g2=z[ok,3:5].astype(int).T;vals.append(np.array([corr(x[ok],b[ok],v[g1]*v[g2]) for v in multi]))
    diff=vals[0]-vals[1];diffci=np.nanquantile(diff,[.025,.975]) if np.isfinite(diff).sum()>=10 else [np.nan,np.nan]
    # Standard AD diagnostics from held-out predictions, using common HD masks per space.
    # Reuse 4f3 AD helper which expects model index 4 for top errors; duplicate slots internally.
    p6=np.repeat(P[:,:,0:1,:],6,axis=2);p6[:,:,4]=P[:,:,1];ad6=np.repeat(AD[:,:,None,:],6,axis=2);diag=m.ad_summary(y,p6,ad6,tail,e)
    # Store only HD (0) and Ridge1 (4) AD values.
    for key in ['risk','quartile_MAE','target_bias','AD_error_rho','posthoc_R2']:
        for v in diag[key]:diag[key][v]=np.take(diag[key][v],[0,4],axis=1)
    for key in ['target_SSE_share','item_SSE_share']:diag[key]=np.take(diag[key],[0,4],axis=1)
    # top_item_indices uses Ridge1, as intended.
    metrics=np.array([[[e.metrics(y,P[s,k,h]) for h in range(2)] for k in range(nc)] for s in range(ns)])
    return dict(experiment=NAME,revision='1',target=a.target,source=d['source'],reference_4f3=ref,parent_sha256=e.sha(Path(__file__).with_name(PARENT)),parameters={k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','teacher_folds','alphas','gamma_factors','bootstrap','random_directions','distance_bins','scaling_mode','scale_floor_relative','z_limit']},cohort=dict(item_ids=ids,canonical_groups=g,CO2_log10_barrer=y,n_items=n,n_canonical_groups=ng),fold_details=details,oof=dict(predictions=P,AD_percentiles=AD,outer_fold_id=folds,target_tail=tail),panel_data=dict(spaces=e.SPACES,summary=summaries,Fine_full_minus_Chain=dict(delta=summaries[2]['partial_rank_rho']-summaries[5]['partial_rank_rho'],CI=diffci),prediction_metrics=e.mean_sd(metrics),application_domain=diag,pair_columns=['fold_index','item_i','item_j','group_i','group_j','distance','abs_cos_theta','parallel_distance','perpendicular_distance','abs_delta_y','PCA1_abs_cos','max_HD_AD_percentile','either_low_tail'],pairs=records,group_index_labels=unique),limitations=['Pair dependence: same canonical group bootstrap multiplicities used for all dyads, folds, seeds and spaces; fixed ranks, axes, bins and OOF predictions; no training refit; conditional CIs, not independent-pair p-values.','Distance bins use held-out feature distances only; within-bin distance rank is additionally removed. Remaining nonlinear distance confounding possible. Angle tertiles are relative to each fold-distance bin.','Random axes are label-free isotropic directions in training row span, not a permutation significance test.','Distances depend on preprocessing; outer test pairs never mix folds. AD pair value is max endpoint training-reference percentile.','Repeated seeds repeat items and pairs. All reported pair counts are observations, not independent sample size.','A positive angle association does not establish a unique sufficient direction or causal mechanism.'])

def draw(r,path,a):
    p=r['panel_data'];ss=p['summary'];names=['FTIR full','Fine core','Fine full','RDKit','Polymer','Chain'];x=np.arange(6);fig,ax=plt.subplots(5,4,figsize=(18,18),layout='constrained');ax=ax.ravel();letters='abcdefghijklmnopqrst'
    def title(i,t):ax[i].set_title(f'({letters[i]}) {t}',loc='left');ax[i].grid(alpha=.12)
    def ticks(i):ax[i].set_xticks(x,names,rotation=27,ha='right')
    def bars(i,key,ci=None):
        v=np.asarray([s[key] for s in ss],float);ax[i].bar(x,v,color=COL);ticks(i);ax[i].axhline(0,color=COL[3],lw=.7)
        if ci:
            for j,s in enumerate(ss):
                l,h=np.asarray(s[ci],float);ax[i].plot([j,j],[l,h],color=COL[3]);ax[i].plot([j-.08,j+.08],[l,l],color=COL[3]);ax[i].plot([j-.08,j+.08],[h,h],color=COL[3])
    bars(0,'partial_rank_rho','partial_rank_CI');title(0,'Distance-adjusted angular association');ax[0].set_ylabel('Partial rank rho')
    bars(1,'adjusted_gap_high_minus_low','adjusted_gap_CI');title(1,'Small vs large angle | adjusted gap');ax[1].set_ylabel('Delta |dy| (log10 Barrer)')
    v=np.array([s['distance_metric_rho'] for s in ss],float)
    for k,l in enumerate(['Distance','Parallel','Perpendicular','Abs cosine']):ax[2].bar(x+(k-1.5)*.19,v[:,k],.18,color=COL[k],label=l)
    ticks(2);title(2,'Fold-wise distance vs property gap');ax[2].set_ylabel('Spearman rho');ax[2].legend(fontsize=7)
    for j,s in enumerate(ss):
        rr=np.asarray(s['random_partial_rho'],float);ax[3].scatter(np.full(len(rr),j),rr,s=6,color='#8491B4',alpha=.45);ax[3].scatter(j,s['partial_rank_rho'],marker='D',color=COL[0],s=25,label='Ridge' if j==0 else None);ax[3].scatter(j,s['PCA1_partial_rho'],marker='x',color=COL[3],s=28,label='PCA1' if j==0 else None)
    ticks(3);title(3,'Label-free random direction control');ax[3].legend();ax[3].axhline(0,color=COL[3],lw=.5)
    for j in range(6):
        i=4+j;s=ss[j];tab=s['angle_by_distance'];xx=np.arange(len(tab));
        for k,l in enumerate(['Large angle','Middle','Small angle']):ax[i].plot(xx,[q[k]['gap'] for q in tab],'-o',color=COL[[3,1,0][k]],label=l,ms=3)
        ax[i].set(xticks=xx,xticklabels=[f'Q{k+1}' for k in xx],xlabel='Within-fold distance bin',ylabel='Mean |dy|');title(i,names[j]+' | angle tertiles');
        if j==0:ax[i].legend(fontsize=7)
    for j,s in enumerate(ss):ax[10].plot(range(4),[z['rho'] for z in s['AD_pair_quartiles']],'-o',color=COL[j],label=names[j],ms=3)
    title(10,'Angular association by pair AD');ax[10].set(xticks=range(4),xticklabels=['Q1 near','Q2','Q3','Q4 far'],ylabel='Conditional rank rho');ax[10].legend(fontsize=6,ncol=2)
    for k,l in enumerate(['All','Near','No low tail','Both']):ax[11].bar(x+(k-1.5)*.19,[s['sensitivity'][k]['rho'] for s in ss],.18,color=COL[k],label=l)
    ticks(11);title(11,'AD and low-tail sensitivity');ax[11].legend(fontsize=6);ax[11].axhline(0,color=COL[3],lw=.5)
    ad=p['application_domain'];cov=np.asarray(ad['coverage']['mean'],float)*100;risk=np.asarray(ad['risk']['mean'],float);quart=np.asarray(ad['quartile_MAE']['mean'],float);share=np.asarray(ad['target_SSE_share'],float);post=np.asarray(ad['posthoc_R2']['mean'],float)
    for j in range(6):
        ax[12].plot(cov[j],risk[j,1,:,0],'-o',color=COL[j],ms=3,label=names[j]);ax[13].plot(cov[j],risk[j,1,:,1],'-o',color=COL[j],ms=3);ax[15].plot(ad['posthoc_drops'],post[j,1],'-o',color=COL[j],ms=3)
    title(12,'Ridge1 | coverage vs R²');ax[12].set(xlabel='Coverage (%)',ylabel='Subset R²');ax[12].legend(fontsize=6,ncol=2);title(13,'Ridge1 | coverage vs MAE');ax[13].set(xlabel='Coverage (%)',ylabel='MAE (log10 Barrer)');bottom=np.zeros(6)
    for k,l in enumerate(['Low tail','Central','High tail']):ax[14].bar(x,100*share[:,1,k],bottom=bottom,color=COL[[0,2,1][k]],label=l);bottom+=100*share[:,1,k]
    ticks(14);title(14,'Ridge1 | target error shares');ax[14].set_ylabel('SSE share (%)');ax[14].legend(fontsize=7);title(15,'Ridge1 | error influence (post hoc)');ax[15].set(xlabel='Highest-error Items omitted',ylabel='Subset R²')
    # Explicit prediction and AD checks alongside the geometric hypothesis.
    met=np.asarray(p['prediction_metrics']['mean'],float);sd=np.asarray(p['prediction_metrics']['sd'],float)
    for k,l in enumerate(['HD','Ridge1']):ax[16].bar(x+(k-.5)*.32,met[:,k,0],.30,yerr=sd[:,k,0],color=COL[[3,0][k]],label=l,capsize=2)
    ticks(16);title(16,'HD vs Ridge1 | prediction');ax[16].set_ylabel('OOF R²');ax[16].legend(fontsize=7)
    for j in range(6):ax[17].plot(range(4),quart[j,1],'-o',color=COL[j],ms=3,label=names[j])
    title(17,'Ridge1 | error by reference AD');ax[17].set(xticks=range(4),xticklabels=['Q1 near','Q2','Q3','Q4 far'],ylabel='MAE (log10 Barrer)');ax[17].legend(fontsize=6,ncol=2)
    itemshare=np.asarray(ad['item_SSE_share'],float)[:,1].mean(0);top=np.argsort(-itemshare)[:10];items=np.asarray(r['cohort']['item_ids']);ax[18].bar(range(len(top)),100*itemshare[top],color=COL[3]);ax[18].set(xticks=range(len(top)),xticklabels=items[top],ylabel='Mean SSE share (%)');ax[18].tick_params(axis='x',rotation=35);title(18,'Highest-error Items | Ridge1')
    for j,t in enumerate(ss):ax[19].scatter(np.full(len(t['seed_partial_rho']),j),t['seed_partial_rho'],color=COL[j],alpha=.75,s=22);ax[19].scatter(j,t['partial_rank_rho'],marker='D',facecolors='none',edgecolors=COL[3],s=45)
    ticks(19);title(19,'Angular association | seed stability');ax[19].set_ylabel('Partial rank rho');ax[19].axhline(0,color=COL[3],lw=.5)
    fig.suptitle(f"5_latent | Stage 4f4: Property-direction angular geometry | {r['cohort']['n_items']} Items / {r['cohort']['n_canonical_groups']} groups\nHeld-out cross-group pairs | fixed distance ranks | conditional dyadic group bootstrap | AD: training reference",fontsize=15,fontweight='bold');fig.savefig(path,dpi=a.plot_dpi);plt.close(fig)

def main():
    m,e=load_parent();a=parse(e);font=e.style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=e.read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Not a 4f4 JSON')
    else:
        with threadpool_limits(limits=a.threads):r=fit(e.synthetic() if a.self_test else e.load(a),a,m,e)
    r['plot_style']=dict(font_requested='Arial',font_actual=font,dpi=a.plot_dpi,palette=COL);r=e.clean(r);buf=json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(buf)>10_000_000:raise ValueError(f'JSON exceeds 10 MB: {len(buf):,} bytes; no truncation')
    png=a.out_dir/(NAME+'.png');js=a.out_dir/(NAME+'.json');draw(r,png,a);js.write_bytes(buf);print(f'Wrote {png}, {js} ({len(buf):,} bytes)',flush=True)

if __name__=='__main__':main()
