#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 4f3: property-oriented coordinate system, honest held-out visualization.
Requires unchanged Stage 3e beside this file. One PNG, JSON and offline HTML.
"""
from __future__ import annotations
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator

NAME='5_latent_4f3_property_oriented_coordinate_system'
PARENT='5_latent_3e_property_aligned_latent_manifold.py'
COL=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#8491B4']
VIEWS=['HD','PCA3','Ridge1','Residual2','Oriented3','Residual HD']
EPS=1e-12

def parent():
    p=Path(__file__).resolve().with_name(PARENT)
    if not p.exists(): raise FileNotFoundError(f'Place unchanged 3e beside this script: {p}')
    s=importlib.util.spec_from_file_location('stage3e',p);e=importlib.util.module_from_spec(s);s.loader.exec_module(e);return e

def parse(e):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['input-1a','input-3a','out-dir','reference-4e','replot-json']:p.add_argument('--'+k,type=Path)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seeds',nargs='+',type=int,default=e.SEEDS);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--teacher-folds',type=int,default=3)
    p.add_argument('--alphas',nargs='+',type=float,default=e.ALPHAS);p.add_argument('--gamma-factors',nargs='+',type=float,default=[.125,.5,1.,2.,8.]);p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--scaling-mode',choices=['stable','original'],default='stable');p.add_argument('--scale-floor-relative',type=float,default=.001);p.add_argument('--z-limit',type=float,default=5.)
    p.add_argument('--plot-dpi',type=int,default=600);p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--display-seed',type=int);p.add_argument('--display-fold',type=int,default=1,help='One-based outer fold for PNG, fixed before looking at results')
    a=p.parse_args();a.root=a.root.resolve();a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json';a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json';a.out_dir=a.out_dir or a.root/('5_latent_4f3_self_test_outputs' if a.self_test else '5_latent_4f3_outputs')
    if min(a.outer_folds,a.inner_folds,a.teacher_folds)<2 or a.threads<1 or a.bootstrap<0 or a.plot_dpi<72 or not 0<a.scale_floor_relative<=1 or a.z_limit<=0 or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not np.isfinite(a.alphas+a.gamma_factors).all() or min(a.alphas+a.gamma_factors)<=0:p.error('Invalid configuration')
    a.alphas=sorted(set(a.alphas));a.gamma_factors=sorted(set(a.gamma_factors));return a

def ridge_alpha(X,y,g,ix,cov,a,e,seed,nfold):
    loss=np.zeros(len(a.alphas))
    for tr,va in e.splits(g,ix,min(nfold,len(np.unique(g[ix]))),seed):
        Z,T=e.prepare(X,tr,va,cov,a)['hd'];p=e.ridge_path(Z@Z.T,T@Z.T,y[tr],a.alphas)[0];loss+=((p-y[va,None])**2).sum(0)
    return a.alphas[int(loss.argmin())]

def sign_rows(V):
    V=V.copy()
    for i,v in enumerate(V):
        if v[np.argmax(abs(v))]<0:V[i]*=-1
    return V

def coordinates(X,y,g,tr,te,cov,a,e,seed,nfold):
    q=e.prepare(X,tr,te,cov,a);Z,T=q['hd'];alpha=ridge_alpha(X,y,g,tr,cov,a,e,seed,nfold)
    _,du=e.ridge_path(Z@Z.T,T@Z.T,y[tr],[alpha]);w=Z.T@du[:,0]
    if np.linalg.norm(w)<=EPS:raise ValueError('Degenerate Ridge axis')
    w=e.orient(w/np.linalg.norm(w),Z,y[tr]);R=Z-np.outer(Z@w,w);S=T-np.outer(T@w,w)
    _,sv,V=np.linalg.svd(Z,full_matrices=False);_,sr,O=np.linalg.svd(R,full_matrices=False)
    if len(sv)<3 or sv[2]<=sv[0]*1e-10 or len(sr)<2 or sr[1]<=sr[0]*1e-10:raise ValueError('Insufficient rank for 3D coordinates')
    P=sign_rows(V[:3]);O=O[:2]-np.outer(O[:2]@w,w);O=sign_rows(np.linalg.qr(O.T)[0].T);B=np.vstack([w,O]);assert np.allclose(B@B.T,np.eye(3),atol=1e-9)
    p,t=Z@P.T,T@P.T;b,c=Z@B.T,T@B.T
    views=[(Z,T),(p,t),(b[:,:1],c[:,:1]),(b[:,1:],c[:,1:]),(b,c),(R,S)]
    # Normalize each block by its training RMS norm for comparable regularization.
    norm=[];vv=[]
    for U,V in views:
        z=np.sqrt(np.mean(np.sum(U*U,axis=1)))
        if z<=EPS:raise ValueError('Degenerate representation')
        norm.append(z);vv.append((U/z,V/z))
    return vv,dict(pca_train=p,pca_test=t,oriented_train=b,oriented_test=c,feature_indices=q['feature_indices'],pca_basis=P,oriented_basis=B,ridge_alpha=alpha,view_rms=norm,axis_energy=np.sum(b*b,axis=0)/np.sum(Z*Z),pca_energy=np.sum(p*p,axis=0)/np.sum(Z*Z),angle_to_PCA3_deg=np.degrees(np.arccos(np.clip(np.linalg.norm(P@w),0,1))),test_clipped_fraction=q['stability_audit']['test_clipped_fraction'])

def paths(U,V,y,a,e):
    return np.stack([e.ridge_path(U@U.T,V@U.T,y,a.alphas)[0]]+[e.ridge_path(*e.rbf_matrices(U,V,f)[:2],y,a.alphas)[0] for f in a.gamma_factors])

def pred(U,V,y,k,ai,a,e):
    K,C=(U@U.T,V@U.T) if k==0 else e.rbf_matrices(U,V,a.gamma_factors[k-1])[:2];return e.ridge_path(K,C,y,[a.alphas[ai]])[0][:,0]

def ad(U,V,g):
    D=cdist(U,U);D[g[:,None]==g[None,:]]=np.inf;near=D.min(1);ref=np.sort([np.median(near[g==v]) for v in np.unique(g)])
    dist=cdist(V,U).min(1);return np.searchsorted(ref,dist,side='right')/len(ref),dist,np.quantile(ref,[.25,.5,.75,.9,.95])

def reference(d,a,e,folds):
    p=a.reference_4e or a.root/'5_latent_4e_outputs/5_latent_4e_band_resolved_property_information_audit.json'
    if a.self_test or not p.exists():
        if a.reference_4e and not p.exists():raise FileNotFoundError(p)
        return {'status':'not supplied','path':str(p)}
    r=e.read(p);c=r['cohort'];params=r['parameters'];ix=[params['seeds'].index(s) for s in a.seeds] if all(s in params['seeds'] for s in a.seeds) else []
    same=list(d['ids'])==c['item_ids'] and list(d['groups'])==c['canonical_groups'] and np.allclose(d['y'],c['CO2_log10_barrer'],atol=1e-8,rtol=0)
    same=same and all(params[k]==getattr(a,k) for k in ['outer_folds','inner_folds','scaling_mode','scale_floor_relative','z_limit']) and bool(ix) and np.array_equal(folds,np.asarray(r['oof']['outer_fold_id'])[ix])
    if not same:raise ValueError('4e cohort/settings/fold mismatch; use matching inputs or explicit different root for an independent test')
    hashes={k:r['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a']}
    if not all(hashes.values()):warnings.warn('4e input hashes differ; only cohort/settings/folds match')
    return dict(status='cohort/settings/folds matched',path=str(p),sha256=e.sha(p),source_hash_match=hashes)

def ad_summary(y,P,AD,tail,e):
    ns,nc,nm,n=P.shape;cuts=np.array([.25,.5,.75,.9,.95,1.]);drops=[0,1,3,5,10];cov=np.zeros((ns,nc,len(cuts)));risk=np.full((ns,nc,nm,len(cuts),2),np.nan);quart=np.full((ns,nc,nm,4),np.nan);bias=np.full((ns,nc,nm,3),np.nan);rho=np.full((ns,nc,nm),np.nan);post=np.full((ns,nc,nm,len(drops)),np.nan);err=P-y;se=err**2;share=np.zeros((nc,nm,3));item=se.mean(0);item/=np.maximum(item.sum(-1,keepdims=True),EPS);top=np.argsort(-item[:,4],axis=1);counts=np.zeros((ns,nc,4),int)
    for s in range(ns):
        for c in range(nc):
            r=AD[s,c,0];q=np.minimum((r*4).astype(int),3)
            counts[s,c]=np.bincount(q,minlength=4)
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
    return dict(cuts=cuts,coverage=e.mean_sd(cov),risk=e.mean_sd(risk),quartile_MAE=e.mean_sd(quart),quartile_counts=counts,target_SSE_share=share,target_bias=e.mean_sd(bias),AD_error_rho=e.mean_sd(rho),item_SSE_share=item,top_item_indices=top[:,:10],posthoc_drops=drops,posthoc_R2=e.mean_sd(post))

def fit(d,a,e):
    y,g=d['y'],d['groups'];n=len(y);ns=len(a.seeds);nc=len(e.SPACES);nm=len(VIEWS);na=len(a.alphas);nk=1+len(a.gamma_factors)
    P=np.full((ns,nc,nm,n),np.nan);fixed=np.full((ns,nc,nm,2,n),np.nan);AD=P.copy();dist=P.copy();folds=np.full((ns,n),-1,int);tail=folds.copy();recs=[];geom=[];counts=np.zeros((nc,nm,nk),int)
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(e.splits(g,np.arange(n),a.outer_folds,seed)):
            folds[si,te]=fi;lo,hi=np.quantile(y[tr],[.1,.9]);tail[si,te]=np.where(y[te]<lo,0,np.where(y[te]>hi,2,1));rec=dict(seed=seed,fold=fi,train_indices=tr,test_indices=te,spaces=[]);gg=[];inner=seed*1009+fi*37+17
            for j,X in enumerate(d['A']):
                cov=d['coverage'][j];loss=np.zeros((nm,nk,na))
                for ii,(it,iv) in enumerate(e.splits(g,tr,a.inner_folds,inner)):
                    v,_=coordinates(X,y,g,it,iv,cov,a,e,seed*100003+fi*1009+ii*37+23,a.teacher_folds)
                    for m,(U,V) in enumerate(v):loss[m]+=np.sum((paths(U,V,y[it],a,e)-y[iv][None,:,None])**2,axis=1)
                v,c=coordinates(X,y,g,tr,te,cov,a,e,inner,a.inner_folds);opts=[]
                for m,(U,V) in enumerate(v):
                    k,ai=np.unravel_index(loss[m].argmin(),loss[m].shape);P[si,j,m,te]=pred(U,V,y[tr],k,ai,a,e);counts[j,m,k]+=1
                    for z,kk in enumerate([np.array([0]),np.arange(1,nk)]):
                        q,b=np.unravel_index(loss[m,kk].argmin(),(len(kk),na));fixed[si,j,m,z,te]=pred(U,V,y[tr],int(kk[q]),b,a,e)
                    pp,dd,th=ad(U,V,g[tr]);AD[si,j,m,te]=pp;dist[si,j,m,te]=dd;opts.append(dict(kernel='Linear' if k==0 else 'RBF',gamma_factor=None if k==0 else a.gamma_factors[k-1],alpha=a.alphas[ai],AD_train_thresholds=th,inner_MSE=loss[m,k,ai]/len(tr)))
                # No combining coordinates across folds: correlation and distance statistics computed separately.
                pp,oo=c['pca_test'],c['oriented_test'];same=g[te][:,None]!=g[tr][None,:];raw=cdist(v[0][1],v[0][0]);nnear=np.argmin(np.where(same,raw,np.inf),axis=1)
                dp=cdist(pp,c['pca_train']);do=cdist(oo,c['oriented_train']);dy=abs(y[te,None]-y[tr][None,:]);
                gg.append([*[e.rho(pp[:,i],y[te]) for i in range(3)],*[e.rho(oo[:,i],y[te]) for i in range(3)],c['angle_to_PCA3_deg'],e.rho(dp[same],raw[same]),e.rho(do[same],raw[same]),e.rho(dp[same],dy[same]),e.rho(do[same],dy[same]),np.mean(abs(y[te]-y[tr][nnear])),*c['axis_energy'],*c['pca_energy']])
                # Store coordinates in original common HD units (not separately rescaled axes).
                for key in ['pca_train','pca_test','oriented_train','oriented_test','pca_basis','oriented_basis']:c[key]=np.round(c[key],8)
                c.update(space=e.SPACES[j],selected=opts);rec['spaces'].append(c)
            recs.append(rec);geom.append(gg);print(f'[4f3] seed {seed}, outer fold {fi+1}/{a.outer_folds}',flush=True)
    assert np.isfinite(P).all() and np.isfinite(fixed).all() and np.isfinite(AD).all() and np.all(folds>=0)
    met=np.array([[[e.metrics(y,p) for p in c] for c in s] for s in P]);fm=np.array([[[[e.metrics(y,p) for p in k] for k in c] for c in s] for s in fixed]);contrasts=[(4,1),(4,2),(4,0),(2,0),(3,2),(5,0)];C=np.stack([P[:,:,i,:] for i,j in contrasts],axis=2);B=np.stack([P[:,:,j,:] for i,j in contrasts],axis=2);ci=[e.group_boot(y,g,C[:,j],B[:,j],a.bootstrap) for j in range(nc)]
    return dict(experiment=NAME,revision='1',target=a.target,source=d['source'],reference_4e=reference(d,a,e,folds),parent_sha256=e.sha(Path(__file__).with_name(PARENT)),parameters={k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','teacher_folds','alphas','gamma_factors','bootstrap','scaling_mode','scale_floor_relative','z_limit']},cohort=dict(item_ids=d['ids'],canonical_groups=g,CO2_log10_barrer=y,n_items=n,n_canonical_groups=len(np.unique(g))),fold_records=recs,oof=dict(predictions=P,fixed_kernel_predictions=fixed,AD_percentiles=AD,nearest_distances=dist,outer_fold_id=folds,target_tail=tail),panel_data=dict(spaces=e.SPACES,views=VIEWS,kernel_labels=['Linear']+[f'RBF {z:g}' for z in a.gamma_factors],metrics_per_seed=met,metrics=e.mean_sd(met),fixed_kernel_metrics=e.mean_sd(fm),selection_counts=counts,contrast_labels=[VIEWS[i]+' - '+VIEWS[j] for i,j in contrasts],contrast_delta=e.mean_sd(np.stack([met[:,:,i,0]-met[:,:,j,0] for i,j in contrasts],axis=2)),contrast_CI=ci,geometry_labels=['PCA PC1 rho','PCA PC2 rho','PCA PC3 rho','Ridge rho','Residual PC1 rho','Residual PC2 rho','Ridge to PCA3 angle deg','PCA3 to HD distance rho','Oriented3 to HD distance rho','PCA3 distance to abs dy rho','Oriented3 distance to abs dy rho','HD nearest train property gap','Ridge energy','Residual PC1 energy','Residual PC2 energy','PCA PC1 energy','PCA PC2 energy','PCA PC3 energy'],geometry_per_fold=geom,geometry=e.mean_sd(geom),application_domain=ad_summary(y,P,AD,tail,e)),limitations=['Each coordinate system fitted on one training fold only; no pooling or alignment of coordinate axes across folds. Colors use measured held-out CO2, not predictions. Train points optional in HTML, explicitly marked.','Ridge1 is a supervised linear score, so visible gradient alone does not establish a sufficient predictive dimension. Residual2 is a variance-based projection of the orthogonal space; Residual HD is a stronger omission control.','Axes use common HD units for visualization; each predictive view is normalized by training RMS norm. RBF bandwidth and alpha, and kernel family, selected by inner CV; Ridge direction alpha selected by sub-inner group CV.','AD uses nearest distinct training group distance distribution, with common HD masks per space for comparisons. Test-label tails and high-error omission are diagnostic only. Subset R2 changes denominator.','Fold-level geometry correlations are descriptive; pairs are dependent, and no significance is claimed. Fixed OOF group bootstrap is conditional on fitted models. Same cohort reused across stages, not independent external validation.'])

def display_record(r,a):
    seed=a.display_seed if a.display_seed is not None else r['parameters']['seeds'][0]
    matches=[q for q in r['fold_records'] if q['seed']==seed and q['fold']==a.display_fold-1]
    if len(matches)!=1:raise ValueError('Display seed/fold does not exist in results')
    return matches[0]

def draw(r,path,a):
    p=r['panel_data'];names=['FTIR full','Fine core','Fine full','RDKit','Polymer','Chain'];y=np.asarray(r['cohort']['CO2_log10_barrer']);record=display_record(r,a);te=np.asarray(record['test_indices']);cmap=LinearSegmentedColormap.from_list('property',[COL[3],COL[1],COL[4],COL[0]]);norm=Normalize(y.min(),y.max());fig=plt.figure(figsize=(20,22),layout='constrained');gs=fig.add_gridspec(6,4);ax=[]
    # First three rows: matched held-out samples; no all-data supervised view.
    for j,s in enumerate(record['spaces']):
        for k,(key,labels) in enumerate([('pca_test',['PC1','PC2','PC3']),('oriented_test',['Ridge1','Residual PC1','Residual PC2'])]):
            i=2*j+k;z=np.asarray(s[key]);q=fig.add_subplot(gs[i//4,i%4],projection='3d');q.scatter(*z.T,c=y[te],cmap=cmap,norm=norm,s=22,depthshade=False,edgecolors='white',linewidths=.25);q.set(xlabel=labels[0],ylabel=labels[1],zlabel=labels[2]);q.tick_params(labelsize=6,pad=0);q.xaxis.set_major_locator(MaxNLocator(3));q.yaxis.set_major_locator(MaxNLocator(3));q.zaxis.set_major_locator(MaxNLocator(3));q.set_title(f'({chr(97+i)}) {names[j]} | '+('PCA3' if k==0 else 'Oriented3'),loc='left',fontsize=10);q.view_init(22,-60);span=max(np.ptp(z,axis=0).max(),1e-4);mid=(z.max(0)+z.min(0))/2; q.set_xlim(mid[0]-span/2,mid[0]+span/2);q.set_ylim(mid[1]-span/2,mid[1]+span/2);q.set_zlim(mid[2]-span/2,mid[2]+span/2);q.set_box_aspect((1,1,1));ax.append(q)
    fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=ax,location='right',shrink=.65,pad=.01,label=r'Measured CO$_2$ log$_{10}$ Barrer')
    ax=[fig.add_subplot(gs[i//4,i%4]) for i in range(12,24)];x=np.arange(6);m=np.asarray(p['metrics']['mean'],float);s=np.asarray(p['metrics']['sd'],float);w=.13
    for i,v in enumerate(VIEWS):ax[0].bar(x+(i-2.5)*w,m[:,i,0],w,color=COL[i],yerr=s[:,i,0],capsize=1.5,label=v)
    ax[0].set(ylabel='OOF R$^2$',title='(m) Predictive performance');ax[0].legend(ncol=2,fontsize=7);ax[0].axhline(0,color=COL[3],lw=.5)
    delta=np.asarray(p['contrast_delta']['mean']);ci=np.asarray(p['contrast_CI'],float) if p['contrast_CI'][0] is not None else None
    for i in range(3):
        xx=x+(i-1)*.22;ax[1].scatter(xx,delta[:,i],color=COL[i],label=p['contrast_labels'][i]);
        if ci is not None:ax[1].vlines(xx,ci[:,i,0],ci[:,i,1],color=COL[i],lw=1)
    ax[1].axhline(0,color=COL[3],lw=.6);ax[1].set(ylabel='Paired delta R$^2$',title='(n) Oriented3 | paired contrasts');ax[1].legend(fontsize=7)
    geom=np.asarray(p['geometry']['mean'],float);gsd=np.asarray(p['geometry']['sd'],float);absrho=np.abs(np.asarray(p['geometry_per_fold'],float)[:,:,3:6]);rho_mean=np.nanmean(absrho,axis=0);rho_sd=np.nanstd(absrho,axis=0,ddof=1)
    for k in range(3):ax[2].bar(x+(k-1)*.23,rho_mean[:,k],.22,color=COL[k],yerr=rho_sd[:,k],label=['Ridge1','Residual PC1','Residual PC2'][k],capsize=1.5)
    ax[2].axhline(0,color=COL[3],lw=.6);ax[2].set(ylabel='Held-out |Spearman rho|',title='(o) Coordinate-property association');ax[2].legend(fontsize=7)
    ax[3].bar(x,geom[:,6],color=COL,yerr=gsd[:,6],capsize=2);ax[3].set(ylim=(0,90),ylabel='Angle (degrees)',title='(p) Ridge axis vs PCA3 subspace')
    for i,(k,l) in enumerate([(9,'PCA3'),(10,'Oriented3')]):ax[4].bar(x+(i-.5)*.32,geom[:,k],.3,color=COL[i],yerr=gsd[:,k],label=l,capsize=2)
    ax[4].set(ylabel='Distance vs |delta y| rho',title='(q) Held-out to train geometry');ax[4].legend(fontsize=7);ax[4].axhline(0,color=COL[3],lw=.5)
    bottom=np.zeros(6)
    for i in range(3):ax[5].bar(x,geom[:,12+i],bottom=bottom,color=COL[i],label=['Ridge','Residual PC1','Residual PC2'][i]);bottom+=geom[:,12+i]
    ax[5].set(ylim=(0,1),ylabel='Fraction of HD energy',title='(r) Oriented3 retained energy');ax[5].legend(fontsize=7)
    for q in ax[:6]:q.set_xticks(x,names,rotation=25,ha='right');q.grid(axis='y',alpha=.12)
    ad=p['application_domain'];cov=np.asarray(ad['coverage']['mean'])*100;risk=np.asarray(ad['risk']['mean']);quart=np.asarray(ad['quartile_MAE']['mean']);share=np.asarray(ad['target_SSE_share']);post=np.asarray(ad['posthoc_R2']['mean']);items=np.asarray(r['cohort']['item_ids']);top=np.asarray(ad['top_item_indices']);itemshare=np.asarray(ad['item_SSE_share']);bias=np.asarray(ad['target_bias']['mean']);
    for j in range(6):
        for k in range(2):ax[6+k].plot(cov[j],risk[j,4,:,k],'-o',ms=2.5,color=COL[j],label=names[j])
        ax[8].plot(range(4),quart[j,4],'-o',ms=3,color=COL[j],label=names[j]);ax[11].plot(ad['posthoc_drops'],post[j,4],'-o',ms=3,color=COL[j],label=names[j]);
    ax[6].set(xlabel='Coverage (%)',ylabel='Subset R$^2$',title='(s) Oriented3 | common HD AD');ax[7].set(xlabel='Coverage (%)',ylabel='Subset MAE',title='(t) Oriented3 | coverage-risk');ax[8].set(xticks=range(4),xticklabels=['Q1 near','Q2','Q3','Q4 far'],ylabel='MAE',title='(u) Error by training-reference AD');ax[11].set(xlabel='Highest-error Items omitted',ylabel='Subset R$^2$',title='(x) Post hoc influence (not validation)')
    for q in [ax[6],ax[7],ax[8],ax[11]]:q.legend(ncol=2,fontsize=6);q.grid(alpha=.12)
    bottom=np.zeros(6)
    for i in range(3):ax[9].bar(x,share[:,4,i]*100,bottom=bottom,color=COL[[0,2,1][i]],label=['Low tail','Central','High tail'][i]);bottom+=share[:,4,i]*100
    ax[9].set(xticks=x,xticklabels=names,ylabel='SSE share (%)',title='(v) Oriented3 | target extremes');ax[9].tick_params(axis='x',rotation=25);ax[9].legend(fontsize=7)
    # Show top Items averaged over spaces, not selected by whichever model wins.
    avg=itemshare[:,4].mean(0);ix=np.argsort(-avg)[:10];ax[10].bar(range(len(ix)),avg[ix]*100,color=COL[3]);ax[10].set(xticks=range(len(ix)),xticklabels=items[ix],ylabel='Mean SSE share (%)',title='(w) Highest-error Items | six spaces');ax[10].tick_params(axis='x',rotation=40)
    fig.suptitle(f"5_latent | Stage 4f3: Property-oriented coordinate system | {r['cohort']['n_items']} Items / {r['cohort']['n_canonical_groups']} groups\n3D: held-out measured targets, fixed seed {record['seed']} / fold {record['fold']+1}; metrics: all outer folds | AD: training-group reference",fontsize=15,fontweight='bold');fig.savefig(path,dpi=a.plot_dpi);plt.close(fig)

def html(r,path,a):
    try:from plotly.offline import get_plotlyjs
    except ImportError as exc:raise RuntimeError('Install Plotly: python -m pip install plotly') from exc
    # Only display payload; no basis vectors or giant raw arrays needed in HTML.
    recs=[{k:q[k] for k in ['seed','fold','train_indices','test_indices']}|{'spaces':[{k:s[k] for k in ['space','pca_train','pca_test','oriented_train','oriented_test','ridge_alpha','angle_to_PCA3_deg']} for s in q['spaces']]} for q in r['fold_records']]
    payload=dict(records=recs,ids=r['cohort']['item_ids'],groups=r['cohort']['canonical_groups'],y=r['cohort']['CO2_log10_barrer'],spaces=r['panel_data']['spaces'],display_seed=display_record(r,a)['seed'],display_fold=a.display_fold-1,views=VIEWS,predictions=r['oof']['predictions'],ad=r['oof']['AD_percentiles'],seeds=r['parameters']['seeds'])
    data=json.dumps(payload,ensure_ascii=True,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    template='''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>5_latent 4f3 | Property-oriented coordinate system</title><style>
body{font:15px Arial,sans-serif;color:#263653;margin:24px;background:#fafbfc}h1{font-size:24px;margin-bottom:8px}p{max-width:1100px;line-height:1.5}label{display:inline-block;margin:8px 16px 8px 0}select{padding:6px;border:1px solid #b5c0d0;border-radius:4px;background:white;color:inherit}#plots{display:grid;grid-template-columns:1fr 1fr;gap:12px}.plot{height:620px;min-width:0;background:white;border:1px solid #e2e7ef;border-radius:5px}#stats{padding:12px;background:white;border:1px solid #e2e7ef;margin-top:12px}@media(max-width:850px){#plots{grid-template-columns:1fr}.plot{height:500px}} </style><script>__PLOTLY__</script></head><body><h1>5_latent | Stage 4f3: Property-oriented coordinate system</h1><p>Compare ordinary PCA3 with Ridge property axis + two orthogonal residual PCs. Both plots share the same held-out Items and measured CO2 color scale. Each fold has its own fitted coordinate system; do not combine coordinates across folds. Drag to rotate, scroll to zoom, hover for Item, true target, prediction and AD percentile.</p><label>Latent space <select id="space"></select></label><label>Seed <select id="seed"></select></label><label>Outer fold <select id="fold"></select></label><label><input id="train" type="checkbox"> Show training Items (gray)</label><label><input id="robust" type="checkbox"> Color scale: 5th–95th percentile (tails clipped)</label><div id="plots"><div id="pca" class="plot"></div><div id="ori" class="plot"></div></div><div id="stats"></div><script id="data" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent), $=x=>document.getElementById(x);function options(el,vals,labels){el.replaceChildren();vals.forEach((v,i)=>{let o=document.createElement('option');o.value=v;o.textContent=labels?labels[i]:v;el.append(o)})}options($('space'),D.spaces.map((_,i)=>i),D.spaces);options($('seed'),D.seeds);$('seed').value=D.display_seed;function folds(){let fs=D.records.filter(r=>r.seed==+$('seed').value).map(r=>r.fold);options($('fold'),fs,fs.map(f=>f+1))}folds();$('fold').value=D.display_fold;
const ymin=Math.min(...D.y),ymax=Math.max(...D.y),ys=[...D.y].sort((a,b)=>a-b),cs=[[0,'#3C5488'],[.35,'#4DBBD5'],[.7,'#F39B7F'],[1,'#E64B35']];function trace(z,ix,isTrain,mi,si,j){return {type:'scatter3d',mode:'markers',name:isTrain?'Training':'Held-out',x:z.map(a=>a[0]),y:z.map(a=>a[1]),z:z.map(a=>a[2]),customdata:ix.map(i=>[D.ids[i],D.y[i],isTrain?'training':D.predictions[si][j][mi][i].toFixed(3),isTrain?'n/a':D.ad[si][j][mi][i].toFixed(3)]),hovertemplate:'Item %{customdata[0]}<br>Measured log10 Barrer: %{customdata[1]:.3f}<br>OOF prediction: %{customdata[2]}<br>AD percentile: %{customdata[3]}<br>x=%{x:.3f}, y=%{y:.3f}, z=%{z:.3f}<extra>%{fullData.name}</extra>',marker:isTrain?{size:3,color:'#8491B4',opacity:.25}:{size:6,color:ix.map(i=>D.y[i]),colorscale:cs,cmin:$('robust').checked?ys[Math.floor(.05*(ys.length-1))]:ymin,cmax:$('robust').checked?ys[Math.ceil(.95*(ys.length-1))]:ymax,showscale:true,colorbar:{title:{text:'Measured<br>log10 Barrer'},thickness:12,len:.7},line:{color:'white',width:.5},opacity:.95}}}
function draw(){let j=+$('space').value,si=D.seeds.indexOf(+$('seed').value),r=D.records.find(r=>r.seed==+$('seed').value&&r.fold==+$('fold').value),s=r.spaces[j];for(let [id,pre,title,labs,mi] of [['pca','pca','PCA3',['PC1','PC2','PC3'],1],['ori','oriented','Property-oriented 3D',['Ridge1','Residual PC1','Residual PC2'],4]]){let traces=[];if($('train').checked)traces.push(trace(s[pre+'_train'],r.train_indices,true,mi,si,j));traces.push(trace(s[pre+'_test'],r.test_indices,false,mi,si,j));Plotly.react(id,traces,{title:{text:title+' | '+s.space,font:{size:17}},font:{family:'Arial, sans-serif',color:'#3C5488'},margin:{l:0,r:0,b:0,t:55},scene:{xaxis:{title:labs[0]},yaxis:{title:labs[1]},zaxis:{title:labs[2]},aspectmode:'data',camera:{eye:{x:1.55,y:1.55,z:1.2}}},showlegend:true,legend:{x:0,y:1},uirevision:s.space+'-'+r.seed+'-'+r.fold},{responsive:true,displaylogo:false})}let yy=r.test_indices.map(i=>D.y[i]);let den=yy.reduce((a,b)=>a+(b-yy.reduce((x,y)=>x+y,0)/yy.length)**2,0);function r2(m){let se=r.test_indices.reduce((v,i)=>v+(D.y[i]-D.predictions[si][j][m][i])**2,0);return den>0?(1-se/den).toFixed(3):'n/a'}$('stats').textContent=`Held-out Items: ${r.test_indices.length} | Seed ${r.seed}, fold ${r.fold+1} | Ridge alpha: ${s.ridge_alpha} | Ridge-to-PCA3 angle: ${s.angle_to_PCA3_deg.toFixed(1)}° | Fold-only R²: PCA3 ${r2(1)}, Ridge1 ${r2(2)}, Oriented3 ${r2(4)}, HD ${r2(0)}. Fold-only R² can be unstable; use aggregate JSON for performance conclusions.`}
$('seed').onchange=()=>{folds();draw()};for(let id of ['space','fold','train','robust'])$(id).onchange=draw;draw();</script></body></html>'''
    path.write_text(template.replace('__PLOTLY__',get_plotlyjs()).replace('__DATA__',data),encoding='utf-8')

def main():
    e=parent();a=parse(e);font=e.style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=e.read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Not a 4f3 JSON')
    else:
        with threadpool_limits(limits=a.threads):r=fit(e.synthetic() if a.self_test else e.load(a),a,e)
    display=display_record(r,a);r['plot_style']=dict(font_requested='Arial',font_actual=font,dpi=a.plot_dpi,palette=COL,display_seed=display['seed'],display_fold_one_based=display['fold']+1);r=e.clean(r);buf=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(buf)>10_000_000:raise ValueError(f'JSON exceeds 10 MB: {len(buf):,} bytes; no truncation')
    png=a.out_dir/(NAME+'.png');ht=a.out_dir/(NAME+'.html');js=a.out_dir/(NAME+'.json');draw(r,png,a);html(r,ht,a);js.write_bytes(buf);print(f'Wrote {png}, {ht}, {js} ({len(buf):,} JSON bytes)',flush=True)
    for name,row in zip(r['panel_data']['spaces'],r['panel_data']['metrics']['mean']):print(name,dict(zip(VIEWS,np.round(np.asarray(row)[:,0],4))))
    print('4e reference:',r['reference_4e'])

if __name__=='__main__':main()
