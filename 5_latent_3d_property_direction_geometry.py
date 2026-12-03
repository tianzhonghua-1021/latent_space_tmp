#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3d: nonlinear CO2 property direction geometry. Standalone, six representations.
Nested RBF kernel ridge, training-only active subspaces and held-out gradient diagnostics.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import warnings
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, cdist
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

NAME='5_latent_3d_property_direction_geometry'
SPACES=['FTIR full','FTIR fine_core','FTIR fine_full','RDKit','Polymer','Chain']
SHORT=['FTIR full','Fine core','Fine full','RDKit','Polymer','Chain']
# Fixed representation colors, identical in every panel.
PALETTE=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#8491B4']
COLORS=dict(zip(SPACES,PALETTE))
INK=PALETTE[3]; EPS=1e-12; DPI=600; LIMIT=10_000_000
ALPHAS=[.001,.01,.1,1.,10.,100.]
SEEDS=[40,42,123,2025,2026]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,Path):return str(x)
    if isinstance(x,(bool,np.bool_)):return bool(x)
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--input-1a',type=Path)
    p.add_argument('--input-3a',type=Path)
    p.add_argument('--out-dir',type=Path)
    p.add_argument('--target',choices=['CO2'],default='CO2')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--outer-folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--alphas',nargs='+',type=float,default=ALPHAS)
    p.add_argument('--bootstrap',type=int,default=2000,help='Group bootstrap on fixed OOF scores, conditional diagnostic only')
    p.add_argument('--allow-font-fallback',action='store_true')
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--scaling-mode',choices=['stable','original'],default='stable',help='Original reproduces 3b preprocessing; stable applies fold-local scale floor and clipping')
    p.add_argument('--scale-floor-relative',type=float,default=1e-3,help='Minimum scale relative to max absolute imputed training feature value')
    p.add_argument('--z-limit',type=float,default=5.,help='Symmetric cap on standardized train and validation features, before train recentering')
    p.add_argument('--replot-json',type=Path)
    p.add_argument('--input-3b',type=Path,help='Optional stable 3b JSON for exact fold/metric verification')
    p.add_argument('--gamma-factors',nargs='+',type=float,default=[.125,.5,1.,2.,8.])
    p.add_argument('--tangent-neighbors',type=int,default=12)
    p.add_argument('--tangent-dim',type=int,default=3)
    p.add_argument('--permutations',type=int,default=0,help='Optional conditional training-label permutation diagnostic, not a formal nested test')
    a=p.parse_args();a.root=a.root.resolve()
    if not a.gamma_factors or not np.isfinite(a.gamma_factors).all() or min(a.gamma_factors)<=0 or a.tangent_neighbors<3 or a.tangent_dim<1 or a.permutations<0:p.error('Invalid RBF/tangent/permutation settings')
    a.gamma_factors=sorted(set(a.gamma_factors))
    if a.threads<1 or a.outer_folds<2 or a.inner_folds<2 or a.bootstrap<0 or not a.seeds or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not a.alphas or not np.isfinite(a.alphas).all() or min(a.alphas)<=0:p.error('Invalid configuration')
    if not np.isfinite([a.scale_floor_relative,a.z_limit]).all() or not 0<a.scale_floor_relative<=1 or a.z_limit<=0:p.error("Invalid stability parameters")
    a.alphas=sorted(set(a.alphas))
    a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json'
    a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json'
    a.out_dir=a.out_dir or a.root/('5_latent_3d_self_test_outputs' if a.self_test else '5_latent_3d_outputs')
    return a


def load(a):
    j=read(a.input_1a);h=read(a.input_3a);s=j['source'];c=j['cohort'];hc=h['cohort']
    if j['experiment']!='5_latent_1a_data_space_audit' or h['experiment']!='5_latent_3a_common_scale_geometry' or j['target']!=a.target or h['target']!=a.target:raise ValueError('Input experiment/target mismatch')
    if s['mode']!='fresh_from_original_sources' or s['historical_result_files_read']!=[] or h['source']['mode']!='fresh_from_original_sources' or h['source']['historical_result_files_read']!=[]:raise ValueError('Require fresh 1a/3a inputs')
    if sha(a.input_1a)!=h['source']['input_1a']['sha256']:raise ValueError('1a hash differs from 3a provenance. Use matching inputs.')
    if j['parameters']['preprocess']!='raw' or h['parameters']['preprocess']!='standardized':raise ValueError('3b expects raw 1a and standardized 3a')
    ids=np.asarray(hc['item_ids'],str);groups=np.asarray(hc['canonical_groups'],str);y=np.asarray(hc['CO2_log10_barrer'],float)
    allids=np.asarray(c['item_ids'],str);lookup={k:i for i,k in enumerate(allids)}
    if len(lookup)!=len(allids) or len(set(ids))!=len(ids) or len(ids)!=len(y) or len(groups)!=len(ids) or not np.isfinite(y).all():raise ValueError('Invalid 3a cohort')
    if not set(ids).issubset(set(map(str,c['common_item_ids']))):raise ValueError('3a cohort outside 1a common cohort')
    ix=np.array([lookup[k] for k in ids]);y1=np.asarray(c['actual_log10_barrer'],float)[ix]
    if not np.allclose(y,y1,rtol=0,atol=1e-10):raise ValueError('CO2 label mismatch')
    canon={str(r['Item']):r['canonical_psmiles'] for r in s['chain']['Item_audit']}
    if list(groups)!=[canon.get(k) or 'Item:'+k for k in ids]:raise ValueError('Canonical-group mismatch')
    A={};names={}
    for key in ['FTIR','RDKit','Polymer','Chain']:
        v=np.asarray(j['reconstructed_Item_blocks'][key],float)
        if v.shape!=(len(allids),j['coverage'][key]['raw_dim']) or np.isinf(v).any():raise ValueError('Invalid raw block '+key)
        A['FTIR full' if key=='FTIR' else key]=v[ix]
    names['FTIR full']=[f'{z:.8g}' for z in j['FTIR_grid_cm1']]
    names['RDKit']=s['RDKit_names'];names['Polymer']=[f'emb_{i}' for i in range(A['Polymer'].shape[1])]
    names['Chain']=s['chain']['geometry_names']+s['chain']['topology_names']
    f=h['fine_audit'];M=np.asarray(f['Item_features_matched'],float);bands=f['bands_cm1'];features=f['features']
    if M.shape!=(len(ids),len(bands),len(features)) or np.isinf(M).any():raise ValueError('Invalid native fine feature tensor')
    for key,fs in [('FTIR fine_core',f['core_features']),('FTIR fine_full',f['full_features'])]:
        A[key]=M[:,:,[features.index(z) for z in fs]].reshape(len(ids),-1)
        names[key]=[f'{lo}-{hi} | {z}' for lo,hi in bands for z in fs]
    panels={v['space']:v for v in h['panel_data'].values()}
    for k in SPACES:
        if len(names[k])!=A[k].shape[1] or panels[k]['item_ids']!=ids.tolist() or panels[k]['raw_dim']!=A[k].shape[1]:raise ValueError('Space schema mismatch '+k)
    cover=[h['parameters']['fine_column_coverage'] if 'fine_' in k else j['parameters']['min_column_coverage'] for k in SPACES]
    # Descriptive geometry only, never used as a training feature or tuning criterion.
    hd=np.eye(6);ld=np.eye(6)
    for i,k in enumerate(SPACES):
        for l in range(i+1,6):
            hd[i,l]=hd[l,i]=rho(panels[k]['pairwise_HD_normalized'],panels[SPACES[l]]['pairwise_HD_normalized'])
            ld[i,l]=ld[l,i]=rho(panels[k]['pairwise_3D_normalized'],panels[SPACES[l]]['pairwise_3D_normalized'])
    source={'mode':'fresh_1a_plus_native_3a','1a':{'path':str(a.input_1a.resolve()),'sha256':sha(a.input_1a)},'3a':{'path':str(a.input_3a.resolve()),'sha256':sha(a.input_3a)},'historical_4_latent_outputs_read':[],'fine_features':'3a native per-Item feature tensor before column filtering or imputation','cohort_conditioning':'Fixed previously matched 3a cohort; no additional outcome-based sample selection'}
    return dict(ids=ids,groups=groups,y=y,A=[A[k] for k in SPACES],names=[names[k] for k in SPACES],coverage=cover,hd=hd,ld=ld,source=source)


def corr(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);a=a-a.mean();b=b-b.mean();d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/d) if d>EPS else np.nan

def rho(a,b):return corr(rankdata(a),rankdata(b))

def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p);e=y-p;den=np.sum((y-y.mean())**2)
    return np.array([1-np.sum(e*e)/den if den>EPS else np.nan,np.mean(abs(e)),rho(y,p)])

def matrix(scores):
    return np.array([[rho(x,y) for y in scores] for x in scores])


def splits(groups,ix,n,seed):
    """Seeded, size-balanced group partition; no group crosses a fold."""
    groups=np.asarray(groups);ix=np.asarray(ix,int);keys,inv=np.unique(groups[ix],return_inverse=True);counts=np.bincount(inv)
    if len(keys)<n:raise ValueError(f'Only {len(keys)} groups for {n} folds')
    rng=np.random.default_rng(seed);order=rng.permutation(len(keys));order=order[np.argsort(-counts[order],kind='stable')]
    bins=[[] for _ in range(n)];sizes=np.zeros(n,int)
    for q in order:
        k=int(rng.choice(np.flatnonzero(sizes==sizes.min())));bins[k].append(q);sizes[k]+=counts[q]
    for k,b in enumerate(bins):
        te=np.isin(inv,b);tr=ix[~te];va=ix[te]
        assert not set(groups[tr])&set(groups[va]) and len(tr) and len(va)
        yield tr,va


def prepare(A,tr,te,coverage,a):
    """Training-only selection, imputation, scale floor, bounded transform, PCA.
    Guard applied identically to training and validation rows. Center after clipping
    using training mean only, so kernel intercept remains exactly the training y mean.
    """
    B=A[tr];ix=np.flatnonzero(np.isfinite(B).mean(0)>=coverage)
    if not len(ix):raise ValueError('No eligible training columns')
    B=B[:,ix];med=np.nanmedian(B,0);B=np.where(np.isfinite(B),B,med);mu=B.mean(0);sd=B.std(0)
    magnitude=np.max(np.abs(B),0)
    keep=sd>1e-8*np.maximum(1.,magnitude);ix=ix[keep];med=med[keep];mu=mu[keep];sd=sd[keep];magnitude=magnitude[keep]
    if len(ix)<1:raise ValueError('No varying training columns')
    C=B[:,keep];D=np.where(np.isfinite(A[te][:,ix]),A[te][:,ix],med)
    rawZ=(C-mu)/sd;rawT=(D-mu)/sd
    scale=np.maximum(sd,a.scale_floor_relative*magnitude) if a.scaling_mode=='stable' else sd.copy()
    Z=(C-mu)/scale;T=(D-mu)/scale
    if not all(np.isfinite(x).all() for x in (rawZ,rawT,Z,T)):raise FloatingPointError('Invalid standardized values')
    before=float(np.max(np.abs(T)));guard_train=np.abs(Z)>a.z_limit;guard_test=np.abs(T)>a.z_limit
    if a.scaling_mode=='stable':
        Z=np.clip(Z,-a.z_limit,a.z_limit);T=np.clip(T,-a.z_limit,a.z_limit)
    else:
        guard_train[:]=False;guard_test[:]=False
    after=float(np.max(np.abs(T)));center=Z.mean(0) if a.scaling_mode=='stable' else np.zeros(len(ix))
    Z=Z-center;T=T-center
    # Bounded standardized coordinates are not a hard bound on output predictions.
    hd_norm=np.sqrt(np.mean(np.sum(Z*Z,1)))
    if hd_norm<=EPS:raise ValueError('Zero training block norm after guard')
    Zhd=Z/hd_norm;Thd=T/hd_norm
    _,sv,V=np.linalg.svd(Z,full_matrices=False);rank=int(np.sum(sv>sv[0]*max(Z.shape)*np.finfo(float).eps));k=min(3,rank)
    if k<1:raise ValueError('Zero training rank')
    V=V[:k];Z3=Z@V.T;T3=T@V.T;pca_norm=np.sqrt(np.mean(np.sum(Z3*Z3,1)))
    if pca_norm<=EPS:raise ValueError('Zero training PCA norm')
    Z3/=pca_norm;T3/=pca_norm
    # Compact feature-level audit of the largest raw extrapolations (not used for tuning).
    flat=np.argsort(-np.abs(rawT).ravel(),kind='stable')[:10];rr,cc=np.unravel_index(flat,rawT.shape)
    top=[{'row_index':int(te[r]),'feature_index':int(ix[c]),'raw_value':float(D[r,c]),'train_mean':float(mu[c]),'train_sd':float(sd[c]),'effective_scale':float(scale[c]),'raw_z':float(rawT[r,c]),'guarded_z_centered':float(T[r,c]),'clipped':bool(guard_test[r,c]),'imputed':bool(not np.isfinite(A[te[r],ix[c]]))} for r,c in zip(rr,cc)]
    audit={'raw_test_max_abs_z':float(np.max(np.abs(rawT))),'after_floor_test_max_abs_z':before,'after_guard_test_max_abs_z':after,'after_center_test_max_abs_z':float(np.max(np.abs(T))),'scale_floor_feature_count':int(np.sum(scale>sd)),'train_clipped_count':int(guard_train.sum()),'test_clipped_count':int(guard_test.sum()),'test_clipped_fraction':float(guard_test.mean()),'test_items_clipped_count':int(guard_test.any(1).sum()),'test_clipped_rows':te[guard_test.any(1)],'top_raw_extrapolations':top}
    return {'hd':(Zhd,Thd),'pca':(Z3,T3),'feature_indices':ix,'hd_norm':hd_norm,'pca_norm':pca_norm,'basis':V,'train_rank':rank,'variance_3':np.sum(sv[:k]**2)/np.sum(sv**2),'test_max_abs_z':after,'imputed_test_fraction':np.mean(~np.isfinite(A[te][:,ix])),'stability_audit':audit}


def ridge_path(K,C,y,alphas):
    """Train-centered y and kernel, intercept = training mean."""
    lam,U=np.linalg.eigh((K+K.T)/2);lam=np.maximum(lam,0.)
    mean=y.mean();target=U.T@(y-mean)
    dual=U@(target[:,None]/(lam[:,None]+np.asarray(alphas)[None,:]))
    pred=C@dual+mean
    if not np.isfinite(pred).all():raise FloatingPointError('Nonfinite predictions')
    return pred,dual



def style(a):
    try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
    except ValueError:
        if not a.allow_font_fallback:raise RuntimeError('Arial unavailable; install Arial or use --allow-font-fallback for diagnostics')
        font='DejaVu Sans';warnings.warn('Diagnostic font fallback: '+font)
    plt.rcParams.update({'font.family':font,'font.sans-serif':[font],'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold','mathtext.default':'regular','axes.unicode_minus':False,'font.size':9,'axes.titlesize':11,'axes.titleweight':'bold','axes.labelcolor':INK,'axes.titlecolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.spines.top':False,'axes.spines.right':False,'legend.fontsize':8})
    return font



def synthetic():
    rng=np.random.default_rng(40);n=48;ids=np.array([str(i) for i in range(n)]);g=np.array([f'g{i//2}' for i in range(n)]);u=rng.normal(size=n);v=rng.normal(size=n);y=1.2*u+.9*v+rng.normal(0,.25,n)
    A=[np.c_[u+rng.normal(0,.2,n),rng.normal(size=(n,12))],np.c_[u+rng.normal(0,.5,n),rng.normal(size=(n,8))],np.c_[u+rng.normal(0,.3,n),rng.normal(size=(n,10))],np.c_[u,rng.normal(size=(n,4))],np.c_[u+.4*v,rng.normal(size=(n,8))],np.c_[v,rng.normal(size=(n,7))]]
    A[1][0,2]=np.nan;A[1][:,3]=1.+rng.normal(0,1e-4,n);A[1][0,3]=1.5;A[2][:,3]=A[1][:,3];A[5][:,-1]=1;names=[[f'f{j}' for j in range(z.shape[1])] for z in A]
    hd=matrix([pdist(np.nan_to_num(z)) for z in A]);ld=hd.copy()
    return dict(ids=ids,groups=g,y=y,A=A,names=names,coverage=[.8,.5,.5,.8,.8,.8],hd=hd,ld=ld,source={'mode':'synthetic','historical_4_latent_outputs_read':[]})



def mean_sd(a):
    a=np.asarray(a,float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return {'mean':np.nanmean(a,0),'sd':np.nanstd(a,0,ddof=1 if len(a)>1 else 0)}


def group_boot(y,g,p,b,nboot):
    """Paired conditional group bootstrap, fixed OOF predictions, no refitting.
    Each replicate resamples canonical groups, preserving all Items in each group.
    Seeds are averaged at the metric level, not treated as independent samples.
    """
    if nboot<=0:return None
    rng=np.random.default_rng(3103);groups=np.unique(g);indices=[np.flatnonzero(g==q) for q in groups];out=[]
    for _ in range(nboot):
        ix=np.concatenate([indices[i] for i in rng.integers(len(groups),size=len(groups))]);yy=y[ix];den=np.sum((yy-yy.mean())**2)
        if den<=EPS:continue
        pe=p[:,:,ix]-yy;be=b[:,:,ix]-yy
        out.append(np.mean(np.sum(be*be-pe*pe,axis=2)/den,axis=0))
    if not out:return None
    return np.quantile(np.asarray(out),[.025,.975],axis=0).T



DIMS=[1,3,5]
MODELS=['HD RBF']+[f'Active{k}' for k in DIMS]+[f'PCA{k}' for k in DIMS]
RANKS=[1,2,3,5,10,20,40]


def rbf_matrices(Z,T,factor):
    d=pdist(Z,'sqeuclidean');positive=d[d>EPS]
    if not len(positive):raise ValueError('No positive training distances')
    gamma=factor/np.median(positive)
    return np.exp(-gamma*cdist(Z,Z,'sqeuclidean')),np.exp(-gamma*cdist(T,Z,'sqeuclidean')),float(gamma)


def grad(Z,Q,dual,gamma):
    # f(q)=mean(y_train)+sum_i dual_i exp(-gamma ||q-z_i||^2)
    W=np.exp(-gamma*cdist(Q,Z,'sqeuclidean'))*dual[None,:]
    return 2*gamma*(W@Z-W.sum(1)[:,None]*Q)


def basis(X):
    _,s,V=np.linalg.svd(X,full_matrices=False)
    if not len(s) or s[0]<=EPS:return np.empty((0,X.shape[1])),np.empty(0)
    k=int(np.sum(s>s[0]*max(X.shape)*np.finfo(float).eps));return V[:k],s[:k]**2


def fraction(G,V,k):
    den=np.sum(G*G,1);num=np.sum((G@V[:k].T)**2,1)
    return np.divide(num,den,out=np.full(len(G),np.nan),where=den>EPS**2).clip(0,1)


def principal(A,P,k):
    n=min(k,len(A),len(P))
    if n==0:return np.nan,np.nan,np.nan,0
    s=np.linalg.svd(A[:n]@P[:n].T,compute_uv=False).clip(0,1)
    theta=np.degrees(np.arccos(s));return float(theta.mean()),float(theta.max()),float(np.mean(s*s)),n


def tangent(Z,T,G,groups_train,groups_test,a):
    # No held-out neighbors. Exclude same canonical structure even for future alternative folds.
    D=cdist(T,Z,'sqeuclidean');out=[];rank=[];dist=[]
    for i,g in enumerate(G):
        ix=np.argsort(D[i],kind='stable');ix=ix[groups_train[ix]!=groups_test[i]][:a.tangent_neighbors]
        V,_=basis(Z[ix]-Z[ix].mean(0));k=min(a.tangent_dim,len(V));rank.append(k);dist.append(np.sqrt(D[i,ix[0]]))
        out.append(fraction(g[None,:],V,k)[0] if k else np.nan)
    return np.array(out),np.array(rank),np.array(dist)


def group_permute(y,g,rng):
    # Exchange whole group label vectors only between equal-size groups.
    groups=[np.flatnonzero(g==k) for k in np.unique(g)];out=y.copy()
    for size in set(map(len,groups)):
        blocks=[q for q in groups if len(q)==size]
        for a,b in zip(blocks,rng.permutation(len(blocks))):out[a]=y[blocks[b]]
    return out


def reduced(Z,T,V,k,y,factor,alpha):
    n=min(k,len(V));U=Z@V[:n].T;W=T@V[:n].T
    K,C,_=rbf_matrices(U,W,factor);return ridge_path(K,C,y,[alpha])[0][:,0],n


def verify_reference(d,a,folds):
    ref=a.input_3b or a.root/'5_latent_3b_outputs/5_latent_3b_property_direction_alignment.json'
    if a.self_test:return None,None
    if a.input_3b and not ref.is_file():raise FileNotFoundError(ref)
    if not ref.is_file():return None,None
    j=read(ref);p=j['parameters'];c=j['cohort']
    same=j['experiment']=='5_latent_3b_property_direction_alignment' and j.get('revision')=='stable-fold-scaling-v2' and c['item_ids']==d['ids'].tolist() and c['canonical_groups']==d['groups'].tolist() and np.allclose(c['CO2_log10_barrer'],d['y']) and all(j['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a']) and all(p[k]==getattr(a,k) for k in ['seeds','outer_folds','inner_folds','alphas','scaling_mode','scale_floor_relative','z_limit']) and np.array_equal(j['oof']['outer_fold_id'],folds)
    if not same:raise ValueError('3b reference mismatch: cohort, input hash, parameters or splits')
    return {'path':str(ref.resolve()),'sha256':sha(ref),'folds_match':True},np.asarray(j['oof']['predictions'],float)[:,:6,:]


def fit_d(d,a):
    y=d['y'];groups=d['groups'];n=len(y);S=len(a.seeds);pred=np.full((S,6,len(MODELS),n),np.nan);folds=np.full((S,n),-1,int);null=np.full((S,n),np.nan)
    # Each sample has its own held-out gradient; store compact invariant diagnostics instead of full vectors.
    obs=np.full((S,6,n,8),np.nan);records=[];diag=[[] for _ in SPACES];feature=[[] for _ in SPACES];rng=np.random.default_rng(3040)
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(splits(groups,np.arange(n),a.outer_folds,seed)):
            print(f'[3d] seed={seed} fold={fi+1}/{a.outer_folds}',flush=True)
            loss=np.zeros((6,len(a.gamma_factors),len(a.alphas)))
            for it,iv in splits(groups,tr,a.inner_folds,seed*1009+fi*37+17):
                for j in range(6):
                    Z,T=prepare(d['A'][j],it,iv,d['coverage'][j],a)['hd']
                    for h,f in enumerate(a.gamma_factors):
                        K,C,_=rbf_matrices(Z,T,f);p,_=ridge_path(K,C,y[it],a.alphas);loss[j,h]+=np.sum((p-y[iv,None])**2,0)
            folds[si,te]=fi;null[si,te]=y[tr].mean();rec={'seed':seed,'fold':fi,'train_indices':tr,'test_indices':te,'spaces':{}}
            for j,name in enumerate(SPACES):
                q=prepare(d['A'][j],tr,te,d['coverage'][j],a);Z,T=q['hd'];h,l=np.unravel_index(np.argmin(loss[j]),loss[j].shape);factor=a.gamma_factors[h];alpha=a.alphas[l]
                K,C,gamma=rbf_matrices(Z,T,factor);p,dual=ridge_path(K,C,y[tr],[alpha]);dual=dual[:,0];pred[si,j,0,te]=p[:,0]
                G=grad(Z,Z,dual,gamma);H=grad(Z,T,dual,gamma);A,e=basis(G);P,v=basis(Z)
                if not len(A):raise ValueError('Zero training gradient rank: '+name)
                e=e/e.sum();v=v/v.sum();effective=[]
                for kidx,k in enumerate(DIMS):
                    pp,na=reduced(Z,T,A,k,y[tr],factor,alpha);pred[si,j,1+kidx,te]=pp
                    pp,np_=reduced(Z,T,P,k,y[tr],factor,alpha);pred[si,j,1+len(DIMS)+kidx,te]=pp;effective.append([na,np_])
                tang,td,nearest=tangent(Z,T,H,groups[tr],groups[te],a)
                norm=np.linalg.norm(H,axis=1);gmean=G.mean(0);den=np.linalg.norm(gmean)*norm
                coherence=np.divide(H@gmean,den,out=np.full(len(te),np.nan),where=den>EPS)
                obs[si,j,te,:]=np.column_stack([norm,fraction(H,A,1),fraction(H,A,3),fraction(H,P,3),tang,coherence,nearest,td])
                # Explicitly aggregate held-out squared gradients in guarded standardized coordinates.
                # RMS block scaling is scalar within a fold and cancels from unit energy fractions.
                qenergy=np.sum(H*H,0);qenergy/=max(qenergy.sum(),EPS);full=np.zeros(d['A'][j].shape[1]);full[q['feature_indices']]=qenergy;feature[j].append(full)
                pcenergy=np.sum((H@P.T)**2,0)/max(np.sum(H*H),EPS)
                # Directional mass outside the training PCA span is retained, not normalized away.
                theta=[principal(A,P,k) for k in DIMS];perm=[]
                for _ in range(a.permutations):
                    yy=group_permute(y[tr],groups[tr],rng);_,du=ridge_path(K,K,yy,[alpha]);AA,ee=basis(grad(Z,Z,du[:,0],gamma))
                    if len(AA):perm.append([principal(AA,P,k)[2] for k in DIMS])
                diag[j].append({'seed':seed,'fold':fi,'active_eigenvalue_fraction':e,'pca_variance_fraction':v,'heldout_gradient_PC_energy':pcenergy,'heldout_outside_train_PCA_energy':max(0.,1-pcenergy.sum()),'active_effective_rank_entropy':np.exp(-np.sum(e*np.log(e))),'active_rank90':int(np.searchsorted(np.cumsum(e),.9)+1),'train_gradient_energy':float(np.mean(np.sum(G*G,1))),'principal_angles':theta,'active_capture':[np.nanmean(fraction(H,A,k)) for k in RANKS],'pca_capture':[np.nanmean(fraction(H,P,k)) for k in RANKS],'permutation_overlap_mean':np.nanmean(perm,0) if perm else None})
                rec['spaces'][name]={'alpha':alpha,'gamma_factor':factor,'gamma':gamma,'inner_mse':loss[j]/len(tr),'active_rank':len(A),'pca_rank':len(P),'effective_dimensions_active_pca':effective,'test_clipped_fraction':q['stability_audit']['test_clipped_fraction']}
                if a.self_test:
                    eps=1e-5;u=np.zeros(T.shape[1]);u[0]=eps
                    def f(X):return np.exp(-gamma*cdist(X,Z,'sqeuclidean'))@dual+y[tr].mean()
                    assert np.allclose((f(T+u)-f(T-u))/(2*eps),H[:,0],atol=1e-6,rtol=1e-4)
                    assert np.allclose(A@A.T,np.eye(len(A)),atol=1e-8)
            records.append(rec)
    assert np.isfinite(pred).all() and np.all(folds>=0)
    ref,linear=verify_reference(d,a,folds)
    met=np.array([[[metrics(y,p) for p in z] for z in s] for s in pred]);oofalign=np.array([matrix(s[:,0,:]) for s in pred]);summ=[]
    for j in range(6):
        rows=diag[j];L=max(max(len(x['active_eigenvalue_fraction']),len(x['pca_variance_fraction'])) for x in rows)
        def padded(key,cumulative=False):
            arr=[]
            for x in rows:
                v=x[key];v=np.cumsum(v) if cumulative else v
                arr.append(np.r_[v,np.full(L-len(v),v[-1] if cumulative else 0.)])
            return mean_sd(arr)
        fs=np.mean(feature[j],0);summ.append({'active_eigenvalues':padded('active_eigenvalue_fraction'),'active_cumulative':padded('active_eigenvalue_fraction',True),'pca_cumulative':padded('pca_variance_fraction',True),'gradient_pc_energy':padded('heldout_gradient_PC_energy'),'gradient_pc_cumulative':padded('heldout_gradient_PC_energy',True),'principal_angles':mean_sd([x['principal_angles'] for x in rows]),'active_capture':mean_sd([x['active_capture'] for x in rows]),'pca_capture':mean_sd([x['pca_capture'] for x in rows]),'effective_rank_entropy':mean_sd([x['active_effective_rank_entropy'] for x in rows]),'rank90':mean_sd([x['active_rank90'] for x in rows]),'feature_names':d['names'][j],'feature_gradient_energy':fs,'permutation_overlap_mean':np.nanmean([x['permutation_overlap_mean'] for x in rows],0) if a.permutations else None})
    # paired contrasts use seed-wise OOF predictions; conditional bootstrap, no refitting.
    contrasts=np.stack([met[:,:,i+1,0]-met[:,:,i+1+len(DIMS),0] for i in range(len(DIMS))],axis=-1)
    ci=[group_boot(y,groups,pred[:,:,i+1,:],pred[:,:,i+1+len(DIMS),:],a.bootstrap) for i in range(len(DIMS))]
    return {'experiment':NAME,'revision':'1','target':a.target,'source':d['source'],'reference_3b':ref,'parameters':{k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','alphas','gamma_factors','scaling_mode','scale_floor_relative','z_limit','tangent_neighbors','tangent_dim','bootstrap','permutations']},'cohort':{'item_ids':d['ids'],'canonical_groups':groups,'CO2_log10_barrer':y,'n_items':n,'n_canonical_groups':len(set(groups))},'panel_data':{'space_order':SPACES,'colors':COLORS,'models':MODELS,'dimensions':DIMS,'capture_ranks':RANKS,'metrics_per_seed':met,'metrics':mean_sd(met),'linear_HD_metrics':mean_sd([[metrics(y,p) for p in s] for s in linear]) if linear is not None else None,'null_metrics':mean_sd([metrics(y,p) for p in null]),'geometry_HD':d['hd'],'OOF_alignment':mean_sd(oofalign),'space_diagnostics':summ,'observation_names':['gradient_norm','active1_capture','active3_capture','pca3_capture','local_tangent_capture','cosine_to_train_mean_gradient','nearest_training_distance','tangent_rank'],'heldout_observations':obs,'active_minus_PCA_R2':mean_sd(contrasts),'active_minus_PCA_R2_conditional_CI':ci},'oof':{'predictions':pred,'outer_fold_id':folds,'training_mean_predictions':null},'outer_folds':records,'fold_diagnostics':diag,'plot_style':{'font':'Arial','dpi':DPI,'palette':PALETTE},'limitations':['Gradient defined in fold-local guarded standardized RMS-normalized input coordinates, not physical derivative or raw feature intervention. Clipping changes raw-coordinate derivatives. Gradient norm scales differ across representations.','Active basis learned only from outer training model gradients at training points. PCA and active basis compared within same fold; rank-specific axes vary across folds. Test gradients are model-derived, not independent measured slopes.','RBF alpha and relative gamma selected by inner group CV for HD model only. Reduced active and PCA models inherit selected alpha and relative gamma with training-only median distance recalibration; not independently tuned. Fixed dimension comparisons are exploratory.','Local tangent is PCA of nearest training neighbors only, with fixed rank cap; not a verified physical manifold.','Permutation optional conditional training-label diagnostic with fixed selected hyperparameters, exchange equal-size canonical groups; not a nested permutation significance test.','Bootstrap uses fixed OOF predictions, not refits. Feature gradient energy is relative squared sensitivity, not causal importance, not experimental spectral reconstruction.','3a geometry is descriptive and computed with different preprocessing than guarded fold-local geometry; score correlations and distance correlations are not identical statistics.']}


def draw_d(r,path):
    p=r['panel_data'];ds=p['space_diagnostics'];met=np.asarray(p['metrics']['mean'],float);sd=np.asarray(p['metrics']['sd'],float);obs=np.asarray(p['heldout_observations'],float);x=np.arange(6)
    fig,axs=plt.subplots(5,3,figsize=(17,22),layout='constrained');axs=axs.ravel()
    def title(i,t):axs[i].set_title(f'({chr(97+i)}) {t}',loc='left');axs[i].grid(alpha=.18,axis='y')
    def xt(i):axs[i].set_xticks(x,SHORT,rotation=40,ha='right')
    def lines(i,key,ylabel,cum=False):
        for j,v in enumerate(ds):
            q=np.asarray(v[key]['mean'],float);s=np.asarray(v[key]['sd'],float);xx=np.arange(1,len(q)+1);keep=q>0 if not cum else np.ones(len(q),bool)
            axs[i].plot(xx[keep],q[keep],color=PALETTE[j],label=SHORT[j],lw=1.6)
            if cum:axs[i].fill_between(xx,np.clip(q-s,0,1),np.clip(q+s,0,1),color=PALETTE[j],alpha=.10)
        axs[i].set(xlabel='Direction rank',ylabel=ylabel);axs[i].axvline(3,color=INK,ls=':',lw=.8)
    title(0,'Active eigenvalue spectrum');lines(0,'active_eigenvalues','Gradient energy fraction');axs[0].set_yscale('log');axs[0].legend(ncol=2,frameon=False)
    title(1,'Cumulative active gradient energy');lines(1,'active_cumulative','Cumulative fraction',True)
    title(2,'PCA variance vs held-out gradient energy')
    for j,v in enumerate(ds):
        for key,ls in [('pca_cumulative','--'),('gradient_pc_cumulative','-')]:
            q=np.asarray(v[key]['mean'],float);axs[2].plot(np.arange(1,len(q)+1),q,color=PALETTE[j],ls=ls,lw=1.4)
    axs[2].set(xlabel='PC rank',ylabel='Cumulative fraction');axs[2].text(.98,.04,'Solid: test gradient\nDashed: train variance',ha='right',transform=axs[2].transAxes,fontsize=8)
    title(3,'Active vs PCA principal angles')
    for j,v in enumerate(ds):
        q=np.asarray(v['principal_angles']['mean'],float)[:,0];s=np.asarray(v['principal_angles']['sd'],float)[:,0];axs[3].errorbar(DIMS,q,yerr=s,color=PALETTE[j],marker='o',capsize=2,label=SHORT[j])
    axs[3].set(xticks=DIMS,ylim=(0,95),xlabel='Matched subspace dimension',ylabel='Mean principal angle (deg)')
    title(4,'Held-out gradients captured by subspaces')
    for j,v in enumerate(ds):
        for key,ls in [('active_capture','-'),('pca_capture','--')]:axs[4].plot(RANKS,v[key]['mean'],ls=ls,color=PALETTE[j],marker='o',ms=2.8)
    axs[4].set(xscale='log',xticks=RANKS,xticklabels=RANKS,ylim=(0,1.05),xlabel='Requested dimension (rank-capped)',ylabel='Mean squared projection');axs[4].text(.98,.04,'Solid: Active\nDashed: PCA',ha='right',transform=axs[4].transAxes,fontsize=8)
    title(5,'Local tangent and global direction')
    vals=[obs[:,:, :,k] for k in [4,5]]
    for k,z in enumerate(vals):
        m=np.nanmean(z,axis=(0,2));axs[5].bar(x+(k-.5)*.34,m,.34,color=PALETTE,hatch='' if k==0 else '//',edgecolor=INK,linewidth=.4,label=['Tangent energy fraction','Cosine to train mean gradient'][k])
    axs[5].axhline(0,color=INK,lw=.7);axs[5].set_ylim(-1,1.05);xt(5);axs[5].legend(frameon=False,fontsize=7)
    title(6,'Nonlinear HD vs linear HD: held-out R2')
    axs[6].bar(x-.17,met[:,0,0],.34,yerr=sd[:,0,0],color=PALETTE,capsize=2,label='RBF HD');lm=p['linear_HD_metrics']
    if lm is not None:axs[6].bar(x+.17,np.asarray(lm['mean'])[:,0],.34,yerr=np.asarray(lm['sd'])[:,0],color=PALETTE,hatch='//',edgecolor=INK,linewidth=.4,capsize=2,label='Linear HD (3b)')
    axs[6].axhline(0,color=INK,lw=.7);xt(6);axs[6].legend(frameon=False)
    for i,metric,label in [(7,0,'Held-out R2'),(8,2,'Held-out Spearman rho')]:
        title(i,'Active vs PCA: '+label)
        for j in range(6):
            for offset,ls in [(1,'-'),(4,'--')]:axs[i].plot(DIMS,met[j,offset:offset+3,metric],color=PALETTE[j],marker='o',ms=4,ls=ls)
        axs[i].set(xticks=DIMS,xlabel='Requested dimension (rank-capped)',ylabel=label);axs[i].axhline(0,color=INK,lw=.6);axs[i].text(.98,.03,'Solid: Active / Dashed: PCA',ha='right',transform=axs[i].transAxes,fontsize=8)
    title(9,'Active minus PCA: paired R2 contrasts');delta=np.asarray(p['active_minus_PCA_R2']['mean']);cis=p['active_minus_PCA_R2_conditional_CI']
    for k in range(3):
        pos=x+(k-1)*.24;axs[9].bar(pos,delta[:,k],.22,color=PALETTE,hatch=['','//','..'][k],edgecolor=INK,linewidth=.35,label=f'{DIMS[k]}D')
        if cis[k] is not None:
            ci=np.asarray(cis[k],float);axs[9].vlines(pos,ci[:,0],ci[:,1],color=INK,lw=.9)
    axs[9].axhline(0,color=INK,lw=.7);xt(9);axs[9].legend(frameon=False,ncol=3)
    title(10,'RBF HD OOF score alignment');hm=np.asarray(p['OOF_alignment']['mean']);cm=LinearSegmentedColormap.from_list('div',[PALETTE[3],'white',PALETTE[0]]);im=axs[10].imshow(hm,cmap=cm,vmin=-1,vmax=1);xt(10);axs[10].set_yticks(x,SHORT)
    for i in range(6):
        for j in range(6):axs[10].text(j,i,f'{hm[i,j]:.2f}',ha='center',va='center',color='white' if abs(hm[i,j])>.65 else INK,fontsize=8)
    fig.colorbar(im,ax=axs[10],shrink=.8)
    title(11,'Active effective dimension');m=[v['effective_rank_entropy']['mean'] for v in ds];s=[v['effective_rank_entropy']['sd'] for v in ds];axs[11].bar(x-.17,m,.34,yerr=s,color=PALETTE,capsize=2,label='Entropy effective rank');axs[11].bar(x+.17,[v['rank90']['mean'] for v in ds],.34,yerr=[v['rank90']['sd'] for v in ds],color=PALETTE,hatch='//',edgecolor=INK,linewidth=.4,capsize=2,label='90% energy rank');xt(11);axs[11].legend(frameon=False,fontsize=7)
    title(12,'FTIR full: held-out gradient energy');v=ds[0];names=v['feature_names'];eng=np.asarray(v['feature_gradient_energy']);
    try:wn=np.asarray(names,float)
    except ValueError:wn=np.arange(len(names))
    axs[12].plot(wn,eng,color=PALETTE[0],lw=1);axs[12].set(xlabel=r'Wavenumber (cm$^{-1}$)' if r['source']['mode']!='synthetic' else 'Feature index',ylabel='Relative squared gradient')
    if r['source']['mode']!='synthetic':
        for lo,hi in [(1120,1200),(1740,1800),(3200,3400)]:axs[12].axvspan(lo,hi,color=PALETTE[0],alpha=.12)
    for i,j in [(13,1),(14,2)]:
        title(i,SHORT[j]+': held-out gradient energy');v=ds[j];names=v['feature_names'];e=np.asarray(v['feature_gradient_energy']);cm=LinearSegmentedColormap.from_list('seq',['white',PALETTE[j],PALETTE[3]])
        if all(' | ' in n for n in names):
            bands=list(dict.fromkeys(n.split(' | ')[0] for n in names));feats=list(dict.fromkeys(n.split(' | ')[1] for n in names));z=np.full((len(feats),len(bands)),np.nan)
            for n,w in zip(names,e):b,f=n.split(' | ');z[feats.index(f),bands.index(b)]=w
            im=axs[i].imshow(z,cmap=cm,aspect='auto',vmin=0);axs[i].set_xticks(range(len(bands)),bands,rotation=45,ha='right',fontsize=7);axs[i].set_yticks(range(len(feats)),feats,fontsize=8);axs[i].set_xlabel(r'Window (cm$^{-1}$)');fig.colorbar(im,ax=axs[i],shrink=.8)
        else:axs[i].bar(np.arange(len(e)),e,color=PALETTE[j]);axs[i].set_xlabel('Synthetic feature index')
    fig.suptitle(f'5_latent | Stage 3d: Nonlinear property direction geometry | {r["cohort"]["n_items"]} Items / {r["cohort"]["n_canonical_groups"]} groups\nNested grouped validation | RBF gradient active subspaces',fontsize=16,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)


def main():
    a=parse();font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Not a 3d result')
    else:
        with threadpool_limits(limits=a.threads):r=fit_d(synthetic() if a.self_test else load(a),a)
    r['plot_style']['font_actual']=font;r=clean(r);buf=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(buf)>LIMIT:raise ValueError(f'JSON {len(buf):,} exceeds {LIMIT:,} bytes; not truncated')
    png=a.out_dir/(NAME+'.png');jp=a.out_dir/(NAME+'.json');draw_d(r,png)
    if not a.replot_json:jp.write_bytes(buf)
    print(f'[3d] JSON {len(buf):,} bytes');print(png);print(a.replot_json or jp)
    for j,n in enumerate(SPACES):print(n, 'HD RBF R2=',round(r['panel_data']['metrics']['mean'][j][0][0],3),'Active3 R2=',round(r['panel_data']['metrics']['mean'][j][2][0],3))

if __name__=='__main__':main()
