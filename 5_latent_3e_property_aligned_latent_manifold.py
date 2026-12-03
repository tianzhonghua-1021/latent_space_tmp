#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3e: property-aligned latent coordinates, nested grouped validation.
Standalone continuation of 3d; independent reduced-space hyperparameter selection.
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

NAME='5_latent_3e_property_aligned_latent_manifold'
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
    p.add_argument('--tangent-neighbors',type=int,default=25)
    p.add_argument('--input-3d',type=Path,help='Optional 3d reference JSON for exact HD OOF reproduction check')
    p.add_argument('--teacher-folds',type=int,default=3,help='Sub-inner folds for independently selecting inner-training teachers')
    p.add_argument('--plot-dpi',type=int,default=600)
    a=p.parse_args();a.root=a.root.resolve()
    if a.teacher_folds<2 or a.plot_dpi<72:p.error('Invalid teacher folds or DPI')
    if not a.gamma_factors or not np.isfinite(a.gamma_factors).all() or min(a.gamma_factors)<=0 or a.tangent_neighbors<3:p.error('Invalid RBF/tangent settings')
    a.gamma_factors=sorted(set(a.gamma_factors))
    if a.threads<1 or a.outer_folds<2 or a.inner_folds<2 or a.bootstrap<0 or not a.seeds or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not a.alphas or not np.isfinite(a.alphas).all() or min(a.alphas)<=0:p.error('Invalid configuration')
    if not np.isfinite([a.scale_floor_relative,a.z_limit]).all() or not 0<a.scale_floor_relative<=1 or a.z_limit<=0:p.error("Invalid stability parameters")
    a.alphas=sorted(set(a.alphas))
    a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json'
    a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json'
    a.out_dir=a.out_dir or a.root/('5_latent_3e_self_test_outputs' if a.self_test else '5_latent_3e_outputs')
    return a


def load(a):
    j=read(a.input_1a);h=read(a.input_3a);s=j['source'];c=j['cohort'];hc=h['cohort']
    if j['experiment']!='5_latent_1a_data_space_audit' or h['experiment']!='5_latent_3a_common_scale_geometry' or j['target']!=a.target or h['target']!=a.target:raise ValueError('Input experiment/target mismatch')
    if s['mode']!='fresh_from_original_sources' or s['historical_result_files_read']!=[] or h['source']['mode']!='fresh_from_original_sources' or h['source']['historical_result_files_read']!=[]:raise ValueError('Require fresh 1a/3a inputs')
    if sha(a.input_1a)!=h['source']['input_1a']['sha256']:raise ValueError('1a hash differs from 3a provenance. Use matching inputs.')
    if j['parameters']['preprocess']!='raw' or h['parameters']['preprocess']!='standardized':raise ValueError('3e expects raw 1a and standardized 3a')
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


def verify_reference(d,a,folds):
    ref=a.input_3b or a.root/'5_latent_3b_outputs/5_latent_3b_property_direction_alignment.json'
    if a.self_test:return None,None
    if a.input_3b and not ref.is_file():raise FileNotFoundError(ref)
    if not ref.is_file():return None,None
    j=read(ref);p=j['parameters'];c=j['cohort']
    same=j['experiment']=='5_latent_3b_property_direction_alignment' and j.get('revision')=='stable-fold-scaling-v2' and c['item_ids']==d['ids'].tolist() and c['canonical_groups']==d['groups'].tolist() and np.allclose(c['CO2_log10_barrer'],d['y']) and all(j['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a']) and all(p[k]==getattr(a,k) for k in ['seeds','outer_folds','inner_folds','alphas','scaling_mode','scale_floor_relative','z_limit']) and np.array_equal(j['oof']['outer_fold_id'],folds)
    if not same:raise ValueError('3b reference mismatch: cohort, input hash, parameters or splits')
    return {'path':str(ref.resolve()),'sha256':sha(ref),'folds_match':True},np.asarray(j['oof']['predictions'],float)[:,:6,:]



# 3e models: the outer teacher remains exactly the 3d HD RBF model.
MODELS=['HD RBF','Active1','PCA1','Aligned3','PCA3','Orthogonal HD','Orthogonal2','Ridge1','HD Ridge']
RED=MODELS[1:8]
TANGENT_RANKS=[1,3,5,10,20]

def orient(v,Z,y):
    v=v.copy(); c=corr(Z@v,y)
    if (np.isfinite(c) and c<0) or (not np.isfinite(c) and v[np.argmax(abs(v))]<0):v=-v
    return v


def teacher_path(Z,T,y,a):
    loss=[]
    for f in a.gamma_factors:
        K,C,_=rbf_matrices(Z,T,f);p,_=ridge_path(K,C,y,a.alphas);loss.append(p)
    return np.asarray(loss)


def tune_teacher(X,y,g,ix,coverage,a,seed,nfold):
    rloss=np.zeros((len(a.gamma_factors),len(a.alphas)));lloss=np.zeros(len(a.alphas))
    for tr,va in splits(g,ix,nfold,seed):
        Z,T=prepare(X,tr,va,coverage,a)['hd']
        pp=teacher_path(Z,T,y[tr],a);rloss+=np.sum((pp-y[va][None,:,None])**2,axis=1)
        pp,_=ridge_path(Z@Z.T,T@Z.T,y[tr],a.alphas);lloss+=np.sum((pp-y[va,None])**2,axis=0)
    h,l=np.unravel_index(np.argmin(rloss),rloss.shape)
    return h,l,int(np.argmin(lloss)),rloss,lloss


def coordinates(Z,T,y,factor,alpha,linear_alpha):
    K,C,gamma=rbf_matrices(Z,T,factor);p,du=ridge_path(K,C,y,[alpha]);du=du[:,0]
    G=grad(Z,Z,du,gamma);H=grad(Z,T,du,gamma);A,e=basis(G);P,v=basis(Z)
    if len(A)<1 or len(P)<3:raise ValueError('Insufficient active/PCA rank')
    u=orient(A[0],Z,y);R=Z-np.outer(Z@u,u);S=T-np.outer(T@u,u)
    O,ov=basis(R)
    if len(O)<2:raise ValueError('Insufficient orthogonal geometry rank')
    # Explicit re-orthogonalization; all 3 axes use the same Euclidean metric.
    O2=O[:2]-np.outer(O[:2]@u,u);O2=np.linalg.qr(O2.T)[0].T
    B=np.vstack([u,O2]);assert np.allclose(B@B.T,np.eye(3),atol=1e-8)
    lp,ld=ridge_path(Z@Z.T,T@Z.T,y,[linear_alpha]);w=Z.T@ld[:,0]
    if np.linalg.norm(w)<=EPS:raise ValueError('Zero Ridge direction')
    w=orient(w/np.linalg.norm(w),Z,y)
    spaces={'Active1':(Z@u[:,None],T@u[:,None]),'PCA1':(Z@P[:1].T,T@P[:1].T),'Aligned3':(Z@B.T,T@B.T),'PCA3':(Z@P[:3].T,T@P[:3].T),'Orthogonal HD':(R,S),'Orthogonal2':(Z@O2.T,T@O2.T),'Ridge1':(Z@w[:,None],T@w[:,None])}
    return dict(hd_pred=p[:,0],linear_pred=lp[:,0],spaces=spaces,u=u,w=w,B=B,P=P,O=O,G=G,H=H,e=e/e.sum(),gamma=gamma,dual=du)


def tune_reduced(X,y,g,tr,coverage,a,seed,fi):
    # Each inner validation set is untouched by its teacher's selection AND fitting.
    # Sub-inner teacher selection precedes construction of all inner-training bases.
    loss=np.zeros((len(RED),len(a.gamma_factors),len(a.alphas)))
    hd_loss=np.zeros((len(a.gamma_factors),len(a.alphas)));lin_loss=np.zeros(len(a.alphas))
    for ii,(it,iv) in enumerate(splits(g,tr,a.inner_folds,seed*1009+fi*37+17)):
        Z,T=prepare(X,it,iv,coverage,a)['hd']
        pp=teacher_path(Z,T,y[it],a);hd_loss+=np.sum((pp-y[iv][None,:,None])**2,axis=1)
        pp,_=ridge_path(Z@Z.T,T@Z.T,y[it],a.alphas);lin_loss+=np.sum((pp-y[iv,None])**2,axis=0)
        sub=min(a.teacher_folds,len(np.unique(g[it])))
        if sub<2:raise ValueError('Insufficient groups for sub-inner teacher CV')
        h,l,ll,_,_=tune_teacher(X,y,g,it,coverage,a,seed*100003+fi*1009+ii*37+23,sub)
        b=coordinates(Z,T,y[it],a.gamma_factors[h],a.alphas[l],a.alphas[ll])
        for j,k in enumerate(RED):
            U,V=b['spaces'][k];pp=teacher_path(U,V,y[it],a);loss[j]+=np.sum((pp-y[iv][None,:,None])**2,axis=1)
    h,l=np.unravel_index(np.argmin(hd_loss),hd_loss.shape);ll=int(np.argmin(lin_loss))
    selected=[tuple(map(int,np.unravel_index(np.argmin(z),z.shape))) for z in loss]
    return int(h),int(l),ll,selected,loss/len(tr)


def local_sweep(Z,T,H,gt,gv,a):
    D=cdist(T,Z,'sqeuclidean');out=np.full((len(T),len(TANGENT_RANKS)),np.nan);ranks=np.zeros_like(out,int)
    for i in range(len(T)):
        ix=np.argsort(D[i],kind='stable');ix=ix[gt[ix]!=gv[i]][:a.tangent_neighbors]
        if len(ix)<2:continue
        V,_=basis(Z[ix]-Z[ix].mean(0))
        for j,k in enumerate(TANGENT_RANKS):
            ranks[i,j]=min(k,len(V));out[i,j]=fraction(H[i:i+1],V,k)[0]
    return out,ranks


def embedded(v,indices,p):
    w=np.zeros(p);w[indices]=v;return w


def paircos(v):
    # Same descriptor indices, approximate because fold-local scaling changes the metric.
    return np.asarray([float(v[i]@v[j]) for i,j in combinations(range(len(v)),2)])


def verify_3d(d,a,folds,pred):
    path=a.input_3d or a.root/'5_latent_3d_outputs/5_latent_3d_property_direction_geometry.json'
    if a.self_test:return None
    if a.input_3d and not path.is_file():raise FileNotFoundError(path)
    if not path.is_file():return None
    j=read(path);p=j['parameters'];c=j['cohort']
    assert j['experiment']=='5_latent_3d_property_direction_geometry','Wrong 3d experiment'
    if not(c['item_ids']==d['ids'].tolist() and c['canonical_groups']==d['groups'].tolist() and np.allclose(c['CO2_log10_barrer'],d['y']) and all(j['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a']) and all(p[k]==getattr(a,k) for k in ['seeds','outer_folds','inner_folds','alphas','gamma_factors','scaling_mode','scale_floor_relative','z_limit']) and np.array_equal(j['oof']['outer_fold_id'],folds)):raise ValueError('3d reference mismatch')
    delta=float(np.max(abs(np.asarray(j['oof']['predictions'])[:,:,0,:]-pred[:,:,0,:])))
    if delta>1e-7:raise ValueError(f'HD RBF differs from 3d: max delta {delta}')
    return {'path':str(path.resolve()),'sha256':sha(path),'folds_match':True,'HD_RBF_max_abs_prediction_difference':delta}


def fit_e(d,a):
    y=d['y'];g=d['groups'];n=len(y);S=len(a.seeds);pred=np.full((S,6,len(MODELS),n),np.nan);folds=np.full((S,n),-1,int)
    score=np.full((S,6,n),np.nan);tang=np.full((S,6,n,len(TANGENT_RANKS)),np.nan);trank=np.zeros_like(tang,int)
    capture=np.full((S,6,n,3),np.nan);null=np.full((S,n),np.nan);diag=[[] for _ in SPACES];active=[[] for _ in SPACES];ridge=[[] for _ in SPACES];recs=[]
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(splits(g,np.arange(n),a.outer_folds,seed)):
            print(f'[3e] seed={seed} fold={fi+1}/{a.outer_folds}',flush=True);folds[si,te]=fi;null[si,te]=y[tr].mean();rec={'seed':seed,'fold':fi,'train_indices':tr,'test_indices':te,'spaces':{}}
            for j,k in enumerate(SPACES):
                X=d['A'][j];q=prepare(X,tr,te,d['coverage'][j],a);Z,T=q['hd']
                h,l,ll,sel,loss=tune_reduced(X,y,g,tr,d['coverage'][j],a,seed,fi)
                b=coordinates(Z,T,y[tr],a.gamma_factors[h],a.alphas[l],a.alphas[ll]);pred[si,j,0,te]=b['hd_pred'];pred[si,j,8,te]=b['linear_pred']
                choices={}
                for m,(hh,la) in enumerate(sel):
                    name=RED[m];U,V=b['spaces'][name];K,C,_=rbf_matrices(U,V,a.gamma_factors[hh]);pred[si,j,m+1,te]=ridge_path(K,C,y[tr],[a.alphas[la]])[0][:,0];choices[name]={'alpha':a.alphas[la],'gamma_factor':a.gamma_factors[hh]}
                s0=Z@b['u'];s1=T@b['u'];sd=s0.std();score[si,j,te]=(s1-s0.mean())/max(sd,EPS)
                tt,rr=local_sweep(Z,T,b['H'],g[tr],g[te],a);tang[si,j,te]=tt;trank[si,j,te]=rr
                capture[si,j,te]=np.column_stack([fraction(b['H'],b['B'],1),fraction(b['H'],b['B'],3),fraction(b['H'],b['P'],3)])
                u=embedded(b['u'],q['feature_indices'],X.shape[1]);w=embedded(b['w'],q['feature_indices'],X.shape[1]);active[j].append(u);ridge[j].append(w)
                diag[j].append({'seed':seed,'fold':fi,'test_n':len(te),'active_ridge_cosine':float(b['u']@b['w']),'active_ridge_axial_angle_deg':float(np.degrees(np.arccos(np.clip(abs(b['u']@b['w']),0,1)))),'train_axis_rho':rho(s0,y[tr]),'test_axis_rho':rho(s1,y[te]),'train_axis_variance_fraction':np.sum(s0*s0)/np.sum(Z*Z),'train_aligned3_variance_fraction':np.sum((Z@b['B'].T)**2)/np.sum(Z*Z),'active1_train_gradient_fraction':b['e'][0],'feature_indices':q['feature_indices']})
                rec['spaces'][k]={'teacher_alpha':a.alphas[l],'teacher_gamma_factor':a.gamma_factors[h],'linear_alpha':a.alphas[ll],'reduced_choices':choices,'inner_reduced_mse':loss,'test_clipped_fraction':q['stability_audit']['test_clipped_fraction']}
            recs.append(rec)
    assert np.isfinite(pred).all() and np.isfinite(score).all() and np.all(folds>=0)
    ref3b,lin=verify_reference(d,a,folds);ref3d=verify_3d(d,a,folds,pred)
    if lin is not None:
        delta=float(np.max(abs(lin-pred[:,:,8,:])));ref3b['HD_Ridge_max_abs_prediction_difference']=delta
        if delta>1e-7:raise ValueError(f'HD Ridge differs from 3b: {delta}')
    met=np.array([[[metrics(y,p) for p in z] for z in s] for s in pred]);contrasts=[('Active1 - PCA1',1,2),('Aligned3 - PCA3',3,4),('Active1 - HD RBF',1,0),('Orthogonal HD - HD RBF',5,0),('Ridge1 - Active1',7,1),('Aligned3 - Active1',3,1)]
    ci=[]
    for label,i,j in contrasts:ci.append({'label':label,'mean':np.mean(met[:,:,i,0]-met[:,:,j,0],0),'sd':np.std(met[:,:,i,0]-met[:,:,j,0],0,ddof=1 if S>1 else 0),'CI':group_boot(y,g,pred[:,:,i,:],pred[:,:,j,:],a.bootstrap)})
    summaries=[]
    for j,k in enumerate(SPACES):
        rows=diag[j];u=np.asarray(active[j]);w=np.asarray(ridge[j]);aa=paircos(u);ww=paircos(w)
        summaries.append({'space':k,'names':d['names'][j],'active_axis_signed_mean':u.mean(0),'active_axis_abs_mean':abs(u).mean(0),'ridge_axis_signed_mean':w.mean(0),'ridge_axis_abs_mean':abs(w).mean(0),'active_crossfold_cosine':mean_sd(aa),'ridge_crossfold_cosine':mean_sd(ww),'active_ridge_cosine':mean_sd([r['active_ridge_cosine'] for r in rows]),'active_ridge_angle':mean_sd([r['active_ridge_axial_angle_deg'] for r in rows]),'test_axis_rho':mean_sd([r['test_axis_rho'] for r in rows]),'train_axis_rho':mean_sd([r['train_axis_rho'] for r in rows]),'axis_variance_fraction':mean_sd([r['train_axis_variance_fraction'] for r in rows]),'aligned3_variance_fraction':mean_sd([r['train_aligned3_variance_fraction'] for r in rows]),'OOF_axis_rho':mean_sd([rho(s,y) for s in score[:,j,:]])})
    # One full-cohort descriptive fit for a single coherent 3D reference frame.
    # Never use these coordinates for validation or report fitted association as held-out.
    visual=[];ix=np.arange(n)
    for j,k in enumerate(SPACES):
        q=prepare(d['A'][j],ix,ix,d['coverage'][j],a);Z,T=q['hd'];h,l,ll,_,_=tune_teacher(d['A'][j],y,g,ix,d['coverage'][j],a,314159,a.outer_folds)
        b=coordinates(Z,T,y,a.gamma_factors[h],a.alphas[l],a.alphas[ll]);C=Z@b['B'].T;P=Z@b['P'][:3].T
        scale=float(np.median(pdist(C)));pscale=float(np.median(pdist(P)))
        if min(scale,pscale)<=EPS:raise ValueError('Zero median visual distance')
        visual.append({'space':k,'coordinates':C/scale,'PCA3_coordinates':P/pscale,'scale':scale,'PCA3_scale':pscale,'axis_rho_in_sample':rho(C[:,0],y),'alpha':a.alphas[l],'gamma_factor':a.gamma_factors[h],'linear_alpha':a.alphas[ll],'basis':b['B'],'retained_indices':q['feature_indices'],'active_axis_variance_fraction':np.sum(C[:,0]**2)/np.sum(Z**2),'aligned3_variance_fraction':np.sum(C*C)/np.sum(Z**2)})
    return {'experiment':NAME,'revision':'1','target':a.target,'source':d['source'],'reference_3b':ref3b,'reference_3d':ref3d,'parameters':{k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','teacher_folds','alphas','gamma_factors','scaling_mode','scale_floor_relative','z_limit','tangent_neighbors','bootstrap']},'cohort':{'item_ids':d['ids'],'canonical_groups':g,'CO2_log10_barrer':y,'n_items':n,'n_canonical_groups':len(set(g))},'panel_data':{'space_order':SPACES,'models':MODELS,'metrics_per_seed':met,'metrics':mean_sd(met),'axis_diagnostics':summaries,'contrast':ci,'OOF_axis_alignment':mean_sd([matrix(z) for z in score]),'OOF_axis_scores':score,'tangent_ranks':TANGENT_RANKS,'tangent_capture':tang,'tangent_effective_rank':trank,'gradient_capture':capture,'visual_reference':visual},'oof':{'predictions':pred,'outer_fold_id':folds,'training_mean_predictions':null},'outer_folds':recs,'fold_diagnostics':diag,'plot_style':{'font':'Arial','dpi':a.plot_dpi,'palette':PALETTE},'limitations':['3D reference fitted on all samples including labels; descriptive only. Fold-local OOF axes have different bases; sign oriented by training labels and standardized by training score SD. Pooled OOF score correlations are descriptive cross-fold summaries.','Active directions are model gradients in guarded standardized RMS-normalized coordinates, not raw chemical interventions. Orthogonal removal means Euclidean projection in those coordinates, not statistical independence or absence of property information.','Cross-fold coefficient cosines compare vectors embedded at common feature indices; fold scaling differs so these are approximate stability diagnostics.','Reduced spaces are independently tuned in inner CV; each inner-validation teacher is tuned using sub-inner training folds only. Reduced bases fitted again on outer training set.','Local tangent PCA uses only training neighbors excluding same canonical group; rank sweep is not proof of manifold dimension.','Conditional group bootstrap resamples fixed OOF predictions, not refitted models. All results depend on the same small cohort and previously chosen preprocessing.']}


def draw(r,path,geo_path):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    p=r['panel_data'];ds=p['axis_diagnostics'];met=np.asarray(p['metrics']['mean'],float);sd=np.asarray(p['metrics']['sd'],float);scores=np.asarray(p['OOF_axis_scores'],float);y=np.asarray(r['cohort']['CO2_log10_barrer']);x=np.arange(6);dpi=r['plot_style']['dpi']
    fig,axs=plt.subplots(5,3,figsize=(16,21),layout='constrained');axs=axs.ravel()
    def title(i,t):axs[i].set_title(f'({chr(97+i)}) {t}',loc='left');axs[i].grid(axis='y',alpha=.17)
    def xt(i):axs[i].set_xticks(x,SHORT,rotation=35,ha='right')
    def bars(i,vals,labels,errs=None):
        width=.78/len(vals)
        for j,v in enumerate(vals):axs[i].bar(x+(j-(len(vals)-1)/2)*width,v,width*.96,color=PALETTE,hatch=['','//','..','xx','\\\\'][j%5],edgecolor=INK,linewidth=.35,yerr=None if errs is None else errs[j],capsize=2,label=labels[j])
        xt(i);axs[i].axhline(0,color=INK,lw=.7)
        if len(vals)>1:axs[i].legend(frameon=False,fontsize=7,ncol=min(2,len(vals)))
    def stats(key):return np.array([z[key]['mean'] for z in ds],float),np.array([z[key]['sd'] for z in ds],float)
    title(0,'Active1 vs Ridge direction');v,e=stats('active_ridge_angle');bars(0,[v],['Axial angle'],[e]);axs[0].set(ylabel='Angle (deg)',ylim=(0,95))
    title(1,'Direction stability across outer fits');v,e=stats('active_crossfold_cosine');w,f=stats('ridge_crossfold_cosine');bars(1,[v,w],['Active1','Ridge1'],[e,f]);axs[1].set(ylabel='Oriented cosine',ylim=(-1,1.05))
    title(2,'Active axis: training vs held-out association');v,e=stats('train_axis_rho');w,f=stats('test_axis_rho');bars(2,[v,w],['Training','Held-out within fold'],[e,f]);axs[2].set(ylabel='Spearman rho',ylim=(-1,1.05))
    title(3,'Held-out R2: independent reduced tuning');bars(3,[met[:,k,0] for k in [0,1,2,7]],['HD RBF','Active1','PCA1','Ridge1'],[sd[:,k,0] for k in [0,1,2,7]]);axs[3].set_ylabel('OOF R2')
    title(4,'Property-aligned 3D vs PCA3');bars(4,[met[:,k,0] for k in [0,3,4]],['HD RBF','Aligned3','PCA3'],[sd[:,k,0] for k in [0,3,4]]);axs[4].set_ylabel('OOF R2')
    title(5,'Residual property signal after removing Active1');bars(5,[met[:,k,0] for k in [0,1,5,6]],['HD RBF','Active1','Orthogonal HD','Orthogonal2'],[sd[:,k,0] for k in [0,1,5,6]]);axs[5].set_ylabel('OOF R2')
    title(6,'Paired R2 contrasts (fixed OOF bootstrap)');cs=p['contrast'];xx=np.arange(len(cs));width=.12
    for j in range(6):
        pos=xx+(j-2.5)*width;vals=[z['mean'][j] for z in cs];axs[6].bar(pos,vals,width*.93,color=PALETTE[j])
        for k,z in enumerate(cs):
            if z['CI'] is not None:axs[6].vlines(pos[k],z['CI'][j][0],z['CI'][j][1],color=INK,lw=.65)
    axs[6].set_xticks(xx,[z['label'] for z in cs],rotation=48,ha='right',fontsize=7);axs[6].axhline(0,color=INK,lw=.7);axs[6].set_ylabel('Delta OOF R2')
    title(7,'Held-out CO2 rank correlation');bars(7,[met[:,k,2] for k in [0,1,3,5]],['HD RBF','Active1','Aligned3','Orthogonal HD'],[sd[:,k,2] for k in [0,1,3,5]]);axs[7].set_ylabel('Spearman rho')
    title(8,'Held-out CO2 MAE');bars(8,[met[:,k,1] for k in [0,1,3,5]],['HD RBF','Active1','Aligned3','Orthogonal HD'],[sd[:,k,1] for k in [0,1,3,5]]);axs[8].set_ylabel(r'MAE (log$_{10}$ Barrer)')
    title(9,'Local tangent dimension sweep');t=np.asarray(p['tangent_capture'],float);ranks=p['tangent_ranks']
    for j in range(6):
        vals=np.nanmean(t[:,j],axis=1);m=np.nanmean(vals,axis=0);e=np.nanstd(vals,axis=0);axs[9].plot(ranks,m,color=PALETTE[j],marker='o',ms=3,label=SHORT[j]);axs[9].fill_between(ranks,np.maximum(0,m-e),np.minimum(1,m+e),color=PALETTE[j],alpha=.1)
    axs[9].set(xlabel='Requested local rank (capped)',ylabel='Held-out gradient capture',xticks=ranks,ylim=(0,1.05));axs[9].legend(frameon=False,ncol=2,fontsize=7)
    title(10,'Geometric variance and gradient capture');c=np.asarray(p['gradient_capture'],float);v,_=stats('axis_variance_fraction');w,_=stats('aligned3_variance_fraction');bars(10,[v,w,np.nanmean(c[:,:,:,0],axis=(0,2)),np.nanmean(c[:,:,:,1],axis=(0,2)),np.nanmean(c[:,:,:,2],axis=(0,2))],['Active1 var.','Aligned3 var.','Active1 grad.','Aligned3 grad.','PCA3 grad.']);axs[10].set(ylabel='Fraction',ylim=(0,1.05))
    title(11,'OOF Active1 score alignment');hm=np.asarray(p['OOF_axis_alignment']['mean'],float);cm=LinearSegmentedColormap.from_list('div',[PALETTE[3],'white',PALETTE[0]]);im=axs[11].imshow(hm,cmap=cm,vmin=-1,vmax=1);xt(11);axs[11].set_yticks(x,SHORT)
    for i in range(6):
        for j in range(6):axs[11].text(j,i,f'{hm[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(hm[i,j])>.65 else INK)
    fig.colorbar(im,ax=axs[11],shrink=.75)
    title(12,'FTIR full: oriented direction magnitudes');z=ds[0]
    try:wn=np.asarray(z['names'],float);xlabel=r'Wavenumber (cm$^{-1}$)'
    except ValueError:wn=np.arange(len(z['names']));xlabel='Feature index'
    for key,ls in [('active_axis_abs_mean','-'),('ridge_axis_abs_mean','--')]:axs[12].plot(wn,z[key],ls=ls,color=PALETTE[0],lw=1.1,label='Active1' if ls=='-' else 'Ridge1')
    if r['source']['mode']!='synthetic':
        for lo,hi in [(1120,1200),(1740,1800),(3200,3400)]:axs[12].axvspan(lo,hi,color=PALETTE[0],alpha=.1)
    axs[12].set(xlabel=xlabel,ylabel='Mean absolute unit weight');axs[12].legend(frameon=False)
    for i,j in [(13,1),(14,2)]:
        title(i,SHORT[j]+': Active1 absolute weights');z=ds[j];names=z['names'];v=np.asarray(z['active_axis_abs_mean']);cm=LinearSegmentedColormap.from_list('seq',['white',PALETTE[j],PALETTE[3]])
        if all(' | ' in n for n in names):
            bands=list(dict.fromkeys(n.split(' | ')[0] for n in names));fs=list(dict.fromkeys(n.split(' | ')[1] for n in names));m=np.full((len(fs),len(bands)),np.nan)
            for name,value in zip(names,v):b,f=name.split(' | ');m[fs.index(f),bands.index(b)]=value
            im=axs[i].imshow(m,aspect='auto',cmap=cm,vmin=0);axs[i].set_xticks(range(len(bands)),bands,rotation=45,ha='right',fontsize=7);axs[i].set_yticks(range(len(fs)),fs,fontsize=8);axs[i].set_xlabel(r'Window (cm$^{-1}$)');fig.colorbar(im,ax=axs[i],shrink=.8)
        else:axs[i].bar(np.arange(len(v)),v,color=PALETTE[j]);axs[i].set_xlabel('Synthetic feature index')
    fig.suptitle(f'5_latent | Stage 3e: Property-aligned latent manifold | {len(y)} Items / {r["cohort"]["n_canonical_groups"]} groups\nNested grouped validation | independently tuned reduced RBF',fontsize=15,fontweight='bold');fig.savefig(path,dpi=dpi,facecolor='white');plt.close(fig)
    # Dedicated figure: coherent full-cohort visualization and genuinely held-out axis scores.
    fig=plt.figure(figsize=(15,17),layout='constrained');gs=fig.add_gridspec(4,3,height_ratios=[1,1,.72,.72]);cmap=LinearSegmentedColormap.from_list('CO2',[PALETTE[3],PALETTE[1],PALETTE[2],PALETTE[4],PALETTE[0]]);norm=Normalize(y.min(),y.max() if y.max()>y.min() else y.min()+1);axes=[]
    coords=[np.asarray(z['coordinates']) for z in p['visual_reference']];lim=1.08*max(np.abs(z).max() for z in coords)
    for j,(z,C) in enumerate(zip(p['visual_reference'],coords)):
        ax=fig.add_subplot(gs[j//3,j%3],projection='3d');axes.append(ax);ax.scatter(*C.T,c=y,cmap=cmap,norm=norm,s=15,edgecolors='white',linewidths=.25,depthshade=False);ax.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim),xlabel='Active1',ylabel='Orthogonal PC1',zlabel='Orthogonal PC2');ax.set_box_aspect((1,1,1));ax.view_init(22,-58);ax.set_title(f'({chr(97+j)}) {SHORT[j]} | full-cohort descriptive',fontsize=10)
        ax=fig.add_subplot(gs[2+j//3,j%3]);
        for si in range(scores.shape[0]):ax.scatter(scores[si,j],y,s=10,c=PALETTE[j],alpha=.24,edgecolors='none')
        ax.set(xlabel='OOF Active1 (train SD units)',ylabel=r'Measured log$_{10}$ CO$_2$ (Barrer)');ax.set_title(f'({chr(103+j)}) {SHORT[j]} | OOF rho={ds[j]["OOF_axis_rho"]["mean"]:.2f}',loc='left');ax.grid(alpha=.18)
    fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=axes,shrink=.6,label=r'Measured log$_{10}$ CO$_2$ (Barrer)');fig.suptitle('Property-aligned geometry (top: label-informed descriptive fit)\nBottom: independently held-out axis scores, all seeds',fontsize=15,fontweight='bold');fig.savefig(geo_path,dpi=dpi,facecolor='white');plt.close(fig)


def main():
    a=parse();font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Not a 3e result')
    else:
        with threadpool_limits(limits=a.threads):r=fit_e(synthetic() if a.self_test else load(a),a)
    r['plot_style']['font_actual']=font;r['plot_style']['dpi']=a.plot_dpi;r=clean(r)
    buf=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(buf)>LIMIT:raise ValueError(f'JSON {len(buf):,} bytes exceeds {LIMIT:,}; not truncated')
    png=a.out_dir/(NAME+'.png');geo=a.out_dir/(NAME+'_geometry.png');jp=a.out_dir/(NAME+'.json');draw(r,png,geo)
    if not a.replot_json:jp.write_bytes(buf)
    print(f'[3e] JSON {len(buf):,} bytes');print(png);print(geo);print(a.replot_json or jp)
    for j,n in enumerate(SPACES):print(n,dict(zip(MODELS,np.round(np.asarray(r['panel_data']['metrics']['mean'])[j,:,0],3))))

if __name__=='__main__':main()
