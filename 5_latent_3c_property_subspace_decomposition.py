#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3c: property subspace decomposition. Standalone; same data and fold-local guard as 3b.
PCA rank sweep, disjoint variance-rank blocks, PLS and direction backmapping.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import warnings
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

NAME='5_latent_3c_property_subspace_decomposition'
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
    a=p.parse_args();a.root=a.root.resolve()
    if a.threads<1 or a.outer_folds<2 or a.inner_folds<2 or a.bootstrap<0 or not a.seeds or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not a.alphas or not np.isfinite(a.alphas).all() or min(a.alphas)<=0:p.error('Invalid configuration')
    if not np.isfinite([a.scale_floor_relative,a.z_limit]).all() or not 0<a.scale_floor_relative<=1 or a.z_limit<=0:p.error("Invalid stability parameters")
    a.alphas=sorted(set(a.alphas))
    a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json'
    a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json'
    a.out_dir=a.out_dir or a.root/('5_latent_3c_self_test_outputs' if a.self_test else '5_latent_3c_outputs')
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



PCA_K=[1,2,3,5,10,20,40]
PLS_K=[1,2,3,5,10]
BLOCKS=['High third','Middle third','Low third','PC4+']
MODELS=[f'PCA{k}' for k in PCA_K]+['HD']+BLOCKS+[f'PLS{k}' for k in PLS_K]+['PLS selected']
HD=MODELS.index('HD'); P3=MODELS.index('PCA3'); PLS=MODELS.index('PLS selected')
MAX_PC=40


def views(A,tr,te,c,a):
    q=prepare(A,tr,te,c,a)
    Z,T=q['hd']; _,sv,V=np.linalg.svd(Z,full_matrices=False)
    rank=int(np.sum(sv>sv[0]*max(Z.shape)*np.finfo(float).eps)); V=V[:rank]; sv=sv[:rank]
    # Orient axes without target labels for reproducible numerical diagnostics.
    V=V*np.where(V[np.arange(rank),np.argmax(abs(V),1)]<0,-1,1)[:,None]
    U=Z@V.T; W=T@V.T; f=sv**2/np.sum(sv**2)
    def kernel(ix):
        if len(ix)==0:return None
        B=U[:,ix]; C=W[:,ix]; scale=np.sqrt(np.mean(np.sum(B**2,1)))
        if scale<=EPS:return None
        B=B/scale; C=C/scale
        return B@B.T,C@B.T
    parts=np.array_split(np.arange(rank),3)
    idx=[np.arange(min(k,rank)) for k in PCA_K]+[np.arange(rank)]+parts+[np.arange(3,rank)]
    K=[kernel(j) for j in idx]; K[HD]=(Z@Z.T,T@Z.T)
    return q,V,U,W,f,K,idx


def pls_path(Z,T,y,rank):
    from sklearn.cross_decomposition import PLSRegression
    # The same capped-rank rule is used in every fold. No tuning on test labels.
    cache={}; pred=[]; effective=[]; coefs=[]
    for k in PLS_K:
        n=min(k,rank,len(y)-1)
        if n not in cache:
            m=PLSRegression(n_components=n,scale=False,max_iter=1000,tol=1e-8)
            m.fit(Z,y); p=np.asarray(m.predict(T)).reshape(-1)
            if not np.isfinite(p).all():raise FloatingPointError('Nonfinite PLS prediction')
            cache[n]=(p,np.asarray(m.coef_).reshape(-1),int(np.sum(np.linalg.norm(m.x_scores_,axis=0)>EPS)))
        p,b,nactual=cache[n];pred.append(p);coefs.append(b);effective.append(nactual)
    return np.array(pred),np.array(effective),coefs


def fit_c(d,a):
    y=d['y'];g=d['groups'];n=len(y);S=len(a.seeds);M=len(MODELS);nr=HD+1+len(BLOCKS);na=len(a.alphas)
    pred=np.full((S,6,M,n),np.nan);fold_ids=np.full((S,n),-1,int);null=np.full((S,n),np.nan)
    records=[]; diagnostics=[[] for _ in SPACES];coeff=[[] for _ in SPACES];pls_coeff=[[] for _ in SPACES]
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(splits(g,np.arange(n),a.outer_folds,seed)):
            print(f'[3c] seed={seed} fold={fi+1}/{a.outer_folds}',flush=True)
            loss=np.zeros((6,nr,na)); counts=np.zeros((6,nr),int); ploss=np.zeros((6,len(PLS_K)))
            for it,iv in splits(g,tr,a.inner_folds,seed*1009+fi*37+17):
                for j in range(6):
                    q,V,U,W,f,K,ix=views(d['A'][j],it,iv,d['coverage'][j],a)
                    for m,k in enumerate(K):
                        if k is None:continue
                        p,_=ridge_path(*k,y[it],a.alphas);loss[j,m]+=np.sum((y[iv,None]-p)**2,0);counts[j,m]+=len(iv)
                    p,_,_=pls_path(*q['hd'],y[it],len(f));ploss[j]+=np.sum((p-y[iv])**2,1)
            fold_ids[si,te]=fi;null[si,te]=y[tr].mean(); rec={'seed':seed,'fold':fi,'train_indices':tr,'test_indices':te,'spaces':{}}
            for j,name in enumerate(SPACES):
                q,V,U,W,f,K,ix=views(d['A'][j],tr,te,d['coverage'][j],a);rank=len(f);Z,T=q['hd']
                # Blocks missing in ANY inner fold are unavailable, not silently replaced by HD.
                mse=np.full_like(loss[j],np.inf); valid=counts[j]==len(tr);mse[valid]=loss[j,valid]/len(tr)
                chosen=np.argmin(mse,1); effective=np.array([len(k) for k in ix]+[0]*(len(PLS_K)+1)); var=np.array([f[k].sum() for k in ix]); al=[]
                for m,k in enumerate(K):
                    if k is None or not valid[m]:al.append(None);continue
                    alpha=a.alphas[chosen[m]];p,w=ridge_path(*k,y[tr],[alpha]);pred[si,j,m,te]=p[:,0];al.append(alpha)
                    if m==HD:
                        b=Z.T@w[:,0]/q['hd_norm']; full=np.zeros(d['A'][j].shape[1]);full[q['feature_indices']]=b; coeff[j].append(full)
                        pc_b=V@b; energy=pc_b**2;energy/=max(energy.sum(),EPS)
                p,pe,cb=pls_path(Z,T,y[tr],rank);best=int(np.argmin(ploss[j]));pred[si,j,nr:nr+len(PLS_K),:][:,te]=p;pred[si,j,PLS,te]=p[best]
                effective[nr:nr+len(PLS_K)]=pe;effective[PLS]=pe[best]
                full=np.zeros(d['A'][j].shape[1]);full[q['feature_indices']]=cb[best]/q['hd_norm'];pls_coeff[j].append(full)
                # Train label sign only; test correlation never determines selected direction.
                train_r=np.array([rho(U[:,k],y[tr]) for k in range(min(rank,MAX_PC))]); test_r=np.array([rho(W[:,k],y[te]) for k in range(len(train_r))]); test_oriented=test_r*np.where(train_r<0,-1,1)
                diagnostics[j].append({'seed':seed,'fold':fi,'rank':rank,'variance':f,'coefficient_energy':energy,'train_abs_pc_rho':abs(train_r),'test_oriented_pc_rho':test_oriented,'effective_dimensions':effective,'variance_by_ridge_view':var,'guard_max':q['stability_audit']['after_guard_test_max_abs_z'],'clipped_fraction':q['stability_audit']['test_clipped_fraction']})
                rec['spaces'][name]={'ridge_alpha':al,'ridge_inner_mse':mse,'pls_inner_mse':ploss[j]/len(tr),'pls_selected_requested':PLS_K[best],'effective_dimensions':effective}
            records.append(rec)
        assert (fold_ids[si]>=0).all()
    # Require complete predictions for primary models. Optional blocks explicitly unavailable.
    primary=[i for i,k in enumerate(MODELS) if k not in BLOCKS]
    if not np.isfinite(pred[:,:,primary,:]).all():raise RuntimeError('Incomplete primary OOF predictions')
    return pred,fold_ids,null,records,diagnostics,coeff,pls_coeff


def pack(d,a,result):
    pred,fold_ids,null,records,diag,coeff,plsc=result;y=d['y'];S=len(a.seeds);M=len(MODELS)
    met=np.full((S,6,M,3),np.nan)
    for s in range(S):
        for j in range(6):
            for m in range(M):
                if np.isfinite(pred[s,j,m]).all():met[s,j,m]=metrics(y,pred[s,j,m])
    # Equal rank thirds: proportions vary with fold rank. Never zero-pad missing PCs for averages.
    def pad(arr,L):
        out=np.full((len(arr),L),np.nan)
        for i,v in enumerate(arr):out[i,:min(len(v),L)]=v[:L]
        return out
    pc=[];directions=[]
    for j in range(6):
        rr=diag[j];L=max(x['rank'] for x in rr);v=pad([x['variance'] for x in rr],L);e=pad([x['coefficient_energy'] for x in rr],L)
        train=pad([x['train_abs_pc_rho'] for x in rr],MAX_PC);test=pad([x['test_oriented_pc_rho'] for x in rr],MAX_PC)
        # cumulative variance/energy saturates at 1 past the numerical rank; per-PC means don't.
        cv=np.array([np.r_[np.cumsum(x['variance']),np.ones(L-x['rank'])] for x in rr]);ce=np.array([np.r_[np.cumsum(x['coefficient_energy']),np.ones(L-x['rank'])] for x in rr])
        pc.append({'variance':mean_sd(v),'cumulative_variance':mean_sd(cv),'coefficient_energy':mean_sd(e),'cumulative_coefficient_energy':mean_sd(ce),'train_abs_pc_rho':mean_sd(train),'test_oriented_pc_rho':mean_sd(test),'pc_fold_support':np.isfinite(test).sum(0),'rank_min':min(x['rank'] for x in rr),'rank_max':L,'effective_dimensions':mean_sd([x['effective_dimensions'] for x in rr]),'variance_by_ridge_view':mean_sd([x['variance_by_ridge_view'] for x in rr]),'guard_max':max(x['guard_max'] for x in rr),'mean_clipped_fraction':np.mean([x['clipped_fraction'] for x in rr])})
        def summarize_weights(B):
            B=np.array(B); norms=np.linalg.norm(B,axis=1); W=B/np.maximum(norms[:,None],EPS); ab=abs(W).mean(0);sg=W.mean(0); top=np.argsort(-ab)[:15]
            return {'mean_abs_unit':ab,'mean_signed_unit':sg,'top_features':[{'feature':d['names'][j][k],'abs_unit':ab[k],'signed_unit':sg[k]} for k in top]}
        directions.append({'feature_names':d['names'][j],'ridge':summarize_weights(coeff[j]),'pls':summarize_weights(plsc[j])})
    # Conditional paired group bootstrap across identical held-out predictions, not refitting.
    hd=pred[:,:,HD,:];p3=pred[:,:,P3,:];pls=pred[:,:,PLS,:]
    contrasts=np.stack([met[:,:,HD,0]-met[:,:,P3,0],met[:,:,PLS,0]-met[:,:,HD,0]],axis=-1)
    ci=[group_boot(y,d['groups'],hd,p3,a.bootstrap),group_boot(y,d['groups'],pls,hd,a.bootstrap)]
    # Stable 3b reference optional; only compare metrics when exact config, inputs and folds match.
    reference=None
    ref=a.input_3b or a.root/'5_latent_3b_outputs/5_latent_3b_property_direction_alignment.json'
    if a.input_3b and not ref.is_file():raise FileNotFoundError(ref)
    if not a.self_test and ref.is_file():
        old=read(ref);p=old['parameters'];same=old['experiment']=='5_latent_3b_property_direction_alignment' and old.get('revision')=='stable-fold-scaling-v2' and old['cohort']['item_ids']==d['ids'].tolist() and old['cohort']['canonical_groups']==d['groups'].tolist() and np.allclose(old['cohort']['CO2_log10_barrer'],y) and all(old['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a']) and all(p[k]==getattr(a,k) for k in ['seeds','outer_folds','inner_folds','alphas','scaling_mode','scale_floor_relative','z_limit']) and np.array_equal(old['oof']['outer_fold_id'],fold_ids)
        if not same:raise ValueError('3b reference mismatch. Use matching stable 3b or omit/move mismatched reference.')
        prev=np.array(old['oof']['predictions']);delta=np.max(abs(prev[:,:6,:]-hd));delta3=np.max(abs(prev[:,6:12,:]-p3));reference={'path':str(ref.resolve()),'sha256':sha(ref),'max_abs_HD_prediction_difference':delta,'max_abs_PCA3_prediction_difference':delta3}
        if max(delta,delta3)>1e-5: warnings.warn('3b OOF reproduction differs; inspect numerical rank/tuning ties before comparing.')
    return {'experiment':NAME,'revision':'1','target':a.target,'source':d['source'],'reference_3b':reference,'parameters':{'seeds':a.seeds,'outer_folds':a.outer_folds,'inner_folds':a.inner_folds,'alphas':a.alphas,'scaling_mode':a.scaling_mode,'scale_floor_relative':a.scale_floor_relative,'z_limit':a.z_limit,'bootstrap':a.bootstrap,'pca_requested':PCA_K,'pls_requested':PLS_K,'block_definition':'equal thirds of numerical training rank, not equal explained variance; PC4+ excludes first three; each block normalized by training RMS norm','coverage':dict(zip(SPACES,d['coverage']))},'cohort':{'item_ids':d['ids'],'canonical_groups':d['groups'],'CO2_log10_barrer':y,'n_items':len(y),'n_canonical_groups':len(set(d['groups']))},'panel_data':{'space_order':SPACES,'colors':COLORS,'model_order':MODELS,'metrics_per_seed':met,'metrics':mean_sd(met),'null_metrics':mean_sd([metrics(y,p) for p in null]),'pc':pc,'directions':directions,'contrast_names':['HD minus PCA3','Selected PLS minus HD'],'contrast_R2':mean_sd(contrasts),'contrast_R2_per_seed':contrasts,'contrast_conditional_group_bootstrap_95CI':ci},'oof':{'predictions':pred,'outer_fold_id':fold_ids,'training_mean_predictions':null},'outer_folds':records,'fold_pc_diagnostics':diag,'plot_style':{'font':'Arial','dpi':DPI,'palette':PALETTE},'limitations':['3b matched cohort and stable preprocessing retained. All transformations and alpha/PLS component selection use training data only.','Requested component counts above numerical rank are capped, not additional dimensions; effective dimensions stored. Block unavailable if empty in inner or outer fold; incomplete seed metrics null.','PC ranks are fold-specific axes; held-out PC correlations are signed using training correlation, descriptive averages, not independent tests or feature selection.','Ridge coefficient energy measures squared coefficient in orthogonal PC basis, not predictive importance or explained property variance. Backmapped coefficients are in guarded standardized units; clipping makes raw-feature mapping piecewise linear. PLS and Ridge weights are not causal effects.','Rank thirds vary across folds and spaces. Block RMS normalization changes regularization scale; compare only nested held-out results.','Bootstrap uses fixed predictions and groups, not model refits. Seed SD is descriptive, not independent uncertainty. Best observed dimension is exploratory, not prospectively validated.','PLS selected chooses component count using inner validation MSE. All fixed PLS paths are descriptive comparisons.']}


def draw_c(r,path):
    s=r['panel_data'];m=np.asarray(s['metrics']['mean'],float);sd=np.asarray(s['metrics']['sd'],float);pc=s['pc'];dirs=s['directions'];x=np.arange(6)
    fig,axs=plt.subplots(5,3,figsize=(15,20),layout='constrained');ax=axs.ravel()
    def title(i,t):ax[i].set_title(f'({chr(97+i)}) {t}',loc='left',fontsize=11,fontweight='bold')
    def finish(a):a.grid(axis='y',alpha=.17,color=PALETTE[-1]);a.set_axisbelow(True)
    def line(i,key,ylabel,cumulative=False):
        for j in range(6):
            y=np.asarray(pc[j][key]['mean'],float);k=np.arange(1,len(y)+1);a=ax[i];a.plot(k,y,color=PALETTE[j],lw=1.6,label=SHORT[j]);
        ax[i].set(xlabel='PC rank',ylabel=ylabel);finish(ax[i]);ax[i].axvline(3,color=INK,ls=':',lw=.8)
    def curves(i,metric,models):
        a=ax[i];ix=[MODELS.index(k) for k in models];xx=np.arange(len(ix))
        for j in range(6):
            y=m[j,ix,metric];e=sd[j,ix,metric];a.plot(xx,y,'o-',ms=3,lw=1.4,color=PALETTE[j],label=SHORT[j]);a.fill_between(xx,y-e,y+e,color=PALETTE[j],alpha=.09)
        a.set_xticks(xx,[k.replace('PCA','').replace('PLS','') if k not in ('HD','PLS selected') else k.replace('PLS selected','Selected') for k in models],rotation=0);a.set_ylabel(['OOF $R^2$','OOF MAE (log Barrer)','OOF Spearman rho'][metric]);finish(a)
        if metric!=1:a.axhline(0,color=INK,lw=.6)
    def grouped(i,models,metric):
        a=ax[i];ix=[MODELS.index(k) for k in models];w=.8/len(models)
        for j in range(6):
            for t,k in enumerate(ix):a.bar(j+(t-(len(ix)-1)/2)*w,m[j,k,metric],w,color=PALETTE[j],alpha=1 if t==0 else .7,edgecolor=INK if t else PALETTE[j],linewidth=.35,hatch=['','//','..','xx'][t%4],yerr=sd[j,k,metric],error_kw={'lw':.5,'capsize':1})
        from matplotlib.patches import Patch
        a.legend(handles=[Patch(facecolor=PALETTE[-1],edgecolor=INK,hatch=['','//','..','xx'][t%4],label=k) for t,k in enumerate(models)],fontsize=7,frameon=False);a.set_xticks(x,SHORT,rotation=32,ha='right');a.set_ylabel(['OOF $R^2$','OOF MAE','OOF Spearman rho'][metric]);finish(a);a.axhline(0,color=INK,lw=.6)
    title(0,'PCA explained variance');line(0,'variance','Variance fraction');ax[0].set_yscale('log')
    title(1,'Cumulative explained variance');line(1,'cumulative_variance','Cumulative fraction');ax[1].set_ylim(0,1.03)
    title(2,'PCA dimension vs held-out R2');curves(2,0,[f'PCA{k}' for k in PCA_K]+['HD']);ax[2].set_xlabel('Requested PCs (rank-capped)')
    title(3,'PCA dimension vs held-out rank');curves(3,2,[f'PCA{k}' for k in PCA_K]+['HD']);ax[3].set_xlabel('Requested PCs (rank-capped)')
    title(4,'PCA dimension vs held-out MAE');curves(4,1,[f'PCA{k}' for k in PCA_K]+['HD']);ax[4].set_xlabel('Requested PCs (rank-capped)')
    title(5,'Disjoint rank blocks and PC4+');grouped(5,BLOCKS,0)
    title(6,'Held-out PC association');line(6,'test_oriented_pc_rho','Train-sign-oriented test rho');ax[6].axhline(0,color=INK,lw=.7)
    title(7,'Training PC association');line(7,'train_abs_pc_rho','Training |rho|')
    title(8,'Ridge coefficient energy');line(8,'cumulative_coefficient_energy','Cumulative squared weight fraction');ax[8].set_ylim(0,1.03)
    title(9,'PLS component sweep');curves(9,0,[f'PLS{k}' for k in PLS_K]+['PLS selected','HD']);ax[9].set_xlabel('PLS components / nested-selected / HD')
    title(10,'HD, PCA3 and selected PLS');grouped(10,['HD','PCA3','PLS selected'],0)
    title(11,'Paired R2 contrasts');a=ax[11];con=np.asarray(s['contrast_R2']['mean'],float);cis=s['contrast_conditional_group_bootstrap_95CI']
    for j in range(6):
        for t in range(2):
            xx=j+(-.17 if t==0 else .17);v=con[j,t];a.bar(xx,v,.32,color=PALETTE[j],hatch='' if t==0 else '//',edgecolor=INK,linewidth=.35)
            if cis[t] is not None:
                lo,hi=cis[t][j];a.plot([xx,xx],[lo,hi],color=INK,lw=.8);a.plot([xx-.05,xx+.05],[lo,lo],color=INK,lw=.8);a.plot([xx-.05,xx+.05],[hi,hi],color=INK,lw=.8)
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(facecolor=PALETTE[-1],label='HD - PCA3'),Patch(facecolor=PALETTE[-1],edgecolor=INK,hatch='//',label='PLS - HD')],frameon=False,fontsize=7);a.set_xticks(x,SHORT,rotation=32,ha='right');a.axhline(0,color=INK,lw=.7);a.set_ylabel('Delta OOF R2');finish(a)
    title(12,'FTIR full direction backmapping');a=ax[12];names=dirs[0]['feature_names'];
    try:wn=np.asarray(names,float)
    except (TypeError,ValueError):wn=np.arange(len(names));a.set_xlabel('Feature index')
    else:a.set_xlabel(r'Wavenumber (cm$^{-1}$)')
    order=np.argsort(wn)
    for method,ls in [('ridge','-'),('pls','--')]:a.plot(wn[order],np.asarray(dirs[0][method]['mean_abs_unit'])[order],color=PALETTE[0],ls=ls,label=method.upper(),lw=1.25)
    a.set_ylabel('Mean |unit coefficient|');a.legend(frameon=False);finish(a)
    for i,j in [(13,1),(14,2)]:
        title(i,SHORT[j]+' Ridge direction');a=ax[i];names=dirs[j]['feature_names'];vals=np.asarray(dirs[j]['ridge']['mean_abs_unit'],float)
        if all(' | ' in n for n in names):
            bands=list(dict.fromkeys(n.split(' | ')[0] for n in names));features=list(dict.fromkeys(n.split(' | ')[1] for n in names));mat=np.full((len(features),len(bands)),np.nan)
            for n,v in zip(names,vals):b,f=n.split(' | ',1);mat[features.index(f),bands.index(b)]=v
            cmap=LinearSegmentedColormap.from_list('fixed_'+str(j),['white',PALETTE[j],INK]);im=a.imshow(mat,aspect='auto',cmap=cmap,vmin=0);a.set_xticks(np.arange(len(bands)),bands,rotation=55,ha='right',fontsize=6);a.set_yticks(np.arange(len(features)),features,fontsize=7);a.set_xlabel(r'Window (cm$^{-1}$)');fig.colorbar(im,ax=a,shrink=.75,label='Mean |unit coefficient|')
        else:
            ix=np.argsort(vals)[-10:];a.barh(np.arange(len(ix)),vals[ix],color=PALETTE[j]);a.set_yticks(np.arange(len(ix)),[names[k] for k in ix],fontsize=7);a.set_xlabel('Mean |unit coefficient|')
    handles,labels=ax[1].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=6,frameon=False,fontsize=9) if matplotlib.__version__.split('.')[0:2] >= ['3','7'] else ax[1].legend(frameon=False,fontsize=7)
    fig.suptitle(f'5_latent | Stage 3c: Property subspace decomposition | {r["cohort"]["n_items"]} Items / {r["cohort"]["n_canonical_groups"]} groups\nNested group validation | {len(r["parameters"]["seeds"])} seeds | Curves and bars: mean +/- seed SD',fontsize=14,fontweight='bold')
    fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)


def main():
    a=parse();font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Not a 3c result')
    else:
        with threadpool_limits(limits=a.threads):
            d=synthetic() if a.self_test else load(a);res=fit_c(d,a);r=pack(d,a,res)
        if a.self_test:
            assert np.isfinite(res[0][:,:,HD,:]).all()
            assert all(not set(d['groups'][v['train_indices']])&set(d['groups'][v['test_indices']]) for v in res[3])
            if a.scaling_mode=='stable':assert all(v['guard_max']<=a.z_limit+EPS for v in r['panel_data']['pc'])
    r['plot_style']['font_actual']=font;r=clean(r);buf=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(buf)>LIMIT:raise ValueError(f'JSON {len(buf):,} exceeds {LIMIT:,} bytes; not truncated')
    png=a.out_dir/(NAME+'.png');jp=a.out_dir/(NAME+'.json');draw_c(r,png)
    if not a.replot_json:jp.write_bytes(buf)
    print(f'[3c] JSON {len(buf):,} bytes');print(png);print(a.replot_json or jp)
    for j,name in enumerate(SPACES):
        mm=r['panel_data']['metrics']['mean'][j];print(f'{name:16s} PCA3 R2={mm[P3][0]:.3f} | HD R2={mm[HD][0]:.3f} | PLS R2={mm[PLS][0]:.3f}')

if __name__=='__main__':main()
