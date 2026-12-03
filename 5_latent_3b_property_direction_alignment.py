#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5_latent 3b: property-direction alignment with nested group validation.

Run from polybench2026. Reads fresh 1a raw Item blocks and 3a native fine
features; does not reuse globally fitted 3a PCA coordinates for prediction.
All preprocessing, PCA, kernel normalization and ridge tuning are fold-local.
A ridge direction is a linear supervised projection, not a causal direction.
Stable revision: fold-local scale floor and symmetric standardized-feature guard.
Outputs one 600-dpi PNG and one JSON (<= 10,000,000 bytes).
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

NAME='5_latent_3b_property_direction_alignment'
SPACES=['FTIR full','FTIR fine_core','FTIR fine_full','RDKit','Polymer','Chain']
SHORT=['FTIR full','Fine core','Fine full','RDKit','Polymer','Chain']
# Fixed representation colors, identical in every panel.
PALETTE=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#8491B4']
COLORS=dict(zip(SPACES,PALETTE))
INK=PALETTE[3]; EPS=1e-12; DPI=600; LIMIT=10_000_000
PAIRS=list(combinations(range(6),2))
MODELS=[('HD',i) for i in range(6)]+[('PCA3',i) for i in range(6)]+[('PAIR',i,j) for i,j in PAIRS]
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
    a=p.parse_args();a.root=a.root.resolve()
    if a.threads<1 or a.outer_folds<2 or a.inner_folds<2 or a.bootstrap<0 or not a.seeds or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not a.alphas or not np.isfinite(a.alphas).all() or min(a.alphas)<=0:p.error('Invalid configuration')
    if not np.isfinite([a.scale_floor_relative,a.z_limit]).all() or not 0<a.scale_floor_relative<=1 or a.z_limit<=0:p.error("Invalid stability parameters")
    a.alphas=sorted(set(a.alphas))
    a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json'
    a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json'
    a.out_dir=a.out_dir or a.root/('5_latent_3b_self_test_outputs' if a.self_test else ('5_latent_3b_original_outputs' if a.scaling_mode=='original' else '5_latent_3b_outputs'))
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


def kernels(d,tr,te,a):
    pp=[prepare(A,tr,te,c,a) for A,c in zip(d['A'],d['coverage'])];K={}
    for i,v in enumerate(pp):
        for key,view in [('HD','hd'),('PCA3','pca')]:
            Z,T=v[view];K[key,i]=(Z@Z.T,T@Z.T)
    for i,j in PAIRS:
        K['PAIR',i,j]=tuple((u+v)/2 for u,v in zip(K['HD',i],K['HD',j]))
    return pp,K


def ridge_path(K,C,y,alphas):
    """Train-centered y and kernel, intercept = training mean."""
    lam,U=np.linalg.eigh((K+K.T)/2);lam=np.maximum(lam,0.)
    mean=y.mean();target=U.T@(y-mean)
    dual=U@(target[:,None]/(lam[:,None]+np.asarray(alphas)[None,:]))
    pred=C@dual+mean
    if not np.isfinite(pred).all():raise FloatingPointError('Nonfinite predictions')
    return pred,dual


def model_name(m):return m[0]+':'+ ' + '.join(SPACES[i] for i in m[1:])


def fit(d,a):
    y=d['y'];g=d['groups'];n=len(y);alphas=np.asarray(a.alphas,float);S=len(a.seeds);N=len(MODELS)
    pred=np.full((S,N,n),np.nan);base=np.full((S,len(PAIRS),n),np.nan);null=np.full((S,n),np.nan)
    fold_id=np.full((S,n),-1,int);records=[];direction=[]
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(splits(g,np.arange(n),a.outer_folds,seed)):
            print(f'[3b] seed {seed} | fold {fi+1}/{a.outer_folds}',flush=True)
            loss=np.zeros((N,len(alphas)));nval=0
            for it,iv in splits(g,tr,a.inner_folds,seed*1009+fi*37+17):
                _,K=kernels(d,it,iv,a);nval+=len(iv)
                for m,model in enumerate(MODELS):
                    p,_=ridge_path(*K[model],y[it],alphas);loss[m]+=np.sum((y[iv,None]-p)**2,0)
            if nval!=len(tr):raise RuntimeError('Inner validation did not cover training cohort')
            loss/=nval;best=np.argmin(loss,1)
            pp,K=kernels(d,tr,te,a);fold_id[si,te]=fi;null[si,te]=np.mean(y[tr]);fold={}
            for m,model in enumerate(MODELS):
                p,w=ridge_path(*K[model],y[tr],[alphas[best[m]]]);pred[si,m,te]=p[:,0]
                fold[model_name(model)]={'alpha':alphas[best[m]],'inner_mse':loss[m,best[m]],'inner_mse_path':loss[m]}
                if model[0]=='HD':
                    i=model[1];q=pp[i];Z,T=q['hd'];b=(Z.T@w[:,0])/q['hd_norm'];v=np.zeros(d['A'][i].shape[1]);v[q['feature_indices']]=b
                    # Standardized-coordinate coefficients (training SD units), mapped back to common feature indices.
                    # Normalize direction only for stability; coefficients and score predictions are distinct objects.
                    norm=np.linalg.norm(v);unit=v/norm if norm>EPS else np.zeros_like(v)
                    direction.append({'seed':seed,'fold':fi,'space':SPACES[i],'unit_standardized_coefficients':unit,'coefficient_norm':norm,'retained_indices':q['feature_indices'],'variance_3':q['variance_3'],'test_max_abs_z':q['test_max_abs_z'],'test_imputed_fraction':q['imputed_test_fraction'],'train_rank':q['train_rank'],'stability_audit':q['stability_audit']})
            chosen=[]
            for pi,(i,j) in enumerate(PAIRS):
                k=i if loss[i,best[i]]<=loss[j,best[j]] else j;base[si,pi,te]=pred[si,k,te];chosen.append(SPACES[k])
            records.append({'seed':seed,'fold':fi,'train_indices':tr,'test_indices':te,'models':fold,'pair_inner_selected_single':chosen})
        if np.any(fold_id[si]<0) or not np.isfinite(pred[si]).all():raise RuntimeError('Incomplete OOF predictions')
    return pred,base,null,fold_id,records,direction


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


def summarise(d,a,fit_result):
    pred,base,null,fold_id,records,directions=fit_result;y=d['y'];S=len(a.seeds);n=len(y)
    met=np.array([[metrics(y,p) for p in row] for row in pred]);nullmet=np.array([metrics(y,p) for p in null]);bmet=np.array([[metrics(y,p) for p in row] for row in base])
    hd=pred[:,:6];pca=pred[:,6:12];pair=pred[:,12:];hs=np.array([matrix(p) for p in hd]);ps=np.array([matrix(p) for p in pca]);res=np.array([matrix(y-p) for p in hd]);gain=met[:,12:,0]-bmet[:,:,0]
    gain_best=np.array([[met[si,12+pi,0]-max(met[si,i,0],met[si,j,0]) for pi,(i,j) in enumerate(PAIRS)] for si in range(S)])
    ga=mean_sd(gain);gb=mean_sd(gain_best);ci=group_boot(y,d['groups'],pair,base,a.bootstrap)
    gmat=np.full((6,6),np.nan);gmat_best=gmat.copy();pair_r2=gmat.copy()
    for pi,(i,j) in enumerate(PAIRS):
        gmat[i,j]=gmat[j,i]=ga['mean'][pi];gmat_best[i,j]=gmat_best[j,i]=gb['mean'][pi];pair_r2[i,j]=pair_r2[j,i]=met[:,12+pi,0].mean()
    # Within-space coefficient direction stability across training folds.
    stab=[];top=[];score_stability=[];coefficient_details={}
    for i,k in enumerate(SPACES):
        dd=[r for r in directions if r['space']==k];V=np.asarray([r['unit_standardized_coefficients'] for r in dd]);cs=V@V.T;tri=cs[np.triu_indices(len(V),1)];stab.append(np.mean(tri) if len(tri) else np.nan)
        ssim=[rho(hd[s,i],hd[t,i]) for s,t in combinations(range(S),2)];score_stability.append(np.nanmean(ssim) if ssim else np.nan)
        av=np.mean(abs(V),0);signed=np.mean(V,0);ix=np.argsort(-av)[:min(12,len(av))];top.append([{'feature':d['names'][i][j],'mean_abs_unit_coefficient':av[j],'mean_signed_unit_coefficient':signed[j]} for j in ix]);coefficient_details[k]={'feature_names':d['names'][i],'mean_abs_unit_coefficient':av,'mean_signed_unit_coefficient':signed,'nonzero_fraction':np.mean(abs(V)>EPS,0),'fold_cosine_matrix':cs}
    audit_rows=[]
    for i,k in enumerate(SPACES):
        dd=[r for r in directions if r['space']==k]; aa=[r['stability_audit'] for r in dd]
        for rec in aa:
            for t in rec['top_raw_extrapolations']:
                t['Item']=d['ids'][t['row_index']];t['feature']=d['names'][i][t['feature_index']]
        err=(hd[:,i]-y[None,:])**2; e=err.sum(0);order=np.argsort(-e)[:5]
        audit_rows.append({'space':k,'max_raw_test_z':max(v['raw_test_max_abs_z'] for v in aa),'max_after_floor_z':max(v['after_floor_test_max_abs_z'] for v in aa),'max_after_guard_z':max(v['after_guard_test_max_abs_z'] for v in aa),'max_after_center_z':max(v['after_center_test_max_abs_z'] for v in aa),'mean_test_clipped_fraction':np.mean([v['test_clipped_fraction'] for v in aa]),'mean_floored_columns':np.mean([v['scale_floor_feature_count'] for v in aa]),'max_abs_OOF_prediction':np.max(np.abs(hd[:,i])),'worst_items':[{'Item':d['ids'][j],'actual':y[j],'predictions_per_seed':hd[:,i,j],'fraction_total_SSE':e[j]/e.sum() if e.sum()>EPS else 0.} for j in order]})
    # Same-Item predictions from different repetitions are not independent; ensemble is descriptive.
    ensemble=hd.mean(0);m=mean_sd(met);h=mean_sd(hs);p=mean_sd(ps);r=mean_sd(res)
    out={'numerical_stability':audit_rows,'space_order':SPACES,'short_labels':SHORT,'colors':COLORS,'metric_names':['R2','MAE','Spearman rho'],'model_order':[model_name(x) for x in MODELS],'pair_order':[[SPACES[i],SPACES[j]] for i,j in PAIRS],'metrics_per_seed':met,'metrics':m,'null_metrics_per_seed':nullmet,'pair_baseline_metrics_per_seed':bmet,'HD_geometry':d['hd'],'PCA3_geometry':d['ld'],'HD_OOF_alignment':h,'PCA3_OOF_alignment':p,'HD_OOF_alignment_per_seed':hs,'PCA3_OOF_alignment_per_seed':ps,'HD_residual_alignment':r,'HD_residual_alignment_per_seed':res,'HD_score_minus_geometry':h['mean']-d['hd'],'pair_gain_vs_inner_selected_single':ga,'pair_gain_vs_inner_selected_single_per_seed':gain,'pair_gain_vs_stronger_single_per_seed':gain_best,'pair_gain_vs_stronger_single':gb,'pair_gain_bootstrap_conditional_95CI':ci,'pair_gain_matrix':gmat,'pair_gain_stronger_single_matrix':gmat_best,'pair_R2_matrix':pair_r2,'direction_coefficient_stability':stab,'OOF_score_stability_across_seeds':score_stability,'top_direction_features':top,'coefficient_details':coefficient_details,'HD_OOF_seed_mean':ensemble,'PCA3_OOF_seed_mean':pca.mean(0)}
    return {'experiment':NAME,'revision':'stable-fold-scaling-v2','target':a.target,'source':d['source'],'parameters':{'seeds':a.seeds,'outer_folds':a.outer_folds,'inner_folds':a.inner_folds,'alphas':a.alphas,'scaling_mode':a.scaling_mode,'scale_floor_relative':a.scale_floor_relative,'z_limit':a.z_limit,'column_coverage_by_space':dict(zip(SPACES,d['coverage'])),'bootstrap':a.bootstrap,'threads':a.threads,'block_normalization':'mean squared training norm = 1; two-block kernel = mean of two normalized kernels'},'cohort':{'item_ids':d['ids'],'canonical_groups':d['groups'],'CO2_log10_barrer':y,'n_items':n,'n_canonical_groups':len(set(d['groups']))},'panel_data':out,'oof':{'predictions':pred,'pair_inner_selected_single_predictions':base,'training_mean_predictions':null,'outer_fold_id':fold_id},'outer_folds':records,'direction_folds':directions,'plot_style':{'font':'Arial','dpi':DPI,'palette':PALETTE,'figsize':[16,24]},'limitations':['Stable mode uses a predetermined training-relative SD floor and symmetric feature clipping in inner and outer folds; after clipping, training mean is subtracted from both sets. No labels or held-out statistics determine the guard; no target/prediction clipping. Clipping alters geometry and makes the raw-feature mapping piecewise linear. Results are a post hoc stability revision, not independent confirmation.','Fixed 3a cohort conditional on pre-existing eligibility; all model transformations and tuning are trained within folds.','HD score is the out-of-fold ridge prediction (supervised linear projection plus intercept); PCA3 score is ridge on training-only PCA3.','Cross-space score correlation is descriptive, may reflect shared target or fold effects, and is not the same estimand as pairwise distance correlation.','Residual correlation can be inflated by the shared observed target; only paired held-out fusion improvement tests incremental predictive utility.','Fusion uses equal-energy blocks, equal fixed weights, and nested alpha tuning. No claim that this is the optimal fusion model or reproduces historical model B.','Stronger single per seed is a conservative post hoc reference, not a prospectively selected baseline. Primary pair comparator is inner-selected single on the same outer split.','Conditional group bootstrap uses fixed OOF predictions, not refits; it does not capture full model-selection or split uncertainty. Seed SD is descriptive, not a confidence interval.','Standardized coefficient cosines use different fold-specific SDs and feature sets; direction stability is approximate. Coefficients are not causal effects.','3a geometry matrices are descriptive full-cohort comparisons only; no 3a PCA scores used for prediction.','Native fine per-Item aggregation uses no CO2; the 3a matched cohort is retained.']}


def style(a):
    try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
    except ValueError:
        if not a.allow_font_fallback:raise RuntimeError('Arial unavailable; install Arial or use --allow-font-fallback for diagnostics')
        font='DejaVu Sans';warnings.warn('Diagnostic font fallback: '+font)
    plt.rcParams.update({'font.family':font,'font.sans-serif':[font],'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold','mathtext.default':'regular','axes.unicode_minus':False,'font.size':9,'axes.titlesize':11,'axes.titleweight':'bold','axes.labelcolor':INK,'axes.titlecolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.spines.top':False,'axes.spines.right':False,'legend.fontsize':8})
    return font


def draw(r,path):
    s=r['panel_data'];labels=s['short_labels'];x=np.arange(6);m=np.asarray(s['metrics']['mean'],float);sd=np.asarray(s['metrics']['sd'],float)
    div=LinearSegmentedColormap.from_list('six_div',[PALETTE[3],PALETTE[5],'white',PALETTE[4],PALETTE[0]])
    seq=LinearSegmentedColormap.from_list('six_seq',['white',PALETTE[1],PALETTE[2],PALETTE[3]])
    fig,ax=plt.subplots(6,3,figsize=r['plot_style']['figsize'],layout='constrained');ax=ax.ravel()
    def title(a,k,t):a.set_title(f'({k}) {t}',loc='left',pad=9)
    def heat(a,k,t,M,vmin,vmax,cmap,fmt='.2f',diag=True):
        M=np.asarray(M,float);im=a.imshow(np.ma.masked_invalid(M),cmap=cmap,vmin=vmin,vmax=vmax,aspect='equal');a.set_xticks(x,labels,rotation=40,ha='right');a.set_yticks(x,labels);title(a,k,t)
        for i in range(6):
            for j in range(6):
                v=M[i,j]
                if np.isfinite(v):
                    rgb=im.cmap(im.norm(v))[:3];lum=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2];a.text(j,i,format(v,fmt),ha='center',va='center',fontsize=8,color='white' if lum<.48 else INK)
        fig.colorbar(im,ax=a,shrink=.78,pad=.025)
    def bar(a,k,t,vals,err=None,yl='',ylim=None):
        a.bar(x,vals,yerr=err,color=PALETTE,edgecolor=INK,linewidth=.35,capsize=2,error_kw={'ecolor':INK,'lw':.8});a.set_xticks(x,labels,rotation=40,ha='right');a.set_ylabel(yl);a.axhline(0,color=INK,lw=.6);a.grid(axis='y',alpha=.2,color=PALETTE[5]);title(a,k,t)
        if ylim is not None:a.set_ylim(*ylim)
    heat(ax[0],'a','Original HD geometry',s['HD_geometry'],-1,1,div)
    heat(ax[1],'b','3D PCA geometry',s['PCA3_geometry'],-1,1,div)
    heat(ax[2],'c','HD supervised OOF score alignment',s['HD_OOF_alignment']['mean'],-1,1,div)
    heat(ax[3],'d','PCA3 supervised OOF score alignment',s['PCA3_OOF_alignment']['mean'],-1,1,div)
    delta=np.asarray(s['HD_score_minus_geometry'],float);np.fill_diagonal(delta,np.nan);v=max(.1,np.nanmax(abs(delta)));heat(ax[4],'e','Score rho minus HD geometry rho',delta,-v,v,div)
    heat(ax[5],'f','HD OOF residual alignment',s['HD_residual_alignment']['mean'],-1,1,div)
    # Same representation color; hatching distinguishes feature view.
    for i in [6,7,8]:
        k=i-6;a=ax[i];w=.36
        for j,c in enumerate(PALETTE):
            a.bar(j-w/2,m[j,k],w,yerr=sd[j,k],color=c,edgecolor=INK,linewidth=.4,capsize=2,error_kw={'ecolor':INK,'lw':.7})
            a.bar(j+w/2,m[6+j,k],w,yerr=sd[6+j,k],color=c,alpha=.55,hatch='///',edgecolor=INK,linewidth=.4,capsize=2,error_kw={'ecolor':INK,'lw':.7})
        a.set_xticks(x,labels,rotation=40,ha='right');a.grid(axis='y',alpha=.2,color=PALETTE[5]);a.axhline(0,color=INK,lw=.6)
        from matplotlib.patches import Patch
        a.legend(handles=[Patch(facecolor=PALETTE[3],label='HD'),Patch(facecolor=PALETTE[3],alpha=.55,hatch='///',label='PCA3')],frameon=False)
        title(a,'ghi'[k],['Held-out R2','Held-out MAE (log10 Barrer)','Held-out CO2 rank correlation'][k]);a.set_ylabel(['R2','MAE','Spearman rho'][k])
        if k in (0,1):a.axhline(np.mean(np.asarray(s['null_metrics_per_seed'])[:,k]),color=PALETTE[0],ls='--',lw=.9,label='Training mean')
    gg=np.asarray(s['pair_gain_matrix'],float);v=max(.05,np.nanmax(abs(gg)));heat(ax[9],'j','Fusion gain vs inner-selected single',gg,-v,v,div,fmt='+.2f')
    gg2=np.asarray(s['pair_gain_stronger_single_matrix'],float);v=max(.05,np.nanmax(abs(gg2)));heat(ax[10],'k','Fusion gain vs stronger single (post hoc)',gg2,-v,v,div,fmt='+.2f')
    q=np.asarray(s['pair_R2_matrix'],float);v=max(.1,np.nanmax(abs(q)));heat(ax[11],'l','Two-space held-out R2',q,-v,v,div)
    bar(ax[12],'m','HD direction stability',s['direction_coefficient_stability'],yl='Mean coefficient cosine',ylim=(-1,1.04))
    bar(ax[13],'n','OOF score repeatability',s['OOF_score_stability_across_seeds'],yl='Mean between-seed Spearman rho',ylim=(-1,1.04))
    # Direct property direction illustration: each space is a distinct color.
    a=ax[14];yy=np.asarray(r['cohort']['CO2_log10_barrer'],float);p=np.asarray(s['HD_OOF_seed_mean'],float);lims=[min(yy.min(),p.min()),max(yy.max(),p.max())]
    a.plot(lims,lims,ls='--',color=INK,lw=.9)
    for i,c in enumerate(PALETTE):a.scatter(yy,p[i],s=10,color=c,alpha=.55,linewidths=0,label=labels[i])
    a.set(xlabel=r'Measured log$_{10}$ CO$_2$ (Barrer)',ylabel=r'OOF score (log$_{10}$ Barrer)');title(a,'o','Property scores vs measured CO2');a.legend(ncol=2,frameon=False,fontsize=7)
    aa=s.get('numerical_stability')
    if aa:
        # Show pre/post guard on a log axis to preserve visibility of the ordinary spaces.
        a=ax[15];w=.25
        for j,c in enumerate(PALETTE):
            for t,key,hatch in [(-1,'max_raw_test_z',''),(0,'max_after_floor_z','//'),(1,'max_after_guard_z','xx')]:
                a.bar(j+t*w,max(aa[j][key],1e-6),w,color=c,edgecolor=INK,linewidth=.4,hatch=hatch,alpha=1 if t==-1 else .65)
        a.set_yscale('log');a.set_xticks(x,labels,rotation=40,ha='right');a.set_ylabel('Max absolute held-out z (log scale)');title(a,'p','Raw, scale floor, and guard');a.legend(handles=[Patch(facecolor=INK,label='Raw'),Patch(facecolor=INK,hatch='//',label='Floor'),Patch(facecolor=INK,hatch='xx',label='Guard')],frameon=False,fontsize=7)
        bar(ax[16],'q','Held-out features clipped',[100*v['mean_test_clipped_fraction'] for v in aa],yl='Mean clipped entries (%)')
        bar(ax[17],'r','Worst Item error concentration',[100*v['worst_items'][0]['fraction_total_SSE'] for v in aa],yl='Share of total SSE (%)',ylim=(0,105))
        for j,v in enumerate(aa):ax[17].text(j,100*v['worst_items'][0]['fraction_total_SSE']+2,str(v['worst_items'][0]['Item']),ha='center',fontsize=8)
    else:
        for a in ax[15:]:a.set_visible(False)
    fig.suptitle(f'5_latent | Stage 3b: Property direction alignment | {r["cohort"]["n_items"]} Items / {r["cohort"]["n_canonical_groups"]} groups\nNested grouped validation | {r["parameters"].get("scaling_mode","original")} scaling | {len(r["parameters"]["seeds"])} seeds | Bars: mean +/- seed SD',fontsize=15,fontweight='bold')
    fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)


def synthetic():
    rng=np.random.default_rng(40);n=48;ids=np.array([str(i) for i in range(n)]);g=np.array([f'g{i//2}' for i in range(n)]);u=rng.normal(size=n);v=rng.normal(size=n);y=1.2*u+.9*v+rng.normal(0,.25,n)
    A=[np.c_[u+rng.normal(0,.2,n),rng.normal(size=(n,12))],np.c_[u+rng.normal(0,.5,n),rng.normal(size=(n,8))],np.c_[u+rng.normal(0,.3,n),rng.normal(size=(n,10))],np.c_[u,rng.normal(size=(n,4))],np.c_[u+.4*v,rng.normal(size=(n,8))],np.c_[v,rng.normal(size=(n,7))]]
    A[1][0,2]=np.nan;A[1][:,3]=1.+rng.normal(0,1e-4,n);A[1][0,3]=1.5;A[2][:,3]=A[1][:,3];A[5][:,-1]=1;names=[[f'f{j}' for j in range(z.shape[1])] for z in A]
    hd=matrix([pdist(np.nan_to_num(z)) for z in A]);ld=hd.copy()
    return dict(ids=ids,groups=g,y=y,A=A,names=names,coverage=[.8,.5,.5,.8,.8,.8],hd=hd,ld=ld,source={'mode':'synthetic','historical_4_latent_outputs_read':[]})


def main():
    a=parse();font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Not a 3b result')
    else:
        with threadpool_limits(limits=a.threads):
            d=synthetic() if a.self_test else load(a);result=fit(d,a);r=summarise(d,a,result)
        if a.self_test:
            pred,base,null,fold_id,records,directions=result
            assert pred.shape==(len(a.seeds),27,len(d['y'])) and np.isfinite(pred).all() and np.isfinite(base).all()
            for rec in records:assert not set(d['groups'][rec['train_indices']])&set(d['groups'][rec['test_indices']])
            assert len(directions)==len(a.seeds)*a.outer_folds*6
            if a.scaling_mode=='stable':
                assert all(v['stability_audit']['after_guard_test_max_abs_z']<=a.z_limit+EPS for v in directions)
                assert any(v['stability_audit']['raw_test_max_abs_z']>100 for v in directions)
    r['plot_style']['font_actual']=font;r=clean(r);buf=json.dumps(r,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode('utf-8')
    if len(buf)>LIMIT:raise ValueError(f'JSON {len(buf):,} bytes exceeds {LIMIT:,}; no truncated output written')
    jp=a.out_dir/(NAME+'.json');png=a.out_dir/(NAME+'.png')
    draw(r,png)
    if not a.replot_json:jp.write_bytes(buf)
    print(f'[3b] JSON {len(buf):,} bytes | {r["cohort"]["n_items"]} Items');print(jp if not a.replot_json else a.replot_json);print(png)
    for i,k in enumerate(SPACES):
        m=r['panel_data']['metrics']['mean'][i];print(f'{k:16s} HD | R2={m[0]:.3f} | MAE={m[1]:.3f} | rho={m[2]:.3f}')

if __name__=='__main__':main()
