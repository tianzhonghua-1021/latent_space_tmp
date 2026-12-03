#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_14e | Property-guided virtual-descriptor discovery (nested GroupKFold).

Scientific question
-------------------
Can low-dimensional mathematical features derived from FTIR / RDKit / optional
FROZEN, property-independent polymer embeddings improve CO2 permeability
prediction for polymers completely unseen during fitting AND formula selection?

Critical design
---------------
- 13b's Bath cohort, interpolation, FTIR PCA(24), scaling, CatBoost, and
  polymer-disjoint split generator are reused, not reimplemented.
- OUTER GroupKFold: only final held-out polymer evaluation.
- INNER GroupKFold: candidate screening, CatBoost re-ranking and greedy choice.
- The cheap first screen uses fold-local FTIR PCA + weighted Ridge (for ranking
  candidates only). A shortlist is re-ranked by the SAME CatBoost as baseline.
- Selected 0..K additional features are fitted only from outer-train data.
- The exact 13b FTIR-only CatBoost is always fitted as a paired baseline.
- Two fixed negative controls: global constant and identity-stable random noise.
- Primary metric: polymer-uniform R2 after averaging predictions across FTIR
  replicates per polymer. Spectrum R2 is supplementary.
- Results: exactly ONE four-panel PNG and ONE compact JSON (<10 MB).

No target-dependent / synthetic-y descriptors are allowed in test inputs.
The optional embeddings CSV MUST come from unsupervised/pretrained features,
not property-supervised targets or transformations fit using all CO2 labels.

Required files, alongside this script in polybench2026:
  4_latent_13b_identity_property_gap_audit.py
  2_spec_stage1_reproduction/data/bath1709/{Dataset.csv,graphs.csv}
  2_spec_stage1_reproduction/sources/ftir_prior/data/<spectrum_id>.csv

Examples
--------
  python 4_latent_14e_virtual_descriptor_discovery.py --target CO2 --threads 4
  python 4_latent_14e_virtual_descriptor_discovery.py --seeds 40 42 123 2025 2026 --threads 4
  python 4_latent_14e_virtual_descriptor_discovery.py --self-test
  python 4_latent_14e_virtual_descriptor_discovery.py --polymer-embeddings pretrained_latents.csv --embedding-prefix emb_ --threads 4

One outer seed is a pilot, NOT a conclusive performance estimate. Repeated CV
seeds on the same cohort are correlated. Candidate families are exploratory;
nested CV does not undo prior dataset-specific hypothesis selection (e.g. 14d)
or replace an independently held-out external validation cohort.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from tqdm.auto import tqdm

NAME = '4_latent_14e_virtual_descriptor_discovery'
LIMIT_BYTES = 10_000_000
COLORS = {'base':'#4779a9','selected':'#308e85','noise':'#9a9fa5',
          'constant':'#8b79a9','negative':'#c57d57','ink':'#273948'}
BANDS = [(650,900),(900,1200),(1200,1500),(1500,1800),
         (1800,2200),(2200,2500),(2500,2800),(2800,3100),
         (3100,3600),(3600,4000)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir',default=None,help='Bath root as in 13b')
    p.add_argument('--reference-script',default=None,help='Optional exact path to 13b .py (default: sibling)')
    p.add_argument('--out-dir',default=None)
    p.add_argument('--target',choices=['CO2','H2','He','N2','O2','CH4'],default='CO2')
    p.add_argument('--seeds',nargs='+',type=int,default=[40],
                   help='Outer seeds. Pilot default: 40; confirmation: 40 42 123 2025 2026')
    p.add_argument('--outer-folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--ftir-dim',type=int,default=24)
    p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw')
    p.add_argument('--iterations',type=int,default=400)
    p.add_argument('--depth',type=int,default=6)
    p.add_argument('--learning-rate',type=float,default=.05)
    p.add_argument('--l2',type=float,default=5.)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--candidate-limit',type=int,default=210,
                   help='Deterministic, category-balanced cap on formula pool')
    p.add_argument('--shortlist',type=int,default=6,
                   help='Top cheap Ridge-screen features tested with inner CatBoost')
    p.add_argument('--max-selected',type=int,default=2,
                   help='Maximum number of additional features (1..3 recommended)')
    p.add_argument('--min-inner-mse-gain',type=float,default=.005,
                   help='Per-polymer INNER-CV MSE improvement required for each greedy step')
    p.add_argument('--ridge-alpha',type=float,default=12.,help='Screening only, not final model')
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--bootstrap-seed',type=int,default=20261405)
    p.add_argument('--no-rdkit',action='store_true',help='Skip RDKit-based candidates')
    p.add_argument('--polymer-embeddings',default=None,
                   help='Optional CSV: one row per Item; numeric frozen embeddings, NO property labels')
    p.add_argument('--embedding-prefix',default='emb_',
                   help='Only CSV columns beginning with this prefix can be read; protects against target leakage')
    p.add_argument('--embedding-projections',type=int,default=8)
    p.add_argument('--self-test',action='store_true',help='Synthetic 13b Bath test; NOT scientific results')
    a = p.parse_args()
    if (a.outer_folds<2 or a.inner_folds<2 or a.ftir_dim<2 or a.iterations<1 or
            a.depth<1 or a.threads<1 or a.candidate_limit<5 or a.shortlist<1 or
            a.max_selected<1 or a.max_selected>3 or a.bootstrap<0 or
            a.ridge_alpha<=0 or a.min_inner_mse_gain<0 or a.embedding_projections<1 or
            not a.seeds or len(a.seeds)!=len(set(a.seeds))):
        p.error('Invalid folds / dimensions / seeds / candidate / model parameters')
    if not a.embedding_prefix.strip():
        p.error('--embedding-prefix must be nonempty to prevent accidental property-column ingestion')
    return a


def import_reference(root,path_hint=None):
    path=Path(path_hint).expanduser().resolve() if path_hint else root/'4_latent_13b_identity_property_gap_audit.py'
    if not path.is_file():
        raise FileNotFoundError(f'Missing 13b source script: {path}; place 13b alongside 14e')
    spec=importlib.util.spec_from_file_location('latent_13b_for_14e',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    for attr in ('cohort','read_spectra','locate_source','row_zscore','cv_splits',
                 'embed_fold','synth_source','file_hash','TARGETS'):
        if not hasattr(mod,attr):raise AttributeError(f'13b is missing {attr}')
    return mod,path


def fnum(x,n=6):
    if x is None:return None
    x=float(x)
    return round(x,n) if np.isfinite(x) else None


def clean_json(x):
    if isinstance(x,dict):return {str(k):clean_json(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean_json(z) for z in x]
    if isinstance(x,np.ndarray):return clean_json(x.tolist())
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,(np.floating,float)):return fnum(x)
    return x


def polymer_key(ref,item):
    return ref.group_id_string(item)


def group_pool(y,groups):
    ids,inv,cnt=np.unique(groups,return_inverse=True,return_counts=True)
    avg=np.bincount(inv,weights=y,minlength=len(ids))/cnt
    return ids,inv,cnt,avg


def pooled_predictions(pred,inv,cnt):
    if not np.isfinite(pred).all():raise AssertionError('Missing OOF prediction')
    return np.bincount(inv,weights=pred,minlength=len(cnt))/cnt


def metrics(y,yp):
    return {'R2':fnum(r2_score(y,yp)),
            'MSE':fnum(np.mean((y-yp)**2)),
            'MAE':fnum(np.mean(np.abs(y-yp)))}


def impute_scale(z,tr,te):
    """FIT all imputation, centering and scaling ONLY on train indices."""
    z=np.asarray(z,dtype=np.float64).reshape(-1)
    ztr=z[tr];ztrf=ztr[np.isfinite(ztr)]
    med=float(np.median(ztrf)) if ztrf.size else 0.
    a=np.where(np.isfinite(ztr),ztr,med)
    b=np.where(np.isfinite(z[te]),z[te],med)
    mu=float(np.mean(a));sd=float(np.std(a))
    if not np.isfinite(sd) or sd<1e-10:
        return np.zeros((len(tr),1),np.float32),np.zeros((len(te),1),np.float32)
    return np.clip((a-mu)/sd,-12,12).astype(np.float32).reshape(-1,1),\
           np.clip((b-mu)/sd,-12,12).astype(np.float32).reshape(-1,1)


def cat_model(a,seed):
    return CatBoostRegressor(iterations=a.iterations,depth=a.depth,
           learning_rate=a.learning_rate,l2_leaf_reg=a.l2,loss_function='RMSE',
           thread_count=a.threads,random_seed=int(seed),verbose=False,
           allow_writing_files=False)


def predict_cat(a,xt,xe,ytr,seed):
    m=cat_model(a,seed)
    m.fit(np.asarray(xt,dtype=np.float32),np.asarray(ytr,dtype=float))
    return np.asarray(m.predict(np.asarray(xe,dtype=np.float32)),dtype=float).ravel()


def chem_features(ref,raw,groups,enabled):
    """Repeat-unit RDKit descriptors; wildcard atoms need cautious interpretation."""
    if not enabled:return {},{'status':'disabled'}
    if 'SMILES' not in raw.columns:return {},{'status':'SMILES missing'}
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors, rdMolDescriptors
        RDLogger.DisableLog('rdApp.error')
    except ImportError:
        return {},{'status':'RDKit unavailable'}
    fmap={}
    tab={polymer_key(ref,r.Item):str(r.SMILES) for r in raw.itertuples(index=False)}
    fields={
        'TPSA':lambda m:rdMolDescriptors.CalcTPSA(m),
        'MolWt_repeat':lambda m:Descriptors.MolWt(m),
        'HBA':lambda m:rdMolDescriptors.CalcNumHBA(m),
        'HBD':lambda m:rdMolDescriptors.CalcNumHBD(m),
        'AromaticRings':lambda m:rdMolDescriptors.CalcNumAromaticRings(m),
        'RotBonds':lambda m:rdMolDescriptors.CalcNumRotatableBonds(m),
        'FractionCSP3':lambda m:rdMolDescriptors.CalcFractionCSP3(m),
        'Heteroatoms':lambda m:rdMolDescriptors.CalcNumHeteroatoms(m),
        'RingCount':lambda m:rdMolDescriptors.CalcNumRings(m),
        'HeavyAtoms':lambda m:float(m.GetNumHeavyAtoms()),
    }
    uniq={str(g) for g in groups}
    vals={k:{} for k in fields};valid=0
    for g in sorted(uniq):
        mol=Chem.MolFromSmiles(tab[g]) if g in tab and tab[g] not in ('nan','None','') else None
        if mol is None:continue
        valid+=1
        for name,func in fields.items():
            try:vals[name][g]=float(func(mol))
            except Exception:pass
    for key,v in vals.items():
        fmap['rd_'+key]=np.array([v.get(str(g),np.nan) for g in groups],dtype=float)
    return fmap,{'status':'ok','valid_polymer_smiles':valid,'total_polymers':len(uniq),
                 'caution':'SMILES with polymer attachment wildcards give repeat-unit proxies, not whole-chain physical measurements'}


def optional_embedding_features(ref,path,groups,prefix,nproj):
    if path is None:return {},{'status':'not_provided'}
    path=Path(path).expanduser().resolve()
    if not path.is_file():raise FileNotFoundError(f'Embedding CSV not found: {path}')
    tab=pd.read_csv(path)
    if 'Item' not in tab.columns:raise ValueError('--polymer-embeddings CSV must have Item column')
    cols=[c for c in tab.columns if str(c).startswith(prefix)]
    if not cols:raise ValueError(f'No numeric embedding columns matching prefix {prefix!r}')
    if any(not pd.api.types.is_numeric_dtype(tab[c]) for c in cols):
        raise ValueError('Embedding columns must be numeric; do not provide CO2/target columns')
    kk=[polymer_key(ref,z) for z in tab['Item']]
    if len(set(kk))!=len(kk):raise ValueError('Duplicate polymer Item in embeddings CSV')
    mat=tab[cols].to_numpy(dtype=float)
    if not np.isfinite(mat).all():raise ValueError('Embedding columns contain nonfinite values')
    ix={g:i for i,g in enumerate(kk)}
    vec=np.full((len(groups),len(cols)),np.nan)
    present=np.array([str(g) in ix for g in groups])
    for j,g in enumerate(groups):
        if str(g) in ix:vec[j]=mat[ix[str(g)]]
    # Fixed, label-blind projections avoid PCA fitted across held-out identities.
    rng=np.random.default_rng(20261405)
    w=rng.normal(size=(len(cols),nproj))/np.sqrt(len(cols))
    proj=vec@w
    return {f'emb_fixedRP{j+1}':proj[:,j] for j in range(nproj)},\
           {'status':'ok','file':str(path),'sha256':file_sha(path),
            'matched_polymers':int(len(set(kk).intersection({str(g) for g in groups}))),
            'source_dimensions':len(cols),'fixed_random_projections':nproj,
            'selected_prefix':prefix,
            'caution':'Use ONLY unsupervised / pretrained embeddings that were not trained on target permeability labels'}


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for z in iter(lambda:f.read(1024*1024),b''):h.update(z)
    return h.hexdigest()


def construct_candidates(X,grid,groups,ref,raw,a):
    """All candidate expressions fixed BEFORE inspecting any target labels.

    Band values are relative to each spectrum's own mean/SD, not assumed
    absolute absorbance. The signals may contain instrument/background effects.
    """
    S=ref.row_zscore(X)
    lib={};info={}
    def add(name,value,category,expression,inputs):
        v=np.asarray(value,dtype=np.float64).reshape(-1)
        if len(v)!=len(groups):raise ValueError(f'Bad candidate {name}')
        if name in lib:raise ValueError(f'Duplicate candidate {name}')
        lib[name]=v
        info[name]={'category':category,'expression':expression,'inputs':list(inputs)}
    band_mean={};band_sd={};valid_bands=[]
    for lo,hi in BANDS:
        mask=(grid>=lo)&(grid<hi)
        if mask.sum()<4:continue
        lab=f'{lo}_{hi}';dat=S[:,mask]
        band_mean[lab]=np.mean(dat,axis=1)
        band_sd[lab]=np.std(dat,axis=1)
        valid_bands.append(lab)
        add('mean_'+lab,band_mean[lab],'spectral_base',f'mean[FTIRz({lo}:{hi})]',[lab])
        add('spread_'+lab,band_sd[lab],'spectral_base',f'std[FTIRz({lo}:{hi})]',[lab])
    if len(valid_bands)<3:raise ValueError('Too few FTIR windows available')
    for lab in valid_bands:
        z=band_mean[lab]
        add('sq_'+lab,z*z,'spectral_nonlinear',f'mean({lab})^2',[lab])
        for gam in (.15,.5,2.):
            tag=str(gam).replace('.','p')
            add('rbf_'+tag+'_'+lab,np.exp(-gam*z*z),'parametric',
                f'exp(-{gam}*mean({lab})^2)',[lab])
        for alpha in (.5,2.):
            tag=str(alpha).replace('.','p')
            add('tanh_'+tag+'_'+lab,np.tanh(alpha*z),'parametric',
                f'tanh({alpha}*mean({lab}))',[lab])
    for i,u in enumerate(valid_bands):
        for v in valid_bands[i+1:]:
            x=band_mean[u];y=band_mean[v]
            add('product_'+u+'__'+v,x*y,'spectral_pair',f'mean({u}) * mean({v})',[u,v])
            add('absdiff_'+u+'__'+v,np.abs(x-y),'spectral_pair',f'|mean({u}) - mean({v})|',[u,v])
            add('contrast_'+u+'__'+v,(x-y)/(np.abs(x)+np.abs(y)+.25),
                'spectral_pair',f'(mean({u}) - mean({v})) / (|mean({u})|+|mean({v})|+0.25)',[u,v])
    rds,rd_status=chem_features(ref,raw,groups,not a.no_rdkit)
    for i in range(len(valid_bands)-1):
        u,v=valid_bands[i:i+2]
        x=band_mean[u];yy=band_mean[v]
        for eps in (.05,.25,1.):
            tag=str(eps).replace('.','p')
            add('adjcontrast_'+tag+'_'+u+'__'+v,
                (x-yy)/(np.abs(x)+np.abs(yy)+eps),'parametric',
                f'(mean({u})-mean({v}))/(|mean({u})|+|mean({v})|+{eps})',[u,v])
    for k,z in rds.items():
        add(k,z,'rdkit_base',k[3:],[k])
        add('log1p_'+k,np.log1p(np.maximum(z,0)),'rdkit_nonlinear',f'log1p(max({k[3:]},0))',[k])
    for k,z in rds.items():
        for lab in valid_bands:
            add('cross_'+k+'__'+lab,z*band_mean[lab],'cross_modal',
                f'{k[3:]} * mean({lab})',[k,lab])
    embeds,emb_status=optional_embedding_features(ref,a.polymer_embeddings,groups,
                                                   a.embedding_prefix,a.embedding_projections)
    for k,z in embeds.items():
        add(k,z,'polymer_embedding',k,[k])
        for lab in valid_bands:
            add('cross_'+k+'__'+lab,z*band_mean[lab],'cross_modal',
                f'{k} * mean({lab})',[k,lab])
    # Fixed random nonlinear maps of existing FTIR band summaries (NO new information).
    rng=np.random.default_rng(20261406)
    U=np.column_stack([band_mean[k] for k in valid_bands])
    for j in range(12):
        w=rng.normal(size=len(valid_bands))/np.sqrt(len(valid_bands))
        phase=float(rng.uniform(0,2*np.pi))
        z=np.sin(U@w+phase)
        add('rff_'+str(j+1),z,'random_nonlinear',
            f'sin(sum(w[{j+1},band]*mean(band)) + {phase:.4f})',valid_bands)
        info['rff_'+str(j+1)]['weights']={k:fnum(v) for k,v in zip(valid_bands,w)}
        info['rff_'+str(j+1)]['phase']=fnum(phase)
    # Round-robin by CATEGORY so reducing --candidate-limit doesn't silently
    # remove RDKit/cross-modal classes simply due to insertion order.
    bins=defaultdict(list)
    for k in lib:bins[info[k]['category']].append(k)
    category_order=['spectral_base','rdkit_base','polymer_embedding',
                    'spectral_nonlinear','parametric','rdkit_nonlinear','spectral_pair',
                    'cross_modal','random_nonlinear']
    ordered=[];positions={k:0 for k in category_order}
    while len(ordered)<min(a.candidate_limit,len(lib)):
        changed=False
        for cat in category_order:
            n=positions[cat]
            if n<len(bins[cat]):
                ordered.append(bins[cat][n]);positions[cat]+=1;changed=True
                if len(ordered)==a.candidate_limit:break
        if not changed:break
    lib={k:lib[k] for k in ordered};info={k:info[k] for k in ordered}
    return lib,info,rd_status,emb_status,{'wavenumber_bands':[list(z) for z in BANDS],
        'actual_bands':valid_bands,'feature_pool_count_by_category':dict(Counter(info[k]['category'] for k in ordered)),
        'pool_size_before_cap':sum(len(z) for z in bins.values()),'pool_size_after_cap':len(lib),
        'spectral_feature_normalization':'per-spectrum z-score; window means/spreads are not calibrated absorbance'}


def identity_noise(groups):
    """Fixed hash -> noise; same polymer gets exactly the same random number."""
    vals={}
    for g in np.unique(groups):
        seed=int.from_bytes(hashlib.sha256(('14e_ctrl_'+str(g)).encode()).digest()[:8],byteorder='little')
        vals[g]=float(np.random.default_rng(seed).normal())
    return np.array([vals[g] for g in groups],dtype=float)


def prepared_inner_folds(ref,X,y,groups,outer_tr,a,seed):
    """Nested split and PCA. Note each inner test polymer is OUTER-train only."""
    idx=np.asarray(outer_tr,dtype=int);lg=groups[idx]
    folds=list(ref.cv_splits(lg,seed,a.inner_folds,'polymer_group'))
    cache=[]
    for fold,(ti,vi) in enumerate(folds):
        t=idx[np.asarray(ti,dtype=int)];v=idx[np.asarray(vi,dtype=int)]
        assert np.intersect1d(groups[t],groups[v]).size==0
        fold_seed=int(seed+fold*1093)
        Zt,Zv,rank=ref.embed_fold(X[t],X[v],a.ftir_dim,fold_seed)
        if rank!=a.ftir_dim:raise ValueError('PCA dimension exceeds inner train sample count')
        _,itr,cn,_=group_pool(y[t],groups[t])
        weights=1.0/cn[itr]
        cache.append({'train':t,'val':v,'ztr':Zt,'zva':Zv,
                      'seed':fold_seed,'weights':weights})
    return cache


def subtrain_score(pred,index,y,groups):
    if not np.isfinite(pred[index]).all():raise AssertionError('Incomplete inner predictions')
    u,inv,cnt,yt=group_pool(y[index],groups[index]);pv=pooled_predictions(pred[index],inv,cnt)
    return float(np.mean((yt-pv)**2))


def ridge_screen(lib,folds,outer_tr,y,groups,alpha):
    """Cheap supervised screen, but ONLY over inner CV on outer-training IDs."""
    bas=np.full(len(y),np.nan)
    for f in folds:
        t=f['train'];v=f['val']
        m=Ridge(alpha=alpha)
        m.fit(f['ztr'],y[t],sample_weight=f['weights'])
        bas[v]=m.predict(f['zva'])
    base_mse=subtrain_score(bas,outer_tr,y,groups)
    results=[]
    for name,z in lib.items():
        pred=np.full(len(y),np.nan)
        usable=False
        for f in folds:
            t=f['train'];v=f['val']
            tr,va=impute_scale(z,t,v)
            usable|=float(np.std(tr))>1e-10
            m=Ridge(alpha=alpha)
            m.fit(np.column_stack([f['ztr'],tr]),y[t],sample_weight=f['weights'])
            pred[v]=m.predict(np.column_stack([f['zva'],va]))
        if not usable:continue
        mse=subtrain_score(pred,outer_tr,y,groups)
        results.append((name,base_mse-mse))
    results.sort(key=lambda x:(-x[1],x[0]))
    return results,base_mse


def cat_inner_score(chosen,folds,lib,outer_tr,y,groups,a,model_cache):
    key=tuple(chosen)
    if key in model_cache:return model_cache[key]
    pred=np.full(len(y),np.nan)
    for f in folds:
        t=f['train'];v=f['val'];A=f['ztr'];B=f['zva']
        for name in chosen:
            tr,va=impute_scale(lib[name],t,v)
            A=np.column_stack([A,tr]);B=np.column_stack([B,va])
        pred[v]=predict_cat(a,A,B,y[t],f['seed'])
    mse=subtrain_score(pred,outer_tr,y,groups)
    model_cache[key]=mse
    return mse


def choose_features(ref,X,y,groups,outer_tr,lib,a,inner_seed):
    fds=prepared_inner_folds(ref,X,y,groups,outer_tr,a,inner_seed)
    screen,screen_baseline=ridge_screen(lib,fds,outer_tr,y,groups,a.ridge_alpha)
    candidates=[k for k,_ in screen[:a.shortlist]]
    cache={}
    base_mse=cat_inner_score([],fds,lib,outer_tr,y,groups,a,cache)
    selected=[];step_trace=[];current_mse=base_mse
    for step in range(min(a.max_selected,len(candidates))):
        evaluations=[]
        for name in candidates:
            if name in selected:continue
            test=selected+[name]
            ms=cat_inner_score(test,fds,lib,outer_tr,y,groups,a,cache)
            evaluations.append((name,ms))
        if not evaluations:break
        evaluations.sort(key=lambda pair:(pair[1],pair[0]))
        best,new_mse=evaluations[0];gain=current_mse-new_mse
        accepted=bool(gain>a.min_inner_mse_gain)
        step_trace.append({'step':step+1,'candidate':best,
             'mse_before':fnum(current_mse),'mse_after':fnum(new_mse),
             'inner_mse_gain':fnum(gain),'accepted':accepted,
             'top_candidates':[{'name':k,'inner_MSE':fnum(v)} for k,v in evaluations[:5]]})
        if not accepted:break
        selected.append(best);current_mse=new_mse
    return selected,{'ridge_screen_baseline_MSE':fnum(screen_baseline),
        'ridge_shortlist':[{'name':k,'delta_MSE_vs_ridge_base':fnum(g)} for k,g in screen[:a.shortlist]],
        'catboost_inner_baseline_MSE':fnum(base_mse),
        'catboost_inner_selected_MSE':fnum(current_mse),
        'catboost_inner_delta_MSE':fnum(base_mse-current_mse),
        'greedy_steps':step_trace,'n_models_inner':len(cache)*a.inner_folds,
        'n_candidates_screened':len(screen)}


def bootstrap_paired(y,base,aug,n,seed):
    if n<=0:return None
    rng=np.random.default_rng(seed);m=len(y)
    d_mse=[];d_r2=[]
    for _ in range(n):
        idx=rng.integers(0,m,m)
        ya=y[idx];pb=base[idx];pa=aug[idx]
        d_mse.append(float(np.mean((ya-pb)**2-(ya-pa)**2)))
        den=float(np.sum((ya-ya.mean())**2))
        if den>1e-9:
            d_r2.append(float((np.sum((ya-pb)**2)-np.sum((ya-pa)**2))/den))
    return {'n':n,'delta_MSE_ci95':[fnum(z) for z in np.quantile(d_mse,[.025,.975])],
            'delta_R2_ci95':[fnum(z) for z in np.quantile(d_r2,[.025,.975])] if d_r2 else None,
            'fraction_delta_MSE_positive':fnum(np.mean(np.asarray(d_mse)>0)),
            'method':'paired polymer bootstrap on mean OOF predictions over CV seeds; no refitting'}


def plot_results(report,raw_preds,ypoly,path):
    """Four near-square, deliberately balanced panels; no excessively wide plots."""
    plt.rcParams.update({'font.size':9.2,'axes.titlesize':11,'axes.labelsize':9.5,
          'xtick.labelsize':8.8,'ytick.labelsize':8.8,'axes.linewidth':.85,
          'savefig.facecolor':'white','font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(2,2,figsize=(11.5,10.4),layout='constrained')
    axa,axb,axc,axd=axes.flat
    for ax in axes.flat:
        ax.set_facecolor('white');ax.grid(alpha=.10,lw=.65)
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.set_box_aspect(.90)
    summary=report['summary'];seed_rows=report['per_seed']
    seeds=np.array([r['seed'] for r in seed_rows]);xx=np.arange(len(seeds))
    for key,col,lbl,sty in [('baseline',COLORS['base'],'FTIR-only','o-'),
                            ('selected',COLORS['selected'],'Virtual descriptors','s-'),
                            ('noise',COLORS['noise'],'Random identity control','^--')]:
        vals=[r['metrics'][key]['polymer']['R2'] for r in seed_rows]
        axa.plot(xx,vals,sty,color=col,label=lbl,ms=6,lw=1.75,alpha=.92)
    axa.axhline(0,lw=1,color='#88919a',ls=':')
    axa.set_xticks(xx,[str(i) for i in seeds]);axa.set_xlabel('Outer GroupKFold seed')
    axa.set_ylabel('OOF polymer-uniform R²')
    axa.set_title('A  |  Nested unseen-polymer performance',loc='left')
    axa.legend(frameon=False,fontsize=8.2,loc='best')
    axa.text(.02,.03,f"Paired mean ΔR² = {summary['delta_R2_mean_seeds']:+.3f}",
             transform=axa.transAxes,fontsize=9,fontweight='bold')
    folds=report['outer_folds'];fx=np.arange(len(folds))
    deltas=np.array([z['fold_delta_MSE_polymer'] for z in folds],dtype=float)
    axb.axhline(0,color='#85909b',ls='--',lw=1)
    axb.scatter(fx,deltas,c=[COLORS['selected'] if d>=0 else COLORS['negative'] for d in deltas],
                s=35,edgecolor='white',lw=.4,zorder=3)
    axb.set_xlabel('Outer held-out fold (across seeds)')
    axb.set_ylabel('ΔMSE per polymer  (positive = better)')
    axb.set_title('B  |  Held-out fold-level improvements',loc='left')
    axb.text(.02,.97,f'{int(np.sum(deltas>0))}/{len(deltas)} outer folds improved',
             va='top',transform=axb.transAxes,fontsize=9)
    axb.set_xlim(-.8,max(len(fx)-.2,2))
    selected=Counter([v for f in folds for v in f['selected_formulas']])
    if selected:
        popular=selected.most_common(7);names=[v[0] for v in popular]
        counts=[v[1] for v in popular]
        lab=[str(report['candidate_formulas'][k]['expression']).replace('FTIRz','z').replace('mean','m')[:29] for k in names]
        ypos=np.arange(len(names))
        axc.barh(ypos,counts,color=COLORS['selected'],alpha=.83,height=.65)
        axc.set_yticks(ypos,lab);axc.invert_yaxis()
        if len(names)==1:axc.set_ylim(.75,-.75)
        axc.set_xlim(0,len(folds)*1.08)
        axc.set_xlabel('Selection count across outer folds')
        for j,c in enumerate(counts):axc.text(c+.1,j,str(c),va='center',fontsize=8)
    else:
        axc.text(.5,.55,'No candidate passed\ninner-CV threshold',
                 transform=axc.transAxes,ha='center',va='center',fontsize=11)
        axc.set_yticks([])
    axc.set_title('C  |  Formula-selection stability',loc='left')
    b=raw_preds['baseline'].mean(axis=0)
    s=raw_preds['selected'].mean(axis=0)
    v=np.r_[ypoly,b,s];lim1=float(np.min(v)-.20);lim2=float(np.max(v)+.20)
    axd.plot([lim1,lim2],[lim1,lim2],ls='--',color='#687884',lw=1)
    axd.scatter(ypoly,b,s=18,c=COLORS['base'],alpha=.49,label='FTIR-only',edgecolors='none')
    axd.scatter(ypoly,s,s=18,c=COLORS['selected'],alpha=.58,label='Virtual descriptors',edgecolors='none')
    axd.set_xlim(lim1,lim2);axd.set_ylim(lim1,lim2)
    axd.set_aspect('equal',adjustable='box')
    axd.set_xlabel('Observed polymer log₁₀ permeability')
    axd.set_ylabel('Predicted polymer log₁₀ permeability')
    axd.set_title('D  |  Out-of-fold polymer predictions',loc='left')
    axd.legend(frameon=False,fontsize=8,loc='upper left')
    fig.suptitle(f"4_latent_14e | Nested GroupKFold virtual descriptors | {report['target']} | "
                 f"{report['cohort']['n_polymers']} polymers / {report['cohort']['n_spectra']} spectra",
                 fontsize=13,fontweight='semibold')
    fig.savefig(path,dpi=190,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    a=parse_args();root=Path(__file__).resolve().parent
    ref,refpath=import_reference(root,a.reference_script)
    temp=None
    if a.self_test:
        temp=tempfile.TemporaryDirectory(prefix='latent_14e_test_')
        a.input_dir=str(ref.synth_source(Path(temp.name)))
        if not a.out_dir:a.out_dir=str(Path(temp.name)/'4_latent_14e_outputs')
        a.seeds=[40];a.outer_folds=3;a.inner_folds=2
        a.ftir_dim=10;a.iterations=35;a.candidate_limit=48
        a.shortlist=3;a.max_selected=1;a.bootstrap=80
        a.polymer_embeddings=None
        print('[14e] SYNTHETIC self-test; DO NOT report these metrics as scientific results')
    os.environ.setdefault('OMP_NUM_THREADS',str(a.threads))
    os.environ.setdefault('MKL_NUM_THREADS',str(a.threads))
    base=ref.locate_source(root,a.input_dir)
    out=Path(a.out_dir).expanduser().resolve() if a.out_dir else root/'4_latent_14e_outputs'
    out.mkdir(parents=True,exist_ok=True)
    meta,link,raw=ref.cohort(base,a.target)
    X,grid=ref.read_spectra(base,link,meta)
    if a.preprocess=='spectrum_zscore':X=ref.row_zscore(X)
    y=np.log10(meta[ref.TARGETS[a.target]].to_numpy(dtype=float))
    groups=np.array([polymer_key(ref,k) for k in meta.Item.to_numpy()])
    uu,inv,cnt,ypoly=group_pool(y,groups)
    assert len(uu)>=a.outer_folds*a.inner_folds
    if np.max(np.abs(y-ypoly[inv]))>1e-9:
        raise AssertionError('Each polymer must have exactly one property target')
    lib,info,rdstatus,embstatus,flib=construct_candidates(X,grid,groups,ref,raw,a)
    # Constant and random controls are intentionally OUTSIDE the optimization pool.
    control_noise=identity_noise(groups)
    control_const=np.ones(len(groups),dtype=float)
    print(f'[14e] {len(y)} spectra, {len(uu)} polymers, {len(lib)} candidates; '
          f'{len(a.seeds)} seed(s) x {a.outer_folds} outer folds x {a.inner_folds} inner folds')
    print(f'[14e] RDKit: {rdstatus}; embeddings: {embstatus.get("status")}')
    print('[14e] Primary baseline: fold-local FTIR PCA + CatBoost(400 default); optimize polymer MSE only in inner CV')
    total=len(y);per_seed=[];outer_records=[];poly_preds=defaultdict(list)
    for seed in tqdm(a.seeds,desc='14e outer seeds',unit='seed'):
        preds={k:np.full(total,np.nan) for k in ('baseline','selected','noise','constant')}
        covered=np.zeros(total,dtype=int)
        outer=list(ref.cv_splits(groups,seed,a.outer_folds,'polymer_group'))
        for k,(train,test) in enumerate(tqdm(outer,desc=f'Outer CV seed {seed}',unit='fold',leave=False)):
            train=np.asarray(train,dtype=int);test=np.asarray(test,dtype=int)
            if np.intersect1d(groups[train],groups[test]).size:
                raise AssertionError('Polymer group leakage across outer fold')
            covered[test]+=1
            inner_seed=int(seed*101+17*k+71)
            chosen,selection=choose_features(ref,X,y,groups,train,lib,a,inner_seed)
            fitseed=int(seed+1001*k)
            Ztr,Zte,rank=ref.embed_fold(X[train],X[test],a.ftir_dim,fitseed)
            if rank!=a.ftir_dim:raise ValueError('PCA cannot reach required dimension')
            preds['baseline'][test]=predict_cat(a,Ztr,Zte,y[train],fitseed)
            if chosen:
                Atr=Ztr;Ate=Zte
                for name in chosen:
                    tr,te=impute_scale(lib[name],train,test)
                    Atr=np.column_stack([Atr,tr]);Ate=np.column_stack([Ate,te])
                preds['selected'][test]=predict_cat(a,Atr,Ate,y[train],fitseed)
            else:
                preds['selected'][test]=preds['baseline'][test]
            for c_name,c_z in (('noise',control_noise),('constant',control_const)):
                tr,te=impute_scale(c_z,train,test)
                preds[c_name][test]=predict_cat(a,np.column_stack([Ztr,tr]),
                                                 np.column_stack([Zte,te]),y[train],fitseed)
            ids,linv,lc,yy=group_pool(y[test],groups[test])
            b=pooled_predictions(preds['baseline'][test],linv,lc)
            s=pooled_predictions(preds['selected'][test],linv,lc)
            rec={'seed':int(seed),'fold':int(k),'n_train_polymers':int(len(np.unique(groups[train]))),
                 'n_test_polymers':int(len(ids)),'n_test_spectra':int(len(test)),
                 'selected_formulas':chosen,'inner_CV':selection,
                 'fold_baseline_R2_polymer':fnum(r2_score(yy,b)) if np.var(yy)>1e-12 else None,
                 'fold_selected_R2_polymer':fnum(r2_score(yy,s)) if np.var(yy)>1e-12 else None,
                 'fold_delta_MSE_polymer':fnum(np.mean((yy-b)**2-(yy-s)**2))}
            outer_records.append(rec)
            print(f'[14e] seed={seed} fold={k+1}: '
                  f'inner ΔMSE={selection["catboost_inner_delta_MSE"]:+.4f} '
                  f'formulas={chosen or "<none>"} '
                  f'outer ΔMSE={rec["fold_delta_MSE_polymer"]:+.4f}')
        if not np.all(covered==1):raise AssertionError('Each spectrum should be exactly one outer holdout')
        scores={}
        for typ,pred in preds.items():
            p=pooled_predictions(pred,inv,cnt)
            scores[typ]={'polymer':metrics(ypoly,p),'spectrum':metrics(y,pred)}
            poly_preds[typ].append(p)
        per_seed.append({'seed':int(seed),'metrics':scores,
                         'delta_R2_polymer':fnum(scores['selected']['polymer']['R2']-scores['baseline']['polymer']['R2']),
                         'delta_MSE_polymer':fnum(scores['baseline']['polymer']['MSE']-scores['selected']['polymer']['MSE'])})
        print(f'[14e] seed={seed} polymer-R2: base={scores["baseline"]["polymer"]["R2"]:+.4f}; '
              f'selected={scores["selected"]["polymer"]["R2"]:+.4f}; '
              f'noise={scores["noise"]["polymer"]["R2"]:+.4f}')
    preds_arr={k:np.stack(v) for k,v in poly_preds.items()}
    avg={k:preds_arr[k].mean(axis=0) for k in preds_arr}
    boot=bootstrap_paired(ypoly,avg['baseline'],avg['selected'],a.bootstrap,a.bootstrap_seed)
    selection_counts=Counter(z for r in outer_records for z in r['selected_formulas'])
    common={k:info[k] for k in selection_counts}
    raw_mse_gain=(ypoly-avg['baseline'])**2-(ypoly-avg['selected'])**2
    improved=int(np.sum(raw_mse_gain>0))
    # POST-HOC ONLY: values of selected formulas for chemical interpretation.
    # They were not used outside inner CV in model selection; no inference is
    # drawn from the same-cohort correlations below.
    from scipy.stats import spearmanr
    descriptor_values={};posthoc_correlations={}
    for name,_ in selection_counts.most_common(12):
        z=np.asarray(lib[name],dtype=float)
        valid=np.isfinite(z)
        zv=np.bincount(inv[valid],weights=z[valid],minlength=len(uu))
        nz=np.bincount(inv[valid],minlength=len(uu))
        zpoly=np.divide(zv,nz,out=np.full(len(uu),np.nan),where=nz>0)
        descriptor_values[name]=[fnum(v) for v in zpoly]
        keep=np.isfinite(zpoly)
        rho=float(spearmanr(zpoly[keep],ypoly[keep]).statistic) if keep.sum()>5 and np.std(zpoly[keep])>1e-12 else np.nan
        posthoc_correlations[name]={'n_polymers_with_feature':int(keep.sum()),
            'spearman_rho_with_log10_P_exploratory':fnum(rho)}
    report={
      'experiment':NAME,'target':a.target,'target_transform':'log10(positive permeability)',
      'question':'Can nested-CV-selected virtual descriptors improve CO2 on truly unseen polymer identities?',
      'cohort':{'n_spectra':len(y),'n_polymers':len(uu),'replicates_min_median_max':
                 [int(np.min(cnt)),fnum(np.median(cnt)),int(np.max(cnt))],
                 'spectrum_grid_cm_inverse':[fnum(grid.min()),fnum(grid.max())]},
      'parameters':{'outer_seeds':a.seeds,'outer_folds':a.outer_folds,'inner_folds':a.inner_folds,
         'ftir_dim':a.ftir_dim,'preprocess':a.preprocess,'iterations':a.iterations,
         'depth':a.depth,'learning_rate':a.learning_rate,'l2_leaf_reg':a.l2,'threads':a.threads,
         'candidate_limit':a.candidate_limit,'shortlist':a.shortlist,'max_selected':a.max_selected,
         'min_inner_mse_gain':a.min_inner_mse_gain,'ridge_alpha':a.ridge_alpha,
         'bootstrap':a.bootstrap,'self_test':a.self_test,'all_CV_splits_disjoint_by_polymer':True,
         'inner_selection_does_not_access_outer_test_labels':True,'PCA_scaler_fit_train_fold_only':True,
         'control_noise_same_within_identity':True},
      'provenance':{'source_base':str(base),'13b_reference':str(refpath),
        '13b_SHA256':file_sha(refpath),
        'Dataset_csv_SHA256':file_sha(base/'data/bath1709/Dataset.csv'),
        'graphs_csv_SHA256':file_sha(base/'data/bath1709/graphs.csv')},
      'candidate_library':flib,'rdkit_status':rdstatus,'polymer_embedding_status':embstatus,
      'summary':{
        'mean_seed_polymer_R2':{k:fnum(np.mean([r['metrics'][k]['polymer']['R2'] for r in per_seed])) for k in preds_arr},
        'delta_R2_mean_seeds':fnum(np.mean([r['delta_R2_polymer'] for r in per_seed])),
        'delta_MSE_mean_seeds':fnum(np.mean([r['delta_MSE_polymer'] for r in per_seed])),
        'metrics_of_seed_averaged_polymer_predictions':{k:metrics(ypoly,avg[k]) for k in preds_arr},
        'polymer_count_improved_from_seed_averaged_predictions':improved,
        'polymer_count_worsened_from_seed_averaged_predictions':int(np.sum(raw_mse_gain<0)),
        'outer_fold_count':len(outer_records),
        'outer_folds_with_positive_delta_MSE':sum(r['fold_delta_MSE_polymer']>0 for r in outer_records),
        'fraction_outer_folds_any_formula_selected':fnum(np.mean([bool(r['selected_formulas']) for r in outer_records])),
        'selected_formula_counts':dict(selection_counts),
        'bootstrap':boot},
      'per_seed':per_seed,'outer_folds':outer_records,'candidate_formulas':common,
      'posthoc_selected_descriptor_correlations':posthoc_correlations,
      'posthoc_selected_descriptor_polymer_mean_values':descriptor_values,
      'polymer_plot_data':{'Item':[str(z) for z in uu],
         'true_log10_permeability':[fnum(v) for v in ypoly],
         'baseline_pred_seed_mean':[fnum(v) for v in avg['baseline']],
         'selected_pred_seed_mean':[fnum(v) for v in avg['selected']],
         'delta_MSE':[fnum(v) for v in raw_mse_gain]},
      'caveats':[
        'This is exploratory descriptor discovery, not evidence of a physical causal mechanism.',
        'Correlations of selected descriptors and CO2 are POST-HOC and search-biased; independent confirmation is required.',
        'Only OUTER GroupKFold may be used to state generalization; INNER CV selects formulas using outer-train groups.',
        'Repeated seeds resample one fixed cohort, not independent external datasets; confidence intervals are exploratory.',
        'Nested evaluation cannot undo earlier exploratory inspection or feature/window hypotheses developed on this same cohort.',
        'Constant and one hashed polymer-noise feature are fixed sanity controls, not null libraries matched to the size of the feature search.',
        'Band values come from per-spectrum standardized FTIR; never assume absolute peak absorbance or assign functional groups without checking spectra/provenance.',
        'The spectral features may encode instrument, background, moisture or sample preparation effects; no causal attribution is possible here.',
        'RDKit repeat-unit descriptors can be inaccurate surrogates for polymer-chain properties; SMILES wildcard atoms are retained.',
        'If embeddings are supplied, they must not have received supervised CO2 training on the held-out groups.',
        'The model and feature pool add no genuinely independent new polymer-property measurements; an improvement reflects representation/inductive bias.',
        'A constant has zero variance and cannot supply new information; a gain from an arbitrary noise column is a training/selection artifact.',
        'For mechanism claims require independently acquired polymer labels, family-holdout and chemical/physical verification.'
      ]}
    png=out/f'{NAME}.png';js=out/f'{NAME}.json'
    txt=json.dumps(clean_json(report),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    nb=len(txt.encode('utf-8'))
    if nb>LIMIT_BYTES:raise RuntimeError(f'JSON exceeds 10 MB ({nb/1e6:.2f} MB)')
    plot_results(report,preds_arr,ypoly,png)
    js.write_text(txt,encoding='utf-8')
    print('[14e] --- FINAL NESTED GROUP RESULTS ---')
    for name,v in report['summary']['mean_seed_polymer_R2'].items():
        print(f'[14e] polymer R2 | {name:10s}: {v:+.4f}')
    print(f'[14e] mean ΔR2={report["summary"]["delta_R2_mean_seeds"]:+.4f}; '
          f'mean ΔMSE={report["summary"]["delta_MSE_mean_seeds"]:+.4f}; '
          f'{improved}/{len(uu)} polymers improved')
    print(f'[14e] PNG: {png}')
    print(f'[14e] JSON: {js} ({nb/1e6:.3f} MB)')
    if a.self_test:
        assert png.is_file() and js.is_file()
        assert len(outer_records)==a.outer_folds*len(a.seeds)
        assert len(ypoly)==40 and len(lib)>0
        assert np.isfinite(avg['baseline']).all() and np.isfinite(avg['selected']).all()
        assert all(z['n_train_polymers']+z['n_test_polymers']==len(uu) for z in outer_records)
        print('[14e] SELF-TEST PASSED (synthetic cohort; not research results)')


if __name__=='__main__':
    main()
