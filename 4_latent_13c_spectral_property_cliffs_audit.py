#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 4_latent_13c | Spectral–property cliffs and local transferability.

Questions:
  (1) How often are spectrally similar DISTINCT polymers >10x apart in permeability?
  (2) Can RDKit chemistry and experimental FTIR recover each other's neighbor cliffs?
  (3) Where (wavenumber) do property-cliff and noncliff close spectral pairs differ?

Run inside polybench2026:
  python 4_latent_13c_spectral_property_cliffs_audit.py --target CO2 --threads 4
  python 4_latent_13c_spectral_property_cliffs_audit.py --self-test

Reads the same Bath data as 13a/13b. NO Transformer checkpoints, NO mapping CSV.
Outputs exactly 1 PNG (9 useful panels) and 1 JSON (<10MB) in
  4_latent_13c_outputs/

Controls / design:
- 5 seeded, strictly group-held-out 5-fold evaluations on 129 distinct polymers;
  nearest candidates and weighted-kNN targets come ONLY from outer training groups.
- FTIR PCA (24D) and scaling are fitted within each outer training fold.
- All spectra of a held-out polymer are pooled for its FTIR representation;
  multiple FTIR spectra per test polymer are therefore assumed available.
- Matched-cohort RDKit/FTIR comparisons omit groups missing valid structural data.
- Pairwise landscape and wavenumber comparisons are LABEL-AWARE posthoc audits,
  not a deployable gate or causal peak assignment; pairwise points are dependent.
- The original raw spectra all-cohort z-score centroid is used for descriptive
  spectral contrasts only; never for cross-validation feature fitting.
- Bootstrap resamples polymer groups in ONE seed (other seeds reuse same groups).

Libraries: numpy, pandas, scipy, scikit-learn, matplotlib, tqdm, rdkit.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import os
import tempfile
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

NAME='4_latent_13c_spectral_property_cliffs_audit'
TARGETS={'CO2':'CO2','H2':'H2','He':'He (Barrer)','N2':'N2','O2':'O2','CH4':'CH4'}
LIMIT_BYTES=10_000_000
PALETTE={'FTIR':'#278879','RDKit':'#8d80ae','Random':'#989ba0','Cliff':'#c36c52',
         'Near':'#487eac','C1':'#6585a1','C2':'#bd8a52'}


def parse_args():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir',type=str,default=None,
                   help='Root containing data/bath1709 and sources/ftir_prior/data')
    p.add_argument('--out-dir',type=str,default=None)
    p.add_argument('--target',choices=sorted(TARGETS),default='CO2')
    p.add_argument('--seeds',type=int,nargs='+',default=[40,42,123,2025,2026])
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--ftir-dim',type=int,default=24)
    p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw')
    p.add_argument('--cliff-threshold',type=float,default=1.0,help='In log10: 1=10x')
    p.add_argument('--near-quantile',type=float,default=.2,help='Global descriptive near-quantile')
    p.add_argument('--noncliff-max-gap',type=float,default=.3,
                   help='Upper bound of small-gap matched controls (log10)')
    p.add_argument('--k-values',type=int,nargs='+',default=[1,3,5])
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--permutations',type=int,default=500)
    p.add_argument('--plot-pairs',type=int,default=1400)
    p.add_argument('--no-rdkit',action='store_true')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if not a.seeds or len(a.seeds)!=len(set(a.seeds)):p.error('Unique seeds required')
    if a.folds<2 or a.ftir_dim<1 or a.threads<1:p.error('folds>=2, ftir-dim>=1, threads>=1 required')
    if a.cliff_threshold<=0 or a.noncliff_max_gap<0 or a.noncliff_max_gap>=a.cliff_threshold:
        p.error('Require 0<=noncliff-max-gap<cliff-threshold')
    if not 0<a.near_quantile<=.5:p.error('near-quantile must be in (0,0.5]')
    if not a.k_values or min(a.k_values)<1 or len(a.k_values)!=len(set(a.k_values)):
        p.error('k-values must be unique positive integers')
    if a.bootstrap<0 or a.permutations<0 or a.plot_pairs<100:
        p.error('bootstrap/permutations>=0 and plot-pairs>=100')
    return a


def mean_sd(x):
    z=np.asarray([t for t in x if t is not None and np.isfinite(t)],dtype=float)
    return {'mean':fnum(np.mean(z)) if len(z) else None,
            'sd_across_seeds':fnum(np.std(z,ddof=1)) if len(z)>1 else 0.,
            'values_by_seed':[fnum(t) for t in z]}


def safe_rho(x,y):
    if len(x)<3 or np.unique(x).size<2 or np.unique(y).size<2:return None
    return fnum(spearmanr(x,y).statistic)


def safe_r2(y,p):
    if len(y)<3 or np.std(y)==0:return None
    return fnum(1-np.sum((np.asarray(y)-p)**2)/max(np.sum((np.asarray(y)-np.mean(y))**2),1e-12))


def report_serialize(obj):
    if isinstance(obj,dict):return {str(k):report_serialize(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [report_serialize(x) for x in obj]
    if isinstance(obj,np.ndarray):return report_serialize(obj.tolist())
    if isinstance(obj,(np.integer,)):return int(obj)
    if isinstance(obj,(np.floating,float)):return fnum(obj)
    return obj

def group_id_string(g):
    # DataFrame.iterrows() can coerce an integer Item to 101.0 when rows hold floats.
    if isinstance(g, (float, np.floating)) and np.isfinite(g) and float(g).is_integer():
        return str(int(g))
    return str(g)


def fnum(x, nd=6):
    v = float(x)
    return round(v, nd) if np.isfinite(v) else None


def file_hash(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def locate_source(root, given):
    choices = ([Path(given).expanduser().resolve()] if given else
               [root/'2_spec_stage1_reproduction', root/'2_spec_stage0_preparation', root])
    for base in choices:
        if ((base/'data/bath1709/Dataset.csv').is_file()
                and (base/'data/bath1709/graphs.csv').is_file()
                and (base/'sources/ftir_prior/data').is_dir()):
            return base
    raise FileNotFoundError('Bath FTIR data not found; use --input-dir with a root that contains '
        'data/bath1709/{Dataset.csv,graphs.csv} and sources/ftir_prior/data')


def cohort(base, target):
    tab = pd.read_csv(base/'data/bath1709/Dataset.csv')
    link = pd.read_csv(base/'data/bath1709/graphs.csv', header=None, names=['sid','Item'])
    if 'Item' not in tab.columns or TARGETS[target] not in tab.columns:
        raise ValueError('Dataset.csv requires Item and target columns')
    if link.sid.isna().any() or link.Item.isna().any() or link.sid.duplicated().any():
        raise ValueError('Invalid spectrum ID / Item in graphs.csv')
    meta = link.merge(tab, on='Item', how='inner', validate='many_to_one')
    tc = TARGETS[target]
    meta[tc] = pd.to_numeric(meta[tc], errors='coerce')
    meta = meta.loc[np.isfinite(meta[tc]) & (meta[tc] > 0)].copy()
    meta = meta.sort_values('sid').reset_index(drop=True)
    if meta.Item.nunique() < 10:
        raise ValueError('Too few polymer groups')
    if meta.groupby('Item')[tc].nunique().max() != 1:
        raise AssertionError('Multiple target values per polymer; experiment assumptions violated')
    return meta, link, tab


def read_spectra(base, link, meta):
    folder = base/'sources/ftir_prior/data'
    data = {}
    xmin,xmax,nmax = np.inf,-np.inf,0
    for sid in tqdm(link.sid.astype(int).unique(), desc='Load Bath FTIR', unit='file', leave=False):
        path=folder/f'{int(sid)}.csv'
        if not path.is_file():
            raise FileNotFoundError(path)
        a=np.loadtxt(path,delimiter=',')
        if a.ndim != 2 or a.shape[1]<2 or len(a)<3:
            raise ValueError(f'Bad spectral file: {path}')
        a=a[np.argsort(a[:,0])][:,:2]
        if not np.isfinite(a).all() or (np.diff(a[:,0])<=0).any():
            raise ValueError(f'Invalid FTIR wavenumber grid: {path}')
        data[int(sid)]=a
        xmin=min(xmin,float(a[0,0]));xmax=max(xmax,float(a[-1,0]));nmax=max(nmax,len(a))
    grid=np.linspace(xmin,xmax,nmax)
    X=np.stack([interp1d(data[int(sid)][:,0],data[int(sid)][:,1],kind='nearest',
               bounds_error=False,fill_value='extrapolate')(grid)
               for sid in tqdm(meta.sid.astype(int),desc='Interpolate cohort',unit='row',leave=False)])
    X=np.asarray(X,dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError('Nonfinite FTIR after interpolation')
    return X,grid


def row_zscore(X):
    mu=X.mean(axis=1,keepdims=True)
    return (X-mu)/np.maximum(X.std(axis=1,keepdims=True),1e-8)


def cv_splits(groups, seed, folds, protocol):
    if protocol=='random':
        yield from KFold(n_splits=folds,shuffle=True,random_state=seed).split(groups)
    else:
        if 'shuffle' in inspect.signature(GroupKFold).parameters:
            yield from GroupKFold(n_splits=folds,shuffle=True,random_state=seed).split(groups,groups=groups)
        else:
            rng=np.random.default_rng(seed)
            vals,inv,sizes=np.unique(groups,return_inverse=True,return_counts=True)
            order=rng.permutation(len(vals))
            order=order[np.argsort(-sizes[order],kind='stable')]
            assigned=np.empty(len(vals),dtype=int)
            loads=np.zeros(folds,dtype=int)
            for g in order:
                k=int(np.argmin(loads));assigned[g]=k;loads[k]+=sizes[g]
            for k in range(folds):
                te=np.flatnonzero(assigned[inv]==k)
                tr=np.flatnonzero(assigned[inv]!=k)
                yield tr,te


def embed_fold(Xtr,Xte,dim,seed):
    k=min(dim,len(Xtr)-1,Xtr.shape[1])
    pca=PCA(n_components=k,svd_solver='randomized',random_state=seed)
    A=pca.fit_transform(Xtr);B=pca.transform(Xte)
    scaler=StandardScaler().fit(A)
    return scaler.transform(A).astype(np.float32),scaler.transform(B).astype(np.float32),k


def gen_rdkit_fps(tab, groups, enabled=True):
    out={'enabled':bool(enabled),'n_valid':0,'n_invalid':0,'invalid_groups':[],
         'type':'Morgan radius 2, 2048 bits (wildcard attachment sites may be present)'}
    if not enabled:
        out['status']='disabled'
        return {},out
    if 'SMILES' not in tab.columns:
        out['status']='SMILES column missing'
        return {},out
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError:
        out['status']='RDKit not installed'
        return {},out
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    indexed=tab.drop_duplicates('Item').set_index('Item')
    fps={}
    for g in groups:
        smi=indexed.loc[g,'SMILES'] if g in indexed.index else None
        if pd.isna(smi) or not str(smi).strip():
            out['invalid_groups'].append(str(g));continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mol=Chem.MolFromSmiles(str(smi))
        if mol is None:
            out['invalid_groups'].append(str(g));continue
        fps[g]=gen.GetFingerprint(mol)
    out['n_valid']=len(fps);out['n_invalid']=len(out['invalid_groups'])
    out['status']='ok' if fps else 'no valid structures'
    return fps,out



def binned_metric(distance, gap, bins=10, cliff_threshold=1.):
    distance=np.asarray(distance,float);gap=np.asarray(gap,float)
    edges=np.quantile(distance,np.linspace(0,1,bins+1))
    ret=[]
    for q in range(bins):
        m=(distance>=edges[q])&((distance<edges[q+1]) if q<bins-1 else (distance<=edges[q+1]))
        if not np.any(m):continue
        ret.append({'distance_median':fnum(np.median(distance[m])),
                    'property_gap_median':fnum(np.median(gap[m])),
                    'property_gap_p25':fnum(np.quantile(gap[m],.25)),
                    'property_gap_p75':fnum(np.quantile(gap[m],.75)),
                    'cliff_fraction':fnum(np.mean(gap[m]>=cliff_threshold)),
                    'n':int(m.sum())})
    return ret


def property_permutation(distance, gap_y, pair_i,pair_j,nperm,seed):
    if nperm<=0:return None
    rng=np.random.default_rng(seed)
    rank=rankdata(distance);rank=rank-rank.mean()
    rank=rank/max(np.linalg.norm(rank),1e-15)
    obs=safe_rho(distance,np.abs(gap_y[pair_i]-gap_y[pair_j]))
    if obs is None:return None
    count=0
    for _ in tqdm(range(nperm),desc='Polymer-label permutation',unit='perm',leave=False):
        yy=rng.permutation(gap_y)
        d=rankdata(np.abs(yy[pair_i]-yy[pair_j]));d=d-d.mean()
        trial=float(rank@(d/max(np.linalg.norm(d),1e-15)))
        count+=abs(trial)>=abs(obs)
    return fnum((1+count)/(1+nperm))


def wavenumber_contrast(centroid, waves, d, delta, pair_i,pair_j,
                        near_q,cliff_threshold,noncliff_max_gap,seed):
    """Compare spectrally close pairs with large vs small CO2 gaps.

    Match distributions of global FTIR distance coarsely in 5 strata; report
    sample sizes and discrepancy. Peak discovery is exploratory only.
    """
    rng=np.random.default_rng(seed)
    near=np.flatnonzero(d<=near_q)
    cliff=near[delta[near]>=cliff_threshold]
    control=near[delta[near]<=noncliff_max_gap]
    a=[];b=[]
    if len(cliff) and len(control):
        edges=np.quantile(d[near],np.linspace(0,1,6))
        for i in range(5):
            in_bin=lambda ind:(d[ind]>=edges[i])&((d[ind]<edges[i+1]) if i<4 else (d[ind]<=edges[i+1]))
            aa=cliff[in_bin(cliff)];bb=control[in_bin(control)]
            n=min(len(aa),len(bb),200)
            if n:
                a.extend(rng.choice(aa,size=n,replace=False).tolist())
                b.extend(rng.choice(bb,size=n,replace=False).tolist())
    if len(a)<3:
        a=[];b=[]
        if len(cliff) and len(control):
            # Explicitly flagged unmatched exploratory fallback.
            n=min(len(cliff),len(control),350)
            a=rng.choice(cliff,size=n,replace=False).tolist()
            b=rng.choice(control,size=n,replace=False).tolist()
            matching='unmatched fallback (strata insufficient)'
        else:
            matching='insufficient cliff/control pairs'
    else:
        matching='five within-near-FTIR-distance strata'
    result={'status':'ok' if len(a)>0 and len(b)>0 else 'insufficient',
            'near_quantile_threshold':fnum(near_q),
            'n_close_property_cliff_all':int(len(cliff)),
            'n_close_noncliff_control_all':int(len(control)),
            'n_cliff_contrast_pairs':len(a),'n_control_contrast_pairs':len(b),
            'matching':matching}
    if not a or not b:return result
    ai=np.asarray(a);bi=np.asarray(b)
    cliff_curve=np.mean(np.abs(centroid[pair_i[ai]]-centroid[pair_j[ai]]),axis=0)
    ctrl_curve=np.mean(np.abs(centroid[pair_i[bi]]-centroid[pair_j[bi]]),axis=0)
    clf_smooth=gaussian_filter1d(cliff_curve,sigma=2.)
    ctrl_smooth=gaussian_filter1d(ctrl_curve,sigma=2.)
    delta_curve=clf_smooth-ctrl_smooth
    order=np.argsort(-np.abs(delta_curve))
    peaks=[]
    for k in order:
        wn=float(waves[k])
        if all(abs(wn-v['wavenumber_cm1'])>80 for v in peaks):
            peaks.append({'wavenumber_cm1':fnum(wn,2),
                          'cliff_minus_control_abs_spectral_difference':fnum(delta_curve[k])})
        if len(peaks)>=5:break
    result.update({'grid_cm1':np.round(waves,2).tolist(),
                   'cliff_mean_abs_spectral_difference':np.round(clf_smooth,6).tolist(),
                   'noncliff_mean_abs_spectral_difference':np.round(ctrl_smooth,6).tolist(),
                   'difference_curve':np.round(delta_curve,6).tolist(),
                   'top_exploratory_wavenumbers':peaks,
                   'cliff_distance_median':fnum(np.median(d[ai])),
                   'control_distance_median':fnum(np.median(d[bi]))})
    return result


def global_pair_audit(X,ids,y,waves,fps,a):
    Z=row_zscore(X)
    unique=np.unique(ids)
    cent=np.stack([Z[ids==g].mean(axis=0) for g in unique])
    tg=np.array([float(y[ids==g][0]) for g in unique])
    D=cdist(cent,cent,'euclidean')/np.sqrt(Z.shape[1])
    ii,jj=np.triu_indices(len(unique),1)
    d=D[ii,jj];abs_y=np.abs(tg[ii]-tg[jj]);rng=np.random.default_rng(a.seeds[0]+23061)
    sim=np.full((len(unique),len(unique)),np.nan)
    if fps:
        from rdkit import DataStructs
        valid=[i for i,g in enumerate(unique) if g in fps]
        for i in valid:
            sim[i,valid]=DataStructs.BulkTanimotoSimilarity(fps[unique[i]],
                                                        [fps[unique[j]] for j in valid])
    s=sim[ii,jj]
    ok=np.isfinite(s)
    matched_ii=ii[ok];matched_jj=jj[ok]
    matched_d=d[ok];matched_y=abs_y[ok];matched_s=s[ok]
    f_bin=binned_metric(d,abs_y,cliff_threshold=a.cliff_threshold)
    rd_bin=binned_metric(1-matched_s,matched_y,cliff_threshold=a.cliff_threshold) if ok.any() else []
    near_threshold=float(np.quantile(matched_d if ok.any() else d,a.near_quantile))
    # Use matched subset for joint-risk categorization.
    joint=[]
    near_f=np.zeros(len(matched_d),dtype=bool)
    near_r=np.zeros(len(matched_d),dtype=bool)
    if ok.any():
        near_f=matched_d<=near_threshold
        structural_threshold=float(np.quantile(matched_s,1-a.near_quantile))
        near_r=matched_s>=structural_threshold
        for key,mask in [('Both near',near_f&near_r),
                         ('FTIR only',near_f&~near_r),
                         ('RDKit only',near_r&~near_f),
                         ('Neither near',~near_f&~near_r)]:
            joint.append({'category':key,'n_pairs':int(mask.sum()),
                          'cliff_rate':fnum(np.mean(matched_y[mask]>=a.cliff_threshold)) if mask.any() else None,
                          'median_abs_property_gap':fnum(np.median(matched_y[mask])) if mask.any() else None})
    else:structural_threshold=None
    k=min(a.plot_pairs,len(d))
    sel=np.sort(rng.choice(len(d),size=k,replace=False))
    k2=min(a.plot_pairs,len(matched_d))
    sel_matched=np.sort(rng.choice(len(matched_d),size=k2,replace=False)) if k2 else np.array([],int)
    perm_ftir=property_permutation(d,tg,ii,jj,a.permutations,a.seeds[0]+513)
    perm_rdkit=(property_permutation(1-matched_s,tg,matched_ii,matched_jj,a.permutations,a.seeds[0]+614)
                if ok.any() else None)
    # Note: labels of invalid groups are still permuted when computing RDKit null.
    contrast=wavenumber_contrast(cent,waves,matched_d if ok.any() else d,
          matched_y if ok.any() else abs_y,matched_ii if ok.any() else ii,
          matched_jj if ok.any() else jj,near_threshold,
          a.cliff_threshold,a.noncliff_max_gap,a.seeds[0]+714)
    result={
       'n_polymers':len(unique),'n_distinct_polymer_pairs':len(d),
       'n_Rdkit_valid_matched_pairs':int(ok.sum()),
       'FTIR_distance_vs_abs_property_gap_rho':safe_rho(d,abs_y),
       'FTIR_distance_vs_abs_property_gap_perm_p':perm_ftir,
       'RDKit_distance_vs_abs_property_gap_rho':safe_rho(1-matched_s,matched_y) if ok.any() else None,
       'RDKit_distance_vs_abs_property_gap_perm_p':perm_rdkit,
       'FTIR_distance_vs_RDKit_distance_rho':safe_rho(matched_d,1-matched_s) if ok.any() else None,
       'FTIR_bins':f_bin,'RDKit_bins':rd_bin,
       'close_FTIR_threshold':fnum(near_threshold),
       'high_RDKit_similarity_threshold':fnum(structural_threshold) if structural_threshold is not None else None,
       'near_joint_categories':joint,
       'FTIR_nearest_quintile_cliff_rate':fnum(np.mean(abs_y[d<=np.quantile(d,a.near_quantile)]>=a.cliff_threshold)),
       'scatter_FTIR':{'distance':np.round(d[sel],5).tolist(),
                       'property_gap':np.round(abs_y[sel],5).tolist()},
       'scatter_joint':{'FTIR_distance':np.round(matched_d[sel_matched],5).tolist(),
                        'RDKit_similarity':np.round(matched_s[sel_matched],5).tolist(),
                        'cliff_flag':(matched_y[sel_matched]>=a.cliff_threshold).astype(int).tolist()},
       'wavenumber_contrast':contrast}
    return result


def weighted_knn_prediction(top_groups, top_distance, ytr, k, mode):
    taken=min(k,len(top_groups))
    if taken<1:return np.nan
    selected=top_groups[:taken]
    distance=np.asarray(top_distance[:taken],dtype=float)
    if mode=='FTIR':weight=1/(distance+1e-4)
    else:weight=1/(distance+1e-3) # RDKit distance = 1-Tanimoto
    vals=np.array([ytr[g] for g in selected],dtype=float)
    return float(np.dot(weight,vals)/max(weight.sum(),1e-12))


def heldout_seed(X,ids,y,groups,fps,seed,a):
    records=[];fold_audit=[]
    for fold,(tr,te) in enumerate(tqdm(list(cv_splits(ids,seed,a.folds,'polymer_group')),
                           desc=f'Group CV seed {seed}',unit='fold',leave=False)):
        if len(np.intersect1d(ids[tr],ids[te])):raise AssertionError('Group leakage!')
        train,test,k=embed_fold(X[tr],X[te],a.ftir_dim,seed+1001*fold)
        gtr=np.unique(ids[tr]);gte=np.unique(ids[te])
        ctr=np.stack([np.mean(train[ids[tr]==g],axis=0) for g in gtr])
        cte=np.stack([np.mean(test[ids[te]==g],axis=0) for g in gte])
        dd=cdist(cte,ctr)/np.sqrt(k)
        ytr={g:float(y[tr][ids[tr]==g][0]) for g in gtr}
        yte={g:float(y[te][ids[te]==g][0]) for g in gte}
        baseline=float(np.mean(list(ytr.values())))
        from_rdkit=None
        if fps:
            from rdkit import DataStructs
            rdtrain=[g for g in gtr if g in fps]
            from_rdkit=(DataStructs,rdtrain)
        for ix,g in enumerate(gte):
            order=np.argsort(dd[ix],kind='stable')
            ft_neighbors=gtr[order]
            ft_dist=dd[ix,order]
            gap=float(abs(yte[g]-ytr[ft_neighbors[0]]))
            rand_gaps=np.array([abs(yte[g]-v) for v in ytr.values()],float)
            r={'Item':group_id_string(g),'seed':int(seed),'fold':int(fold),
               'true_log10':fnum(yte[g]),'n_spectra':int(np.sum(ids[te]==g)),
               'FTIR_nn':group_id_string(ft_neighbors[0]),'FTIR_nn_distance':fnum(ft_dist[0]),
               'FTIR_abs_gap':fnum(gap),'FTIR_cliff':int(gap>=a.cliff_threshold),
               'random_expected_abs_gap':fnum(rand_gaps.mean()),
               'random_expected_cliff_rate':fnum(np.mean(rand_gaps>=a.cliff_threshold)),
               'train_mean_prediction':fnum(baseline),
               'FTIR_knn_predictions':{str(k):fnum(weighted_knn_prediction(ft_neighbors,ft_dist,ytr,k,'FTIR'))
                                       for k in a.k_values}}
            if from_rdkit is not None and g in fps:
                DataStructs,rdtrain=from_rdkit
                sim=np.asarray(DataStructs.BulkTanimotoSimilarity(fps[g],
                                   [fps[t] for t in rdtrain]),dtype=float)
                rorder=np.argsort(-sim,kind='stable')
                rn=np.asarray(rdtrain)[rorder]
                rd_dist=1-sim[rorder]
                rgap=float(abs(yte[g]-ytr[rn[0]]))
                r.update({'RDKit_nn':group_id_string(rn[0]),
                    'RDKit_tanimoto':fnum(1-rd_dist[0]),
                    'RDKit_abs_gap':fnum(rgap),
                    'RDKit_cliff':int(rgap>=a.cliff_threshold),
                    'same_nearest_polymer':int(rn[0]==ft_neighbors[0]),
                    'top3_overlap_fraction':fnum(len(set(ft_neighbors[:3])&set(rn[:3]))/min(3,len(ft_neighbors),len(rn))),
                    'RDKit_knn_predictions':{str(k):fnum(weighted_knn_prediction(rn,rd_dist,ytr,k,'RDKit'))
                                           for k in a.k_values}})
            records.append(r)
        fold_audit.append({'fold':fold,'n_train_spectra':len(tr),'n_test_spectra':len(te),
                           'n_train_polymers':len(gtr),'n_test_polymers':len(gte),
                           'train_only_PCA_dim':int(k),'id_overlap':0})
    if len(records)!=len(groups) or len({z['Item'] for z in records})!=len(groups):
        raise AssertionError('Each polymer must be held out exactly once in each seed')
    return records,fold_audit


def per_seed_stats(rows,k_values,threshold):
    common=[r for r in rows if 'RDKit_abs_gap' in r]
    primary=common if common else rows
    def avg(key,data):return fnum(np.mean([r[key] for r in data])) if data else None
    stat={'n_total_polymers':len(rows),'n_RDKit_valid_matched':len(common),
          'comparison_cohort':'RDKit-valid matched polymers' if common else 'all polymers, FTIR only',
          'mean_FTIR_abs_gap':avg('FTIR_abs_gap',primary),
          'mean_RDKit_abs_gap':avg('RDKit_abs_gap',common) if common else None,
          'mean_random_expected_abs_gap':avg('random_expected_abs_gap',primary),
          'FTIR_cliff_fraction':avg('FTIR_cliff',primary),
          'RDKit_cliff_fraction':avg('RDKit_cliff',common) if common else None,
          'random_expected_cliff_fraction':avg('random_expected_cliff_rate',primary),
          'same_nearest_fraction':avg('same_nearest_polymer',common) if common else None,
          'top3_overlap_fraction':avg('top3_overlap_fraction',common) if common else None}
    if common:
        stat['paired_FTIR_minus_RDKit_gap']=fnum(np.mean([r['FTIR_abs_gap']-r['RDKit_abs_gap'] for r in common]))
        for key,fn in [('both_cliffs',lambda a,b:a and b),
                       ('FTIR_cliff_only',lambda a,b:a and not b),
                       ('RDKit_cliff_only',lambda a,b:b and not a),
                       ('neither_cliff',lambda a,b:not a and not b)]:
            stat[key+'_fraction']=fnum(np.mean([fn(bool(r['FTIR_cliff']),bool(r['RDKit_cliff'])) for r in common]))
    pred_metrics={}
    labels=np.asarray([r['true_log10'] for r in primary],float)
    baseline=np.asarray([r['train_mean_prediction'] for r in primary],float)
    pred_metrics['Train-mean']={'MAE':fnum(np.mean(abs(labels-baseline))),
                                'R2':safe_r2(labels,baseline)}
    for method in ['FTIR','RDKit']:
        if method=='RDKit' and not common:continue
        for k in k_values:
            pred=np.asarray([r[f'{method}_knn_predictions'][str(k)] for r in primary],float)
            pred_metrics[f'{method} k={k}']={'MAE':fnum(np.mean(abs(labels-pred))),
                                            'R2':safe_r2(labels,pred)}
    stat['knn_property_prediction']=pred_metrics
    return stat


def summarize_seed_stats(stats,k_values):
    keys=['mean_FTIR_abs_gap','mean_RDKit_abs_gap','mean_random_expected_abs_gap',
          'FTIR_cliff_fraction','RDKit_cliff_fraction','random_expected_cliff_fraction',
          'same_nearest_fraction','top3_overlap_fraction','paired_FTIR_minus_RDKit_gap',
          'both_cliffs_fraction','FTIR_cliff_only_fraction','RDKit_cliff_only_fraction',
          'neither_cliff_fraction']
    summ={k:mean_sd([s.get(k) for s in stats]) for k in keys}
    allnames=['Train-mean']+[f'{m} k={k}' for m in ['FTIR','RDKit'] for k in k_values]
    knn={}
    for name in allnames:
        d=[s['knn_property_prediction'].get(name) for s in stats]
        if all(t is None for t in d):continue
        knn[name]={m:mean_sd([t[m] if t is not None else None for t in d]) for m in ['MAE','R2']}
    return {'nearest_summary':summ,'knn_summary':knn}


def cluster_bootstrap(seed_rows,nboot,threshold,seed):
    data=[r for r in seed_rows if 'RDKit_abs_gap' in r]
    if not data or nboot<=0:return None
    rng=np.random.default_rng(seed)
    pairs=np.asarray([[r['FTIR_abs_gap'],r['RDKit_abs_gap']] for r in data],float)
    allout=[]
    for _ in tqdm(range(nboot),desc='Bootstrap matched polymers',unit='bootstrap',leave=False):
        ind=rng.integers(0,len(pairs),size=len(pairs))
        sub=pairs[ind]
        allout.append([np.mean(sub[:,0]-sub[:,1]),
                       np.mean(sub[:,0]>=threshold),np.mean(sub[:,1]>=threshold),
                       np.mean((sub[:,0]>=threshold)&(sub[:,1]<threshold)),
                       np.mean((sub[:,1]>=threshold)&(sub[:,0]<threshold))])
    arr=np.asarray(allout)
    keys=['FTIR_minus_RDKit_mean_gap','FTIR_cliff_rate','RDKit_cliff_rate',
          'RDKit_resolves_FTIR_cliff_fraction_of_all',
          'FTIR_resolves_RDKit_cliff_fraction_of_all']
    return {'n_bootstrap':nboot,'n_first_seed_matched_polymers':len(pairs),
            '95pct_interval':{k:np.round(np.quantile(arr[:,i],[.025,.975]),6).tolist()
                              for i,k in enumerate(keys)},
            'independence_unit':'polymer (one seed only)'}

def synth_source(parent):
    rng=np.random.default_rng(20261313)
    base=parent/'Bath_mock';tgt=base/'data/bath1709';folder=base/'sources/ftir_prior/data'
    tgt.mkdir(parents=True,exist_ok=True);folder.mkdir(parents=True,exist_ok=True)
    waves=np.linspace(700,3800,128);rows=[];links=[];sid=0
    struct=['*CC*','*CO*','*CCC*','*C(=O)O*','*CCO*','*CN*','*C=CC*','*CCN*']
    for g in range(40):
        co=rng.normal(size=5)
        y=float(10**(.9*co[0]+.25*co[1]-.1*co[2]))
        rows.append({'Item':g+101,'CO2':y,'Polymer':f'synth_{g}',
                     'SMILES':struct[g%len(struct)]})
        sp=np.exp(-.5*((waves-(1600+80*co[0]))/42)**2)+.7*np.exp(-.5*((waves-(2700+90*co[1]))/60)**2)
        sp+=.13*np.cos(waves/260+co[2])
        for j in range(3+(g%4)):
            sid+=1;spec=sp+rng.normal(scale=.065,size=len(waves))
            np.savetxt(folder/f'{sid}.csv',np.c_[waves,spec],delimiter=',')
            links.append((sid,g+101))
    pd.DataFrame(rows).to_csv(tgt/'Dataset.csv',index=False)
    pd.DataFrame(links).to_csv(tgt/'graphs.csv',header=False,index=False)
    return base


def draw_report(r,out):
    plt.rcParams.update({'font.size':9.2,'axes.titlesize':11,'axes.labelsize':9.0,
                         'legend.fontsize':7.6,'savefig.facecolor':'white'})
    fig,aa=plt.subplots(3,3,figsize=(19.6,15.2),constrained_layout=True)
    summary=r['summary']['nearest_summary'];globalp=r['global_pairwise'];
    has_rd=r['cohort']['n_RDKit_valid']>0
    def v(k):return summary[k]['mean']
    def message(ax,msg):
        ax.text(.5,.5,msg,ha='center',va='center',transform=ax.transAxes,color='dimgray')
        ax.set_xticks([]);ax.set_yticks([])
    def ttl(ax,title):ax.set_title(title,loc='left',fontweight='medium')

    # A. Nearest-polymer property gap, matched group-held-out cohort.
    ax=aa[0,0]
    comps=[('FTIR','mean_FTIR_abs_gap'),('RDKit','mean_RDKit_abs_gap'),
           ('Random','mean_random_expected_abs_gap')]
    comps=[(name,val) for name,val in comps if v(val) is not None]
    x=np.arange(len(comps));nums=[v(val) for name,val in comps]
    bars=ax.bar(x,nums,width=.58,color=[PALETTE[n] for n,_ in comps])
    for bx,val in zip(bars,nums):
        ax.text(bx.get_x()+bx.get_width()/2,val+.02,f'{val:.2f}',ha='center',fontsize=9)
    ax.set_ylim(0,max(nums)*1.22)
    ax.set_xticks(x,[t[0] for t in comps]);ax.set_ylabel('Nearest train polymer |Δ log₁₀ P|')
    ttl(ax,'A | Unseen-polymer nearest-neighbor gaps')

    # B. Cliff risk for the SAME held-out polymer group.
    ax=aa[0,1]
    bins=[('FTIR','FTIR_cliff_fraction'),('RDKit','RDKit_cliff_fraction'),
          ('Random','random_expected_cliff_fraction')]
    bins=[(n,k) for n,k in bins if v(k) is not None]
    val=[v(k)*100 for n,k in bins]
    bb=ax.bar(np.arange(len(bins)),val,width=.58,color=[PALETTE[n] for n,_ in bins])
    for b,zz in zip(bb,val):ax.text(b.get_x()+b.get_width()/2,zz+1.0,f'{zz:.1f}%',ha='center',fontsize=9)
    ax.set_ylim(0,max(val+[1])*1.25);ax.set_xticks(range(len(bins)),[z[0] for z in bins])
    ax.set_ylabel(f'|Δ log₁₀ P| ≥ {r["parameters"]["cliff_threshold_log10"]} rate (%)')
    ttl(ax,'B | How often do close neighbors form cliffs?')

    # C. Global FTIR distance/property gap, cohort descriptive.
    ax=aa[0,2];fbin=globalp['FTIR_bins']
    if fbin:
        xx=np.asarray([b['distance_median'] for b in fbin]); yy=np.asarray([b['property_gap_median'] for b in fbin]);
        lo=np.asarray([b['property_gap_p25'] for b in fbin]); hi=np.asarray([b['property_gap_p75'] for b in fbin])
        ax.plot(xx,yy,'o-',color=PALETTE['Near'],lw=1.7,ms=4)
        ax.fill_between(xx,lo,hi,color=PALETTE['Near'],alpha=.18)
        ax.set_xlabel('FTIR centroid RMS distance (raw standardized)')
        ax.set_ylabel('Median |Δ log₁₀ P| (IQR)')
    ttl(ax,f'C | FTIR geometry vs property  ρ={globalp["FTIR_distance_vs_abs_property_gap_rho"]}')

    # D. RDKit semantic geometry vs property.
    ax=aa[1,0];bbin=globalp['RDKit_bins']
    if bbin:
        xx=np.asarray([b['distance_median'] for b in bbin]);yy=np.asarray([b['property_gap_median'] for b in bbin]);
        lo=np.asarray([b['property_gap_p25'] for b in bbin]);hi=np.asarray([b['property_gap_p75'] for b in bbin])
        ax.plot(xx,yy,'o-',color=PALETTE['RDKit'],lw=1.7,ms=4)
        ax.fill_between(xx,lo,hi,color=PALETTE['RDKit'],alpha=.19)
        ax.set_xlabel('RDKit distance (1 − Morgan Tanimoto)')
        ax.set_ylabel('Median |Δ log₁₀ P| (IQR)')
        ttl(ax,f'D | Chemical geometry vs property  ρ={globalp["RDKit_distance_vs_abs_property_gap_rho"]}')
    else:
        ttl(ax,'D | Chemical geometry vs property');message(ax,'RDKit unavailable')

    # E. Do the two chemical/spectral neighborhood geometries align?
    ax=aa[1,1];joint=globalp['scatter_joint']
    if joint['FTIR_distance']:
        x=np.asarray(joint['FTIR_distance']);sim=np.asarray(joint['RDKit_similarity']);cliff=np.asarray(joint['cliff_flag'],int).astype(bool)
        ax.scatter(x[~cliff],sim[~cliff],s=8,alpha=.22,color=PALETTE['Near'],rasterized=True,label='Property-near')
        ax.scatter(x[cliff],sim[cliff],s=9,alpha=.20,color=PALETTE['Cliff'],rasterized=True,label='Cliff ≥ threshold')
        ax.set_xlabel('FTIR centroid RMS distance')
        ax.set_ylabel('RDKit Morgan Tanimoto')
        ax.legend(loc='upper right',frameon=False)
        ttl(ax,f'E | Spectral vs chemical geometry  ρ={globalp["FTIR_distance_vs_RDKit_distance_rho"]}')
    else:ttl(ax,'E | Spectral vs chemical geometry');message(ax,'RDKit unavailable')

    # F. Pair-level cliff rate in near/discordant geometry quadrants.
    ax=aa[1,2];cats=globalp['near_joint_categories']
    if cats:
        names=['Both near','FTIR only','RDKit only','Neither near']
        rates=[next((a['cliff_rate'] for a in cats if a['category']==k),None) for k in names]
        counts=[next((a['n_pairs'] for a in cats if a['category']==k),0) for k in names]
        colors=['#368e80','#6a9bb5','#ab87ab','#9a9fa5']
        for i,(rate,num) in enumerate(zip(rates,counts)):
            if rate is not None:
                ax.bar(i,100*rate,color=colors[i],width=.58)
                ax.text(i,100*rate+1,f'{rate:.0%}\nn={num}',ha='center',fontsize=8)
        ax.set_xticks(range(4),['Both\nnear','FTIR\nonly','RDKit\nonly','Neither\nnear'])
        ax.set_ylim(0,max(100*rt for rt in rates if rt is not None)*1.34)
        ax.set_ylabel('Pairwise property-cliff fraction (%)')
        ttl(ax,'F | When do spectral & chemical neighborhoods disagree?')
    else:ttl(ax,'F | Neighborhood disagreement');message(ax,'RDKit unavailable')

    # G. Local transfer curves; every test group unseen, same matched cohort.
    ax=aa[2,0];kn=r['summary']['knn_summary'];K=r['parameters']['k_values']
    for mode in ['FTIR','RDKit']:
        series=[kn.get(f'{mode} k={k}',{}).get('MAE',{}).get('mean') for k in K]
        if any(t is None for t in series):continue
        ax.plot(K,series,'o-',lw=2,ms=5,color=PALETTE[mode],label=f'{mode} weighted kNN')
    if 'Train-mean' in kn:
        ax.axhline(kn['Train-mean']['MAE']['mean'],color='dimgray',ls='--',lw=1.3,label='Train-mean baseline')
    ax.set_xticks(K);ax.set_xlabel('Number of training polymer neighbors, k')
    ax.set_ylabel('Group-held-out polymer MAE (log₁₀)')
    ttl(ax,'G | Can local property transfer beat the global mean?')
    ax.legend(loc='best',frameon=False)

    # H. First seed: property cliff rescued by alternative modality? Posthoc!
    ax=aa[2,1];pairs=[e for e in r['first_seed_records'] if 'RDKit_abs_gap' in e]
    if pairs:
        x=np.array([e['FTIR_abs_gap'] for e in pairs]);y=np.array([e['RDKit_abs_gap'] for e in pairs]);
        threshold=r['parameters']['cliff_threshold_log10'];
        g=np.where((x>=threshold)&(y<threshold),'RDKit resolves FTIR',
                   np.where((y>=threshold)&(x<threshold),'FTIR resolves RDKit','Both/neither'))
        for name,marker,col in [('Both/neither','o','#969ca3'),('RDKit resolves FTIR','^','#856eaa'),
                               ('FTIR resolves RDKit','s','#298c83')]:
            k=g==name;ax.scatter(x[k],y[k],s=24,marker=marker,alpha=.75,color=col,label=f'{name} (n={k.sum()})')
        ax.axvline(threshold,ls=':',lw=1,color='k');ax.axhline(threshold,ls=':',lw=1,color='k')
        hi=max(max(x),max(y),threshold)*1.06
        ax.plot([0,hi],[0,hi],color='gray',lw=.9,ls='--')
        ax.set_xlim(0,hi);ax.set_ylim(0,hi)
        ax.set_xlabel('FTIR NN property gap |Δ log₁₀ P|')
        ax.set_ylabel('RDKit NN property gap |Δ log₁₀ P|')
        ax.legend(loc='upper left',fontsize=6.9,frameon=False)
        ttl(ax,f'H | Alternative-neighbor cliff resolution (seed {r["parameters"]["seeds"][0]}; posthoc)')
    else:ttl(ax,'H | Alternative-neighbor cliff resolution');message(ax,'RDKit unavailable')

    # I. Difference in standardized spectra between spectrally CLOSE matched
    #    cliff and non-cliff groups; a descriptive wavenumber profile ONLY.
    ax=aa[2,2];c=globalp['wavenumber_contrast']
    if c['status']=='ok':
        wave=np.array(c['grid_cm1']);cc=np.array(c['cliff_mean_abs_spectral_difference']);nc=np.array(c['noncliff_mean_abs_spectral_difference']);
        ax.plot(wave,cc,color=PALETTE['Cliff'],lw=1.4,label=f'Cliff (n={c["n_cliff_contrast_pairs"]})')
        ax.plot(wave,nc,color=PALETTE['Near'],lw=1.4,label=f'Noncliff (n={c["n_control_contrast_pairs"]})')
        ax.set_xlim(max(wave),min(wave)) # IR convention high wavenumber left
        ax.set_xlabel('FTIR wavenumber (cm⁻¹)')
        ax.set_ylabel('Mean |Δ normalized spectral intensity|')
        ax.legend(loc='best',frameon=False)
        ax.text(.02,.02,'Exploratory; not causal peak attribution',transform=ax.transAxes,
                ha='left',va='bottom',fontsize=7.3,color='dimgray')
    else:message(ax,'Insufficient cliff / noncliff close pairs')
    ttl(ax,'I | Where do spectrally close property cliffs differ?')

    fig.suptitle('4_latent_13c | FTIR–property cliffs, RDKit disagreement & local transfer | '
        f'{r["target"]} | {r["cohort"]["n_polymers"]} polymers / {r["cohort"]["n_spectra"]} spectra',
        fontsize=15,fontweight='semibold')
    fig.savefig(out,dpi=175)
    plt.close(fig)


def main():
    a=parse_args();root=Path(__file__).resolve().parent
    if a.self_test:
        temp=Path(tempfile.mkdtemp(prefix='4_latent_13c_selftest_'))
        a.input_dir=str(synth_source(temp));a.out_dir=str(temp/'4_latent_13c_outputs')
        a.seeds=[40,42];a.folds=3;a.bootstrap=80;a.permutations=40;a.plot_pairs=400
        print('[13c] SYNTHETIC SELF-TEST: no scientific inference from self-test results')
    base=locate_source(root,a.input_dir)
    out=Path(a.out_dir).expanduser().resolve() if a.out_dir else root/'4_latent_13c_outputs'
    out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('OMP_NUM_THREADS',str(a.threads))
    os.environ.setdefault('MKL_NUM_THREADS',str(a.threads))
    meta,link,tab=cohort(base,a.target)
    X,waves=read_spectra(base,link,meta)
    if a.preprocess=='spectrum_zscore':X=row_zscore(X)
    ids=meta.Item.to_numpy();Y=np.log10(meta[TARGETS[a.target]].to_numpy(float))
    groups=np.unique(ids)
    if a.folds>len(groups):raise ValueError('More folds than polymers')
    fps,fp_info=gen_rdkit_fps(tab,groups,enabled=not a.no_rdkit)
    print(f'[13c] {len(ids)} spectra, {len(groups)} polymers, '
          f'{len(fps)} valid RDKit structures; cutoff=|Δlog10 P|≥{a.cliff_threshold}')
    allseeds=[];perseeds={};first=None;folds_by_seed={}
    for seed in tqdm(a.seeds,desc='Unseen-polymer seeds',unit='seed'):
        rr,foldlog=heldout_seed(X,ids,Y,groups,fps,seed,a)
        st=per_seed_stats(rr,a.k_values,a.cliff_threshold)
        allseeds.append(st);perseeds[str(seed)]=st;folds_by_seed[str(seed)]=foldlog
        if first is None:first=rr
        print(f'[13c] seed {seed}: FTIR NN gap={st["mean_FTIR_abs_gap"]:.3f}, '
              f'RDKit NN gap={st["mean_RDKit_abs_gap"] if st["mean_RDKit_abs_gap"] is not None else "N/A"}, '
              f'cliff FTIR={st["FTIR_cliff_fraction"]:.1%}')
    summary=summarize_seed_stats(allseeds,a.k_values)
    print('[13c] Descriptive polymer-pair geometry, label permutation and spectral peak contrasts...')
    pa=global_pair_audit(X,ids,Y,waves,fps,a)
    boot=cluster_bootstrap(first,a.bootstrap,a.cliff_threshold,a.seeds[0]+1009)
    report={'stage':NAME,'target':a.target,'self_test':bool(a.self_test),
       'cohort':{'n_spectra':len(ids),'n_polymers':len(groups),
            'n_polymers_with_repeated_FTIR':int((meta.groupby('Item').size()>1).sum()),
            'n_raw_spectral_grid':len(waves),'n_RDKit_valid':len(fps)},
       'sources':{'base':str(base),'Dataset_sha256':file_hash(base/'data/bath1709/Dataset.csv'),
                  'graphs_sha256':file_hash(base/'data/bath1709/graphs.csv')},
       'parameters':{'seeds':a.seeds,'folds':a.folds,'FTIR_PCA_dim':a.ftir_dim,
            'preprocess':a.preprocess,'cliff_threshold_log10':a.cliff_threshold,
            'near_pair_quantile':a.near_quantile,'noncliff_max_gap':a.noncliff_max_gap,
            'k_values':a.k_values,'threads':a.threads,
            'bootstrap':a.bootstrap,'polymer_label_permutations':a.permutations},
       'validation':{'polymer_group_strict':True,'no_train_test_polymer_ID_overlap':True,
            'FTIR_PCA_and_scaling_outer_fold_local':True,
            'CV_NN_search_uses_training_groups_only':True,
            'nearest_candidates_chosen_without_test_labels':True,
            'matched_cohort_for_FTIR_vs_RDKit':bool(fps),
            'observed_test_CO2_used_only_for_posthoc_metrics':True,
            'RDKit_audit':fp_info},
       'summary':summary,'global_pairwise':pa,'bootstrap_first_seed':boot,
       'per_seed':perseeds,'group_cv_fold_counts':folds_by_seed,
       'first_seed_records':first,
       'limitations':[
         'A 129-polymer cohort contains 854 spectra with multiple replicates for some polymers, but one target CO2 label per polymer.',
         'Random-split identity memorization was established in 13a; 13c evaluates unseen-polymer neighbors only.',
         'FTIR test polymer representation pools all held-out spectra; this is not a single-spectrum deployment setting.',
         'Raw descriptive spectral pair distances and wavenumber curves use full-cohort spectra without label fitting; these are not group-CV predictions.',
         'Nearest-neighbor cliff resolution and low/high property-gap categories require held-out CO2 labels: posthoc evidence, not a model selector.',
         'Wavenumber contrast is a difference of standardized spectral amplitudes, not a reconstructed FTIR peak assignment or physical causality.',
         'Single polymer measurement or source identity can confound spectral fingerprint; no independent protocol/source split is tested.',
         'Pairwise observations share polymers and cannot be assumed independent; polymer-label permutation is an exploratory population-dependent test.',
         'Repeated random seeds resplit the same polymer set; they are not independent experimental replication.',
         'Morgan fingerprints may include wildcard attachment atoms and have limited architecture/morphology information.',
         'Direct FTIR/RDKit comparison is based on the matched subset with valid RDKit records.',
         'Random expected neighbor comparison is average absolute target gap over training groups, not a deployable chance model trained on labels.'
       ]}
    outfile=out/f'{NAME}.png';js=out/f'{NAME}.json'
    draw_report(report,outfile)
    data=json.dumps(report_serialize(report),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    nbyte=len(data.encode('utf-8'))
    if nbyte>LIMIT_BYTES:
        outfile.unlink(missing_ok=True)
        raise RuntimeError(f'JSON would exceed 10MB: {nbyte/1e6:.2f} MB')
    js.write_text(data,encoding='utf-8')
    print(f'[13c] Pairwise FTIR distance vs property gap: ρ={pa["FTIR_distance_vs_abs_property_gap_rho"]}, '
          f'RDKit distance vs property gap: ρ={pa["RDKit_distance_vs_abs_property_gap_rho"]}')
    print(f'[13c] PNG: {outfile}\n[13c] JSON: {js} ({nbyte/1e6:.3f} MB)')
    if a.self_test:
        assert outfile.is_file() and js.is_file()
        assert report['validation']['no_train_test_polymer_ID_overlap']
        assert len(first)==40 and len(a.seeds)==2
        print('[13c] SELF-TEST PASSED (synthetic data ONLY)')


if __name__=='__main__':
    main()
