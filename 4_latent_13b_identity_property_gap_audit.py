#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_13b | FTIR identity information versus unseen-polymer CO2 generalization.

Questions:
  A) Are the long vertical stripes in observed-vs-predicted plots caused mainly
     by across-polymer bias, or by within-polymer FTIR prediction dispersion?
  B) Does a spectrally similar *different* polymer tend to have a similar CO2
     permeability? How does this compare with RDKit-structure neighbors?

Uses EXACT 13a-style Bath cohort, FTIR interpolation, fold-local PCA+StandardScaler,
CatBoost hyperparameters, and 5 seeded random-spectrum KFold vs unseen-polymer
GroupKFold. No pretrained Transformer or mapping CSV required.

Data needed (same as 13a):
  2_spec_stage1_reproduction/data/bath1709/Dataset.csv
  2_spec_stage1_reproduction/data/bath1709/graphs.csv
  2_spec_stage1_reproduction/sources/ftir_prior/data/<spectrum_id>.csv

Run from polybench2026 project root:
  python 4_latent_13b_identity_property_gap_audit.py --target CO2 --threads 4
  python 4_latent_13b_identity_property_gap_audit.py --self-test

Output: ONE 4-panel PNG + ONE JSON (<10MB) in 4_latent_13b_outputs.

Important scientific caveats:
- Each polymer has one reported CO2 value, shared across replicate spectra.
- Group-fold within-polymer variance reflects SAME MODEL reacting to different
  spectra. In random KFold, different replicate spectra may have been predicted
  by different fitted models: both model and spectral variation are included.
- Distances do not provide causal mechanisms; spectral identity recognition can
  also reflect acquisition/preparation/source effects.
- The original Bath interpolation grid is defined without labels across source
  spectra, as in Stage 13a; all model PCA/scalers are fit on training folds.
- Permutation tests permute polymer labels (NOT pairs independently), because
  pairs share polymers; results are exploratory and cohort-specific.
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
from catboost import CatBoostRegressor
from scipy.interpolate import interp1d
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

NAME = '4_latent_13b_identity_property_gap_audit'
TARGETS = {'CO2':'CO2', 'H2':'H2', 'He':'He (Barrer)', 'N2':'N2',
           'O2':'O2', 'CH4':'CH4'}
LIMIT_BYTES = 10_000_000
COLORS = {'random':'#4779a9', 'polymer_group':'#c57d57',
          'FTIR':'#308e85', 'RDKit':'#8b79a9', 'Random expectation':'#9a9fa5'}


def args_parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir', type=str, default=None)
    p.add_argument('--out-dir', type=str, default=None)
    p.add_argument('--target', choices=sorted(TARGETS), default='CO2')
    p.add_argument('--seeds', type=int, nargs='+', default=[40, 42, 123, 2025, 2026])
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--ftir-dim', type=int, default=24)
    p.add_argument('--preprocess', choices=['raw','spectrum_zscore'], default='raw')
    p.add_argument('--iterations', type=int, default=400)
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--learning-rate', type=float, default=0.05)
    p.add_argument('--l2', type=float, default=5.0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--bootstrap', type=int, default=2000,
                   help='Cluster bootstrap over polymers for first seed (0 disables)')
    p.add_argument('--permutations', type=int, default=500,
                   help='Polymer-label permutations for pairwise Spearman (0 disables)')
    p.add_argument('--pair-points', type=int, default=1800,
                   help='Max sampled cross-polymer pairs saved for plotting')
    p.add_argument('--cliff-threshold', type=float, default=1.0,
                   help='Property gap in log10 units; 1 means 10x CO2 difference')
    p.add_argument('--low-y-threshold', type=float, default=-2.,
                   help='Posthoc low-permeability diagnostic cutoff (log10)')
    p.add_argument('--no-rdkit', action='store_true',
                   help='Skip Morgan fingerprints and chemical-neighbor control')
    p.add_argument('--self-test', action='store_true',
                   help='Test full pipeline on independently generated toy FTIR data')
    a = p.parse_args()
    if a.folds < 2 or a.ftir_dim < 1 or a.iterations < 1 or a.threads < 1:
        p.error('folds>=2, ftir-dim>=1, iterations>=1, threads>=1 required')
    if a.bootstrap < 0 or a.permutations < 0 or a.pair_points < 1:
        p.error('bootstrap/permutations>=0 and pair-points>=1 required')
    if a.cliff_threshold <= 0:
        p.error('cliff-threshold must be >0')
    if not a.seeds or len(a.seeds) != len(set(a.seeds)):
        p.error('Use at least one unique seed')
    return a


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


def per_polymer(y,yp,ids):
    df=pd.DataFrame({'polymer':ids,'y':y,'pred':yp})
    gp=df.groupby('polymer',sort=True)
    out=gp.agg(y=('y','first'),mean_pred=('pred','mean'),
               n=('pred','size'),within_var=('pred',lambda v: float(np.var(v,ddof=0)))).reset_index()
    out['bias']=out.mean_pred-out.y
    out['bias2']=out.bias**2
    out['within_sd']=np.sqrt(np.maximum(out.within_var,0))
    out['total_mse']=out.bias2+out.within_var
    # Numerical identity must be exact: groupwise E[(pred-y)^2] = bias^2 + variance.
    per_row=df.assign(error2=(df.pred-df.y)**2).groupby('polymer',sort=True).error2.mean().to_numpy()
    if not np.allclose(out.total_mse.to_numpy(),per_row,rtol=1e-8,atol=1e-9):
        raise AssertionError('MSE decomposition failed')
    return out


def score(y,yp,ids):
    d=per_polymer(y,yp,ids)
    return {'spectrum_R2':fnum(r2_score(y,yp)),
            'polymer_macro_R2':fnum(r2_score(d.y,d.mean_pred)),
            'spectrum_MAE':fnum(np.mean(np.abs(yp-y))),
            'polymer_macro_MAE':fnum(np.mean(np.abs(d.bias))),
            'polymer_uniform_MSE':fnum(d.total_mse.mean()),
            'bias_squared_mean':fnum(d.bias2.mean()),
            'within_variance_mean':fnum(d.within_var.mean()),
            'bias_share_of_MSE':fnum(d.bias2.sum()/max(d.total_mse.sum(),1e-15)),
            'median_within_SD_replicated':fnum(d.loc[d.n>1,'within_sd'].median()) if (d.n>1).any() else None,
            'n_polymers':int(len(d)),'n_replicated_polymers':int((d.n>1).sum())}


def get_nearest(trp,tep,xtr,xte,ytr_by_group,yte_by_group,fps):
    """Group-held-out nearest neighbors, pooling test spectra only within each test polymer.

    No test labels are used to select neighbors. Uses the same train-fold PCA as CatBoost.
    A random-candidate control is E[|y_test - y_train_group|], uniform in train polymers.
    """
    train_groups=np.unique(trp);test_groups=np.unique(tep)
    train_centroid=np.stack([xtr[trp==g].mean(axis=0) for g in train_groups])
    test_centroid=np.stack([xte[tep==g].mean(axis=0) for g in test_groups])
    distance=cdist(test_centroid,train_centroid,'euclidean')/np.sqrt(xtr.shape[1])
    near=np.argmin(distance,axis=1)
    out={}
    for i,g in enumerate(test_groups):
        source=train_groups[near[i]]
        truth=float(yte_by_group[g]);actual_train=float(ytr_by_group[source])
        row={'FTIR_abs_gap':abs(truth-actual_train),
             'FTIR_signed_gap':actual_train-truth,
             'FTIR_nearest_id':str(source),
             'FTIR_distance_fold_PCA':float(distance[i,near[i]]),
             'random_expected_abs_gap':float(np.mean([abs(truth-ytr_by_group[k]) for k in train_groups]))}
        if g in fps:
            from rdkit import DataStructs
            others=[z for z in train_groups if z in fps]
            if others:
                similarities=np.asarray(DataStructs.BulkTanimotoSimilarity(fps[g],[fps[z] for z in others]))
                candidate=others[int(np.argmax(similarities))]
                row['RDKit_abs_gap']=abs(truth-float(ytr_by_group[candidate]))
                row['RDKit_nearest_id']=str(candidate)
                row['RDKit_tanimoto']=float(similarities.max())
        out[g]=row
    return out


def first_seed_cluster_bootstrap(first_groups, first_neighbors, nboot, seed):
    if nboot<=0:
        return None
    rng=np.random.default_rng(seed)
    stats={}
    for protocol,d in first_groups.items():
        ids=np.arange(len(d))
        mb=[];mv=[];frac=[]
        bias2=d.bias2.to_numpy();vv=d.within_var.to_numpy()
        for _ in range(nboot):
            ix=rng.choice(ids,size=len(ids),replace=True)
            b=float(bias2[ix].mean());v=float(vv[ix].mean())
            mb.append(b);mv.append(v);frac.append(b/max(b+v,1e-15))
        stats[protocol]={'bias_MSE_CI95':np.quantile(mb,[.025,.975]).tolist(),
                         'within_MSE_CI95':np.quantile(mv,[.025,.975]).tolist(),
                         'bias_fraction_CI95':np.quantile(frac,[.025,.975]).tolist()}
    # paired polymer bootstrap, only on matching complete-case neighbor comparisons
    d=pd.DataFrame.from_dict({str(k):v for k,v in first_neighbors.items()},orient='index')
    cols=['FTIR_abs_gap','RDKit_abs_gap','random_expected_abs_gap']
    for col in cols:
        vals=pd.to_numeric(d.get(col,pd.Series(index=d.index,dtype=float)),errors='coerce').dropna().to_numpy()
        if len(vals)<2:
            continue
        b=[]
        for _ in range(nboot):
            ix=rng.integers(len(vals),size=len(vals));b.append(float(vals[ix].mean()))
        stats[col]={'mean_CI95':np.quantile(b,[.025,.975]).tolist(), 'n':len(vals)}
    if {'FTIR_abs_gap','RDKit_abs_gap'}.issubset(d.columns):
        both=d[['FTIR_abs_gap','RDKit_abs_gap']].dropna().to_numpy()
        if len(both)>2:
            differences=[]
            for _ in range(nboot):
                ix=rng.integers(len(both),size=len(both));differences.append(float(np.mean(both[ix,0]-both[ix,1])))
            stats['FTIR_minus_RDKit_paired_mean_CI95']=np.quantile(differences,[.025,.975]).tolist()
    return stats


def cross_polymer_pair_audit(X,groups,y,permutations,pair_points,cliff_threshold,seed):
    # Same per-spectrum z-score distance notion as 13a fingerprint separability.
    Z=row_zscore(X)
    u=np.unique(groups)
    cent=np.stack([Z[groups==g].mean(axis=0) for g in u]);targets=np.array([y[groups==g][0] for g in u])
    dd=cdist(cent,cent,metric='euclidean')/np.sqrt(Z.shape[1])
    ix,jx=np.triu_indices(len(u),k=1)
    d=dd[ix,jx];delta=np.abs(targets[ix]-targets[jx])
    rho=float(spearmanr(d,delta).statistic)
    rng=np.random.default_rng(seed)
    # Shuffle polymer-level labels, NOT dependent pairs, to obtain defensible null.
    null=[]
    if permutations>0:
        xr=rankdata(d)
        xr=(xr-xr.mean())/max(np.linalg.norm(xr-xr.mean()),1e-15)
        for _ in tqdm(range(permutations),desc='Polymer-label permutations',unit='perm',leave=False):
            perm=rng.permutation(targets)
            yr=rankdata(np.abs(perm[ix]-perm[jx]))
            yr=(yr-yr.mean())/max(np.linalg.norm(yr-yr.mean()),1e-15)
            null.append(float(xr@yr))
    nb=min(pair_points,len(d))
    chosen=np.sort(rng.choice(len(d),size=nb,replace=False)) if nb<len(d) else np.arange(len(d))
    quantiles=np.quantile(d,np.linspace(0,1,11))
    bins=[]
    for k in range(10):
        select=(d>=quantiles[k])&(d<(quantiles[k+1]) if k<9 else d<=quantiles[k+1])
        if select.any():
            bins.append({'d_median':fnum(np.median(d[select])),
                         'gap_median':fnum(np.median(delta[select])),
                         'gap_p25':fnum(np.quantile(delta[select],.25)),
                         'gap_p75':fnum(np.quantile(delta[select],.75)),
                         'cliff_fraction':fnum(np.mean(delta[select]>=cliff_threshold)),
                         'n':int(select.sum())})
    close=d<=np.quantile(d,.1)
    far=d>=np.quantile(d,.9)
    result={'n_polymers':int(len(u)), 'n_pairs':int(len(d)),
      'pairwise_spearman_distance_vs_abs_CO2_gap':fnum(rho),
      'polymer_label_permutation_two_sided_p':fnum((1+np.sum(np.abs(null)>=abs(rho)))/(1+len(null))) if null else None,
      'permutations':len(null),'cliff_threshold_log10':float(cliff_threshold),
      'closest_distance_decile':{'median_gap':fnum(np.median(delta[close])),
                                  'fraction_gap_at_least_threshold':fnum(np.mean(delta[close]>=cliff_threshold)),
                                  'n':int(close.sum())},
      'farthest_distance_decile':{'median_gap':fnum(np.median(delta[far])),
                                  'fraction_gap_at_least_threshold':fnum(np.mean(delta[far]>=cliff_threshold)),
                                  'n':int(far.sum())},
      'binned':bins,
      'scatter_sample':{'distance':np.round(d[chosen],6).tolist(),
                        'property_gap':np.round(delta[chosen],6).tolist()}}
    # Spectral dispersion per polymer; for interpreting prediction dispersion.
    rep_disp={str(g):float(np.sqrt(np.mean(np.mean((Z[groups==g]-cent[i])**2,axis=1))))
              for i,g in enumerate(u)}
    return result,rep_disp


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


def report_serialize(o):
    if isinstance(o,dict):return {str(k):report_serialize(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)):return [report_serialize(v) for v in o]
    if isinstance(o,np.ndarray):return report_serialize(o.tolist())
    if isinstance(o,(np.integer,)):return int(o)
    if isinstance(o,(np.floating,)):return fnum(o)
    if isinstance(o,float):return fnum(o)
    return o


def draw(report,first,output):
    plt.rcParams.update({'font.size':9.5,'axes.titlesize':11,'savefig.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(13.5,9.2),constrained_layout=True)
    summary=report['summary']
    # Panel a: exact MSE decomposition with uniform weighting per polymer.
    ax=axes[0,0]
    tags=['Random spectra','Unseen polymer']
    max_total=max(summary[p]['bias_squared_mean']['mean']+summary[p]['within_variance_mean']['mean'] for p in ['random','polymer_group'])
    for i,(p,lbl) in enumerate(zip(['random','polymer_group'],tags)):
        m=summary[p]
        b=m['bias_squared_mean']['mean'];v=m['within_variance_mean']['mean']
        ax.bar(i,b,color='#4779a9',width=.55,label='Polymer-level bias²' if i==0 else None)
        ax.bar(i,v,bottom=b,color='#dbaf70',width=.55,label='Within-polymer variance' if i==0 else None)
        ax.text(i,b+v+.025*max_total,f'{b/(b+v):.0%} bias',ha='center',fontsize=10)
    ax.set_ylim(0,max_total*1.18)
    ax.set_xticks(range(2),tags)
    ax.set_ylabel('Mean MSE (polymer-uniform, log₁₀ CO₂ squared)')
    ax.set_title('A | Why do unseen-polymer predictions fail?')
    ax.legend(fontsize=8,loc='upper left')
    # Panel b: one vertical whisker per polymer, highlighting the label-sharing stripes.
    ax=axes[0,1];d=first['groups']['polymer_group']
    y=d.y.to_numpy();pr=d.mean_pred.to_numpy();sd=d.within_sd.to_numpy();n=d.n.to_numpy()
    low=y<report['parameters']['low_y_threshold']
    ax.vlines(y,pr-sd,pr+sd,color='#cd976c',lw=.7,alpha=.48)
    ax.scatter(y[~low],pr[~low],s=13+2.2*np.sqrt(n[~low]),alpha=.65,
               c=COLORS['polymer_group'],edgecolors='none',label='Polymer mean ± within SD')
    if low.any():
        ax.scatter(y[low],pr[low],s=28+3*np.sqrt(n[low]),c='#a94f52',marker='D',
                   label=f'Low CO₂ (n={int(low.sum())} polymers)')
    limits=[float(min(np.min(y),np.min(pr-sd))),float(max(np.max(y),np.max(pr+sd)))]
    ax.plot(limits,limits,'k--',lw=.9,label='Ideal')
    ax.set(xlabel='Measured polymer log₁₀ CO₂',ylabel='Group-out mean prediction',
           title=f'B | Polymer-level bias and spectral instability (seed {first["seed"]})')
    ax.legend(fontsize=7.5,loc='upper left')
    # Panel c: pairwise spectral identity separation vs property differences.
    ax=axes[1,0];pair=report['pairwise_spectral_property']
    scat=pair['scatter_sample']
    ax.scatter(scat['distance'],scat['property_gap'],s=7,alpha=.12,c='#4e7aa3',rasterized=True)
    binned=pair['binned'];xx=np.array([z['d_median'] for z in binned]);mm=np.array([z['gap_median'] for z in binned]);
    lo=np.array([z['gap_p25'] for z in binned]);hi=np.array([z['gap_p75'] for z in binned])
    ax.plot(xx,mm,'o-',c='#bc6c4c',ms=4,lw=1.5,label='Decile median |Δ log₁₀ P|')
    ax.fill_between(xx,lo,hi,color='#bc6c4c',alpha=.18)
    ax.set(xlabel='Between-polymer FTIR centroid RMS distance (z-scored spectra)',
           ylabel='|Δ log₁₀ CO₂| between polymers',
           title=f'C | Does FTIR similarity imply property similarity? ρ={pair["pairwise_spearman_distance_vs_abs_CO2_gap"]:.3f}')
    ax.legend(fontsize=7.4,loc='upper left')
    # Panel d: group-held-out single-neighbor prediction errors for FTIR vs RDKit.
    ax=axes[1,1]
    choices=[('FTIR','FTIR_abs_gap'),('RDKit','RDKit_abs_gap'),('Random expectation','random_expected_abs_gap')]
    stats_source=report['neighbors']['matched_summary']
    existing=[(name,col) for name,col in choices if stats_source.get(col,{}).get('n_polymers',0)>0]
    labels=[];vals=[];cols=[]
    for name,col in existing:
        stats=stats_source[col]
        labels.append(name);vals.append(stats['mean']);cols.append(COLORS[name])
    ax.bar(np.arange(len(vals)),vals,color=cols,width=.55)
    for i,v in enumerate(vals):
        ax.text(i,v+max(.02,.03*max(vals)),f'{v:.2f}',ha='center',fontsize=10)
    ax.set_xticks(range(len(vals)),labels)
    ax.set_ylim(0,max(vals)*1.20 if vals else 1)
    ax.set_ylabel('Group-held-out nearest polymer |Δ log₁₀ CO₂|')
    paired_note='matched RDKit-valid polymers' if report['neighbors']['rdkit_matched_n'] else 'all polymers (RDKit unavailable)'
    ax.set_title('D | Group-held-out nearest-neighbor target gap')
    ax.text(.02,.96,f'Lower is better · {paired_note}',
            va='top',transform=ax.transAxes,fontsize=7.5,color='dimgray')
    fig.suptitle('4_latent_13b | Spectral identity vs property transfer | '
                 f'{report["target"]} | {report["cohort"]["n_polymers"]} polymers / '
                 f'{report["cohort"]["n_spectra"]} spectra',fontsize=13)
    fig.savefig(output,dpi=175)
    plt.close(fig)


def mean_sd(arr):
    a=np.asarray([v for v in arr if v is not None and np.isfinite(v)],dtype=float)
    return {'mean':fnum(np.mean(a)) if len(a) else None,
            'sd_across_seeds':fnum(np.std(a,ddof=1)) if len(a)>1 else 0.,
            'values_by_seed':[fnum(x) for x in a]}


def main():
    a=args_parse();root=Path(__file__).resolve().parent
    if a.self_test:
        tmp=Path(tempfile.mkdtemp(prefix='13b_identity_test_'))
        a.input_dir=str(synth_source(tmp));a.seeds=[40,42];a.folds=3
        a.iterations=40;a.bootstrap=100;a.permutations=75;a.pair_points=300
        a.out_dir=str(tmp/'test_outputs')
        print(f'[13b] Synthetic self-test, output: {a.out_dir}')
    base=locate_source(root,a.input_dir)
    out=Path(a.out_dir).expanduser().resolve() if a.out_dir else root/'4_latent_13b_outputs'
    out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('OMP_NUM_THREADS',str(a.threads))
    os.environ.setdefault('MKL_NUM_THREADS',str(a.threads))
    meta,link,raw_tab=cohort(base,a.target)
    X,grid=read_spectra(base,link,meta)
    if a.preprocess=='spectrum_zscore':X=row_zscore(X)
    ids=meta.Item.to_numpy();y=np.log10(meta[TARGETS[a.target]].to_numpy(float))
    groups=np.unique(ids)
    if len(groups)<a.folds:raise ValueError('Not enough groups for chosen folds')
    fps,fp_status=gen_rdkit_fps(raw_tab,groups,enabled=not a.no_rdkit)
    print(f'[13b] Bath data: {len(y)} FTIR spectra / {len(groups)} polymers; RDKit: {fp_status["status"]}')
    by_seed={};first=None;all_metrics={'random':[],'polymer_group':[]};all_neighbor={}
    for seed in tqdm(a.seeds,desc='Experiment seeds',unit='seed'):
        current={};neighbor_by_group={}
        for protocol in ('random','polymer_group'):
            oof=np.full(len(y),np.nan)
            audits=[]
            foldlist=list(cv_splits(ids,seed,a.folds,protocol))
            for fold,(tr,te) in enumerate(tqdm(foldlist,desc=f'{protocol} | {seed}',unit='fold',leave=False)):
                if protocol=='polymer_group' and np.intersect1d(ids[tr],ids[te]).size:
                    raise AssertionError('Polymer identity leakage in group fold')
                fit_seed=seed+fold*1001
                A,B,pca_dim=embed_fold(X[tr],X[te],a.ftir_dim,fit_seed)
                model=CatBoostRegressor(iterations=a.iterations,depth=a.depth,
                    learning_rate=a.learning_rate,l2_leaf_reg=a.l2,loss_function='RMSE',
                    thread_count=a.threads,random_seed=fit_seed,verbose=False,allow_writing_files=False)
                model.fit(A,y[tr]);oof[te]=np.asarray(model.predict(B),dtype=float)
                audits.append({'fold':fold,'n_train_spectra':len(tr),
                               'n_test_spectra':len(te),'n_test_polymers':len(np.unique(ids[te])),
                               'pca_dim':pca_dim})
                if protocol=='polymer_group':
                    tr_y={g:float(y[tr][ids[tr]==g][0]) for g in np.unique(ids[tr])}
                    te_y={g:float(y[te][ids[te]==g][0]) for g in np.unique(ids[te])}
                    ne=get_nearest(ids[tr],ids[te],A,B,tr_y,te_y,fps)
                    for g,entry in ne.items():
                        if str(g) in neighbor_by_group:raise AssertionError('Repeated test group')
                        neighbor_by_group[str(g)]=entry
            if not np.isfinite(oof).all():raise AssertionError(f'Incomplete OOF for {protocol}')
            current[protocol]={'prediction':oof,'metrics':score(y,oof,ids),
                               'polymers':per_polymer(y,oof,ids),'folds':audits}
            all_metrics[protocol].append(current[protocol]['metrics'])
        if len(neighbor_by_group)!=len(groups):raise AssertionError('Missing group in neighbors')
        by_seed[str(seed)]={'random':current['random']['metrics'],
                            'polymer_group':current['polymer_group']['metrics'],
                            'group_fold_counts':current['polymer_group']['folds']}
        for g,items in neighbor_by_group.items():
            all_neighbor.setdefault(g,[]).append(items)
        if first is None:
            first={'seed':seed,'groups':{p:current[p]['polymers'] for p in ('random','polymer_group')},
                   'neighbors':neighbor_by_group}
        print(f'[13b] seed {seed}: R² random={current["random"]["metrics"]["polymer_macro_R2"]:.3f}, '
              f'group={current["polymer_group"]["metrics"]["polymer_macro_R2"]:.3f}, '
              f'group bias-MSE fraction={current["polymer_group"]["metrics"]["bias_share_of_MSE"]:.3f}')
    sum_metrics={p:{k:mean_sd([row[k] for row in all_metrics[p]]) for k in all_metrics[p][0] if isinstance(all_metrics[p][0][k],(int,float))}
                 for p in all_metrics}
    # Group-fold neighbor comparison is evaluated across the same held-out polymer groups.
    nei_summary={}
    for col in ('FTIR_abs_gap','RDKit_abs_gap','random_expected_abs_gap',
                'FTIR_distance_fold_PCA','RDKit_tanimoto'):
        seed_values=[];all_groups=[]
        for s in range(len(a.seeds)):
            vals=[float(v[s][col]) for v in all_neighbor.values() if col in v[s]]
            if vals:seed_values.append(np.mean(vals))
        for group,entries in all_neighbor.items():
            for e in entries:
                if col in e:all_groups.append(float(e[col]))
        if all_groups:
            nei_summary[col]={**mean_sd(seed_values),'n_polymers':len({g for g in all_neighbor if col in all_neighbor[g][0]}),
                              'n_seed_group_records':len(all_groups),
                              'fraction_at_least_cliff_threshold':fnum(np.mean(np.asarray(all_groups)>=a.cliff_threshold))
                                  if col.endswith('_abs_gap') else None}
    paired_per_seed=[]
    if 'RDKit_abs_gap' in nei_summary:
        for s in range(len(a.seeds)):
            d=[(v[s]['FTIR_abs_gap'],v[s]['RDKit_abs_gap']) for v in all_neighbor.values()
               if 'RDKit_abs_gap' in v[s]]
            if d:
                d=np.asarray(d)
                paired_per_seed.append(float(np.mean(d[:,0]-d[:,1])))
        nei_summary['paired_FTIR_minus_RDKit_abs_gap']=mean_sd(paired_per_seed)
    # Matched-cohort comparison: if a polymer lacks a valid SMILES, comparing
    # FTIR(all groups) vs RDKit(valid groups) as if paired would be misleading.
    rdkit_matched=[g for g,rows in all_neighbor.items() if 'RDKit_abs_gap' in rows[0]]
    primary_groups=rdkit_matched if rdkit_matched else list(all_neighbor)
    matched_summary={}
    for col in ('FTIR_abs_gap','RDKit_abs_gap','random_expected_abs_gap'):
        samples=[]
        for s in range(len(a.seeds)):
            v=[float(all_neighbor[g][s][col]) for g in primary_groups if col in all_neighbor[g][s]]
            if v:samples.append(float(np.mean(v)))
        if samples:
            matched_summary[col]={**mean_sd(samples),
                'n_polymers':len([g for g in primary_groups if col in all_neighbor[g][0]]),
                'cohort':'RDKit-valid matched subset' if rdkit_matched else 'all polymers'}
    if rdkit_matched:
        paired=[]
        for s in range(len(a.seeds)):
            paired.append(float(np.mean([all_neighbor[g][s]['FTIR_abs_gap']-
                all_neighbor[g][s]['RDKit_abs_gap'] for g in rdkit_matched])))
        matched_summary['paired_FTIR_minus_RDKit_abs_gap']=mean_sd(paired)
    pair_audit,per_polymer_spread=cross_polymer_pair_audit(
        X,ids,y,a.permutations,a.pair_points,a.cliff_threshold,a.seeds[0]+130)
    first_groups=first['groups']
    group0=first_groups['polymer_group']
    disp=np.array([per_polymer_spread[group_id_string(g)] for g in group0.polymer])
    rep=group0.n.to_numpy()>1
    dispersion_cor=float(spearmanr(disp[rep],group0.loc[rep,'within_sd']).statistic) if rep.sum()>=4 else np.nan
    # Posthoc low-permeability diagnostic and contributions to total polymer-MSE.
    low=group0.y.to_numpy()<a.low_y_threshold
    low_diagnostic={'threshold_log10':a.low_y_threshold,'n_low_polymers':int(low.sum()),
                    'fraction_of_first_seed_group_macro_MSE_from_low':
                      fnum(group0.loc[low,'total_mse'].sum()/max(group0.total_mse.sum(),1e-15)),
                    'low_mean_bias2':fnum(group0.loc[low,'bias2'].mean()) if low.any() else None,
                    'other_mean_bias2':fnum(group0.loc[~low,'bias2'].mean()) if (~low).any() else None}
    bootstrap=first_seed_cluster_bootstrap(first_groups,first['neighbors'],a.bootstrap,a.seeds[0]+991)
    # Per-polymer records first seed only; all seeds retain compact aggregated metrics.
    rows=[]
    for _,v in group0.iterrows():
        entry={'Item':group_id_string(v['polymer']),'n_spectra':int(v['n']),
               'observed_log10':fnum(v['y']),'group_pred_mean':fnum(v['mean_pred']),
               'group_bias':fnum(v['bias']),'group_bias2':fnum(v['bias2']),
               'group_within_prediction_SD':fnum(v['within_sd']),
               'group_within_prediction_var':fnum(v['within_var']),
               'ftir_within_spectral_dispersion':fnum(per_polymer_spread[group_id_string(v['polymer'])]),
               **first['neighbors'].get(group_id_string(v['polymer']),{})}
        rows.append(entry)
    report={
      'stage':NAME,'target':a.target,'self_test':bool(a.self_test),
      'research_questions':[
          'How much of unseen-polymer MSE is shared polymer-level bias vs within-polymer prediction dispersion?',
          'Does FTIR spectral similarity correspond to CO2 similarity across distinct polymers?',
          'Do nearest unseen-polymer FTIR fingerprints transfer properties better than RDKit structural neighbors?'],
      'cohort':{'n_spectra':int(len(ids)),'n_polymers':int(len(groups)),
                'n_repeat_polymers':int((meta.groupby('Item').size()>1).sum()),
                'max_spectra_per_polymer':int(meta.groupby('Item').size().max()),
                'n_FTIR_grid':int(len(grid))},
      'sources':{'base':str(base),'Dataset_sha256':file_hash(base/'data/bath1709/Dataset.csv'),
                 'graphs_sha256':file_hash(base/'data/bath1709/graphs.csv')},
      'parameters':{'seeds':a.seeds,'folds':a.folds,'ftir_dim':a.ftir_dim,
                    'preprocess':a.preprocess,'catboost':{'iterations':a.iterations,
                    'depth':a.depth,'learning_rate':a.learning_rate,'l2':a.l2},
                    'threads':a.threads,'permutations':a.permutations,'bootstrap':a.bootstrap,
                    'cliff_threshold_log10':a.cliff_threshold,'low_y_threshold':a.low_y_threshold},
      'data_audit':{'same_Bath_source_and_group_definition_as_13a':True,
                     'all_groups_have_one_target_label':True,
                     'group_train_test_id_overlap':False,
                     'fold_local_PCA_and_scaler':True,
                     'RDKit_structure_metadata':fp_status,
                     'group_variance_separates_same_fitted_model_across_replicate_spectra':True},
      'summary':sum_metrics,'neighbors':{'summary':nei_summary,
          'matched_summary':matched_summary,'rdkit_matched_n':len(rdkit_matched)},
      'pairwise_spectral_property':pair_audit,
      'first_seed':{'seed':first['seed'],'n_polymer_records':len(rows),
                    'group_results':rows,
                    'within_spectral_distance_vs_prediction_SD_Spearman_replicated_polymers':fnum(dispersion_cor),
                    'low_property_diagnostic':low_diagnostic},
      'bootstrap_first_seed':bootstrap,
      'per_seed':by_seed,
      'interpretation_limits':[
        'A shared CO2 label is used for multiple FTIR spectra of the same polymer; within-polymer true property variance cannot be identified.',
        'For polymer_group CV, all spectra of a test polymer are predicted by one trained model; per-polymer bias² + within prediction variance is an exact MSE identity.',
        'For random row KFold, replicate spectra may be evaluated by different models; within prediction variance includes fold-model variability, not just spectral variability.',
        'Pairwise FTIR distances were calculated from spectrum-normalized all-cohort polymer centroids for descriptive analysis, without property labels; no independent validation of acquisition provenance.',
        'Pairwise correlations involve dependent pairs; polymer-label permutation gives a cohort-specific null, not causal evidence.',
        'Group CV nearest FTIR uses mean PCA embedding across all held-out spectra of each test polymer and no held-out target labels; it assumes multiple spectra are available.',
        'RDKit nearest-neighbor comparisons use valid structures only; do not interpret different sample-size bars as a paired benchmark without the matching-subset statistic.',
        'One dataset and repeated seeds are not independent external replications; first-seed group bootstrap intervals are exploratory.',
        'The original interpolation grid spans unlabeled source spectra; PCA, scaling, CatBoost fitting are strictly train-fold-only.',
        'Relative group-held-out R2 from this task must not be confused with other cohorts or FTIR reconstruction R2.'
      ]}
    png=out/f'{NAME}.png';json_path=out/f'{NAME}.json'
    draw(report,first,png)
    payload=json.dumps(report_serialize(report),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    nbytes=len(payload.encode('utf-8'))
    if nbytes>LIMIT_BYTES:
        png.unlink(missing_ok=True)
        raise RuntimeError(f'JSON size {nbytes/1e6:.2f}MB exceeds 10MB')
    json_path.write_text(payload,encoding='utf-8')
    print(f'[13b] Mean GROUP MSE components: bias={sum_metrics["polymer_group"]["bias_squared_mean"]["mean"]:.4f}, '
          f'within={sum_metrics["polymer_group"]["within_variance_mean"]["mean"]:.4f}')
    print(f'[13b] Cross-polymer FTIR distance vs |property gap| Spearman ρ={pair_audit["pairwise_spearman_distance_vs_abs_CO2_gap"]:.4f}')
    print(f'[13b] PNG: {png}')
    print(f'[13b] JSON: {json_path} ({nbytes/1e6:.3f} MB)')
    if a.self_test:
        assert len(rows)==40 and len(a.seeds)==2, 'Unexpected synthetic cohort'
        assert png.is_file() and json_path.is_file()
        assert abs(sum_metrics['polymer_group']['bias_squared_mean']['mean']+
                   sum_metrics['polymer_group']['within_variance_mean']['mean']-
                   sum_metrics['polymer_group']['polymer_uniform_MSE']['mean'])<1e-5
        print('[13b] SELF-TEST PASSED (synthetic data, not research results)')


if __name__=='__main__':
    main()
