#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_14d | Test B: CO2-relevant FTIR windows under unseen-polymer CV.

QUESTION
  Which FTIR wavenumber intervals contribute *incremental* predictive
  information about CO2 permeability for polymer identities never seen in
  training? Are apparent improvements concentrated in a few polymers or
  chemical-motif subgroups?

STRICT EVALUATION
  - Exactly the Bath cohort, spectral interpolation, group folds, train-fold
    PCA+StandardScaler and CatBoost settings used by 13b/14c. Imports 13b.
  - For each predefined window w, two models get the SAME total feature budget:
        complement PCA(24)          -> CatBoost   [NO window]
        complement PCA(20) +
        window PCA(4)                -> CatBoost   [WITH window]
    The first 20 complement components are sliced from the SAME fitted
    complement PCA(24), making the compression comparison well controlled.
  - GroupKFold on polymer Item, 5 folds, with repeated seeded partitions.
  - Primary unit: polymer-uniform R2 computed after mean-pooling repeated FTIR
    predictions of each polymer. Also calculate spectrum-level scores.
  - A full FTIR PCA(24)->CatBoost model is the 13b-style reference.
  - Cluster bootstrap resamples *polymer IDs*, not individual spectra, and
    retains paired complement/augmented predictions across CV seeds.
  - Assess influence of top-3 helpful polymers; optionally stratify by
    non-exclusive RDKit SMILES motif flags (NOT true chemical family labels).

INTERPRETATION GUARDS
  Positive delta R2 means conditional prediction improvement *under this
  fixed PCA dimensionality and CatBoost protocol*, not causal band importance.
  The two inputs have different PCA allocations, so a positive increment can
  also reflect feature-compression effects. Repeated seeds and bootstrap do
  not constitute independent external validation. Many windows are screened;
  per-window CIs are exploratory and not multiple-testing adjusted.
  A window can be spectrally reconstructable yet have no CO2 prediction gain.
  Do not infer diffusivity D or solubility S separately from permeability P.

REQUIRES next to this script:
  4_latent_13b_identity_property_gap_audit.py
INPUT Bath paths (identical to 13b):
  2_spec_stage1_reproduction/data/bath1709/{Dataset.csv,graphs.csv}
  2_spec_stage1_reproduction/sources/ftir_prior/data/<spectrum_id>.csv

RUN from polybench2026 root:
  python 4_latent_14d_property_relevant_ftir_windows.py --target CO2 --threads 4
  python 4_latent_14d_property_relevant_ftir_windows.py --seeds 40 42 123 --threads 4
  python 4_latent_14d_property_relevant_ftir_windows.py --self-test

ONE 4-panel PNG + ONE JSON (<10 MB) in 4_latent_14d_outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score
from tqdm.auto import tqdm

NAME = '4_latent_14d_property_relevant_ftir_windows'
LIMIT_BYTES = 10_000_000
COLORS = {'baseline':'#4779a9', 'augmented':'#308e85', 'negative':'#c57d57',
          'neutral':'#89939c', 'purple':'#8b79a9', 'ink':'#273948'}
DEFAULT_WINDOWS = [
    (650,900), (900,1200), (1200,1500), (1500,1800),
    (1800,2200), (2200,2500), (2500,2800), (2800,3100),
    (3100,3600), (3600,4000),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir',type=str,default=None,help='Same Bath source root as 13b')
    p.add_argument('--out-dir',type=str,default=None)
    p.add_argument('--target',choices=['CO2','H2','He','N2','O2','CH4'],default='CO2')
    p.add_argument('--seeds',type=int,nargs='+',default=[40,42,123,2025,2026],
                   help='Same five seeds as 13b/14c; use --seeds 40 42 123 for a quicker pilot')
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--ftir-dim',type=int,default=24,
                   help='TOTAL fixed number of PCA dimensions for both compared models')
    p.add_argument('--window-dim',type=int,default=4,
                   help='Dimensions allocated to window from the total feature budget')
    p.add_argument('--windows',type=str,default=None,
                   help='Optional comma-separated windows, e.g. 900:1200,1500:1800,2800:3100')
    p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw')
    p.add_argument('--iterations',type=int,default=400)
    p.add_argument('--depth',type=int,default=6)
    p.add_argument('--learning-rate',type=float,default=.05)
    p.add_argument('--l2',type=float,default=5.0)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--bootstrap',type=int,default=1000,
                   help='Paired cluster bootstrap draws over distinct polymer IDs; 0 disables CI')
    p.add_argument('--bootstrap-seed',type=int,default=20261404)
    p.add_argument('--min-motif-polymers',type=int,default=6)
    p.add_argument('--no-rdkit',action='store_true',help='Skip optional chemical motif stratification')
    p.add_argument('--self-test',action='store_true',help='Synthetic cohort test only; does not test hypotheses')
    a=p.parse_args()
    if (a.folds<2 or a.ftir_dim<3 or not (1<=a.window_dim<a.ftir_dim) or
            a.iterations<1 or a.threads<1 or a.bootstrap<0 or a.min_motif_polymers<2 or
            not a.seeds or len(set(a.seeds))!=len(a.seeds)):
        p.error('Invalid folds/dimensions/iterations/bootstrap/threads/seeds')
    if a.windows:
        wins=[]
        try:
            for token in a.windows.split(','):
                lo,hi=[int(z) for z in token.strip().split(':')]
                if not (0<lo<hi): raise ValueError(token)
                wins.append((lo,hi))
        except ValueError as exc:
            p.error(f'Invalid --windows specification: {exc}')
        if len(set(wins))!=len(wins): p.error('Repeated --windows are not allowed')
    else:
        wins=DEFAULT_WINDOWS
    a.window_ranges=wins
    return a


def import_13b(root):
    path=root/'4_latent_13b_identity_property_gap_audit.py'
    if not path.is_file():
        raise FileNotFoundError(f'Missing reference {path}; put 13b and 14d in polybench2026 root')
    spec=importlib.util.spec_from_file_location('latent_13b_for_14d',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ('cohort','read_spectra','locate_source','row_zscore','cv_splits',
                 'embed_fold','synth_source','file_hash','TARGETS'):
        if not hasattr(mod,attr):
            raise AttributeError(f'13b version has no {attr}; provide original 13b script')
    return mod,path


def fnum(v,n=6):
    if v is None:return None
    v=float(v)
    return round(v,n) if np.isfinite(v) else None


def sanitize(o):
    if isinstance(o,dict):return {str(k):sanitize(v) for k,v in o.items()}
    if isinstance(o,(tuple,list)):return [sanitize(z) for z in o]
    if isinstance(o,np.ndarray):return sanitize(o.tolist())
    if isinstance(o,(np.integer,)):return int(o)
    if isinstance(o,(np.bool_,)):return bool(o)
    if isinstance(o,(np.floating,float)):return fnum(o)
    return o


def make_windows(grid,ranges,dim,windim):
    windows=[]
    for lo,hi in ranges:
        # upper bound inclusive only for final window makes no practical difference
        mask=(grid>=lo)&(grid<hi)
        complement=~mask
        count=int(mask.sum())
        if count<windim or int(complement.sum())<dim:
            print(f'[14d] SKIP {lo}-{hi} cm^-1: {count} grid points, '
                  f'need >= {windim} in window and >= {dim} outside')
            continue
        windows.append({'key':f'{lo}-{hi}','lo':lo,'hi':hi,
                        'label':f'{lo}–{hi}', 'n_points':count,
                        'mask':mask,'other':complement})
    if len(windows)<2:
        raise ValueError('Need >=2 valid windows. Check input grid and --windows.')
    return windows


def polymer_index(groups,y):
    ids,inv,counts=np.unique(groups,return_inverse=True,return_counts=True)
    n=len(ids)
    yy=np.bincount(inv,weights=y,minlength=n)/counts
    if np.max(np.abs(y-yy[inv]))>1e-8:
        raise AssertionError('Distinct replicates of one polymer have different property targets')
    return ids,inv,counts,yy


def pooling(pred,inv,counts):
    return np.bincount(inv,weights=pred,minlength=len(counts))/counts


def model_fit_predict(xtrain,xtest,ytrain,seed,args):
    model=CatBoostRegressor(iterations=args.iterations,depth=args.depth,
        learning_rate=args.learning_rate,l2_leaf_reg=args.l2,
        loss_function='RMSE',thread_count=args.threads,
        random_seed=int(seed),verbose=False,allow_writing_files=False)
    model.fit(np.asarray(xtrain,dtype=np.float32),ytrain)
    return np.asarray(model.predict(np.asarray(xtest,dtype=np.float32)),dtype=float).reshape(-1)


def metric(y,pr):
    return {'R2':fnum(r2_score(y,pr)),
            'MSE':fnum(np.mean((pr-y)**2)),
            'MAE':fnum(np.mean(np.abs(pr-y)))}


def one_seed(ref,X,y,groups,windows,a,seed,inv,counts,y_poly):
    """Run all windows within one polymer-disjoint set of folds."""
    result={'full':np.full(len(y),np.nan)}
    for w in windows:
        result[w['key']]={'without':np.full(len(y),np.nan),
                          'with':np.full(len(y),np.nan)}
    folds=list(ref.cv_splits(groups,seed,a.folds,'polymer_group'))
    coverage=np.zeros(len(y),dtype=int)
    for fold,(tr,te) in enumerate(tqdm(folds,desc=f'GroupKFold seed {seed}',unit='fold',leave=False)):
        tr,te=np.asarray(tr,dtype=int),np.asarray(te,dtype=int)
        if np.intersect1d(groups[tr],groups[te]).size:
            raise AssertionError('Polymer leakage in a GroupKFold partition')
        coverage[te]+=1
        fixed_seed=int(seed+1001*fold)
        A,B,k=ref.embed_fold(X[tr],X[te],a.ftir_dim,fixed_seed)
        if k!=a.ftir_dim:
            raise ValueError(f'Full PCA returned {k}, expected {a.ftir_dim}')
        result['full'][te]=model_fit_predict(A,B,y[tr],fixed_seed,a)
        for w in windows:
            key=w['key']; cm=w['other'];wm=w['mask']
            # Fit ONE complement PCA to 24 dimensions, reused in both models.
            Ctr,Cte,kc=ref.embed_fold(X[tr][:,cm],X[te][:,cm],a.ftir_dim,fixed_seed)
            Wtr,Wte,kw=ref.embed_fold(X[tr][:,wm],X[te][:,wm],a.window_dim,fixed_seed)
            if kc!=a.ftir_dim or kw!=a.window_dim:
                raise AssertionError(f'PCA dimensions inconsistent at {key}: {kc}/{kw}')
            # Equal feature counts across BOTH models, with paired CatBoost seeds.
            Xtr_aug=np.column_stack([Ctr[:,:a.ftir_dim-a.window_dim],Wtr])
            Xte_aug=np.column_stack([Cte[:,:a.ftir_dim-a.window_dim],Wte])
            if not (Ctr.shape[1]==Xtr_aug.shape[1]==a.ftir_dim):
                raise AssertionError('Unequal feature budgets')
            result[key]['without'][te]=model_fit_predict(Ctr,Cte,y[tr],fixed_seed,a)
            result[key]['with'][te]=model_fit_predict(Xtr_aug,Xte_aug,y[tr],fixed_seed,a)
    if not np.all(coverage==1):raise AssertionError('Each FTIR must have exactly one OOF prediction')
    for key,value in result.items():
        items=[value] if key=='full' else [value['without'],value['with']]
        if not all(np.isfinite(z).all() for z in items):
            raise AssertionError(f'Missing OOF prediction for {key}')
    full_poly=pooling(result['full'],inv,counts)
    summary={'seed':int(seed),'full_reference':{'polymer':metric(y_poly,full_poly),
                                               'spectrum':metric(y,result['full'])},
             'windows':{}}
    polypreds={'full':full_poly,'windows':{}}
    for w in windows:
        key=w['key'];z=result[key]
        prb=pooling(z['without'],inv,counts)
        pra=pooling(z['with'],inv,counts)
        mb=metric(y_poly,prb);ma=metric(y_poly,pra)
        sb=metric(y,z['without']);sa=metric(y,z['with'])
        summary['windows'][key]={'polymer':{'without':mb,'with':ma,
                                        'delta_R2':fnum(ma['R2']-mb['R2']),
                                        'delta_MSE':fnum(mb['MSE']-ma['MSE'])},
                                 'spectrum':{'without':sb,'with':sa,
                                             'delta_R2':fnum(sa['R2']-sb['R2']),
                                             'delta_MSE':fnum(sb['MSE']-sa['MSE'])}}
        polypreds['windows'][key]={'without':prb,'with':pra}
    return summary,polypreds


def bootstrap_paired(y_poly,base,aug,nboot,seed):
    """Cluster/bootstrap IDs, pairing both model variants and ALL CV seeds.

    base/aug shape [n_seeds, n_unique_polymers]. The average delta across
    repeated CV seeds is the reported target. Polymer resampling does not
    re-fit models; interval is conditional on trained OOF models.
    """
    if nboot<=0:return None
    n=len(y_poly);rng=np.random.default_rng(seed)
    # Limit peak temporary array size while remaining fast on CPU.
    draws=np.empty((nboot,2),dtype=float)
    for start in range(0,nboot,150):
        stop=min(start+150,nboot)
        sampled=rng.integers(0,n,size=(stop-start,n))
        yy=y_poly[sampled]  # [B,N]
        tss=np.mean((yy-yy.mean(axis=1,keepdims=True))**2,axis=1)
        bb=np.mean((base[:,sampled]-yy[None,:,:])**2,axis=2).mean(axis=0)
        aa=np.mean((aug[:,sampled]-yy[None,:,:])**2,axis=2).mean(axis=0)
        draws[start:stop,0]=(bb-aa)/np.maximum(tss,1e-14)
        draws[start:stop,1]=bb-aa
    return {'delta_R2_polymer_CI95':[fnum(z) for z in np.quantile(draws[:,0],[.025,.975])],
            'delta_MSE_polymer_CI95':[fnum(z) for z in np.quantile(draws[:,1],[.025,.975])],
            'positive_delta_R2_bootstrap_fraction':fnum(np.mean(draws[:,0]>0)),
            'method':'polymer-cluster resampling of paired OOF predictions across fixed CV seeds; exploratory'}


def motif_flags(raw,uniq_groups,disable=False,min_size=6):
    status={'enabled':not disable,'method':'RDKit SMARTS on polymer SMILES; overlapping motif flags, NOT chemical families',
            'min_polymer_count':int(min_size)}
    if disable:
        status['reason']='disabled by --no-rdkit';return {},status
    if not {'SMILES','Item'}.issubset(raw.columns):
        status['reason']='SMILES/Item column absent';return {},status
    try:
        from rdkit import Chem
    except ImportError:
        status['reason']='RDKit unavailable';return {},status
    patterns={
        'Aromatic':'a',
        'Carbonyl':'[CX3]=[OX1]',
        'Ether':'[OD2]([#6])[#6]',
        'N-containing':'[#7]',
        'Fluorinated':'[#9]',
        'S-containing':'[#16]',
    }
    queries={name:Chem.MolFromSmarts(s) for name,s in patterns.items()}
    index=raw.drop_duplicates('Item').set_index('Item')
    flags={name:np.zeros(len(uniq_groups),dtype=bool) for name in patterns}
    n_valid=0
    for i,g in enumerate(uniq_groups):
        if g not in index.index:continue
        smi=index.loc[g,'SMILES']
        if pd.isna(smi):continue
        mol=Chem.MolFromSmiles(str(smi))
        if mol is None:continue
        n_valid+=1
        for name,q in queries.items():
            flags[name][i]=bool(mol.HasSubstructMatch(q))
    status['n_parseable_polymer_SMILES']=n_valid
    flags={name:val for name,val in flags.items() if int(val.sum())>=min_size}
    status['motifs_kept']={name:int(v.sum()) for name,v in flags.items()}
    status['reason']='ok' if flags else 'No motif with enough polymer support'
    return flags,status


def stratified_stats(y_poly,by_poly_gain,motifs):
    out={}
    for label,mask in motifs.items():
        idx=np.flatnonzero(mask)
        if not len(idx):continue
        d=by_poly_gain[idx]
        out[label]={'n_polymers':len(idx),
                    'mean_delta_MSE':fnum(d.mean()),
                    'positive_polymer_fraction':fnum(np.mean(d>0))}
    # Disjoint permeability quantiles (descriptive, not leakage into CV).
    quantiles=np.quantile(y_poly,[1/3,2/3])
    for label,mask in [('Low P',y_poly<=quantiles[0]),
                       ('Middle P',(y_poly>quantiles[0])&(y_poly<=quantiles[1])),
                       ('High P',y_poly>quantiles[1])]:
        if mask.sum():
            d=by_poly_gain[mask]
            out[label]={'n_polymers':int(mask.sum()),
                        'mean_delta_MSE':fnum(d.mean()),
                        'positive_polymer_fraction':fnum(np.mean(d>0))}
    return out


def summarize(windows,seeds,seed_results,pred_by_seed,uniq_groups,y_poly,motifs,nboot,bootseed):
    out={}; S=len(seeds)
    all_seed_full=[z['full_reference']['polymer']['R2'] for z in seed_results]
    ref_full={'polymer_R2_mean':fnum(np.mean(all_seed_full)),
              'polymer_R2_by_seed':dict(zip(map(str,seeds),map(fnum,all_seed_full))),
              'spectrum_R2_by_seed':dict(zip(map(str,seeds),
                     [z['full_reference']['spectrum']['R2'] for z in seed_results]))}
    for j,w in enumerate(windows):
        key=w['key']
        bas=np.stack([entry['windows'][key]['without'] for entry in pred_by_seed])
        aug=np.stack([entry['windows'][key]['with'] for entry in pred_by_seed])
        delta_by_seed=np.array([entry['windows'][key]['polymer']['delta_R2'] for entry in seed_results])
        without_r2=np.array([entry['windows'][key]['polymer']['without']['R2'] for entry in seed_results])
        with_r2=np.array([entry['windows'][key]['polymer']['with']['R2'] for entry in seed_results])
        spectrum_delta=np.array([entry['windows'][key]['spectrum']['delta_R2'] for entry in seed_results])
        gain_poly=np.mean((bas-y_poly[None,:])**2-(aug-y_poly[None,:])**2,axis=0)
        positive=np.maximum(0,gain_poly)
        greatest=np.argsort(gain_poly)[::-1]
        top_three=greatest[:3]
        total_positive=float(positive.sum())
        top3_share=(float(positive[top_three].sum())/total_positive
                    if total_positive>1e-14 else None)
        keep=np.ones(len(uniq_groups),bool);keep[top_three]=False
        excl=[]
        if keep.sum()>=3 and np.var(y_poly[keep])>1e-12:
            for seed_i in range(S):
                excl.append(float(r2_score(y_poly[keep],aug[seed_i,keep])-
                                  r2_score(y_poly[keep],bas[seed_i,keep])))
        bootstrap=bootstrap_paired(y_poly,bas,aug,nboot,bootseed+1009*j)
        out[key]={
            'range_cm_inverse':[w['lo'],w['hi']],
            'grid_points':w['n_points'],
            'description':'complement-only and augmented variants have equal total PCA capacity; augmented reallocates window_dim components from complement to selected band',
            'polymer_macro':{
                'without_R2_mean':fnum(without_r2.mean()),
                'with_R2_mean':fnum(with_r2.mean()),
                'delta_R2_mean':fnum(delta_by_seed.mean()),
                'delta_R2_sd_across_CV_seeds':fnum(delta_by_seed.std(ddof=1)) if S>1 else 0.0,
                'delta_R2_by_seed':dict(zip(map(str,seeds),map(fnum,delta_by_seed))),
                'delta_R2_positive_seed_fraction':fnum(np.mean(delta_by_seed>0)),
                'delta_MSE_mean':fnum(gain_poly.mean()),
                'bootstrap':bootstrap,
                'without_R2_by_seed':dict(zip(map(str,seeds),map(fnum,without_r2))),
                'with_R2_by_seed':dict(zip(map(str,seeds),map(fnum,with_r2)))},
            'spectrum_weighted':{'delta_R2_mean':fnum(spectrum_delta.mean()),
                                 'delta_R2_by_seed':dict(zip(map(str,seeds),map(fnum,spectrum_delta)))},
            'polymer_influence':{
                'n_polymers_improved':int(np.sum(gain_poly>0)),
                'fraction_polymers_improved':fnum(np.mean(gain_poly>0)),
                'top3_positive_MSE_gain_share':fnum(top3_share),
                'delta_R2_excluding_top3_positive_polymer_mean':fnum(np.mean(excl)) if excl else None,
                'top_helpful_polymers':[
                    {'Item':str(uniq_groups[k]),'log10_P':fnum(y_poly[k]),
                     'delta_MSE':fnum(gain_poly[k])} for k in greatest[:5]],
                'top_harmed_polymers':[
                    {'Item':str(uniq_groups[k]),'log10_P':fnum(y_poly[k]),
                     'delta_MSE':fnum(gain_poly[k])} for k in greatest[-5:][::-1]]},
            'stratified_delta_MSE':stratified_stats(y_poly,gain_poly,motifs),
        }
        # Keep per-polymer values for plotting only the top windows, below.
        out[key]['_plot_gain']=gain_poly
    ranking=sorted(out,key=lambda k:out[k]['polymer_macro']['delta_R2_mean'],reverse=True)
    return out,ranking,ref_full


def style(ax):
    for spine in ('top','right'):ax.spines[spine].set_visible(False)
    ax.tick_params(axis='both',length=3,width=.7)
    ax.grid(axis='x',alpha=.13,lw=.6)
    ax.set_axisbelow(True)


def draw(report,results,rank,windows,seeds,groups,y_poly,motifs,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.3,'axes.titlesize':10.8,
                         'axes.labelsize':9.5,'xtick.labelsize':8.2,
                         'ytick.labelsize':8.2,'axes.linewidth':.8,
                         'savefig.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(13.5,9.2),constrained_layout=True)
    # A: Report all windows, regardless of sign. Exploratory bootstrap intervals.
    ax=axes[0,0]
    ordered=list(reversed(rank)); yy=np.arange(len(ordered))
    vals=np.array([results[k]['polymer_macro']['delta_R2_mean'] for k in ordered])
    col=[COLORS['augmented'] if v>0 else COLORS['negative'] for v in vals]
    ax.barh(yy,vals,height=.69,color=col,alpha=.85)
    for i,key in enumerate(ordered):
        b=results[key]['polymer_macro']['bootstrap']
        if b:
            lo,hi=b['delta_R2_polymer_CI95']
            ax.plot([lo,hi],[i,i],color=COLORS['ink'],lw=.9,alpha=.75,zorder=4)
            ax.plot([lo,lo],[i-.12,i+.12],color=COLORS['ink'],lw=.8)
            ax.plot([hi,hi],[i-.12,i+.12],color=COLORS['ink'],lw=.8)
    ax.set_yticks(yy,[k+' cm⁻¹' for k in ordered])
    ax.axvline(0,color=COLORS['ink'],ls='--',lw=.9,alpha=.75)
    ax.set_xlabel('Δ R², polymer-uniform (window included − excluded)')
    ax.set_title(f'A | Conditional band gain at fixed {report["parameters"]["ftir_dim"]}-D capacity')
    style(ax)
    # B: Fixed CV-seed variability in same order as A, seeds not external replications.
    ax=axes[0,1]
    heat=np.array([[results[k]['polymer_macro']['delta_R2_by_seed'][str(s)] for s in seeds] for k in ordered])
    vmax=max(.04,float(np.nanquantile(np.abs(heat),.93)))
    im=ax.imshow(heat,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax))
    ax.set_yticks(np.arange(len(ordered)),[k+' cm⁻¹' for k in ordered])
    ax.set_xticks(np.arange(len(seeds)),[str(s) for s in seeds])
    ax.set_xlabel('GroupKFold seed (not independent datasets)')
    ax.set_title('B | Cross-partition direction stability')
    for i in range(len(ordered)):
        for j in range(len(seeds)):
            if len(ordered)*len(seeds)<=75:
                ax.text(j,i,f'{heat[i,j]:+.2f}',ha='center',va='center',
                        fontsize=7.2,color='white' if abs(heat[i,j])>.54*vmax else '#263746')
    bar=fig.colorbar(im,ax=ax,shrink=.75,pad=.025)
    bar.set_label('Δ R²',rotation=90)
    # C: Which individual polymers drive the best window? Sign matters.
    ax=axes[1,0];top=rank[0]
    gain=results[top]['_plot_gain']
    pos=gain>0
    ax.scatter(y_poly[~pos],gain[~pos],s=21,color=COLORS['negative'],alpha=.78,
               edgecolors='none',label='Prediction worsened')
    ax.scatter(y_poly[pos],gain[pos],s=21,color=COLORS['augmented'],alpha=.78,
               edgecolors='none',label='Prediction improved')
    ax.axhline(0,color=COLORS['ink'],ls='--',lw=.8)
    highest=np.argsort(gain)[-3:]
    for k in highest:
        ax.annotate(str(groups[k]),(y_poly[k],gain[k]),xytext=(5,5),
                    textcoords='offset points',fontsize=7.2,color=COLORS['ink'])
    influence=results[top]['polymer_influence']
    share=influence['top3_positive_MSE_gain_share']
    msg=f'Top 3 gain share = {share:.0%}' if share is not None else 'No positive net contributors'
    ax.text(.015,.98,f'{sum(pos)}/{len(pos)} polymers benefit; {msg}',
            ha='left',va='top',transform=ax.transAxes,fontsize=8.0,color=COLORS['ink'],
            bbox={'facecolor':'white','edgecolor':'none','alpha':.78,'pad':2})
    ax.set(xlabel='True polymer log₁₀ CO₂ permeability',
           ylabel='MSE(without) − MSE(with), mean over seeds',
           title=f'C | Polymer-level heterogeneity | top: {top} cm⁻¹')
    ax.legend(frameon=False,fontsize=7.6,loc='lower right')
    style(ax)
    # D: Chemical motif stratification is conditional subset diagnosis, not group-held-out by motif.
    ax=axes[1,1]
    valid=[k for k,v in motifs.items() if int(v.sum())>=report['parameters']['min_motif_polymers']]
    if valid:
        leaders=rank[:min(4,len(rank))]
        m=np.array([[results[k]['stratified_delta_MSE'][name]['mean_delta_MSE']
                     for k in leaders] for name in valid])
        mv=max(.001,float(np.nanquantile(np.abs(m),.93)))
        im=ax.imshow(m,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-mv,vcenter=0,vmax=mv))
        ax.set_xticks(np.arange(len(leaders)),[k+'\ncm⁻¹' for k in leaders])
        ax.set_yticks(np.arange(len(valid)),[f'{name} (n={int(motifs[name].sum())})' for name in valid])
        for i in range(len(valid)):
            for j in range(len(leaders)):
                ax.text(j,i,f'{m[i,j]:+.3f}',ha='center',va='center',fontsize=7.7,
                        color='white' if abs(m[i,j])>.6*mv else '#273948')
        bar=fig.colorbar(im,ax=ax,shrink=.75,pad=.025)
        bar.set_label('Δ polymer MSE (positive = better)',rotation=90)
        ax.set_title('D | Motif-subgroup gain (overlapping SMARTS tags)')
        ax.set_xlabel('Top-ranked windows (whole cohort ranking)')
    else:
        ax.set_axis_off()
        ax.text(.06,.68,'SMILES motif subgroup audit unavailable',transform=ax.transAxes,
                fontsize=11,color=COLORS['ink'])
        ax.text(.06,.49,report['motif_status']['reason'],transform=ax.transAxes,
                fontsize=9,color=COLORS['neutral'])
        ax.text(.06,.29,'Polymer influence and logP strata remain in JSON.',
                transform=ax.transAxes,fontsize=9,color=COLORS['neutral'])
    fig.suptitle(f'4_latent_14d | CO₂-relevant FTIR windows under unseen-polymer GroupKFold'
                 f' | {report["cohort"]["n_polymers"]} polymers, '
                 f'{report["cohort"]["n_spectra"]} spectra',
                 fontsize=12.5,fontweight='semibold')
    fig.savefig(path,dpi=175)
    plt.close(fig)


def main():
    a=parse_args();root=Path(__file__).resolve().parent
    ref,refpath=import_13b(root)
    tmp=None
    if a.self_test:
        tmp=tempfile.TemporaryDirectory(prefix='latent14d_synthetic_')
        a.input_dir=str(ref.synth_source(Path(tmp.name)))
        if a.out_dir is None:a.out_dir=str(Path(tmp.name)/'4_latent_14d_outputs')
        a.seeds=[40,42];a.folds=3;a.iterations=35
        a.ftir_dim=12;a.window_dim=3;a.bootstrap=80
        a.window_ranges=[(900,1200),(1500,1800),(2800,3100)]
        print('[14d] SYNTHETIC self-test only; metrics are NOT scientific results')
    os.environ.setdefault('OMP_NUM_THREADS',str(a.threads))
    os.environ.setdefault('MKL_NUM_THREADS',str(a.threads))
    base=ref.locate_source(root,a.input_dir)
    out=Path(a.out_dir).expanduser().resolve() if a.out_dir else root/'4_latent_14d_outputs'
    out.mkdir(parents=True,exist_ok=True)
    meta,link,raw=ref.cohort(base,a.target)
    X,grid=ref.read_spectra(base,link,meta)
    if a.preprocess=='spectrum_zscore':X=ref.row_zscore(X)
    groups=meta.Item.to_numpy()
    y=np.log10(meta[ref.TARGETS[a.target]].to_numpy(dtype=float))
    uniq,inv,counts,y_poly=polymer_index(groups,y)
    if len(uniq)<a.folds or len(y_poly)<10:raise ValueError('Too few polymers for CV')
    windows=make_windows(grid,a.window_ranges,a.ftir_dim,a.window_dim)
    motifs,motif_status=motif_flags(raw,uniq,a.no_rdkit,a.min_motif_polymers)
    print(f'[14d] {len(y)} spectra / {len(uniq)} polymers; {len(windows)} windows; '
          f'{len(a.seeds)} seeds x {a.folds} group folds')
    print(f'[14d] Reference: full FTIR PCA{a.ftir_dim}; '
          f'conditional: complement PCA{a.ftir_dim} vs '
          f'complement PCA{a.ftir_dim-a.window_dim} + window PCA{a.window_dim}')
    print(f'[14d] RDKit subgroup audit: {motif_status["reason"]}')
    per_seed=[];preds=[]
    for seed in tqdm(a.seeds,desc='14d CV seeds',unit='seed'):
        sr,pp=one_seed(ref,X,y,groups,windows,a,seed,inv,counts,y_poly)
        per_seed.append(sr);preds.append(pp)
        b=sr['full_reference']['polymer']['R2']
        best=max(windows,key=lambda z:sr['windows'][z['key']]['polymer']['delta_R2'])
        print(f'[14d] seed {seed}: full-FTIR polymer-R2={b:+.3f}; '
              f'max window ΔR2 = {best["key"]} '
              f'{sr["windows"][best["key"]]["polymer"]["delta_R2"]:+.3f}')
    results,rank,ref_full=summarize(windows,a.seeds,per_seed,preds,uniq,y_poly,
                                    motifs,a.bootstrap,a.bootstrap_seed)
    data_hash={'Dataset_csv_SHA256':ref.file_hash(base/'data/bath1709/Dataset.csv'),
               'graphs_csv_SHA256':ref.file_hash(base/'data/bath1709/graphs.csv'),
               '13b_reference_SHA256':ref.file_hash(refpath)}
    report={
        'experiment':NAME,'target':a.target,'target_transform':'log10(positive permeability)',
        'question':'Predictive value of FTIR windows after conditioning on remaining wavenumbers under unseen-polymer CV',
        'cohort':{'n_spectra':int(len(y)),'n_polymers':int(len(uniq)),
                  'spectrum_grid_cm_inverse':[fnum(grid.min()),fnum(grid.max())],
                  'spectrum_grid_points':int(len(grid)),
                  'replicates_per_polymer':[int(counts.min()),fnum(np.median(counts)),int(counts.max())]},
        'parameters':{'seeds':a.seeds,'folds':a.folds,'ftir_dim':a.ftir_dim,'window_dim':a.window_dim,
                      'preprocess':a.preprocess,'iterations':a.iterations,'depth':a.depth,
                      'learning_rate':a.learning_rate,'l2_leaf_reg':a.l2,'threads':a.threads,
                      'bootstrap':a.bootstrap,'bootstrap_seed':a.bootstrap_seed,
                      'min_motif_polymers':a.min_motif_polymers,'self_test':bool(a.self_test),
                      'PCA_and_scaler_fold_local':True,'polymer_group_disjoint':True,
                      'matched_CatBoost_feature_dimensionality':True},
        'provenance':{'source_base':str(base),'reference_script':refpath.name,**data_hash},
        'motif_status':motif_status,'reference_full_FTIR':ref_full,
        'ranking_by_mean_delta_polymer_R2':rank,
        'windows':{},
        'seedwise_fold_averaged_predictions':None,
        'caveats':[
            'GroupKFold disjoins polymer identities, never repeated FTIR spectra of the same polymer across train/test.',
            'The polymer-uniform R2 averages FTIR model predictions per held-out polymer before scoring. Spectrum-weighted R2 is secondary.',
            'The complement-only and augmented models use identical total PCA feature counts. The 20/4 reallocation changes PCA compression and is not a causality test.',
            'PCA/scaler are fitted only on training fold; FTIR wavelength grid and predefined windows are label-blind.',
            'Motif flags are overlapping SMILES SMARTS tags, not chemical polymer families; subset diagnostics do NOT hold out those motifs in training.',
            'Intervals are chosen before looking at CO2 results. Ranking/selecting the best observed window on the same evaluation cohort is exploratory.',
            'The per-window polymer cluster-bootstrap CI ignores model-refitting uncertainty, and does not correct for screening multiple windows.',
            'Some gains can be driven by few unusual polymers, family composition, experimental provenance or morphology, not universal CO2 chemistry.',
            'Permeability P does not uniquely identify diffusivity D and solubility S.',
            'Seeds yield correlated views of one cohort, not independent external datasets.',
            'No large full-resolution spectra, PCA arrays, fitted models or complete OOF predictions are exported.'
        ]}
    for key,rs in results.items():
        report['windows'][key]={k:v for k,v in rs.items() if not k.startswith('_')}
    # Top few windows only: enough raw polymer-level plot data to replot, <10MB.
    n_top=min(4,len(rank))
    report['top_window_polymer_plot_data']={
        'Item':[str(z) for z in uniq],
        'true_log10_P':[fnum(z) for z in y_poly],
        'delta_MSE_by_window':{k:[fnum(v) for v in results[k]['_plot_gain']]
                                for k in rank[:n_top]}}
    png=out/f'{NAME}.png';js=out/f'{NAME}.json'
    data=json.dumps(sanitize(report),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    nbytes=len(data.encode('utf-8'))
    if nbytes>=LIMIT_BYTES:
        raise RuntimeError(f'JSON size {nbytes/1e6:.3f}MB exceeds max 10MB; refuse to export')
    draw(report,results,rank,windows,a.seeds,uniq,y_poly,motifs,png)
    js.write_text(data,encoding='utf-8')
    print(f'[14d] Full-spectrum Group R2 mean: {ref_full["polymer_R2_mean"]:+.4f}')
    for key in rank[:5]:
        z=results[key]
        d=z['polymer_macro']['delta_R2_mean']
        ci=z['polymer_macro']['bootstrap']
        ci_str=f' [{ci["delta_R2_polymer_CI95"][0]:+.3f},{ci["delta_R2_polymer_CI95"][1]:+.3f}]' if ci else ''
        print(f'[14d] {key:10s}  ΔR²={d:+.4f}{ci_str} | '
              f'positive polymers {z["polymer_influence"]["fraction_polymers_improved"]:.1%} | '
              f'top-3 contribution {z["polymer_influence"]["top3_positive_MSE_gain_share"]}')
    print(f'[14d] PNG : {png}')
    print(f'[14d] JSON: {js} ({nbytes/1e6:.3f}MB)')
    if a.self_test:
        assert png.is_file() and js.is_file()
        assert len(rank)==3 and len(per_seed)==2
        assert all(np.isfinite([results[k]['polymer_macro']['delta_R2_mean'] for k in rank]))
        assert len(report['top_window_polymer_plot_data']['true_log10_P'])==len(uniq)
        assert nbytes<LIMIT_BYTES
        print('[14d] SELF-TEST PASSED (synthetic dataset, no scientific inference)')
        tmp.cleanup()


if __name__=='__main__':
    main()
