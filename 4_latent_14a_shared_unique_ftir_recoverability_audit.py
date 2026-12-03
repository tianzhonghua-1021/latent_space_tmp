#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_14a | RDKit vs pretrained Polymer: shared and conditional FTIR recovery.

Main scientific question
------------------------
Which FTIR signals can BOTH chemical representations recover for entirely new
polymers? Which predicted FTIR signals are recoverable by one representation
but not by the other, especially across functional-group vibration regions?

Definitions (operational predictive variance partition, NOT PID / causality)
----------------------------------------------------------------------------
For identical group-held-out FTIR targets and a common train-only null:
  R_C  = 1 - SSE(C->F)  / SSE(null)
  R_S  = 1 - SSE(S->F)  / SSE(null)
  R_CS = 1 - SSE(C+S->F)/ SSE(null)
  S|C = R_CS - R_C       (conditional incremental recoverability)
  C|S = R_CS - R_S
  overlap = R_C + R_S - R_CS
  unexplained = 1 - R_CS
These four terms sum to 1, but individual values may be NEGATIVE under finite
samples or model interactions. They are NOT nonnegative information-theoretic
shared/private/synergy terms. The label 'S-unique' means conditional utility
relative to the specific RDKit model, not a chemical fact unavailable to RDKit.

Design
------
  * Matched polymer Item IDs only; one mean FTIR spectrum per polymer.
  * C: RDKit Morgan radius 2, 2048 bits -> fold-local 24D PCA (also 64D check).
  * S: frozen, previously learned polymer embedding -> fold-local 24D PCA.
  * Direct multioutput Ridge maps to PRESPECIFIED 10 raw-FTIR windows, with
    train-fold-local centering and wavelength scaling. No CO2 labels used.
  * One outer 5-fold polymer-only CV for each of seeds 40 42 123 2025 2026;
    alpha per window and modality chosen by 3-fold INNER polymer CV.
  * Conditional gain C+S vs C, C+S vs S, and C64+S vs C64.
  * Shuffled-S training-pair control: same capacity, wrong C/S/F alignment.
  * Predefined FTIR-window contrasts and exploratory FG-association check from
    source SMILES; no claims of vibrational-mode assignment or causal chemistry.
  * Polymer embeddings MUST be present. Prefer previously verified per-Item NPZ;
    otherwise load legacy Stage1R-A from existing 13d loader. That historical
    loader uses a Bath-SMILES lexical proxy, NOT verified WPSMILES equivalence.

Requirements
------------
Place alongside existing files:
  4_latent_13c_spectral_property_cliffs_audit.py
  4_latent_13d_identity_property_spectral_information_audit.py

Run (CPU):
  python 4_latent_14a_shared_unique_ftir_recoverability_audit.py --threads 4
  python 4_latent_14a_shared_unique_ftir_recoverability_audit.py --embedding-npz PATH --threads 4
  python 4_latent_14a_shared_unique_ftir_recoverability_audit.py --self-test

Output exactly one PNG + one compact JSON (<10 MB):
  4_latent_14a_outputs/4_latent_14a_shared_unique_ftir_recoverability_audit.png
  4_latent_14a_outputs/4_latent_14a_shared_unique_ftir_recoverability_audit.json

Dependencies: numpy pandas scipy scikit-learn RDKit matplotlib tqdm threadpoolctl;
legacy Stage1R-A inference additionally needs torch and its original helper.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAME='4_latent_14a_shared_unique_ftir_recoverability_audit'
JSON_LIMIT=10_000_000
WINS=[('400–750',400,750),('750–1000',750,1000),('1000–1250',1000,1250),
      ('1250–1500',1250,1500),('1500–1800',1500,1800),('1800–2200',1800,2200),
      ('2200–2800',2200,2800),('2800–3100',2800,3100),('3100–3600',3100,3600),
      ('3600–4100',3600,4100)]
PRIORITY=('1000–1250','1500–1800','2800–3100','3100–3600')
MODELS=('C','S','CS','C64','CS64')
EVAL_MODELS=MODELS+('CS_shuffled',)
FG_SMARTS={
  'Carbonyl (C=O)':'[CX3]=[OX1]',
  'Ester':'[CX3](=[OX1])[OX2H0]',
  'Amide':'[NX3][CX3](=[OX1])',
  'Ether (C-O-C)':'[OX2]([#6])[#6]',
  'Hydroxyl (O-H)':'[OX2H]',
  'Aromatic':'[a]',
  'Nitrile (C#N)':'[CX2]#[NX1]',
  'Sulfonyl (SO2)':'[SX4](=[OX1])(=[OX1])',
}
COLOR={'C':'#527DA6','S':'#B88E52','CS':'#258879','C64':'#8199B2',
       'CS64':'#708B7F','SHARED':'#8576A2','NEG':'#B36563',
       'MUTED':'#8B959F','GRID':'#E9EDF1','GREY':'#65737F'}


def arguments():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir',default=None,help='Bath root; automatically discovered if omitted')
    p.add_argument('--output-dir',default=None)
    p.add_argument('--target',default='CO2',help='Cohort target for selecting paired spectra; NO property labels used')
    p.add_argument('--embedding-npz',default=None,help='Aligned arrays Item, S (unique Item IDs)')
    p.add_argument('--checkpoint',default=None,help='Optional historical encoder checkpoint override')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026])
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--c-dim',type=int,default=24)
    p.add_argument('--s-dim',type=int,default=24)
    p.add_argument('--wide-c-dim',type=int,default=64)
    p.add_argument('--alphas',nargs='+',type=float,default=[0.1,1.,10.,100.])
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--preprocess',choices=('raw','spectrum_zscore'),default='raw')
    p.add_argument('--dpi',type=int,default=250)
    p.add_argument('--self-test',action='store_true',help='Synthetic functional smoke test, NOT research results')
    a=p.parse_args()
    if not a.seeds or len(set(a.seeds))!=len(a.seeds):p.error('Seeds must be nonempty and distinct')
    if min(a.folds,a.inner_folds)<2 or a.folds<=a.inner_folds:
        p.error('Require folds > inner-folds >= 2')
    if min(a.c_dim,a.s_dim,a.wide_c_dim,a.threads,a.batch_size,a.dpi)<1:
        p.error('Dimensions/threads/batch-size/dpi must be positive')
    if min(a.alphas)<=0 or a.bootstrap<0:p.error('Alphas must be >0, bootstrap >=0')
    a.encoder_mode='require'  # 14a cannot silently skip the pretrained view
    return a


def import_script(path,name):
    if not path.is_file():raise FileNotFoundError(f'Required existing file: {path}')
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:raise ImportError(f'Cannot import {path}')
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m


def number(z, nd=6):
    if z is None:return None
    v=float(z)
    return round(v,nd) if np.isfinite(v) else None


def convert(x):
    if isinstance(x,dict):return {str(k):convert(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [convert(y) for y in x]
    if isinstance(x,np.ndarray):return convert(x.tolist())
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.floating,float)):return number(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    return x


def windows_for(wave):
    out=[]
    for name,lo,hi in WINS:
        idx=np.flatnonzero((wave>=lo)&(wave<(hi if hi<4100 else hi+1)))
        if len(idx)>=4:out.append({'name':name,'lo':lo,'hi':hi,'idx':idx})
    if len(out)<6:raise ValueError(f'Only {len(out)} FTIR windows populated')
    return out


def embed_view(tr,te,n_dim,seed):
    """Train-only PCA with null-axis guard; no test-informed scaling."""
    tr=np.asarray(tr,float);te=np.asarray(te,float)
    n=min(int(n_dim),len(tr)-2,tr.shape[1])
    if n<1:raise ValueError('Too few training polymers')
    if np.max(np.std(tr,axis=0))<1e-12:
        return np.zeros((len(tr),1)),np.zeros((len(te),1))
    if tr.shape[1]>n:
        p=PCA(n_components=n,svd_solver='randomized',random_state=int(seed%2147483647))
        u,v=p.fit_transform(tr),p.transform(te)
        keep=p.singular_values_>max(1e-7,float(p.singular_values_[0])*1e-6)
        if not np.any(keep):keep[0]=True
        u,v=u[:,keep],v[:,keep]
    else:u,v=tr.copy(),te.copy()
    sd=np.std(u,axis=0)
    keep=sd>max(1e-7,np.max(sd)*1e-6)
    if not np.any(keep):return np.zeros((len(tr),1)),np.zeros((len(te),1))
    u,v=u[:,keep],v[:,keep]
    s=StandardScaler().fit(u)
    return s.transform(u),s.transform(v)


def design(C,S,tr,te,a,seed):
    c,ct=embed_view(C[tr],C[te],a.c_dim,seed+11)
    s,st=embed_view(S[tr],S[te],a.s_dim,seed+29)
    cw,cwt=embed_view(C[tr],C[te],a.wide_c_dim,seed+47)
    return {'C':(c,ct),'S':(s,st),'CS':(np.c_[c,s],np.c_[ct,st]),
            'C64':(cw,cwt),'CS64':(np.c_[cw,s],np.c_[cwt,st])}


def scale_spectra(train,test):
    """Per-wavenumber fold-local scaling with an explicit noise floor."""
    mu=np.mean(train,axis=0)
    sd=np.std(train,axis=0)
    positive=sd[sd>1e-10]
    floor=max(1e-6,0.10*np.median(positive)) if len(positive) else 1e-6
    scale=np.maximum(sd,floor)
    return (train-mu)/scale,(test-mu)/scale,mu,scale,floor


def select_band_alphas(C,S,F,tr,win,a,seed):
    """Nested group CV; one multivariate fit per alpha/model, all bands evaluated."""
    loss={m:np.zeros((len(a.alphas),len(win)),float) for m in MODELS}
    cv=KFold(n_splits=a.inner_folds,shuffle=True,random_state=int(seed%2147483647))
    for j,(i,v) in enumerate(cv.split(tr)):
        ti,tv=tr[i],tr[v]
        feat=design(C,S,ti,tv,a,seed+337*j)
        y,yt,_,_,_=scale_spectra(F[ti],F[tv])
        for model,(x,z) in feat.items():
            for ai,alpha in enumerate(a.alphas):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',UserWarning)
                    pred=Ridge(alpha=float(alpha)).fit(x,y).predict(z)
                sq=(yt-pred)**2
                for k,w in enumerate(win):loss[model][ai,k]+=float(np.sum(sq[:,w['idx']]))
    return {m:np.argmin(L,axis=0) for m,L in loss.items()}


def fitted_predictions(feat,model,y,z,chosen,win,a):
    """Combine independently selected wavelength-window alphas into one curve."""
    x,xt=feat[model]
    candidates={}
    for ai in np.unique(chosen):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            candidates[int(ai)]=Ridge(alpha=float(a.alphas[ai])).fit(x,y).predict(xt)
    out=np.zeros((len(z),z.shape[1]),float)
    for j,w in enumerate(win):out[:,w['idx']]=candidates[int(chosen[j])][:,w['idx']]
    return out


def group_signatures(tab,groups,min_per_class=6):
    from rdkit import Chem
    smiles=tab.drop_duplicates('Item').set_index('Item').get('SMILES')
    if smiles is None:return [],{}
    pats={name:Chem.MolFromSmarts(s) for name,s in FG_SMARTS.items()}
    result=[];flags={}
    for g in groups:
        if g not in smiles.index:continue
        mol=Chem.MolFromSmiles(str(smiles.loc[g]))
        if mol is None:continue
        flags[str(g)]={name:bool(mol.HasSubstructMatch(p)) for name,p in pats.items() if p is not None}
    for name in pats:
        bools=np.array([flags.get(str(g),{}).get(name,False) for g in groups],bool)
        n=int(bools.sum())
        if n>=min_per_class and (len(groups)-n)>=min_per_class:
            result.append({'name':name,'n_present':n,'n_absent':len(groups)-n,'mask':bools})
    return result,flags


def cosine_contrast(x,z):
    x=np.asarray(x,float);z=np.asarray(z,float)
    den=float(np.linalg.norm(x)*np.linalg.norm(z))
    return number(np.dot(x,z)/den) if den>1e-9 else None


def fg_audit(Fraw,pred,fg,wave):
    out=[]
    for entry in fg:
        m=entry['mask']
        obs=Fraw[m].mean(axis=0)-Fraw[~m].mean(axis=0)
        contrasts={}
        for name in ('C','S','CS'):
            p=pred[name]
            contrast=p[m].mean(axis=0)-p[~m].mean(axis=0)
            contrasts[name]={'cosine_to_measured_contrast':cosine_contrast(obs,contrast),
                             'norm_ratio':number(np.linalg.norm(contrast)/max(np.linalg.norm(obs),1e-9))}
        out.append({'FG':entry['name'],'n_present':entry['n_present'],
                    'n_absent':entry['n_absent'],'observed_contrast_l2':number(np.linalg.norm(obs)),
                    'reconstruction':contrasts})
    return out


def audit(C,S,F,group_ids,wave,windows,fg,a):
    n=len(group_ids);nw=len(wave);ns=len(a.seeds);nb=len(windows)
    pred_err={name:np.full((ns,n,nb),np.nan) for name in EVAL_MODELS}
    null_err=np.full((ns,n,nb),np.nan)
    wave_err={m:np.zeros(nw,float) for m in EVAL_MODELS}
    wave_null=np.zeros(nw,float)
    raw_pred={m:np.zeros((n,nw),float) for m in ('C','S','CS')}
    counts=np.zeros((ns,n),int)
    seed_info=[];fold_meta=[]
    for si,seed in enumerate(tqdm(a.seeds,desc='14a outer CV seeds',unit='seed')):
        rng=np.random.default_rng(int(seed)+140714)
        # Each polymer contributes exactly one row; repeated spectra are already averaged.
        kf=KFold(n_splits=a.folds,shuffle=True,random_state=int(seed))
        for fold,(tr,te) in enumerate(tqdm(kf.split(np.arange(n)),total=a.folds,
                                             desc=f'seed {seed} held-out polymers',unit='fold',leave=False)):
            assert not np.intersect1d(tr,te).size
            chosen=select_band_alphas(C,S,F,tr,windows,a,seed+fold*1019)
            feat=design(C,S,tr,te,a,seed+fold*1019+120)
            y,z,mu,scale,floor=scale_spectra(F[tr],F[te])
            results={m:fitted_predictions(feat,m,y,z,chosen[m],windows,a) for m in MODELS}
            # Negative control: wrong S-F pairing on TRAIN; true held-out S not re-paired.
            x,xt=feat['CS'];dims=feat['C'][0].shape[1]
            fake_x=np.c_[x[:,:dims],x[rng.permutation(len(x)),dims:]]
            # CS-shuffled uses identical tuned regularization to honest CS.
            perm_pred=np.zeros_like(z)
            for idx in np.unique(chosen['CS']):
                ph=Ridge(alpha=float(a.alphas[idx])).fit(fake_x,y).predict(xt)
                for j,w in enumerate(windows):
                    if chosen['CS'][j]==idx:perm_pred[:,w['idx']]=ph[:,w['idx']]
            results['CS_shuffled']=perm_pred
            base_sq=z*z
            wave_null+=np.sum(base_sq,axis=0)
            for j,w in enumerate(windows):
                ix=w['idx'];null_err[si,te,j]=np.mean(base_sq[:,ix],axis=1)
            for m,p in results.items():
                e=(z-p)**2
                wave_err[m]+=np.sum(e,axis=0)
                for j,w in enumerate(windows):
                    pred_err[m][si,te,j]=np.mean(e[:,w['idx']],axis=1)
                if m in raw_pred:raw_pred[m][te]+=p*scale[None,:]+mu[None,:]
            counts[si,te]+=1
            fold_meta.append({'seed':seed,'fold':fold,'n_train':len(tr),'n_test':len(te),
                              'min_target_sd_floor':number(floor),
                              'n_feature_cols':{m:int(feat[m][0].shape[1]) for m in MODELS},
                              'alpha_by_window':{m:[float(a.alphas[ii]) for ii in chosen[m]] for m in MODELS}})
        if not np.all(counts[si]==1):raise AssertionError('Each polymer must have one OOF prediction per seed')
        for m in EVAL_MODELS:
            if not np.isfinite(pred_err[m][si]).all():raise AssertionError(f'Missing {m} predictions')
        if not np.isfinite(null_err[si]).all():raise AssertionError('Missing null predictions')
        seed_info.append({'seed':seed,'n_polymers':n})

    raw_pred={m:v/ns for m,v in raw_pred.items()}
    # Weighted-average R2: each polymer has same weight within each band, each
    # band compared to the SAME train-only null under identical outer splits.
    denom=null_err.mean(axis=(0,1))
    means={m:pred_err[m].mean(axis=(0,1)) for m in EVAL_MODELS}
    R={m:1-means[m]/np.maximum(denom,1e-12) for m in EVAL_MODELS}
    shared=R['C']+R['S']-R['CS']
    C_given_S=R['CS']-R['S'];S_given_C=R['CS']-R['C']
    unexplained=1-R['CS']
    if not np.allclose(shared+C_given_S+S_given_C+unexplained,1.,atol=1e-8):
        raise AssertionError('Recoverability accounting identity failed')

    weights=np.array([len(w['idx']) for w in windows],float)
    R_all={m:number(1-np.sum(means[m]*weights)/max(np.sum(denom*weights),1e-12)) for m in EVAL_MODELS}
    rng=np.random.default_rng(141414)
    boot=rng.integers(0,n,size=(a.bootstrap,n)) if a.bootstrap else np.empty((0,n),int)
    band_info=[]
    for j,w in enumerate(windows):
        d0=null_err[:,:,j].mean(axis=0)
        ds={m:pred_err[m][:,:,j].mean(axis=0) for m in EVAL_MODELS}
        band={'name':w['name'],'range_cm1':[w['lo'],w['hi']], 'n_wavenumbers':len(w['idx']),
              'recovery_R2':{m:number(R[m][j]) for m in EVAL_MODELS},
              'overlap_operational':number(shared[j]),
              'C_given_S':number(C_given_S[j]),'S_given_C':number(S_given_C[j]),
              'unexplained':number(unexplained[j]),
              'S_given_Cwide':number(R['CS64'][j]-R['C64'][j]),
              'shuffled_S_given_C':number(R['CS_shuffled'][j]-R['C'][j]),
              'S_given_C_by_seed':[number(1-np.mean(pred_err['CS'][ss,:,j])/max(np.mean(null_err[ss,:,j]),1e-12)
                                  -(1-np.mean(pred_err['C'][ss,:,j])/max(np.mean(null_err[ss,:,j]),1e-12))) for ss in range(ns)]}
        if len(boot):
            nullboot=np.mean(d0[boot],axis=1)
            for short,me,ba in [('S_given_C','CS','C'),('C_given_S','CS','S'),
                                 ('S_given_Cwide','CS64','C64'),('shuffled_S_given_C','CS_shuffled','C')]:
                bb=(np.mean(ds[ba][boot],axis=1)-np.mean(ds[me][boot],axis=1))/np.maximum(nullboot,1e-12)
                band[short+'_CI95']=[number(x) for x in np.quantile(bb,[.025,.975])]
        band_info.append(band)

    # Measured versus predicted FG-associated contrast; entirely descriptive.
    chem=fg_audit(F,raw_pred,fg,wave)
    wavenumber={'grid_cm1':np.round(wave,2).tolist(),
                'S_given_C_delta_standardized_MSE':np.round((wave_err['C']-wave_err['CS'])/(ns*n),6).tolist(),
                'C_given_S_delta_standardized_MSE':np.round((wave_err['S']-wave_err['CS'])/(ns*n),6).tolist(),
                'S_given_Cwide_delta_standardized_MSE':np.round((wave_err['C64']-wave_err['CS64'])/(ns*n),6).tolist(),
                'C_S_agreement':[]}
    # Checkpoint geometric overlap independent of target labels: C/S predicted
    # spectral fluctuations across polymers, center each wave before comparison.
    agreements=[]
    for w in windows:
        ix=w['idx']
        x=raw_pred['C'][:,ix];y=raw_pred['S'][:,ix]
        x=x-x.mean(0);y=y-y.mean(0)
        agreements.append(cosine_contrast(x.ravel(),y.ravel()))
    return {'sample_size':n,'seeds':seed_info,'n_unique_wavenumbers':nw,
            'all_band_recovery_R2':R_all,'windows':band_info,'FG_signature_check':chem,
            'predicted_spectral_agreement_by_window':agreements,
            'wavenumber':wavenumber,
            'fold_metadata':fold_meta,
            'validation':{'each_polymer_one_outer_OOF_prediction_per_seed':True,
                          'no_train_test_polymer_overlap':True,
                          'no_CO2_labels_used':True,
                          'PCA_and_FTIR_scaling_train_fold_only':True,
                          'mapper_alpha_chosen_inner_polymer_CV':True,
                          'all_models_share_exact_outer_splits_and_FTIR_null':True,
                          'S_shuffle_only_on_training_polymer_alignment':True,
                          'matched_C_S_F_groups_only':True}}


def plot(report,out,a):
    plt.rcParams.update({
      'font.family':'DejaVu Sans','font.size':9.8,'axes.titlesize':11.4,
      'axes.titleweight':'semibold','axes.labelsize':9.5,'xtick.labelsize':8.3,
      'ytick.labelsize':8.3,'legend.fontsize':8.4,
      'axes.linewidth':.8,'lines.linewidth':1.8,'lines.markersize':4.8,
      'savefig.facecolor':'white','figure.facecolor':'white',
      'xtick.major.width':.8,'ytick.major.width':.8,'xtick.major.size':3.,'ytick.major.size':3.})
    fig,arr=plt.subplots(3,3,figsize=(18.6,13.5),layout='constrained')
    fig.get_layout_engine().set(w_pad=.09,h_pad=.12,wspace=.045,hspace=.08)
    fig.suptitle('4_latent_14a | Shared & conditional FTIR recoverability: RDKit vs Polymer',
                 fontsize=17.2,fontweight='bold')
    ax=arr.ravel();B=report['analysis'];win=B['windows'];names=[b['name'] for b in win]
    x=np.arange(len(win));rec=np.array([[b['recovery_R2'][m] for b in win] for m in ('C','S','CS')])
    s=np.array([b['S_given_C'] for b in win]);c=np.array([b['C_given_S'] for b in win]);
    wide=np.array([b['S_given_Cwide'] for b in win]);ctrl=np.array([b['shuffled_S_given_C'] for b in win]);
    shared=np.array([b['overlap_operational'] for b in win]);agree=np.asarray(B['predicted_spectral_agreement_by_window'],float)
    def panel(i,title,ylab=None,xlab=None):
        a0=ax[i];a0.set_title(chr(97+i)+'  '+title,loc='left',pad=9,fontweight='semibold')
        if ylab:a0.set_ylabel(ylab)
        if xlab:a0.set_xlabel(xlab)
        a0.spines[['top','right']].set_visible(False)
        a0.set_axisbelow(True)
        a0.grid(axis='y',alpha=1,color=COLOR['GRID'],lw=.65)
        return a0
    def ticks(a0):
        a0.set_xticks(x);a0.set_xticklabels(names,rotation=39,ha='right',fontsize=8)
    def zero(a0):a0.axhline(0,lw=.85,color='#82909B')
    # a: global recovery
    q=panel(0,'Global held-out FTIR reconstruction',ylab='Spectral R² (polymer-group OOF)')
    keys=['C','S','CS','C64','CS64'];labs=['RDKit','Polymer','RDKit + S','RDKit 64D','C64 + S']
    z=np.array([B['all_band_recovery_R2'][k] for k in keys])
    q.bar(np.arange(len(keys)),z,color=[COLOR[k] for k in keys],width=.65)
    q.set_xticks(np.arange(len(keys)),labs,rotation=18,ha='right')
    zero(q)
    for i,v in enumerate(z):q.annotate(f'{v:.3f}',(i,v),xytext=(0,5 if v>=0 else -13),textcoords='offset points',ha='center',fontsize=8)
    # b: actual R2 by predefined window
    q=panel(1,'Which windows can each representation recover?')
    from matplotlib.colors import TwoSlopeNorm
    lo=min(-.2,float(np.nanmin(rec)));hi=max(.7,float(np.nanmax(rec)))
    im=q.imshow(rec,aspect='auto',cmap='BrBG',norm=TwoSlopeNorm(vmin=lo,vcenter=0,vmax=hi))
    q.set_yticks(range(3),['RDKit','Polymer','Joint']);ticks(q);q.grid(False)
    cb=fig.colorbar(im,ax=q,fraction=.044,pad=.018);cb.set_label('Held-out spectral R²',fontsize=8)
    # c: conditional S utility with CI
    q=panel(2,'Polymer added beyond RDKit',ylab='Conditional ΔR² (S | C)')
    q.bar(x,s,color=[COLOR['CS'] if v>=0 else COLOR['NEG'] for v in s],width=.7)
    cis=np.array([b.get('S_given_C_CI95',[np.nan,np.nan]) for b in win],float)
    if np.isfinite(cis).all():q.errorbar(x,s,yerr=np.maximum(0,np.stack([s-cis[:,0],cis[:,1]-s])),fmt='none',
                                         ecolor=COLOR['GREY'],lw=.9,capsize=2,zorder=5)
    zero(q);ticks(q)
    # d: conditional C utility
    q=panel(3,'RDKit added beyond Polymer',ylab='Conditional ΔR² (C | S)')
    q.bar(x,c,color=[COLOR['C'] if v>=0 else COLOR['NEG'] for v in c],width=.7)
    cis=np.array([b.get('C_given_S_CI95',[np.nan,np.nan]) for b in win],float)
    if np.isfinite(cis).all():q.errorbar(x,c,yerr=np.maximum(0,np.stack([c-cis[:,0],cis[:,1]-c])),fmt='none',
                                         ecolor=COLOR['GREY'],lw=.9,capsize=2,zorder=5)
    zero(q);ticks(q)
    # e: predictive overlap agreement and operational shared score
    q=panel(4,'Overlap: prediction agreement vs shared score',xlab='RDKit–Polymer predicted-spectrum agreement',
            ylab='Operational overlap R²')
    q.scatter(agree,shared,s=62,color=COLOR['SHARED'],alpha=.86,edgecolor='white',linewidth=.6)
    for j,(u,v) in enumerate(zip(agree,shared)):
        if np.isfinite(u):q.annotate(str(j+1),(u,v),xytext=(4,3),textcoords='offset points',fontsize=8)
    zero(q);q.axvline(0,color=COLOR['GREY'],lw=.7,ls='--')
    # f: wavenumber resolved marginal utility
    q=panel(5,'Where does each modality add spectral detail?',xlab='Wavenumber (cm⁻¹)',
            ylab='Δ standardized spectral MSE (+ helps)')
    wn=np.array(B['wavenumber']['grid_cm1'],float)
    y1=gaussian_filter1d(np.array(B['wavenumber']['S_given_C_delta_standardized_MSE'],float),1.8)
    y2=gaussian_filter1d(np.array(B['wavenumber']['C_given_S_delta_standardized_MSE'],float),1.8)
    q.plot(wn,y1,color=COLOR['CS'],label='S beyond RDKit',lw=1.65)
    q.plot(wn,y2,color=COLOR['C'],label='RDKit beyond S',lw=1.65,alpha=.95)
    for v in (1000,1250,1500,1800,2800,3100,3600):
        q.axvline(v,color='#BFC7CE',lw=.65,ls=':',zorder=0)
    zero(q);q.legend(frameon=False,loc='upper right')
    # g: FG chemical grounding (observational, noncausal)
    q=panel(6,'Functional-group contrast alignment',xlab='Structure-predicted FTIR vs measured FTIR')
    cc=B['FG_signature_check']
    if cc:
        z=np.array([[d['reconstruction'][m]['cosine_to_measured_contrast'] or 0 for m in ('C','S','CS')] for d in cc])
        heat=q.imshow(z,cmap='PuOr',vmin=-1,vmax=1,aspect='auto')
        q.set_yticks(np.arange(len(cc)),[f"{d['FG']}  (n={d['n_present']})" for d in cc],fontsize=7.6)
        q.set_xticks([0,1,2],['RDKit','Polymer','Joint']);q.grid(False)
        fig.colorbar(heat,ax=q,fraction=.044,pad=.018).set_label('Contrast cosine',fontsize=8)
    else:
        q.text(.5,.5,'Insufficient FG class support',transform=q.transAxes,ha='center',va='center')
        q.set_xticks([]);q.set_yticks([])
    # h: per seed stability S|C
    q=panel(7,'Conditional S benefit across outer-CV seeds',xlab='Prespecified FTIR window')
    z=np.array([[b['S_given_C_by_seed'][j] for b in win] for j in range(len(a.seeds))])
    vmax=max(.035,float(np.quantile(np.abs(z),.9)))
    im=q.imshow(z,aspect='auto',cmap='PuOr',vmin=-vmax,vmax=vmax,interpolation='nearest')
    q.set_yticks(np.arange(len(a.seeds)),[str(i) for i in a.seeds]);ticks(q);q.grid(False)
    fig.colorbar(im,ax=q,fraction=.044,pad=.018).set_label('ΔR² (S | C)',fontsize=8)
    # i: RDKit dimensionality robustness. Keep the shuffled control in JSON:
    # it can be extremely negative on tiny cohorts and crush visual scaling.
    q=panel(8,'Does S utility survive a richer RDKit baseline?',ylab='Conditional ΔR²',
            xlab='Prespecified diagnostic region')
    pri=[i for i,t in enumerate(names) if t in PRIORITY]
    if not pri:pri=list(range(min(4,len(win))))
    u=np.arange(len(pri));width=.33
    q.bar(u-width/2,s[pri],width,color=COLOR['CS'],label='S | RDKit 24D')
    q.bar(u+width/2,wide[pri],width,color=COLOR['SHARED'],label='S | RDKit 64D')
    q.set_xticks(u,[names[k] for k in pri],rotation=19,ha='right')
    zero(q);q.legend(frameon=False,fontsize=8,loc='best')
    q.text(.98,.03,'Shuffled-S negative control: see JSON',transform=q.transAxes,
           ha='right',va='bottom',fontsize=7.7,color=COLOR['GREY'])
    fig.savefig(out,dpi=a.dpi,facecolor='white',bbox_inches='tight')
    plt.close(fig)


def main():
    a=arguments();root=Path(__file__).resolve().parent
    old=import_script(root/'4_latent_13c_spectral_property_cliffs_audit.py','stage14a_13c_loader')
    prior=import_script(root/'4_latent_13d_identity_property_spectral_information_audit.py','stage14a_13d_encoder')
    if a.self_test:
        tmp=Path(tempfile.mkdtemp(prefix='stage14a_selftest_'))
        a.input_dir=str(old.synth_source(tmp));a.output_dir=str(tmp/'4_latent_14a_outputs')
        a.seeds=[40,42];a.folds=3;a.inner_folds=2;a.bootstrap=70
        print('[14a] SYNTHETIC self-test: NOT scientific results')
    os.environ.setdefault('OMP_NUM_THREADS',str(a.threads))
    os.environ.setdefault('MKL_NUM_THREADS',str(a.threads))
    out=Path(a.output_dir).expanduser().resolve() if a.output_dir else root/'4_latent_14a_outputs'
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=a.threads):
        base=old.locate_source(root,a.input_dir)
        meta,link,tab=old.cohort(base,a.target)
        spectra,wave=old.read_spectra(base,link,meta)
        if a.preprocess=='spectrum_zscore':spectra=old.row_zscore(spectra)
        ids=meta.Item.to_numpy();groups=np.unique(ids)
        F=np.stack([spectra[ids==g].mean(axis=0) for g in groups])
        fp,rdkit_info=old.gen_rdkit_fps(tab,groups,enabled=True)
        C,valid=prior.group_fingerprint(fp,groups)
        if a.self_test:
            rng=np.random.default_rng(141415)
            # Synthetic S partially correlates with F, only for a CPU smoke test.
            Sfull=np.c_[F@rng.normal(size=(F.shape[1],10)),rng.normal(size=(len(groups),18))]
            Sinfo={'status':'synthetic','source':'simulated_from_spectra','dim':Sfull.shape[1]}
        else:
            Sfull,Sinfo=prior.load_emb(root,meta,groups,a)
            if Sfull is None:raise RuntimeError('14a requires Polymer embeddings; use --embedding-npz or the historical loader')
        g=groups[valid]
        F=F[valid];S=Sfull[valid]
        if len(C)!=len(S) or len(S)!=len(F) or len(g)!=len(F):raise AssertionError('C/S/FTIR alignment mismatch')
        if len(g)<max(a.folds*3,15):raise ValueError('Too few matched polymers for grouped comparison')
        if not np.isfinite(F).all() or not np.isfinite(C).all() or not np.isfinite(S).all():
            raise ValueError('Nonfinite input data')
        win=windows_for(wave)
        fgs,_=group_signatures(tab,g,min_per_class=5 if a.self_test else 8)
        print(f'[14a] {len(ids)} spectra / {len(groups)} polymers / {len(g)} matched; '
              f'FTIR grid={len(wave)}; windows={len(win)}; Polymer S={S.shape[1]}D; '
              f'encoder source={Sinfo.get("source", "unknown")}')
        analysis=audit(C,S,F,g,wave,win,fgs,a)
        report={'stage':NAME,'self_test':a.self_test,
                'question':'Which FTIR signatures are predicted by RDKit and Polymer jointly or conditionally?',
                'cohort':{'n_spectra':len(ids),'n_source_polymers':len(groups),
                          'n_matched_polymers':len(g),'matched_group_ids':[str(v) for v in g],
                          'n_source_wavenumbers':len(wave)},
                'sources':{'Bath_root':str(base),
                           'Dataset_sha256':old.file_hash(base/'data/bath1709/Dataset.csv'),
                           'graphs_sha256':old.file_hash(base/'data/bath1709/graphs.csv')},
                'polymer_encoder':Sinfo,'rdkit':rdkit_info,
                'settings':{'target_for_cohort':a.target,'seeds':a.seeds,'outer_folds':a.folds,
                            'inner_folds':a.inner_folds,'C_dim':a.c_dim,'S_dim':a.s_dim,
                            'C_wide_dim':a.wide_c_dim,'ridge_alpha_candidates':a.alphas,
                            'bootstrap':a.bootstrap,'preprocess':a.preprocess,'n_windows':len(win),
                            'threads':a.threads},
                'analysis':analysis,
                'interpretation_limits':[
                    'Shared/C-only/S-only partition is an OPERATIONAL predictive variance accounting, not PID or a causal chemical-information decomposition.',
                    'Individual shared and conditional terms may be negative due to ridge estimation, interactions and finite polymer sample size.',
                    'RDKit conditional utility is measured relative to the specific Morgan/PCA 24D baseline; RDKit 64D is a sensitivity check.',
                    'The historical Stage1R-A Bath SMILES proxy may not faithfully reproduce the original WPSMILES tokenizer.',
                    'Each polymer contributes one centroid spectrum; aggregation hides within-polymer measurement heterogeneity.',
                    'Functional-group annotations come from graph SMILES; FG contrasts are observational and confounded by chemical families.',
                    'No CO2 labels were used to select bands; experiment studies structural-to-FTIR recovery rather than gas permeability.',
                    'Repeated seeds reuse the same polymer cohort; bootstrap resamples polymers, not independent experiments.',
                    'All OOF FTIR errors use fold-local scaler; wavelength-specific gain reflects scaled error not a measured intensity effect.',
                    'The extra S dimensions make C+S a higher-capacity learner; shuffled-S control and C64 sensitivity are diagnostics, not proofs.',
                ]}
        png=out/(NAME+'.png');js=out/(NAME+'.json')
        plot(report,png,a)
        blob=json.dumps(convert(report),ensure_ascii=False,separators=(',',':'),allow_nan=False)
        size=len(blob.encode('utf-8'))
        if size>=JSON_LIMIT:
            png.unlink(missing_ok=True)
            raise ValueError(f'JSON {size/1e6:.2f} MB exceeds 10 MB limit')
        js.write_text(blob,encoding='utf-8')
        assert png.is_file() and js.is_file()
        print('[14a] Overall OOF spectral R²:',analysis['all_band_recovery_R2'])
        print(f'[14a] PNG: {png}\n[14a] JSON: {js} ({size/1e6:.3f} MB)')

if __name__=='__main__':
    main()
