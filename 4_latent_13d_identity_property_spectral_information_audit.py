#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_13d | Identity-relevant vs CO2-relevant FTIR information.

Place beside 4_latent_13c_spectral_property_cliffs_audit.py in polybench2026.

Scientific questions
  A. Which predefined FTIR windows identify a *previously seen* polymer?
  B. Which windows improve CO2 prediction of *never-seen* polymers beyond RDKit?
  C. Which windows can RDKit / a frozen polymer embedding recover on held-out polymers?

Principled separations
  * ID retrieval: shuffled *spectrum-row* KFold; accuracy ONLY on test rows whose
    polymer is present in training. No CO2 labels used. This is a closed-set task.
  * CO2 and FTIR recovery: group-held-out outer folds. One spectrum centroid / one
    CO2 label per polymer; no train/test polymer overlap. Feature PCA and model
    selection are fitted exclusively on training groups.
  * Property conditional value: C (Morgan) versus C+specified FTIR window,
    each Ridge hyperparameter selected with a nested 3-fold polymer-only CV.
    Report paired OOF delta-MSE and polymer-cluster CI; no test-driven band pick.
  * Recoverability: structure -> FTIR band centroid, fold-local Ridge with fixed
    regularization, no property labels used. It is not chemical causality.
  * Optional frozen S: preferred --embedding-npz containing 'Item' (1D unique IDs)
    and 'S' (2D latent). Otherwise attempts historical Stage1R-A loader with
    --encoder-mode auto/require; if absent, skips S and records why. Historical
    Bath-SMILES-to-WPSMILES lexical proxy is NOT strict tokenizer equivalence.

Outputs EXACTLY one PNG (3x3 compact panels) + one JSON (<10MB) to
  4_latent_13d_outputs/

PowerShell:
  python 4_latent_13d_identity_property_spectral_information_audit.py --target CO2 --threads 4
  python 4_latent_13d_identity_property_spectral_information_audit.py --encoder-mode off
  python 4_latent_13d_identity_property_spectral_information_audit.py --embedding-npz path/to/latents.npz
  python 4_latent_13d_identity_property_spectral_information_audit.py --self-test

Dependencies: numpy pandas scipy scikit-learn matplotlib tqdm rdkit; optional
PyTorch, CatBoost and 2_spec_3_polymer_rep_fusion.py for historical encoder.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_13d_identity_property_spectral_information_audit'
LIMIT=10_000_000
COL={'C':'#527da6','F':'#238776','S':'#b28b49','MID':'#85769f',
     'NEG':'#ac6261','GRAY':'#9299a1','LIGHT':'#d9e1e8'}
# Non-overlapping prespecified windows; avoid selecting wavelengths using outer labels.
WINDOWS=[('400–750',400,750),('750–1000',750,1000),('1000–1250',1000,1250),
         ('1250–1500',1250,1500),('1500–1800',1500,1800),('1800–2200',1800,2200),
         ('2200–2800',2200,2800),('2800–3100',2800,3100),('3100–3600',3100,3600),
         ('3600–4100',3600,4100)]
ALPHAS=(.1,1.,10.,100.)


def cli():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir',type=str,default=None)
    p.add_argument('--output-dir',type=str,default=None)
    p.add_argument('--target',choices=('CO2','H2','He','N2','O2','CH4'),default='CO2')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026])
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--f-dim',type=int,default=24)
    p.add_argument('--window-dim',type=int,default=4)
    p.add_argument('--c-dim',type=int,default=24)
    p.add_argument('--recover-alpha',type=float,default=10.)
    p.add_argument('--preprocess',choices=('raw','spectrum_zscore'),default='raw')
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--encoder-mode',choices=('auto','off','require'),default='auto')
    p.add_argument('--embedding-npz',type=str,default=None)
    p.add_argument('--checkpoint',type=str,default=None)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--dpi',type=int,default=260)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error('Unique seeds required')
    if min(a.folds,a.inner_folds,a.threads,a.f_dim,a.window_dim,a.c_dim,a.dpi,a.batch_size)<2 or a.folds<=a.inner_folds:
        p.error('Require folds>inner-folds>=2, positive dimensions and threads')
    if a.bootstrap<0 or a.recover_alpha<=0:p.error('Bootstrap>=0, recover-alpha>0')
    return a


def import_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:raise ImportError(f'Cannot import {path}')
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod


def rnum(x,n=6):
    if x is None:return None
    z=float(x)
    return round(z,n) if np.isfinite(z) else None


def jsonable(x):
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    if isinstance(x,np.ndarray):return jsonable(x.tolist())
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(float,np.floating)):return rnum(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    return x


def score(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    den=((y-y.mean())**2).sum()
    return {'R2':rnum(1-((y-p)**2).sum()/den) if den>1e-12 else None,
            'MAE':rnum(np.mean(np.abs(y-p))),'MSE':rnum(np.mean((y-p)**2))}


def predesign(wave):
    windows=[]
    for label,lo,hi in WINDOWS:
        mask=(wave>=lo)&(wave<(hi if hi<4100 else hi+1))
        if int(mask.sum())>=5:
            windows.append({'name':label,'lo':lo,'hi':hi,'idx':np.flatnonzero(mask)})
    if len(windows)<5:raise ValueError('FTIR grid is too sparse for the predefined windows')
    return windows


def load_emb(root,meta,groups,a):
    """Return one embedding per polymer, respecting exact Item alignment."""
    if a.encoder_mode=='off':return None,{'status':'disabled'}
    if a.embedding_npz:
        pp=Path(a.embedding_npz).expanduser().resolve()
        z=np.load(pp,allow_pickle=False)
        if not {'Item','S'}.issubset(set(z.files)):
            raise ValueError("embedding npz must contain arrays 'Item' and 'S'")
        ig=np.asarray(z['Item']);rep=np.asarray(z['S'],float)
        if len(ig)!=len(rep) or len(set(map(str,ig)))!=len(ig) or rep.ndim!=2:
            raise ValueError('Incorrect group/embedding dimensions or duplicate Item IDs')
        keys={str(i):rep[k] for k,i in enumerate(ig)}
        missing=[str(v) for v in groups if str(v) not in keys]
        if missing:raise ValueError(f'Encoder NPZ missing {len(missing)} polymer groups: {missing[:8]}')
        out=np.stack([keys[str(g)] for g in groups])
        if not np.isfinite(out).all():raise ValueError('Nonfinite embeddings')
        return out,{'status':'ok','source':'explicit_npz','path':str(pp),
                    'dim':int(out.shape[1]),'n_groups':int(len(groups))}
    helper=root/'2_spec_3_polymer_rep_fusion.py'
    ck=Path(a.checkpoint).expanduser().resolve() if a.checkpoint else root/'weight/1r_a_polymer_encoder.pt'
    if not helper.is_file() or not ck.is_file():
        why=f'Historical loader/checkpoint unavailable: {helper.name} / {ck}'
        if a.encoder_mode=='require':raise FileNotFoundError(why)
        return None,{'status':'skipped','reason':why}
    try:
        module=import_module(helper,'stage13d_stage1_legacy_helper')
        Z,info=module.tensor_embeddings(root,meta,ck,'cpu',a.batch_size,'indexed')
        by={g:Z[np.flatnonzero(meta.Item.to_numpy()==g)[0]] for g in groups}
        out=np.stack([by[g] for g in groups])
        if not np.isfinite(out).all():raise ValueError('Nonfinite embeddings')
        return out,{'status':'ok','source':'historical_Stage1R_A_Bath_SMILES_proxy',
                    'dim':int(out.shape[1]),'n_groups':int(len(groups)),
                    'proxy_encoding_warning':info.get('proxy_encoding'),
                    'oov_tokens_total':info.get('oov_tokens_total'),
                    'n_oov_polymers':info.get('n_oov_polymers'),
                    'n_truncated_polymers':info.get('n_truncated_polymers')}
    except (Exception,KeyboardInterrupt) as exc:
        if a.encoder_mode=='require':raise
        return None,{'status':'skipped','reason':f'{type(exc).__name__}: {str(exc)[:250]}'}


def group_fingerprint(fps,groups):
    from rdkit import DataStructs
    valid=np.array([g in fps for g in groups],bool)
    M=[]
    for g in groups[valid]:
        row=np.zeros((2048,),dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fps[g],row)
        M.append(row)
    if not M:raise ValueError('No RDKit groups for matched conditional-property audit')
    return np.stack(M),valid


def projector(Xtr,Xva,dim,seed,center=True):
    Xtr=np.asarray(Xtr,float);Xva=np.asarray(Xva,float)
    if Xtr.ndim!=2 or len(Xtr)<4:raise ValueError('Too few training groups')
    if not center:return Xtr,Xva
    k=min(int(dim),len(Xtr)-2,Xtr.shape[1])
    mu=Xtr.mean(0)
    X=Xtr-mu;Z=Xva-mu
    if k<1:return X,Z
    if Xtr.shape[1]<=k:tt,zz=X,Z
    else:
        pca=PCA(n_components=k,svd_solver='randomized',random_state=int(seed%2147483647))
        tt=pca.fit_transform(X);zz=pca.transform(Z)
    sc=StandardScaler().fit(tt)
    return sc.transform(tt),sc.transform(zz)


def feature_sets(C,F,tr,te,windows,a,seed):
    ct,ce=projector(C[tr],C[te],a.c_dim,seed+1)
    ft,fe=projector(F[tr],F[te],a.f_dim,seed+2)
    sets={'C':(ct,ce),'F_all':(ft,fe),'C+F_all':(np.c_[ct,ft],np.c_[ce,fe])}
    for k,w in enumerate(windows):
        wt,we=projector(F[tr][:,w['idx']],F[te][:,w['idx']],a.window_dim,seed+11+k)
        sets['F:'+w['name']]=(wt,we)
        sets['C+F:'+w['name']]=(np.c_[ct,wt],np.c_[ce,we])
    return sets


def fit_ridge(X,y,Z,alpha):
    m=Ridge(alpha=float(alpha),fit_intercept=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        m.fit(X,y)
    return m.predict(Z)


def inner_select(C,F,y,tr,windows,a,seed):
    inner=KFold(n_splits=a.inner_folds,shuffle=True,random_state=int(seed%2147483647))
    losses={}
    for j,(it,iv) in enumerate(inner.split(tr)):
        ii=tr[it];vv=tr[iv]
        ff=feature_sets(C,F,ii,vv,windows,a,seed+j*200)
        for name,(x,z) in ff.items():
            if name not in losses:losses[name]=np.zeros(len(ALPHAS),float)
            for i,alpha in enumerate(ALPHAS):
                p=fit_ridge(x,y[ii],z,alpha)
                losses[name][i]+=float(np.sum((y[vv]-p)**2))
    return {k:float(ALPHAS[int(np.argmin(v))]) for k,v in losses.items()}


def decode_band(src_tr,src_te,tgt_tr,tgt_te,alpha,seed):
    # Multioutput relative to the TRAIN-CENTROID baseline, not raw-correlation.
    X,Z=projector(src_tr,src_te,min(32,src_tr.shape[1]),seed)
    mu=np.mean(tgt_tr,axis=0)
    pred=Ridge(alpha=float(alpha),fit_intercept=True).fit(X,tgt_tr).predict(Z)
    return float(np.sum((tgt_te-pred)**2)),float(np.sum((tgt_te-mu)**2))


def identity_audit(X,ids,windows,a):
    """Spectrum-level identity assay; evaluate only groups appearing in train."""
    info=[];N=len(windows)
    with tqdm(total=len(a.seeds)*a.folds,desc='Identity CV',unit='fold') as bar:
        for seed in a.seeds:
            for fold,(tr,te) in enumerate(KFold(n_splits=a.folds,shuffle=True,random_state=seed).split(X)):
                seen=np.isin(ids[te],ids[tr]);test=te[seen]
                if not len(test):bar.update(1);continue
                # Wavewise z-score is train-only; no CO2 labels used.
                sc=StandardScaler().fit(X[tr]);T=sc.transform(X[tr]);V=sc.transform(X[test])
                cubes=[]
                for w in windows:
                    ids_w=w['idx'];d=cdist(V[:,ids_w],T[:,ids_w],'sqeuclidean')
                    cubes.append(d)
                allD=np.sum(cubes,axis=0);hit=lambda d: float(np.mean(ids[tr][np.argmin(d,axis=1)]==ids[test]))
                full=hit(allD)
                indiv=[hit(d) for d in cubes]
                ablate=[hit(allD-d) for d in cubes]
                info.append({'seed':seed,'fold':fold,'n_test_seen':len(test),'n_test':len(te),
                             'full':full,'band_only':indiv,'leave_band_out':ablate})
                bar.update(1)
    n=sum(q['n_test_seen'] for q in info)
    if not n:raise ValueError('No seen-ID test rows; cannot assess identity')
    avg=lambda key:np.sum([q['n_test_seen']*np.asarray(q[key]) for q in info],axis=0)/n
    full=float(avg('full'))
    b=avg('band_only');l=avg('leave_band_out')
    return {'full_accuracy':rnum(full),'n_seen_test_evaluations':n,
            'test_seen_fraction':rnum(n/max(sum(q['n_test'] for q in info),1)),
            'band_only_accuracy':[rnum(v) for v in b],
            'full_minus_leave_out':[rnum(v) for v in full-l],
            'folds':info}


def property_and_recovery(X,ids,groups,cent,ys,raw_C,valid,S,windows,a,previous):
    matched_groups=groups[valid];C=raw_C;F=cent[valid];y=ys[valid]
    M=len(matched_groups);ns=len(a.seeds)
    keys=['C','F_all','C+F_all']+[q+':'+w['name'] for w in windows for q in ('F','C+F')]
    pred={k:np.full((ns,M),np.nan) for k in keys}
    rdc=np.zeros((len(windows),),float);rd0=np.zeros_like(rdc)
    ss=np.zeros_like(rdc);s0=np.zeros_like(rdc)
    seeds=[];folds=[];matched_lookup={g:i for i,g in enumerate(matched_groups)}
    all_ids=np.asarray(ids)
    for si,seed in enumerate(tqdm(a.seeds,desc='Group transfer seeds',unit='seed')):
        for fold,(trrow,terow) in enumerate(previous.cv_splits(all_ids,seed,a.folds,'polymer_group')):
            tr=np.array([matched_lookup[g] for g in np.unique(all_ids[trrow]) if g in matched_lookup],int)
            te=np.array([matched_lookup[g] for g in np.unique(all_ids[terow]) if g in matched_lookup],int)
            if len(np.intersect1d(tr,te)):raise AssertionError('Polymer train/test overlap!')
            if len(tr)<12 or len(te)==0:raise ValueError('Insufficient matched test/train groups')
            chosen=inner_select(C,F,y,tr,windows,a,seed+fold*300,)
            sets=feature_sets(C,F,tr,te,windows,a,seed+fold*300+59)
            for k,(xt,xv) in sets.items():
                pred[k][si,te]=fit_ridge(xt,y[tr],xv,chosen[k])
            foldrec={'seed':seed,'fold':fold,'n_train_groups':len(tr),'n_test_groups':len(te),
                     'inner_selected_alpha':chosen,'test_group_ids':[str(v) for v in matched_groups[te]]}
            for k,w in enumerate(windows):
                ix=w['idx'];a1,a0=decode_band(C[tr],C[te],F[tr][:,ix],F[te][:,ix],
                                             a.recover_alpha,seed+fold*300+80+k)
                rdc[k]+=a1;rd0[k]+=a0
                if S is not None:
                    Svalid=S[valid]
                    b1,b0=decode_band(Svalid[tr],Svalid[te],F[tr][:,ix],F[te][:,ix],
                                             a.recover_alpha,seed+fold*300+180+k)
                    ss[k]+=b1;s0[k]+=b0
            folds.append(foldrec)
        for k,p in pred.items():
            if not np.isfinite(p[si]).all():raise AssertionError(f'OOF missing predictions: {k},seed={seed}')
        seeds.append({'seed':seed,'r2':{k:score(y,pred[k][si])['R2'] for k in keys}})
    mean_metrics={k:{'per_seed':[score(y,z) for z in pred[k]],
                     'R2_mean':rnum(np.mean([score(y,z)['R2'] for z in pred[k]])),
                     'MAE_mean':rnum(np.mean([score(y,z)['MAE'] for z in pred[k]]))} for k in keys}
    # Each polymer is a bootstrap unit; repeated seeds are NOT independent groups.
    errC=(pred['C']-y[None,:])**2
    conditional=[];rng=np.random.default_rng(130013)
    if a.bootstrap:
        boots=rng.integers(0,M,size=(a.bootstrap,M))
    else:boots=np.empty((0,M),int)
    for wi,w in enumerate(windows):
        k='C+F:'+w['name'];d=(errC-(pred[k]-y[None,:])**2).mean(0)
        # average per-polymer across repeated CV seeds before resampling polymers.
        gain=float(d.mean());ci=np.quantile(np.mean(d[boots],axis=1),[.025,.975]) if len(boots) else [np.nan,np.nan]
        gain_by_seed=np.mean(errC-(pred[k]-y[None,:])**2,axis=1)
        conditional.append({'window':w['name'],'paired_delta_MSE_positive_helpful':rnum(gain),
                'CI95_polymer_bootstrap':[rnum(ci[0]),rnum(ci[1])],
                'positive_seed_count':int(np.sum(gain_by_seed>0)),
                'gain_by_seed':[rnum(z) for z in gain_by_seed],
                'FTIR_only_R2_mean':mean_metrics['F:'+w['name']]['R2_mean'],
                'RDKit_plus_window_R2_mean':mean_metrics[k]['R2_mean']})
    rec={'RDKit':[rnum(1-rdc[k]/max(rd0[k],1e-12)) for k in range(len(windows))],
         'Polymer_encoder':([rnum(1-ss[k]/max(s0[k],1e-12)) for k in range(len(windows))]
                            if S is not None else None)}
    return {'n_matched_groups':M,'groups':[str(g) for g in matched_groups],
            'target_log10':[rnum(v) for v in y],
            'metrics':mean_metrics,'conditional':conditional,'recoverability':rec,
            'per_seed':seeds,'folds':folds,
            'OOF':{k:np.round(v,5).tolist() for k,v in pred.items()},
            'protocol':{'group_disjoint':True,'per_polymer_equal_weight':True,
                        'preprocessing_train_fold_only':True,'hyperparameters_inner_group_CV':True,
                        'recovery_fit_uses_no_CO2_labels':True,
                        'bootstrap_group_unit':'one polymer, mean gain across 5 seeds'}}


def draw(r,out,a):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.7,
        'axes.titlesize':11.5,'axes.labelsize':9.6,'xtick.labelsize':8.4,
        'ytick.labelsize':8.4,'legend.fontsize':8.0,'axes.linewidth':.85,
        'lines.linewidth':1.75,'lines.markersize':4.1,
        'xtick.major.width':.8,'ytick.major.width':.8,
        'xtick.major.size':3,'ytick.major.size':3,
        'savefig.facecolor':'white','figure.facecolor':'white'})
    fig,arr=plt.subplots(3,3,figsize=(18.3,13.4),layout='constrained')
    fig.get_layout_engine().set(w_pad=0.11,h_pad=0.12,wspace=0.045,hspace=0.075)
    fig.suptitle('4_latent_13d | Identity-relevant vs property-relevant FTIR information'
                 +(' | SYNTHETIC' if a.self_test else ''),fontsize=18,fontweight='bold')
    axs=arr.ravel();wid=[x['name'] for x in r['windows']];xx=np.arange(len(wid))
    ident=r['identity'];pr=r['transfer'];c=pr['conditional'];rec=pr['recoverability']
    ident_only=np.array(ident['band_only_accuracy'],float)
    idrop=np.array(ident['full_minus_leave_out'],float)
    gains=np.array([v['paired_delta_MSE_positive_helpful'] for v in c],float)
    cis=np.array([v['CI95_polymer_bootstrap'] for v in c],float)
    recovery=np.array(rec['RDKit'],float);srec=rec['Polymer_encoder']
    def panel(i,title,xlab='',ylab=''):
        ax=axs[i];ax.set_title(chr(97+i)+'  '+title,loc='left',fontweight='bold',pad=9)
        if xlab:ax.set_xlabel(xlab)
        if ylab:ax.set_ylabel(ylab)
        for edge in ('top','right'):ax.spines[edge].set_visible(False)
        ax.grid(axis='y',color='#e9edf1',lw=.6,zorder=0)
        ax.set_axisbelow(True)
        return ax
    def bandaxis(ax):
        ax.set_xticks(xx);ax.set_xticklabels(wid,rotation=39,ha='right',fontsize=8)
    # 1: standalone window identity
    ax=panel(0,'Single-window polymer-ID retrieval',ylab='Seen-polymer accuracy')
    ax.bar(xx,ident_only,color=COL['C'],width=.73)
    ax.axhline(ident['full_accuracy'],color=COL['GRAY'],lw=1.3,ls='--',label=f'All windows {ident["full_accuracy"]:.2f}')
    ax.set_ylim(0,1.05);bandaxis(ax);ax.legend(frameon=False,loc='upper right')
    # 2: ID ablation relevance
    ax=panel(1,'Identity information | leave-window-out',ylab='Full accuracy − ablated accuracy')
    ax.bar(xx,idrop,color=[COL['F'] if q>=0 else COL['NEG'] for q in idrop],width=.73)
    ax.axhline(0,color='#7f868e',lw=.85);bandaxis(ax)
    # 3: CV global prediction baselines
    ax=panel(2,'Unseen-polymer CO₂ prediction',ylab='OOF R² (group CV)')
    models=['C','F_all','C+F_all'];vals=[pr['metrics'][k]['R2_mean'] for k in models]
    ax.bar(np.arange(3),vals,color=[COL['C'],COL['F'],COL['MID']],width=.63)
    ax.set_xticks(np.arange(3),['RDKit','FTIR all','RDKit+FTIR']);ax.axhline(0,color='#888',lw=.85)
    for j,v in enumerate(vals):ax.text(j,v+(0.01 if v>=0 else -.04),f'{v:.3f}',ha='center',fontsize=9)
    # 4: conditional change versus C
    ax=panel(3,'FTIR conditional CO₂ utility beyond RDKit',ylab='ΔMSE vs RDKit (+ = improvement)')
    ax.bar(xx,gains,color=[COL['F'] if g>0 else COL['NEG'] for g in gains],width=.72)
    if np.isfinite(cis).all():
        ax.errorbar(xx,gains,yerr=[gains-cis[:,0],cis[:,1]-gains],fmt='none',ecolor='#333d47',lw=.9,capsize=2)
    ax.axhline(0,color='#70777e',lw=1);bandaxis(ax)
    # 5: decoding recoverability
    ax=panel(4,'Held-out FTIR band recoverability',ylab='Cross-polymer spectral R²')
    ax.plot(xx,recovery,'o-',color=COL['C'],label='RDKit → FTIR')
    if srec is not None:ax.plot(xx,np.array(srec,float),'s-',color=COL['S'],label='Polymer → FTIR')
    ax.axhline(0,color='#7a8086',lw=.8);bandaxis(ax);ax.legend(loc='best',frameon=False)
    # 6: relevance disentanglement
    ax=panel(5,'Identity and property are not the same score',xlab='Identity window-only accuracy',ylab='Conditional ΔMSE')
    ax.scatter(ident_only,gains,s=46,c=[COL['F'] if v>=0 else COL['NEG'] for v in gains],alpha=.85)
    for j,(x,y) in enumerate(zip(ident_only,gains)):
        ax.annotate(str(j+1),(x,y),xytext=(4,3),textcoords='offset points',fontsize=8)
    ax.axhline(0,color='#7d858d',lw=.8)
    # 7: recovery vs conditional value
    ax=panel(6,'Spectral recovery vs CO₂ usefulness',xlab='RDKit → FTIR recovery R²',ylab='Conditional ΔMSE')
    ax.scatter(recovery,gains,color=COL['C'],s=48,alpha=.85)
    if srec is not None:ax.scatter(srec,gains,color=COL['S'],marker='s',s=35,label='Polymer',alpha=.85);ax.legend(frameon=False)
    for j,(x,y) in enumerate(zip(recovery,gains)):
        ax.annotate(str(j+1),(x,y),xytext=(4,3),textcoords='offset points',fontsize=8)
    ax.axhline(0,color='#7d858d',lw=.8);ax.axvline(0,color='#a1aab0',lw=.65,ls='--')
    # 8: seed sensitivity of property benefit
    ax=panel(7,'Conditional gain stability across splits',xlab='Prespecified FTIR band',ylab='Seed')
    sm=np.array([q['gain_by_seed'] for q in c],float).T
    vmax=max(.03,float(np.nanquantile(np.abs(sm),.9)))
    im=ax.imshow(sm,aspect='auto',cmap='PuOr',vmin=-vmax,vmax=vmax,interpolation='nearest')
    ax.set_xticks(xx,wid,rotation=39,ha='right',fontsize=8)
    ax.set_yticks(np.arange(len(a.seeds)),[str(i) for i in a.seeds])
    cb=fig.colorbar(im,ax=ax,fraction=.045,pad=.025);cb.ax.tick_params(labelsize=8);cb.set_label('ΔMSE',fontsize=8)
    ax.grid(False)
    # 9: joint window-level picture
    ax=panel(8,'Spectral information: three distinct roles',xlab='Wavenumber window (cm⁻¹)')
    # Relative within-row standardization is display-only. The actual absolute values are elsewhere.
    tracks=[ident_only,idrop,gains,recovery];names=['ID retrieval','ID necessity','CO₂ utility','RDKit recovery']
    if srec is not None:tracks.append(np.array(srec,float));names.append('Polymer recovery')
    standardized=[]
    for vec in tracks:
        vec=np.asarray(vec,float);sd=np.std(vec)
        standardized.append((vec-np.mean(vec))/sd if sd>1e-12 else np.zeros_like(vec))
    im=ax.imshow(np.stack(standardized),cmap='PRGn',vmin=-2,vmax=2,aspect='auto',interpolation='nearest')
    ax.set_yticks(np.arange(len(names)),names)
    ax.set_xticks(xx,wid,rotation=39,ha='right',fontsize=8)
    cb=fig.colorbar(im,ax=ax,fraction=.045,pad=.025);cb.ax.tick_params(labelsize=8);cb.set_label('Row-wise z-score (display only)',fontsize=8)
    ax.grid(False)
    fig.savefig(out,dpi=a.dpi,facecolor='white',bbox_inches='tight');plt.close(fig)


def main():
    a=cli();root=Path(__file__).resolve().parent
    helper=root/'4_latent_13c_spectral_property_cliffs_audit.py'
    if not helper.is_file():
        raise FileNotFoundError(f'Requires existing Stage 13c data loader beside script: {helper}')
    old=import_module(helper,'stage13d_prior_13c')
    if a.self_test:
        tmp=Path(tempfile.mkdtemp(prefix='stage13d_selftest_'))
        a.input_dir=str(old.synth_source(tmp));a.output_dir=str(tmp/'4_latent_13d_outputs')
        a.seeds=[40,42];a.folds=3;a.inner_folds=2;a.bootstrap=50;a.encoder_mode='off'
        print('[13d] Synthetic self-test, not publishable research results')
    os.environ.setdefault('OMP_NUM_THREADS',str(a.threads));os.environ.setdefault('MKL_NUM_THREADS',str(a.threads))
    from threadpoolctl import threadpool_limits
    out=Path(a.output_dir).expanduser().resolve() if a.output_dir else root/'4_latent_13d_outputs'
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=a.threads):
        base=old.locate_source(root,a.input_dir)
        meta,link,tab=old.cohort(base,a.target)
        X,wave=old.read_spectra(base,link,meta)
        if a.preprocess=='spectrum_zscore':X=old.row_zscore(X)
        ids=meta.Item.to_numpy();groups=np.unique(ids)
        yrows=np.log10(meta[old.TARGETS[a.target]].to_numpy(float))
        cent=np.stack([X[ids==g].mean(0) for g in groups])
        ys=np.array([yrows[np.flatnonzero(ids==g)[0]] for g in groups])
        windows=predesign(wave)
        fps,fpi=old.gen_rdkit_fps(tab,groups,enabled=True)
        C,valid=group_fingerprint(fps,groups)
        S,encoder_info=load_emb(root,meta,groups,a)
        print(f'[13d] {len(ids)} spectra / {len(groups)} groups, {len(C)} RDKit matched;'
              f' {len(windows)} FTIR windows; encoder={encoder_info["status"]}')
        identity=identity_audit(X,ids,windows,a)
        transfer=property_and_recovery(X,ids,groups,cent,ys,C,valid,S,windows,a,old)
        report={'stage':STAGE,'target':a.target,'self_test':a.self_test,
            'n_spectra':len(ids),'n_polymers':len(groups),'n_rdkit_matched':int(valid.sum()),
            'n_repeated_polymers':int((meta.groupby('Item').size()>1).sum()),
            'data_source':{'base':str(base),'Dataset_sha256':old.file_hash(base/'data/bath1709/Dataset.csv'),
                           'graphs_sha256':old.file_hash(base/'data/bath1709/graphs.csv')},
            'parameters':{'seeds':a.seeds,'folds':a.folds,'inner_folds':a.inner_folds,'preprocess':a.preprocess,
                'f_dim':a.f_dim,'c_dim':a.c_dim,'window_dim':a.window_dim,
                'recover_alpha':a.recover_alpha,'bootstrap':a.bootstrap,'threads':a.threads,
                'alpha_grid':list(ALPHAS)},
            'windows':[{'name':w['name'],'lo':w['lo'],'hi':w['hi'],
                        'n_wavenumbers':len(w['idx'])} for w in windows],
            'identity':identity,'transfer':transfer,'encoder':encoder_info,
            'rdkit_audit':fpi,
            'validation':{'same_source_as_13c':True,'identity_evaluated_only_on_seen_polymers':True,
                'CO2_outer_polymer_group_disjoint':True,'CO2_PCA_fit_train_groups_only':True,
                'inner_hyperparameter_selection_no_outer_labels':True,
                'cross_modal_recovery_no_outer_labels':True,
                'same_125_matched_groups_for_property_and_recovery':True},
            'limitations':[
                'Identity retrieval is CLOSED-SET and evaluated only when a polymer occurs in random-split train and test.',
                'The polymer has one measured CO2 label shared by repeated FTIR spectra.',
                'Property-conditioned window scores compare a particular 24D Morgan PCA + Ridge baseline; not all possible models.',
                'Bandwise inference is exploratory with multiple overlapping scientific hypotheses and correlated windows.',
                'Window-only ID and conditional CO2 value answer different tasks; do not compare raw magnitudes as equivalent quantities.',
                'Per-band reconstruction R2 uses group-centroid FTIR and a fixed ridge alpha; sample-state / instrumentation may affect its meaning.',
                'Polymer encoder is optional and may be skipped if the historical WPSMILES checkpoint/loader cannot be used.',
                'Historical Stage1R-A encoder uses SMILES proxy inputs that do not reproduce WPSMILES pretraining exactly.',
                'Polymer ID can be confounded with measurement batch/source; independent-source identity transfer untested.',
                'No test labels used to select the best window; posthoc spectral band differences are not causal mechanism.',
                'The same 129 polymers appear in five CV repetitions; seed scores are correlated.'
            ]}
        png=out/(STAGE+'.png');js=out/(STAGE+'.json')
        draw(report,png,a)
        s=json.dumps(jsonable(report),ensure_ascii=False,separators=(',',':'),allow_nan=False)
        if len(s.encode('utf-8'))>=LIMIT:
            png.unlink(missing_ok=True)
            raise ValueError('13d JSON >10 MB; unexpected output size')
        js.write_text(s,encoding='utf-8')
        assert png.is_file() and js.is_file()
        print(f'[13d] Identity full={identity["full_accuracy"]:.3f}; '
              f'RDKit R²={transfer["metrics"]["C"]["R2_mean"]:.3f}; '
              f'FTIR R²={transfer["metrics"]["F_all"]["R2_mean"]:.3f}; '
              f'RDKit+FTIR R²={transfer["metrics"]["C+F_all"]["R2_mean"]:.3f}')
        print(f'[13d] PNG={png}\n[13d] JSON={js} ({len(s)/1e6:.3f} MB)')


if __name__=='__main__':main()
