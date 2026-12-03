#!/usr/bin/env python3
"""4_latent_12e | Predicting whether multimodal fusion is worth it.

Question: Can *train-only* preflight evidence predict if adding frozen polymer
Transformer (S), experimental FTIR (F), or both to RDKit (C) will improve
held-out unseen-polymer CO2 permeability regression?

Strategy:
  - Preserve 12d's actual input loader, 111-group cohort and split protocol.
  - For each outer train set, build honest cross-validated candidate forecasts:
    each assessment fold tunes its candidate on a smaller, disjoint training
    partition. Every preflight correction / signal is therefore train-only.
  - Compare C baseline to six prespecified compositions (direct/conditional),
    predict their outer-test utility and allow rejection of all modalities.
  - Evaluate neutral, cautious, and strict acceptance policies on the outer
    unseen-polymer fold; compare selection reliability to never/always fuse.
  - No Transformer fine-tuning, no test-label-informed selection.

Depends on project sibling files:
   4_latent_12d_mechanistic_negative_transfer_audit.py
   4_latent_12b_variance_property_relevance_audit.py
   4_latent_11d_matched_polymer_property_delta_learning.py
as well as historical 11c/11d JSON and the pretrained encoder checkpoint,
exactly as for 12d. Default is CPU and the same five seeded 5-fold grouped CV.
Creates exactly ONE PNG + ONE JSON (<10MB) in 4_latent_12e_outputs.

For fast isolated smoke test:
 python 4_latent_12e_multimodal_composability_audit.py --self-test --seeds 40 --folds 3 --assessment-folds 3 --inner-folds 2 --bootstrap 80 --dpi 100
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE = '4_latent_12e_multimodal_composability_audit'
BASE = '4_latent_12d_mechanistic_negative_transfer_audit'
AUX = '4_latent_12b_variance_property_relevance_audit'
KEY_C = 'R:C'
DIRECT = ('R:C+S', 'R:C+F', 'R:C+S+F')
CORRECTION = ('EC:Sres', 'EC:Fres', 'EC:Both')
ADMIT = DIRECT + CORRECTION
DIAGNOSTIC = ('R:S','R:F','R:C+Sshared','R:C+Sprivate','R:C+Fshared','R:C+Fprivate',
              'R:C+Srepeat','R:C+Sgaussian')
METHODS = (KEY_C,) + ADMIT + DIAGNOSTIC
POLICIES = ('neutral','cautious','strict','single_view_proxy')
COLORS = {'C':'#7a8795','S':'#3a85a9','F':'#bc8e4e','S+F':'#258c78',
          'neutral':'#4b81a9','cautious':'#318d79','strict':'#9b79a9'}
EPS=1e-12

def parse_args():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for field in ('root','reference-11c','reference-11d','input-dir','checkpoint',
                  'audit-json','output-dir'):
        p.add_argument('--'+field)
    p.add_argument('--target',choices=['CO2'],default='CO2')
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    p.add_argument('--seeds',type=int,nargs='+',default=[40,42,123,2025,2026])
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--assessment-folds',type=int,default=3,
                   help='Training-only preflight assessment folds; inner-folds tunes their models.')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--s-dim',type=int,default=32)
    p.add_argument('--f-dim',type=int,default=24)
    p.add_argument('--shared-rank',type=int,default=4)
    p.add_argument('--map-alpha',type=float,default=3.)
    p.add_argument('--bootstrap',type=int,default=2000,
                   help='Fixed OOF group bootstrap for final paired gains')
    p.add_argument('--preflight-bootstrap',type=int,default=300,
                   help='Bootstrap samples per outer-train preflight; strict uncertainty rule')
    p.add_argument('--strict-quantile',type=float,default=.20,
                   help='Lower quantile required >0 to admit a composition in strict policy')
    p.add_argument('--min-gain',type=float,default=0.,
                   help='Minimum train-only normalized positive predicted improvement')
    p.add_argument('--dpi',type=int,default=260)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--self-test-case',choices=['redundant','complementary'],default='redundant')
    a=p.parse_args()
    a.cached_geometry=False;a.grade_a_only=False
    if min(a.folds,a.inner_folds,a.assessment_folds,a.threads,a.bootstrap,
           a.preflight_bootstrap,a.dpi,a.s_dim,a.f_dim,a.shared_rank)<1:
        p.error('Number of folds, bootstrap draws, threads, dimensions and dpi must be positive.')
    if a.folds<2 or a.inner_folds<2 or a.assessment_folds<2 or a.shared_rank>=min(a.s_dim,a.f_dim):
        p.error('Invalid split or shared-space rank configuration.')
    if not 0<a.strict_quantile<.5 or a.min_gain<0 or len(set(a.seeds))!=len(a.seeds):
        p.error('Invalid strict quantile, min gain, or duplicate seeds.')
    return a

def clean(v):
    if isinstance(v,dict):return {str(k):clean(z) for k,z in v.items()}
    if isinstance(v,(tuple,list)):return [clean(z) for z in v]
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float):return round(v,8) if np.isfinite(v) else None
    return v

def choose_min(loss):
    return min(loss,key=lambda k:(loss[k],str(k)))

def grid_predictions(rep,y,base_alpha,seed,aux,correction_inner):
    """Fit candidate grids once on a fit partition; no validation targets."""
    scores={KEY_C:{(al,):p for al,p in aux.ridge_grids(*rep['C'],y).items()}}
    for key in DIRECT+DIAGNOSTIC:
        f=key.split(':',1)[1]
        scores[key]={(al,):p for al,p in aux.ridge_grids(*rep[f],y).items()}
    # Layered correction: train C out-of-fold predictions are generated within
    # this fit partition, then a ridge maps C-unrecoverable S/F to the C error.
    corr=aux.correction_grids(rep,y,seed,base_alpha,correction_inner)
    for name in CORRECTION:
        scores[name]={tuple(k):v for k,v in corr[name].items()}
    return scores

def fit_then_predict(C,S,F,y,fit_idx,val_idx,a,b,aux,seed,tune_folds):
    """Predict each candidate on unseen val_idx with tune folds INSIDE fit_idx.

    Alpha/hyperparameters are selected without seeing the val_idx labels.
    The outer method itself is independent of the outer-test labels.
    """
    fit_idx=np.asarray(fit_idx,int);val_idx=np.asarray(val_idx,int)
    if len(np.intersect1d(fit_idx,val_idx)):
        raise AssertionError('Fit/validation groups overlap')
    splits=list(KFold(tune_folds,shuffle=True,random_state=int(seed%2147483647)).split(fit_idx))
    inner=[];loss=defaultdict(lambda:defaultdict(float))
    for j,(sub0,sub1) in enumerate(splits):
        it=fit_idx[sub0];iv=fit_idx[sub1]
        rep,rec=aux.representations(C,S,F,it,iv,a,int(seed+j*31+991),b)
        inner.append((rep,it,iv))
        for al,pred in aux.ridge_grids(*rep['C'],y[it]).items():
            loss[KEY_C][(al,)]+=float(np.sum((y[iv]-pred)**2))
        for key in DIRECT+DIAGNOSTIC:
            name=key.split(':',1)[1]
            for al,pred in aux.ridge_grids(*rep[name],y[it]).items():
                loss[key][(al,)]+=float(np.sum((y[iv]-pred)**2))
    chosen={k:choose_min(v) for k,v in loss.items()}
    base_alpha=chosen[KEY_C][0]
    for j,(rep,it,iv) in enumerate(inner):
        corr=aux.correction_grids(rep,y[it],int(seed+j*53+1201),base_alpha,min(tune_folds,a.inner_folds))
        for name in CORRECTION:
            for hp,pred in corr[name].items():
                loss[name][tuple(hp)]+=float(np.sum((y[iv]-pred)**2))
    for name in CORRECTION:chosen[name]=choose_min(loss[name])
    rep,rec=aux.representations(C,S,F,fit_idx,val_idx,a,int(seed+127003),b)
    options=grid_predictions(rep,y[fit_idx],base_alpha,int(seed+130007),aux,min(tune_folds,a.inner_folds))
    preds={name:np.asarray(opts[chosen[name]],float).ravel() for name,opts in options.items()}
    for k,v in preds.items():
        if len(v)!=len(val_idx) or not np.isfinite(v).all():
            raise AssertionError(f'Nonfinite or misshaped prediction: {k}')
    recs={k:float(rec[k]) for k in ('C_to_S32','C_to_F24','CS_to_F24')}
    return preds,chosen,recs

def preflight(C,S,F,y,tr,a,b,aux,seed):
    """Train-only assessment (K-fold), each assessment fit independently tuned."""
    n=len(tr);oof={k:np.full(n,np.nan) for k in METHODS};fold_ids=np.full(n,-1,int)
    diag=[];alphas=[]
    for j,(ti,vi) in enumerate(KFold(a.assessment_folds,shuffle=True,random_state=int(seed%2147483647)).split(tr)):
        # Each preflight model's own hyperparameters are tuned exclusively on ti.
        subtr=tr[ti];subval=tr[vi]
        pred,chosen,rec=fit_then_predict(C,S,F,y,subtr,subval,a,b,aux,
                                         seed+1009*j+101,a.inner_folds)
        for name in METHODS:oof[name][vi]=pred[name]
        fold_ids[vi]=j;diag.append(rec);alphas.append(chosen)
    if np.any(fold_ids<0) or any(not np.isfinite(v).all() for v in oof.values()):
        raise AssertionError('Incomplete train-only preflight OOF')
    truth=y[tr];base=oof[KEY_C];err=truth-base
    base_mse=float(np.mean(err**2))
    # Preflight utility is normalized by preflight C MSE; DIFFERENT from R2.
    gain={};sq={};alignment={};foldpositive={};lcb={}
    rng=np.random.default_rng(seed+113)
    idx=rng.integers(0,n,size=(a.preflight_bootstrap,n))
    for name in ADMIT:
        delta=oof[name]-base
        correction_cost=delta**2
        benefit=2*err*delta
        net=benefit-correction_cost
        gain[name]=float(np.mean(net)/max(base_mse,EPS))
        sq[name]=float(np.mean(correction_cost))
        alignment[name]=float(np.mean(err*delta))
        vals=np.mean(net[idx],axis=1)/max(base_mse,EPS)
        lcb[name]=float(np.quantile(vals,a.strict_quantile))
        foldpositive[name]=int(sum(np.mean(net[fold_ids==j])>0 for j in range(a.assessment_folds)))
        if abs(float(np.mean((truth-base)**2-(truth-oof[name])**2))-np.mean(net))>1e-8:
            raise AssertionError('Preflight error decomposition mismatch')
    # INDEPENDENT PREFUSION SCREEN: only fit C, S, F SEPARATELY.
    # Crossfit shrinkage weights between existing single-view forecasts; the
    # screened decision does NOT use any C+S/C+F/C+S+F models' CV errors.
    # Evaluate each shrinkage on a preflight assessment fold omitted from
    # fitting that fold's alpha (prevents self-optimization of its own score).
    blended={'R:C+S':oof['R:S'], 'R:C+F':oof['R:F'],
             'R:C+S+F':(oof['R:S']+oof['R:F'])/2}
    prefusion={}
    for key,single in blended.items():
        d=single-base
        delta_meta=np.zeros_like(d)
        alpha_by_fold=[]
        for j in range(a.assessment_folds):
            other=fold_ids!=j;hold=~other
            al=float(np.clip(np.dot(err[other],d[other]) /
                             max(float(np.dot(d[other],d[other])),EPS),0.,1.))
            alpha_by_fold.append(al)
            delta_meta[hold]=al*d[hold]
        gains=2*err*delta_meta-delta_meta**2
        vals=np.mean(gains[idx],axis=1)/max(base_mse,EPS)
        prefusion[key]={'gain':float(np.mean(gains)/max(base_mse,EPS)),
                        'lower_quantile':float(np.quantile(vals,a.strict_quantile)),
                        'positive_folds':int(sum(np.mean(gains[fold_ids==j])>0 for j in range(a.assessment_folds))),
                        'crossfit_weights':alpha_by_fold,
                        'error_alignment':float(np.mean(err*delta_meta)),
                        'correction_cost':float(np.mean(delta_meta**2))}
    recov={key:float(np.mean([d[key] for d in diag])) for key in diag[0]}
    # Exploratory synergy: gain(C+S+F) minus max gains of C+S and C+F.
    # This is a *predictive* advantage, NOT PID/synergistic information.
    syn=gain['R:C+S+F']-max(0.,gain['R:C+S'],gain['R:C+F'])
    return {'gain':gain,'lower_quantile':lcb,'folds_positive':foldpositive,
            'cost':sq,'alignment':alignment,'base_mse':base_mse,
            'recoverability':recov,'synergy':float(syn),'prefusion':prefusion,
            'oof_pred':oof,'tune_selections':alphas}

def policies(pre,a):
    g=pre['gain'];lc=pre['lower_quantile'];npos=pre['folds_positive']
    def pick(allowed):
        if not allowed:return KEY_C
        return max(allowed,key=lambda k:(g[k],-ADMIT.index(k)))
    neutral=pick([k for k in ADMIT if g[k]>a.min_gain])
    cautious=pick([k for k in ADMIT if g[k]>a.min_gain and npos[k]>=(a.assessment_folds+1)//2])
    strict=pick([k for k in ADMIT if g[k]>a.min_gain and lc[k]>0 and npos[k]>=(a.assessment_folds+1)//2])
    proxy={key:pre['prefusion'][key] for key in DIRECT}
    eligible=[key for key in DIRECT if proxy[key]['gain']>a.min_gain and
              proxy[key]['positive_folds']>=(a.assessment_folds+1)//2]
    diagnostic_choice=max(eligible,key=lambda k:(proxy[k]['gain'],-DIRECT.index(k))) if eligible else KEY_C
    return {'neutral':neutral,'cautious':cautious,'strict':strict,
            'single_view_proxy':diagnostic_choice}

def OOF_metrics(y,p,baseline):
    ns,n=p.shape
    if np.isnan(p).any():raise AssertionError('OOF predictions incomplete')
    sse=np.sum((p-y[None,:])**2,axis=1)
    denom=np.sum((y[None,:]-baseline)**2,axis=1)
    common=np.sum((y-y.mean())**2)
    return {'R2':float(np.mean(1-sse/max(common,EPS))),
            'OOF_skill':float(np.mean(1-sse/np.maximum(denom,EPS))),
            'MAE':float(np.mean(np.abs(p-y[None,:]))),
            'R2_by_seed':list(1-sse/max(common,EPS))}

def corr_safe(x,z):
    x=np.asarray(x,float);z=np.asarray(z,float)
    ok=np.isfinite(x)&np.isfinite(z)
    if ok.sum()<5 or np.std(x[ok])<1e-12 or np.std(z[ok])<1e-12:return None
    return float(spearmanr(x[ok],z[ok]).statistic)

def audit(a,b,aux,C,S,F,y):
    n=len(y);ns=len(a.seeds)
    methods=list(METHODS)+['policy:'+k for k in POLICIES]
    forecasts={k:np.full((ns,n),np.nan) for k in methods}
    base_trainmean=np.full((ns,n),np.nan)
    covered=np.zeros((ns,n),int)
    records=[];t=0
    for seed,fold,tr,te,_ in b.splits(a,y,np.empty((0,2),int),[],False):
        si=a.seeds.index(seed);tr=np.asarray(tr,int);te=np.asarray(te,int)
        if len(np.intersect1d(tr,te)):raise AssertionError('Outer group leakage')
        pre=preflight(C,S,F,y,tr,a,b,aux,int(seed*5003+fold*131+13))
        selected=policies(pre,a)
        pp,hyp,rec=fit_then_predict(C,S,F,y,tr,te,a,b,aux,
                                     int(seed*5003+fold*131+717),a.inner_folds)
        for k in METHODS:forecasts[k][si,te]=pp[k]
        for policy,chosen in selected.items():forecasts['policy:'+policy][si,te]=pp[chosen]
        base_trainmean[si,te]=y[tr].mean();covered[si,te]+=1
        # Actual held-out gains are calculated ONLY AFTER all choices are frozen.
        e=y[te]-pp[KEY_C];actual={};test_cost={};test_alignment={}
        basems=float(np.mean(e*e))
        for key in ADMIT:
            delta=pp[key]-pp[KEY_C]
            benefit=float(2*np.mean(e*delta));cost=float(np.mean(delta*delta))
            actual[key]=(benefit-cost)/max(basems,EPS)
            test_cost[key]=cost;test_alignment[key]=benefit/2
            if abs((benefit-cost)-float(np.mean(e**2-(y[te]-pp[key])**2)))>1e-8:
                raise AssertionError('Outer held-out error decomposition mismatch')
        actual_syn=actual['R:C+S+F']-max(0.,actual['R:C+S'],actual['R:C+F'])
        rec_row={'seed':int(seed),'fold':int(fold),'n_outer_train':len(tr),'n_outer_test':len(te),
                 'preflight_gain':pre['gain'],'preflight_lower_quantile':pre['lower_quantile'],
                 'preflight_positive_folds':pre['folds_positive'],
                 'preflight_correction_cost':pre['cost'],
                 'preflight_error_alignment':pre['alignment'],
                 'preflight_base_mse':pre['base_mse'],
                 'preflight_recoverability':pre['recoverability'],
                 'preflight_synergy':pre['synergy'],
                 'single_view_prefusion_diagnostics':pre['prefusion'],
                 'selected':selected,
                 'outer_gain_posthoc':actual,
                 'outer_correction_cost_posthoc':test_cost,
                 'outer_error_alignment_posthoc':test_alignment,
                 'outer_synergy_posthoc':actual_syn,
                 'outer_hyperparameters':hyp}
        records.append(rec_row)
        t+=1
        if t%3==0:print(f'[12e] {t}/{ns*a.folds} outer cells complete; latest cautious={selected["cautious"]}',flush=True)
    if not np.all(covered==1) or any(not np.isfinite(v).all() for v in forecasts.values()):
        raise AssertionError('Outer coverage or finite prediction check failed')
    metrics={k:OOF_metrics(y,p,base_trainmean) for k,p in forecasts.items()}
    rng=np.random.default_rng(12501)
    W=rng.multinomial(n,np.ones(n)/n,size=a.bootstrap)
    bd=W@np.mean((y-base_trainmean)**2,axis=0)
    gains={}
    for k in methods[1:]:
        dd=np.mean((y-forecasts[KEY_C])**2-(y-forecasts[k])**2,axis=0)
        boot=(W@dd)/np.maximum(bd,EPS)
        gains[k]={'OOF_gain':float(dd.sum()/max(float(np.mean((y-base_trainmean)**2,axis=0).sum()),EPS)),
                  'CI95':list(np.quantile(boot,[.025,.975])),
                  'positive_seeds':int(np.sum(np.sum((y-forecasts[KEY_C])**2-(y-forecasts[k])**2,axis=1)>0))}
    detection={};n_positive=0
    for k in ADMIT:
        exp=np.array([r['preflight_gain'][k] for r in records]);
        truth=np.array([r['outer_gain_posthoc'][k] for r in records]);
        pred=exp>a.min_gain;actual=truth>0
        tp=int(np.sum(pred&actual));fp=int(np.sum(pred&~actual));fn=int(np.sum(~pred&actual));tn=int(np.sum(~pred&~actual))
        detection[k]={'predicted_gain_mean':float(np.mean(exp)),
                      'outer_gain_mean_posthoc':float(np.mean(truth)),
                      'gain_spearman':corr_safe(exp,truth),
                      'TP':tp,'FP':fp,'TN':tn,'FN':fn,
                      'precision':tp/max(tp+fp,1),
                      'negative_predictive_value':tn/max(tn+fn,1),
                      'accuracy':(tp+tn)/len(records),
                      'actual_beneficial_fraction':float(np.mean(actual))}
    prefusion_detection={}
    for k in DIRECT:
        g=np.array([r['single_view_prefusion_diagnostics'][k]['gain'] for r in records])
        truth=np.array([r['outer_gain_posthoc'][k] for r in records])
        pred=g>a.min_gain;actual=truth>0
        prefusion_detection[k]={'gain_spearman':corr_safe(g,truth),
                                'TP':int(np.sum(pred&actual)), 'FP':int(np.sum(pred&~actual)),
                                'TN':int(np.sum(~pred&~actual)), 'FN':int(np.sum(~pred&actual)),
                                'accuracy':float(np.mean(pred==actual))}
    policy={}
    for pol in POLICIES:
        take=[r['selected'][pol] for r in records];counts=dict(Counter(take))
        accepted=sum(v for k,v in counts.items() if k!=KEY_C)
        # Binary per-outer-cell caution: sparse and repeated across seeds.
        errors=[r['outer_gain_posthoc'][r['selected'][pol]] for r in records if r['selected'][pol]!=KEY_C]
        policy[pol]={'selected':counts,'admitted_fraction':accepted/len(records),
                    'harmful_admitted_fraction':float(np.mean(np.array(errors)<0)) if errors else None,
                    'heldout_R2':metrics['policy:'+pol]['R2'],
                    'heldout_gain':gains['policy:'+pol]['OOF_gain']}
    synergy={'preflight_mean':float(np.mean([r['preflight_synergy'] for r in records])),
             'posthoc_outer_mean':float(np.mean([r['outer_synergy_posthoc'] for r in records])),
             'both_positive_preflight_fraction':float(np.mean([r['preflight_synergy']>0 for r in records])),
             'preflight_posthoc_spearman':corr_safe([r['preflight_synergy'] for r in records],[r['outer_synergy_posthoc'] for r in records])}
    recov={k:float(np.mean([r['preflight_recoverability'][k] for r in records])) for k in records[0]['preflight_recoverability']}
    return {'n_groups':n,'representation_dimensions':{'C':C.shape[1],'S':S.shape[1],'F_original':F.shape[1]},
            'metrics':metrics,'paired_gains_vs_C':gains,'cells':records,
            'gain_sign_detection':detection,'prefusion_proxy_detection':prefusion_detection,'policies':policy,'predictive_synergy':synergy,
            'train_only_recoverability':recov,'y':y,'OOF_predictions':forecasts,
            'checks':{'outer_disjoint_groups':True,'preflight_never_sees_outer_labels':True,
                      'preflight_assessment_models_have_internal_tuning':True,
                      'train_only_crossfit_C_residual_targets':True,
                      'all_outer_groups_once_per_seed':True,
                      'fusion_admission_may_choose_C_only':True,
                      'outer_predictions_are_never_used_for_selection':True,
                      'predicted_gain_is_not_mutual_information_or_PID':True,
                      'prediction_sign_diagnostic_is_posthoc_only':True}}

def plot(r,dest,a):
    fig,axes=plt.subplots(4,3,figsize=(20,17),layout='constrained')
    axes=axes.ravel()
    fig.suptitle('4_latent_12e | Can we predict when multimodal fusion is worth it?'+
                 (' | SYNTHETIC TEST' if a.self_test else ''),fontsize=18,weight='bold')
    def ttl(i,t):axes[i].set_title(f'{chr(97+i)}  {t}',loc='left',weight='bold',fontsize=11)
    def bars(i,keys,values,colors=None,rotate=35):
        x=np.arange(len(keys));axes[i].bar(x,values,color=colors or '#4b81a9',width=.72)
        axes[i].set_xticks(x,keys,rotation=rotate,ha='right',fontsize=8)
        axes[i].axhline(0,lw=.7,color='.5')
    met=r['metrics'];cells=r['cells'];det=r['gain_sign_detection']
    ttl(0,'Unseen-polymer predictive performance')
    labels=['RDKit','+ S','+ F','+ S+F','C+ S-shared','C+ F-shared']
    keys=[KEY_C]+list(DIRECT)+['R:C+Sshared','R:C+Fshared']
    bars(0,labels,[met[k]['R2'] for k in keys],['#7a8795','#3a85a9','#bc8e4e','#258c78','#74a0b5','#ccaf79']);axes[0].set_ylabel('Held-out R²')
    ttl(1,'Preflight predicted vs outer actual utility')
    for m,col in zip(DIRECT,('#3a85a9','#bc8e4e','#258c78')):
        pre=[c['preflight_gain'][m] for c in cells];actual=[c['outer_gain_posthoc'][m] for c in cells]
        axes[1].scatter(pre,actual,s=22,alpha=.63,label=m.split(':')[1],color=col)
    axes[1].axhline(0,color='.5',lw=.8);axes[1].axvline(0,color='.5',lw=.8)
    axes[1].set(xlabel='Training-only predicted fractional ΔMSE benefit',ylabel='Outer actual fractional benefit');axes[1].legend(fontsize=8)
    ttl(2,'Benefit-sign detection: joint CV vs single-view proxy')
    labels=['+S','+F','+S+F','Corr S','Corr F','Corr SF']
    xp=np.arange(len(ADMIT));axes[2].bar(xp-.18,[det[k]['precision'] for k in ADMIT],.36,label='Precision',color='#3a85a9')
    axes[2].bar(xp+.18,[det[k]['accuracy'] for k in ADMIT],.36,label='Accuracy',color='#258c78')
    axes[2].set_xticks(xp,labels,rotation=32,ha='right',fontsize=8);axes[2].set_ylim(0,1.05);axes[2].legend(fontsize=8)
    ttl(3,'Conditional utility vs C: train-only estimates')
    for i,k in enumerate(ADMIT):
        vals=np.array([c['preflight_gain'][k] for c in cells]);
        yy=i;axes[3].plot([np.quantile(vals,.1),np.quantile(vals,.9)],[yy,yy],color='#258c78',lw=2)
        axes[3].plot(np.median(vals),yy,'o',color='#258c78')
    axes[3].set_yticks(np.arange(len(ADMIT)),labels,fontsize=9);axes[3].invert_yaxis();axes[3].axvline(0,color='.4',lw=.8)
    axes[3].set_xlabel('10th–90th percentile / median estimated relative gain')
    ttl(4,'Does S+F provide additional predictive synergy?')
    synpre=[c['preflight_synergy'] for c in cells];syntrue=[c['outer_synergy_posthoc'] for c in cells]
    axes[4].scatter(synpre,syntrue,color='#258c78',s=27,alpha=.65)
    axes[4].axhline(0,color='.5');axes[4].axvline(0,color='.5')
    axes[4].set(xlabel='Preflight synergy proxy',ylabel='Outer synergy proxy')
    ttl(5,'Cross-modal recoverability vs utility')
    for key,recname,color in [('R:C+S','C_to_S32','#3a85a9'),('R:C+F','C_to_F24','#bc8e4e')]:
        axes[5].scatter([c['preflight_recoverability'][recname] for c in cells],
                        [c['outer_gain_posthoc'][key] for c in cells],label=recname,color=color,alpha=.65,s=25)
    axes[5].axhline(0,color='.5');axes[5].set(xlabel='Train-only cross-modal recovery R²',ylabel='Outer relative utility');axes[5].legend(fontsize=8)
    ttl(6,'When is a correction more useful than its cost?')
    lab=['S','F','S+F'];xx=np.arange(3)
    cost=[np.mean([c['outer_correction_cost_posthoc'][k] for c in cells]) for k in DIRECT]
    bene=[2*np.mean([c['outer_error_alignment_posthoc'][k] for c in cells]) for k in DIRECT]
    axes[6].bar(xx-.19,cost,.38,color='#bc8e4e',label='Cost E[δ²]')
    axes[6].bar(xx+.19,bene,.38,color='#258c78',label='Corrective value 2E[eδ]')
    axes[6].set_xticks(xx,lab);axes[6].legend(fontsize=8)
    ttl(7,'Which composition do train-only policies select?')
    order=[KEY_C]+list(ADMIT);bottom=np.zeros(len(POLICIES));xx=np.arange(len(POLICIES))
    colors=['#7a8795','#3a85a9','#bc8e4e','#258c78','#94b8cb','#d0b17d','#7bbaaa']
    for k,col in zip(order,colors):
        vals=np.array([r['policies'][p]['selected'].get(k,0)/len(cells) for p in POLICIES]);
        axes[7].bar(xx,vals,bottom=bottom,color=col,label=k.replace('R:C+','+').replace('EC:','Corr '));bottom+=vals
    axes[7].set_xticks(xx,POLICIES);axes[7].set_ylabel('Fraction of outer cells');axes[7].legend(fontsize=6,ncol=2,loc='upper left')
    ttl(8,'Decision policies vs never and always fuse')
    keys=[KEY_C]+list(DIRECT)+['policy:'+p for p in POLICIES]
    lab=['C','C+S','C+F','C+S+F','neutral','cautious','strict','single-view']
    bars(8,lab,[met[k]['R2'] for k in keys],['#7a8795','#3a85a9','#bc8e4e','#258c78','#4b81a9','#318d79','#9b79a9','#bc8e4e']);axes[8].set_ylabel('Held-out R²')
    ttl(9,'Mistaken admissions / rejected beneficial options')
    x=np.arange(len(POLICIES));tp=np.array([r['policies'][p]['admitted_fraction'] for p in POLICIES]);
    harm=[r['policies'][p]['harmful_admitted_fraction'] or 0 for p in POLICIES]
    axes[9].bar(x-.2,tp,.4,color='#3a85a9',label='Admitted fraction')
    axes[9].bar(x+.2,harm,.4,color='#bc8e4e',label='Harmful among admitted')
    axes[9].set_xticks(x,['neutral','cautious','strict','single-view'],rotation=15);axes[9].set_ylim(0,1.05);axes[9].legend(fontsize=8)
    ttl(10,'Paired gain vs RDKit | grouped bootstrap')
    order=['R:C+S','R:C+F','R:C+S+F']+['policy:'+p for p in POLICIES]
    lab=['Always S','Always F','Always S+F','Neutral','Cautious','Strict','Single-view screen']
    for j,k in enumerate(order):
        g=r['paired_gains_vs_C'][k];axes[10].plot(g['CI95'],[j,j],'-',color='#258c78',lw=2)
        axes[10].plot(g['OOF_gain'],j,'o',color='#258c78',ms=4)
    axes[10].set_yticks(range(len(order)),lab,fontsize=9);axes[10].invert_yaxis();axes[10].axvline(0,color='.4');axes[10].set_xlabel('Fixed OOF gain / 95% CI (unadjusted)')
    ttl(11,'Protocol and interpretation limits');axes[11].axis('off')
    s=[f"Groups {r['n_groups']} | seeds {len(a.seeds)} | outer {a.folds}-fold",
       f'Train-only assessment {a.assessment_folds}-fold; each model tuned on {a.inner_folds}-fold',
       'C-only is an exact selectable fallback; no test-guided gating',
       '6 joint candidates plus a single-view-only prefusion screen',
       'C -> S/F recoverability measured without outer labels',
       'Extra shared/private controls NOT admitted by selector',
       'Target labels needed for preflight: not zero-shot composability',
       'Conditional correction requires train-only C crossfitting',
       'F samples nominally matched; no true replicate reliability metadata',
       'Repeated seeded folds are dependent; exploratory CI',
       'Predictive synergy proxy is NOT PID or mutual information',
       'The single-view gate uses only C/S/F independent OOF forecasts',
       'Do not pick policies after observing this evaluation.']
    axes[11].text(.02,.98,'\n\n'.join(s),transform=axes[11].transAxes,va='top',fontsize=9)
    fig.savefig(dest,dpi=a.dpi);plt.close(fig)

def main():
    a=parse_args();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_12e_self_test_outputs' if a.self_test else '4_latent_12e_outputs')
    out.mkdir(parents=True,exist_ok=True)
    # Reuse the exact 12d representations and 12b/11d project data interface.
    import importlib.util
    def load(path,name):
        spec=importlib.util.spec_from_file_location(name,path)
        if spec is None or spec.loader is None:raise FileNotFoundError(path)
        mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
        return mod
    aux=load(root/(BASE+'.py'),'latent12d_for12e')
    b=load(root/(AUX+'.py'),'latent12b_for12e')
    if a.self_test:
        C,S,F,y,groups,grid,source,names=aux.synthetic(a)
        if a.self_test_case=='complementary':
            # Newly informative source dimension independent of C: should
            # make fusion worth testing, unlike the redundant synthetic case.
            y=np.asarray(y)+2.0*np.asarray(S)[:,16]
            source['source_mode']+='; added C-independent S signal'
    else:
        u=b.load(root/(b.UP+'.py'))
        C,S,F,y,groups,grid,E,cells,source,names=b.read(a,root,u)
    C,S,F,y=map(lambda x:np.asarray(x,float),(C,S,F,y))
    if len(y)!=len(C) or len(y)!=len(S) or len(y)!=len(F) or not np.isfinite(y).all():
        raise ValueError('Invalid input alignment or target labels')
    print(f'[12e] {len(y)} polymer groups | C {C.shape[1]} S {S.shape[1]} F {F.shape[1]} | '+
          f'{len(a.seeds)} seeds × {a.folds} folds | source={source["source_mode"]}',flush=True)
    with threadpool_limits(limits=a.threads):
        results=audit(a,b,aux,C,S,F,y)
    results['stage']=STAGE;results['revision']='v1.0';results['config']=vars(a);results['source']=source
    results['protocol']={
        'primary_question':'Predict whether adding S and/or F to a strong C baseline will help unseen CO2 polymer permeability, using only outer-train labels.',
        'candidate_definition':'Six pre-registered candidates: C+S, C+F, C+S+F (Ridge), and C plus train-crossfitted C-residual prediction from C-unrecoverable S, F, or S+F (weighted correction).',
        'assessment':'On each outer train, each of 3 assessment heldout folds is predicted by models whose hyperparameters were tuned on a 3-fold split of that assessment-training subset. Every target used is in outer train.',
        'outer_predictor':'On full outer train, tune candidate hyperparameters separately by 3-fold inner CV; refit on full outer train and predict untouched unseen groups.',
        'gate':'Neutral: maximum positive predicted relative MSE improvement. Cautious: also positive on >=half assessment folds. Strict: also positive lower training bootstrap quantile. Single-view proxy: direct-fusion admission derived only from independent C/S/F OOF model predictions and crossfold shrinkage gains; it does not use joint-model preflight. All may select C alone.',
        'prefusion_proxy':'For S, F, and mean(S,F), derive a C-baseline correction from independent single-view predictions. Fit shrinkage alpha on other assessment folds, evaluate on excluded assessment fold, and admit the direct-fusion representation only for positive consistent net correction benefit. Tests whether single-view predictive complementarity forecasts a separately trained direct fusion gain.',
        'prediction_target':'Gain = [MSE(C) - MSE(candidate)] / MSE(C) using OOF assessment predictions, separately calculated for outer heldout. No tuning on heldout truth.',
        'error_decomposition':'Exact paired net benefit = 2E[(y-C_pred)*(candidate_pred-C_pred)] - E[(candidate_pred-C_pred)^2].',
        'recoverability':'Train-only linear Ridge C -> PCA S32/F24; chemistry/spectral redundancy proxy not conditional mutual information.',
        'syn_proxy':'gain(C+S+F)-max(gain(C+S),gain(C+F),0). This is a predictive incremental gain proxy, NOT PID synergy.',
        'shared_private':'S-F CCA decomposition is train-only in the 12d representation loader. Included as diagnostic only, not selected by the primary gate.',
        'statistical_limits':'Outer labels are used solely for evaluation. Five seeded CV splits are highly dependent; bootstrap resamples polymer groups but does not retrain models. No multiplicity adjustment or external dataset. Test-set best model must NOT be used as a deployable oracle. A negative result only pertains to these model families and sample size.',
        'replicate_limit':'Group-average FTIR is nominally matched to permeability, not necessarily same material/measurement conditions. No replicate data in 12e.'}
    png=out/(STAGE+'.png');jpath=out/(STAGE+'.json')
    plot(results,png,a)
    payload=clean(results)
    bs=json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(bs)>=9_750_000:
        payload.pop('OOF_predictions',None)
        bs=json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(bs)>=10_000_000:raise RuntimeError('JSON >=10MB; refusing to write')
    jpath.write_bytes(bs)
    print(f'[12e] done: {png}\n[12e] done: {jpath} ({len(bs)/1e6:.3f} MB)',flush=True)
    for key in (KEY_C,)+DIRECT+tuple('policy:'+p for p in POLICIES):
        print('   ',key,'R2',round(results['metrics'][key]['R2'],4),flush=True)

if __name__=='__main__':main()
