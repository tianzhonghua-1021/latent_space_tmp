#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 3R-C: low-conductivity identifiability and encoder representation audit.

Requires 3ra_dual_channel_downstream.py in the same folder, original 1R-A and
2R-A .pt checkpoints, and PEDOT_PSS_dataset.csv. Outputs one PNG (3x3) and
one detailed JSON. All predictive preprocessing, model fits, and probes use
only the outer training fold; test labels are used for evaluation only.

Interpretation caveat: the EDOT/SSA sequence is CONSTANT for every PEDOT row.
The polymer channel cannot explain between-row chemical variation.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (balanced_accuracy_score, mean_absolute_error,
                             r2_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVR

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('stage3ra_backend', HERE / '3ra_dual_channel_downstream.py')
if not (HERE / '3ra_dual_channel_downstream.py').is_file():
    raise FileNotFoundError('3ra_dual_channel_downstream.py must be next to 3rc script')
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path(r'D:\TJU\Automatic experiment\DIRL-BO\PEDOT_PSS_dataset.csv'))
    p.add_argument('--stage1-checkpoint', type=Path, default=HERE/'weight'/'1r_a_polymer_encoder.pt')
    p.add_argument('--stage2-checkpoint', type=Path, default=HERE/'weight'/'2r_a_process_encoder.pt')
    p.add_argument('--output', type=Path, default=HERE/'stage3r_c_outputs')
    p.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--splits', type=int, default=5)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=16)
    p.add_argument('--lr', type=float, default=8e-4)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--threshold', type=float, default=1.0)
    p.add_argument('--learning-sizes', default='4,6,8,10')
    p.add_argument('--learning-draws', type=int, default=4)
    p.add_argument('--low-weight', type=float, default=4.0)
    p.add_argument('--edot-smiles', default=B.EDOT)
    p.add_argument('--ssa-smiles', default=B.SSA)
    p.add_argument('--quick', action='store_true', help='One repeat, 3 folds, short neural training')
    return p.parse_args()


def finite(x):
    if not isinstance(x, (np.ndarray, list, tuple)):
        x = list(x)
    a = np.asarray(x, dtype=float)
    return a[np.isfinite(a)]


def number(x):
    return float(x) if np.isfinite(x) else None


def mean(x):
    a = finite(x)
    return float(a.mean()) if len(a) else None


def correlation(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 5 or np.std(x) < 1e-10 or np.std(y) < 1e-10:
        return None
    return number(spearmanr(x, y).statistic)


def cka(x, z):
    """Linear centered kernel alignment: identical test rows / same fold."""
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    if len(x) < 3: return None
    x = x - x.mean(axis=0)
    z = z - z.mean(axis=0)
    a = np.linalg.norm(x.T @ z, ord='fro') ** 2
    b = np.linalg.norm(x.T @ x, ord='fro') * np.linalg.norm(z.T @ z, ord='fro')
    return number(a / max(b, 1e-12))


def erank(x):
    x = np.asarray(x, dtype=float) - np.asarray(x, dtype=float).mean(0)
    s = np.linalg.svd(x, compute_uv=False)
    if not np.any(s): return 0.0
    p = s ** 2 / np.sum(s ** 2)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def z_of(net, x, device, pretrained_state=None):
    """Same learned target adapter; swap only trunk for pre/post comparison."""
    net.eval()
    with torch.no_grad():
        xx = torch.tensor(x, dtype=torch.float32, device=device)
        h = net.adapter(xx)
        if pretrained_state is None:
            z = net.shared(h)
        else:
            # Evaluate source weights in the target model without changing net.
            current = {k: v.detach().clone() for k, v in net.shared.state_dict().items()}
            try:
                net.shared.load_state_dict(pretrained_state, strict=True)
                z = net.shared(h)
            finally:
                net.shared.load_state_dict(current, strict=True)
    return z.detach().cpu().numpy()


def pair_diagnostic(x, z, y):
    if len(y) < 5: return {'raw': None, 'latent': None, 'n_pairs': 0}
    i, j = np.triu_indices(len(y), 1)
    xx = np.linalg.norm(x[i] - x[j], axis=1)
    zz = np.linalg.norm(z[i] - z[j], axis=1)
    dy = np.abs(y[i] - y[j])
    return {'raw': correlation(xx, dy), 'latent': correlation(zz, dy), 'n_pairs': len(i)}


def near_match(distances, y, err, threshold):
    low = np.where(y < threshold)[0]
    high = np.where(y >= threshold)[0]
    if not len(low) or not len(high): return None
    # With replacement: near-distance comparison only, not independent matches.
    matched = high[np.argmin(abs(distances[low, None] - distances[None, high]), axis=1)]
    return {'n_low': int(len(low)), 'mean_distance_low': mean(distances[low]),
            'mean_distance_high_matched': mean(distances[matched]),
            'mae_low': mean(err[low]), 'mae_high_matched': mean(err[matched]),
            'delta_low_minus_matched_high': mean(err[low] - err[matched]),
            'mean_distance_gap': mean(abs(distances[low]-distances[matched]))}


def balanced_learning_curve(xtr, ytr, xte, yte, threshold, sizes, seed, draws):
    rng = np.random.default_rng(seed)
    lo = np.where(ytr < threshold)[0]
    hi = np.where(ytr >= threshold)[0]
    out = []
    for n in sizes:
        if len(lo) < n or len(hi) < n: continue
        for rep in range(draws):
            idx = np.r_[rng.choice(lo, n, replace=False), rng.choice(hi, n, replace=False)]
            m = B.baselines(seed+rep)['SVR_RBF']
            m.fit(xtr[idx], ytr[idx]); pred = m.predict(xte)
            for label, mask in [('low', yte < threshold), ('high', yte >= threshold)]:
                if mask.any():
                    out.append({'n_per_region_train': int(n), 'draw': rep, 'region': label,
                                'n_test': int(mask.sum()), 'mae':float(mean_absolute_error(yte[mask], pred[mask]))})
    return out


def hurdle_model(xtr, ytr, xte, threshold, seed):
    cls = (ytr < threshold).astype(int)
    if min(np.bincount(cls, minlength=2)) < 3:
        return None
    clf = LogisticRegression(class_weight='balanced', max_iter=2000, random_state=seed)
    clf.fit(xtr, cls)
    p = clf.predict_proba(xte)[:, 1]
    a = B.baselines(seed)['SVR_RBF'].fit(xtr[cls == 1], ytr[cls == 1]).predict(xte)
    b = B.baselines(seed)['SVR_RBF'].fit(xtr[cls == 0], ytr[cls == 0]).predict(xte)
    return p * a + (1-p) * b


def train_probes(ztr, zte, dftr, dfte):
    scores = {}
    for c in B.NUM:
        a = pd.to_numeric(dftr[c], errors='coerce').to_numpy(float)
        b = pd.to_numeric(dfte[c], errors='coerce').to_numpy(float)
        fill = np.nanmedian(a)
        if not np.isfinite(fill): continue
        a = np.where(np.isfinite(a), a, fill)
        b = np.where(np.isfinite(b), b, fill)
        if np.std(a) < 1e-8: continue
        ridge = Ridge(alpha=10.0).fit(ztr, a)
        scores[c] = float(r2_score(b, ridge.predict(zte))) if len(b) > 1 else None
    return scores


def local_pair_audit(x, y, threshold, k=3):
    nn = NearestNeighbors(n_neighbors=min(k+1, len(x))).fit(x)
    distance, indices = nn.kneighbors(x)
    pairs = {}
    for i in range(len(x)):
        for d, j in zip(distance[i, 1:], indices[i, 1:]):
            j = int(j)
            key = tuple(sorted((i, j)))
            pairs[key] = {'row_a': key[0], 'row_b': key[1], 'distance': float(np.linalg.norm(x[key[0]]-x[key[1]])),
                          'delta_log10':float(abs(y[key[0]]-y[key[1]])),
                          'both_low':bool(y[key[0]]<threshold and y[key[1]]<threshold),
                          'cross_region':bool((y[key[0]]<threshold)!=(y[key[1]]<threshold))}
    out=sorted(pairs.values(), key=lambda r:(-r['delta_log10'],r['distance']))
    return out[:25], list(pairs.values())


def plot_report(path, rows, metrics, pairs, diagnostics, fold_info, threshold):
    fig, ax = plt.subplots(3,3,figsize=(19.5,14.5),constrained_layout=True)
    fig.suptitle('Stage 3R-C | Identifiability and representation audit',fontsize=19)
    # A learning curves
    lr=rows['learning']; a=ax[0,0]
    for reg,col in [('low','#b77b65'),('high','#559d98')]:
        sz=sorted(set(v['n_per_region_train'] for v in lr if v['region']==reg))
        a.plot(sz,[mean(v['mae'] for v in lr if v['region']==reg and v['n_per_region_train']==n) for n in sz],
               marker='o',color=col,label=reg)
    a.set_title('A | Balanced train sizes, fixed test');a.set_xlabel('Training n per region');a.set_ylabel('Test MAE log10');a.legend()
    # B raw vs matched distances/errors
    a=ax[0,1];m=[v for v in rows['matched'] if v is not None]
    a.bar(['Low','Matched high'],[mean(v['mae_low'] for v in m),mean(v['mae_high_matched'] for v in m)],color=['#b77b65','#559d98'])
    a.set_title('B | Similar train-NN distance: MAE')
    # C local pairs
    a=ax[0,2];a.scatter([v['distance'] for v in pairs],[v['delta_log10'] for v in pairs],s=13,alpha=.4,color='#6c8fba')
    a.set_title('C | Near-process pairs vs Δlog10σ');a.set_xlabel('Scaled process distance');a.set_ylabel('|Δlog10σ|')
    # D raw vs learned distance-target association
    a=ax[1,0];valid=[r for r in diagnostics if r['distance_corr']['raw'] is not None and r['distance_corr']['latent'] is not None]
    a.bar(['Raw process','Encoder latent'],[mean(v['distance_corr'][k] for v in valid) for k in ['raw','latent']],color=['#849cb0','#559d98'])
    a.set_ylim(-1,1);a.set_title('D | Test-pair distance / Δy Spearman ρ')
    # E representation change: rank and CKA
    a=ax[1,1]
    a.bar(['Source rank','Tuned rank'],[mean(v['source_rank'] for v in diagnostics),mean(v['tuned_rank'] for v in diagnostics)],color=['#849cb0','#559d98'])
    aa=a.twinx();aa.plot([0,1],[mean(v['cka_source_tuned'] for v in diagnostics)]*2,linestyle='--',color='#b77b65',label='CKA')
    aa.set_ylim(0,1);aa.set_ylabel('Source–tuned CKA');a.set_title('E | Process representation rank & CKA')
    # F held-out linear probes
    a=ax[1,2];cols=B.NUM;ys=[mean(v['probe'].get(c,np.nan) for v in diagnostics) for c in cols]
    a.barh([c.replace(' concentration (Vol%)',' conc.').replace(' (Celsius)','') for c in cols],ys,color='#8a81b0')
    a.axvline(0,color='.3',lw=.8);a.set_title('F | Encoder latent → process: probe test R²')
    # G classification
    a=ax[2,0];cl=metrics['classifier'];a.bar(['Balanced accuracy','ROC-AUC'],[cl.get('balanced_accuracy',np.nan),cl.get('roc_auc',np.nan)],color=['#849cb0','#559d98'])
    a.axhline(.5,color='.4',linestyle='--');a.set_ylim(0,1);a.set_title('G | Low-regime detection, OOF')
    # H regression
    a=ax[2,1];names=list(metrics['models']);a.bar(names,[metrics['models'][k]['MAE'] for k in names],color=['#849cb0','#b77b65','#559d98','#8a81b0','#66a3b5'][:len(names)])
    a.tick_params(axis='x',rotation=30);a.set_title('H | Out-of-fold regression MAE')
    # I bias by regime
    a=ax[2,2];xx=np.arange(len(names));wd=.36
    a.bar(xx-wd/2,[metrics['models'][k]['low_bias'] for k in names],width=wd,label='Low',color='#b77b65')
    a.bar(xx+wd/2,[metrics['models'][k]['high_bias'] for k in names],width=wd,label='High',color='#559d98')
    a.set_xticks(xx,names,rotation=30,ha='right');a.axhline(0,color='.3');a.legend();a.set_title('I | Signed OOF bias (prediction − actual)')
    for aa in ax.flat:aa.grid(alpha=.12,axis='y')
    fig.savefig(path,dpi=175,bbox_inches='tight');plt.close(fig)


def main():
    a=args_parser();torch.set_num_threads(a.threads);B.seed_all(a.seed)
    if a.quick:
        a.repeats=1;a.epochs=min(a.epochs,6);a.learning_draws=min(2,a.learning_draws)
    device=torch.device('cuda' if (a.device=='auto' and torch.cuda.is_available()) else ('cpu' if a.device=='auto' else a.device))
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available')
    df,y,discard=B.read_data(a.data)
    cls=(y<a.threshold).astype(int)
    if min(np.bincount(cls,minlength=2))<a.splits:
        raise ValueError('Not enough low/high samples for stratified folds; lower --splits')
    poly,pmeta=B.polymer_embedding(a.stage1_checkpoint,a.edot_smiles,a.ssa_smiles,device)
    blob,source_state=B.process_weights(a.stage2_checkpoint)
    source={'model_config':blob['model_config'],'shared_state':source_state}
    folds=list(RepeatedStratifiedKFold(n_splits=a.splits,n_repeats=a.repeats,random_state=a.seed).split(df,cls))
    if a.quick:folds=folds[:min(3,len(folds))]
    learning_sizes=[int(v) for v in a.learning_sizes.split(',') if v.strip()]
    preds=defaultdict(list);actual=[];class_probs=[];match=[];diagnostics=[];learning=[];fold_info=[];row_ids=[]
    pair_data=[];all_pairs=[]
    for fi,(tr,te) in enumerate(folds):
        prep=B.preprocessor()
        xtr=np.asarray(prep.fit_transform(df.iloc[tr]),dtype=np.float32)
        xte=np.asarray(prep.transform(df.iloc[te]),dtype=np.float32)
        yt=y[tr];yv=y[te]
        svr=B.baselines(a.seed+fi)['SVR_RBF'].fit(xtr,yt)
        standard=svr.predict(xte)
        balanced=clone(svr).fit(xtr,yt,sample_weight=np.where(yt<a.threshold,a.low_weight,1.)).predict(xte)
        hurdle=hurdle_model(xtr,yt,xte,a.threshold,a.seed+fi)
        if hurdle is None:hurdle=standard.copy()
        logit=LogisticRegression(class_weight='balanced',max_iter=2000,random_state=a.seed+fi)
        logit.fit(xtr,(yt<a.threshold).astype(int));cp=logit.predict_proba(xte)[:,1]
        full,mu,sd,ep,vl=B.fit_net('ProcessFull',xtr,yt,a.seed+100*fi,a,source,poly,device)
        frozen,mu2,sd2,ep2,vl2=B.fit_net('FusionFrozen',xtr,yt,a.seed+100*fi,a,source,poly,device)
        neural=B.predict_net(full,xte,mu,sd,device)
        fusion=B.predict_net(frozen,xte,mu2,sd2,device)
        models={'SVR':standard,'BalancedSVR':balanced,'Hurdle':hurdle,'ProcessFull':neural,'FusionFrozen':fusion}
        for k,v in models.items():preds[k].extend(np.asarray(v,float).tolist())
        actual.extend(yv.tolist());row_ids.extend(te.tolist());class_probs.extend(cp.tolist())
        near=NearestNeighbors(n_neighbors=1).fit(xtr).kneighbors(xte,return_distance=True)[0].reshape(-1)
        match.append(near_match(near,yv,abs(yv-standard),a.threshold))
        learning.extend([dict(v,fold=fi) for v in balanced_learning_curve(xtr,yt,xte,yv,a.threshold,learning_sizes,a.seed+fi,a.learning_draws)])
        pretr=z_of(full,xtr,device,source_state);pre=z_of(full,xte,device,source_state)
        fintr=z_of(full,xtr,device);fin=z_of(full,xte,device)
        diag={'fold':fi,'distance_corr':pair_diagnostic(xte,fin,yv),
              'source_rank':erank(pre),'tuned_rank':erank(fin),
              'cka_source_tuned':cka(pre,fin),
              'probe':train_probes(fintr,fin,df.iloc[tr],df.iloc[te]),
              'source_probe':train_probes(pretr,pre,df.iloc[tr],df.iloc[te])}
        diagnostics.append(diag)
        # Local pair test: process scale learned from train fold; label differences
        # are analyzed descriptively, never used to choose predictive training.
        notable,pairs=local_pair_audit(xte,yv,a.threshold)
        all_pairs.extend([dict(v,fold=fi) for v in pairs])
        pair_data.extend([dict(v,fold=fi,original_row_a=int(te[v['row_a']]),original_row_b=int(te[v['row_b']])) for v in notable])
        fold_info.append({'fold':fi,'train_n':len(tr),'test_n':len(te),'train_low':int((yt<a.threshold).sum()),
                          'test_low':int((yv<a.threshold).sum()),'model_best_epochs':{'ProcessFull':ep,'FusionFrozen':ep2},
                          'test_row_ids':te.tolist(),'nearest_train_distances':near.tolist(),
                          'predictions':{k:np.asarray(v,float).tolist() for k,v in models.items()},'truth':yv.tolist()})
        print(f'[FOLD {fi+1}/{len(folds)}] SVR MAE={mean_absolute_error(yv,standard):.3f} '
              f'Process MAE={mean_absolute_error(yv,neural):.3f} '
              f'Low={int((yv<a.threshold).sum())}',flush=True)
    truth=np.asarray(actual);pp=np.asarray(class_probs);low=truth<a.threshold
    cls_out={'balanced_accuracy':float(balanced_accuracy_score(low,pp>=.5)),
             'roc_auc':float(roc_auc_score(low,pp)) if len(np.unique(low))==2 else None,
             'threshold':a.threshold,'low_prevalence':float(low.mean())}
    metrics={}
    for k,v in preds.items():
        p=np.asarray(v)
        metrics[k]={'R2':float(r2_score(truth,p)), 'MAE':float(mean_absolute_error(truth,p)),
                    'low_MAE':mean(abs(p[low]-truth[low])),'high_MAE':mean(abs(p[~low]-truth[~low])),
                    'low_bias':mean(p[low]-truth[low]),'high_bias':mean(p[~low]-truth[~low])}
    out={'stage':'3R-C','methodology':'Repeated stratified outer-CV; fold-only preprocessing and model fitting',
         'n_rows':len(df),'discarded':discard,'n_low':int(cls.sum()),'n_high':int((1-cls).sum()),
         'polymer_input':pmeta,'stage1_polymer_vector_constant':True,
         'cv':{'splits':a.splits,'repeats':a.repeats,'completed_folds':len(folds),'quick':a.quick},
         'metrics':{'models':metrics,'classifier':cls_out},
         'learning_curve':learning,'matched_distance':match,
         'representation_diagnostics':diagnostics,'local_pairs':pair_data,
         'oof':{'truth':actual,'row_index':row_ids,'classification_low_prob':class_probs,'regressions':dict(preds)},
         'fold_records':fold_info,
         'limitations':[
             'The polymer EDOT/SSA vector is constant and cannot explain between-sample chemical variation.',
             'Nearest-distance matching reuses high-region observations, without exact matching for every low point.',
             'Pairwise local labels are exploratory only; correlations are descriptive and pairs are not independent.',
             'Linear probes assess process-feature decodability, NOT external physical explainability.',
             'CKA uses identical fold samples and the same fitted target adapter; it isolates trunk changes, not adapter drift.',
             'Repeated cross-validation observations are correlated; no iid confidence intervals are claimed.',
             'Sample learning curves train SVR on balanced subsets; all evaluations use independent outer-test observations.',
             'Full dataset local-pair interpretation requires independent repeat-experiment metadata to distinguish noise from omitted variables.'
         ]}
    a.output.mkdir(parents=True,exist_ok=True)
    png=a.output/'3rc_identifiability_representation_audit.png'
    js=a.output/'3rc_identifiability_representation_audit.json'
    plot_report(png,{'learning':learning,'matched':match}, {'models':metrics,'classifier':cls_out}, all_pairs,diagnostics,fold_info,a.threshold)
    js.write_text(json.dumps(B.safe(out),ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    print(f'[DONE] {png} | {js}',flush=True)


if __name__=='__main__':
    main()
