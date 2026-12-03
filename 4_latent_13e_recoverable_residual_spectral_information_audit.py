#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_13e | Recoverable versus residual FTIR utility for CO2.

FINAL Stage-13 experiment. Distinguish structure-predictable FTIR from the
measured spectral residual, and evaluate their conditional downstream utility.

Place in the polybench2026 project root BESIDE
    4_latent_13c_spectral_property_cliffs_audit.py

Run on CPU (PowerShell):
    python 4_latent_13e_recoverable_residual_spectral_information_audit.py --target CO2 --threads 4
    python 4_latent_13e_recoverable_residual_spectral_information_audit.py --self-test

Sources: Same Bath Dataset.csv, graphs.csv and individual FTIR files as 13c/13d.
C: Morgan radius-2 2048-bit fingerprints -> outer-train PCA+scaler, 24D.
F: FTIR polymer centroids -> outer-train PCA+scaler, 24D full / 4D per window.
Each outer fold (group-held-out; 5 seeds x 5 folds):
  * Map C -> FTIR coordinates with Ridge, NO CO2 labels. For outer-train
    polymers, obtain predictions by 3-way cross-fitting; for unseen outer-test,
    use one mapper fitted on the whole outer-train.
  * Fhat is predicted FTIR; Fres = measured FTIR - Fhat.
  * Train Ridge for C, C+Fhat, C+Fres, C+F (measured) and C+Fhat+Fres.
  * Choose downstream Ridge alpha via inner 3-fold train-only CV. Crucially,
    ALL inner fitted features and C->FTIR cross-fits are recomputed inside
    each inner split; never reuse outer-train PCA in inner CV.
  * Evaluate ONE polymer / ONE target each (mean FTIR across that polymer).

IMPORTANT INTERPRETATION:
  Predicted Fhat is a function of C: it cannot create new chemical information.
  A gain in C+Fhat reflects representation/regularization differences.
  Fres is an operational, out-of-fit residual, NOT causal morphology or
  statistically independent structure-private information. Cross-fitted train
  residuals and full-fit test residuals have different training-set sizes.
  C+Fhat+Fres has extra dimensions; it is an algebraic reconstruction check,
  not a capacity-matched inference of information synergy.
  FTIR residuals at prediction time require ACTUAL FTIR measurements of
  each unseen polymer, not a structure-only prediction deployment.

Outputs exactly ONE 3x3 PNG and ONE compact JSON (<10 MB):
    4_latent_13e_outputs/4_latent_13e_recoverable_residual_spectral_information_audit.png
    4_latent_13e_outputs/4_latent_13e_recoverable_residual_spectral_information_audit.json

Dependencies: numpy pandas scipy scikit-learn matplotlib tqdm rdkit threadpoolctl.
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
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE = '4_latent_13e_recoverable_residual_spectral_information_audit'
MAX_JSON_BYTES = 10_000_000
WINDOWS = [('400–750', 400, 750), ('750–1000', 750, 1000),
           ('1000–1250', 1000, 1250), ('1250–1500', 1250, 1500),
           ('1500–1800', 1500, 1800), ('1800–2200', 1800, 2200),
           ('2200–2800', 2200, 2800), ('2800–3100', 2800, 3100),
           ('3100–3600', 3100, 3600), ('3600–4100', 3600, 4100)]
PRIORITY = ('1000–1250', '1500–1800', '3100–3600')  # fixed from the 13d hypotheses
MODELS = ('C', 'C+Fhat', 'C+Fres', 'C+F', 'C+Fhat+Fres')
COLOR = {'C': '#527da6', 'C+Fhat': '#b28b49', 'C+Fres': '#238776',
         'C+F': '#85769f', 'C+Fhat+Fres': '#667887',
         'negative': '#b16462', 'neutral': '#a0a7b0', 'light': '#e9edf1'}
DEFAULT_ALPHAS = (0.1, 1., 10., 100.)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir', default=None, help='Bath source folder; auto-located if omitted')
    p.add_argument('--output-dir', default=None)
    p.add_argument('--target', default='CO2', choices=['CO2', 'H2', 'He', 'N2', 'O2', 'CH4'])
    p.add_argument('--seeds', nargs='+', type=int, default=[40, 42, 123, 2025, 2026])
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--inner-folds', type=int, default=3)
    p.add_argument('--mapper-folds', type=int, default=3)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--c-dim', type=int, default=24)
    p.add_argument('--full-f-dim', type=int, default=24)
    p.add_argument('--band-f-dim', type=int, default=4)
    p.add_argument('--mapper-alpha', type=float, default=10.)
    p.add_argument('--alphas', type=float, nargs='+', default=list(DEFAULT_ALPHAS))
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--preprocess', choices=['raw', 'spectrum_zscore'], default='raw')
    p.add_argument('--low-co2-threshold', type=float, default=-2.)
    p.add_argument('--dpi', type=int, default=260)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if not a.seeds or len(set(a.seeds)) != len(a.seeds): p.error('Require unique seeds')
    if min(a.folds, a.inner_folds, a.mapper_folds) < 2 or a.folds <= a.inner_folds:
        p.error('Require folds > inner-folds >= 2, mapper-folds >= 2')
    if min(a.c_dim, a.full_f_dim, a.band_f_dim, a.threads, a.dpi) < 1:
        p.error('Dimensions, threads and dpi must be positive')
    if a.mapper_alpha <= 0 or a.bootstrap < 0 or min(a.alphas) <= 0:
        p.error('Require positive mapper/target alphas, bootstrap>=0')
    return a


def import_file(path, modname):
    spec = importlib.util.spec_from_file_location(modname, path)
    if spec is None or spec.loader is None: raise ImportError(f'Cannot load {path}')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def finite(x, places=6):
    z = float(x)
    return round(z, places) if np.isfinite(z) else None


def serialize(x):
    if isinstance(x, dict): return {str(k): serialize(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)): return [serialize(v) for v in x]
    if isinstance(x, np.ndarray): return serialize(x.tolist())
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating, float)): return finite(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    return x


def metric(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    sst = float(np.sum((y-y.mean())**2))
    return {'R2': finite(1-np.sum((y-p)**2)/sst) if sst > 1e-12 else None,
            'MAE': finite(np.mean(np.abs(y-p))),
            'MSE': finite(np.mean((y-p)**2))}


def prepared_features(x, z, dim, seed):
    """Train-only PCA, with near-null axes removed before scaling.

    The rank guard matters for repeated/identical RDKit fingerprints: if a
    training fold has a numerically null PC, scaling it by an ~1e-30 train SD
    can otherwise produce enormous held-out coordinates.
    """
    x = np.asarray(x, float); z = np.asarray(z, float)
    k = min(dim, x.shape[0]-2, x.shape[1])
    if k < 1: raise ValueError('Fewer than 3 fit polymers')
    if np.max(np.std(x, axis=0)) < 1e-10:
        return np.zeros((len(x),1)), np.zeros((len(z),1))
    if x.shape[1] > k:
        pr = PCA(n_components=k, svd_solver='randomized', random_state=int(seed % (2**31-1)))
        tx, tz = pr.fit_transform(x), pr.transform(z)
        keep = pr.singular_values_ > max(1e-7, float(pr.singular_values_[0])*1e-6)
        if not np.any(keep): keep[0] = True
        tx, tz = tx[:, keep], tz[:, keep]
    else:
        tx, tz = x.copy(), z.copy()
    train_sd = np.std(tx, axis=0)
    keep = train_sd > max(1e-7, float(np.max(train_sd))*1e-6)
    if not np.any(keep):
        return np.zeros((len(x),1)), np.zeros((len(z),1))
    tx, tz = tx[:, keep], tz[:, keep]
    sc = StandardScaler().fit(tx)
    return sc.transform(tx), sc.transform(tz)


def map_crossfit(Ctr, Ftr, Cte, a, seed):
    """Training Fhat is out-of-fit; test Fhat from complete outer-train mapper."""
    n = len(Ctr)
    kk = min(a.mapper_folds, n)
    if kk < 2: raise ValueError('Cannot crossfit fewer than 2 polymers')
    phat_train = np.full_like(Ftr, np.nan, dtype=float)
    for it, iv in KFold(n_splits=kk, shuffle=True, random_state=int(seed % (2**31-1))).split(Ctr):
        model = Ridge(alpha=a.mapper_alpha).fit(Ctr[it], Ftr[it])
        phat_train[iv] = model.predict(Ctr[iv])
    phat_test = Ridge(alpha=a.mapper_alpha).fit(Ctr, Ftr).predict(Cte)
    if not np.isfinite(phat_train).all() or not np.isfinite(phat_test).all():
        raise AssertionError('Nonfinite cross-fitted mapper output')
    return phat_train, phat_test


def make_features(C, F, train, test, dim, a, seed):
    """All preprocessing, mapper fitting, and mapping crossfit live in `train`."""
    Ctr, Cte = prepared_features(C[train], C[test], a.c_dim, seed+5)
    Ftr, Fte = prepared_features(F[train], F[test], dim, seed+7)
    Htr, Hte = map_crossfit(Ctr, Ftr, Cte, a, seed+13)
    Rtr, Rte = Ftr-Htr, Fte-Hte
    if max(np.max(np.abs((Htr+Rtr)-Ftr)), np.max(np.abs((Hte+Rte)-Fte))) > 1e-8:
        raise AssertionError('Residual decomposition does not reconstruct FTIR')
    # The three auxiliary feature blocks are scaled on train only. The raw FTIR
    # component and C already have train-fold scaling from `prepared_features`.
    sh = StandardScaler().fit(Htr); sr = StandardScaler().fit(Rtr)
    ht, hv = sh.transform(Htr), sh.transform(Hte)
    rt, rv = sr.transform(Rtr), sr.transform(Rte)
    feats = {
        'C': (Ctr, Cte),
        'C+Fhat': (np.c_[Ctr, ht], np.c_[Cte, hv]),
        'C+Fres': (np.c_[Ctr, rt], np.c_[Cte, rv]),
        'C+F': (np.c_[Ctr, Ftr], np.c_[Cte, Fte]),
        'C+Fhat+Fres': (np.c_[Ctr, ht, rt], np.c_[Cte, hv, rv]),
    }
    # Recoverability measured in the same transformed FTIR coordinate system;
    # this differs from the ORIGINAL raw-band recovery R2 in 13d.
    recon_sse = float(np.sum((Fte-Hte)**2))
    recon_null = float(np.sum(Fte**2))   # outer-train fitted Ftr mean exactly zero
    residual_energy_test = float(np.sum(Rte**2))
    total_energy_test = float(np.sum(Fte**2))
    audit = {'FTIR_latent_prediction_SSE': recon_sse,
             'FTIR_latent_null_SSE': recon_null,
             'test_residual_energy_fraction': residual_energy_test/max(total_energy_test, 1e-12),
             'train_mapper_CV_residual_RMSE': float(np.sqrt(np.mean(Rtr**2))),
             'test_mapper_residual_RMSE': float(np.sqrt(np.mean(Rte**2))),
             'decomposition_max_abs_error': float(max(np.max(np.abs(Htr+Rtr-Ftr)),
                                                      np.max(np.abs(Hte+Rte-Fte))))}
    return feats, audit


def choose_alphas(C, F, y, train, dim, a, seed):
    """Inner CV: fully nested preprocessing and crossfit generation."""
    kf = KFold(n_splits=a.inner_folds, shuffle=True, random_state=int(seed % (2**31-1)))
    loss = {m: np.zeros(len(a.alphas), float) for m in MODELS}
    for j, (it, iv) in enumerate(kf.split(train)):
        ti, tv = train[it], train[iv]
        feats, _ = make_features(C, F, ti, tv, dim, a, seed+1000*j+37)
        for name, (u, v) in feats.items():
            for ai, alpha in enumerate(a.alphas):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', UserWarning)
                    pred = Ridge(alpha=float(alpha)).fit(u, y[ti]).predict(v)
                loss[name][ai] += float(np.sum((y[tv]-pred)**2))
    return {m: float(a.alphas[int(np.argmin(z))]) for m, z in loss.items()}


def build_data(root, a, old):
    base = old.locate_source(root, a.input_dir)
    meta, link, tab = old.cohort(base, a.target)
    X, wave = old.read_spectra(base, link, meta)
    if a.preprocess == 'spectrum_zscore': X = old.row_zscore(X)
    ids = meta.Item.to_numpy(); groups = np.unique(ids)
    ylabel = np.log10(meta[old.TARGETS[a.target]].to_numpy(float))
    F = np.stack([X[ids == g].mean(axis=0) for g in groups])
    y = np.array([ylabel[np.flatnonzero(ids == g)[0]] for g in groups])
    fps, fp_audit = old.gen_rdkit_fps(tab, groups, enabled=True)
    from rdkit import DataStructs
    valid = np.array([g in fps for g in groups], bool)
    if valid.sum() < max(a.folds*3, 15):
        raise ValueError('Not enough RDKit-valid polymers for group CV')
    rawC = []
    for g in groups[valid]:
        row = np.zeros(2048, dtype=np.float64)
        DataStructs.ConvertToNumpyArray(fps[g], row)
        rawC.append(row)
    return (base, meta, ids, groups[valid], F[valid], y[valid], np.stack(rawC), wave,
            fp_audit, {'n_spectra': len(ids), 'n_all_polymers': len(groups),
                       'n_matched_polymers': int(valid.sum())})


def audit(a, old, root):
    base, meta, ids, groups, F, y, C, wave, fp_audit, cohort = build_data(root, a, old)
    # Add prespecified ALL and per-window tests, with explicit priority flags.
    candidates = [('ALL', np.arange(len(wave)), a.full_f_dim)]
    for name, lo, hi in WINDOWS:
        mask = (wave >= lo) & (wave < (hi if hi < 4100 else hi+1))
        indices = np.flatnonzero(mask)
        if len(indices) >= 5:
            candidates.append((name, indices, a.band_f_dim))
    win = [n for n, _, _ in candidates]
    if not all(n in win for n in PRIORITY):
        raise ValueError('FTIR grid lacks one of the three priority bands')
    nseed, ngroup = len(a.seeds), len(groups)
    all_pred = {w: {m: np.full((nseed, ngroup), np.nan, float) for m in MODELS} for w in win}
    fold_audit = []
    sums = {w: {'sse': 0., 'null': 0., 'residual_energy': 0., 'total_energy': 0.,
                'test_residual_RMSE': [], 'train_residual_RMSE': []} for w in win}
    gid = {g:i for i,g in enumerate(groups)}
    iter_folds = list((si, seed, fold, tr, te)
        for si, seed in enumerate(a.seeds)
        for fold, (tr, te) in enumerate(old.cv_splits(ids, seed, a.folds, 'polymer_group')))
    total_steps = len(iter_folds)*len(candidates)
    with tqdm(total=total_steps, desc='13e nested polymer-group folds × bands', unit='band') as prog:
        for si, seed, fold, trrow, terow in iter_folds:
            train_groups = np.unique(ids[trrow]); test_groups = np.unique(ids[terow])
            tr = np.array([gid[g] for g in train_groups if g in gid], dtype=int)
            te = np.array([gid[g] for g in test_groups if g in gid], dtype=int)
            if len(np.intersect1d(tr, te)):
                raise AssertionError('Training/test polymer overlap')
            if len(tr) < 20 or len(te) == 0:
                raise ValueError('Insufficient matched polymer groups for CV')
            fr = {'seed': seed, 'fold': fold,
                  'n_train_polymers': len(tr), 'n_test_polymers': len(te),
                  'test_groups': [str(g) for g in groups[te]], 'alpha': {}}
            for wi, (name, idx, dim) in enumerate(candidates):
                Fw = F[:, idx]
                local_seed = (seed+1)*100003 + fold*701  # identical C preprocessing and inner folds across windows
                selected = choose_alphas(C, Fw, y, tr, dim, a, local_seed)
                sets, aux = make_features(C, Fw, tr, te, dim, a, local_seed+12345)
                for model, (x, z) in sets.items():
                    all_pred[name][model][si, te] = Ridge(alpha=selected[model]).fit(x, y[tr]).predict(z)
                fr['alpha'][name] = selected
                s = sums[name]
                s['sse'] += aux['FTIR_latent_prediction_SSE']
                s['null'] += aux['FTIR_latent_null_SSE']
                s['residual_energy'] += aux['FTIR_latent_prediction_SSE']
                s['total_energy'] += aux['FTIR_latent_null_SSE']
                s['test_residual_RMSE'].append(aux['test_mapper_residual_RMSE'])
                s['train_residual_RMSE'].append(aux['train_mapper_CV_residual_RMSE'])
                if aux['decomposition_max_abs_error'] > 1e-8:
                    raise AssertionError('Failed spectral residual identity')
                prog.update(1)
            fold_audit.append(fr)
    for w in win:
        for m in MODELS:
            if not np.isfinite(all_pred[w][m]).all():
                raise AssertionError(f'Missing OOF prediction: {w}/{m}')
    # ALL and band baselines refit independently because the nested pipelines
    # have independent optimal alpha. They should be essentially identical for C
    # except numerical random-state differences in PCA.
    baseline = all_pred['ALL']['C']
    c_drift = max(float(np.max(np.abs(all_pred[w]['C']-baseline))) for w in win)
    if c_drift > 1e-6:
        raise AssertionError('C-only baseline differs across windows (unexpected non-identical controls)')
    # Main comparison always uses the same-window C-only baseline, avoiding
    # numerical PCA jitters and lambda-selection differences across windows.
    metrics = {}; gains = {}; boot = None
    if a.bootstrap:
        boot = np.random.default_rng(130013).integers(0, ngroup, (a.bootstrap, ngroup))
    for name in win:
        pr = all_pred[name]
        metrics[name] = {m: {'mean_R2': finite(np.mean([metric(y, p)['R2'] for p in pr[m]])),
                              'mean_MAE': finite(np.mean([metric(y, p)['MAE'] for p in pr[m]])),
                              'per_seed': [metric(y, p) for p in pr[m]]}
                         for m in MODELS}
        c_err = (pr['C']-y[None, :])**2
        gains[name] = {}
        for m in MODELS[1:]:
            dg = c_err - (pr[m]-y[None, :])**2
            group_avg = dg.mean(axis=0)
            ci = (np.quantile(group_avg[boot].mean(axis=1), [0.025, 0.975])
                  if boot is not None else [np.nan, np.nan])
            by_seed = dg.mean(axis=1)
            gains[name][m] = {
                'delta_MSE_positive_helpful': finite(group_avg.mean()),
                'CI95_polymer_bootstrap': [finite(t) for t in ci],
                'positive_seed_count': int(np.sum(by_seed>0)),
                'per_seed_delta_MSE': [finite(t) for t in by_seed],
                'polymer_positive_fraction': finite(float(np.mean(group_avg>0))),
            }
    recovery = {name: {
        'predicted_FTIR_latent_R2': finite(1-s['sse']/max(s['null'], 1e-12)),
        'test_residual_energy_fraction': finite(s['residual_energy']/max(s['total_energy'], 1e-12)),
        'mean_train_crossfit_residual_RMSE': finite(np.mean(s['train_residual_RMSE'])),
        'mean_test_fullfit_residual_RMSE': finite(np.mean(s['test_residual_RMSE'])),
    } for name,s in sums.items()}
    # Selected OOF predictions only: enough for inspecting spectral/property
    # differences without saving all redundant 5x125x11x5 matrices.
    select = ['ALL'] + [p for p in PRIORITY if p in win]
    oof = {name: {m: np.round(all_pred[name][m], 5).tolist() for m in MODELS}
           for name in select}
    priority_effect = {}
    for name in select:
        pr = all_pred[name]
        priority_effect[name] = {
            'polymer_delta_MSE_residual_vs_C': np.round(
                ((pr['C']-y[None,:])**2 - (pr['C+Fres']-y[None,:])**2).mean(axis=0),5).tolist(),
            'polymer_delta_MSE_original_vs_C': np.round(
                ((pr['C']-y[None,:])**2 - (pr['C+F']-y[None,:])**2).mean(axis=0),5).tolist(),
        }
    # Purely retrospective stress-test: the property cutoff is NEVER used to
    # choose/fit a model. The four extremely low polymers can dominate squared
    # error; report their influence without deleting them from training/testing.
    subset_audit = {}
    for window in select:
        subset_audit[window] = {}
        for label, mask in [('low_target', y < a.low_co2_threshold),
                            ('remaining_target', y >= a.low_co2_threshold)]:
            if not np.any(mask):
                subset_audit[window][label] = {'n': 0, 'mean_delta_MSE': None}
                continue
            er_c = (all_pred[window]['C'][:, mask]-y[None,mask])**2
            subset_audit[window][label] = {
                'n': int(mask.sum()),
                'mean_delta_MSE': {m: finite(np.mean(er_c - (
                    all_pred[window][m][:, mask]-y[None,mask])**2))
                    for m in MODELS[1:]}
            }
    summary = {
        'stage': STAGE, 'target': a.target, 'self_test': a.self_test,
        'research_question': 'Does measured FTIR residual after cross-fitted RDKit->FTIR mapping contain transferable conditional CO2 prediction information?',
        'cohort': cohort, 'rdkit_audit': fp_audit,
        'source_hashes': {'Dataset_sha256': old.file_hash(base/'data/bath1709/Dataset.csv'),
                          'graphs_sha256': old.file_hash(base/'data/bath1709/graphs.csv')},
        'parameters': {'seeds': a.seeds, 'outer_folds': a.folds, 'inner_folds': a.inner_folds,
                       'mapper_crossfit_folds': a.mapper_folds, 'c_dim': a.c_dim,
                       'full_f_dim': a.full_f_dim, 'band_f_dim': a.band_f_dim,
                       'mapper_alpha': a.mapper_alpha, 'alphas': a.alphas,
                       'bootstrap': a.bootstrap, 'preprocess': a.preprocess,
                       'low_co2_threshold': a.low_co2_threshold},
        'windows': [{'name': name, 'n_wavenumbers': int(len(idx)), 'feature_dim': dim,
                     'priority_from_13d': name in PRIORITY}
                    for name,idx,dim in candidates],
        'window_order': win, 'models': MODELS,
        'metrics': metrics, 'paired_gains': gains, 'recovery': recovery,
        'rdkit_matched_polymer_ids': [str(g) for g in groups],
        'measured_log10_target': np.round(y,5).tolist(),
        'selected_OOF_predictions': oof,
        'selected_polymer_level_effects': priority_effect,
        'posthoc_target_subsets': subset_audit,
        'fold_records': fold_audit,
        'diagnostics': {'outer_group_overlap': False, 'train_only_preprocess': True,
                        'inner_CV_recomputes_mapper_and_crossfit': True,
                        'mapped_train_from_OOF': True, 'mapped_test_from_full_train': True,
                        'mapper_has_no_property_labels': True,
                        'max_C_baseline_OOF_drift_across_window_refits': finite(c_drift),
                        'spectral_decomposition_error_lt_1e_8': True,
                        'polymer_bootstrap_averages_reused_seeds_before_resampling': True},
        'limitations': [
            'RDKit C uses PCA-compressed Morgan fingerprint, not the historical 35 explicit chemical descriptors.',
            'Fhat is computed from C; no new data information is created by adding predicted FTIR.',
            'Fres is an operational prediction residual and not guaranteed independent of C.',
            'Cross-fitted mapper training residuals and fullfit mapper test residuals have different error distributions.',
            'One property label is shared by multiple measured spectra of the same polymer.',
            'Predicting with Fres or F requires measured FTIR of unseen polymers.',
            'All band/window claims are exploratory, with correlated tests and no correction for multiple comparisons.',
            'Repeated random seeds reuse the same polymers; bootstrap does not capture full re-training uncertainty.',
            'Per-band FTIR recovery metric is in fold-fitted PCA coordinates and not raw-wavenumber reconstruction R2.',
            'C+Fhat+Fres contains extra features and is not capacity-matched with other fusion models.',
            'Wave-number band selection is predeclared; 3 priority bands motivated by the earlier 13d data, not independent validation.',
            'No causal claims about hydrogen bonding, free volume or polymer morphology follow from FTIR residuals alone.'
        ]
    }
    return summary


def draw(r, path, a):
    """Restrained 9a–11e-aligned 3x3 style; numeric details stay in JSON."""
    plt.rcParams.update({
        'font.family':'DejaVu Sans','font.size':10.1,'axes.titlesize':11.0,
        'axes.labelsize':9.5,'xtick.labelsize':8.2,'ytick.labelsize':8.2,
        'legend.fontsize':8.1,'axes.linewidth':1.,'lines.linewidth':1.8,
        'lines.markersize':4.5,'xtick.major.width':.9,'ytick.major.width':.9,
        'savefig.facecolor':'white','figure.facecolor':'white',
        'axes.spines.top':False,'axes.spines.right':False
    })
    fig, axes = plt.subplots(3,3,figsize=(19.1,13.9),layout='constrained')
    fig.get_layout_engine().set(w_pad=.10,h_pad=.12,wspace=.07,hspace=.09)
    fig.suptitle('4_latent_13e | Recoverable vs residual FTIR information for CO₂ prediction' +
                 ('  |  SYNTHETIC TEST' if a.self_test else ''),
                 fontsize=17.5,fontweight='bold')
    aa = axes.ravel(); windows = [w for w in r['window_order'] if w!='ALL']
    ix = np.arange(len(windows));short=[w.replace('–','–') for w in windows]
    gains = r['paired_gains']; rec = r['recovery']
    def panel(i, label, title, ylabel=None, xlabel=None):
        ax=aa[i]
        ax.set_title(f'{label}  {title}',loc='left',fontweight='bold',pad=9.5)
        if ylabel:ax.set_ylabel(ylabel)
        if xlabel:ax.set_xlabel(xlabel)
        ax.grid(axis='y',color=COLOR['light'],lw=.67,zorder=0)
        ax.set_axisbelow(True)
        return ax
    def bandaxis(ax):
        ax.set_xticks(ix,short,rotation=41,ha='right',fontsize=8)
    def gainarr(model):
        z = np.array([gains[w][model]['delta_MSE_positive_helpful'] for w in windows])
        ci = np.array([gains[w][model]['CI95_polymer_bootstrap'] for w in windows],float)
        return z,ci
    def errbar(ax,z,ci):
        if np.isfinite(ci).all():
            ax.errorbar(ix,z,yerr=np.abs(np.c_[z-ci[:,0],ci[:,1]-z]).T,
                        fmt='none',ecolor='#46515c',capsize=2,lw=.8,zorder=4)
    # A: full FTIR versus decomposition model performance.
    ax=panel(0,'a','End-to-end unseen-polymer performance',ylabel='Held-out R² (matched polymers)')
    vals=[r['metrics']['ALL'][m]['mean_R2'] for m in MODELS]
    names=['RDKit','C + predicted F','C + residual F','C + measured F','C + both*']
    ax.bar(np.arange(len(vals)),vals,width=.64,zorder=3,color=[COLOR[m] for m in MODELS])
    ax.axhline(0,color='#888',lw=.85)
    ax.set_xticks(np.arange(len(vals)),names,rotation=23,ha='right',fontsize=8.3)
    ax.set_ylim(min(-.03,min(vals)-.05),max(vals)+.095)
    for j,v in enumerate(vals):ax.text(j,v+.015,f'{v:.3f}',ha='center',fontsize=8.6)
    # B: recoverable spectral fraction. Not raw-spectra R2.
    ax=panel(1,'b','C → FTIR latent recoverability',ylabel='Held-out latent R²')
    vv=np.array([rec[w]['predicted_FTIR_latent_R2'] for w in windows],float)
    ax.bar(ix,vv,width=.68,color=[COLOR['C'] if q>=0 else COLOR['negative'] for q in vv],zorder=3)
    ax.axhline(0,color='#858c93',lw=.85);bandaxis(ax)
    # C: original measured window utility beyond C.
    ax=panel(2,'c','Measured FTIR: conditional property gain',ylabel='ΔMSE vs RDKit (+ improves)')
    z,ci=gainarr('C+F')
    ax.bar(ix,z,width=.69,color=[COLOR['C+F'] if q>=0 else COLOR['negative'] for q in z],zorder=3)
    errbar(ax,z,ci);ax.axhline(0,color='#717980',lw=1);bandaxis(ax)
    # D: predicted features do not create additional conditional info.
    ax=panel(3,'d','Predicted FTIR: reparameterization effect',ylabel='ΔMSE vs RDKit (+ improves)')
    z,ci=gainarr('C+Fhat')
    ax.bar(ix,z,width=.69,color=[COLOR['C+Fhat'] if q>=0 else COLOR['negative'] for q in z],zorder=3)
    errbar(ax,z,ci);ax.axhline(0,color='#717980',lw=1);bandaxis(ax)
    # E: residual value.
    ax=panel(4,'e','FTIR reconstruction residual: property gain',ylabel='ΔMSE vs RDKit (+ improves)')
    z,ci=gainarr('C+Fres')
    ax.bar(ix,z,width=.69,color=[COLOR['C+Fres'] if q>=0 else COLOR['negative'] for q in z],zorder=3)
    errbar(ax,z,ci);ax.axhline(0,color='#717980',lw=1);bandaxis(ax)
    # F: predefined priority bands, 3 models.
    ax=panel(5,'f','Three predeclared diagnostic bands',ylabel='ΔMSE vs RDKit')
    xx=np.arange(len(PRIORITY));bw=.235
    for j,(m,col) in enumerate([('C+Fhat',COLOR['C+Fhat']),('C+Fres',COLOR['C+Fres']),('C+F',COLOR['C+F'])]):
        values=[gains[w][m]['delta_MSE_positive_helpful'] for w in PRIORITY]
        ax.bar(xx+(j-1)*bw,values,bw,color=col,label={'C+Fhat':'Predicted','C+Fres':'Residual','C+F':'Measured'}[m],zorder=3)
    ax.set_xticks(xx,list(PRIORITY),fontsize=8.8);ax.axhline(0,color='#717980',lw=.9)
    ax.legend(frameon=False,ncol=3,loc='best',fontsize=7.5)
    # G: do harder-to-recover bands have more residual utility?
    ax=panel(6,'g','Spectral recoverability vs residual utility',xlabel='C → FTIR latent R²',ylabel='Residual conditional ΔMSE')
    gains_res=np.array([gains[w]['C+Fres']['delta_MSE_positive_helpful'] for w in windows])
    ax.scatter(vv,gains_res,s=55,c=[COLOR['C+Fres'] if q>0 else COLOR['negative'] for q in gains_res],alpha=.85)
    for j,(x,yv) in enumerate(zip(vv,gains_res)):
        ax.annotate(str(j+1),(x,yv),xytext=(3,3),textcoords='offset points',fontsize=7.8)
    ax.axhline(0,color='#747c84',lw=.85);ax.axvline(0,color='#a3aab0',lw=.75,ls='--')
    # H: repeat split stability only for explicitly motivated bands.
    ax=panel(7,'h','Residual gain stability across seeds',xlabel='FTIR window (cm⁻¹)',ylabel='Seed')
    hm=np.array([gains[w]['C+Fres']['per_seed_delta_MSE'] for w in PRIORITY]).T
    bound=max(.03,float(np.nanquantile(np.abs(hm),.90)))
    im=ax.imshow(hm,aspect='auto',vmin=-bound,vmax=bound,cmap='PuOr',interpolation='nearest')
    ax.set_xticks(np.arange(len(PRIORITY)),list(PRIORITY));ax.set_yticks(np.arange(len(a.seeds)),[str(s) for s in a.seeds])
    fig.colorbar(im,ax=ax,fraction=.046,pad=.025,label='ΔMSE').ax.tick_params(labelsize=7.5)
    ax.grid(False)
    # I: polymer-level effect heterogeneity: TRUE target only used post hoc.
    ax=panel(8,'i','Per-polymer benefit and extreme targets (post hoc)',xlabel='Measured log₁₀ CO₂',ylabel='Δsquared error: C − (C+residual F)')
    yt=np.asarray(r['measured_log10_target'],float)
    delta=np.asarray(r['selected_polymer_level_effects']['ALL']['polymer_delta_MSE_residual_vs_C'],float)
    low=yt<a.low_co2_threshold
    ax.scatter(yt[~low],delta[~low],s=26,color=COLOR['C+Fres'],alpha=.52,label='Other polymers')
    if np.any(low):ax.scatter(yt[low],delta[low],s=56,color=COLOR['negative'],marker='D',label=f'Low CO₂ (n={low.sum()})')
    ax.axhline(0,color='#747c84',lw=1)
    ax.legend(frameon=False,fontsize=7.9)
    # No footer text on axes; keep labels unclipped.
    fig.savefig(path,dpi=a.dpi,facecolor='white',bbox_inches='tight',pad_inches=.14)
    plt.close(fig)


def main():
    a = parse_args()
    os.environ.setdefault('OMP_NUM_THREADS',str(a.threads))
    os.environ.setdefault('MKL_NUM_THREADS',str(a.threads))
    root = Path(__file__).resolve().parent
    helper = root/'4_latent_13c_spectral_property_cliffs_audit.py'
    if not helper.is_file():
        raise FileNotFoundError(f'Place 13c source beside this script: {helper}')
    old = import_file(helper, 'stage13e_13c_loader')
    if a.self_test:
        td = Path(tempfile.mkdtemp(prefix='stage13e_selftest_'))
        a.input_dir = str(old.synth_source(td))
        a.output_dir = str(td/'4_latent_13e_outputs')
        a.seeds = [40,42]; a.folds = 3; a.inner_folds = 2
        a.mapper_folds = 2; a.bootstrap = 100; a.dpi = 145
        print('[13e] SYNTHETIC SELF-TEST; figures do NOT represent Bath results')
    output = Path(a.output_dir).expanduser().resolve() if a.output_dir else root/'4_latent_13e_outputs'
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=a.threads):
        report = audit(a, old, root)
    png = output/(STAGE+'.png')
    js = output/(STAGE+'.json')
    draw(report,png,a)
    data = json.dumps(serialize(report),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    if len(data.encode('utf-8'))>=MAX_JSON_BYTES:
        png.unlink(missing_ok=True)
        raise ValueError('JSON exceeds 10MB; increase compactness; no truncated JSON written')
    js.write_text(data,encoding='utf-8')
    print('[13e] Matched polymers:',report['cohort']['n_matched_polymers'])
    for name in MODELS:
        print('   %-15s  mean group-held-out R² = % .4f' % (name,report['metrics']['ALL'][name]['mean_R2']))
    print('[13e] PNG:',png)
    print('[13e] JSON:',js,'(%.3f MB)' % (len(data)/1e6))


if __name__ == '__main__':
    main()
