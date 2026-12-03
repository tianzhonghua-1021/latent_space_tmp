#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_14c | Polymer-level target-permutation identity shortcut audit.

Scientific hypothesis:
    Random-spectrum KFold can achieve high CO2 permeability prediction by
    recognising previously observed polymer IDs rather than learning a
    cross-polymer chemistry-property relationship.

Design:
  1. Reproduce 13b-style fold-local FTIR PCA(24) -> CatBoost regression for
     original CO2 log10 targets with Random KFold and polymer GroupKFold.
  2. Repeat after PERMUTING TARGETS ACROSS POLYMERS (not rows). All repeated
     FTIR spectra of a polymer retain the same shuffled target. No spectrum,
     polymer ID, fold, preprocessing or model hyperparameter is changed.
  3. Include a labelled ORACLE polymer-ID lookup (diagnostic upper bound,
     not a usable generalization predictor) for both real and shuffled labels.
  4. Evaluate spectrum-weighted and polymer-macro out-of-fold R2 separately.

Exactly matches the existing 4_latent_13b code for data loading, interpolation,
random vs group split construction, fold-local PCA+StandardScaler, and CatBoost
settings. To avoid silently diverging from those protocols, this script imports
13b functions directly. Keep both .py files beside each other in polybench2026.

RUN (from polybench2026 root):
  python 4_latent_14c_polymer_label_permutation.py --target CO2 --threads 4
  python 4_latent_14c_polymer_label_permutation.py --target CO2 --permutations 100 --threads 4
  python 4_latent_14c_polymer_label_permutation.py --self-test

INPUT: identical Bath data to 13a/13b.
OUTPUT: ONE 2x2 PNG and ONE JSON (<10 MB) in 4_latent_14c_outputs.

Interpretation:
  A persistently high Random R2 after identity-level target shuffling supports
  an identity/replicate lookup shortcut. GroupKFold failure on shuffled labels
  is expected and does not prove chemistry was irrelevant in real labels.
  Even a high random shuffled R2 is not causal proof of memorization: correlated
  acquisition and preparation effects can also encode polymer identity.
  Observed-vs-permutation p-values condition on the cohort, CV split and
  exchangeability of polymer-level labels; they are exploratory, not evidence
  for a universal chemical mechanism.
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
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from tqdm.auto import tqdm

NAME = '4_latent_14c_polymer_label_permutation'
LIMIT_BYTES = 10_000_000
COLORS = {'random': '#4779a9', 'polymer_group': '#c57d57',
          'oracle': '#308e85', 'null': '#9da4aa', 'actual': '#b55e43'}
PROTOCOLS = ('random', 'polymer_group')


def get_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir', type=str, default=None,
                   help='Bath source root; by default auto-detect as in 13b')
    p.add_argument('--out-dir', type=str, default=None)
    p.add_argument('--target', type=str, default='CO2',
                   choices=['CO2', 'H2', 'He', 'N2', 'O2', 'CH4'])
    p.add_argument('--seeds', type=int, nargs='+', default=[40, 42, 123, 2025, 2026],
                   help='5-fold CV seeds used for real-label baseline')
    p.add_argument('--perm-cv-seed', type=int, default=40,
                   help='Single fixed CV seed for every permuted-label replicate')
    p.add_argument('--perm-rng-seed', type=int, default=20261403)
    p.add_argument('--permutations', type=int, default=50,
                   help='Polymer-level random target permutations; 100+ gives finer Monte Carlo p-values')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--ftir-dim', type=int, default=24)
    p.add_argument('--preprocess', choices=['raw', 'spectrum_zscore'], default='raw')
    p.add_argument('--iterations', type=int, default=400)
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--learning-rate', type=float, default=0.05)
    p.add_argument('--l2', type=float, default=5.0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--self-test', action='store_true',
                   help='End-to-end test on 13b synthetic FTIR cohort, no actual research conclusions')
    a = p.parse_args()
    if (a.folds < 2 or a.ftir_dim < 1 or a.iterations < 1 or
            a.threads < 1 or a.permutations < 2 or not a.seeds):
        p.error('Require folds>=2, ftir-dim>=1, iterations>=1, threads>=1, permutations>=2, seeds nonempty')
    if len(set(a.seeds)) != len(a.seeds):
        p.error('Real-label --seeds must be unique')
    return a


def load_reference_module(script_folder):
    path = script_folder / '4_latent_13b_identity_property_gap_audit.py'
    if not path.is_file():
        raise FileNotFoundError(
            f'Required 13b reference not found: {path}\n'
            'Copy 4_latent_13b_identity_property_gap_audit.py into the same project folder. '
            '14c deliberately reuses its original data/CV/preprocessing code.')
    spec = importlib.util.spec_from_file_location('latent13b_reference', path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load 13b reference script: {path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for required in ('cohort', 'read_spectra', 'locate_source', 'cv_splits',
                     'embed_fold', 'row_zscore', 'score', 'synth_source', 'file_hash'):
        if not hasattr(mod, required):
            raise RuntimeError(f'13b reference missing function {required}')
    return mod, path


def fnum(v):
    v = float(v)
    return round(v, 6) if np.isfinite(v) else None


def summaries(values):
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(x):
        return None
    lo, q25, med, q75, hi = np.quantile(x, [.025, .25, .5, .75, .975])
    return {'n': int(len(x)), 'mean': fnum(x.mean()),
            'sd': fnum(x.std(ddof=1)) if len(x)>1 else 0.0,
            'p025': fnum(lo), 'p25': fnum(q25), 'median': fnum(med),
            'p75': fnum(q75), 'p975': fnum(hi),
            'min': fnum(x.min()), 'max': fnum(x.max())}


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return fnum(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def group_targets(ids, target):
    # Dataset.csv has one target per Item. Check assumption again at numeric level.
    unique_ids, inverse = np.unique(ids, return_inverse=True)
    one = np.empty(len(unique_ids), dtype=float)
    counts = np.bincount(inverse, minlength=len(unique_ids))
    for i in range(len(unique_ids)):
        yy = target[inverse == i]
        if len(yy) == 0 or not np.allclose(yy, yy[0], rtol=0, atol=1e-10):
            raise AssertionError('Every polymer must have exactly one property target')
        one[i] = yy[0]
    return unique_ids, inverse, one, counts


def prepare_folds(ref, X, ids, folds, seed, pca_dim):
    """Cache label-blind fold-local features; no target labels are used in PCA."""
    result = {}
    for protocol in PROTOCOLS:
        cached = []
        for fold, (tr, te) in enumerate(ref.cv_splits(ids, seed, folds, protocol)):
            tr = np.asarray(tr, dtype=int)
            te = np.asarray(te, dtype=int)
            if protocol == 'polymer_group' and np.intersect1d(ids[tr], ids[te]).size:
                raise AssertionError(f'Group leakage at seed={seed}, fold={fold}')
            xtr, xte, k = ref.embed_fold(X[tr], X[te], pca_dim, seed + fold * 1001)
            seen = np.isin(ids[te], np.unique(ids[tr]))
            cached.append({'train': tr, 'test': te, 'Xtrain': xtr,
                           'Xtest': xte, 'pca_dim': int(k),
                           'fit_seed': seed + fold*1001, 'seen': seen})
        result[protocol] = cached
    return result


def fit_cv(folds_cache, y, ids, ref, cfg):
    """CatBoost + label-only polymer ID oracle; returns fully OOF metrics."""
    out = {}
    for protocol in PROTOCOLS:
        prediction = np.full(len(y), np.nan, dtype=float)
        oracle_prediction = np.full(len(y), np.nan, dtype=float)
        seen_test = np.zeros(len(y), dtype=bool)
        count_test = np.zeros(len(y), dtype=int)
        for fold in folds_cache[protocol]:
            tr, te = fold['train'], fold['test']
            model = CatBoostRegressor(
                iterations=cfg.iterations,
                depth=cfg.depth,
                learning_rate=cfg.learning_rate,
                l2_leaf_reg=cfg.l2,
                loss_function='RMSE',
                thread_count=cfg.threads,
                random_seed=fold['fit_seed'],
                verbose=False,
                allow_writing_files=False)
            model.fit(fold['Xtrain'], y[tr])
            prediction[te] = np.asarray(model.predict(fold['Xtest']), dtype=float)
            # Oracle knows the TRUE ID of the test polymer (not FTIR-inferred ID).
            # The lookup is only possible for polymer IDs seen in training.
            lookup = {g: float(y[tr][ids[tr] == g][0]) for g in np.unique(ids[tr])}
            fallback = float(y[tr].mean())
            oracle_prediction[te] = np.array([lookup.get(g, fallback) for g in ids[te]])
            seen_test[te] = fold['seen']
            count_test[te] += 1
        if not (np.all(count_test == 1) and np.isfinite(prediction).all()
                and np.isfinite(oracle_prediction).all()):
            raise AssertionError(f'Incomplete OOF assignment ({protocol})')
        metrics = ref.score(y, prediction, ids)
        oracle_metrics = ref.score(y, oracle_prediction, ids)
        # For Random splits only, this estimates how prevalent the identity
        # lookup shortcut COULD be. It is not an observed feature of CatBoost.
        metrics['test_spectrum_fraction_with_seen_polymer'] = fnum(seen_test.mean())
        if seen_test.any():
            metrics['test_spectrum_MAE_seen_id'] = fnum(np.mean(np.abs(
                prediction[seen_test]-y[seen_test])))
        if (~seen_test).any():
            metrics['test_spectrum_MAE_unseen_id'] = fnum(np.mean(np.abs(
                prediction[~seen_test]-y[~seen_test])))
        out[protocol] = {'CatBoost': metrics, 'Oracle_ID': oracle_metrics}
    return out


def plot_box(ax, null_by_protocol, obs_by_protocol, metric, model, title, ylabel):
    values = [np.array([d[protocol][model][metric] for d in null_by_protocol], dtype=float)
              for protocol in PROTOCOLS]
    bx = ax.boxplot(values, positions=[0, 1], widths=.44, patch_artist=True,
                    showfliers=False, whis=(2.5, 97.5),
                    medianprops={'color': '#414a50', 'linewidth': 1.5})
    for i, patch in enumerate(bx['boxes']):
        patch.set_facecolor(COLORS[PROTOCOLS[i]])
        patch.set_alpha(.25)
        patch.set_edgecolor(COLORS[PROTOCOLS[i]])
    for prop in ('whiskers', 'caps'):
        for obj in bx[prop]:
            obj.set_color('#7c858f')
    for i, protocol in enumerate(PROTOCOLS):
        obs = [d[protocol][model][metric] for d in obs_by_protocol]
        jitter = np.linspace(-.09, .09, len(obs))
        ax.scatter(np.full(len(obs), i) + jitter, obs, color=COLORS['actual'],
                   marker='D', s=25, zorder=4, edgecolors='white', linewidths=.4,
                   label='Real labels (CV seeds)' if i == 0 else None)
        ax.text(i+.19, float(np.mean(values[i])), 'shuffled', fontsize=7.5,
                color='#70787d', rotation=90, ha='center', va='center')
    ax.axhline(0, ls='--', lw=.9, c='#555555', alpha=.6)
    ax.set_xticks([0,1], ['Random KFold', 'Polymer GroupKFold'])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.legend(loc='upper right', fontsize=7.5, frameon=False)
    ax.grid(axis='y', alpha=.12)


def draw(report, filename):
    real = report['real_results']
    null = report['shuffled_results']
    real_list = [x['metrics'] for x in real]
    null_list = [x['metrics'] for x in null]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5,
                         'axes.titlesize': 11, 'axes.labelsize': 9.5,
                         'savefig.facecolor': 'white', 'axes.linewidth': .8,
                         'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), constrained_layout=True)
    plot_box(axes[0, 0], null_list, real_list, 'spectrum_R2', 'CatBoost',
             'A | FTIR CatBoost: spectrum-weighted generalization',
             'Out-of-fold spectrum R²')
    plot_box(axes[0, 1], null_list, real_list, 'polymer_macro_R2', 'CatBoost',
             'B | FTIR CatBoost: equal weight per polymer',
             'Out-of-fold polymer-macro R²')
    # Panel C: randomized labels are still recoverable when identity is known.
    ax = axes[1, 0]
    x_pos = [0, 1]
    for i, model in enumerate(['CatBoost', 'Oracle_ID']):
        original = np.array([d['random'][model]['spectrum_R2'] for d in real_list])
        permuted = np.array([d['random'][model]['spectrum_R2'] for d in null_list])
        center = float(permuted.mean())
        bottom, top = np.quantile(permuted, [.025, .975])
        ax.errorbar(i-.13, center,
                    yerr=[[center-bottom],[top-center]],
                    fmt='o', color=COLORS['null'], ecolor=COLORS['null'],
                    capsize=5, ms=6, label='Shuffled labels: mean / 95% range' if i==0 else None)
        ax.scatter(np.full(len(original), i+.13), original, color=COLORS['actual'],
                   marker='D', s=24, alpha=.85,
                   label='Original labels: 5 CV seeds' if i==0 else None, zorder=5)
        ax.plot([i-.23,i+.23],[0,0],c='black',alpha=.2,lw=.65)
    ax.set_xticks(x_pos, ['FTIR CatBoost', 'True-ID lookup (oracle)'])
    ax.axhline(0, c='#555', ls='--', lw=.9, alpha=.6)
    ax.set_ylabel('Random KFold OOF spectrum R²')
    ax.set_title('C | Can the shuffled target still be recovered by identity?')
    ax.legend(loc='lower left', fontsize=7.5, frameon=False)
    ax.grid(axis='y', alpha=.12)
    ax.text(.02,.97, f'Test spectra with train-seen identity: '
            f'{real_list[0]["random"]["CatBoost"]["test_spectrum_fraction_with_seen_polymer"]:.1%}',
            transform=ax.transAxes, va='top', fontsize=8, color='#55616a')
    # Panel D: distribution of paired permuted-model scores in both protocols.
    ax = axes[1, 1]
    x = np.array([d['random']['CatBoost']['polymer_macro_R2'] for d in null_list])
    y = np.array([d['polymer_group']['CatBoost']['polymer_macro_R2'] for d in null_list])
    ax.scatter(x, y, s=22, color=COLORS['null'], alpha=.65,
               edgecolors='none', label='Shuffled polymer labels')
    matched = next(d for d in real if d['seed'] == report['parameters']['perm_cv_seed'])
    rx = matched['metrics']['random']['CatBoost']['polymer_macro_R2']
    ry = matched['metrics']['polymer_group']['CatBoost']['polymer_macro_R2']
    ax.scatter([rx], [ry], marker='*', s=205, facecolor=COLORS['actual'],
               edgecolors='white', linewidths=.6, zorder=6,
               label='Original labels, matched CV seed')
    ax.axhline(0, c='#555', ls='--', lw=.9, alpha=.6)
    ax.axvline(0, c='#555', ls=':', lw=.9, alpha=.6)
    ax.set_xlabel('Random KFold polymer-macro R²')
    ax.set_ylabel('GroupKFold polymer-macro R²')
    ax.set_title('D | Paired permutation null: identity vs transfer')
    ax.legend(loc='best', fontsize=7.5, frameon=False)
    ax.grid(alpha=.12)
    fig.suptitle('4_latent_14c | Identity-preserving target-shuffle test | '
                 f'{report["target"]} | {report["cohort"]["n_polymers"]} polymers / '
                 f'{report["cohort"]["n_spectra"]} FTIR spectra | '
                 f'{len(null)} permutations', fontsize=12.5)
    fig.savefig(filename, dpi=175)
    plt.close(fig)


def main():
    a = get_args()
    root = Path(__file__).resolve().parent
    ref, reference_path = load_reference_module(root)
    test_folder = None
    if a.self_test:
        test_folder = tempfile.TemporaryDirectory(prefix='latent14c_synthetic_')
        fake = Path(test_folder.name)
        a.input_dir = str(ref.synth_source(fake))
        a.out_dir = str(fake / '14c_outputs')
        a.seeds = [40,42]
        a.perm_cv_seed = 40
        a.permutations = 6
        a.folds = 3
        a.iterations = 35
        a.ftir_dim = 12
        a.threads = 2
        print('[14c] Running SYNTHETIC end-to-end self-test; no scientific estimates')
    os.environ.setdefault('OMP_NUM_THREADS', str(a.threads))
    os.environ.setdefault('MKL_NUM_THREADS', str(a.threads))
    base = ref.locate_source(root, a.input_dir)
    out = Path(a.out_dir).expanduser().resolve() if a.out_dir else root / '4_latent_14c_outputs'
    out.mkdir(parents=True, exist_ok=True)
    meta, links, raw = ref.cohort(base, a.target)
    X, grid = ref.read_spectra(base, links, meta)
    if a.preprocess == 'spectrum_zscore':
        X = ref.row_zscore(X)
    ids = meta.Item.to_numpy()
    target = np.log10(meta[ref.TARGETS[a.target]].to_numpy(dtype=float))
    unique_ids, inverse, target_by_polymer, group_sizes = group_targets(ids, target)
    if len(unique_ids) < a.folds:
        raise ValueError('Not enough distinct polymers for GroupKFold')
    print(f'[14c] {len(ids)} spectra | {len(unique_ids)} polymers | '
          f'counts per polymer {int(group_sizes.min())}-{int(group_sizes.max())}')
    seeds_for_cache = list(dict.fromkeys([*a.seeds, a.perm_cv_seed]))
    fold_features = {}
    for seed in tqdm(seeds_for_cache, desc='Fold-local PCA caches', unit='seed'):
        fold_features[seed] = prepare_folds(ref, X, ids, a.folds, seed, a.ftir_dim)
    actual = []
    for seed in tqdm(a.seeds, desc='Original-label CatBoost', unit='seed'):
        actual.append({'seed': int(seed),
                       'metrics': fit_cv(fold_features[seed], target, ids, ref, a)})
    # Always compute the matched actual CV seed if user did not include it.
    if a.perm_cv_seed not in a.seeds:
        actual.append({'seed': int(a.perm_cv_seed),
                       'metrics': fit_cv(fold_features[a.perm_cv_seed], target, ids, ref, a)})
    perm_rng = np.random.default_rng(a.perm_rng_seed)
    null = []
    for index in tqdm(range(a.permutations), desc='Polymer-level label permutations', unit='perm'):
        # NEVER shuffle row labels: permuting across unique polymer IDs keeps
        # every replicate assigned the SAME (incorrect) target.
        shuffled_group_targets = target_by_polymer[perm_rng.permutation(len(unique_ids))]
        yperm = shuffled_group_targets[inverse]
        if not np.allclose(np.sort(np.unique(yperm)), np.sort(np.unique(target)), atol=1e-12):
            # If original targets have duplicates np.unique still preserves multiset equivalence.
            raise AssertionError('Shuffled labels changed the distinct target values')
        if not np.allclose(np.bincount(inverse, weights=yperm) /
                           np.bincount(inverse), shuffled_group_targets):
            raise AssertionError('Label permutation violated within-polymer consistency')
        null.append({'permutation': int(index + 1),
                     'metrics': fit_cv(fold_features[a.perm_cv_seed], yperm, ids, ref, a)})
    # Include the actual matched seed in the metrics and plotting comparisons;
    # if not in the user-requested seed set, it is a separate baseline replicate.
    matched = next(d for d in actual if d['seed'] == a.perm_cv_seed)
    summary = {}
    for protocol in PROTOCOLS:
        summary[protocol] = {}
        for model in ('CatBoost','Oracle_ID'):
            entry = {}
            for key in ('spectrum_R2', 'polymer_macro_R2', 'spectrum_MAE', 'polymer_macro_MAE'):
                obs = [d['metrics'][protocol][model][key] for d in actual]
                dist = [d['metrics'][protocol][model][key] for d in null]
                matched_score = float(matched['metrics'][protocol][model][key])
                greater_is_better = key.endswith('R2')
                p = (1 + sum((v >= matched_score) if greater_is_better else
                             (v <= matched_score) for v in dist)) / (len(dist)+1)
                entry[key] = {'original_across_seeds': summaries(obs),
                              'original_matched_seed': fnum(matched_score),
                              'shuffled_null': summaries(dist),
                              'permutation_p_one_sided_original_better': fnum(p)}
            summary[protocol][model] = entry
    dataset_path = base/'data/bath1709/Dataset.csv'
    graphs_path = base/'data/bath1709/graphs.csv'
    report = {
        'name': NAME,
        'target': a.target,
        'target_transform': 'log10(positive permeability in Dataset.csv)',
        'experiment': 'permute distinct polymer targets across Item identities, then broadcast one target to all corresponding FTIR spectra',
        'cohort': {'n_spectra': int(len(ids)),
                   'n_polymers': int(len(unique_ids)),
                   'n_spectra_per_polymer_min': int(group_sizes.min()),
                   'n_spectra_per_polymer_median': fnum(np.median(group_sizes)),
                   'n_spectra_per_polymer_max': int(group_sizes.max()),
                   'spectrum_grid_points': int(len(grid)),
                   'spectrum_grid_range_cm_inverse': [fnum(grid[0]), fnum(grid[-1])]},
        'provenance': {'reference_13b_script': reference_path.name,
                       'reference_13b_sha256': ref.file_hash(reference_path),
                       'Dataset_csv_sha256': ref.file_hash(dataset_path),
                       'graphs_csv_sha256': ref.file_hash(graphs_path),
                       'source_dir': str(base)},
        'parameters': {
            'real_cv_seeds': a.seeds,
            'perm_cv_seed': int(a.perm_cv_seed),
            'permutation_rng_seed': int(a.perm_rng_seed),
            'permutations': int(a.permutations),
            'folds': int(a.folds),
            'ftir_dim': int(a.ftir_dim),
            'preprocess': a.preprocess,
            'iterations': int(a.iterations),
            'depth': int(a.depth),
            'learning_rate': a.learning_rate,
            'l2_leaf_reg': a.l2,
            'threads': int(a.threads),
            'pca_and_scaler_fold_local': True,
            'permutations_are_polymer_level': True,
            'repeated_spectra_share_one_target': True,
            'all_permutations_use_identical_splits_and_features': True,
            'self_test': bool(a.self_test)},
        'summary': summary,
        'real_results': actual,
        'shuffled_results': null,
        'interpretation_notes': [
            'Each shuffled polymer target is assigned to all its spectra; spectrum-wise independent shuffling is not used.',
            'Random CV tests often contain known polymer identities, and the ID oracle uses the true Item explicitly. CatBoost does NOT receive Item as a feature.',
            'GroupKFold prohibits polymer identity overlap in train and test, unlike Random KFold.',
            'R2 at spectrum level weights polymers with more spectra more heavily; polymer-macro R2 weights each polymer equally.',
            'The shuffled-null is conditional on the cohort, fixed CV split and target exchangeability. Repeated CV seeds are not independent external datasets.',
            'A high shuffled Random R2 indicates possible memorization of identity or correlated spectra; it does not prove no chemistry is learned on original labels.',
            'A near-zero or negative shuffled Group R2 is expected under exchangeable labels; it alone does not diagnose why original Group R2 is limited.',
            'The ID oracle is a theoretical diagnostic upper bound for unseen spectra of known polymers, not a deployable predictor for unseen polymers.',
            'A stronger Random than Group performance under original labels can reflect sample heterogeneity and domain shift as well as identity shortcut.',
            'Predictions, trained models, PCA loadings and large intermediates are intentionally not serialized.'
        ]}
    png = out / f'{NAME}.png'
    js = out / f'{NAME}.json'
    payload = json.dumps(json_safe(report), ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    nbytes = len(payload.encode('utf-8'))
    if nbytes >= LIMIT_BYTES:
        raise RuntimeError(f'JSON would exceed 10 MB: {nbytes/1e6:.2f} MB')
    draw(report, png)
    js.write_text(payload, encoding='utf-8')
    for protocol in PROTOCOLS:
        obs = summary[protocol]['CatBoost']['polymer_macro_R2']['original_matched_seed']
        shuf = summary[protocol]['CatBoost']['polymer_macro_R2']['shuffled_null']
        p = summary[protocol]['CatBoost']['polymer_macro_R2']['permutation_p_one_sided_original_better']
        print(f'[14c] {protocol:13s} | original polymer-macro R2={obs:+.3f} | '
              f'shuffled mean={shuf["mean"]:+.3f}, 95% null [{shuf["p025"]:+.3f}, {shuf["p975"]:+.3f}] | p={p:.4f}')
    oracle = summary['random']['Oracle_ID']['spectrum_R2']['shuffled_null']
    print(f'[14c] Shuffled-label oracle Random spectrum R2 mean={oracle["mean"]:.3f}')
    print(f'[14c] PNG : {png}')
    print(f'[14c] JSON: {js} ({nbytes / 1e6:.3f} MB)')
    if a.self_test:
        assert png.is_file() and js.is_file()
        assert len(null) == 6 and all(np.isfinite(z['metrics']['random']['CatBoost']['polymer_macro_R2']) for z in null)
        assert all(z['metrics']['polymer_group']['CatBoost']['test_spectrum_fraction_with_seen_polymer'] == 0 for z in null)
        # The ID oracle *must* reconstruct shuffled labels exactly wherever an ID is present.
        assert all(z['metrics']['random']['Oracle_ID']['spectrum_MAE'] <=
                   z['metrics']['polymer_group']['Oracle_ID']['spectrum_MAE'] for z in null)
        print('[14c] SELF-TEST PASSED (synthetic data, not research results)')
        test_folder.cleanup()


if __name__ == '__main__':
    main()
