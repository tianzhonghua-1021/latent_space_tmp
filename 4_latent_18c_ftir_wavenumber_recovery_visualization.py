#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_18c | Integrated FTIR backmapping + CO2 window sensitivity.

This is a fresh stage-18c run. It does NOT just read old 18a curves.
It re-runs:
1) FTIR backmapping from seven feature views:
   - RDKit
   - Pre-trained Polymer
   - Chain descriptor
   - RDKit + Polymer
   - RDKit + Chain
   - Polymer + Chain
   - RDKit + Polymer + Chain
2) CO2-sensitive FTIR window testing in one script.

Outputs:
- one 9-panel PNG (600 dpi)
- one compact JSON with numeric results, interval tables, and PCA dimensions.

Design choices:
- grouped repeated nested validation on polymer Items
- polymer-mean FTIR spectra are the recovery target
- fold-local preprocessing and PCA only
- all 129 polymers are retained by median fill + missingness masks
- each latent block is compressed separately before any fusion
"""
from __future__ import annotations
import argparse, sys, json, hashlib, importlib.util
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

NAME = '4_latent_18c_ftir_wavenumber_recovery_visualization'
LIMIT_BYTES = 10_000_000
COL = {
    'RDKit': '#4f81bd',
    'Polymer': '#8f79b6',
    'Chain': '#d18a5a',
    'RP': '#8d959d',
    'RC': '#2a918a',
    'PC': '#5e90a0',
    'RPC': '#3b8b84',
    'strong': '#27877f',
    'explore': '#9ad7d2',
    'negative': '#c57d57',
    'ink': '#273948',
}

VIEW_SPECS = [
    ('RDKit', ('RDKit',), 'RDKit'),
    ('Polymer', ('Polymer',), 'Pre-trained Polymer'),
    ('Chain', ('Chain',), 'Chain descriptor'),
    ('RP', ('RDKit', 'Polymer'), 'RDKit + Polymer'),
    ('RC', ('RDKit', 'Chain'), 'RDKit + Chain'),
    ('PC', ('Polymer', 'Chain'), 'Polymer + Chain'),
    ('RPC', ('RDKit', 'Polymer', 'Chain'), 'All three'),
]

# Broad + focused FTIR candidate windows, freshly re-tested here.
CO2_WINDOWS = [
    ('650-900', 650., 900.),
    ('900-1200', 900., 1200.),
    ('1000-1250', 1000., 1250.),
    ('1200-1500', 1200., 1500.),
    ('1500-1800', 1500., 1800.),
    ('1800-2200', 1800., 2200.),
    ('2200-2500', 2200., 2500.),
    ('2500-2800', 2500., 2800.),
    ('2800-3100', 2800., 3100.),
    ('3100-3600', 3100., 3600.),
    ('3600-4000', 3600., 4000.),
]


def imp(path, name):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target', default='CO2', choices=['CO2'])
    p.add_argument('--seeds', nargs='+', type=int, default=[40, 42, 123, 2025, 2026])
    p.add_argument('--outer-folds', type=int, default=5)
    p.add_argument('--inner-folds', type=int, default=3)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--ftir-dim', type=int, default=24,
                   help='Target FTIR PCA dimension used for the translator.')
    p.add_argument('--rdkit-dim', type=int, default=10,
                   help='PCA dimension for the RDKit block before backmapping.')
    p.add_argument('--polymer-dim', type=int, default=24,
                   help='PCA dimension for the pretrained Polymer block before backmapping.')
    p.add_argument('--chain-dim', type=int, default=24,
                   help='PCA dimension for the Chain block before backmapping.')
    p.add_argument('--window-dim', type=int, default=4,
                   help='Dedicated PCA dimension assigned to the tested FTIR window in the CO2 test.')
    p.add_argument('--alphas', nargs='+', type=float, default=[1, 10, 100, 1000])
    p.add_argument('--threshold', type=float, default=0.30,
                   help='Pointwise R2 threshold used to define recovered intervals.')
    p.add_argument('--min-points', type=int, default=3,
                   help='Minimum adjacent measured wavenumbers per interval.')
    p.add_argument('--dpi', type=int, default=600)
    p.add_argument('--replot-json', type=Path, default=None,
                   help='Redraw PNG from an existing fresh 18c JSON without retraining or modifying the JSON.')
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--allow-no-manifest', action='store_true')
    p.add_argument('--preprocess', choices=['raw', 'spectrum_zscore'], default='raw')
    p.add_argument('--encoder-mode', choices=['off', 'auto', 'require'], default='require')
    p.add_argument('--batch-size', type=int, default=64)
    for k in ['input-dir', 'reference-script', 'reference-14e', 'reference-14f', 'manifest',
              'reference-16a', 'reference-17e', 'out-dir', 'checkpoint',
              'embedding-npz', 'polymer-embeddings', 'embedding-prefix']:
        p.add_argument('--' + k)
    a = p.parse_args()
    if a.self_test:
        a.seeds = [40]
        a.outer_folds = 3
        a.inner_folds = 2
        a.bootstrap = 100
        a.ftir_dim = 8
        a.rdkit_dim = 6
        a.polymer_dim = 6
        a.chain_dim = 6
        a.window_dim = 2
        a.dpi = 200
    if min(a.outer_folds, a.inner_folds, a.bootstrap, a.ftir_dim, a.rdkit_dim, a.polymer_dim, a.chain_dim, a.window_dim, a.threads) < 1:
        p.error('Invalid non-positive configuration')
    if min(a.alphas) <= 0:
        p.error('All alphas must be > 0')
    return a


def pca_target(Y, dim, seed):
    return PCA(n_components=min(dim, len(Y)-1, Y.shape[1]), svd_solver='randomized', random_state=seed).fit(Y)


def median_impute_standardize(A, B, add_mask=True):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    keep = np.isfinite(A).any(0)
    if not keep.any():
        return np.zeros((len(A), 1)), np.zeros((len(B), 1)), {'kept_raw_dim': 0, 'mask_dim': 0, 'used_raw_dim': 1}
    A = A[:, keep]
    B = B[:, keep]
    ma = ~np.isfinite(A)
    mb = ~np.isfinite(B)
    med = np.nanmedian(np.where(ma, np.nan, A), 0)
    A = np.where(ma, med, A)
    B = np.where(mb, med, B)
    mu = A.mean(0)
    sd = A.std(0)
    valid = sd > 1e-8 * np.maximum(1.0, np.max(np.abs(A), 0))
    if not np.any(valid):
        U = np.zeros((len(A), 1))
        V = np.zeros((len(B), 1))
        mask_dim = 0
    else:
        U = np.clip((A[:, valid] - mu[valid]) / sd[valid], -50, 50)
        V = np.clip((B[:, valid] - mu[valid]) / sd[valid], -50, 50)
        mask_dim = 0
        if add_mask:
            mk = ma.any(0) & (~ma).any(0)
            if np.any(mk):
                U = np.c_[U, ma[:, mk].astype(float)]
                V = np.c_[V, mb[:, mk].astype(float)]
                mask_dim = int(np.sum(mk))
    return U, V, {
        'kept_raw_dim': int(np.sum(keep)),
        'used_raw_dim': int(U.shape[1]),
        'mask_dim': int(mask_dim),
    }


def compress_block(A, B, requested_dim, seed, add_mask=True):
    U, V, meta = median_impute_standardize(A, B, add_mask=add_mask)
    dim = min(requested_dim, len(U)-1, U.shape[1])
    dim = max(1, int(dim))
    if dim < U.shape[1]:
        p = PCA(n_components=dim, svd_solver='randomized', random_state=seed)
        U2 = p.fit_transform(U)
        V2 = p.transform(V)
    else:
        U2, V2 = U, V
    meta.update({'requested_dim': int(requested_dim), 'used_pca_dim': int(U2.shape[1])})
    return U2, V2, meta


def block_features(d, tr, te, a, seed):
    # Three atomic blocks: RDKit, Polymer, Chain. Chain = Geometry + Topology.
    r_tr, r_te, r_meta = compress_block(d['C'][tr], d['C'][te], a.rdkit_dim, seed+11, add_mask=True)
    p_tr, p_te, p_meta = compress_block(d['S'][tr], d['S'][te], a.polymer_dim, seed+23, add_mask=True)
    ch_raw_tr = np.c_[d['G'][tr], d['T'][tr]]
    ch_raw_te = np.c_[d['G'][te], d['T'][te]]
    c_tr, c_te, c_meta = compress_block(ch_raw_tr, ch_raw_te, a.chain_dim, seed+37, add_mask=True)
    blocks = {
        'RDKit': (r_tr, r_te),
        'Polymer': (p_tr, p_te),
        'Chain': (c_tr, c_te),
    }
    metas = {'RDKit': r_meta, 'Polymer': p_meta, 'Chain': c_meta}
    views = {}
    view_dims = {}
    for key, members, _ in VIEW_SPECS:
        A = np.concatenate([blocks[m][0] for m in members], axis=1)
        B = np.concatenate([blocks[m][1] for m in members], axis=1)
        views[key] = (A, B)
        view_dims[key] = {
            'members': list(members),
            'input_dim': int(sum(metas[m]['kept_raw_dim'] for m in members)),
            'processed_dim': int(A.shape[1]),
            'member_dims': {m: metas[m]['used_pca_dim'] for m in members},
        }
    return views, metas, view_dims


def predict_spectra(A, B, Y_train, target_pca, alpha):
    if A.shape[1] == 0:
        return np.tile(Y_train.mean(0), (len(B), 1))
    model = Ridge(alpha=alpha)
    Z = target_pca.transform(Y_train)
    pred = model.fit(A, Z).predict(B)
    out = target_pca.inverse_transform(pred)
    if not np.isfinite(out).all():
        raise FloatingPointError('Non-finite spectrum prediction')
    return out


def pool_clean(v):
    return float(v) if np.isfinite(v) else None


def recovery_metrics(Y_true, pred):
    den = np.mean((Y_true - Y_true.mean(0))**2)
    mse = np.mean((Y_true - pred)**2)
    return None if den <= 1e-14 else float(1 - mse / den)


def contiguous_intervals(w, y, threshold, min_points):
    good = np.isfinite(y) & (y >= threshold)
    jumps = np.diff(np.r_[False, good, False].astype(int))
    starts = np.flatnonzero(jumps == 1)
    ends = np.flatnonzero(jumps == -1)
    out = []
    for lo, hi in zip(starts, ends):
        if hi - lo < min_points:
            continue
        yy = y[lo:hi]
        peak_idx = lo + int(np.argmax(yy))
        out.append({
            'start_cm1': float(w[lo]),
            'end_cm1': float(w[hi - 1]),
            'n_points': int(hi - lo),
            'mean_point_R2': float(np.mean(yy)),
            'max_point_R2': float(y[peak_idx]),
            'peak_cm1': float(w[peak_idx]),
        })
    return out


def load_data(a, root):
    ref16 = imp(Path(a.reference_16a) if a.reference_16a else root / '4_latent_16a_pairwise_difference_regression.py', 'stage18c_16a')
    d = ref16.load(a, root)
    if a.self_test:
        rng = np.random.default_rng(18)
        d['grid'] = np.linspace(400, 4000, d['X'].shape[1])
        d['G'] = rng.normal(size=(len(d['ids']), 81))
        d['T'] = rng.normal(size=(len(d['ids']), 210))
        d['G'][:4] = np.nan
        d['T'][:4] = np.nan
        source17 = None
    else:
        jp = Path(a.reference_17e) if a.reference_17e else root / '4_latent_17e_recovered_chain_benchmark(1).json'
        if not jp.is_file():
            alt = root / '4_latent_17e_recovered_chain_benchmark.json'
            jp = alt if alt.is_file() else jp
        j = read_json(jp)
        if j.get('stability_revision') != '17e-scale-fix-v1':
            raise ValueError('Use corrected 17e JSON')
        if j['target'] != a.target or j['cohort']['Item'] != d['ids'].tolist() or not np.allclose(j['cohort']['actual_log10'], d['y'], atol=1e-7, rtol=0):
            raise ValueError('17e cohort mismatch')
        for k in ['Dataset_sha256', 'graphs_sha256', 'manifest_sha256']:
            if j['source'][k] != d['source'][k]:
                raise ValueError('17e source mismatch: ' + k)
        d['G'] = np.asarray(j['descriptor_values']['G-Multi'], float)
        d['T'] = np.asarray(j['descriptor_values']['T-Multi'], float)
        if d['G'].shape != (len(d['ids']), 81) or d['T'].shape != (len(d['ids']), 210):
            raise ValueError('Descriptor shape mismatch')
        rr = d['ref']
        base = rr.locate_source(root, a.input_dir)
        meta, link, raw = rr.cohort(base, a.target)
        xx, grid = rr.read_spectra(base, link, meta)
        xx = np.asarray(xx, float)
        if a.preprocess == 'spectrum_zscore':
            xx = rr.row_zscore(xx)
        if xx.shape != d['X'].shape or not np.allclose(xx, d['X'], equal_nan=True):
            raise ValueError('FTIR grid reload mismatch')
        d['grid'] = np.asarray(grid, float)
        source17 = {'path': str(jp), 'sha256': sha(jp)}
    d['Y'] = ref16.pool(d['X'], d['inv'], len(d['ids']))
    if d['S'] is None:
        raise RuntimeError('Pretrained Polymer embeddings are required')
    if not np.isfinite(d['Y']).all() or len(d['grid']) != d['Y'].shape[1]:
        raise ValueError('Invalid FTIR target grid')
    d['coverage'] = {
        'RDKit_rows': int(np.isfinite(d['C']).any(1).sum()),
        'Polymer_rows': int(np.isfinite(d['S']).any(1).sum()),
        'Chain_rows': int((np.isfinite(d['G']).any(1) & np.isfinite(d['T']).any(1)).sum()),
        'n_items': int(len(d['ids'])),
        'n_spectra': int(len(d['X'])),
    }
    return ref16, d, source17


def run_backmapping(ref16, d, a):
    Y = d['Y']
    n, w = Y.shape
    preds = {key: np.full((len(a.seeds), n, w), np.nan, dtype=np.float32) for key, _, _ in VIEW_SPECS}
    fold_records = []
    pca_dim_records = {blk: [] for blk in ['RDKit', 'Polymer', 'Chain']}
    view_dim_records = {key: [] for key, _, _ in VIEW_SPECS}
    for si, seed in enumerate(a.seeds):
        seen = np.zeros(n, int)
        for fold, (tr, te) in enumerate(ref16.folds(d, seed, a.outer_folds)):
            assert not np.intersect1d(tr, te).size
            seen[te] += 1
            print(f'[18c/backmap] seed {seed} fold {fold+1}/{a.outer_folds}', flush=True)
            inner_losses = {key: np.zeros(len(a.alphas), float) for key, _, _ in VIEW_SPECS}
            inner_seed = seed * 101 + 17 * fold + 71
            for j, (it, iv) in enumerate(ref16.folds(d, inner_seed, a.inner_folds, tr)):
                views, _, _ = block_features(d, it, iv, a, inner_seed + j * 109)
                p = pca_target(Y[it], a.ftir_dim, inner_seed + j * 13)
                for key, _, _ in VIEW_SPECS:
                    A, B = views[key]
                    for ai, alpha in enumerate(a.alphas):
                        q = predict_spectra(A, B, Y[it], p, alpha)
                        inner_losses[key][ai] += float(np.sum((Y[iv] - q) ** 2))
            chosen = {key: a.alphas[int(np.argmin(inner_losses[key]))] for key, _, _ in VIEW_SPECS}
            views, block_meta, view_meta = block_features(d, tr, te, a, seed + 1009 * fold)
            p = pca_target(Y[tr], a.ftir_dim, seed + 2003 * fold + 3)
            for blk in ['RDKit', 'Polymer', 'Chain']:
                pca_dim_records[blk].append(block_meta[blk])
            for key, _, _ in VIEW_SPECS:
                view_dim_records[key].append(view_meta[key])
                A, B = views[key]
                preds[key][si, te] = predict_spectra(A, B, Y[tr], p, chosen[key])
            fold_records.append({
                'seed': int(seed),
                'fold': int(fold),
                'train_n': int(len(tr)),
                'test_n': int(len(te)),
                'target_pca_dim': int(p.n_components_),
                'alphas': {k: float(v) for k, v in chosen.items()},
                'block_dims': block_meta,
                'view_dims': view_meta,
            })
        if not np.all(seen == 1):
            raise ValueError('Incomplete OOF coverage in backmapping')
    if not all(np.isfinite(v).all() for v in preds.values()):
        raise ValueError('Incomplete/non-finite backmapping predictions')
    return preds, fold_records, pca_dim_records, view_dim_records


def summarize_backmapping(d, preds, a):
    Y = d['Y']
    w = d['grid']
    den_global = np.mean((Y - Y.mean(0)) ** 2)
    den_wave = np.mean((Y - Y.mean(0)) ** 2, axis=0)
    summary = {}
    curves = {}
    intervals = {}
    per_item = {}
    for key, _, _ in VIEW_SPECS:
        e = (preds[key].astype(float) - Y[None]) ** 2
        mse_seed = e.mean(axis=(1, 2))
        r2_seed = 1 - mse_seed / den_global
        curve = 1 - np.divide(e.mean(0).mean(0), den_wave, out=np.full_like(den_wave, np.nan), where=den_wave > 1e-14)
        item_mse = e.mean(0).mean(1)
        summary[key] = {
            'global_R2': float(np.mean(r2_seed)),
            'seed_R2': [float(x) for x in r2_seed],
            'RMSE': float(np.sqrt(np.mean(e))),
        }
        curves[key] = curve
        intervals[key] = contiguous_intervals(w, curve, a.threshold, a.min_points)
        per_item[key] = item_mse
    return summary, curves, intervals, per_item


def spectral_pca_features(A_train, A_test, dim, seed):
    dim = min(dim, len(A_train)-1, A_train.shape[1])
    dim = max(1, int(dim))
    p = PCA(n_components=dim, svd_solver='randomized', random_state=seed)
    return p.fit_transform(A_train), p.transform(A_test), int(p.n_components_)


def co2_features(Ytrain, Ytest, grid, lo, hi, ftir_dim, window_dim, seed):
    mask = (grid >= lo) & (grid < hi)
    inv = ~mask
    if not np.any(mask):
        raise ValueError(f'Empty window {lo}-{hi}')
    # full spectrum reference
    f_tr, f_te, f_dim = spectral_pca_features(Ytrain, Ytest, ftir_dim, seed + 1)
    # complement-only vs complement+window under fixed total dimensionality
    comp_dim = max(1, ftir_dim - window_dim)
    c_tr, c_te, cdim = spectral_pca_features(Ytrain[:, inv], Ytest[:, inv], ftir_dim, seed + 3)
    cw_tr, cw_te, cwdim = spectral_pca_features(Ytrain[:, inv], Ytest[:, inv], comp_dim, seed + 5)
    w_tr, w_te, wdim = spectral_pca_features(Ytrain[:, mask], Ytest[:, mask], window_dim, seed + 7)
    aug_tr = np.c_[cw_tr, w_tr]
    aug_te = np.c_[cw_te, w_te]
    return {
        'full': (f_tr, f_te),
        'complement': (c_tr, c_te),
        'window_only': (w_tr, w_te),
        'augmented': (aug_tr, aug_te),
    }, {
        'full_dim': int(f_dim),
        'complement_dim': int(cdim),
        'window_only_dim': int(wdim),
        'augmented_dim': int(aug_tr.shape[1]),
        'complement_plus_window_dims': {'complement': int(cwdim), 'window': int(wdim)},
        'n_window_points': int(mask.sum()),
        'n_complement_points': int(inv.sum()),
    }


def co2_predict(A, B, y, alpha):
    return Ridge(alpha=alpha).fit(A, y).predict(B)


def run_co2_windows(ref16, d, a):
    y = d['y']
    Y = d['Y']
    grid = d['grid']
    n = len(y)
    models = ['full', 'complement', 'window_only', 'augmented']
    preds = {name: {m: np.full((len(a.seeds), n), np.nan, dtype=np.float32) for m in models} for name, _, _ in CO2_WINDOWS}
    fold_records = []
    for si, seed in enumerate(a.seeds):
        seen = np.zeros(n, int)
        for fold, (tr, te) in enumerate(ref16.folds(d, seed, a.outer_folds)):
            seen[te] += 1
            print(f'[18c/co2] seed {seed} fold {fold+1}/{a.outer_folds}', flush=True)
            inner_seed = seed * 211 + 19 * fold + 31
            inner_losses = {
                name: {m: np.zeros(len(a.alphas), float) for m in models}
                for name, _, _ in CO2_WINDOWS
            }
            last_dims = {}
            for j, (it, iv) in enumerate(ref16.folds(d, inner_seed, a.inner_folds, tr)):
                for name, lo, hi in CO2_WINDOWS:
                    feats, dims = co2_features(Y[it], Y[iv], grid, lo, hi, a.ftir_dim, a.window_dim, inner_seed + j * 101 + int(lo))
                    last_dims[name] = dims
                    for m in models:
                        A, B = feats[m]
                        for ai, alpha in enumerate(a.alphas):
                            q = co2_predict(A, B, y[it], alpha)
                            inner_losses[name][m][ai] += float(np.sum((y[iv] - q) ** 2))
            best = {
                name: {m: a.alphas[int(np.argmin(inner_losses[name][m]))] for m in models}
                for name, _, _ in CO2_WINDOWS
            }
            fold_dims = {}
            for name, lo, hi in CO2_WINDOWS:
                feats, dims = co2_features(Y[tr], Y[te], grid, lo, hi, a.ftir_dim, a.window_dim, seed + fold * 1009 + int(lo))
                fold_dims[name] = dims
                for m in models:
                    A, B = feats[m]
                    preds[name][m][si, te] = co2_predict(A, B, y[tr], best[name][m])
            fold_records.append({
                'seed': int(seed),
                'fold': int(fold),
                'windows': {
                    name: {
                        'alphas': {m: float(best[name][m]) for m in models},
                        'dims': fold_dims[name],
                    } for name, _, _ in CO2_WINDOWS
                },
            })
        if not np.all(seen == 1):
            raise ValueError('Incomplete OOF coverage in CO2 test')
    if any(not np.isfinite(preds[name][m]).all() for name, _, _ in CO2_WINDOWS for m in models):
        raise ValueError('Incomplete/non-finite CO2 predictions')
    return preds, fold_records


def bootstrap_delta_r2(y, old_pred, new_pred, B, rng):
    err_old = ((old_pred - y[None]) ** 2).mean(0)
    err_new = ((new_pred - y[None]) ** 2).mean(0)
    gain = err_old - err_new
    idx = rng.integers(0, len(y), size=(B, len(y)))
    vals = []
    for row in idx:
        yy = y[row]
        den = np.mean((yy - yy.mean()) ** 2)
        if den <= 1e-14:
            continue
        vals.append(float(np.mean(gain[row]) / den))
    if not vals:
        return [None, None]
    q = np.quantile(vals, [0.025, 0.975])
    return [float(q[0]), float(q[1])]


def summarize_co2(d, preds, a):
    y = d['y']
    den = np.var(y)
    rng = np.random.default_rng(1818)
    out = {}
    for name, lo, hi in CO2_WINDOWS:
        entry = {'start_cm1': float(lo), 'end_cm1': float(hi)}
        for m in ['full', 'complement', 'window_only', 'augmented']:
            mse_seed = ((preds[name][m].astype(float) - y[None]) ** 2).mean(1)
            r2_seed = 1 - mse_seed / den if den > 1e-14 else np.full(len(a.seeds), np.nan)
            entry[m] = {
                'global_R2': float(np.mean(r2_seed)),
                'seed_R2': [float(x) for x in r2_seed],
            }
        delta = entry['augmented']['global_R2'] - entry['complement']['global_R2']
        ci = bootstrap_delta_r2(y, preds[name]['complement'].astype(float), preds[name]['augmented'].astype(float), a.bootstrap, rng)
        entry['delta_R2_augmented_vs_complement'] = float(delta)
        entry['CI95_delta_R2'] = ci
        entry['positive_seeds'] = int(np.sum(np.array(entry['augmented']['seed_R2']) > np.array(entry['complement']['seed_R2'])))
        out[name] = entry
    return out


def add_interval_shading(ax, w, y, intervals, color, threshold):
    for band in intervals:
        lo, hi = band['start_cm1'], band['end_cm1']
        ax.axvspan(lo, hi, color=color, alpha=0.12, lw=0, zorder=0)
        sel = (w >= lo) & (w <= hi)
        if np.any(sel):
            ax.fill_between(w[sel], threshold, y[sel], color=color, alpha=0.18, lw=0, zorder=1)


def draw_landscape(ax, xlim, recovery_intervals, co2_summary):
    """Draw all tracks; defer text placement until layout is finalized."""
    positive = []
    for name, lo, hi in CO2_WINDOWS:
        e = co2_summary[name]
        if e['delta_R2_augmented_vs_complement'] > 0:
            positive.append({
                'start_cm1': float(lo), 'end_cm1': float(hi),
                'strong': e['CI95_delta_R2'][0] is not None and e['CI95_delta_R2'][0] > 0,
            })
    rows = [('Full FTIR', [], '#666a70')]
    rows += [(label, recovery_intervals[key], COL[key]) for key, label in (
        ('RDKit', 'RDKit'), ('Polymer', 'Pre-trained\nPolymer'),
        ('Chain', 'Chain'), ('RP', 'RDKit + Polymer'),
        ('RC', 'RDKit + Chain'), ('PC', 'Polymer + Chain'),
        ('RPC', 'All three'))]
    # The bottom two subtracks distinguish overlapping positive windows.
    # A strong window and a candidate window can therefore both be seen.
    rows += [('CO₂-sensitive', positive, COL['strong'])]
    centers = [1.7 + (7-i)*1.0 for i in range(8)] + [0.0]
    ax.set_ylim(-1.05, centers[0]+.65)
    ax.set_xlim(*xlim)
    ax.set_yticks(centers, [r[0] for r in rows], fontsize=8.0)
    ax.tick_params(axis='y', length=0, pad=6)
    ax.spines['left'].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.xaxis.set_minor_locator(MultipleLocator(250))
    ax.grid(axis='x', alpha=.18, linestyle='--')
    ax.grid(axis='y', visible=False)
    label_groups = []
    for yi, (name, bands, color) in zip(centers, rows):
        co2 = name == 'CO₂-sensitive'
        height = .34 if co2 else .28
        ax.add_patch(Rectangle((xlim[1], yi-height/2), xlim[0]-xlim[1], height,
                               facecolor='#d9dde0' if name=='Full FTIR' else '#eef0f1',
                               edgecolor='none', zorder=0))
        entries = []
        for b in sorted(bands, key=lambda v: v['start_cm1'], reverse=True):
            lo, hi = b['start_cm1'], b['end_cm1']
            strong = co2 and b['strong']
            edge = COL['strong'] if co2 else color
            face = (COL['strong'] if strong else COL['explore']) if co2 else color
            # Separate overlapping exploratory and CI-positive bands vertically.
            bar_y = yi + (.18 if strong else -.18) if co2 else yi
            h = .30 if co2 else height
            ax.add_patch(Rectangle((lo, bar_y-h/2), hi-lo, h, facecolor=face,
                                   edgecolor=edge, lw=.65 if co2 else 0,
                                   alpha=1 if co2 else .92, zorder=3))
            if co2 or hi-lo >= 100:
                entries.append(dict(lo=lo, hi=hi, color=edge, bar_y=bar_y,
                                    bar_h=h, preferred=1 if strong else -1 if co2 else None))
        if entries:
            label_groups.append((yi, co2, entries))
    ax.set_xlabel('Wavenumber (cm$^{-1}$)')
    return label_groups


def place_landscape_labels(ax, groups):
    """Pack measured text widths into above/below lanes, with leader lines.

    Compute in display coordinates after the figure layout is finalized, not
    in arbitrary wavenumber distances. Text is kept inside the plot's x span.
    """
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    from matplotlib.font_manager import FontProperties
    from matplotlib.transforms import Bbox
    font = FontProperties(family='DejaVu Sans', size=6.9)
    left, right = ax.bbox.x0 + 2, ax.bbox.x1 - 2
    gap = renderer.points_to_pixels(3.5)
    placed = []
    for yi, co2, entries in groups:
        lanes = {1: [], -1: []}
        for b in entries:
            b['text'] = f"{b['lo']:.0f}–{b['hi']:.0f}"
            b['width'] = renderer.get_text_width_height_descent(b['text'], font, False)[0] + 2
            b['px'] = ax.transData.transform(((b['lo']+b['hi'])/2, yi))[0]
        # Prefer opposite sides for neighbouring ranges; CO2 also prefers the
        # side corresponding to its separate evidence subtrack.
        for i, b in enumerate(sorted(entries, key=lambda b: b['px'])):
            preferred = b['preferred'] or (1 if i % 2 == 0 else -1)
            for side in (preferred, -preferred):
                trial = lanes[side] + [b]
                required = sum(t['width'] for t in trial) + gap*(len(trial)-1)
                if required <= right-left:
                    lanes[side].append(b)
                    break
            else:
                print('[18c/plot] Label omitted for lack of space:', b['text'], flush=True)
        for side, lane in lanes.items():
            lane.sort(key=lambda b: b['px'])
            # Forward pass prevents overlap; backward pass clamps to right edge.
            edge = left
            for b in lane:
                b['cx'] = max(b['px'], edge + b['width']/2)
                edge = b['cx'] + b['width']/2 + gap
            edge = right
            for b in reversed(lane):
                b['cx'] = min(b['cx'], edge-b['width']/2)
                edge = b['cx']-b['width']/2-gap
            label_y = yi + side*(.48 if co2 else .22)
            for b in lane:
                xx = ax.transData.inverted().transform((b['cx'], ax.bbox.y0))[0]
                text = ax.text(xx, label_y, b['text'], ha='center',
                               va='bottom' if side>0 else 'top',
                               fontproperties=font, color=b['color'], zorder=6, clip_on=False)
                placed.append(text)
                # If horizontally shifted, connect text to the original band.
                if abs(b['cx']-b['px']) > renderer.points_to_pixels(2):
                    anchor_y = b['bar_y'] + side*b['bar_h']/2
                    ax.plot([(b['lo']+b['hi'])/2, xx], [anchor_y, label_y],
                            color=b['color'], lw=.45, alpha=.75, zorder=4)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in placed]
    conflicts = [(placed[i].get_text(), placed[j].get_text())
                 for i in range(len(boxes)) for j in range(i+1,len(boxes))
                 if Bbox.intersection(boxes[i],boxes[j]) is not None]
    if conflicts:
        raise RuntimeError(f'Landscape label collision: {conflicts}')
    print(f'[18c/plot] {len(placed)} landscape annotations, 0 text overlaps.', flush=True)


def plot_results(d, back_summary, curves, intervals, co2_summary, a, png_path):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.2,
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.16,
        'axes.axisbelow': True,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 7.8,
        'savefig.facecolor': 'white',
    })
    fig, axs = plt.subplots(3, 3, figsize=(15.6, 14.0), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0.012, 0.02, 0.976, 0.90), w_pad=.08, h_pad=.10, wspace=.04, hspace=.07)
    axs = axs.ravel()
    w = np.asarray(d['grid'], float)
    order = np.argsort(w)
    w = w[order]
    xlim = (float(np.max(w)), float(np.min(w)))
    yvals = np.concatenate([curves[k][order] for k, _, _ in VIEW_SPECS])
    ylo = np.floor((np.nanmin(yvals) - 0.05) * 10) / 10
    yhi = np.ceil((np.nanmax(yvals) + 0.05) * 10) / 10

    panel_views = ['RDKit', 'Polymer', 'Chain', 'RP', 'RC', 'PC', 'RPC']
    titles = {
        'RDKit': 'a | RDKit → FTIR',
        'Polymer': 'b | Pre-trained Polymer → FTIR',
        'Chain': 'c | Chain descriptor → FTIR',
        'RP': 'd | RDKit + Polymer → FTIR',
        'RC': 'e | RDKit + Chain → FTIR',
        'PC': 'f | Polymer + Chain → FTIR',
        'RPC': 'g | All three → FTIR',
    }
    for ax, key in zip(axs[:7], panel_views):
        y = curves[key][order]
        add_interval_shading(ax, w, y, intervals[key], COL[key], a.threshold)
        ax.plot(w, y, color=COL[key], lw=1.25)
        ax.axhline(0, color='#777777', lw=0.85)
        ax.axhline(a.threshold, color='#555555', lw=0.8, ls=':')
        ax.set_xlim(*xlim)
        ax.set_ylim(ylo, yhi)
        ax.set_title(titles[key], loc='left', fontweight='medium')
        ax.set_xlabel('Wavenumber (cm$^{-1}$)')
        ax.set_ylabel('OOF spectral R$^2$')
        ax.xaxis.set_major_locator(MultipleLocator(500))
        ax.xaxis.set_minor_locator(MultipleLocator(250))
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.text(0.02, 0.97, f"Global R² = {back_summary[key]['global_R2']:.3f}",
                transform=ax.transAxes, va='top', ha='left', fontsize=8.7,
                color=COL[key], bbox=dict(facecolor='white', edgecolor='none', alpha=0.90, pad=1.4))

    # Panel h: freshly tested CO2 windows, sorted by ΔR2
    ax = axs[7]
    windows_sorted = sorted(co2_summary.items(), key=lambda kv: kv[1]['delta_R2_augmented_vs_complement'], reverse=True)
    labels = [k for k, _ in windows_sorted]
    vals = [v['delta_R2_augmented_vs_complement'] for _, v in windows_sorted]
    colors = [COL['strong'] if (v['CI95_delta_R2'][0] is not None and v['CI95_delta_R2'][0] > 0) else (COL['explore'] if v['delta_R2_augmented_vs_complement'] > 0 else COL['negative']) for _, v in windows_sorted]
    ax.bar(range(len(labels)), vals, color=colors)
    ax.axhline(0, color='gray', lw=.8)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
    ax.set_ylabel('ΔR² : augmented − complement')
    ax.set_title('h | Fresh CO₂-sensitive FTIR window test', loc='left', fontweight='medium')
    for i, (_, v) in enumerate(windows_sorted):
        ci = v['CI95_delta_R2']
        if ci[0] is not None:
            ax.vlines(i, ci[0], ci[1], color='#555555', lw=1.0)
    ax.text(0.02, 0.97, f'FTIR dim: {a.ftir_dim-a.window_dim} (complement) + {a.window_dim} (window)', transform=ax.transAxes,
            va='top', ha='left', fontsize=7.8, bbox=dict(facecolor='white', edgecolor='none', alpha=.92, pad=1.2))

    # Panel i: total landscape
    ax = axs[8]
    label_groups = draw_landscape(ax, xlim, intervals, co2_summary)
    ax.set_title('i | Total FTIR information landscape', loc='left', fontweight='medium')

    fig.suptitle('4_latent_18c | Integrated FTIR backmapping + CO₂-sensitive windows', fontsize=15, fontweight='bold', y=.982)
    fig.text(0.5, 0.951,
             f'{d["coverage"]["n_items"]} polymer Items · {d["coverage"]["n_spectra"]} spectra · {len(w)} measured wavenumbers · fresh grouped repeated nested validation',
             ha='center', fontsize=10.2)
    # Freeze the final layout before placing text in display-coordinate lanes.
    fig.canvas.draw()
    fig.set_layout_engine(None)
    place_landscape_labels(ax, label_groups)
    fig.savefig(png_path, dpi=a.dpi)
    plt.close(fig)


def clean(x):
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.integer, np.floating)):
        return clean(x.item())
    if isinstance(x, float):
        return round(x, 8) if np.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    return x


def replot_existing(a):
    from types import SimpleNamespace
    source = a.replot_json.resolve()
    j = read_json(source)
    if j.get('experiment') != NAME or j.get('revision') != '18c-fresh-retest-v1':
        raise ValueError('Expected a fresh 18c numerical-results JSON, not the earlier visualization-only JSON.')
    if j.get('target') != a.target:
        raise ValueError('Target mismatch with existing JSON.')
    params = SimpleNamespace(**j['parameters'])
    params.dpi = a.dpi
    grid = np.asarray(j['wavenumber_cm-1'], float)
    curves = {k: np.asarray(j['backmapping_wavenumber_R2'][k], float) for k, _, _ in VIEW_SPECS}
    if any(v.shape != grid.shape for v in curves.values()):
        raise ValueError('Saved curve/grid mismatch.')
    out = Path(a.out_dir).resolve() if a.out_dir else source.parent
    out.mkdir(parents=True, exist_ok=True)
    png = out / f'{NAME}.png'
    plot_results({'grid': grid, 'coverage': j['coverage']}, j['backmapping_global_summary'],
                 curves, j['backmapping_intervals'], j['co2_window_test'], params, png)
    if png.stat().st_size + source.stat().st_size >= LIMIT_BYTES:
        raise RuntimeError('Combined JSON + PNG exceeds 10 MB')
    print(f'[18c] Replotted {png}; original JSON unchanged: {source}', flush=True)


def main():
    a = parse_args()
    if a.replot_json is not None:
        if a.self_test:
            raise ValueError('--replot-json and --self-test are mutually exclusive')
        replot_existing(a)
        return
    root = Path(__file__).resolve().parent
    ref16, d, source17 = load_data(a, root)
    print(f'[18c] n_items={len(d["ids"])} n_spectra={len(d["X"])} | coverage={d["coverage"]}', flush=True)
    with threadpool_limits(limits=a.threads):
        back_preds, back_folds, block_dim_records, view_dim_records = run_backmapping(ref16, d, a)
        back_summary, curves, intervals, per_item = summarize_backmapping(d, back_preds, a)
        co2_preds, co2_folds = run_co2_windows(ref16, d, a)
        co2_summary = summarize_co2(d, co2_preds, a)

    out = Path(a.out_dir) if a.out_dir else root / '4_latent_18c_outputs'
    out.mkdir(parents=True, exist_ok=True)
    png = out / f'{NAME}.png'
    jout = out / f'{NAME}.json'
    plot_results(d, back_summary, curves, intervals, co2_summary, a, png)

    report = {
        'experiment': NAME,
        'revision': '18c-fresh-retest-v1',
        'plot_revision': '18c-landscape-layout-v3',
        'target': a.target,
        'parameters': vars(a),
        'source': d['source'],
        'reference_17e': source17,
        'coverage': d['coverage'],
        'wavenumber_cm-1': d['grid'].tolist(),
        'latent_block_pca': {
            'RDKit': {
                'requested_dim': int(a.rdkit_dim),
                'unique_used_dims': sorted({int(x['used_pca_dim']) for x in block_dim_records['RDKit']}),
                'input_dim': int(d['C'].shape[1]),
            },
            'Polymer': {
                'requested_dim': int(a.polymer_dim),
                'unique_used_dims': sorted({int(x['used_pca_dim']) for x in block_dim_records['Polymer']}),
                'input_dim': int(d['S'].shape[1]),
            },
            'Chain': {
                'requested_dim': int(a.chain_dim),
                'unique_used_dims': sorted({int(x['used_pca_dim']) for x in block_dim_records['Chain']}),
                'input_dim': int(d['G'].shape[1] + d['T'].shape[1]),
            },
            'target_FTIR': {'requested_dim': int(a.ftir_dim)},
        },
        'backmapping_global_summary': back_summary,
        'backmapping_wavenumber_R2': {k: curves[k].tolist() for k in curves},
        'backmapping_intervals': intervals,
        'backmapping_view_processed_dims': {
            key: {
                'unique_processed_dims': sorted({int(x['processed_dim']) for x in view_dim_records[key]}),
                'members': next(v[1] for v in VIEW_SPECS if v[0] == key),
            } for key, _, _ in VIEW_SPECS
        },
        'co2_window_test': co2_summary,
        'fold_records_backmapping': back_folds,
        'fold_records_co2': co2_folds,
        'caveats': [
            'All 129 polymers are retained by fold-local median fill plus missingness masks; coverage numbers still show how many originally had each block available.',
            'Backmapping uses polymer-mean FTIR spectra as the prediction target and reports pointwise OOF spectral R²; this is recoverability, not causal vibrational attribution.',
            'Each latent block is compressed separately before fusion. Reported processed dimensions are the actual fold-local dimensions after preprocessing and PCA.',
            'The CO2 test is a fresh window re-test inside this script. Positive ΔR² means the tested window helps relative to the complement-only control under the same total FTIR dimension budget.',
            'CO2 window CIs are descriptive paired bootstrap over Items using seed-averaged OOF errors; they do not include retraining uncertainty and are not multiple-testing adjusted.',
            'One script now produces both the recovery map and the CO2 window map, so the final landscape panel is self-contained for stage 18c.',
        ],
    }
    raw = json.dumps(clean(report), ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    if len(raw) + png.stat().st_size >= LIMIT_BYTES:
        raise RuntimeError('Combined JSON + PNG exceeds 10 MB')
    jout.write_bytes(raw)
    print(json.dumps(clean(back_summary), ensure_ascii=False, indent=2))
    print(json.dumps(clean(co2_summary), ensure_ascii=False, indent=2))
    print(f'[18c] Saved {png} and {jout}', flush=True)


if __name__ == '__main__':
    main()
