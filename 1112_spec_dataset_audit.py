#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1112_spec: FTIR dataset audit + leakage-safe features/CatBoost + multitask Transformer.

Install: pip install numpy pandas scipy scikit-learn matplotlib catboost torch
Run: python 1112_spec_dataset_audit.py
Options: python 1112_spec_dataset_audit.py --help

Exactly two output artifacts in a run folder: one JSON, one PNG (600 dpi).
All transforms fitted on training polymers only; all results evaluated out-of-fold
at unique-polymer level. This program never uses SMILES transformer checkpoints.
"""
import argparse
import json
import math
import random
import re
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

PROPERTY_COLUMNS = ['He (Barrer)', 'H2', 'CO2', 'N2', 'O2', 'CH4', 'Tg (K)', 'Tm (K)']
GASES = {'He (Barrer)', 'H2', 'CO2', 'N2', 'O2', 'CH4'}
FEATURE_METHODS = ['PCA', 'DCT', 'CNN_AE']
SEED = 42


def compact(v):
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v) if np.isfinite(v) else None
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, Path): return str(v)
    if isinstance(v, dict): return {str(k): compact(z) for k, z in v.items()}
    if isinstance(v, (list, tuple)): return [compact(z) for z in v]
    if isinstance(v, float) and not math.isfinite(v): return None
    return v


def seeds(n):
    random.seed(n); np.random.seed(n)
    import torch
    torch.manual_seed(n)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(n)


def parse_args():
    root = Path(r'D:\TJU\Automatic experiment\meso_encoder\polybench2026')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--root', type=Path, default=root)
    p.add_argument('--dataset', type=Path, default=None)
    p.add_argument('--graphs', type=Path, default=None)
    p.add_argument('--spectra-dir', type=Path, default=None)
    p.add_argument('--output-dir', type=Path, default=None)
    p.add_argument('--grid-size', type=int, default=512)
    p.add_argument('--wavenumber-min', type=float, default=650., help='Shared lower wavenumber; outside a file range uses nearest observed edge (reported)')
    p.add_argument('--wavenumber-max', type=float, default=3900., help='Shared upper wavenumber; outside a file range uses nearest observed edge (reported)')
    p.add_argument('--audit-only', action='store_true', help='Read ALL mapped spectra and print detailed coverage/mapping QA; no training or files written')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--latent-dim', type=int, default=24)
    p.add_argument('--epochs-ae', type=int, default=60)
    p.add_argument('--epochs-transformer', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--catboost-iters', type=int, default=350)
    p.add_argument('--device', default='auto', choices=['auto','cpu','cuda'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fast', action='store_true', help='Quick pipeline test: fewer epochs/iterations; NOT report-grade')
    a = p.parse_args()
    a.dataset = a.dataset or a.root/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv'
    a.graphs = a.graphs or a.root/'2_spec_stage1_reproduction/data/bath1709/graphs.csv'
    a.spectra_dir = a.spectra_dir or a.root/'2_spec_stage1_reproduction/sources/ftir_prior/data'
    a.output_dir = a.output_dir or a.root/'1112_spec_dataset_branch_outputs'
    if a.fast:
        a.epochs_ae=5; a.epochs_transformer=8; a.catboost_iters=50
    if a.grid_size < 64 or a.latent_dim < 2 or a.folds < 2: raise ValueError('Invalid grid, latent or folds.')
    if not (a.wavenumber_min > 0 and a.wavenumber_max > a.wavenumber_min): raise ValueError('Invalid wavenumber grid limits.')
    return a


def load_raw(a):
    for f in [a.dataset, a.graphs]:
        if not f.is_file(): raise FileNotFoundError(f'Missing input file: {f}')
    if not a.spectra_dir.is_dir(): raise FileNotFoundError(f'Missing spectra directory: {a.spectra_dir}')
    ds = pd.read_csv(a.dataset, encoding='utf-8-sig')
    if any(c not in ds for c in ['Item', 'Polymer']+PROPERTY_COLUMNS):
        raise ValueError(f'Dataset columns incomplete: {ds.columns.tolist()}')
    ds['Item'] = pd.to_numeric(ds['Item'],errors='raise').astype(int)
    if ds['Item'].duplicated().any(): raise ValueError('Dataset Item is not unique: cannot safely map spectra.')
    for c in PROPERTY_COLUMNS: ds[c] = pd.to_numeric(ds[c], errors='coerce')
    # graphs.csv really has no header. First record `1,1` must be kept.
    g = pd.read_csv(a.graphs, header=None, names=['spectrum_id','Item'])
    for col in ['spectrum_id','Item']:
        g[col] = pd.to_numeric(g[col], errors='raise').astype(int)
    if g.spectrum_id.duplicated().any(): raise ValueError('Duplicate spectrum ID in graphs.csv')
    merged = g.merge(ds, on='Item', how='left', indicator=True, validate='many_to_one')
    audit = {
        'dataset_rows': len(ds), 'dataset_unique_items': int(ds.Item.nunique()),
        'dataset_unique_polymer_names': int(ds.Polymer.nunique()),
        'graph_mapping_rows': len(g), 'graph_unique_spectra': int(g.spectrum_id.nunique()),
        'graph_unique_item_ids': int(g.Item.nunique()),
        'graph_unmatched_rows': int((merged._merge=='left_only').sum()),
        'graph_unmatched_item_ids': sorted(map(int, merged.loc[merged._merge=='left_only','Item'].unique())),
        'properties_dataset': {}, 'properties_spectral_join': {},
    }
    for c in PROPERTY_COLUMNS:
        v=ds[c].to_numpy(dtype=float)
        audit['properties_dataset'][c]={'nonmissing':int(np.isfinite(v).sum()),'min':float(np.nanmin(v)) if np.isfinite(v).any() else None,'median':float(np.nanmedian(v)) if np.isfinite(v).any() else None,'max':float(np.nanmax(v)) if np.isfinite(v).any() else None,'nonpositive':int((v<=0).sum())}
    valid = merged[merged._merge=='both'].copy()
    if valid.empty: raise ValueError('No valid graph->Dataset rows. Check mapping convention.')
    wave=[]; spectra=[]; ids=[]; bad=[]; absent=[]; coverage=[]
    target_grid=np.linspace(a.wavenumber_min, a.wavenumber_max, a.grid_size, dtype=np.float64)
    for r in valid.itertuples(index=False):
        sid=int(r.spectrum_id)
        file=a.spectra_dir/f'{sid}.csv'
        if not file.is_file(): absent.append(sid); continue
        try:
            arr=np.genfromtxt(file, delimiter=',',dtype=float)
            if arr.ndim!=2 or arr.shape[1]<2: raise ValueError('not 2-column')
            xy=arr[:,:2]
            xy=xy[np.isfinite(xy).all(axis=1)]
            xy=xy[np.argsort(xy[:,0])]
            x,idx=np.unique(xy[:,0],return_index=True)
            raw_z=xy[idx,1]
            if len(x)<20: raise ValueError(f'too few distinct wavenumbers: {len(x)}')
            if not (x[0] < target_grid[-1] and x[-1] > target_grid[0]):
                raise ValueError(f'no spectral overlap [{x[0]}, {x[-1]}]')
            # IMPORTANT: Do not require full boundary coverage. Prior version rejected
            # 783/854 valid FTIR files because x_min > 450 or x_max < 4000.
            # np.interp clamps outside observed limits to the nearest *observed* value;
            # this introduces no linear extrapolation. Audit edge-fill fraction.
            edge_mask=(target_grid < x[0]) | (target_grid > x[-1])
            z=np.interp(target_grid,x,raw_z)
            coverage.append({'spectrum_id':sid,'raw_min':float(x[0]),'raw_max':float(x[-1]),
                             'edge_fill_fraction':float(edge_mask.mean()),
                             'native_points':int(len(x))})
            # per-spectrum robust baseline and amplitude normalization
            z=z-np.percentile(z,5)
            scale=np.percentile(z,95)-np.percentile(z,5)
            if not np.isfinite(scale) or scale < 1e-12: raise ValueError('flat spectrum')
            z=np.clip(z/scale,-3,5)
            wave.append(z.astype(np.float32)); ids.append(sid)
        except Exception as exc:
            bad.append({'spectrum_id':sid,'reason':str(exc)[:150]})
    if len(ids)<20: raise ValueError(f'Only {len(ids)} spectra successfully loaded. Verify data directory and grid range.')
    info=valid.set_index('spectrum_id').loc[ids].reset_index()
    X=np.stack(wave)
    # Use Item as polymer identity; polymer names used only as display metadata.
    groups=info['Item'].to_numpy(dtype=int)
    for c in PROPERTY_COLUMNS:
        v=info[c].to_numpy(dtype=float)
        audit['properties_spectral_join'][c]={'rows_with_label':int(np.isfinite(v).sum()),'unique_polymers_with_label':int(info.loc[np.isfinite(v),'Item'].nunique())}
    audit.update({'files_loaded':len(ids),'unique_polymers_with_spectra':int(np.unique(groups).size),
                  'missing_files_count':len(absent),'missing_file_ids_preview':absent[:30],
                  'bad_files_count':len(bad),'bad_files_preview':bad[:30],
                  'spectra_per_polymer_distribution':pd.Series(groups).value_counts().describe().to_dict(),
                  'wavenumber_grid_cm_minus_1':[float(target_grid[0]),float(target_grid[-1])],
                  'grid_size':len(target_grid), 'normalization':'per-spectrum p5 baseline / (p95-p5), clip[-3,5]',
                  'interpolation_policy':'Linear within observed support; nearest-edge constant fill outside; no linear extrapolation',
                  'edge_fill_fraction_summary':pd.Series([z['edge_fill_fraction'] for z in coverage]).describe().to_dict(),
                  'edge_fill_over_5pct':sum(z['edge_fill_fraction']>0.05 for z in coverage),
                  'edge_fill_over_20pct':sum(z['edge_fill_fraction']>0.20 for z in coverage),
                  'edge_fill_top10':sorted(coverage,key=lambda z:z['edge_fill_fraction'],reverse=True)[:10],
                  'raw_wavenumber_min_summary':pd.Series([z['raw_min'] for z in coverage]).describe().to_dict(),
                  'raw_wavenumber_max_summary':pd.Series([z['raw_max'] for z in coverage]).describe().to_dict(),
                  'mapped_valid_rows_before_file_loading':len(valid)})
    return ds,info,X,groups,target_grid,audit


def props_target(info, column):
    y=info[column].to_numpy(float)
    if column in GASES:
        y=np.where(y>0,np.log10(y),np.nan)
    return y


def corr(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    mask=np.isfinite(x)&np.isfinite(y)
    if mask.sum()<4 or np.std(x[mask])<1e-10 or np.std(y[mask])<1e-10: return {'pearson':None,'spearman':None,'n':int(mask.sum())}
    return {'pearson':float(pearsonr(x[mask],y[mask]).statistic),'spearman':float(spearmanr(x[mask],y[mask]).statistic),'n':int(mask.sum())}


def representation_similarity(F, groups):
    """Strict check: within-pair > EVERY between-polymer pair, plus realistic NN/median check."""
    s=cosine_similarity(F)
    np.fill_diagonal(s,-np.inf)
    same=(groups[:,None]==groups[None,:]); np.fill_diagonal(same,False)
    across=~(groups[:,None]==groups[None,:])
    valid_rows=same.any(axis=1)&across.any(axis=1)
    strict=[]; top1=[]; margins=[]; within_means=[]; between_max=[]
    for i in np.flatnonzero(valid_rows):
        wi=s[i,same[i]]; be=s[i,across[i]]
        # strict means even the LEAST similar same-polymer spectrum beats ANY other-polymer spectrum
        strict.append(bool(np.min(wi)>np.max(be)))
        top1.append(bool(groups[np.argmax(s[i])]==groups[i]))
        margins.append(float(np.max(wi)-np.max(be)))
        within_means.append(float(np.mean(wi))); between_max.append(float(np.max(be)))
    return {'eligible_spectra':int(valid_rows.sum()),'eligible_polymers':int(np.unique(groups[valid_rows]).size),
            'strict_all_within_above_all_between_fraction':float(np.mean(strict)) if strict else None,
            'same_polymer_top1_nearest_fraction':float(np.mean(top1)) if top1 else None,
            'nearest_same_minus_nearest_other_median':float(np.median(margins)) if margins else None,
            'mean_same_similarity':float(np.mean(within_means)) if strict else None,
            'mean_max_other_similarity':float(np.mean(between_max)) if strict else None}


def polymer_eval(y, pred, groups):
    d=pd.DataFrame({'group':groups,'y':y,'pred':pred}).replace([np.inf,-np.inf],np.nan).dropna()
    if d.empty:return None
    agg=d.groupby('group').agg(y=('y','first'),pred=('pred','mean'),n_spectra=('pred','size'))
    if len(agg)<3:return None
    yt=agg.y.to_numpy(); yp=agg.pred.to_numpy()
    return {'r2':float(r2_score(yt,yp)),'mae':float(mean_absolute_error(yt,yp)),
            'rmse':float(np.sqrt(mean_squared_error(yt,yp))), 'n_polymers':int(len(agg)),
            'n_spectra':int(len(d)), 'predictions':{str(k):{'true':float(v.y),'pred':float(v.pred),'n_spectra':int(v.n_spectra)} for k,v in agg.iterrows()}}


def map_representation(trX, teX, method, dim, seed, ae_epochs, batch, device):
    dim=min(dim,len(trX)-1,trX.shape[1]);
    if dim<2:raise ValueError('Training fold too small for latent dimension.')
    if method=='PCA':
        sc=StandardScaler(); ztr=sc.fit_transform(trX); zte=sc.transform(teX)
        model=PCA(n_components=dim,random_state=seed)
        return model.fit_transform(ztr).astype('float32'),model.transform(zte).astype('float32')
    if method=='DCT':
        # fixed unsupervised orthonormal frequency basis, no fitting, suitable out-of-sample
        return dct(trX,type=2,norm='ortho',axis=1)[:,:dim].astype('float32'),dct(teX,type=2,norm='ortho',axis=1)[:,:dim].astype('float32')
    if method=='CNN_AE':
        import torch
        from torch import nn
        class AE(nn.Module):
            def __init__(self,nout):
                super().__init__()
                self.enc=nn.Sequential(nn.Conv1d(1,16,9,padding=4),nn.GELU(),nn.AvgPool1d(2),
                    nn.Conv1d(16,32,7,padding=3),nn.GELU(),nn.AdaptiveAvgPool1d(16),nn.Flatten(),nn.Linear(32*16,nout))
                self.dec=nn.Sequential(nn.Linear(nout,128),nn.GELU(),nn.Linear(128,trX.shape[1]))
            def forward(self,x):
                z=self.enc(x.unsqueeze(1));return z,self.dec(z)
        model=AE(dim).to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
        t=torch.tensor(trX,dtype=torch.float32)
        loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(t),batch_size=batch,shuffle=True)
        model.train()
        for _ in range(ae_epochs):
            for (xb,) in loader:
                xb=xb.to(device); z,xhat=model(xb)
                loss=((xhat-xb)**2).mean()
                opt.zero_grad();loss.backward();opt.step()
        def encode(x):
            model.eval(); out=[]
            with torch.no_grad():
                for j in range(0,len(x),batch):
                    out.append(model.enc(torch.tensor(x[j:j+batch],dtype=torch.float32,device=device).unsqueeze(1)).cpu().numpy())
            return np.concatenate(out)
        return encode(trX),encode(teX)
    raise ValueError(method)


def train_catboost(Xtr,ytr,groups_tr,Xte,seed,iters):
    from catboost import CatBoostRegressor
    weights=1./pd.Series(groups_tr).map(pd.Series(groups_tr).value_counts()).to_numpy(float)
    model=CatBoostRegressor(iterations=iters,depth=5,learning_rate=0.04,l2_leaf_reg=5,
                            random_seed=seed,loss_function='RMSE',verbose=False,thread_count=4,
                            allow_writing_files=False)
    model.fit(Xtr,ytr,sample_weight=weights)
    return model.predict(Xte)


def train_multitask_transformer(Xtr,Ytr,Gtr,Xte,a,device,seed):
    """FTIR-only Transformer from scratch, multi-task masked supervision.
    Internal early-stop split is at polymer group level, from outer-training only.
    """
    import torch
    from torch import nn
    seeds(seed)
    n_targets=Ytr.shape[1]
    mean=np.nanmean(Ytr,axis=0); std=np.nanstd(Ytr,axis=0)
    mean=np.where(np.isfinite(mean),mean,0.)
    std=np.where(np.isfinite(std)&(std>1e-6),std,1.)
    Ys=(Ytr-mean)/std; mask=np.isfinite(Ys)
    Ys=np.nan_to_num(Ys,nan=0.,posinf=0.,neginf=0.)
    # Crucial: no target imputation contributes to the loss.
    class SpecTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch=nn.Conv1d(1,64,kernel_size=16,stride=16)
            self.pos=nn.Parameter(torch.zeros(1,a.grid_size//16,64))
            layer=nn.TransformerEncoderLayer(d_model=64,nhead=4,dim_feedforward=128,
                              dropout=0.1,batch_first=True,norm_first=False)
            self.encoder=nn.TransformerEncoder(layer,num_layers=2,enable_nested_tensor=False)
            self.head=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,64),nn.GELU(),nn.Linear(64,n_targets))
        def forward(self,x):
            h=self.patch(x.unsqueeze(1)).transpose(1,2)
            h=self.encoder(h+self.pos[:,:h.size(1)])
            return self.head(h.mean(dim=1))
    if a.grid_size%16: raise ValueError('grid-size must be divisible by 16 for Transformer patches')
    model=SpecTransformer().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=7e-4,weight_decay=1e-3)
    wg=1./pd.Series(Gtr).map(pd.Series(Gtr).value_counts()).to_numpy(float)
    # internal validation for early stopping, no polymer leakage
    if len(np.unique(Gtr))>=8:
        itrain,ival=next(GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=seed).split(Xtr,groups=Gtr))
    else:
        itrain=np.arange(len(Xtr)); ival=np.arange(len(Xtr))
    class IndexedDataset(torch.utils.data.Dataset):
        def __init__(self,ii): self.ii=ii
        def __len__(self): return len(self.ii)
        def __getitem__(self,j):
            k=self.ii[j];return (torch.tensor(Xtr[k],dtype=torch.float32),
              torch.tensor(Ys[k],dtype=torch.float32),torch.tensor(mask[k],dtype=torch.float32),torch.tensor(wg[k],dtype=torch.float32))
    loader=torch.utils.data.DataLoader(IndexedDataset(itrain),batch_size=a.batch_size,shuffle=True)
    val_loader=torch.utils.data.DataLoader(IndexedDataset(ival),batch_size=a.batch_size)
    def batch_loss(out,y,m,w):
        # Aggregate each task equally, so measured tasks of different availability do not dominate.
        raw=(out-y).square()*m*w[:,None]
        bytask=raw.sum(0)/(m*w[:,None]).sum(0).clamp_min(1e-8)
        active=((m*w[:,None]).sum(0)>0)
        return bytask[active].mean() if active.any() else raw.sum()*0
    best=np.inf; patience=0; best_state=None
    for ep in range(a.epochs_transformer):
        model.train()
        for xb,yb,mb,wb in loader:
            xb,yb,mb,wb=[z.to(device) for z in [xb,yb,mb,wb]]
            loss=batch_loss(model(xb),yb,mb,wb)
            opt.zero_grad(); loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        model.eval(); losses=[]
        with torch.no_grad():
            for xb,yb,mb,wb in val_loader:
                xb,yb,mb,wb=[z.to(device) for z in [xb,yb,mb,wb]]
                losses.append(float(batch_loss(model(xb),yb,mb,wb).cpu()))
        v=float(np.mean(losses))
        if v<best-1e-5:
            best=v;patience=0;best_state={k:p.detach().cpu().clone() for k,p in model.state_dict().items()}
        else:patience+=1
        if patience>=15:break
    model.load_state_dict(best_state)
    model.eval(); outs=[]
    with torch.no_grad():
        for k in range(0,len(Xte),a.batch_size):
            t=torch.tensor(Xte[k:k+a.batch_size],dtype=torch.float32,device=device)
            outs.append(model(t).cpu().numpy())
    return np.concatenate(outs,axis=0)*std+mean,{'best_epoch_1based':ep+1-patience,'trained_epochs':ep+1,'best_internal_loss':best}


def run_analysis(ds,info,X,groups,grid,a,audit):
    import torch
    device='cuda' if (a.device=='auto' and torch.cuda.is_available()) else ('cpu' if a.device=='auto' else a.device)
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    res={'config':vars(a).copy(),'data_audit':audit,'device':device,
         'similarity':{},'catboost':{},'transformer':{},'feature_correlations':{},'warnings':[],
         'evaluation_protocol':{'outer_split':'GroupKFold by Dataset Item',
          'metrics_unit':'unique polymer; mean prediction over spectra per polymer',
          'gas_targets':'log10(Barrer), all gas MAE/RMSE reported in log10 units',
          'thermal_targets':'Kelvin',
          'representation_fit':'training polymers only per outer fold',
          'CNN_AE':'training-polymer unlabeled FTIR only',
          'transformer':'FTIR-only from scratch; jointly predicts all eight targets with masked loss',
          'feature_correlations':'pooled out-of-fold representations versus target, exploratory; latent axes sign/basis may vary by fold'}}
    if a.fast:res['warnings'].append('FAST MODE: results for smoke testing only, not publication quality.')
    Y=np.stack([props_target(info,c) for c in PROPERTY_COLUMNS],axis=1)
    good_samples=np.isfinite(Y).any(axis=1)
    if not good_samples.all():
        res['warnings'].append(f'{int((~good_samples).sum())} spectrum rows have no valid property labels; excluded from supervised CV')
    X=X[good_samples];Y=Y[good_samples];groups=groups[good_samples];info=info.iloc[np.flatnonzero(good_samples)].reset_index(drop=True)
    ng=len(np.unique(groups)); k=min(a.folds,ng)
    if k<2:raise ValueError('Need >=2 polymers with spectra')
    # sample-level similarity via multiple representations, fitted on entire unlabeled set
    # Descriptive only, no test labels or downstream performance calculations.
    trX=X
    for method in ['RAW','PCA','DCT','CNN_AE']:
        if method=='RAW':F=X
        else:F,_=map_representation(trX,trX,method,a.latent_dim,a.seed,a.epochs_ae,a.batch_size,device)
        res['similarity'][method]=representation_similarity(F,groups)
        print('[similarity]',method,res['similarity'][method]['same_polymer_top1_nearest_fraction'],flush=True)
    splits=list(GroupKFold(n_splits=k).split(X,groups=groups))
    # OOF predictions: every spectrum is held out once. Methods can have different valid target subsets.
    all_pred={m:np.full_like(Y,np.nan) for m in FEATURE_METHODS+['RAW','TRANSFORMER']}
    pooled_feat={m:np.full((len(X),a.latent_dim),np.nan,dtype=float) for m in FEATURE_METHODS}
    fold_reports=[]
    for fold,(ti,vi) in enumerate(splits,1):
        print(f'[fold {fold}/{k}] train {len(ti)} spectra/{len(np.unique(groups[ti]))} polymers, test {len(vi)} spectra/{len(np.unique(groups[vi]))} polymers',flush=True)
        report={'fold':fold,'n_train_polymers':int(np.unique(groups[ti]).size),'n_test_polymers':int(np.unique(groups[vi]).size),'targets':{}}
        for method in FEATURE_METHODS+['RAW']:
            if method=='RAW':Ztr,Zte=X[ti],X[vi]
            else:
                Ztr,Zte=map_representation(X[ti],X[vi],method,a.latent_dim,a.seed+fold,
                                            a.epochs_ae,a.batch_size,device)
                if Zte.shape[1]==a.latent_dim: pooled_feat[method][vi]=Zte
            for j,col in enumerate(PROPERTY_COLUMNS):
                train_valid=np.isfinite(Y[ti,j]); test_valid=np.isfinite(Y[vi,j])
                if train_valid.sum()<10 or np.unique(groups[ti][train_valid]).size<5 or not test_valid.any():continue
                try:
                    all_pred[method][vi[test_valid],j]=train_catboost(Ztr[train_valid],Y[ti[train_valid],j],
                              groups[ti[train_valid]],Zte[test_valid],a.seed+fold,a.catboost_iters)
                except Exception as e:
                    res['warnings'].append(f'fold={fold},method={method},target={col}: {e}')
        try:
            pp,metadata=train_multitask_transformer(X[ti],Y[ti],groups[ti],X[vi],a,device,a.seed+fold)
            all_pred['TRANSFORMER'][vi]=pp
            report['transformer_training']=metadata
        except Exception as e:
            raise RuntimeError(f'Transformer training failed in fold {fold}: {e}') from e
        fold_reports.append(report)
    res['folds']=fold_reports
    for method,pred in all_pred.items():
        dest=res['transformer'] if method=='TRANSFORMER' else res['catboost'].setdefault(method,{})
        for j,col in enumerate(PROPERTY_COLUMNS):
            obj=polymer_eval(Y[:,j],pred[:,j],groups)
            dest[col]=obj
    # Correlation is for unsupervised latent dimensions, not cherry-picked predictors.
    # Fold-specific embedding axis rotations make pooled correlations only exploratory.
    for method in FEATURE_METHODS:
        res['feature_correlations'][method]={}
        f=pooled_feat[method]
        for j,col in enumerate(PROPERTY_COLUMNS):
            correlations=[corr(f[:,q],Y[:,j]) for q in range(f.shape[1])]
            prs=[abs(c['pearson']) if c['pearson'] is not None else -1 for c in correlations]
            sps=[abs(c['spearman']) if c['spearman'] is not None else -1 for c in correlations]
            ip=int(np.argmax(prs));isp=int(np.argmax(sps))
            res['feature_correlations'][method][col]={
                'best_abs_pearson':{'dimension':ip,'result':correlations[ip]},
                'best_abs_spearman':{'dimension':isp,'result':correlations[isp]},
                'note':'Exploratory OOF axis-wise association; cannot compare latent axes across fold-specific fits; max-over-dim selection inflates correlation.'}
    # More defensible correlation: global unsupervised feature embedding for descriptive associations only.
    res['descriptive_global_feature_correlations']={}
    for method in FEATURE_METHODS:
        F,_=map_representation(X,X,method,a.latent_dim,a.seed,a.epochs_ae,a.batch_size,device)
        res['descriptive_global_feature_correlations'][method]={}
        for j,col in enumerate(PROPERTY_COLUMNS):
            records=[corr(F[:,q],Y[:,j]) for q in range(F.shape[1])]
            rank=sorted(range(len(records)),key=lambda z:abs(records[z]['spearman'] or 0),reverse=True)
            res['descriptive_global_feature_correlations'][method][col]={
               'top_5_spearman_dims':[{'dim':int(q),'pearson':records[q]['pearson'],'spearman':records[q]['spearman']} for q in rank[:5]],
               'warning':'Entire-dataset unsupervised embeddings: descriptive only; NOT used for held-out prediction.'}
    res['n_cv_polymers']=ng
    return res,info,X,groups,Y


def draw_figure(res,ds,info,X,groups,Y,a,path):
    from matplotlib.colors import Normalize
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,
                         'axes.titlesize':13,'axes.labelsize':12,
                         'xtick.labelsize':10.5,'ytick.labelsize':10.5,
                         'axes.linewidth':1.55,'xtick.major.width':1.3,
                         'ytick.major.width':1.3,'xtick.major.size':5,
                         'ytick.major.size':5,'legend.fontsize':10,
                         'figure.facecolor':'white','savefig.facecolor':'white'})
    fig,axes=plt.subplots(4,4,figsize=(26,23),constrained_layout=True)
    ax=axes.flatten()
    df=info.copy(); counts=df.groupby('Item').size()
    ax[0].bar(['Dataset\npolymers','FTIR-linked\npolymers','FTIR spectra'],
              [res['data_audit']['dataset_unique_items'],len(counts),len(df)],color=['#365C83','#238B7D','#CE8845'])
    ax[0].set_title('A | Coverage');ax[0].set_ylabel('Count')
    ax[1].hist(counts,bins=min(30,max(5,len(counts)//5)),color='#4376A4');ax[1].set_title('B | FTIR replicates per polymer');ax[1].set_xlabel('spectra / polymer')
    # One plot each for all eight properties; gases log10, Tg/Tm Kelvin
    for j,col in enumerate(PROPERTY_COLUMNS):
        xx=ds[col].to_numpy(float)
        if col in GASES:xx=np.log10(xx[xx>0]);u='log10(Barrer)'
        else:xx=xx[np.isfinite(xx)];u='K'
        pos=2+j
        if len(xx):ax[pos].hist(xx,bins=min(22,max(5,int(np.sqrt(len(xx))))),color=['#557CA8','#268A85','#CA8F4F','#8A71AA','#568C68','#C57273','#447CA1','#B18751'][j],edgecolor='white',linewidth=.75)
        ax[pos].set_title(f'{chr(67+j)} | {col}  (n={len(xx)})');ax[pos].set_xlabel(u)
    # four panels remaining row 3 / row 4
    methods=['RAW','PCA','DCT','CNN_AE']
    sim=[res['similarity'][m]['same_polymer_top1_nearest_fraction'] for m in methods]
    strict=[res['similarity'][m]['strict_all_within_above_all_between_fraction'] for m in methods]
    x=np.arange(len(methods));ax[10].bar(x-.2,sim,.4,label='Top-1 same polymer');ax[10].bar(x+.2,strict,.4,label='Strict all-pairs')
    ax[10].set_xticks(x,methods);ax[10].set_ylim(0,1);ax[10].set_title('K | Same-polymer FTIR similarity');ax[10].legend(fontsize=10,frameon=False)
    # CO2 comparison
    labels=['RAW','PCA','DCT','CNN_AE','TRANSFORMER']
    metrics=[]
    for m in labels:
        rec=(res['transformer'] if m=='TRANSFORMER' else res['catboost'][m]).get('CO2')
        metrics.append(rec or {})
    ax[11].bar(labels,[z.get('r2',np.nan) for z in metrics],color=['#365C83','#238B7D','#CA8F4F','#8A71AA','#C57273'])
    ax[11].set_title('L | CO2 held-out polymer R²');ax[11].tick_params(axis='x',rotation=25)
    for mm,idx,title in [('mae',12,'M | CO2 MAE (log10 Barrer)'),('rmse',13,'N | CO2 RMSE (log10 Barrer)')]:
        ax[idx].bar(labels,[z.get(mm,np.nan) for z in metrics],color=['#365C83','#238B7D','#CA8F4F','#8A71AA','#C57273']);ax[idx].set_title(title);ax[idx].tick_params(axis='x',rotation=25)
    # all property transformer R2
    vals=[(res['transformer'].get(c) or {}).get('r2',np.nan) for c in PROPERTY_COLUMNS]
    ax[14].bar(range(len(vals)),vals,color=['#365C83','#238B7D','#CA8F4F','#8A71AA','#C57273','#568C68','#447CA1','#B18751']);ax[14].set_xticks(range(len(vals)),PROPERTY_COLUMNS,rotation=45,ha='right')
    ax[14].axhline(0,color='black',lw=.7);ax[14].set_title('O | FTIR-only Transformer multi-property R²')
    # CO2 prediction scatter, same polymer multiple samples averaged
    obj=res['transformer'].get('CO2')
    if obj and obj['predictions']:
        yy=np.array([v['true'] for v in obj['predictions'].values()]);pp=np.array([v['pred'] for v in obj['predictions'].values()]);
        ax[15].scatter(yy,pp,s=54,alpha=.8,edgecolors='white',linewidths=.65,color='#327DA0')
        lim=[min(yy.min(),pp.min()),max(yy.max(),pp.max())];ax[15].plot(lim,lim,'k--',lw=1)
    ax[15].set_title('P | Transformer CO2: OOF by polymer');ax[15].set_xlabel('True log10(Barrer)');ax[15].set_ylabel('Predicted')
    fig.suptitle('1112_spec | FTIR dataset, similarity, predictive representation audit\nStrict GroupKFold by polymer; gases in log10(Barrer); fast mode='+str(a.fast),fontsize=18)
    for panel in ax:
        for spine in panel.spines.values():
            spine.set_linewidth(1.55)
            spine.set_color('#303941')
        panel.tick_params(axis='both',which='major',width=1.3,length=5)
        panel.grid(axis='y',alpha=.12,lw=.6)
        panel.set_axisbelow(True)
    fig.savefig(path,dpi=600,bbox_inches='tight')
    plt.close(fig)


def print_audit(audit):
    print('\n'+'='*72)
    print('1112_spec INPUT QA — no model training in --audit-only mode')
    print('='*72)
    for k in ['dataset_rows','dataset_unique_items','dataset_unique_polymer_names',
              'graph_mapping_rows','graph_unique_spectra','graph_unique_item_ids',
              'graph_unmatched_rows','mapped_valid_rows_before_file_loading',
              'files_loaded','unique_polymers_with_spectra','missing_files_count',
              'bad_files_count','edge_fill_over_5pct','edge_fill_over_20pct']:
        print(f'  {k:43s} : {audit[k]}')
    print(f'  unmatched Item IDs                          : {audit["graph_unmatched_item_ids"]}')
    print(f'  grid (cm^-1)                               : {audit["wavenumber_grid_cm_minus_1"]}')
    s=audit['edge_fill_fraction_summary']
    print('  edge-fill fraction mean/max                 : %.4f / %.4f'%(s['mean'],s['max']))
    print('  spectra per polymer                         : mean %.2f, max %d'%(audit['spectra_per_polymer_distribution']['mean'],audit['spectra_per_polymer_distribution']['max']))
    print('  PROPERTY                spectral rows     polymers')
    for key,v in audit['properties_spectral_join'].items():
        print(f'  {key:<22s} {v["rows_with_label"]:>5d} {v["unique_polymers_with_label"]:>13d}')
    if audit['missing_file_ids_preview']: print('  missing file examples:',audit['missing_file_ids_preview'])
    if audit['bad_files_preview']: print('  bad spectrum examples:',audit['bad_files_preview'][:8])
    if audit['edge_fill_top10'] and audit['edge_fill_top10'][0]['edge_fill_fraction']>0.05:
        print('  largest edge-fill cases:',audit['edge_fill_top10'][:5])
    if audit['graph_unmatched_rows']: print('  WARNING: graph Item(s) not present in Dataset.csv — cannot attach property values.')
    if audit['bad_files_count']: print('  WARNING: unreadable/non-informative spectra still excluded; inspect reasons above.')
    if audit['edge_fill_over_20pct']: print('  WARNING: >20% edge-filled spectra exist — consider narrower common wavenumber grid.')
    print('='*72+'\n',flush=True)


def main():
    a=parse_args()
    if not a.audit_only: seeds(a.seed)
    print('[input]',a.dataset,a.graphs,a.spectra_dir,sep='\n',flush=True)
    ds,info,X,groups,grid,audit=load_raw(a)
    print_audit(audit)
    if a.audit_only:
        print('[audit-only complete] No model trained. No files written.',flush=True)
        return
    a.output_dir.mkdir(parents=True,exist_ok=True)
    outfile=a.output_dir/'1112_spec_dataset_branch.json'
    figure=a.output_dir/'1112_spec_dataset_branch.png'
    res,info,X,groups,Y=run_analysis(ds,info,X,groups,grid,a,audit)
    res['runtime_note']='Metrics computed on unique polymers from aggregated out-of-fold spectral predictions.'
    with open(outfile,'w',encoding='utf8') as f:json.dump(compact(res),f,indent=2,ensure_ascii=False,allow_nan=False)
    draw_figure(res,ds,info,X,groups,Y,a,figure)
    print('[complete]',outfile,figure,sep='\n')

if __name__=='__main__':main()
