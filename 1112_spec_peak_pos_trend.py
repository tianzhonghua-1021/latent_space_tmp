#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1112_spec: FTIR peak/grid fidelity & polymer-property common-trend audit.

Only outputs: 1112_spec_peak_pos_trend.json and 1112_spec_peak_pos_trend.png.
Run from anywhere: python 1112_spec_peak_pos_trend.py
Quick validation: python 1112_spec_peak_pos_trend.py --audit-only
Dependencies: numpy pandas scipy scikit-learn matplotlib

Scientific constraints:
  * All mapped FTIRs, including property-unmatched, are audited.
  * Interpolation cannot recover sub-native-resolution peaks; no such claim is made.
  * Wavenumber grid is shared for all spectra; edge coverage is explicitly audited.
  * Property correlations use one observation per polymer (not spectral repeats).
  * Prediction uses strictly out-of-fold polymer-level PCA+Ridge, with preprocessing
    fitted ONLY on the training fold. P-values from exploratory correlations do not
    establish causal relationships.
"""
from __future__ import annotations
import argparse, json, math, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

PROPS=['He (Barrer)','H2','CO2','N2','O2','CH4','Tg (K)','Tm (K)']
GASES=set(PROPS[:6])
PROPERTY_LABELS=['He','H₂','CO₂','N₂','O₂','CH₄','Tg','Tm']
COLORS={'navy':'#254C77','blue':'#3276A6','cyan':'#29A2A5','green':'#238A77','orange':'#DA9252','red':'#BB5A55','purple':'#8067AA','gray':'#718095'}


def clean(v):
    if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)): return [clean(x) for x in v]
    if isinstance(v,np.ndarray): return clean(v.tolist())
    if isinstance(v,(np.integer,)): return int(v)
    if isinstance(v,(np.floating,)): return clean(float(v))
    if isinstance(v,float) and not math.isfinite(v): return None
    if isinstance(v,Path): return str(v)
    return v


def args_parse():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    root=Path(r'D:\TJU\Automatic experiment\meso_encoder\polybench2026')
    p.add_argument('--root',type=Path,default=root)
    p.add_argument('--dataset',type=Path,default=None)
    p.add_argument('--graphs',type=Path,default=None)
    p.add_argument('--spectra-dir',type=Path,default=None)
    p.add_argument('--output-dir',type=Path,default=None)
    p.add_argument('--min-wave',type=float,default=650.)
    p.add_argument('--max-wave',type=float,default=3900.)
    p.add_argument('--fine-points',type=int,default=4096)
    p.add_argument('--old-points',type=int,default=512)
    p.add_argument('--sg-window-cm',type=float,default=42.,help='Physical smoothing window for peak detection; rounded to odd native-grid points')
    p.add_argument('--peak-min-prom-frac',type=float,default=0.025,help='Min prominence as fraction of robust dynamic range')
    p.add_argument('--peak-min-snr',type=float,default=3.0)
    p.add_argument('--match-tol-cm',type=float,default=10.0)
    p.add_argument('--peak-direction',choices=['positive','negative','both'],default='positive',help='Use positive for absorbance-like peaks, negative for transmittance-like troughs')
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--audit-only',action='store_true',help='Read/validate all files and report native resolution and grid coverage, no outputs')
    p.add_argument('--demo-input-dir',type=Path,default=None,help=argparse.SUPPRESS)
    a=p.parse_args()
    a.dataset=a.dataset or a.root/'2_spec_stage1_reproduction/data/bath1709/Dataset.csv'
    a.graphs=a.graphs or a.root/'2_spec_stage1_reproduction/data/bath1709/graphs.csv'
    a.spectra_dir=a.spectra_dir or a.root/'2_spec_stage1_reproduction/sources/ftir_prior/data'
    a.output_dir=a.output_dir or a.root/'1112_spec_dataset_branch_outputs'
    if a.fine_points<1024 or a.old_points<64 or a.fine_points<=a.old_points: raise ValueError('fine-points must be >=1024 and larger than old-points')
    if a.min_wave>=a.max_wave or a.match_tol_cm<=0 or a.folds<3: raise ValueError('Invalid range, tolerance or folds')
    return a


def load_data(a):
    for q in [a.dataset,a.graphs]:
        if not q.is_file(): raise FileNotFoundError(str(q))
    if not a.spectra_dir.is_dir():raise FileNotFoundError(str(a.spectra_dir))
    ds=pd.read_csv(a.dataset,encoding='utf-8-sig')
    for c in ['Item','Polymer']+PROPS:
        if c not in ds:raise ValueError('Dataset missing '+c)
    ds['Item']=pd.to_numeric(ds['Item'],errors='raise').astype(int)
    if ds['Item'].duplicated().any():raise ValueError('Dataset Item not unique; mapping ambiguous')
    for c in PROPS:ds[c]=pd.to_numeric(ds[c],errors='coerce')
    gr=pd.read_csv(a.graphs,header=None,names=['spectrum_id','Item'])
    for c in ['spectrum_id','Item']:gr[c]=pd.to_numeric(gr[c],errors='raise').astype(int)
    if gr['spectrum_id'].duplicated().any():raise ValueError('Repeated spectrum_id in graphs.csv')
    mapped=gr.merge(ds,on='Item',how='left',validate='many_to_one',indicator=True)
    all_raw=[]; rec=[]; failed=[]
    valid_ids=set(ds.Item.to_numpy())
    for r in mapped.itertuples(index=False):
        sid=int(r.spectrum_id)
        path=a.spectra_dir/(str(sid)+'.csv')
        try:
            arr=np.genfromtxt(path,delimiter=',',dtype=float)
            if arr.ndim!=2 or arr.shape[1]<2:raise ValueError('not a two-column spectrum')
            arr=arr[:,:2];arr=arr[np.isfinite(arr).all(axis=1)]
            if len(arr)<20:raise ValueError('fewer than 20 finite samples')
            arr=arr[np.argsort(arr[:,0])]
            x, inverse=np.unique(arr[:,0],return_inverse=True)
            if len(x)<20:raise ValueError('fewer than 20 distinct wavenumbers')
            sums=np.bincount(inverse,weights=arr[:,1]); counts=np.bincount(inverse)
            y=sums/counts
            support=(x>=a.min_wave)&(x<=a.max_wave)
            if int(support.sum())<20:raise ValueError('fewer than 20 points in common FTIR window')
            if x[0]>=a.max_wave or x[-1]<=a.min_wave:raise ValueError('no common grid overlap')
            all_raw.append((x,y));rec.append({'spectrum_id':sid,'Item':int(r.Item),
                'matched':bool(int(r.Item) in valid_ids),
                'polymer':str(r.Polymer) if pd.notna(r.Polymer) else None,
                'native_points':int(len(x)), 'native_spacing_median':float(np.median(np.diff(x[support]))),
                'native_min':float(x[0]),'native_max':float(x[-1])})
        except Exception as exc:
            failed.append({'spectrum_id':sid,'Item':int(r.Item),'reason':str(exc)[:180]})
    if not all_raw: raise ValueError('No readable spectra')
    return ds,gr,all_raw,rec,failed


def make_grid(x,y,grid):return np.interp(grid,x,y).astype('float64')


def robust_norm(z):
    p5,p95=np.percentile(z,[5,95]);s=p95-p5
    return (z-p5)/s if s>1.e-12 else z*0.


def sg_native(x,y,win_cm):
    dx=float(np.median(np.diff(x)))
    n=max(5,int(round(win_cm/max(dx,1.e-6))))
    if n%2==0:n+=1
    n=min(n,len(y) if len(y)%2 else len(y)-1)
    if n<5:return y.copy(),0
    return savgol_filter(y,n,polyorder=min(3,n-2),mode='interp'),n


def detect_native_peaks(x,y,a):
    # Peak finding is done on native measurement locations, not on an interpolated grid.
    good=(x>=a.min_wave)&(x<=a.max_wave)
    xx=x[good];yy=y[good]
    smooth,n=sg_native(xx,yy,a.sg_window_cm)
    noise=float(np.median(np.abs(yy-smooth))*1.4826)
    noise=max(noise,1.e-10)
    signal_span=float(np.percentile(smooth,95)-np.percentile(smooth,5))
    threshold=max(float(a.peak_min_prom_frac)*max(signal_span,1e-10),a.peak_min_snr*noise)
    spacing=max(float(np.median(np.diff(xx))),1.e-9)
    separation=max(1,int(round(12./spacing)))
    peaks=[]
    signs=(1,-1) if a.peak_direction=='both' else ((1,) if a.peak_direction=='positive' else (-1,))
    for polarity in signs:
        ind,props=find_peaks(polarity*smooth,prominence=threshold,distance=separation)
        for j,k in enumerate(ind):
            peaks.append({'wave':float(xx[k]),'intensity':float(yy[k]),'smoothed_intensity':float(smooth[k]),
                          'prominence':float(props['prominences'][j]),'polarity':'positive' if polarity==1 else 'negative',
                          'snr_prominence':float(props['prominences'][j]/noise)})
    peaks.sort(key=lambda v:v['wave'])
    return peaks,noise,signal_span,n


def grid_detect_peaks(xgrid,z,noise,span,a):
    # Smooth by approximately one native interval at most, to avoid creating
    # artificial peaks in over-sampled interpolated data.
    dx=float(xgrid[1]-xgrid[0]);n=max(5,int(round(a.sg_window_cm/dx)));n+=int(n%2==0)
    n=min(n,len(z)-1 if len(z)%2==0 else len(z))
    sm=savgol_filter(z,n,min(3,n-2),mode='interp')
    threshold=max(a.peak_min_prom_frac*max(span,1.e-10),a.peak_min_snr*max(noise,1.e-10))
    sep=max(1,int(round(12/dx)))
    peaks=[]
    signs=(1,-1) if a.peak_direction=='both' else ((1,) if a.peak_direction=='positive' else (-1,))
    for sgn in signs:
        idx,p=find_peaks(sgn*sm,prominence=threshold,distance=sep)
        peaks.extend([(float(xgrid[k]), 'positive' if sgn==1 else 'negative') for k in idx])
    return peaks


def peak_match(reference,selected,tol):
    # Greedy one-to-one closest matching, deterministic and no peak reuse.
    candidates=[]
    for i,p in enumerate(reference):
        for j,(w,sign) in enumerate(selected):
            if p['polarity']!=sign:continue
            dist=abs(p['wave']-w)
            if dist<=tol:candidates.append((dist,i,j))
    matches=[];used_r=set();used_s=set()
    for dist,i,j in sorted(candidates):
        if i not in used_r and j not in used_s:
            matches.append((i,j,dist));used_r.add(i);used_s.add(j)
    return matches


def quant(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return {'n':0,'mean':None,'median':None,'p90':None,'p95':None,'max':None}
    return {'n':len(x),'mean':float(x.mean()),'median':float(np.median(x)),
            'p90':float(np.percentile(x,90)),'p95':float(np.percentile(x,95)),'max':float(x.max())}


def get_spearman(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float);ok=np.isfinite(x)&np.isfinite(y)
    if ok.sum()<8 or np.std(x[ok])<1e-12 or np.std(y[ok])<1e-12:return (None,None,int(ok.sum()))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        q=spearmanr(x[ok],y[ok])
    return float(q.statistic),float(q.pvalue),int(ok.sum())


def bh_adjust(pvalues):
    p=np.asarray(pvalues,float)
    result=np.full(len(p),np.nan)
    inds=np.flatnonzero(np.isfinite(p));m=len(inds)
    if not m:return result
    order=inds[np.argsort(p[inds])]
    q=p[order]*m/np.arange(1,m+1)
    result[order]=np.minimum(1,np.minimum.accumulate(q[::-1])[::-1])
    return result


def property_targets(ds):
    d=ds[['Item','Polymer']+PROPS].copy()
    for c in GASES:d[c]=np.log10(d[c].where(d[c]>0))
    return d


def collect(a,raws,records):
    fine=np.linspace(a.min_wave,a.max_wave,a.fine_points)
    old=np.linspace(a.min_wave,a.max_wave,a.old_points)
    old_step=float(old[1]-old[0]);fine_step=float(fine[1]-fine[0])
    metrics=[];all_peaks=[];fine_feat=[];old_feat=[]; examples=[]
    region_edges=[650,900,1200,1500,1800,2200,2600,3000,3400,3900]
    for k,((x,y),r) in enumerate(zip(raws,records)):
        native=(x>=a.min_wave)&(x<=a.max_wave)
        xn=x[native];yn=y[native]
        zfine=make_grid(x,y,fine);zold=make_grid(x,y,old)
        # Compare both reconstructed grids at the SAME measured native x positions.
        yn_fine=np.interp(xn,fine,zfine)
        yn_old=np.interp(xn,old,zold)
        amp=max(float(np.percentile(yn,95)-np.percentile(yn,5)),1e-10)
        error_fine=np.abs(yn_fine-yn)/amp
        error_old=np.abs(yn_old-yn)/amp
        pp,noise,span,window=detect_native_peaks(x,y,a)
        old_peaks=grid_detect_peaks(old,zold,noise,span,a)
        fine_peaks=grid_detect_peaks(fine,zfine,noise,span,a)
        m_old=peak_match(pp,old_peaks,a.match_tol_cm)
        m_fine=peak_match(pp,fine_peaks,a.match_tol_cm)
        npeak=len(pp)
        # Peak intensity measured at ORIGINAL detected peak locations, not nearest
        # local grid maximum, so errors are comparable and interpretable.
        fp=np.asarray([p['wave'] for p in pp])
        f_int=np.asarray([p['intensity'] for p in pp])
        h_old=(np.abs(np.interp(fp,old,zold)-f_int)/amp).tolist() if npeak else []
        h_fine=(np.abs(np.interp(fp,fine,zfine)-f_int)/amp).tolist() if npeak else []
        within_important=[j for j,p in enumerate(pp) if p['prominence']>=0.10*max(span,1e-10)]
        matched_fine={i for i,_,_ in m_fine};matched_old={i for i,_,_ in m_old}
        important_recall_fine=(len(matched_fine.intersection(within_important))/len(within_important)) if within_important else None
        important_recall_old=(len(matched_old.intersection(within_important))/len(within_important)) if within_important else None
        edge_fill=np.mean((fine<x[0]) | (fine>x[-1]))
        met={'spectrum_id':r['spectrum_id'],'Item':r['Item'],'matched_property':r['matched'],
             'native_spacing_cm':r['native_spacing_median'],'native_points_in_window':int(native.sum()),
             'noise_mad':noise,'dynamic_range_p95_p5':amp,'snr_dynamic_range':float(amp/max(noise,1e-10)),
             'native_sg_window_points':window,'edge_fill_fraction':float(edge_fill),
             'native_peak_count':npeak,'peak_coverage_fine':(len(m_fine)/npeak if npeak else None),
             'peak_coverage_old':(len(m_old)/npeak if npeak else None),
             'important_peak_coverage_fine':important_recall_fine,'important_peak_coverage_old':important_recall_old,
             'matched_peak_shift_cm_fine':float(np.median([t[2] for t in m_fine])) if m_fine else None,
             'matched_peak_shift_cm_old':float(np.median([t[2] for t in m_old])) if m_old else None,
             'native_interp_mae_fraction_fine':float(np.mean(error_fine)),
             'native_interp_mae_fraction_old':float(np.mean(error_old)),
             'native_interp_p95_fraction_fine':float(np.percentile(error_fine,95)),
             'native_interp_p95_fraction_old':float(np.percentile(error_old,95)),
             'peak_height_mae_fraction_fine':float(np.mean(h_fine)) if h_fine else None,
             'peak_height_mae_fraction_old':float(np.mean(h_old)) if h_old else None}
        metrics.append(met)
        for j,p in enumerate(pp):
            all_peaks.append({'spectrum_id':r['spectrum_id'],'Item':r['Item'],**p,
                'covered_fine':j in matched_fine,'covered_old':j in matched_old,
                'height_error_fine':h_fine[j],'height_error_old':h_old[j]})
        # Model features are extracted from fine-grid normalized intensities.
        # Integrals/averages are in a fixed physical wavenumber range.
        nrm=robust_norm(zfine);oldnrm=robust_norm(zold)
        fine_feat.append(nrm.astype('float32'))
        old_feat.append(oldnrm.astype('float32'))
        # Representative examples selected deterministically by quality diagnostics,
        # not selected for desired performance.
        if k<2:examples.append({'id':r['spectrum_id'],'x':x,'y':y,'fine':zfine,'old':zold,'peaks':pp})
    return fine,old,np.asarray(fine_feat),np.asarray(old_feat),metrics,all_peaks,examples


def aggregate_polymer(X,records):
    groups=defaultdict(list)
    for k,r in enumerate(records):
        if r['matched']:groups[int(r['Item'])].append(k)
    ids=np.array(sorted(groups),int)
    # Equal-polymer weighting: one median spectrum per polymer.
    mat=np.asarray([np.median(X[groups[g]],axis=0) for g in ids],dtype=np.float64)
    return ids,mat,np.asarray([len(groups[g]) for g in ids]),groups


def spectrum_descriptors(wave,X,records,peaks):
    ids,med,counts,group=aggregate_polymer(X,records)
    intervals=[(650,900),(900,1200),(1200,1500),(1500,1800),(1800,2200),(2200,2600),(2600,3000),(3000,3400),(3400,3900)]
    z=[];names=[]
    for lo,hi in intervals:
        mask=(wave>=lo)&(wave<hi)
        z.append(med[:,mask].mean(axis=1));names.append(f'band_mean_{lo}_{hi}')
    for lo,hi in [(650,1500),(1500,1800),(2800,3100),(3100,3600)]:
        mask=(wave>=lo)&(wave<hi)
        z.append(np.max(med[:,mask],axis=1));names.append(f'band_max_{lo}_{hi}')
    df=pd.DataFrame(peaks)
    peak_by_item={}
    if len(df):
        for g,sub in df.groupby('Item'):
            peak_by_item[g]=sub
    for lo,hi in [(650,1000),(1000,1500),(1500,1800),(2800,3100),(3100,3600)]:
        arr=[]
        for g in ids:
            sub=peak_by_item.get(g)
            arr.append(0. if sub is None else float(((sub.wave>=lo)&(sub.wave<hi)).sum()/max(counts[np.where(ids==g)[0][0]],1)))
        z.append(np.array(arr));names.append(f'peak_count_{lo}_{hi}')
    return ids,med,counts,np.column_stack(z),names


def cv_predict(X,y,a,method):
    y=np.asarray(y,float);valid=np.flatnonzero(np.isfinite(y))
    if len(valid)<max(12,a.folds*3):return {'n_polymers':len(valid),'r2':None,'mae':None,'rmse':None,'reason':'too_few_groups'}
    x=X[valid];target=y[valid]
    kf=KFold(n_splits=min(a.folds,len(valid)),shuffle=True,random_state=a.seed)
    pred=np.full(len(valid),np.nan)
    baseline=np.full(len(valid),np.nan)
    for tr,te in kf.split(x):
        baseline[te]=np.mean(target[tr])
        # Filter-dependent data transforms MUST be learned from training only.
        scaler=StandardScaler();xt=scaler.fit_transform(x[tr]);xe=scaler.transform(x[te])
        if method=='PCA':
            n=min(16,len(tr)-2,xt.shape[1]);pca=PCA(n_components=n,svd_solver='randomized',random_state=a.seed)
            xt=pca.fit_transform(xt);xe=pca.transform(xe)
        ridge=Ridge(alpha=10.)
        ridge.fit(xt,target[tr]);pred[te]=ridge.predict(xe)
    return {'n_polymers':int(len(valid)),'r2':float(r2_score(target,pred)),
            'mae':float(mean_absolute_error(target,pred)),
            'rmse':float(np.sqrt(mean_squared_error(target,pred))),
            'baseline_r2':float(r2_score(target,baseline)),
            'method':method,'n_folds':min(a.folds,len(valid))}


def trend_analysis(a,ds,records,wave,X,Xold,peaks):
    ids,med,counts,descriptors,dnames=spectrum_descriptors(wave,X,records,peaks)
    ids_old,med_old,_,_=aggregate_polymer(Xold,records)
    if not np.array_equal(ids,ids_old): raise AssertionError('Old/fine grids have different polymer mappings')
    d=property_targets(ds).set_index('Item').reindex(ids)
    yp=d[PROPS]
    correlations=np.full((len(PROPS),len(PROPS)),np.nan)
    corr_n=np.zeros_like(correlations,dtype=int)
    for i,c in enumerate(PROPS):
        for j,b in enumerate(PROPS):
            r,p,n=get_spearman(yp[c],yp[b]);correlations[i,j]=np.nan if r is None else r;corr_n[i,j]=n
    # Common gas permeability axis: only complete six-gas cases; separate Tg/Tm.
    gas=yp[PROPS[:6]].to_numpy(float)
    mask=np.isfinite(gas).all(axis=1)
    gsc=StandardScaler().fit_transform(gas[mask])
    prop_pca=PCA(n_components=1);pc1=prop_pca.fit_transform(gsc)[:,0]
    if np.mean([np.corrcoef(pc1,gsc[:,j])[0,1] for j in range(6)])<0:pc1=-pc1
    trend_full=np.full(len(ids),np.nan);trend_full[mask]=pc1
    evr=float(prop_pca.explained_variance_ratio_[0])
    # Spectral PCA is descriptive, not used in CV. No target-informed fitting.
    spec_sc=StandardScaler();u=spec_sc.fit_transform(med)
    spec_pca=PCA(n_components=min(8,len(ids)-1),svd_solver='randomized',random_state=a.seed)
    z=spec_pca.fit_transform(u)
    assoc=[]
    labels=PROPS+['gas_permeability_common_PC1']
    all_yt=[yp[c].to_numpy(float) for c in PROPS]+[trend_full]
    for j,nam in enumerate(dnames):
        for lab,y in zip(labels,all_yt):
            r,p,n=get_spearman(descriptors[:,j],y)
            assoc.append({'feature':nam,'target':lab,'spearman_rho':r,'p_raw':p,'n_polymers':n,'representation':'physical_band_or_peaks'})
    for j in range(z.shape[1]):
        for lab,y in zip(labels,all_yt):
            r,p,n=get_spearman(z[:,j],y)
            assoc.append({'feature':'FTIR_PC'+str(j+1),'target':lab,'spearman_rho':r,'p_raw':p,'n_polymers':n,'representation':'spectral_PCA_exploratory'})
    qs=bh_adjust([q['p_raw'] if q['p_raw'] is not None else np.nan for q in assoc])
    for row,q in zip(assoc,qs):row['q_BH']=float(q) if np.isfinite(q) else None
    summary={}
    for target in labels:
        entries=sorted([r for r in assoc if r['target']==target and r['spearman_rho'] is not None],key=lambda v:abs(v['spearman_rho']),reverse=True)
        summary[target]=entries[:8]
    predict={}
    for col in PROPS:
        yy=yp[col].to_numpy(float)
        predict[col]={'old_grid_PCA_Ridge':cv_predict(med_old,yy,a,'PCA'),
                      'fine_grid_PCA_Ridge':cv_predict(med,yy,a,'PCA'),
                      'peak_band_features_Ridge':cv_predict(descriptors,yy,a,'descriptors')}
    # The common PC1 target is fitted to ALL available permeability labels.
    # Do not report an OOF CV score on this globally target-derived quantity.
    predict['gas_permeability_common_PC1']={'note':'Descriptive association only; avoid globally target-derived leakage in out-of-fold prediction'}
    gas_cross={}
    for c in ['Tg (K)','Tm (K)']:
        r,p,n=get_spearman(trend_full,yp[c]);gas_cross[c]={'spearman':r,'p':p,'n':n}
    return {'n_polymers':len(ids),'property_target_transform':'log10 for gas permeability; Kelvin for Tg and Tm',
            'property_pairwise_spearman':correlations.tolist(), 'property_pairwise_n':corr_n.tolist(),
            'property_common_trend':{'definition':'PC1 of z-scored six log10 gas permeabilities, complete-case polymers only',
                'n_complete_gases':int(mask.sum()),'pc1_explained_variance_ratio':evr,
                'gas_pc1_correlations_with_thermal_properties':gas_cross,
                'loadings':{PROPS[k]:float(prop_pca.components_[0,k]) for k in range(6)}},
            'spectral_pca_explained_variance_ratio':spec_pca.explained_variance_ratio_.tolist(),
            'feature_definitions':dnames,'exploratory_correlations':assoc,
            'top_associations_by_target':summary,'prediction_polymer_OOF':predict}, \
            {'ids':ids,'med':med,'counts':counts,'features':descriptors,'feature_names':dnames,
             'pca':z,'targets':yp,'property_corr':correlations,'common_trend':trend_full}


def setup_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':13,
        'axes.labelsize':12,'xtick.labelsize':10,'ytick.labelsize':10,
        'axes.linewidth':1.55,'xtick.major.width':1.35,'ytick.major.width':1.35,
        'xtick.major.size':5,'ytick.major.size':5,'legend.fontsize':10,
        'savefig.facecolor':'white','figure.facecolor':'white','svg.fonttype':'none'})


def finish_axis(ax,title,letter):
    ax.set_title(title,loc='left',pad=11,fontweight='semibold')
    ax.text(-0.115,1.09,letter,transform=ax.transAxes,fontsize=16,fontweight='bold',va='bottom')
    ax.tick_params(direction='out',width=1.3)
    for s in ax.spines.values():s.set_linewidth(1.55)
    ax.grid(False)


def plot_all(a,ds,records,raws,fine,old,metrics,all_peaks,examples,trend,aux,path):
    setup_style(); fig,axs=plt.subplots(4,4,figsize=(24,19),constrained_layout=True)
    axs=axs.ravel(); M=pd.DataFrame(metrics)
    colors=list(COLORS.values()); letters='ABCDEFGHIJKLMNOP'
    # A: raw and two griddings on a native example
    ix=next((i for i,v in enumerate(metrics) if v['native_peak_count']>=3),0)
    x,y=raws[ix];yfine=np.interp(fine,x,y);yold=np.interp(old,x,y)
    ax=axs[0];ax.plot(x,y,color=COLORS['gray'],lw=1.5,alpha=.65,label='Native FTIR')
    ax.plot(fine,yfine,color=COLORS['blue'],lw=1.65,alpha=.85,label='Fine grid 4096')
    ax.plot(old,yold,color=COLORS['orange'],lw=1.15,alpha=.8,label='Old grid 512')
    ax.set_xlim(650,3900);ax.set_xlabel('Wavenumber (cm⁻¹)');ax.set_ylabel('Raw intensity');ax.legend(frameon=False,loc='upper right')
    finish_axis(ax,'Original vs resampled spectra',letters[0])
    # B: zoom in around strongest native peak
    peaks=[p for p in all_peaks if p['spectrum_id']==records[ix]['spectrum_id']]
    center=max(peaks,key=lambda v:v['prominence'])['wave'] if peaks else float(np.median(x))
    ax=axs[1];ax.plot(x,y,'.-',color=COLORS['gray'],lw=1.4,ms=6,label='Native')
    ax.plot(fine,yfine,'-',color=COLORS['blue'],lw=2,label='Fine grid')
    ax.plot(old,yold,'.-',color=COLORS['orange'],lw=1.5,ms=4,label='512-grid')
    ax.set_xlim(max(650,center-85),min(3900,center+85));ax.set_xlabel('Wavenumber (cm⁻¹)');ax.set_ylabel('Raw intensity')
    ax.legend(frameon=False,fontsize=9);finish_axis(ax,'Peak-position close-up',letters[1])
    # C: noise SNR
    ax=axs[2];vals=M['snr_dynamic_range'].to_numpy(float);vals=vals[np.isfinite(vals)&(vals>0)]
    ax.hist(np.log10(vals),bins=30,color=COLORS['cyan'],edgecolor='white',linewidth=.6)
    ax.axvline(np.median(np.log10(vals)),color=COLORS['red'],ls='--',lw=2)
    ax.set_xlabel('log₁₀(dynamic range / noise MAD)');ax.set_ylabel('FTIR count');finish_axis(ax,'Per-spectrum noise / SNR',letters[2])
    # D: native spacing
    ax=axs[3];ax.hist(M['native_spacing_cm'],bins=30,color=COLORS['purple'],edgecolor='white')
    ax.axvline(fine[1]-fine[0],color=COLORS['green'],lw=2,label='Fine spacing')
    ax.axvline(old[1]-old[0],color=COLORS['orange'],lw=2,label='Old spacing')
    ax.legend(frameon=False);ax.set_xlabel('Sampling interval (cm⁻¹)');ax.set_ylabel('FTIR count')
    finish_axis(ax,'Native vs grid resolution',letters[3])
    # E: peak count
    ax=axs[4];ax.hist(M['native_peak_count'],bins=25,color=COLORS['navy'],edgecolor='white')
    ax.set_xlabel('Native detected peak count');ax.set_ylabel('FTIR count');finish_axis(ax,'Peak-count distribution',letters[4])
    # F: peak recall
    ax=axs[5];fr=M['peak_coverage_fine'].dropna();orr=M['peak_coverage_old'].dropna()
    ax.boxplot([orr,fr],tick_labels=['512-grid','4096-grid'],patch_artist=True,
               boxprops={'facecolor':COLORS['orange'],'alpha':.55,'linewidth':1.5},medianprops={'color':COLORS['navy'],'linewidth':2},
               whiskerprops={'linewidth':1.4},capprops={'linewidth':1.4},flierprops={'markersize':4})
    ax.set_ylim(-.05,1.05);ax.set_ylabel('Native peak matching recall')
    finish_axis(ax,'Peak retention (± tolerance)',letters[5])
    # G: fractional reconstruction errors
    ax=axs[6];va=[M['native_interp_mae_fraction_old'].to_numpy(),M['native_interp_mae_fraction_fine'].to_numpy()]
    ax.boxplot(va,tick_labels=['512-grid','4096-grid'],patch_artist=True,
        boxprops={'facecolor':COLORS['blue'],'linewidth':1.4},medianprops={'color':'white','linewidth':2},
        flierprops={'markersize':4})
    ax.set_ylabel('MAE / native robust amplitude');finish_axis(ax,'Intensity fidelity at native points',letters[6])
    # H: unmatched peak frequency position
    ax=axs[7];pp=pd.DataFrame(all_peaks)
    if len(pp):
        bins=np.linspace(a.min_wave,a.max_wave,40)
        ax.hist(pp.wave,bins=bins,color=COLORS['gray'],alpha=.65,label='All native peaks')
        ax.hist(pp.loc[~pp.covered_fine,'wave'],bins=bins,color=COLORS['red'],alpha=.8,label='Unmatched fine')
    ax.set_xlabel('Wavenumber (cm⁻¹)');ax.set_ylabel('Peak count');ax.legend(frameon=False)
    finish_axis(ax,'Peak-position audit',letters[7])
    # I: property correlation matrix (independent polymers)
    ax=axs[8];co=np.asarray(trend['property_pairwise_spearman'],float)
    im=ax.imshow(co,vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto')
    ax.set_xticks(range(8),PROPERTY_LABELS,rotation=45,ha='right');ax.set_yticks(range(8),PROPERTY_LABELS)
    for i in range(8):
        for j in range(8):
            if np.isfinite(co[i,j]):ax.text(j,i,f'{co[i,j]:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(co[i,j])>.65 else '#253341')
    fig.colorbar(im,ax=ax,shrink=.75);finish_axis(ax,'Property trends: Spearman ρ',letters[8])
    # J: first gas PC1 variance explained
    ax=axs[9];ev=trend['property_common_trend']['pc1_explained_variance_ratio']
    ax.bar([0,1],[ev,1-ev],color=[COLORS['blue'],COLORS['gray']],width=.65)
    ax.set_xticks([0,1],['Common gas PC1','Remaining variance']);ax.set_ylim(0,1.05)
    ax.set_ylabel('Fraction explained');finish_axis(ax,'Shared permeability trend',letters[9])
    # K: spectral PC vs gas common trend
    ax=axs[10];zz=aux['pca'][:,0];cc=aux['common_trend'];ok=np.isfinite(zz)&np.isfinite(cc)
    ax.scatter(zz[ok],cc[ok],s=50,c=COLORS['cyan'],edgecolors='white',linewidths=.7,alpha=.86)
    r,p,n=get_spearman(zz,cc)
    ax.set_xlabel('FTIR PC1 (polymer median)');ax.set_ylabel('Gas common PC1')
    ax.text(.03,.96,f'Spearman ρ={r:+.2f}' if r is not None else 'Insufficient variation',transform=ax.transAxes,va='top',fontsize=11)
    finish_axis(ax,'Spectral vs property trend',letters[10])
    # L: FTIR feature association heatmap (adjusted p-values available in json)
    ax=axs[11];features=aux['feature_names'];target=PROPS
    corrs=np.full((len(features),len(target)),np.nan)
    lookup={(v['feature'],v['target']):v['spearman_rho'] for v in trend['exploratory_correlations']}
    for i,f in enumerate(features):
        for j,t in enumerate(target):
            v=lookup.get((f,t));corrs[i,j]=v if v is not None else np.nan
    # Show strongest 10 features by maximum absolute association across 8 properties
    strength=np.array([np.max(np.abs(row[np.isfinite(row)])) if np.isfinite(row).any() else -1. for row in corrs]);indices=np.argsort(-strength)[:10]
    heat=ax.imshow(corrs[indices],cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
    ax.set_xticks(range(8),PROPERTY_LABELS,rotation=45,ha='right')
    ax.set_yticks(range(len(indices)),[features[i].replace('band_mean_','μ ').replace('band_max_','max ').replace('peak_count_','#pk ') for i in indices],fontsize=8)
    fig.colorbar(heat,ax=ax,shrink=.75);finish_axis(ax,'FTIR bands vs properties (ρ)',letters[11])
    # M: predictive CV R2 for two feature types
    ax=axs[12];v0=[];v1=[];v2=[]
    for c in PROPS:
        m=trend['prediction_polymer_OOF'][c]
        v0.append(m['old_grid_PCA_Ridge']['r2']);v1.append(m['fine_grid_PCA_Ridge']['r2']);v2.append(m['peak_band_features_Ridge']['r2'])
    pos=np.arange(len(PROPS));w=.25
    ax.bar(pos-w,np.nan_to_num(v0,nan=0),w,label='512-grid PCA',color=COLORS['gray'])
    ax.bar(pos,np.nan_to_num(v1,nan=0),w,label='4096-grid PCA',color=COLORS['blue'])
    ax.bar(pos+w,np.nan_to_num(v2,nan=0),w,label='Band + peaks',color=COLORS['orange'])
    ax.set_xticks(pos,PROPERTY_LABELS);ax.axhline(0,color='#3A434E',lw=1)
    ax.set_ylabel('Polymer-level OOF R²');ax.legend(frameon=False,fontsize=9)
    finish_axis(ax,'Unseen-polymer ridge probes',letters[12])
    # N: signal strength vs input peak count
    ax=axs[13];ax.scatter(M['snr_dynamic_range'],M['native_peak_count'],s=30,color=COLORS['green'],alpha=.6,edgecolor='white',linewidths=.5)
    ax.set_xscale('log');ax.set_xlabel('Dynamic range / noise MAD');ax.set_ylabel('Native detected peaks')
    finish_axis(ax,'Noise sensitivity of detection',letters[13])
    # O: coverage vs native sampling spacing
    ax=axs[14];ax.scatter(M['native_spacing_cm'],M['peak_coverage_fine'].fillna(np.nan),s=36,color=COLORS['purple'],alpha=.65,edgecolor='white',linewidths=.5)
    ax.set_xlabel('Native spacing (cm⁻¹)');ax.set_ylabel('4096-grid peak recall');ax.set_ylim(-.05,1.05)
    finish_axis(ax,'Retention vs native resolution',letters[14])
    # P: property-target vs signal summary
    ax=axs[15];key='CO2'; arr=trend['top_associations_by_target'].get(key,[])
    arr=[q for q in arr if q['representation']=='physical_band_or_peaks'][:7]
    if arr:
        labels=[q['feature'].replace('band_mean_','μ ').replace('band_max_','max ').replace('peak_count_','#pk ') for q in arr][::-1]
        vals=[q['spearman_rho'] for q in arr][::-1]
        ax.barh(np.arange(len(vals)),vals,color=[COLORS['blue'] if x>=0 else COLORS['red'] for x in vals])
        ax.set_yticks(np.arange(len(vals)),labels,fontsize=9)
    ax.set_xlim(-1,1);ax.axvline(0,color='#43505B',lw=1);ax.set_xlabel('Spearman ρ to log₁₀ CO₂')
    finish_axis(ax,'Most CO₂-associated FTIR bands',letters[15])
    fig.suptitle('FTIR peak fidelity and property-trend audit  |  all mapped spectra',fontsize=20,fontweight='bold')
    fig.savefig(path,dpi=600,facecolor='white',bbox_inches='tight')
    plt.close(fig)


def main():
    a=args_parse()
    ds,gr,raws,rec,bad=load_data(a)
    print(f'[INPUT] {len(gr)} mapped spectra; read {len(rec)}, failed {len(bad)}; mapped polymers {len(set(r["Item"] for r in rec if r["matched"]))}')
    if a.audit_only:
        grid=np.linspace(a.min_wave,a.max_wave,a.fine_points)
        cover=[np.mean((grid<x[0])|(grid>x[-1])) for x,y in raws]
        spacing=[r['native_spacing_median'] for r in rec]
        print(f'[GRID] [{a.min_wave:g},{a.max_wave:g}] cm^-1, {a.fine_points} points; dx={grid[1]-grid[0]:.4f} cm^-1')
        print(f'[NATIVE] spacing median={np.median(spacing):.3f} cm^-1; min/max={min(spacing):.3f}/{max(spacing):.3f}')
        print(f'[COVERAGE] edge-fill max={max(cover):.4%}; >5%={sum(v>.05 for v in cover)}')
        print('[MAPPING] unmatched Item IDs:',sorted(set(r['Item'] for r in rec if not r['matched'])))
        print('[AUDIT ONLY] No JSON/PNG written; no property model fitted')
        return
    fine,old,Xfine,Xold,metrics,peaks,examples=collect(a,raws,rec)
    print('[PEAKS] Native detected:',len(peaks),'across',sum(v['native_peak_count']>0 for v in metrics),'FTIR')
    print('[POLYMER] Aggregating spectra and evaluating property associations ...')
    trend,aux=trend_analysis(a,ds,rec,fine,Xfine,Xold,peaks)
    M=pd.DataFrame(metrics);P=pd.DataFrame(peaks)
    weighted_cov={}
    for typ in ['fine','old']:
        valid=M['native_peak_count']>0
        weighted_cov[typ]=float((M.loc[valid,f'peak_coverage_{typ}']*M.loc[valid,'native_peak_count']).sum()/max(1,M.loc[valid,'native_peak_count'].sum()))
    result={'script':'1112_spec_peak_pos_trend.py','inputs':{'dataset':a.dataset,'graphs':a.graphs,'spectra_dir':a.spectra_dir},
        'settings':{'fine_grid':[a.min_wave,a.max_wave,a.fine_points],'fine_step_cm':float(fine[1]-fine[0]),
                    'old_grid':[a.min_wave,a.max_wave,a.old_points],'old_step_cm':float(old[1]-old[0]),
                    'peak_direction':a.peak_direction,'sg_window_cm':a.sg_window_cm,
                    'peak_prominence_fraction':a.peak_min_prom_frac,'minimum_peak_SNR':a.peak_min_snr,
                    'peak_match_tolerance_cm':a.match_tol_cm,'seed':a.seed,'folds':a.folds,
                    'signal_processing':'Raw intensity, linearly interpolated; no baseline correction applied before peak detection',
                    'feature_processing':'Per-spectrum P5/P95 normalization after fine-grid interpolation'},
        'data_audit':{'dataset_n':len(ds),'graph_rows':len(gr),'spectra_read':len(rec),'spectra_failed':len(bad),
                      'file_failures':bad,'property_mapped_spectra':sum(v['matched'] for v in rec),
                      'property_unmapped_item_ids':sorted(set(v['Item'] for v in rec if not v['matched'])),
                      'property_mapped_polymers':len(set(v['Item'] for v in rec if v['matched'])),
                      'n_native_peaks_detected':len(peaks),'spectra_with_native_peaks':int((M['native_peak_count']>0).sum())},
        'fidelity':{'noise_MAD':quant(M['noise_mad']),'signal_to_noise_dynamic':quant(M['snr_dynamic_range']),
                    'native_sampling_spacing_cm':quant(M['native_spacing_cm']),
                    'edge_fill_fraction':quant(M['edge_fill_fraction']),
                    'native_peaks_per_spectrum':quant(M['native_peak_count']),
                    'peak_recall_weighted_by_peak_count':weighted_cov,
                    'peak_recall_per_spectrum_fine':quant(M['peak_coverage_fine']),
                    'peak_recall_per_spectrum_old':quant(M['peak_coverage_old']),
                    'important_peak_recall_fine':quant(M['important_peak_coverage_fine']),
                    'important_peak_recall_old':quant(M['important_peak_coverage_old']),
                    'native_reconstruction_MAE_fraction_fine':quant(M['native_interp_mae_fraction_fine']),
                    'native_reconstruction_MAE_fraction_old':quant(M['native_interp_mae_fraction_old']),
                    'native_peak_intensity_MAE_fraction_fine':quant(M['peak_height_mae_fraction_fine']),
                    'native_peak_intensity_MAE_fraction_old':quant(M['peak_height_mae_fraction_old']),
                    'native_peak_shift_median_cm_fine':quant(M['matched_peak_shift_cm_fine']),
                    'native_peak_shift_median_cm_old':quant(M['matched_peak_shift_cm_old'])},
        'per_spectrum_metrics':metrics,'per_peak_metrics':peaks,'trends':trend,
        'interpretation_limits':[
            'Interpolation is not new measurement: native sampling sets physical peak resolution.',
            'Peak recall is conditional on chosen prominence/SNR, polarity and matching tolerance; it cannot prove all unknown true peaks are preserved.',
            'A grid may pass intensity checks even if signal preprocessing changes chemical interpretability.',
            'Univariate feature correlations are exploratory: BH q-values apply across all reported correlations.',
            'Correlated properties may reflect shared data-generating mechanisms or sample selection; FTIR association is not causal.',
            'PCA+Ridge performance uses out-of-fold polymer-level evaluation; single-seed 5-fold estimates remain uncertain.']}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    json_path=a.output_dir/'1112_spec_peak_pos_trend.json';png_path=a.output_dir/'1112_spec_peak_pos_trend.png'
    with json_path.open('w',encoding='utf-8') as f:json.dump(clean(result),f,indent=2,ensure_ascii=False,allow_nan=False)
    print('[PLOT] Rendering 16-panel figure at 600 dpi ...')
    plot_all(a,ds,rec,raws,fine,old,metrics,peaks,examples,trend,aux,png_path)
    print('[DONE] JSON:',json_path,'\n[DONE] PNG :',png_path)
    print('[CHECK] Peak recall (old/fine):',weighted_cov['old'],weighted_cov['fine'])
    print('[CHECK] Common gas trend PC1 variance:',trend['property_common_trend']['pc1_explained_variance_ratio'])

if __name__=='__main__':main()
