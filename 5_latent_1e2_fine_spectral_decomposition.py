#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5_latent 1e2: spectral feature content of fixed FTIR PCs (descriptive).
Primary: native spectra, per-Item medians, canonical-group-balanced correlations.
No property fitting, no 4_latent files. One JSON and one 600 dpi PNG.
"""
from __future__ import annotations
import argparse, hashlib, json, warnings
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks, peak_widths
from scipy.stats import rankdata
from scipy.integrate import trapezoid
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

NAME='5_latent_1e2_fine_spectral_decomposition'; DPI=600
PALETTE={'deep_teal':'#458A74','green':'#018B38','gold':'#D9A421','orange':'#F5A216','lime':'#57AF37','cyan':'#41B9C1','teal':'#008B8B','slate':'#4E5689','cornflower':'#6A8EC9','violet':'#652884','taupe':'#8A7355','clay':'#CC5B45','gray':'#848484','red':'#F42320','mauve':'#B46DA9'}
MODES=['Standardized','Centered']; INK=PALETTE['slate']; WAVE=r'Wavenumber (cm$^{-1}$)'
BANDS=[(650,900),(900,1200),(1200,1500),(1500,1800),(1800,2200),(2200,2500),(2500,2800),(2800,3100),(3100,3600),(3600,4000)]
BN=[f'{a}-{b}' for a,b in BANDS]
FEATURES=['Area','Height','Centroid','RMS width','Asymmetry','Peak count','Peak position','FWHM','Left area fraction']
SHAPE=FEATURES[2:]; EPS=1e-12

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def med(x,axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanmedian(x,axis=axis)
def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--input-1a',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'))
    p.add_argument('--input-1c',type=Path,default=Path('5_latent_1c_outputs/5_latent_1c_identity_direction.json'))
    p.add_argument('--input-1e1',type=Path,default=Path('5_latent_1e1_outputs/5_latent_1e1_direction_overlap.json'))
    p.add_argument('--input-dir',type=Path,help='Raw Bath root');p.add_argument('--out-dir',type=Path,default=Path('5_latent_1e2_outputs'))
    p.add_argument('--min-groups',type=int,default=20);p.add_argument('--min-group-coverage',type=float,default=.5)
    p.add_argument('--min-replicate-fraction',type=float,default=.5);p.add_argument('--n-pcs',type=int,default=30)
    p.add_argument('--bootstrap',type=int,default=200);p.add_argument('--seed',type=int,default=40)
    p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--centroid-only',action='store_true',help='Diagnostic only: interpolated 1a centroids instead of native spectra. Not equivalent to main run.')
    p.add_argument('--self-test',action='store_true');p.add_argument('--replot-json',type=Path)
    a=p.parse_args()
    if a.threads<1 or a.min_groups<8 or a.n_pcs<2 or a.bootstrap<1 or not 0<a.min_group_coverage<=1 or not 0<a.min_replicate_fraction<=1:p.error('Invalid parameters')
    return a

def read_inputs(a):
    j,c,e=map(load,[a.input_1a,a.input_1c,a.input_1e1]);s=j['source'];co=j['cohort']
    for z,name in [(j,'5_latent_1a_data_space_audit'),(c,'5_latent_1c_identity_direction'),(e,'5_latent_1e1_direction_overlap')]:
        if z['experiment']!=name or z['target']!=a.target:raise ValueError('Input experiment/target mismatch: '+name)
    if s['mode']!='fresh_from_original_sources' or s['historical_result_files_read'] or e['source']['historical_4_latent_outputs_read']:raise ValueError('Require fresh 5_latent inputs')
    if sha(a.input_1a)!=e['source']['1a']['sha256'] or sha(a.input_1c)!=e['source']['1c']['sha256'] or c['source']['sha256']!=sha(a.input_1a):raise ValueError('1a/1c/1e1 provenance mismatch; regenerate downstream JSON if an input changed')
    if j['parameters']['preprocess']!='raw':raise ValueError('Main spectral feature interpretation requires raw 1a signal preprocessing')
    ids=np.array(e['cohort']['item_ids'],str);allids=np.array(co['item_ids'],str);grid=np.array(j['FTIR_grid_cm1'],float)
    if ids.tolist()!=c['cohort']['repeat_item_ids'] or not np.array_equal(grid,np.array(e['FTIR_grid_cm1'])):raise ValueError('1c/1e1 cohort/grid mismatch')
    lookup={k:i for i,k in enumerate(allids)};ix=np.array([lookup[k] for k in ids]);cent=np.array(j['reconstructed_Item_blocks']['FTIR'],float)[ix]
    canon={str(r['Item']):r['canonical_psmiles'] for r in s['chain']['Item_audit']};groups=np.array([canon.get(k) or 'Item:'+k for k in ids],str)
    scores={};basis={}
    for mode in MODES:
        z=e['spaces'][mode];v=np.array(z['centroid_PCA_basis'],float);q=np.array(z['centroid_scores']['variance'],float);d=min(a.n_pcs,len(v));coord=z['coordinate'];zz=(cent-np.array(coord['mean_1c']))/np.array(coord['scale_1c']);zz[:,~np.array(coord['valid'],bool)]=0;zz-=zz.mean(0)
        if not np.allclose(zz@v[:d].T,q[:,:d],atol=1e-6,rtol=1e-6):raise ValueError('Saved PC scores do not align with 1a centroids')
        scores[mode]=q[:,:d];basis[mode]=v[:d]
    source={'1a':{'path':str(a.input_1a.resolve()),'sha256':sha(a.input_1a)},'1c':{'path':str(a.input_1c.resolve()),'sha256':sha(a.input_1c)},'1e1':{'path':str(a.input_1e1.resolve()),'sha256':sha(a.input_1e1)},'historical_4_latent_outputs_read':[],'duplicate_affected_centroids':e['cohort']['duplicate_affected_items']}
    if a.centroid_only:
        source['mode']='diagnostic_interpolated_centroids_only';rows=[(k,'centroid:'+k,grid,v) for k,v in zip(ids,cent)]
    else:
        roots=[a.input_dir] if a.input_dir else [Path(s['Bath_root']),Path('2_spec_stage1_reproduction'),Path('2_spec_stage0_preparation'),Path.cwd()]
        root=next((r.resolve() for r in roots if (r/'data/bath1709/Dataset.csv').is_file() and (r/'sources/ftir_prior/data').is_dir()),None)
        if root is None:raise FileNotFoundError('Native FTIR source missing; use --input-dir for original Bath root (not --centroid-only for scientific results)')
        for fn,key in [('Dataset.csv','Dataset_sha256'),('graphs.csv','graphs_sha256')]:
            if sha(root/'data/bath1709'/fn)!=s[key]:raise ValueError('Raw source changed: '+fn)
        smap=dict(zip(map(int,s['spectrum_ids']),allids[np.array(co['spectrum_to_Item_index'],int)]));rows=[]
        for sid in c['cohort']['distinct_spectrum_ids']:
            sid=int(sid);k=smap[sid]
            if k not in set(ids):raise ValueError('Spectrum not in 1e1 cohort')
            f=root/'sources/ftir_prior/data'/f'{sid}.csv'
            if sha(f)!=s['spectra_sha256'][str(sid)]:raise ValueError(f'Spectrum {sid} changed since 1a')
            v=np.loadtxt(f,delimiter=',');v=v[np.argsort(v[:,0]),:2]
            if not np.isfinite(v).all() or np.any(np.diff(v[:,0])<=0):raise ValueError(f'Invalid native spectrum {sid}')
            rows.append((k,str(sid),v[:,0],v[:,1]))
        source.update(mode='native_distinct_spectra',raw_root=str(root),verified_native_spectra=len(rows))
    return ids,groups,scores,basis,rows,source

def synthetic():
    rng=np.random.default_rng(40);grid=np.linspace(600,4100,701);ids=np.array([str(i) for i in range(60)]);rows=[];cent=[]
    for i,k in enumerate(ids):
        area=rng.uniform(.5,2);width=rng.uniform(12,45);pos=rng.uniform(1660,1740);vals=[]
        for r in range(3):
            y=.03+.00001*(grid-600)+area/width*20*np.exp(-.5*((grid-pos-rng.normal(0,1))/width)**2)+.4*np.exp(-.5*((grid-1100)/25)**2)+.3*np.exp(-.5*((grid-3300)/55)**2)+rng.normal(0,.002,len(grid));rows.append((k,f'{k}:{r}',grid,y));vals.append(y)
        cent.append(np.mean(vals,0))
    Z=np.array(cent);Z-=Z.mean(0);scores={};basis={}
    for m in MODES:
        x=Z/np.maximum(Z.std(0),EPS) if m=='Standardized' else Z;_,_,v=np.linalg.svd(x,full_matrices=False);basis[m]=v[:30];scores[m]=x@v[:30].T
    return ids,ids.copy(),scores,basis,rows,{'mode':'synthetic','historical_4_latent_outputs_read':[]}

def extract(w,y,lo,hi,baseline):
    # Never extrapolate; require full native window and at least 8 native points.
    out=np.full(len(FEATURES),np.nan);m=(w>=lo)&(w<=hi);x=w[m];v=y[m]
    if len(x)<8 or w[0]>lo or w[-1]<hi:return out,False,np.nan
    step=float(np.median(np.diff(x)))
    if step<=0 or np.max(np.diff(x))>max(3*step,.15*(hi-lo)):return out,False,step
    # Add actual interpolated band endpoints only after coverage checks.
    x=np.r_[lo,x[(x>lo)&(x<hi)],hi];v=np.interp(x,w,y)
    n=max(2,int(np.ceil(.1*len(x))))
    if baseline=='endpoint':
        xl,xr=np.median(x[:n]),np.median(x[-n:]);yl,yr=np.median(v[:n]),np.median(v[-n:]);base=yl+(yr-yl)*(x-xl)/(xr-xl)
    else:base=np.full_like(v,np.quantile(v,.1))
    raw=v-base;b=np.maximum(raw,0);height=float(b.max());area=float(trapezoid(b,x));out[:2]=area,height
    # MAD second difference is an approximate noise proxy, not instrument SNR.
    dd=np.diff(raw,n=2);noise=1.4826*np.median(np.abs(dd-np.median(dd)))/np.sqrt(6) if len(dd) else 0.
    peaks,props=find_peaks(b,prominence=max(.1*height,3*noise,EPS));out[5]=len(peaks)
    if height<=max(3*noise,EPS) or area<=EPS or not len(peaks):return out,True,step
    # Shape metrics use unit-area profile and do not change under global amplitude scaling.
    z=(x-lo)/(hi-lo);mu=trapezoid(z*b,x)/area;var=trapezoid((z-mu)**2*b,x)/area;sd=np.sqrt(max(var,0));out[2]=lo+mu*(hi-lo);out[3]=sd*(hi-lo)
    if sd>EPS:out[4]=trapezoid(((z-mu)/sd)**3*b,x)/area
    midpoint=(lo+hi)/2;left=x<midpoint;xx=np.r_[x[left],midpoint];bb=np.r_[b[left],np.interp(midpoint,x,b)];out[8]=trapezoid(bb,xx)/area
    p=int(peaks[np.argmax(props['prominences'])]);out[6]=x[p]
    # FWHM of dominant peak relative to corrected zero baseline, not half-prominence.
    half=b[p]/2;ll=np.flatnonzero(b[:p]<=half);rr=np.flatnonzero(b[p+1:]<=half)
    if len(ll) and len(rr):
        l=int(ll[-1]);r=int(p+1+rr[0]);xl=x[l]+(half-b[l])*(x[l+1]-x[l])/max(b[l+1]-b[l],EPS);xr=x[r-1]+(b[r-1]-half)*(x[r]-x[r-1])/max(b[r-1]-b[r],EPS);width=xr-xl
        if width>=3*step:out[7]=width
    return out,True,step

def features(ids,rows,a):
    arrays={};item={};counts={};native=[];step=[]
    for base in ['endpoint','quantile10']:
        F=[];C=[];S=[]
        for k,sid,w,y in rows:
            z=[extract(w,y,*band,base) for band in BANDS];F.append([v[0] for v in z]);C.append([v[1] for v in z]);S.append([v[2] for v in z])
        F=np.asarray(F);C=np.asarray(C);S=np.asarray(S);rg=np.array([r[0] for r in rows]);M=[];N=[]
        for k in ids:
            t=F[rg==k];n=np.isfinite(t).sum(0);v=med(t);v[n<max(1,int(np.ceil(len(t)*a.min_replicate_fraction)))]=np.nan;M.append(v);N.append(n)
        arrays[base]=F;item[base]=np.array(M);counts[base]=np.array(N)
        if base=='endpoint':native=C;step=S
    return arrays,item,counts,native,step

def group_means(x,groups,ug):
    ans=[]
    for g in ug:
        v=x[groups==g];n=np.isfinite(v).sum(0);ans.append(np.divide(np.nansum(v,axis=0),n,out=np.full(v.shape[1:],np.nan),where=n>0))
    return np.array(ans)

def corrcols(A,b):
    A=A-A.mean(0);b=b-b.mean();d=np.linalg.norm(A,axis=0)*np.linalg.norm(b);return np.divide(A.T@b,d,out=np.full(A.shape[1],np.nan),where=d>EPS)
def ranked(X):return rankdata(X,axis=0)
def residual(X,C):return X-C@np.linalg.lstsq(C,X,rcond=None)[0]

def associations(S,F,min_n,partial=True):
    # Arrays [PC, band, feature]. Each comparison uses its own observed groups.
    d=S.shape[1];nb,nf=F.shape[1:];R=np.full((d,nb,nf),np.nan);P=R.copy();A=R.copy();N=np.zeros((nb,nf),int);PN=N.copy()
    for b in range(nb):
        for f in range(nf):
            y=F[:,b,f];ok=np.isfinite(y);N[b,f]=ok.sum()
            if ok.sum()>=min_n and np.ptp(y[ok])>EPS:R[:,b,f]=corrcols(ranked(S[ok]),ranked(y[ok]))
            if f>=2:
                ok &= np.isfinite(F[:,b,:2]).all(1);PN[b,f]=ok.sum()
                if ok.sum()<min_n or np.ptp(y[ok])<=EPS:continue
                Z=ranked(S[ok]);Y=ranked(y[ok]);amp=ranked(F[ok,b,:2]);ra=corrcols(Z,amp[:,0]);rh=corrcols(Z,amp[:,1]);A[:,b,f]=np.maximum(np.abs(ra),np.abs(rh));R[:,b,f]=corrcols(Z,Y) # identical support for shape/amplitude contrast
                if partial:
                    C=np.column_stack([np.ones(ok.sum()),amp]);P[:,b,f]=corrcols(residual(Z,C),residual(Y,C))
    return {'rho':R,'partial_rho':P,'matched_amplitude_abs_rho':A,'n_groups':N,'partial_n_groups':PN}

def aggregate(x):return med(np.abs(x),axis=1)
def contrast(a):return med(np.abs(a['rho'][:,:,2:])-a['matched_amplitude_abs_rho'][:,:,2:],axis=1)

def audit(ids,groups,scores,basis,rows,source,a):
    F,M,C,native,step=features(ids,rows,a);ug=np.unique(groups);n=len(ug);min_n=max(a.min_groups,int(np.ceil(n*a.min_group_coverage)))
    G={k:group_means(v,groups,ug) for k,v in M.items()};S={m:group_means(v,groups,ug) for m,v in scores.items()};result={};panels={};rng=np.random.default_rng(a.seed)
    panels['a']={'bands':BN,'features':FEATURES,'item_valid_fraction':np.isfinite(M['endpoint']).mean(0),'group_valid_fraction':np.isfinite(G['endpoint']).mean(0),'native_full_window_fraction':np.mean(native,axis=0),'min_groups':min_n,'n_groups':n}
    ar=[];ns=[]
    for b in range(len(BANDS)):
        z=G['endpoint'][:,b,:2];ok=np.isfinite(z).all(1);ns.append(ok.sum());ar.append(corrcols(ranked(z[ok,:1]),ranked(z[ok,1]))[0] if ok.sum()>=min_n else np.nan)
    panels['b']={'bands':BN,'rho_area_height':ar,'n_groups':ns}
    # Paired canonical-group bootstrap, fixed descriptive PC axes; no refitting or inferential p-values.
    boots=rng.integers(0,n,size=(a.bootstrap,n));
    for i,m in enumerate(MODES):
        main=associations(S[m],G['endpoint'],min_n);alt=associations(S[m],G['quantile10'],min_n);r=main['rho'];p=main['partial_rho'];pcs=np.arange(1,len(r)+1);co=contrast(main)[:2];
        # Keep the exact original supported cells for bootstrap summaries; resampling may still lose variation.
        support=np.isfinite(r[:2,:,2:])&np.isfinite(main['matched_amplitude_abs_rho'][:2,:,2:]);bs=[]
        for ix in boots:
            # Coverage criterion frozen to original cohort; require >=8 sampled rows and nonconstant ranks.
            z=associations(S[m][ix,:2],G['endpoint'][ix],8,partial=False);delta=np.abs(z['rho'][:,:,2:])-z['matched_amplitude_abs_rho'][:,:,2:];delta[~support]=np.nan;bs.append(med(delta,axis=1))
        bs=np.array(bs)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);lo,hi=np.nanquantile(bs,[.025,.975],axis=0)
        result[m]={'primary':main,'alternative':alt,'bootstrap_contrast':bs,'bootstrap_indices':boots,'contrast_point':co}
        panels['cd'[i]]={'mode':m,'pcs':pcs,'features':FEATURES,'matrix':aggregate(r),'valid_band_counts':np.isfinite(r).sum(1)}
        panels['ef'[i]]={'mode':m,'pcs':pcs,'features':SHAPE,'matrix':aggregate(p[:,:,2:]),'valid_band_counts':np.isfinite(p[:,:,2:]).sum(1)}
        # Two band-specific maps per mode, PC1 and PC2 stacked vertically, preserve sign.
        panels['gh'[i]]={'mode':m,'bands':BN,'features':FEATURES,'pcs':[1,2],'rho':r[:2],'n_groups':main['n_groups'],'partial_n_groups':main['partial_n_groups']}
        x=r.flatten();y=alt['rho'].flatten();ok=np.isfinite(x)&np.isfinite(y)
        panels['ij'[i]]={'mode':m,'endpoint_rho':x[ok],'quantile10_rho':y[ok],'flat_indices':np.flatnonzero(ok),'tensor_shape':r.shape,'n_pairs':int(ok.sum()),'median_abs_change':float(np.median(np.abs(x[ok]-y[ok]))) if ok.any() else np.nan}
        panels['kl'[i]]={'mode':m,'pcs':[1,2],'features':SHAPE,'contrast':co,'low':lo,'high':hi,'bootstrap_valid_count':np.isfinite(bs).sum(0),'n_supported_bands':support.sum(1)}
        print(f'[1e2] {m}: {np.isfinite(r).sum()} supported correlations; {np.isfinite(p).sum()} partial correlations',flush=True)
    return {'experiment':NAME,'target':a.target,'source':source,'parameters':{'seed':a.seed,'bootstrap':a.bootstrap,'min_groups':min_n,'min_group_coverage':a.min_group_coverage,'min_replicate_fraction':a.min_replicate_fraction,'dpi':DPI,'font_requested':'Arial','n_pcs':a.n_pcs},'cohort':{'n_items':len(ids),'item_ids':ids,'canonical_groups':groups,'unique_groups':ug,'n_canonical_groups':n,'n_spectra':len(rows),'spectrum_ids':[r[1] for r in rows],'spectrum_item_ids':[r[0] for r in rows]},'bands_cm1':BANDS,'features':FEATURES,'feature_units':['signal*cm^-1','signal','cm^-1','cm^-1','dimensionless','count','cm^-1','cm^-1','fraction'],'native_full_window_mask':native,'native_median_step_cm1':step,'spectral_features':F,'item_features':M,'item_feature_valid_counts':C,'group_features':G,'pc_scores_item':scores,'pc_scores_group':S,'pc_basis':basis,'associations':result,'panel_data':panels,'plot_style':{'palette':PALETTE,'font':'Arial','dpi':DPI,'figsize':[19,13],'wavenumber_label':WAVE},'limitations':['Descriptive association in the same spectra used to derive PCs; no property labels or prediction, no independent learnability or causal claims.','PC axes frozen from 1e1; PCA sign arbitrary and nearby PCs can rotate. Bootstrap conditional on fixed axes and not an independent validation or multiple-testing-corrected interval.','Features are calculated on native positive-going signal with local baseline subtraction; no conversion to physical absorbance assumed. Area and height are relative signal proxies, not absolute concentrations.','Centroid/RMS width/asymmetry/left area fraction describe a unit-area band envelope, not necessarily a single vibration. Peak position/FWHM are for the dominant interior resolved peak; count is interior peaks only, and is not a scale-free shape measure near noise threshold.','Shape measures require a detected interior peak. FWHM requires both half-height crossings and width >= 3 native steps. No extrapolation for native features, no missing-value imputation.','Shape partial Spearman removes linear effects of area and height ranks, not every amplitude effect. Shape-versus-amplitude contrast uses matched observed canonical groups and the stronger of area/height, median across supported bands.','Local endpoint baseline is primary; 10th-percentile constant baseline sensitivity is not a reference truth. No narrow peak assignments.','Item medians over distinct spectra, then equal-weight canonical-group means; PCs describe original 1e1 Item centroids, which retain two exact duplicate spectra in affected Items.','No correction for multiple comparisons: all maps exploratory, not significance maps.'], 'methods':{'area':'trapezoidal integral of positive baseline-corrected signal','height':'maximum positive baseline-corrected signal','centroid':'unit-area first moment','RMS width':'unit-area standard deviation in cm^-1','Asymmetry':'unit-area standardized third moment (signed skewness)','Peak count':'interior peaks with prominence >= max(10% band height, 3*MAD noise proxy)','Peak position':'most prominent interior peak','FWHM':'dominant peak half-height above local baseline; both crossings required','Left area fraction':'fraction of corrected area below band midpoint','primary_baseline':'line between median of first and last 10% of native window points','alternative_baseline':'constant 10th percentile','coverage':'at least 8 native points and full window, >=50% valid replicates by default; no extrapolation; group support threshold fixed before comparison','bootstrap':'canonical-group resampling with replacement; fixed PC axes; 200 replicates by default; conditional percentile range'}}

def style(a):
    try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
    except ValueError:
        if not a.allow_font_fallback:raise RuntimeError('Arial unavailable; install Arial or use --allow-font-fallback for diagnostic only')
        font='DejaVu Sans';warnings.warn('Diagnostic font fallback: '+font)
    plt.rcParams.update({'font.family':font,'font.sans-serif':[font],'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold','mathtext.sf':font,'mathtext.default':'regular','axes.unicode_minus':False,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.titlecolor':INK,'font.size':10,'axes.titlesize':11,'legend.fontsize':8});return font

def draw(r,path):
    p=r['panel_data'];fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();cm=LinearSegmentedColormap.from_list('sequential',['white',PALETTE['cyan'],INK]);div=LinearSegmentedColormap.from_list('diverging',[PALETTE['teal'],'white',PALETTE['violet']]);cm.set_bad('#E8E8E8');div.set_bad('#E8E8E8')
    titles=['Native feature coverage','Area vs height','PC-feature association','PC-feature association','Shape after amplitude adjustment','Shape after amplitude adjustment','PC1/PC2: band detail','PC1/PC2: band detail','Baseline sensitivity','Baseline sensitivity','Shape vs amplitude contrast','Shape vs amplitude contrast']
    for i,t in enumerate(titles):
        k=chr(97+i);a=ax[i];a.set_title(f'({k}) {t}'+('\n'+p[k]['mode'] if 'mode' in p[k] else ''),loc='left',fontweight='bold');a.spines[['top','right']].set_visible(False);a.spines[['left','bottom']].set_color('#CCCCCC');a.set_axisbelow(True)
    z=p['a'];a=ax[0];im=a.imshow(np.array(z['group_valid_fraction'],float).T,vmin=0,vmax=1,cmap=cm,aspect='auto');a.set_xticks(range(len(z['bands'])),z['bands'],rotation=60,ha='right');a.set_yticks(range(len(z['features'])),z['features']);a.set_xlabel(WAVE);fig.colorbar(im,ax=a,shrink=.8,label='Valid group fraction')
    z=p['b'];a=ax[1];a.bar(range(len(z['bands'])),np.array(z['rho_area_height'],float),color=PALETTE['deep_teal']);a.set_xticks(range(len(z['bands'])),z['bands'],rotation=60,ha='right');a.set(xlabel=WAVE,ylabel='Spearman r',ylim=(-1,1));a.axhline(0,color=PALETTE['gray'],lw=.7)
    for i in range(2):
        for keys,off,label in [('cd',2,'Median abs. Spearman r'),('ef',4,'Median abs. partial r')]:
            z=p[keys[i]];a=ax[off+i];M=np.array(z['matrix'],float).T;im=a.imshow(M,vmin=0,vmax=1,cmap=cm,aspect='auto');ticks=np.unique(np.r_[0,np.arange(4,len(z['pcs']),5),len(z['pcs'])-1]);a.set_xticks(ticks,np.array(z['pcs'])[ticks]);a.set_yticks(range(len(z['features'])),z['features']);a.set_xlabel('PC index');fig.colorbar(im,ax=a,shrink=.8,label=label)
        z=p['gh'[i]];a=ax[6+i];M=np.array(z['rho'],float).transpose(0,2,1).reshape(2*len(z['features']),len(z['bands']));im=a.imshow(M,vmin=-1,vmax=1,cmap=div,aspect='auto');a.set_xticks(range(len(z['bands'])),z['bands'],rotation=60,ha='right');a.set_yticks(range(len(M)),[f'PC{pc} {f}' for pc in z['pcs'] for f in z['features']],fontsize=6);a.axhline(len(z['features'])-.5,color=INK,lw=1);a.set_xlabel(WAVE);fig.colorbar(im,ax=a,shrink=.8,label='Signed Spearman r')
        z=p['ij'[i]];a=ax[8+i];a.scatter(z['endpoint_rho'],z['quantile10_rho'],s=7,color=PALETTE['cyan'] if i==0 else PALETTE['clay'],alpha=.25,edgecolors='none');a.plot([-1,1],[-1,1],ls='--',color=PALETTE['gray'],lw=1);a.set(xlim=(-1,1),ylim=(-1,1),xlabel='Endpoint baseline r',ylabel='10th percentile baseline r');d=z['median_abs_change'];a.text(.04,.94,f"n = {z['n_pairs']}\nMedian |change| = {d:.2f}" if d is not None else 'No supported pairs',transform=a.transAxes,va='top',fontsize=8)
        z=p['kl'[i]];a=ax[10+i];v=np.array(z['contrast'],float);lo=np.array(z['low'],float);hi=np.array(z['high'],float);x=np.arange(len(z['features']));
        for k,col in enumerate([PALETTE['gold'],PALETTE['violet']]):
            xx=x+(-.17 if k==0 else .17);a.scatter(xx,v[k],color=col,s=25,label=f'PC{k+1}',zorder=3);a.vlines(xx,lo[k],hi[k],color=col,lw=1.3)
        a.axhline(0,color=PALETTE['gray'],ls='--',lw=.8);a.set_xticks(x,z['features'],rotation=50,ha='right');a.set(ylabel='|Shape r| - max |Amplitude r|',ylim=(-1.04,1.04));a.legend(frameon=False);a.grid(axis='y',alpha=.15,color=PALETTE['gray'])
    label='native spectra' if r['source']['mode']=='native_distinct_spectra' else r['source']['mode'];fig.suptitle(f"5_latent | Stage 1e2: Fine spectral information | {r['cohort']['n_items']} Items | {label}",fontsize=16,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)

def main():
    a=parse();font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png');jp=a.out_dir/(NAME+'.json')
    if a.replot_json:
        r=load(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Not a 1e2 JSON')
        draw(r,png);print(png);return
    with threadpool_limits(limits=a.threads):
        d=synthetic() if a.self_test else read_inputs(a);r=audit(*d,a)
    r['parameters']['font_actual']=font;r=clean(r);jp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');draw(r,png);print(jp);print(png)
if __name__=='__main__':main()
