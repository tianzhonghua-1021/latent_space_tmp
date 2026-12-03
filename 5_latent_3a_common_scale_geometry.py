#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3a: six matched Item-level PCA geometries on a common 3D distance scale.
Run from polybench2026. Reuse fresh 1a blocks; extract native fine FTIR as in 1e2.
No 4_latent outputs, property fitting, conformer generation or encoder inference.
PNG: six 3D observation panels + expanded 2D numeric analysis panels.
HTML: continuous CO2-colored 3D surfaces with dense axis grids and persistent axis info.
"""
from __future__ import annotations
import argparse, hashlib, json, warnings
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from scipy.integrate import trapezoid
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec

NAME='5_latent_3a_common_scale_geometry'; DPI=600; EPS=1e-12; LIMIT=10_000_000
SPACES=['FTIR full','FTIR fine_core','FTIR fine_full','RDKit','Polymer','Chain']
SHORT={'FTIR full':'FTIR full','FTIR fine_core':'Fine core','FTIR fine_full':'Fine full','RDKit':'RDKit','Polymer':'Polymer','Chain':'Chain'}
PALETTE={'deep_teal':'#458A74','green':'#018B38','gold':'#D9A421','orange':'#F5A216','lime':'#57AF37','cyan':'#41B9C1','teal':'#008B8B','slate':'#4E5689','cornflower':'#6A8EC9','violet':'#652884','taupe':'#8A7355','clay':'#CC5B45','gray':'#848484','red':'#F42320','mauve':'#B46DA9'}
SCALE=[PALETTE[k] for k in ['cornflower','cyan','lime','gold','orange','clay','violet']]
BANDS=[(650,900),(900,1200),(1200,1500),(1500,1800),(1800,2200),(2200,2500),(2500,2800),(2800,3100),(3100,3600),(3600,4000)]
FEATURES=['Area','Height','Centroid','RMS width','Asymmetry','Peak count','Peak position','FWHM','Left area fraction']
CORE=['Area','Height','Centroid','Left area fraction','RMS width','Asymmetry']
FULL=CORE+['FWHM','Peak position','Peak count']
EXTRACT_SOURCE_SHA='6dcec0440d024302a9b5bf240298cd591c39a8a2cee3ba02e0063444f3000c19'


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,Path):return str(x)
    if isinstance(x,(np.bool_,bool)):return bool(x)
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--input-1a','--input-json',dest='input_1a',type=Path)
    p.add_argument('--input-dir',type=Path,help='Bath root containing data/bath1709 and sources/ftir_prior/data')
    p.add_argument('--out-dir',type=Path)
    p.add_argument('--target',choices=['CO2'],default='CO2')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--fine-column-coverage',type=float,default=.5)
    p.add_argument('--fine-row-coverage',type=float,default=.5)
    p.add_argument('--min-replicate-fraction',type=float,default=.5)
    p.add_argument('--min-items',type=int,default=20)
    p.add_argument('--preprocess',choices=['standardized','centered'],default='standardized')
    p.add_argument('--baseline',choices=['endpoint','quantile10'],default='endpoint')
    p.add_argument('--knn',type=int,default=5)
    p.add_argument('--allow-font-fallback',action='store_true')
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--replot-json',type=Path)
    a=p.parse_args();a.root=a.root.resolve()
    vals=[a.fine_column_coverage,a.fine_row_coverage,a.min_replicate_fraction]
    if a.threads<1 or a.min_items<5 or a.knn<1 or not all(0<v<=1 for v in vals):p.error('Invalid coverage, min-items, knn or threads')
    a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json'
    a.out_dir=a.out_dir or a.root/('5_latent_3a_self_test_outputs' if a.self_test else '5_latent_3a_outputs')
    return a


def extract(w,y,lo,hi,baseline):
    out=np.full(len(FEATURES),np.nan);m=(w>=lo)&(w<=hi);x=w[m];v=y[m]
    if len(x)<8 or w[0]>lo or w[-1]<hi:return out,False,np.nan
    step=float(np.median(np.diff(x)))
    if step<=0 or np.max(np.diff(x))>max(3*step,.15*(hi-lo)):return out,False,step
    x=np.r_[lo,x[(x>lo)&(x<hi)],hi];v=np.interp(x,w,y)
    n=max(2,int(np.ceil(.1*len(x))))
    if baseline=='endpoint':
        xl,xr=np.median(x[:n]),np.median(x[-n:]);yl,yr=np.median(v[:n]),np.median(v[-n:]);base=yl+(yr-yl)*(x-xl)/(xr-xl)
    else:
        base=np.full_like(v,np.quantile(v,.1))
    raw=v-base;b=np.maximum(raw,0);height=float(b.max());area=float(trapezoid(b,x));out[:2]=area,height
    dd=np.diff(raw,n=2);noise=1.4826*np.median(np.abs(dd-np.median(dd)))/np.sqrt(6) if len(dd) else 0.
    peaks,props=find_peaks(b,prominence=max(.1*height,3*noise,EPS));out[5]=len(peaks)
    if height<=max(3*noise,EPS) or area<=EPS or not len(peaks):return out,True,step
    z=(x-lo)/(hi-lo);mu=trapezoid(z*b,x)/area;var=trapezoid((z-mu)**2*b,x)/area;sd=np.sqrt(max(var,0));out[2]=lo+mu*(hi-lo);out[3]=sd*(hi-lo)
    if sd>EPS:out[4]=trapezoid(((z-mu)/sd)**3*b,x)/area
    midpoint=(lo+hi)/2;left=x<midpoint;xx=np.r_[x[left],midpoint];bb=np.r_[b[left],np.interp(midpoint,x,b)];out[8]=trapezoid(bb,xx)/area
    p=int(peaks[np.argmax(props['prominences'])]);out[6]=x[p]
    half=b[p]/2;ll=np.flatnonzero(b[:p]<=half);rr=np.flatnonzero(b[p+1:]<=half)
    if len(ll) and len(rr):
        l=int(ll[-1]);r=int(p+1+rr[0]);xl=x[l]+(half-b[l])*(x[l+1]-x[l])/max(b[l+1]-b[l],EPS);xr=x[r-1]+(b[r-1]-half)*(x[r]-x[r-1])/max(b[r-1]-b[r],EPS);width=xr-xl
        if width>=3*step:out[7]=width
    return out,True,step


def load(a):
    j=json.loads(a.input_1a.read_text(encoding='utf-8-sig'));s=j['source'];c=j['cohort']
    if j['experiment']!='5_latent_1a_data_space_audit' or j['target']!=a.target or s['mode']!='fresh_from_original_sources' or s['historical_result_files_read']!=[]:raise ValueError('Require fresh 5_latent 1a JSON')
    if j['parameters']['preprocess']!='raw':raise ValueError('3a requires raw-signal 1a input for comparison with native fine FTIR')
    ids=np.array(c['item_ids'],str);ix=np.array(c['common_indices'],int);y=np.array(c['actual_log10_barrer'],float)
    if len(set(ids))!=len(ids) or len(set(ix))!=len(ix) or np.any((ix<0)|(ix>=len(ids))) or ids[ix].tolist()!=c['common_item_ids'] or y.shape!=(len(ids),) or not np.isfinite(y[ix]).all():raise ValueError('Invalid 1a Item/target alignment')
    A={};names={};grid=np.array(j['FTIR_grid_cm1'],float)
    names['FTIR full']=[f'{v:.8g}' for v in grid]
    names['RDKit']=s['RDKit_names']
    names['Chain']=s['chain']['geometry_names']+s['chain']['topology_names']
    for k in ['FTIR','RDKit','Polymer','Chain']:
        v=np.array(j['reconstructed_Item_blocks'][k],float)
        if v.shape!=(len(ids),j['coverage'][k]['raw_dim']) or np.isinf(v).any():raise ValueError('Invalid block: '+k)
        A['FTIR full' if k=='FTIR' else k]=v[ix]
    names['Polymer']=[f'emb_{i}' for i in range(A['Polymer'].shape[1])]
    if any(len(names[k])!=v.shape[1] for k,v in A.items()):raise ValueError('Feature name mismatch')
    roots=[a.input_dir] if a.input_dir else [a.root/'2_spec_stage1_reproduction',Path(s['Bath_root']),a.root/'2_spec_stage0_preparation',a.root]
    base=next((r.resolve() for r in roots if (r/'data/bath1709/Dataset.csv').is_file() and (r/'data/bath1709/graphs.csv').is_file() and (r/'sources/ftir_prior/data').is_dir()),None)
    if base is None:raise FileNotFoundError('Original Bath data not found; use --input-dir')
    for fn,key in [('Dataset.csv','Dataset_sha256'),('graphs.csv','graphs_sha256')]:
        if sha(base/'data/bath1709'/fn)!=s[key]:raise ValueError('Source changed since 1a: '+fn)
    sid=np.array(s['spectrum_ids'],int);inv=np.array(c['spectrum_to_Item_index'],int)
    if inv.shape!=sid.shape or np.any((inv<0)|(inv>=len(ids))):raise ValueError('Invalid spectrum mapping')
    rows=[];seen=set();seen_sid={};duplicates=[];counts={k:0 for k in ids[ix]}
    for si,ii in zip(sid,inv):
        k=ids[ii]
        if k not in counts:continue
        if si in seen_sid and seen_sid[si]!=k:raise ValueError(f'Spectrum ID {si} maps to multiple Items')
        seen_sid[si]=k
        f=base/'sources/ftir_prior/data'/f'{si}.csv';digest=sha(f)
        if digest!=s['spectra_sha256'][str(si)]:raise ValueError(f'Native spectrum {si} changed since 1a')
        v=np.loadtxt(f,delimiter=',',ndmin=2)
        if v.shape[1]<2:raise ValueError(f'Invalid native spectrum {si}')
        v=v[np.argsort(v[:,0]),:2]
        if not np.isfinite(v).all() or np.any(np.diff(v[:,0])<=0):raise ValueError(f'Invalid native grid {si}')
        key=(k,hashlib.sha256(np.where(v==0,0.,v).astype('<f8').tobytes()).hexdigest())
        if key in seen:duplicates.append({'Item':k,'spectrum_id':int(si)});continue
        seen.add(key);counts[k]+=1;rows.append((k,int(si),v[:,0].astype(float),v[:,1].astype(float)))
    canon={str(r['Item']):r['canonical_psmiles'] for r in s['chain']['Item_audit']}
    groups=np.array([canon.get(k) or 'Item:'+k for k in ids[ix]],str)
    source={'mode':'fresh_from_original_sources','input_1a':{'path':str(a.input_1a.resolve()),'sha256':sha(a.input_1a)},'Bath_root':str(base),'historical_result_files_read':[],'native_ftir_duplicates_skipped':duplicates,'native_ftir_distinct_counts_per_Item':counts,'native_extractor_reference':'5_latent_1e2_fine_spectral_decomposition.py | extract() logic reproduced exactly','native_extractor_source_sha256':EXTRACT_SOURCE_SHA}
    return ids[ix],y[ix],groups,A,names,rows,float(j['parameters']['min_column_coverage']),source


def fine_blocks(ids,rows,a):
    F=np.array([[extract(w,y,*b,a.baseline)[0] for b in BANDS] for k,s,w,y in rows]);ri=np.array([r[0] for r in rows]);M=[];N=[]
    for k in ids:
        v=F[ri==k]
        if not len(v):raise ValueError('Missing native spectra for '+k)
        n=np.isfinite(v).sum(0)
        with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);m=np.nanmedian(v,axis=0)
        m[n<max(1,int(np.ceil(len(v)*a.min_replicate_fraction)))]=np.nan;M.append(m);N.append(n)
    M=np.array(M);N=np.array(N);out={};names={}
    for k,fs in [('FTIR fine_core',CORE),('FTIR fine_full',FULL)]:
        idx=[FEATURES.index(f) for f in fs];out[k]=M[:,:,idx].reshape(len(ids),-1);names[k]=[f'{lo}-{hi} | {f}' for lo,hi in BANDS for f in fs]
    return out,names,M,N


def stats(x):
    x=np.asarray(x,float);return dict(min=x.min(),q25=np.quantile(x,.25),median=np.median(x),q75=np.quantile(x,.75),max=x.max(),mean=x.mean())


def geometry(A,names,coverage,mode,fixed=None):
    finite=np.isfinite(A);idx=np.flatnonzero(finite.mean(0)>=coverage) if fixed is None else np.asarray(fixed,int)
    if not len(idx):raise ValueError('No supported features')
    idx=idx[finite[:,idx].any(0)];B=A[:,idx];med=np.nanmedian(B,0);missing=~np.isfinite(B);B=np.where(missing,med,B);sd=B.std(0)
    keep=sd>1e-8*np.maximum(1.,np.abs(B).max(0));idx=idx[keep];B=B[:,keep];med=med[keep];sd=sd[keep];mu=B.mean(0);sc=sd if mode=='standardized' else np.ones(len(sd))
    if len(idx)<3:raise ValueError('Fewer than 3 varying features')
    Z=(B-mu)/sc;u,s,vt=np.linalg.svd(Z,full_matrices=False);rank=int((s>s[0]*max(Z.shape)*np.finfo(float).eps).sum())
    if rank<3:raise ValueError('Numerical rank below 3')
    V=vt[:3].copy();sign=np.sign(V[np.arange(3),np.argmax(abs(V),1)]);sign[sign==0]=1;V*=sign[:,None];P=Z@V.T
    d=pdist(P);h=pdist(Z);m=float(np.median(d));mh=float(np.median(h))
    if min(m,mh)<=EPS:raise ValueError('Zero median pairwise distance')
    q=P/m;dn=d/m;hn=h/mh;f=s*s/np.sum(s*s)
    hi=squareform(h);lo=squareform(d);np.fill_diagonal(hi,np.inf);np.fill_diagonal(lo,np.inf)
    nh=np.isclose(hi,hi.min(1)[:,None],rtol=1e-10,atol=EPS);nl=np.isclose(lo,lo.min(1)[:,None],rtol=1e-10,atol=EPS)
    radius=np.linalg.norm(q,axis=1)
    return {'raw_dim':A.shape[1],'retained_dim':len(idx),'retained_indices':idx,'retained_features':[names[i] for i in idx],'retained_column_coverage':finite[:,idx].mean(0),'imputed_fraction':missing[:,keep].mean(),'item_imputed_fraction':missing[:,keep].mean(1),'imputation_medians':med,'center':mu,'scale':sc,'PCA_loadings':V,'rank':rank,'explained_variance_ratio':f[:3],'cumulative_3PC_variance':f[:3].sum(),'PCA_scores_unscaled':P,'coordinates':q,'median_3D_distance_before_scaling':m,'median_HD_distance_before_scaling':mh,'pairwise_3D_normalized':dn,'pairwise_HD_normalized':hn,'distance_3D_summary':stats(dn),'distance_HD_summary':stats(hn),'distance_spearman_HD_vs_3D':spearmanr(h,d).statistic,'normalized_distance_RMSE':np.sqrt(np.mean((dn-hn)**2)),'nearest_neighbor_overlap_fraction':np.mean((nh&nl).any(1)),'zero_distance_pairs_HD':int((h<=EPS).sum()),'zero_distance_pairs_3D':int((d<=EPS).sum()),'radius_summary':stats(radius)}


def co2_metrics(q,y,knn):
    q=np.asarray(q,float);y=np.asarray(y,float);dist=squareform(pdist(q));delta=squareform(pdist(y[:,None],metric='euclidean'))
    np.fill_diagonal(dist,np.inf);k=min(knn,max(1,len(y)-1));nn=np.argsort(dist,1)[:,:k]
    local_mean=y[nn].mean(1);local_med=np.median(y[nn],1)
    X=np.c_[np.ones(len(y)),q];beta,*_=np.linalg.lstsq(X,y,rcond=None);pred=X@beta
    ss=np.sum((y-y.mean())**2);r2=max(0.,1-np.sum((y-pred)**2)/ss) if ss>EPS else 0.
    pc_rho=[spearmanr(q[:,i],y).statistic for i in range(3)]
    return {'linear_R2_3D':float(r2),'distance_to_CO2_diff_rho':float(spearmanr(pdist(q),pdist(y[:,None])).statistic),'local_neighbor_MAE':float(np.mean(np.abs(y-local_mean))),'local_neighbor_medAE':float(np.median(np.abs(y-local_med))),'pc_co2_spearman':pc_rho,'max_abs_PC_spearman':float(np.nanmax(np.abs(pc_rho))),'mean_abs_PC_spearman':float(np.nanmean(np.abs(pc_rho))),'knn':int(k)}


def summarise(panels,knn):
    keys=list(panels.keys());spaces=[panels[k]['space'] for k in keys];n=len(keys)
    align=np.eye(n);knn_overlap=np.eye(n);hd_align=np.eye(n)
    coords=[np.asarray(panels[k]['coordinates'],float) for k in keys]
    for i in range(n):
        Di=squareform(pdist(coords[i]));np.fill_diagonal(Di,np.inf);k=min(knn,max(1,Di.shape[0]-1));Ni=np.argsort(Di,1)[:,:k]
        for j in range(i+1,n):
            align[i,j]=align[j,i]=float(spearmanr(panels[keys[i]]['pairwise_3D_normalized'],panels[keys[j]]['pairwise_3D_normalized']).statistic)
            hd_align[i,j]=hd_align[j,i]=float(spearmanr(panels[keys[i]]['pairwise_HD_normalized'],panels[keys[j]]['pairwise_HD_normalized']).statistic)
            Dj=squareform(pdist(coords[j]));np.fill_diagonal(Dj,np.inf);Nj=np.argsort(Dj,1)[:,:k]
            ov=np.mean([len(set(Ni[r]).intersection(Nj[r]))/k for r in range(len(Ni))])
            knn_overlap[i,j]=knn_overlap[j,i]=float(ov)
    mean_align=(align.sum(1)-1)/(n-1)
    hd_fidelity=np.array([panels[k]['distance_spearman_HD_vs_3D'] for k in keys],float)
    var3=np.array([panels[k]['cumulative_3PC_variance'] for k in keys],float)
    rmse=np.array([panels[k]['normalized_distance_RMSE'] for k in keys],float)
    radius95=np.array([panels[k]['radius_summary']['q75'] for k in keys],float)
    co2={panels[k]['space']:co2_metrics(panels[k]['coordinates'],panels[k]['CO2_log10_barrer'],knn) for k in keys}
    co2_matrix=np.array([[co2[s]['linear_R2_3D'],co2[s]['distance_to_CO2_diff_rho'],co2[s]['max_abs_PC_spearman'],co2[s]['local_neighbor_MAE']] for s in spaces],float)
    pc_co2=np.array([co2[s]['pc_co2_spearman'] for s in spaces],float)
    return {'space_order':spaces,'space_short_labels':[SHORT[s] for s in spaces],'pairwise_alignment_spearman':align,'pairwise_hd_alignment_spearman':hd_align,'pairwise_knn_overlap':knn_overlap,'mean_cross_space_alignment':mean_align,'hd_to_3d_fidelity':hd_fidelity,'cumulative_3PC_variance':var3,'distance_rmse':rmse,'radius_q75':radius95,'co2_relationship_metrics':co2,'co2_metric_matrix':co2_matrix,'co2_metric_names':['3D linear R2','dist-CO2 diff rho','max |PC-CO2 rho|',f'{knn}NN local MAE'],'co2_metric_higher_better':[True,True,True,False],'pc_co2_spearman_matrix':pc_co2}


def audit(data,a):
    ids,y,groups,A,names,rows,col,source=data;F,fn,M,N=fine_blocks(ids,rows,a);A.update(F);names.update(fn)
    fixed={k:np.flatnonzero(np.isfinite(F[k]).mean(0)>=a.fine_column_coverage) for k in F}
    if any(len(v)<3 for v in fixed.values()):raise ValueError('Insufficient fine columns; inspect native coverage')
    cov={k:np.isfinite(F[k][:,fixed[k]]).mean(1) for k in F};mask=np.logical_and.reduce([v>=a.fine_row_coverage for v in cov.values()]);ii=np.flatnonzero(mask)
    if len(ii)<a.min_items:raise ValueError(f'Only {len(ii)}/{len(ids)} Items pass fine coverage; inspect thresholds explicitly (no automatic relaxation)')
    for k in fixed:
        fixed[k]=fixed[k][np.isfinite(F[k][ii][:,fixed[k]]).mean(0)>=a.fine_column_coverage]
        if len(fixed[k])<3:raise ValueError('Insufficient matched fine columns: '+k)
    while True:
        ok=np.ones(len(ii),bool)
        for k in fixed:
            if len(fixed[k])<3:raise ValueError('Insufficient final fine columns: '+k)
            ok &= np.isfinite(F[k][ii][:,fixed[k]]).mean(1)>=a.fine_row_coverage
        if ok.all():break
        ii=ii[ok]
        if len(ii)<a.min_items:raise ValueError(f'Only {len(ii)} Items after final fine coverage filtering')
        for k in fixed:fixed[k]=fixed[k][np.isfinite(F[k][ii][:,fixed[k]]).mean(0)>=a.fine_column_coverage]
    panels={}
    for i,k in enumerate(SPACES):
        p=geometry(A[k][ii],names[k],col,a.preprocess,fixed.get(k));p.update(space=k,item_ids=ids[ii],CO2_log10_barrer=y[ii]);panels[chr(97+i)]=p
        print(f'[3a] {k}: {len(ii)} Items | {p["retained_dim"]}/{p["raw_dim"]} features | 3PC variance={p["cumulative_3PC_variance"]:.3f} | HD/3D rho={p["distance_spearman_HD_vs_3D"]:.3f}',flush=True)
    lim=1.08*max(np.max(abs(np.asarray(v['coordinates'],float))) for v in panels.values());vmin=float(y[ii].min());vmax=float(y[ii].max());vmax=vmax if vmax>vmin else vmin+1
    summary=summarise(panels,a.knn)
    return {'experiment':NAME,'target':a.target,'source':source,'parameters':{'preprocess':a.preprocess,'baseline':a.baseline,'fine_column_coverage':a.fine_column_coverage,'fine_row_coverage':a.fine_row_coverage,'min_replicate_fraction':a.min_replicate_fraction,'1a_column_coverage':col,'min_items':a.min_items,'threads':a.threads,'knn':a.knn},'cohort':{'initial_1a_common_item_ids':ids,'item_ids':ids[ii],'canonical_groups':groups[ii],'CO2_log10_barrer':y[ii],'n_items':len(ii),'n_canonical_groups':len(set(groups[ii])),'excluded_item_ids':[ids[t] for t in range(len(ids)) if t not in set(ii.tolist())],'initial_fine_row_coverage':cov},'fine_audit':{'bands_cm1':BANDS,'features':FEATURES,'core_features':CORE,'full_features':FULL,'Item_features_matched':M[ii],'Item_feature_valid_counts_matched':N[ii],'initial_column_coverage':{k:np.isfinite(v).mean(0) for k,v in F.items()},'final_supported_column_indices':fixed},'panel_data':panels,'summary_data':summary,'plot_style':{'font':'Arial','dpi':DPI,'figsize':[17,25],'color_scale':SCALE,'color_limits':[vmin,vmax],'axis_limits':[-lim,lim],'elev':22,'azim':-58,'point_size':14,'alpha':.88},'pairwise_order':'scipy.spatial.distance.pdist condensed order, i<j in cohort.item_ids order','limitations':['Descriptive PCA on the matched cohort; no prediction or causality. CO2 labels used only for cohort selection and coloring.','Independent PCA directions are not aligned; compare relative geometry, not PC axes across spaces.','Median scaling removes absolute global size differences. HD distances use the same filtered/imputed preprocessing as PCA, not unprocessed heterogeneous units.','Fine coverage thresholds are explicit 3a design defaults; median imputation may affect geometry.','1a full FTIR centroid uses the 1a interpolated grid. Fine features use native windows without extrapolation.','HTML surfaces are alpha-shape meshes of the scaled 3D point cloud, vertex-colored by CO2; they are continuous surfaces rather than volumetric interpolation.']}


def style(a):
    try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
    except ValueError:
        if not a.allow_font_fallback:raise RuntimeError('Arial unavailable; install Arial or pass --allow-font-fallback for diagnostics')
        font='DejaVu Sans';warnings.warn('Diagnostic font fallback: '+font)
    plt.rcParams.update({'font.family':font,'font.sans-serif':[font],'mathtext.fontset':'custom','mathtext.rm':font,'mathtext.it':font+':italic','mathtext.bf':font+':bold','mathtext.default':'regular','axes.unicode_minus':False,'font.size':10,'text.color':PALETTE['slate'],'axes.labelcolor':PALETTE['slate'],'axes.titlecolor':PALETTE['slate'],'xtick.color':PALETTE['slate'],'ytick.color':PALETTE['slate']})
    return font


def _mesh_alpha(q):
    D=squareform(pdist(q));np.fill_diagonal(D,np.inf)
    if len(q)<=4:return 0.0
    return float(max(np.median(np.sort(D,1)[:,min(4,D.shape[1]-1)])*1.8,0.4))


def _rank_matrix_display(m,good_mask):
    m=np.asarray(m,float);d=np.zeros_like(m)
    for j in range(m.shape[1]):
        col=m[:,j];lo,hi=np.nanmin(col),np.nanmax(col)
        if hi-lo<EPS:d[:,j]=0.5
        else:
            z=(col-lo)/(hi-lo)
            d[:,j]=z if good_mask[j] else 1-z
    return d


def draw(r,png,html):
    from matplotlib.cm import ScalarMappable
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    p=r['panel_data'];s=r['summary_data'];st=r['plot_style'];lim=st['axis_limits'];vmin,vmax=st['color_limits']
    cmap=LinearSegmentedColormap.from_list('property',st['color_scale']);norm=Normalize(vmin,vmax)

    fig=plt.figure(figsize=st['figsize'])
    gs=GridSpec(5,3,figure=fig,height_ratios=[1.15,1.15,0.9,0.9,0.9],hspace=0.38,wspace=0.28)
    axes3d=[fig.add_subplot(gs[i//3,i%3],projection='3d') for i in range(6)]
    ax_hm=fig.add_subplot(gs[2,0]);ax_hm2=fig.add_subplot(gs[2,1]);ax_var=fig.add_subplot(gs[2,2])
    ax_bar=fig.add_subplot(gs[3,0]);ax_pc=fig.add_subplot(gs[3,1]);ax_co2=fig.add_subplot(gs[3,2])
    ax_sc=fig.add_subplot(gs[4,0]);ax_knn=fig.add_subplot(gs[4,1]);ax_rmse=fig.add_subplot(gs[4,2])
    labels=[f'({k}) {SHORT[v["space"]]}' for k,v in p.items()]

    for i,(k,v) in enumerate(p.items()):
        q=np.asarray(v['coordinates']);y=np.asarray(v['CO2_log10_barrer']);a=axes3d[i];f=np.array(v['explained_variance_ratio'])*100
        a.scatter(q[:,0],q[:,1],q[:,2],c=y,cmap=cmap,norm=norm,s=st['point_size'],alpha=st['alpha'],edgecolors='white',linewidths=.25,depthshade=False)
        a.set(xlim=lim,ylim=lim,zlim=lim,xlabel=f'PC1 ({f[0]:.1f}%)',ylabel=f'PC2 ({f[1]:.1f}%)',zlabel=f'PC3 ({f[2]:.1f}%)')
        a.set_box_aspect((1,1,1));a.view_init(elev=st['elev'],azim=st['azim']);a.tick_params(labelsize=7,pad=1)
        for axis in [a.xaxis,a.yaxis,a.zaxis]:
            axis.pane.set_facecolor((.98,.98,.98,1));axis.pane.set_edgecolor('#D8D8D8')
            axis._axinfo['grid'].update(color='#C8CDD8',linewidth=.55,linestyle='-')
        a.set_title(labels[i]+f'\n3PC={100*v["cumulative_3PC_variance"]:.1f}% | HD-3D rho={v["distance_spearman_HD_vs_3D"]:.2f}',fontsize=9.4,fontweight='bold')

    hm=np.asarray(s['pairwise_alignment_spearman'],float)
    im=ax_hm.imshow(hm,vmin=max(-1,np.nanmin(hm)),vmax=1,cmap='viridis')
    ax_hm.set_xticks(range(len(s['space_short_labels'])),s['space_short_labels'],rotation=45,ha='right')
    ax_hm.set_yticks(range(len(s['space_short_labels'])),s['space_short_labels'])
    ax_hm.set_title('3D cross-space geometry alignment\nSpearman rho of scaled 3D distances',fontsize=10,fontweight='bold')
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):ax_hm.text(j,i,f'{hm[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if hm[i,j]<0.55 else 'black')
    fig.colorbar(im,ax=ax_hm,fraction=.046,pad=.04)

    hm2=np.asarray(s['pairwise_knn_overlap'],float)
    imk=ax_hm2.imshow(hm2,vmin=0,vmax=1,cmap='cividis')
    ax_hm2.set_xticks(range(len(s['space_short_labels'])),s['space_short_labels'],rotation=45,ha='right')
    ax_hm2.set_yticks(range(len(s['space_short_labels'])),s['space_short_labels'])
    ax_hm2.set_title(f'Local agreement: {r["parameters"]["knn"]}-NN overlap',fontsize=10,fontweight='bold')
    for i in range(hm2.shape[0]):
        for j in range(hm2.shape[1]):ax_hm2.text(j,i,f'{hm2[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if hm2[i,j]<0.52 else 'black')
    fig.colorbar(imk,ax=ax_hm2,fraction=.046,pad=.04)

    x=np.arange(len(s['space_short_labels']))
    ax_var.bar(x-0.18,100*np.asarray(s['cumulative_3PC_variance']),width=0.36,color=PALETTE['cyan'],label='3PC variance (%)')
    ax_var.bar(x+0.18,np.asarray(s['hd_to_3d_fidelity']),width=0.36,color=PALETTE['orange'],label='HD->3D rho')
    ax_var.set_xticks(x,s['space_short_labels'],rotation=45,ha='right')
    ax_var.set_title('3D representativeness of each space',fontsize=10,fontweight='bold')
    ax_var.legend(fontsize=7,frameon=False,loc='upper right');ax_var.grid(axis='y',alpha=.25)

    ax_bar.bar(x-0.18,s['mean_cross_space_alignment'],width=0.36,color=PALETTE['deep_teal'],label='Mean cross-space align.')
    ax_bar.bar(x+0.18,s['distance_rmse'],width=0.36,color=PALETTE['clay'],label='3D-vs-HD RMSE')
    ax_bar.set_xticks(x,s['space_short_labels'],rotation=45,ha='right')
    ax_bar.set_title('Global alignment vs internal distortion',fontsize=10,fontweight='bold')
    ax_bar.legend(fontsize=7,frameon=False);ax_bar.grid(axis='y',alpha=.25)

    pc=np.asarray(s['pc_co2_spearman_matrix'],float)
    bw=0.24
    ax_pc.bar(x-bw,np.abs(pc[:,0]),width=bw,color=PALETTE['cornflower'],label='|PC1-CO2|')
    ax_pc.bar(x,np.abs(pc[:,1]),width=bw,color=PALETTE['lime'],label='|PC2-CO2|')
    ax_pc.bar(x+bw,np.abs(pc[:,2]),width=bw,color=PALETTE['violet'],label='|PC3-CO2|')
    ax_pc.set_xticks(x,s['space_short_labels'],rotation=45,ha='right')
    ax_pc.set_ylim(0,max(.1,1.08*np.max(np.abs(pc))))
    ax_pc.set_title('Which PCA direction relates to CO2?',fontsize=10,fontweight='bold')
    ax_pc.legend(fontsize=7,frameon=False);ax_pc.grid(axis='y',alpha=.25)

    m=np.asarray(s['co2_metric_matrix'],float);good=np.array(s['co2_metric_higher_better'],bool);disp=_rank_matrix_display(m,good)
    im2=ax_co2.imshow(disp,vmin=0,vmax=1,cmap='magma')
    ax_co2.set_xticks(range(len(s['co2_metric_names'])),s['co2_metric_names'],rotation=45,ha='right')
    ax_co2.set_yticks(range(len(s['space_short_labels'])),s['space_short_labels'])
    ax_co2.set_title('CO2 follows geometry?\nBrighter = better',fontsize=10,fontweight='bold')
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):ax_co2.text(j,i,f'{m[i,j]:.2f}' if j<3 else f'{m[i,j]:.3f}',ha='center',va='center',fontsize=7,color='white' if disp[i,j]<0.58 else 'black')
    fig.colorbar(im2,ax=ax_co2,fraction=.046,pad=.04)

    r2=m[:,0];mae=m[:,3]
    ax_sc.scatter(r2,mae,s=52,c=np.arange(len(r2)),cmap='tab10',edgecolors='white',linewidths=.5)
    for i,lab in enumerate(s['space_short_labels']):ax_sc.text(r2[i],mae[i],lab,fontsize=7,ha='left',va='bottom')
    ax_sc.set_xlabel('3D linear R2 to CO2');ax_sc.set_ylabel(f'{r["parameters"]["knn"]}NN local MAE')
    ax_sc.set_title('CO2 trend strength vs local error',fontsize=10,fontweight='bold');ax_sc.grid(alpha=.25)

    hdhm=np.asarray(s['pairwise_hd_alignment_spearman'],float)
    imh=ax_knn.imshow(hdhm,vmin=max(-1,np.nanmin(hdhm)),vmax=1,cmap='viridis')
    ax_knn.set_xticks(range(len(s['space_short_labels'])),s['space_short_labels'],rotation=45,ha='right')
    ax_knn.set_yticks(range(len(s['space_short_labels'])),s['space_short_labels'])
    ax_knn.set_title('Original high-dimensional\nspace alignment',fontsize=10,fontweight='bold')
    for i in range(hdhm.shape[0]):
        for j in range(hdhm.shape[1]):ax_knn.text(j,i,f'{hdhm[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if hdhm[i,j]<0.55 else 'black')
    fig.colorbar(imh,ax=ax_knn,fraction=.046,pad=.04)

    ax_rmse.bar(x-0.18,s['radius_q75'],width=0.36,color=PALETTE['gold'],label='3D radius Q75')
    ax_rmse.bar(x+0.18,s['distance_rmse'],width=0.36,color=PALETTE['teal'],label='3D-vs-HD RMSE')
    ax_rmse.set_xticks(x,s['space_short_labels'],rotation=45,ha='right')
    ax_rmse.set_title('Spread and distortion after scaling',fontsize=10,fontweight='bold')
    ax_rmse.legend(fontsize=7,frameon=False);ax_rmse.grid(axis='y',alpha=.25)

    fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=axes3d,shrink=.72,pad=.01,label=r'CO$_2$ log$_{10}$ permeability (Barrer)')
    fig.suptitle(f'5_latent | Stage 3a: Common-scale geometry and expanded numeric analysis | {r["cohort"]["n_items"]} matched Items',fontsize=16,fontweight='bold',y=.995)
    fig.savefig(png,dpi=DPI,facecolor='white',bbox_inches='tight');plt.close(fig)

    titles=[f'({k}) {SHORT[v["space"]]}' for k,v in p.items()]
    plot=make_subplots(rows=2,cols=3,specs=[[{'type':'scene'}]*3,[{'type':'scene'}]*3],subplot_titles=titles,horizontal_spacing=.03,vertical_spacing=.1)
    axis_notes=[]
    for i,(k,v) in enumerate(p.items()):
        q=np.asarray(v['coordinates'],float);y=np.asarray(v['CO2_log10_barrer'],float);f=np.array(v['explained_variance_ratio'])*100
        alpha=_mesh_alpha(q)
        mesh=go.Mesh3d(x=q[:,0],y=q[:,1],z=q[:,2],intensity=y,intensitymode='vertex',colorscale=[[j/(len(st['color_scale'])-1),c] for j,c in enumerate(st['color_scale'])],cmin=vmin,cmax=vmax,alphahull=alpha,opacity=.87,flatshading=False,name=v['space'],hovertext=v['item_ids'],hovertemplate='Item %{hovertext}<br>CO2 log10 Barrer: %{intensity:.3f}<br>PC1: %{x:.3f}<br>PC2: %{y:.3f}<br>PC3: %{z:.3f}<extra></extra>',showscale=(i==0),colorbar=dict(title='CO2 log10 Barrer',len=.82,y=.53))
        plot.add_trace(mesh,row=i//3+1,col=i%3+1)
        axis_color='#555555'
        # axis guide lines
        guides=[
            go.Scatter3d(x=[lim[0],lim[1]],y=[0,0],z=[0,0],mode='lines',line=dict(color=PALETTE['clay'],width=6),hoverinfo='skip',showlegend=False),
            go.Scatter3d(x=[0,0],y=[lim[0],lim[1]],z=[0,0],mode='lines',line=dict(color=PALETTE['teal'],width=6),hoverinfo='skip',showlegend=False),
            go.Scatter3d(x=[0,0],y=[0,0],z=[lim[0],lim[1]],mode='lines',line=dict(color=PALETTE['violet'],width=6),hoverinfo='skip',showlegend=False),
            go.Scatter3d(x=[lim[1]],y=[0],z=[0],mode='text',text=[f'PC1 {f[0]:.1f}%'],textfont=dict(color=PALETTE['clay'],size=11),hoverinfo='skip',showlegend=False),
            go.Scatter3d(x=[0],y=[lim[1]],z=[0],mode='text',text=[f'PC2 {f[1]:.1f}%'],textfont=dict(color=PALETTE['teal'],size=11),hoverinfo='skip',showlegend=False),
            go.Scatter3d(x=[0],y=[0],z=[lim[1]],mode='text',text=[f'PC3 {f[2]:.1f}%'],textfont=dict(color=PALETTE['violet'],size=11),hoverinfo='skip',showlegend=False)
        ]
        for tr in guides:plot.add_trace(tr,row=i//3+1,col=i%3+1)
        scene='scene'+(str(i+1) if i else '')
        plot.update_layout(**{scene:dict(
            xaxis=dict(title='PC1',range=lim,showbackground=True,backgroundcolor='rgb(250,250,250)',showgrid=True,gridcolor='#C9CDD7',gridwidth=1,showline=True,linecolor=axis_color,linewidth=4,zeroline=True,zerolinecolor='#7B8199',ticks='outside',tickfont=dict(size=9),nticks=7),
            yaxis=dict(title='PC2',range=lim,showbackground=True,backgroundcolor='rgb(250,250,250)',showgrid=True,gridcolor='#C9CDD7',gridwidth=1,showline=True,linecolor=axis_color,linewidth=4,zeroline=True,zerolinecolor='#7B8199',ticks='outside',tickfont=dict(size=9),nticks=7),
            zaxis=dict(title='PC3',range=lim,showbackground=True,backgroundcolor='rgb(250,250,250)',showgrid=True,gridcolor='#C9CDD7',gridwidth=1,showline=True,linecolor=axis_color,linewidth=4,zeroline=True,zerolinecolor='#7B8199',ticks='outside',tickfont=dict(size=9),nticks=7),
            aspectmode='cube',camera=dict(eye=dict(x=1.1,y=-1.76,z=.83))
        )})
        col=(i%3)+1;row=(i//3)+1
        xnote={1:0.12,2:0.5,3:0.88}[col];ynote={1:1.0,2:0.47}[row]
        axis_notes.append(dict(x=xnote,y=ynote,xref='paper',yref='paper',showarrow=False,align='left',font=dict(size=10,color=PALETTE['slate']),text=f'X=PC1 ({f[0]:.1f}%)<br>Y=PC2 ({f[1]:.1f}%)<br>Z=PC3 ({f[2]:.1f}%)<br>3PC={100*v["cumulative_3PC_variance"]:.1f}% | HD→3D rho={v["distance_spearman_HD_vs_3D"]:.2f}') )
    plot.update_layout(title=f'Stage 3a | Continuous CO2-colored 3D surfaces | {r["cohort"]["n_items"]} matched Items | Median pairwise 3D distance = 1',font=dict(family=st.get('font_actual','Arial'),size=12,color=PALETTE['slate']),paper_bgcolor='white',height=980,margin=dict(l=5,r=20,t=110,b=10),showlegend=False,annotations=list(plot.layout.annotations)+axis_notes)
    plot.write_html(str(html),include_plotlyjs=True,full_html=True,config={'displaylogo':False,'scrollZoom':True,'responsive':True})


def synthetic():
    rng=np.random.default_rng(40);n=40;ids=np.array([str(i) for i in range(n)]);grid=np.linspace(600,4100,701);rows=[];cent=[]
    for k in ids:
        spectra=[]
        for rep in range(3):
            y=.03+.00001*(grid-600)+rng.normal(0,.001,len(grid))
            for lo,hi in BANDS:
                x=rng.uniform(lo+.3*(hi-lo),hi-.3*(hi-lo));width=rng.uniform(12,30);y+=rng.uniform(.1,.7)*np.exp(-.5*((grid-x)/width)**2)
            rows.append((k,f'{k}:{rep}',grid,y));spectra.append(y)
        cent.append(np.mean(spectra,0))
    A={'FTIR full':np.array(cent),'RDKit':rng.normal(size=(n,20)),'Polymer':rng.normal(size=(n,32)),'Chain':rng.normal(size=(n,29))}
    A['Chain'][1,0]=np.nan;A['RDKit'][:,-1]=1
    names={k:[f'{k}_{i}' for i in range(v.shape[1])] for k,v in A.items()}
    return ids,rng.normal(size=n),ids.copy(),A,names,rows,.8,{'mode':'synthetic','historical_result_files_read':[]}


def main():
    a=parse();font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Not a 3a JSON')
    else:
        with threadpool_limits(limits=a.threads):r=audit(synthetic() if a.self_test else load(a),a)
    r['plot_style']['font_actual']=font;r=clean(r)
    if a.self_test:
        for v in r['panel_data'].values():
            assert v['item_ids']==r['cohort']['item_ids'] and np.isclose(np.median(pdist(np.array(v['coordinates']))),1)
        assert len(r['panel_data'])==6
    buf=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(buf)>LIMIT:raise ValueError(f'JSON {len(buf):,} bytes exceeds {LIMIT:,}; no truncated output written')
    stem=NAME;jp=a.out_dir/(stem+'.json');png=a.out_dir/(stem+'.png');html=a.out_dir/(stem+'.html')
    if not a.replot_json:jp.write_bytes(buf)
    draw(r,png,html)
    print(f'[3a] JSON {len(buf):,} bytes | matched {r["cohort"]["n_items"]} Items')
    print(jp if not a.replot_json else a.replot_json);print(png);print(html)

if __name__=='__main__':
    main()
