#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 20 restart: native-grid ATR-FTIR peak/shape extraction audit.
No uniform grid, no property labels, no property fitting, no Chain fitting.
Run in polybench2026. All mapped spectra are inspected; historical 19h Items
are the primary cohort. Raw coordinates are retained (sorted ascending).
"""
from __future__ import annotations
import argparse, csv, json, hashlib, time, warnings, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.integrate import trapezoid, cumulative_trapezoid
from scipy.signal import find_peaks
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAME='4_latent_20a_raw_ftir_feature_extraction_audit'
WINDOWS={'860-920':((860,920),(815,970)), '1120-1200':((1120,1200),(1060,1250)),
 '1740-1800':((1740,1800),(1650,1850)), '2200-2280':((2200,2280),(2150,2320)),
 '2800-3000':((2800,3000),(2750,3050)), '3200-3400':((3200,3400),(3050,3650))}
# Threshold = max(noise multiplier*noise, dynamic-range fraction*range).
# Width limits are relative to the actual local median sampling step.
RULES={'strict':(3.,.05,2.,True), 'moderate':(2.5,.035,1.5,True),
       'relaxed':(2.,.02,1.,False)}
FEATURES=['area','signed_area','centroid','rms_width','skewness','quantile_width_10_90',
          'effective_width','spectral_entropy','peak_count','peak_position','peak_height',
          'prominence','fwhm_isolated','fwhm_apparent','asymmetry']
REASONS=['valid','window_coverage','no_peak','half_crossing_missing','boundary','undersampled','overlap']
COL=['#467ca7','#29877e','#c57d57']
F={v:i for i,v in enumerate(FEATURES)}

def args():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data-dir',type=Path);p.add_argument('--graphs',type=Path);p.add_argument('--reference-19h-json',type=Path)
 p.add_argument('--out-dir',type=Path);p.add_argument('--threads',type=int,default=4);p.add_argument('--dpi',type=int,default=600)
 p.add_argument('--target',choices=['CO2'],default='CO2',help='Historical cohort identifier only; labels are never loaded into analysis')
 p.add_argument('--allow-other-cohort',action='store_true');p.add_argument('--self-test',action='store_true')
 p.add_argument('--als-lambda',type=float,default=1e4);p.add_argument('--als-p',type=float,default=.01)
 p.add_argument('--min-repeat',type=int,default=3)
 a=p.parse_args()
 if a.threads<1 or a.dpi<1 or a.als_lambda<=0 or not 0<a.als_p<.5 or a.min_repeat<2:p.error('Invalid parameters')
 return a

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def idstr(s):
 s=str(s).strip();f=float(s)
 if not np.isfinite(f) or f!=int(f):raise ValueError('Expected integer ID: '+s)
 return str(int(f))
def read_graphs(p):
 pairs={}
 with p.open(encoding='utf-8-sig',newline='') as h:
  for k,r in enumerate(csv.reader(h)):
   if not r or not any(v.strip() for v in r):continue
   if len(r)!=2:raise ValueError(f'{p}:{k+1}: expected graph ID, Item ID')
   try:g,i=map(idstr,r)
   except ValueError:
    if k==0 and any('item' in v.lower() for v in r):continue
    raise
   if g in pairs:raise ValueError('Duplicate graph ID '+g)
   pairs[g]=i
 return pairs

def read_spectrum(p):
 try:a=np.loadtxt(p,delimiter=',',ndmin=2,encoding='utf-8-sig')
 except ValueError:
  # Only allow a recognizable column-name header, not a silently dropped bad row.
  header=p.open(encoding='utf-8-sig').readline().lower()
  if not any(k in header for k in ('wave','absorb','frequency')):raise
  a=np.loadtxt(p,delimiter=',',ndmin=2,skiprows=1,encoding='utf-8-sig')
 if a.shape[1]!=2 or len(a)<8 or not np.isfinite(a).all():raise ValueError('Invalid finite two-column spectrum')
 a=a[np.argsort(a[:,0])];x=a[:,0];y=a[:,1]
 if np.any(np.diff(x)<=0):raise ValueError('Duplicate wavenumber; not silently merged')
 return x,y

def locate(a,root):
 data=a.data_dir or root/'2_spec_stage1_reproduction'/'sources'/'ftir_prior'/'data'
 if not data.is_dir():raise FileNotFoundError(f'Raw spectra not found: {data}; use --data-dir')
 if a.graphs:g=a.graphs
 else:
  opts=[data/'graphs.csv',data.parent/'graphs.csv',data.parent.parent/'graphs.csv',root/'2_spec_stage1_reproduction'/'data'/'bath1709'/'graphs.csv']
  found=[p for p in opts if p.is_file()]
  if not found:
   found=list((root/'2_spec_stage1_reproduction').rglob('graphs.csv'))
  if not found:raise FileNotFoundError('graphs.csv not found; pass --graphs')
  if len({sha(p) for p in found})!=1:raise ValueError('Different graphs.csv candidates; pass --graphs: '+str(found))
  g=found[0]
 ref=a.reference_19h_json or root/'4_latent_19h_outputs'/'4_latent_19h_overfitting_audit_and_ftir_landscape.json'
 if not ref.is_file() and not a.allow_other_cohort:raise FileNotFoundError(f'19h reference not found: {ref}; pass --reference-19h-json')
 mapping=read_graphs(g); j=json.loads(ref.read_text(encoding='utf-8-sig')) if ref.is_file() else None
 ids=[idstr(i) for i in j['cohort']['Item']] if j else sorted(set(mapping.values()),key=int)
 if len(set(ids))!=len(ids):raise ValueError('Duplicate historical Item IDs')
 expected_hash=j.get('source',{}).get('graphs_sha256') if j else None
 if expected_hash and expected_hash!=sha(g) and not a.allow_other_cohort:raise ValueError('graphs.csv hash differs from 19h; verify mapping or explicitly use --allow-other-cohort')
 files={}; nonnumeric=[]
 for p in sorted(data.glob('*.csv')):
  try:k=idstr(p.stem)
  except ValueError:nonnumeric.append(p.name);continue
  if k in files:raise ValueError('Duplicate numeric CSV ID '+k)
  files[k]=p
 source={'data_dir':str(data),'graphs':str(g),'graphs_sha256':sha(g),'reference_19h':str(ref) if j else None,'reference_sha256':sha(ref) if j else None,'n_csv':len(list(data.glob('*.csv'))),'non_numeric_csv':nonnumeric,'unmapped_csv':sorted(set(files)-set(mapping),key=int),'missing_mapped_csv':sorted(set(mapping)-set(files),key=int),'read_errors':{},'n_graphs':len(mapping)}
 rows=[]
 for k in tqdm(sorted(set(files),key=int),desc='Read raw CSV',unit='spectrum'):
  try:x,y=read_spectrum(files[k]);rows.append((k,mapping.get(k),x,y))
  except (ValueError,OSError) as e:source['read_errors'][k]=str(e)
 counts=Counter(r[1] for r in rows if r[1] in set(ids));source['primary_counts']=dict(counts)
 source['missing_primary_items']=[i for i in ids if not counts[i]]
 if not a.allow_other_cohort and (len(ids)!=129 or sum(counts.values())!=854 or source['missing_primary_items']):raise ValueError(f'Historical cohort mismatch: {len(ids)} Items, {sum(counts.values())} spectra; missing Items {source["missing_primary_items"]}; read errors {source["read_errors"]}. Check raw paths/mapping.')
 return rows,ids,source

def als(x,y,lam,p):
 # Nonuniform-grid second derivative scaled by median spacing. No resampling.
 h=np.diff(x)/np.median(np.diff(x));l=h[:-1];r=h[1:];n=len(x)
 d=diags([2/(l*(l+r)),-2/(l*r),2/(r*(l+r))],[0,1,2],shape=(n-2,n),format='csc')
 penalty=lam*(d.T@d);w=np.ones(n)
 for _ in range(12):
  z=spsolve(diags(w,format='csc')+penalty,w*y);new=np.where(y>z,p,1-p)
  if np.array_equal(new,w):break
  w=new
 return z

def crossing(x,z,i,step,h):
 j=i
 while 0<=j+step<len(x):
  k=j+step
  if z[k]<=h<z[j]:return float(x[j]+(x[k]-x[j])*(h-z[j])/(z[k]-z[j]))
  j=k
 return np.nan

def local_base(x,y):
 k=max(2,min(3,len(x)//8));return np.interp(x,[np.median(x[:k]),np.median(x[-k:])],[np.median(y[:k]),np.median(y[-k:])])

def get_window(x,y,core,support,base=None):
 m=(x>=support[0])&(x<=support[1]);xx=x[m];yy=y[m];c=(xx>=core[0])&(xx<=core[1])
 if len(xx)<8 or c.sum()<5 or x[0]>support[0] or x[-1]<support[1]:return None
 z=yy-(local_base(xx,yy) if base is None else base[m]);dx=float(np.median(np.diff(xx)))
 # Residual around linear interpolation of adjacent native samples, robust noise proxy.
 zz=z[1:-1]-(z[:-2]+(z[2:]-z[:-2])*(xx[1:-1]-xx[:-2])/(xx[2:]-xx[:-2]))
 noise=float(1.4826*np.median(abs(zz-np.median(zz)))/np.sqrt(1.5))
 return xx,z,c,dx,noise,core

def extract(w,rule):
 f=np.full(len(FEATURES),np.nan);detail={};reason='window_coverage'
 if w is None:return f,reason,detail
 x,z,c,dx,noise,core=w;xc=x[c];zc=z[c];
 # Boundary-only interpolation gives every spectrum the same physical integration interval.
 if xc[0]>core[0]:xc=np.r_[core[0],xc];zc=np.r_[np.interp(core[0],x,z),zc]
 if xc[-1]<core[1]:xc=np.r_[xc,core[1]];zc=np.r_[zc,np.interp(core[1],x,z)]
 pc=np.maximum(zc,0);area=float(trapezoid(pc,xc));f[:2]=area,trapezoid(zc,xc)
 if area>max(noise*dx,1e-12):
  mu=trapezoid(pc*xc,xc)/area;sd=np.sqrt(max(0,trapezoid(pc*(xc-mu)**2,xc)/area));f[F['centroid']]=mu;f[F['rms_width']]=sd
  if sd>1e-12:f[F['skewness']]=trapezoid(pc*(xc-mu)**3,xc)/area/sd**3
  # Only local interpolation to estimate integral quantile crossings, never a shared grid.
  cum=np.r_[0,cumulative_trapezoid(pc,xc)]/area
  q10,q90=np.interp([.1,.9],cum,xc);f[F['quantile_width_10_90']]=q90-q10
  if pc.max()>0:f[F['effective_width']]=area/pc.max()
  mass=(pc[:-1]+pc[1:])*.5*np.diff(xc)/area;mass=mass[mass>0];f[F['spectral_entropy']]=-np.sum(mass*np.log(mass))/np.log(len(xc)-1)
 k,frac,minwidth,edge=RULES[rule];thr=max(k*noise,frac*np.ptp(z),1e-12)
 peaks,prop=find_peaks(z,height=thr,prominence=thr);pk=peaks[c[peaks]];pr=prop['prominences'][c[peaks]];f[F['peak_count']]=len(pk)
 detail={'noise':noise,'threshold':thr,'step':dx,'peak':None,'left':None,'right':None,'snr':None,'overlap':None,'n_half_samples':None}
 if not len(pk):return f,'no_peak',detail
 i=int(pk[np.argmax(pr)]);h=float(z[i]);f[F['peak_position']]=x[i];f[F['peak_height']]=h;f[F['prominence']]=pr.max();detail.update(peak=float(x[i]),snr=float(pr.max()/max(noise,1e-12)))
 l=crossing(x,z,i,-1,h/2);r=crossing(x,z,i,1,h/2)
 if not np.isfinite(l+r):return f,'half_crossing_missing',detail
 width=r-l;overlap=any(l<x[j]<r for j in peaks if j!=i);n=int(((x>=l)&(x<=r)).sum());detail.update(left=l,right=r,overlap=bool(overlap),n_half_samples=n,width_steps=width/dx)
 if edge and (l<x[1] or r>x[-2]):return f,'boundary',detail
 if width<minwidth*dx:return f,'undersampled',detail
 # Apparent FWHM is a separate observable: includes possible overlapping bands.
 f[F['fwhm_apparent']]=width
 if overlap:return f,'overlap',detail
 f[F['fwhm_isolated']]=width;f[F['asymmetry']]=((r-x[i])-(x[i]-l))/width
 return f,'valid',detail

def summary(A,g,n,minrepeat):
 count=np.zeros((n,*A.shape[1:]),int);mean=np.full(count.shape,np.nan);sd=mean.copy();median=mean.copy()
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  for i in range(n):
   v=A[g==i]
   if not len(v):continue
   count[i]=np.isfinite(v).sum(0);mean[i]=np.nanmean(v,axis=0);median[i]=np.nanmedian(v,axis=0);sd[i]=np.nanstd(v,axis=0,ddof=1);sd[i][count[i]<minrepeat]=np.nan
 return {'item_mean':mean,'item_median':median,'item_sd':sd,'valid_count':count}

def compare(a,b):
 ok=np.isfinite(a)&np.isfinite(b);new=np.isfinite(b)&~np.isfinite(a);lost=np.isfinite(a)&~np.isfinite(b);n=ok.sum();rho=np.nan;med=np.nan;rel=np.nan
 if n:
  med=np.median(abs(a[ok]-b[ok]));rel=np.median(abs(a[ok]-b[ok])/np.maximum(abs(a[ok]),1e-12))
 if n>=8 and np.ptp(a[ok])>0 and np.ptp(b[ok])>0:rho=spearmanr(a[ok],b[ok]).statistic
 return {'paired_n':int(n),'new_n':int(new.sum()),'lost_n':int(lost.sum()),'spearman':rho,'median_abs_change':med,'median_relative_abs_change':rel}

def clean(v):
 if isinstance(v,np.ndarray):return clean(v.tolist())
 if isinstance(v,(np.integer,np.bool_)):return v.item()
 if isinstance(v,(float,np.floating)):return float(f'{v:.7g}') if np.isfinite(v) else None
 if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
 if isinstance(v,(tuple,list)):return [clean(x) for x in v]
 if isinstance(v,Path):return str(v)
 return v

def run(rows,ids,source,a,out):
 t=time.time();lookup={i:k for k,i in enumerate(ids)};g=np.array([lookup.get(r[1],-1) for r in rows]);primary=g>=0
 if not primary.any():raise ValueError('No primary spectra')
 n=len(rows);nw=len(WINDOWS);shape=(n,nw,len(FEATURES));arms={f'{b}_{r}':np.full(shape,np.nan) for b in ['local','als'] for r in RULES};reasons={k:np.zeros((n,nw),np.uint8) for k in arms};examples={};newqc={k:[] for k in RULES if k!='strict'}
 for ix,(gid,item,x,y) in enumerate(tqdm(rows,desc='Native-grid extraction',unit='spectrum')):
  base=als(x,y,a.als_lambda,a.als_p)
  for j,(win,(core,support)) in enumerate(WINDOWS.items()):
   for b,bl in [('local',None),('als',base)]:
    w=get_window(x,y,core,support,bl);details={}
    for r in RULES:
     key=f'{b}_{r}';f,why,d=extract(w,r);arms[key][ix,j]=f;reasons[key][ix,j]=REASONS.index(why);details[r]=d
    if b=='local' and primary[ix] and w is not None:
     s=arms['local_strict'][ix,j,F['fwhm_isolated']]
     for r in ['moderate','relaxed']:
      v=arms['local_'+r][ix,j,F['fwhm_isolated']];ap=arms['local_'+r][ix,j,F['fwhm_apparent']]
      if not np.isfinite(s) and np.isfinite(ap):
       d=details[r];newqc[r].append({'graph':gid,'item':item,'window':win,'isolated':bool(np.isfinite(v)),'snr':d['snr'],'width_steps':d['width_steps'],'n_half_samples':d['n_half_samples'],'strict_failure':REASONS[reasons['local_strict'][ix,j]]})
     # first actual example per class, prioritizing focus windows in plot later
     for r in ['strict','moderate','relaxed']:
      f=arms['local_'+r][ix,j];valid=np.isfinite(f[F['fwhm_isolated']]);ap=np.isfinite(f[F['fwhm_apparent']]);cls='strict valid' if r=='strict' and valid else ('new isolated' if r!='strict' and valid and not np.isfinite(s) else ('new apparent' if r=='relaxed' and ap and not valid and not np.isfinite(s) else None))
      if cls and (win,cls) not in examples:examples[win,cls]=(gid,item,w,details[r],r)
 agg={k:summary(v,g,len(ids),a.min_repeat) for k,v in arms.items()}
 coverage={k:{'spectrum':np.isfinite(v[primary]).mean(0),'all_spectrum':np.isfinite(v).mean(0),'item_mean':np.isfinite(agg[k]['item_mean']).mean(0),'item_sd':np.isfinite(agg[k]['item_sd']).mean(0)} for k,v in arms.items()}
 comparisons={}
 for k in arms:
  ref=k.split('_')[0]+'_strict' if k.endswith(('moderate','relaxed')) else 'local_'+k.split('_')[1]
  # For each ALS rule also compare against the corresponding Local rule.
  refs=set([ref,'local_'+k.split('_')[1]])-{k}
  for ref in sorted(refs):
   comparisons[f'{ref}__vs__{k}']={win:{name:{'spectrum':compare(arms[ref][primary,j,f],arms[k][primary,j,f]),'item':compare(agg[ref]['item_mean'][:,j,f],agg[k]['item_mean'][:,j,f])} for f,name in enumerate(FEATURES)} for j,win in enumerate(WINDOWS)}
 new_summary={}
 for r,entries in newqc.items():
  new_summary[r]={}
  for win in WINDOWS:
   group=[e for e in entries if e['window']==win]
   new_summary[r][win]={'n':len(group),'n_isolated':sum(e['isolated'] for e in group),'n_width_under_two_steps':sum(e['width_steps']<2 for e in group),'median_snr':np.median([e['snr'] for e in group]) if group else None,'median_width_steps':np.median([e['width_steps'] for e in group]) if group else None,'strict_failure_counts':dict(Counter(e['strict_failure'] for e in group))}
 failure={k:{win:dict(zip(REASONS,np.bincount(v[primary,j],minlength=len(REASONS)).tolist())) for j,win in enumerate(WINDOWS)} for k,v in reasons.items()}
 # Record raw-grid characteristics, not all raw arrays (already in source CSVs).
 raw_grid=[{'graph':r[0],'item':r[1],'n':len(r[2]),'min':r[2][0],'max':r[2][-1],'median_step':np.median(np.diff(r[2])),'min_step':np.min(np.diff(r[2])),'max_step':np.max(np.diff(r[2]))} for r in rows]
 # Primary Local per-spectrum values and all six Item-level matrices for future 20b.
 # Secondary ALS per-spectrum values omitted to keep the JSON compact; recomputable.
 result={'experiment':NAME,'revision':'raw-native-v2','parameters':vars(a),'source':source,'cohort':{'item_ids':ids,'graph_ids':[r[0] for r in rows],'spectrum_item_ids':[r[1] for r in rows],'primary_item_index':g,'n_spectra_per_item':np.bincount(g[primary],minlength=len(ids)),'n_primary_spectra':int(primary.sum())},'raw_grid':raw_grid,'window_order':list(WINDOWS),'windows':WINDOWS,'feature_order':FEATURES,'rules':{k:dict(zip(['noise_multiplier','range_fraction','minimum_width_steps','edge_guard'],v)) for k,v in RULES.items()},'reason_order':REASONS,'coverage':coverage,'failure_counts':failure,'per_spectrum_failure_codes':reasons,'comparisons':comparisons,'newly_admitted_qc':newqc,'newly_admitted_summary':new_summary,'arms':{k:{**agg[k],**({'individual_features':arms[k]} if k.startswith('local_') else {})} for k in arms},'notes':['Positive absorbance a.u.; no uniform grid, smoothing or intensity normalization. Only local crossing and integration-boundary interpolation.','Area is positive baseline-corrected core-window integral, not absolute concentration.','RMS and quantile widths are whole-core distribution widths. Entropy depends on native sampling.','Apparent FWHM may contain overlapping bands; isolated means no other detected peak inside half-height interval, not proven chemical isolation.','Relaxed narrow/edge cases are exploratory; do not equate availability with validity.','Peak candidates require apex in core; width crossings may lie in support.','No automatic rule selection; no property labels used. No Gaussian or multi-peak fitting in this extraction audit.','Paired rank correlations concern common valid observations and do not establish chemical accuracy.','Only Local individual features retained; ALS aggregated features and failure codes retained.']}
 plot(out,arms,agg,coverage,failure,comparisons,examples,newqc,primary,a)
 result['elapsed_seconds']=time.time()-t
 path=out/(NAME+'.json');path.write_text(json.dumps(clean(result),ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')
 total=path.stat().st_size+(out/(NAME+'.png')).stat().st_size
 if total>10_000_000:
  # Item-level matrices needed by 20b stay intact; raw values can be recreated from CSVs.
  result['notes'].append('Size fallback: individual feature arrays omitted; all Item summaries, coverage, comparisons and failure codes preserved.')
  for v in result['arms'].values():v.pop('individual_features',None)
  path.write_text(json.dumps(clean(result),ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');total=path.stat().st_size+(out/(NAME+'.png')).stat().st_size
 if total>10_000_000:print(f'WARNING output exceeds 10 MB: {total/1e6:.2f} MB')
 print(f'{primary.sum()} primary spectra / {len(ids)} Items; all read spectra={n}; output={total/1e6:.2f} MB\n{out}')

def plot(out,arms,agg,cov,fail,comp,ex,newqc,primary,a):
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelsize':10,'figure.facecolor':'white'})
 fig,ax=plt.subplots(2,3,figsize=(15,9),layout='constrained');wins=list(WINDOWS);x=np.arange(len(wins));fs=[F[k] for k in ['area','centroid','rms_width','quantile_width_10_90','effective_width','peak_position','fwhm_isolated','fwhm_apparent']];labels=['Area','Centroid','RMS width','Q10–90','Eff. width','Position','Isol. FWHM','App. FWHM']
 p=ax[0,0];m=cov['local_strict']['spectrum'][:,fs];im=p.imshow(m,vmin=0,vmax=1,cmap='Blues',aspect='auto');p.set_xticks(range(len(fs)),labels,rotation=45,ha='right');p.set_yticks(x,wins)
 for i,j in np.ndindex(m.shape):p.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if m[i,j]>.6 else 'black')
 fig.colorbar(im,ax=p,shrink=.75);p.set_title('a | Strict feature availability')
 p=ax[0,1];w=.24
 for k,(r,c) in enumerate(zip(RULES,COL)):p.bar(x+(k-1)*w,cov['local_'+r]['item_mean'][:,F['fwhm_isolated']],w,color=c,label=r)
 p.scatter(x+w,cov['local_relaxed']['item_mean'][:,F['fwhm_apparent']],marker='D',s=25,facecolors='none',edgecolors='#222',label='Relaxed apparent');p.set_ylim(0,1.08);p.set_ylabel('Fraction of Items');p.set_title('b | FWHM coverage by rule');p.legend(fontsize=8)
 p=ax[0,2];bottom=np.zeros(len(wins));colors=['#29877e','#999999','#d2ae64','#c57d57','#8b79a9','#6c96af','#b35d64']
 for reason,c in zip(REASONS,colors):
  v=np.array([fail['local_strict'][j][reason] for j in wins])/primary.sum();p.bar(x,v,bottom=bottom,color=c,label=reason.replace('_',' '));bottom+=v
 p.set_ylim(0,1);p.set_ylabel('Fraction of spectra');p.set_title('c | Strict extraction outcome');p.legend(fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.19))
 p=ax[1,0];m=np.array([[comp['local_strict__vs__local_'+r][j][f]['spectrum']['spearman'] for f in ['peak_position','fwhm_isolated','fwhm_apparent']] for j in wins for r in ['moderate','relaxed']]).reshape(6,6);im=p.imshow(m,vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto');p.set_xticks(range(6),['Pos M','Iso M','App M','Pos R','Iso R','App R'],rotation=45,ha='right');p.set_yticks(x,wins)
 for i,j in np.ndindex(m.shape):p.text(j,i,f'{m[i,j]:.2f}' if np.isfinite(m[i,j]) else '–',ha='center',va='center',fontsize=8,color='white' if abs(m[i,j])>.7 else 'black')
 fig.colorbar(im,ax=p,shrink=.75);p.set_title('d | Strict vs relaxed: common cases')
 p=ax[1,1];m=np.array([[comp['local_'+r+'__vs__als_'+r][j]['fwhm_isolated']['item']['spearman'] if 'local_'+r+'__vs__als_'+r in comp else np.nan for r in RULES] for j in wins]);im=p.imshow(m,vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto');p.set_xticks(range(3),list(RULES));p.set_yticks(x,wins)
 for i,j in np.ndindex(m.shape):p.text(j,i,f'{m[i,j]:.2f}' if np.isfinite(m[i,j]) else '–',ha='center',va='center',fontsize=9,color='white' if abs(m[i,j])>.7 else 'black')
 fig.colorbar(im,ax=p,shrink=.75);p.set_title('e | Local vs ALS: Item FWHM rank')
 p=ax[1,2];p.set_title('f | Newly admitted native-grid peaks');chosen=[]
 for cls in ['strict valid','new isolated','new apparent']:
  for win in ['1120-1200','1740-1800','3200-3400',*wins]:
   if (win,cls) in ex:chosen.append((win,cls,ex[win,cls]));break
 for i,(win,cls,(gid,item,(xx,z,c,dx,noise,core),d,r)) in enumerate(chosen):
  h=np.max(z);u=(xx-xx[0])/(xx[-1]-xx[0]);offset=1.5*(len(chosen)-i-1);p.plot(u,z/max(h,1e-12)+offset,'o-',ms=2,lw=1,color=COL[i],label=f'{cls}: {win}, #{gid}')
  if d.get('left') is not None:
   l,rr=d['left'],d['right'];pk=np.argmin(abs(xx-d['peak']));p.plot((np.array([l,rr])-xx[0])/(xx[-1]-xx[0]),[z[pk]/max(h,1e-12)/2+offset]*2,'--',color=COL[i],lw=2)
 if chosen:p.legend(fontsize=7,loc='best')
 else:p.text(.5,.5,'No eligible examples',ha='center',transform=p.transAxes)
 p.set_xlabel('Relative support coordinate (display only)');p.set_ylabel('Corrected intensity / max + offset')
 for p in [ax[0,1],ax[0,2]]:p.set_xticks(x,wins,rotation=30,ha='right');p.grid(axis='y',alpha=.16)
 fig.suptitle('4_latent_20a | Native-grid FTIR feature extraction & reliability\nStrict / moderate / relaxed · no uniform grid · no property prediction',fontsize=16,fontweight='bold');fig.savefig(out/(NAME+'.png'),dpi=a.dpi);plt.close(fig)

def selftest(a):
 rng=np.random.default_rng(20);rows=[];ids=[str(i+1) for i in range(12)]
 for i in range(48):
  x=np.cumsum(rng.uniform(3,6,1000))+350;y=.025+1e-6*x+rng.normal(0,.001,len(x))
  for (l,h),_ in WINDOWS.values():y+=(.4 if i%5 else .008)*np.exp(-4*np.log(2)*((x-(l+h)/2)/(25+i%8))**2)
  rows.append((str(i+1),ids[i//4],x,y))
 x=np.arange(1050.,1260.,2.);y=np.exp(-4*np.log(2)*((x-1160)/30)**2);f,why,_=extract(get_window(x,y,*WINDOWS['1120-1200']),'strict');assert why=='valid' and abs(f[F['fwhm_isolated']]-30)<.3,(why,f)
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)/'1.csv';np.savetxt(p,np.c_[x[::-1],y[::-1]],delimiter=',');xx,yy=read_spectrum(p);assert np.allclose(xx,x) and np.allclose(yy,y)
  q=Path(d)/'graphs.csv';q.write_text('1,10\n2,10\n');assert read_graphs(q)=={'1':'10','2':'10'}
 return rows,ids,{'synthetic':True}

def main():
 a=args();root=Path(__file__).resolve().parent;out=a.out_dir or root/('4_latent_20a_selftest_outputs' if a.self_test else '4_latent_20a_outputs');out.mkdir(parents=True,exist_ok=True)
 with threadpool_limits(limits=a.threads):
  rows,ids,source=selftest(a) if a.self_test else locate(a,root);run(rows,ids,source,a,out)
if __name__=='__main__':main()
