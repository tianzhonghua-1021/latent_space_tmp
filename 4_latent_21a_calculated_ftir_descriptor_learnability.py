#!/usr/bin/env python3
"""21a | Calculated FTIR descriptors (Cal_F): learnability and CO2 sensitivity.
Run beside the original 19h/19a/19b/19g representation helpers in polybench2026.
Recalculates Cal_F from original CSVs and graphs.csv; no Stage 20 dependencies. An Item
is discarded if ANY of its spectra lacks ANY of the 18 descriptors. No Cal_F
imputation. Canonical-SMILES grouped repeated CV; invalid structures excluded.
Outputs one PNG and one JSON. --check-inputs runs the identical cohort audit without model fitting;
Native sampling gaps are logged, not used as a hard rejection by default.
Use --max-gap-steps for a separately declared gap sensitivity run;
--self-test requires no project inputs. --plot-only [JSON] redraws from saved results
without fitting any models or modifying the JSON. No Morgan fingerprints are generated.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, time, warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STEM='4_latent_21a_calculated_ftir_descriptor_learnability'
WINDOWS=('1120-1200','1740-1800','3200-3400')
FEATURES=('area','signed_area','centroid','rms_width','skewness','peak_count')
LABELS=('Area','Signed area','Centroid','RMS width','Skewness','Peak count')
NAMES=[w+'/'+f for w in WINDOWS for f in FEATURES]
SPACES=('RDKit','Polymer','Chain')
MAP_ALPHA=.1; PROP_ALPHA=.1; MODEL_B_ALPHA=30.; CAL_WEIGHT=.05

def imports():
    global np,pd,solve,cdist,spearmanr,plt,tqdm,threadpool_limits
    import numpy as np
    import pandas as pd
    from scipy.linalg import solve
    from scipy.spatial.distance import cdist
    from scipy.stats import spearmanr
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tqdm import tqdm
    from threadpoolctl import threadpool_limits

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def locate(name,override=None):
    p=Path(override) if override else ROOT/name
    if p.is_file():return p.resolve()
    if not override:
        hits=list(p.parent.glob(p.stem+'(*)'+p.suffix))
        if len(hits)==1:return hits[0].resolve()
    raise FileNotFoundError(f'Expected {p}; provide explicit path')

def load_module(p):
    spec=importlib.util.spec_from_file_location('stage21a_ref19i',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--self-test',action='store_true');p.add_argument('--check-inputs',action='store_true')
    p.add_argument('--plot-only',nargs='?',const='',default=None,metavar='JSON',help='Redraw the existing results JSON without any model training. Optionally provide the JSON path.');p.add_argument('--data-dir',type=Path);p.add_argument('--graphs',type=Path);p.add_argument('--dataset');p.add_argument('--dpi',type=int,default=600);p.add_argument('--out-dir',type=Path)
    p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026])
    p.add_argument('--max-gap-steps',type=float,default=None,help='Optional hard exclusion for in-window gaps greater than this multiple of the local median sampling interval. Default: audit only, no new exclusion.')
    p.add_argument('--ordinate',choices=['absorbance','transmittance-percent','transmittance-fraction'],default='absorbance')
    for k in ('input-dir','reference-script','reference-14e','reference-14f','manifest','reference-16a','reference-17e','reference-18c','reference-19a','reference-19b','reference-19g','reference-19h','reference-19g-json','checkpoint','embedding-npz','polymer-embeddings'):p.add_argument('--'+k)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_')
    a=p.parse_args();
    if a.max_gap_steps is not None and (not __import__('math').isfinite(a.max_gap_steps) or a.max_gap_steps<1):p.error('--max-gap-steps must be finite and >=1')
    a.allow_no_manifest=False;a.permutations=200;a.learning_repeats=3
    if min(a.threads,a.dpi,a.bootstrap)<1 or min(a.outer_folds,a.inner_folds)<2 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid settings')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]=str(a.threads)
    return a

SUPPORT=((1060,1250),(1650,1850),(3050,3650))

def idstr(v):
    f=float(str(v).strip())
    if not np.isfinite(f) or f!=int(f):raise ValueError('Noninteger ID: '+str(v))
    return str(int(f))

def read_graphs(p):
    import csv
    out={}
    with p.open(encoding='utf-8-sig',newline='') as f:
        for k,r in enumerate(csv.reader(f)):
            if not r or not any(v.strip() for v in r):continue
            if len(r)!=2:raise ValueError(f'{p}:{k+1}: expected two columns (Graph, Item)')
            try:g,i=map(idstr,r)
            except ValueError:
                if k==0 and 'item' in r[1].lower():continue
                raise
            if g in out:raise ValueError('Duplicate Graph ID '+g)
            out[g]=i
    if not out:raise ValueError('Empty graphs mapping')
    return out

def raw_paths(a,expected_graph_hash=None):
    data=Path(a.data_dir or ROOT/'2_spec_stage1_reproduction'/'sources'/'ftir_prior'/'data').resolve()
    if not data.is_dir():raise FileNotFoundError(f'Raw spectra directory {data}; pass --data-dir')
    if a.graphs:gp=Path(a.graphs).resolve()
    else:
        opts=[data/'graphs.csv',data.parent/'graphs.csv',data.parent.parent/'graphs.csv',ROOT/'2_spec_stage1_reproduction'/'data'/'bath1709'/'graphs.csv']
        found=list(dict.fromkeys(p.resolve() for p in opts if p.is_file()))
        if not found:found=list((ROOT/'2_spec_stage1_reproduction').rglob('graphs.csv'))
        if not found:raise FileNotFoundError('graphs.csv not found; pass --graphs')
        if expected_graph_hash:
            matches=[p for p in found if sha(p)==expected_graph_hash]
            if not matches:raise ValueError('No graphs.csv matches representation loader hash; pass verified --graphs. Candidates: '+str(found))
            gp=matches[0]
        else:
            if len({sha(p) for p in found})!=1:raise ValueError('Conflicting graphs.csv copies; pass --graphs: '+str(found))
            gp=found[0]
    return data,gp

def read_spectrum(p,ordinate):
    try:q=np.loadtxt(p,delimiter=',',ndmin=2,encoding='utf-8-sig')
    except ValueError:
        with p.open(encoding='utf-8-sig') as f:head=f.readline().lower()
        if not any(k in head for k in ('wave','absorb','frequency','transmittance')):raise
        q=np.loadtxt(p,delimiter=',',ndmin=2,skiprows=1,encoding='utf-8-sig')
    if q.shape[1]!=2 or len(q)<8 or not np.isfinite(q).all():raise ValueError('Invalid two-column finite spectrum')
    q=q[np.argsort(q[:,0])];x,y=q.T
    if np.any(np.diff(x)<=0):raise ValueError('Duplicate wavenumbers')
    if ordinate!='absorbance':
        t=y/(100 if ordinate=='transmittance-percent' else 1)
        if np.any(t<=0) or np.any(t>1.000001):raise ValueError('Invalid transmittance range')
        y=-np.log10(t)
    return x,y

def als(x,y):
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    h=np.diff(x)/np.median(np.diff(x));l,r=h[:-1],h[1:];n=len(x)
    d=diags([2/(l*(l+r)),-2/(l*r),2/(r*(l+r))],[0,1,2],shape=(n-2,n),format='csc');pen=1e4*(d.T@d);w=np.ones(n)
    for _ in range(15):
        z=spsolve(diags(w,format='csc')+pen,w*y);new=np.where(y>z,.01,.99)
        if np.array_equal(new,w):return z,True
        w=new
    return z,False

def extract_cal_f(x,y,max_gap_steps=None):
    from scipy.integrate import trapezoid
    from scipy.signal import find_peaks
    base,converged=als(x,y);z=y-base;out=np.full(18,np.nan);reasons={}
    if not np.isfinite(z).all():return out,{'ALS':'nonfinite baseline'},converged
    for j,(w,support) in enumerate(zip(WINDOWS,SUPPORT)):
        lo,hi=map(float,w.split('-'));sel=(x>=support[0])&(x<=support[1]);xx=x[sel];zz=z[sel];core=(xx>=lo)&(xx<=hi)
        if len(xx)<8 or core.sum()<5 or x[0]>support[0] or x[-1]<support[1]:reasons[w]='insufficient window/support coverage';continue
        dx=np.median(np.diff(xx));edges=(x[:-1]<hi)&(x[1:]>lo)
        if max_gap_steps is not None and np.any(np.diff(x)[edges]>max_gap_steps*dx):reasons[w]=f'gap > {max_gap_steps:g} local median steps';continue
        # Exact integration bounds: interpolate only the two boundary values.
        interior=(x>lo)&(x<hi);xc=np.r_[lo,x[interior],hi];zc=np.r_[np.interp(lo,x,z),z[interior],np.interp(hi,x,z)];pos=np.maximum(zc,0)
        dif=zz[1:-1]-(zz[:-2]+(zz[2:]-zz[:-2])*(xx[1:-1]-xx[:-2])/(xx[2:]-xx[:-2]));noise=1.4826*np.median(abs(dif-np.median(dif)))/np.sqrt(1.5)
        area=float(trapezoid(pos,xc));f=out[6*j:6*j+6];f[:2]=area,trapezoid(zc,xc)
        thr=max(3*noise,.05*np.ptp(zz),1e-12);peaks,_=find_peaks(zz,height=thr,prominence=thr,distance=2);f[5]=int(core[peaks].sum())
        if area<=max(noise*dx,1e-12):reasons[w]='insufficient positive area for moments';continue
        mu=trapezoid(pos*xc,xc)/area;sd=np.sqrt(max(0,trapezoid(pos*(xc-mu)**2,xc)/area));f[2:4]=mu,sd
        if sd>1e-12:f[4]=trapezoid(pos*(xc-mu)**3,xc)/area/sd**3
        else:reasons[w]='undefined skewness (zero width)'
    return out,reasons,converged

def cal_f(a,ids=None,expected_counts=None,expected_graph_hash=None):
    data,gp=raw_paths(a,expected_graph_hash);mapping=read_graphs(gp)
    if expected_graph_hash and sha(gp)!=expected_graph_hash:raise ValueError('Raw graphs.csv differs from representation loader mapping; pass the verified --graphs file')
    ids=sorted(set(mapping.values()),key=int) if ids is None else list(map(idstr,ids));n=len(ids)
    if len(set(ids))!=n:raise ValueError('Duplicate Item IDs')
    lookup={v:i for i,v in enumerate(ids)};files={};ignored=[]
    for p in data.glob('*.csv'):
        try:g=idstr(p.stem)
        except ValueError:ignored.append(p.name);continue
        if g in files:raise ValueError('Duplicate spectrum file ID '+g)
        files[g]=p
    rows=[(g,i) for g,i in mapping.items() if i in lookup];rows.sort(key=lambda t:int(t[0]));V=np.full((len(rows),18),np.nan);G=np.array([lookup[i] for g,i in rows],int);issues=[];digests={};nconv=0;gap_steps=np.full((len(rows),3),np.nan);gap_cm1=np.full_like(gap_steps,np.nan);max_gap_steps=getattr(a,'max_gap_steps',None)
    for k,(g,i) in enumerate(tqdm(rows,desc='Raw FTIR → Cal_F',unit='spectrum')):
        try:
            if g not in files:raise FileNotFoundError(g+'.csv')
            digests[g]=sha(files[g]);x,y=read_spectrum(files[g],a.ordinate)
            for j,(w,support) in enumerate(zip(WINDOWS,SUPPORT)):
                lo,hi=map(float,w.split('-'));xx=x[(x>=support[0])&(x<=support[1])];edges=(x[:-1]<hi)&(x[1:]>lo)
                if len(xx)>=2 and edges.any():
                    gap_cm1[k,j]=np.max(np.diff(x)[edges]);gap_steps[k,j]=gap_cm1[k,j]/np.median(np.diff(xx))
            V[k],reason,converged=extract_cal_f(x,y,max_gap_steps);nconv+=int(converged)
            if reason or not np.isfinite(V[k]).all():issues.append({'Graph':g,'Item':i,'reason':reason,'missing':[NAMES[j] for j in np.flatnonzero(~np.isfinite(V[k]))]})
        except (ValueError,OSError,ArithmeticError) as e:issues.append({'Graph':g,'Item':i,'reason':str(e),'missing':NAMES})
    count=np.bincount(G,minlength=n);C=np.zeros((n,18),int);D=np.full((n,18),np.nan);good=np.zeros(n,bool);exclusions=[]
    for k,i in enumerate(ids):
        r=V[G==k];C[k]=np.isfinite(r).sum(0);match=expected_counts is None or count[k]==expected_counts[k];good[k]=bool(len(r) and np.isfinite(r).all() and match)
        if good[k]:D[k]=r.mean(0)
        else:exclusions.append({'Item':i,'all_spectra_removed':int(count[k]),'Graph_IDs':[rows[q][0] for q in np.flatnonzero(G==k)],'missing_by_descriptor':{NAMES[j]:int(count[k]-C[k,j]) for j in np.flatnonzero(C[k]!=count[k])},'no_mapped_spectra':not bool(count[k]),'representation_spectrum_count_mismatch':not match})
    audit={'source_items':n,'source_spectra':int(count.sum()),'Cal_F_complete_items':int(good.sum()),'Cal_F_complete_spectra':int(count[good].sum()),'spectral_exclusions':exclusions,'invalid_spectra':issues,'individual_valid_counts_before':dict(zip(NAMES,C.sum(0).tolist())),'valid_counts_per_item':C,'source_item_ids':ids,'source_spectrum_counts':count,'graph_item_pairs':rows,'retained_graph_ids':[g for g,i in rows if good[lookup[i]]],'raw_source':{'directory':str(data),'graphs':str(gp),'graphs_sha256':sha(gp),'spectrum_sha256':digests,'ignored_csv':ignored,'unmapped_csv':sorted(set(files)-set(mapping),key=int),'ALS_converged_spectra':nconv,'ordinate':a.ordinate}}
    from collections import Counter
    why=Counter()
    for issue in issues:
        r=issue['reason']
        if isinstance(r,dict):why.update(f'{w}: {msg}' for w,msg in r.items())
        else:why.update([str(r)])
    audit['failure_reason_counts']=dict(why.most_common())
    audit['native_gap_audit']={'policy':'audit only' if max_gap_steps is None else 'hard threshold','max_gap_steps':max_gap_steps,'windows':WINDOWS,'graph_ids':[g for g,i in rows],'max_gap_cm1':gap_cm1,'max_gap_in_median_steps':gap_steps,'spectra_above_3_steps':dict(zip(WINDOWS,(gap_steps>3).sum(0).tolist())),'items_retained_under_legacy_3_step_gate':int(sum(good[k] and not (gap_steps[G==k]>3).any() for k in range(n)))}
    audit['individually_complete_spectra']=int(np.isfinite(V).all(1).sum())
    return D,count,good,audit

def canonical(path,ids):
    from rdkit import Chem
    df=pd.read_csv(path,dtype={'Item':str});df['Item']=df.Item.str.strip();df=df.set_index('Item',verify_integrity=True)
    result=[]
    for i in ids:
        s=df.loc[i,'SMILES'];m=Chem.MolFromSmiles(str(s)) if pd.notna(s) else None;result.append(Chem.MolToSmiles(m,isomericSmiles=True) if m is not None else '')
    return np.asarray(result,str)

def group_splits(groups,nfold,seed):
    groups=np.asarray(groups);u,inv,c=np.unique(groups,return_inverse=True,return_counts=True)
    if len(u)<nfold:raise ValueError('Too few independent structure groups')
    rng=np.random.default_rng(seed);order=rng.permutation(len(u));order=order[np.argsort(-c[order],kind='stable')];size=np.zeros(nfold,int);lab=np.empty(len(u),int)
    for i in order:
        k=int(np.argmin(size));lab[i]=k;size[k]+=c[i]
    f=lab[inv];out=[(np.flatnonzero(f!=k),np.flatnonzero(f==k)) for k in range(nfold)]
    for tr,te in out:
        assert len(tr) and len(te) and not set(groups[tr])&set(groups[te])
    return out

def kernels(X,tr,te):
    # Structural predictors only: fold-local median for partially missing coordinates.
    # Cal_F has no missing values, so its path never imputes data.
    x=np.asarray(X[tr],float).copy();z=np.asarray(X[te],float).copy();x[~np.isfinite(x)]=np.nan;z[~np.isfinite(z)]=np.nan
    good=np.isfinite(x).any(0);x=x[:,good];z=z[:,good]
    if x.shape[1]:
        med=np.nanmedian(x,0);x=np.where(np.isfinite(x),x,med);z=np.where(np.isfinite(z),z,med);mu=x.mean(0);sd=x.std(0);sel=sd>1e-10;x=np.clip((x[:,sel]-mu[sel])/sd[sel],-50,50);z=np.clip((z[:,sel]-mu[sel])/sd[sel],-50,50)
    L=normalize(x@x.T,z@x.T);D=cdist(x,x,'sqeuclidean');E=cdist(z,x,'sqeuclidean');v=D[np.triu_indices(len(x),1)];v=v[v>1e-12];R=normalize(np.exp(-D/np.median(v)),np.exp(-E/np.median(v))) if len(v) else (np.zeros_like(D),np.zeros_like(E));return {'Linear':L,'RBF':R}

def normalize(K,Q):
    m=K.mean(0);g=K.mean();K=K-m[None,:]-m[:,None]+g;Q=Q-Q.mean(1,keepdims=True)-m[None,:]+g;t=np.trace(K)/len(K)
    return (K/t,Q/t) if t>1e-12 else (np.zeros_like(K),np.zeros_like(Q))
def predict(pair,y,alpha):
    K,Q=pair;u=y.mean(0);b=solve((K+K.T)*.5+alpha*np.eye(len(K)),y-u,assume_a='pos',check_finite=False);return u+Q@b

def r2(y,p):
    y=np.asarray(y);p=np.asarray(p);den=np.sum((y-y.mean(0))**2,axis=0);err=np.mean(np.sum((p-y)**2,axis=1),axis=0);return np.divide(den-err,den,out=np.full_like(den,np.nan,dtype=float),where=den>1e-14)

def bootstrap_indices(groups,B):
    rng=np.random.default_rng(21001);u=np.unique(groups);idx=[np.flatnonzero(groups==k) for k in u];return [np.concatenate([idx[j] for j in rng.integers(0,len(u),len(u))]) for _ in range(B)]

def delta(y,ref,candidate,inds):
    diff=np.mean((ref-y)**2-(candidate-y)**2,axis=0);den=np.sum((y-y.mean(0))**2,axis=0);v=np.divide(diff.sum(0),den,out=np.full_like(den,np.nan,dtype=float),where=den>1e-14);bs=[]
    for ix in inds:
        z=y[ix];d=((z-z.mean(0))**2).sum(0);bs.append(np.divide(diff[ix].sum(0),d,out=np.full_like(d,np.nan,dtype=float),where=d>1e-14))
    with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);ci=np.nanquantile(bs,[.025,.975],axis=0)
    return {'delta_R2':v,'CI95':ci}

def run(X,D,y,groups,a,base=None):
    n=len(y);S=len(a.seeds);rec={k:{m:np.full((S,n,18),np.nan) for m in ('Linear','RBF')} for k in SPACES};mean=np.full((S,n,18),np.nan)
    keys=['Mean','Cal_F all']+['Single/'+s for s in NAMES]+['Drop/'+s for s in NAMES]+['Band/'+w for w in WINDOWS]+['Drop band/'+w for w in WINDOWS]+['Recovered/'+k for k in SPACES]
    if base:keys+=['Model B','Model B + Cal_F']+['Model B + '+w for w in WINDOWS]
    prop={k:np.full((S,n),np.nan) for k in keys};foldlog=[]
    sets=[(seed,group_splits(groups,a.outer_folds,seed)) for seed in a.seeds]
    for si,(seed,folds) in enumerate(sets):
        for fi,(tr,te) in enumerate(tqdm(folds,desc=f'21a seed {seed}',unit='fold')):
            foldlog.append({'seed':seed,'fold':fi,'train':tr,'test':te});mean[si,te]=D[tr].mean(0);prop['Mean'][si,te]=y[tr].mean()
            for k in SPACES:
                K=kernels(X[k],tr,te)
                for mode in ('Linear','RBF'):rec[k][mode][si,te]=predict(K[mode],D[tr],MAP_ALPHA)
                # Cross-fitted training predictions for secondary property model;
                # never use in-sample translator outputs or outer-test labels.
                inner=group_splits(groups[tr],min(a.inner_folds,len(np.unique(groups[tr]))),seed+fi+9001);oof=np.full((len(tr),18),np.nan)
                for it,iv in inner:oof[iv]=predict(kernels(X[k],tr[it],tr[iv])['RBF'],D[tr[it]],MAP_ALPHA)
                if not np.isfinite(oof).all():raise ValueError('Incomplete inner recovery OOF')
                xx=np.vstack([oof,rec[k]['RBF'][si,te]]);p=kernels(xx,np.arange(len(tr)),np.arange(len(tr),len(xx)))['RBF'];prop['Recovered/'+k][si,te]=predict(p,y[tr],PROP_ALPHA)
            def pp(cols):return predict(kernels(D[:,cols],tr,te)['RBF'],y[tr],PROP_ALPHA)
            prop['Cal_F all'][si,te]=pp(np.arange(18))
            for j,s in enumerate(NAMES):
                prop['Single/'+s][si,te]=pp([j]);prop['Drop/'+s][si,te]=pp(np.delete(np.arange(18),j))
            for j,w in enumerate(WINDOWS):
                c=np.arange(j*6,(j+1)*6);prop['Band/'+w][si,te]=pp(c);prop['Drop band/'+w][si,te]=pp(np.setdiff1d(np.arange(18),c))
            if base:
                F,B=base(tr,te);prop['Model B'][si,te]=predict(B,y[tr],MODEL_B_ALPHA)
                for label,cols in [('Cal_F',np.arange(18))]+[(w,np.arange(j*6,(j+1)*6)) for j,w in enumerate(WINDOWS)]:
                    K,Q=kernels(D[:,cols],tr,te)['RBF'];trace=np.trace(K);s=CAL_WEIGHT*np.trace(F[0])/trace if trace>1e-12 else 0.;p=(B[0]+s*K,B[1]+s*Q);prop['Model B + '+label][si,te]=predict(p,y[tr],MODEL_B_ALPHA)
    if not all(np.isfinite(v).all() for z in rec.values() for v in z.values()) or not all(np.isfinite(v).all() for v in prop.values()):raise ValueError('Incomplete outer OOF')
    inds=bootstrap_indices(groups,a.bootstrap);rs={k:{m:{'R2':r2(D,p),'MAE':np.mean(abs(p-D),axis=(0,1)),'gain_vs_fold_mean':delta(D,mean,p,inds)} for m,p in z.items()} for k,z in rec.items()};ps={k:{'R2':r2(y,p),'MAE':np.mean(abs(p-y))} for k,p in prop.items()}
    sensitivity={s:{'single_R2':ps['Single/'+s]['R2'],'drop_loss':delta(y,prop['Drop/'+s],prop['Cal_F all'],inds),'spearman_descriptive':float(spearmanr(D[:,j],y).statistic) if np.ptp(D[:,j])>1e-12 else None} for j,s in enumerate(NAMES)}
    band={w:{'single_R2':ps['Band/'+w]['R2'],'drop_loss':delta(y,prop['Drop band/'+w],prop['Cal_F all'],inds)} for w in WINDOWS}
    model_gain={k:delta(y,prop['Model B'],v,inds) for k,v in prop.items() if k.startswith('Model B + ')} if base else {}
    return {'recovery':rs,'fold_mean_R2':r2(D,mean),'property':ps,'descriptor_sensitivity':sensitivity,'band_sensitivity':band,'model_B_gain':model_gain,'folds':foldlog,'OOF_recovery':rec,'OOF_fold_mean':mean,'OOF_property':prop}

def draw(out,audit,path,dpi):
    # Plot-only revision: no changes to the cohort, metrics, or model definitions.
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.,'font.family':'DejaVu Sans','axes.titlesize':13,'axes.labelsize':11})
    fig,ax=plt.subplots(3,2,figsize=(16.4,15.4),layout='constrained',gridspec_kw={'height_ratios':[1.30,1.30,1.0]})
    fig.get_layout_engine().set(w_pad=.12,h_pad=.10,wspace=.08,hspace=.08)
    axs=ax.ravel();colors=['#4779a9','#308e85','#c57d57']
    def descriptor_axis(aa,heat=False):
        # One line per feature, and one independent band label per six rows.
        aa.set(yticks=np.arange(18),yticklabels=list(LABELS)*3,ylim=(17.5,-.5))
        aa.tick_params(axis='y',labelsize=9,pad=5,length=0)
        for j,(band,color) in enumerate(zip(WINDOWS,colors)):
            aa.annotate(band.replace('-','–'),xy=(0,j*6+2.5),xycoords=aa.get_yaxis_transform(),xytext=(-86,0),textcoords='offset points',ha='right',va='center',fontsize=10,fontweight='semibold',color=color,annotation_clip=False,clip_on=False)
            if j:
                aa.axhline(j*6-.5,color='white' if heat else '#bcbcbc',lw=2 if heat else .8,zorder=4)
    for k,mode in enumerate(('RBF','Linear')):
        aa=axs[k];m=np.stack([out['recovery'][s][mode]['R2'] for s in SPACES]);im=aa.imshow(m.T,aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1)
        aa.set(xticks=range(3),xticklabels=SPACES,title=f'{chr(97+k)} | Cal_F recovery ({mode})');descriptor_axis(aa,heat=True)
        for j,i in np.ndindex(18,3):
            v=m[i,j];aa.text(i,j,f'{v:.2f}' if np.isfinite(v) else 'NA',ha='center',va='center',fontsize=9,color='white' if abs(v)>.65 else '#222222')
        fig.colorbar(im,ax=aa,shrink=.86,pad=.025,label='OOF R²')
    aa=axs[2];v=[out['descriptor_sensitivity'][s]['single_R2'] for s in NAMES];aa.barh(range(18),v,color=np.repeat(colors,6),height=.70);aa.set(xlabel='OOF R²',title='c | Single-descriptor CO₂ prediction');descriptor_axis(aa);aa.axvline(0,color='.5',lw=.8)
    aa=axs[3];v=[out['descriptor_sensitivity'][s]['drop_loss']['delta_R2'] for s in NAMES];ci=np.array([out['descriptor_sensitivity'][s]['drop_loss']['CI95'] for s in NAMES]);aa.barh(range(18),v,color=np.repeat(colors,6),alpha=.8,height=.70);aa.hlines(range(18),ci[:,0],ci[:,1],color='#333333',lw=1);aa.set(xlabel='R²(all) − R²(without feature)',title='d | Conditional descriptor sensitivity');descriptor_axis(aa);aa.axvline(0,color='.5',lw=.8)
    aa=axs[4];q=out['property'];keys=['Mean','Cal_F all']+['Recovered/'+k for k in SPACES]+['Band/'+w for w in WINDOWS]+(['Model B','Model B + Cal_F'] if 'Model B' in q else []);v=[q[k]['R2'] for k in keys];aa.barh(range(len(keys)),v,color=['#999999','#4779a9']+colors+colors+(['#999999','#308e85'] if 'Model B' in q else []),height=.72);aa.set(yticks=range(len(keys)),yticklabels=[k.replace('Recovered/','Recovered / ').replace('Band/','Band / ') for k in keys],xlabel='OOF CO₂ R²',title='e | Observed vs recovered Cal_F');aa.invert_yaxis();aa.axvline(0,color='.5',lw=.8)
    aa=axs[5];g=out['model_B_gain'];keys=list(g) if g else list(WINDOWS);data=[g[k] for k in keys] if g else [out['band_sensitivity'][k]['drop_loss'] for k in keys];v=[z['delta_R2'] for z in data];ci=np.asarray([z['CI95'] for z in data]);aa.barh(range(len(keys)),v,color=['#308e85' if x>=0 else '#c57d57' for x in v],height=.68);aa.hlines(range(len(keys)),ci[:,0],ci[:,1],color='#333333');aa.set(yticks=range(len(keys)),yticklabels=[k.replace('Model B + ','') for k in keys],xlabel='Paired ΔR²',title='f | Added Cal_F on Model B' if g else 'f | Band deletion sensitivity');aa.invert_yaxis();aa.axvline(0,color='.5',lw=.8)
    for aa in axs[2:]:aa.grid(axis='x',alpha=.15);aa.set_axisbelow(True)
    fig.suptitle(f'4_latent_21a | Calculated FTIR descriptor learnability\nALS λ=10⁴ · complete cases · {audit["final_items"]} Items / {audit["final_spectra"]} spectra · canonical-group CV',fontsize=17,fontweight='bold');fig.savefig(path,dpi=dpi,facecolor='white');plt.close(fig)

def redraw(a):
    # Import only the packages required to render a completed report.
    global np,plt
    import numpy as np
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    src=locate('4_latent_21a_outputs/'+STEM+'.json',a.plot_only or None)
    j=read(src)
    if j.get('experiment')!=STEM or j.get('Cal_F_definition',{}).get('columns')!=NAMES or 'results' not in j:
        raise ValueError('Expected a completed 21a results JSON with the original 18 Cal_F columns.')
    dst=Path(a.out_dir or src.parent);dst.mkdir(parents=True,exist_ok=True);png=dst/(STEM+'.png')
    draw(j['results'],j['cohort'],png,a.dpi)
    print(f'Redrawn PNG: {png}\nSource JSON unchanged: {src}',flush=True)

def jsonify(v):
    if isinstance(v,np.ndarray):return jsonify(v.tolist())
    if isinstance(v,np.generic):return jsonify(v.item())
    if isinstance(v,float):return v if np.isfinite(v) else None
    if isinstance(v,dict):return {str(k):jsonify(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [jsonify(x) for x in v]
    if isinstance(v,Path):return str(v)
    return v

def selftest(a):
    import tempfile
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory() as td:
        q=Path(td);x=np.arange(380.,4001.,5.);y=.01+.00001*x
        for center in (1155,1770,3300):y+=np.exp(-.5*((x-center)/20)**2)
        np.savetxt(q/'1.csv',np.c_[x,y],delimiter=',');np.savetxt(q/'2.csv',np.c_[x[x<3100],y[x<3100]],delimiter=',');np.savetxt(q/'3.csv',np.c_[x,y],delimiter=',');(q/'graphs.csv').write_text('1,10\n2,20\n3,20\n')
        # A missing native point may make a gap exceed three steps. The default
        # must not reject a whole window merely for this extra heuristic.
        sparse_x=~((x>1140)&(x<1165));z0,_,_=extract_cal_f(x[sparse_x],y[sparse_x]);z3,why3,_=extract_cal_f(x[sparse_x],y[sparse_x],3);assert np.isfinite(z0).all() and not np.isfinite(z3[:6]).any() and 'gap' in why3[WINDOWS[0]]
        D,c,good,audit=cal_f(SimpleNamespace(data_dir=q,graphs=q/'graphs.csv',ordinate='absorbance'),['20','10']);assert good.tolist()==[False,True] and c.tolist()==[2,1] and np.isfinite(D[1]).all() and np.isnan(D[0]).all();assert audit['individually_complete_spectra']==2 and audit['Cal_F_complete_spectra']==1
    rng=np.random.default_rng(21);n=60;g=np.repeat(np.arange(30),2);x=rng.normal(size=(n,6));D=rng.normal(size=(n,18));D[:,0]=x[:,0]+rng.normal(size=n)*.05;y=D[:,0]+rng.normal(size=n)*.05;X={'RDKit':x,'Polymer':rng.normal(size=(n,8)),'Chain':rng.normal(size=(n,10))};a.seeds=[40];a.bootstrap=30
    def base(tr,te):p=kernels(X['RDKit'],tr,te)['RBF'];return p,p
    out=run(X,D,y,g,a,base);assert out['recovery']['RDKit']['Linear']['R2'][0]>.8;assert out['descriptor_sensitivity'][NAMES[0]]['single_R2']>.5
    with tempfile.TemporaryDirectory() as td:draw(out,{'final_items':n,'final_spectra':n},Path(td)/'test.png',100);json.dumps(jsonify(out),allow_nan=False)
    print('SELF-TEST PASSED (synthetic only)')

def main():
    a=parse()
    if a.plot_only is not None:return redraw(a)
    imports();t=time.time()
    with threadpool_limits(limits=a.threads):
        if a.self_test:return selftest(a)
        hp=locate('4_latent_19h_overfitting_audit_and_ftir_landscape.py',a.reference_19h);native=load_module(hp)
        m,mp=native.imp(a.reference_19a or ROOT/'4_latent_19a_property_learnability_audit.py','stage21a_19a')
        b,bp=native.imp(a.reference_19b or ROOT/'4_latent_19b_full_spectrum_conditional_learnability.py','stage21a_19b')
        g,gp=native.imp(a.reference_19g or ROOT/'4_latent_19g_kernel_latent_space_interpretation.py','stage21a_19g')
        _,raw,cache=m.load(a,ROOT);ids=[idstr(i) for i in raw['ids']];blocks=m.blocks(raw);y=np.asarray(raw['y'],float);grid=np.asarray(raw['grid'],float);source=raw['source']
        counts=np.bincount(np.asarray(raw['inv'],int),minlength=len(ids));D,count,good,audit=cal_f(a,ids,counts,source.get('graphs_sha256'))
        print(f'Cal_F strict complete cases: {good.sum()}/{len(ids)} Items; {count[good].sum()}/{count.sum()} mapped spectra',flush=True);print('Excluded Items:',[z['Item'] for z in audit['spectral_exclusions']],flush=True)
        print('Individual spectra with all 18 descriptors:',audit['individually_complete_spectra'],flush=True)
        print('Spectra above 3-step gap (audit):',audit['native_gap_audit']['spectra_above_3_steps'],flush=True)
        print('Items that would pass legacy 3-step gate:',audit['native_gap_audit']['items_retained_under_legacy_3_step_gate'],flush=True)
        print('Failure reasons:',audit['failure_reason_counts'],flush=True)
        ds=Path(a.dataset or Path(source['Bath_root'])/'data'/'bath1709'/'Dataset.csv')
        if source.get('Dataset_sha256') and sha(ds)!=source['Dataset_sha256']:raise ValueError('Dataset hash mismatch')
        groups=canonical(ds,ids);chain_cols=np.unique(np.r_[m.groups()['N3'],m.groups()['N5']]).astype(int)
        if len(chain_cols)!=194:raise ValueError('Unexpected N3+N5 definition')
        X={'RDKit':np.asarray(blocks['RDKit'],float),'Polymer':np.asarray(blocks['Polymer'],float),'Chain':np.asarray(blocks['Chain'][:,chain_cols],float)}
        avail=(groups!='')&np.isfinite(y)
        for k in SPACES:avail&=np.isfinite(X[k]).any(1)
        keep=good&avail;ix=np.flatnonzero(keep);audit['additional_exclusions']=[{'Item':ids[i],'all_spectra_removed':int(count[i]),'invalid_canonical':bool(groups[i]==''),'missing_latent':[k for k in SPACES if not np.isfinite(X[k][i]).any()],'invalid_CO2':bool(not np.isfinite(y[i]))} for i in np.flatnonzero(good&~avail)];audit.update(final_items=int(keep.sum()),final_spectra=int(count[keep].sum()),independent_canonical_groups=int(len(np.unique(groups[keep]))),retained_item_ids=np.asarray(ids)[keep],retained_spectrum_counts=count[keep],latent_missing_coordinates={k:int((~np.isfinite(X[k][keep])).sum()) for k in SPACES});audit['final_graph_ids']=[gid for gid,item in audit['graph_item_pairs'] if item in set(np.asarray(ids)[keep])]
        insufficient=len(ix)<max(20,a.outer_folds*3) or audit['independent_canonical_groups']<a.outer_folds
        if a.check_inputs or insufficient:
            dst=Path(a.out_dir or ROOT/'4_latent_21a_outputs');dst.mkdir(parents=True,exist_ok=True);qc=dst/(STEM+'_input_audit.json')
            qc.write_text(json.dumps(jsonify({'revision':'v2.1-native-gap-audit','parameters':vars(a),'cohort':audit,'Cal_F_values':D[ix],'status':'insufficient' if insufficient else 'ready'}),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8')
            print(f'Input audit: {qc}',flush=True)
            if insufficient:raise ValueError('Insufficient complete structures; see saved input audit for exact causes; no model fitted')
            return
        print(f'Final: {len(ix)} Items, {audit["final_spectra"]} spectra, {audit["independent_canonical_groups"]} canonical groups',flush=True)
        def base(tr,te):
            pairs,_,_,_,_=native.build(m,b,g,blocks,grid,ix[tr],ix[te]);return pairs['FTIR B'],pairs['Model B']
        out=run({k:v[ix] for k,v in X.items()},D[ix],y[ix],groups[ix],a,base)
        report={'experiment':STEM,'revision':'v2.1-native-gap-audit','parameters':vars(a),'source_hashes':{'19h':sha(hp),'19a':sha(mp),'19b':sha(bp),'19g':sha(gp),'Dataset':sha(ds)},'representation_source':source,'representation_cache':cache,'Cal_F_definition':{'windows':WINDOWS,'support':SUPPORT,'feature_order':FEATURES,'columns':NAMES,'baseline':'Native nonuniform-grid ALS, lambda=10000, p=.01, 15 iterations; spacing normalized by median; no uniform resampling','integration':'Native points plus exact boundary interpolation; positive area moments; peak count uses height/prominence threshold max(3 noise, 5% support range, 1e-12), two-point distance','max_gap_steps_hard_limit':a.max_gap_steps,'aggregation':'arithmetic Item mean across ALL mapped spectra after complete-case filtering','values':D[ix]},'cohort':audit,'canonical_groups':groups[ix],'CO2_log10_Barrer':y[ix],'latent_dimensions':{k:v.shape[1] for k,v in X.items()},'chain_columns':chain_cols,'models':{'map_alpha':MAP_ALPHA,'property_alpha':PROP_ALPHA,'Model_B_alpha':MODEL_B_ALPHA,'Cal_F_additive_trace_weight':CAL_WEIGHT},'results':out,'limitations':['Fresh native-grid extraction differs from former 20a2 processed-grid extraction. Sample counts need not match. Default ordinate assumes positive-up absorbance; verify original units; use explicit transmittance option if appropriate.','Missing or malformed spectra, insufficient support, undefined moments and count mismatches remove the entire Item. Native gaps are audited; default has no extra hard gap exclusion; optional threshold is a sensitivity run. Trapezoidal integration spans measured gaps, and unresolved narrow peaks cannot be recovered. A finite zero peak count is valid. No Cal_F imputation.','Raw graph IDs mapped explicitly; legacy loader count/hash checks do not establish individual spectrum identity beyond its recorded mapping.','Canonical repeat-unit grouping is not polymer-family holdout. Fixed kernels and hyperparameters; descriptive sensitivity is not causation.','Partial structural coordinates use fold-local median imputation; no extra Morgan predictor. Model B retains historical internal masks and processed FTIR.','Recovered-only property models use inner group-cross-fitted training predictions and outer test predictions. Model B + Cal_F uses measured descriptors. Bootstrap is paired by canonical group, nominal intervals not multiplicity-adjusted.'], 'elapsed_seconds':time.time()-t}
        dst=Path(a.out_dir or ROOT/'4_latent_21a_outputs');dst.mkdir(parents=True,exist_ok=True);png=dst/(STEM+'.png');js=dst/(STEM+'.json');payload=json.dumps(jsonify(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
        if len(payload)>10_000_000:raise RuntimeError('JSON exceeds 10 MB')
        draw(out,audit,png,a.dpi);js.write_bytes(payload);print(f'PNG: {png}\nJSON: {js} ({len(payload):,} bytes)',flush=True)

if __name__=='__main__':main()
