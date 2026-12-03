#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5_latent 4c: property-complementary latent fusion.
Requires unchanged Stage 4b and 3e scripts alongside this file.
No historical 4_latent outputs or historical window weights are used.
All maps, conditional residuals, component selection and tuning are nested by group.
"""
from __future__ import annotations
import argparse, importlib.util, json, hashlib, sys, re
from pathlib import Path
from copy import copy
import numpy as np
from scipy.stats import spearmanr, rankdata
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

NAME='5_latent_4c_property_complementary_latent_fusion'
PARENT=Path(__file__).resolve().with_name('5_latent_4b_selective_multimodal_kernel_fusion.py')
COLORS=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#8491B4']
SPACES=['FTIR full','Fine core','Fine full','RDKit','Polymer','Chain']
MODELS=['A: Ridge1 baseline','B: Shared-axis compression','C: Local FTIR axes','D: Conditional residual axes','E: Sparse complementary fusion']
FAMILY=np.array([0,0,0,1,2,3]); EPS=1e-12; LIMIT=10_000_000

def load4b():
    if not PARENT.is_file():raise FileNotFoundError(f'Place unchanged 4b alongside 4c: {PARENT}')
    s=importlib.util.spec_from_file_location('stage4b',PARENT); b=importlib.util.module_from_spec(s);sys.modules[s.name]=b;s.loader.exec_module(b);return b

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--input-1a',type=Path);p.add_argument('--input-3a',type=Path);p.add_argument('--input-4b',type=Path);p.add_argument('--out-dir',type=Path)
    p.add_argument('--wavenumbers',type=Path,help='Optional exact FTIR column-ordered grid (.npy, JSON array, or one-column text)');p.add_argument('--window-width',type=float,default=200.);p.add_argument('--window-origin',type=float,default=0.);p.add_argument('--min-window-points',type=int,default=8)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--teacher-folds',type=int,default=3)
    p.add_argument('--alphas',nargs='+',type=float,default=[.001,.01,.1,1.,10.,100.]);p.add_argument('--gamma-factors',nargs='+',type=float,default=[.125,.5,1.,2.,8.]);p.add_argument('--axis-alpha',type=float,default=1.,help='Fixed ridge penalty for local/conditional directions on equal-RMS coordinates');p.add_argument('--residual-alpha',type=float,default=1.,help='Fixed KRR penalty for cross-fitted other-family predictions')
    p.add_argument('--redundancy-cutoffs',nargs='+',type=float,default=[.05,.15,.30]);p.add_argument('--extra-weights',nargs='+',type=float,default=[.15,.30,.50]);p.add_argument('--max-selected',type=int,default=3);p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--scaling-mode',choices=['stable','original'],default='stable');p.add_argument('--scale-floor-relative',type=float,default=.001);p.add_argument('--z-limit',type=float,default=5.);p.add_argument('--residual-weight',type=float,default=.5,help=argparse.SUPPRESS)
    p.add_argument('--plot-dpi',type=int,default=600);p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--replot-json',type=Path);p.add_argument('--ad-only',action='store_true',help='Analyze existing 4c JSON without loading parent scripts or retraining')
    a=p.parse_args();a.root=a.root.resolve();a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json';a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json';a.out_dir=a.out_dir or a.root/('5_latent_4c_self_test_outputs' if a.self_test else '5_latent_4c_outputs')
    for k in ['alphas','gamma_factors','redundancy_cutoffs','extra_weights']:
        v=sorted(set(getattr(a,k)));setattr(a,k,v)
        if not v or not np.isfinite(v).all() or min(v)<=0:p.error(f'Invalid {k}')
    if max(a.extra_weights)>=1 or max(a.redundancy_cutoffs)>=1 or min(a.outer_folds,a.inner_folds,a.teacher_folds)<2 or min(a.threads,a.min_window_points,a.max_selected)<1 or a.bootstrap<0 or a.plot_dpi<72 or not a.seeds or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not 0<a.scale_floor_relative<=1 or not np.isfinite([a.window_width,a.window_origin,a.axis_alpha,a.residual_alpha,a.z_limit]).all() or min(a.window_width,a.axis_alpha,a.residual_alpha,a.z_limit)<=0:p.error('Invalid settings')
    return a

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def wave_grid(d,a):
    """Never invent a physical grid from dimension/range. Only explicit axis metadata."""
    n=np.asarray(d['A'][0]).shape[1]
    def valid(v):
        try:x=np.asarray(v,float)
        except (TypeError,ValueError):return None
        if x.shape!=(n,) or not np.isfinite(x).all() or x.min()<100 or x.max()>10000 or not (np.all(np.diff(x)>0) or np.all(np.diff(x)<0)):return None
        return x
    if a.wavenumbers:
        p=a.wavenumbers
        if p.suffix.lower()=='.npy':v=np.load(p,allow_pickle=False)
        elif p.suffix.lower()=='.json':v=json.loads(p.read_text(encoding='utf-8'))
        else:v=np.loadtxt(p,delimiter=',' if p.suffix.lower()=='.csv' else None)
        x=valid(v)
        if x is None:raise ValueError(f'Invalid wavenumber grid: require {n} ordered unique physical coordinates')
        return x,{'source':str(p.resolve()),'sha256':sha(p),'mapping':'user-supplied exact FTIR feature column order; not independently confirmed'}
    if a.self_test:return np.linspace(400,4000,n),{'source':'synthetic only'}
    # Stage 1a stores the exact original column-order grid at this key.
    # Stage 3e selects rows only, keeping the original FTIR columns unchanged.
    if a.input_1a.is_file():
        j=json.loads(a.input_1a.read_text(encoding='utf-8-sig'))
        if 'FTIR_grid_cm1' in j:
            x=valid(j['FTIR_grid_cm1'])
            if x is None:raise ValueError('Invalid 1a FTIR_grid_cm1: expected exact physical coordinates matching FTIR full')
            raw=np.asarray(j['reconstructed_Item_blocks']['FTIR'],float)
            lookup={str(k):i for i,k in enumerate(j['cohort']['item_ids'])}
            ix=[lookup[str(k)] for k in d['ids']]
            loaded=np.asarray(d['A'][0],float)
            if raw.ndim!=2 or raw.shape[1]!=n or raw[ix].shape!=loaded.shape or not np.array_equal(raw[ix],loaded,equal_nan=True):
                raise ValueError('1a FTIR columns/rows do not match the loaded FTIR full matrix')
            return x,{'source':str(a.input_1a.resolve()),'key':'FTIR_grid_cm1','sha256':sha(a.input_1a),'mapping':'verified exact original FTIR column order against 1a raw Item matrix'}
    hits=[]
    def walk(obj,path,origin):
        if not isinstance(obj,dict):return
        for k,v in obj.items():
            key=re.sub(r'[^a-z0-9]','',str(k).lower());loc=path+[str(k)]
            # Only explicitly wavenumber-named vectors, no generic x/grid/axis guesses.
            if 'wavenumber' in key or key in ('wn','wncm1','wnaxis','wncommon','wncmminus1','ftirwn','ftirwncm1','ftirwavenumbergrid','commonwn','commonwavenumber','commonwavenumbers','ftirgridcm1'):
                x=valid(v)
                if x is not None:hits.append((x,origin,'.'.join(loc)))
            if isinstance(v,dict):walk(v,loc,origin)
    walk(d,[],'3e loader')
    for p in (a.input_1a,a.input_3a):
        if p.is_file():walk(json.loads(p.read_text(encoding='utf-8')),[],str(p.resolve()))
    if not hits:raise ValueError('No explicit FTIR wavenumber vector found. Supply --wavenumbers with the exact original 1a FTIR column-order grid (not a sorted or approximate reconstruction).')
    x,origin,key=hits[0]
    if any(not np.array_equal(x,h[0]) for h in hits[1:]):raise ValueError('Conflicting physical grids found; supply verified --wavenumbers in exact FTIR column order.')
    return x,{'source':origin,'key':key,'matching_candidates':[{'source':h[1],'key':h[2]} for h in hits],'mapping':'explicit metadata; assumes 3e retains 1a FTIR column order; verify against 1a loader'}

def windows(wn,a):
    # Fixed nonoverlapping physical bins; merge short edges with their neighbor.
    k=np.floor((wn-a.window_origin)/a.window_width).astype(int);parts=[np.flatnonzero(k==v) for v in sorted(set(k))]
    while len(parts)>1 and min(map(len,parts))<a.min_window_points:
        j=next(i for i,v in enumerate(parts) if len(v)<a.min_window_points);other=1 if j==0 else j-1;lo,hi=sorted((j,other));parts[lo]=np.sort(np.r_[parts[lo],parts[hi]]);del parts[hi]
    if len(parts)<2 or min(map(len,parts))<a.min_window_points:raise ValueError('Not enough physical windows; adjust --window-width / --min-window-points')
    assert np.array_equal(np.sort(np.concatenate(parts)),np.arange(len(wn)))
    return parts,[f'{wn[ix].min():.0f}-{wn[ix].max():.0f}' for ix in parts]

def ridge_axis(U,V,y,alpha,b):
    """Direction is fit on train; sign oriented by training covariance only."""
    U,V=b.normalize(np.asarray(U,float),np.asarray(V,float));yc=y-y.mean()
    coef=U.T@np.linalg.solve(U@U.T+alpha*np.eye(len(U)),yc)
    z=U@coef[:,None];t=V@coef[:,None]
    return b.normalize(z,t)

def local_preprocess(X,tr,te,a,b):
    """Independent window standardization; raw grid is not altered or silently dropped."""
    X=np.asarray(X,float);U=X[tr].copy();V=X[te].copy();med=np.zeros(U.shape[1]);good=np.isfinite(U).any(0)
    if good.any():med[good]=np.nanmedian(np.where(np.isfinite(U[:,good]),U[:,good],np.nan),axis=0)
    U=np.where(np.isfinite(U),U,med);V=np.where(np.isfinite(V),V,med);mu=U.mean(0);sd=U.std(0);positive=sd[sd>EPS]
    floor=max(EPS,a.scale_floor_relative*np.median(positive)) if len(positive) else EPS
    scale=np.maximum(sd,floor if a.scaling_mode=='stable' else EPS);U=(U-mu)/scale;V=(V-mu)/scale
    if a.scaling_mode=='stable':U=np.clip(U,-a.z_limit,a.z_limit);V=np.clip(V,-a.z_limit,a.z_limit)
    U[:,~good]=0;V[:,~good]=0
    return b.normalize(U,V)

def conditional_targets(d,tr,a,e,b,seed):
    """Cross-fit prediction from the other three physical families, not in-sample residuals.
    Fixed linear HD KRR is a nuisance estimator, not the final model or a proof of independence.
    """
    g=np.asarray(d['groups']);y=np.asarray(d['y']);n=len(tr);loc={int(v):i for i,v in enumerate(tr)};p=np.full((4,n),np.nan)
    for it,iv in e.splits(g,tr,min(a.teacher_folds,len(set(g[tr]))),seed):
        it=np.asarray(it);iv=np.asarray(iv);assert not set(g[it])&set(g[iv]);assert set(it)|set(iv)<=set(tr)
        ks=[]
        for j,X in enumerate(d['A']):
            U,V=e.prepare(X,it,iv,d['coverage'][j],a)['hd'];ks.append(b.kernel(*b.normalize(U,V),'LIN',1.))
        family=[b.combine(ks[:3],[1,1,1]),*ks[3:]]
        for f in range(4):
            K,L,_=b.combine([v for j,v in enumerate(family) if j!=f],[1,1,1]);p[f,[loc[int(v)] for v in iv]]=b.krr_path(K,L,y[it],[a.residual_alpha])[:,0]
    if not np.isfinite(p).all():raise RuntimeError('Incomplete group-cross-fitted nuisance prediction')
    return y[tr][None,:]-p

def orthogonalize(z,t,U,V,b):
    # Exact least-squares projection onto baseline score span (train only).
    c=np.linalg.pinv(U,rcond=1e-8)@z;r=z-U@c;s=t-V@c
    if np.linalg.norm(r)<=1e-8*max(1.,np.linalg.norm(z)):return np.zeros_like(r),np.zeros_like(s)
    return b.normalize(r,s)

def safe_corr(x,y):
    return float(spearmanr(x,y).statistic) if np.std(x)>EPS and np.std(y)>EPS else 0.

def alignment(U):
    return np.array([[safe_corr(U[:,i],U[:,j]) for j in range(U.shape[1])] for i in range(U.shape[1])])

def bank(d,tr,te,a,e,b,parts,seed):
    tr=np.asarray(tr);te=np.asarray(te);g=np.asarray(d['groups']);y=np.asarray(d['y']);assert not set(g[tr])&set(g[te])
    maps,audit=b.fit_maps(d,tr,te,a,e,seed)
    U=np.column_stack([m['Ridge1'][0][:,0] for m in maps]);V=np.column_stack([m['Ridge1'][1][:,0] for m in maps])
    base=b.combine([b.kernel(*m['Ridge1'],'LIN',1.) for m in maps],[1]*6)
    # B: truncated eigenbasis of the standardized six-axis score matrix.
    eig,Q=np.linalg.eigh(U.T@U/len(U));order=np.argsort(eig)[::-1];eig=np.maximum(eig[order],0.);Q=Q[:,order];compressed={};dims={}
    for t in a.redundancy_cutoffs:
        keep=eig>max(EPS,t*eig[0]);dims[t]=int(keep.sum())
        W=Q[:,keep] if keep.any() else Q[:,:1];compressed[t]=b.kernel(U@W,V@W,'LIN',1.)
    local=[];local_scores=[];res=[];res_scores=[];wr=[];wr_scores=[]
    r=conditional_targets(d,tr,a,e,b,seed+7919)
    for ix in parts:
        z,t=local_preprocess(np.asarray(d['A'][0])[:,ix],tr,te,a,b)
        q=ridge_axis(z,t,y[tr],a.axis_alpha,b);local.append(b.kernel(*q,'LIN',1.));local_scores.append(q[1][:,0])
        w=ridge_axis(z,t,r[0],a.axis_alpha,b);w=orthogonalize(*w,U,V,b);wr.append(b.kernel(*w,'LIN',1.));wr_scores.append(w[1][:,0])
    for j,m in enumerate(maps):
        q=ridge_axis(*m['HD'],r[FAMILY[j]],a.axis_alpha,b);q=orthogonalize(*q,U,V,b);res.append(b.kernel(*q,'LIN',1.));res_scores.append(q[1][:,0])
    # C adds local-window block; D adds six conditional residual axes (equal view weights).
    # E uses both local and conditional candidates, one joint budget, at most K directions.
    return {'base':base,'compressed':compressed,'dims':dims,'eigenvalues':eig,'local':local,'res':res,'wr':wr,'candidates':local+res+wr,'local_scores':np.array(local_scores),'res_scores':np.array(res_scores),'wr_scores':np.array(wr_scores),'base_scores':V.T,'train_alignment':alignment(U),'teacher_audit':audit,'nuisance_R2':[b.metrics(y[tr],y[tr]-z)[0] for z in r]}

def avg(parts,b):return b.combine(parts,np.ones(len(parts)))
def fused(z,c,b):
    m,t,w,ids=c
    if m=='A':return z['base']
    if m=='B':return z['compressed'][t]
    if m=='C':extra=avg(z['local'],b)
    elif m=='D':extra=avg(z['res'],b)
    elif m=='E':
        if not ids:return z['base']
        extra=avg([z['candidates'][i] for i in ids],b)
    else:raise ValueError(m)
    return b.combine([z['base'],extra],[1-w,w])

def optimize(inner,a,b,ncand):
    al=np.array(a.alphas);cache={};denom=sum(len(yv) for _,_,yv in inner)
    def ev(c):
        if c not in cache:
            loss=np.zeros(len(al))
            for z,yt,yv in inner:
                K,L,_=fused(z,c,b);pp=b.krr_path(K,L,yt,al);loss+=np.sum((pp-yv[:,None])**2,axis=0)
            i=int(np.argmin(loss));cache[c]=(float(loss[i]/denom),float(al[i]))
        return cache[c]
    def best(cs):return min(cs,key=lambda c:ev(c)[0])
    A=('A',0.,0.,());B=best([('B',t,0.,()) for t in a.redundancy_cutoffs]);C=best([('C',0.,w,()) for w in a.extra_weights]);D=best([('D',0.,w,()) for w in a.extra_weights]);E=('E',0.,0.,())
    for _ in range(min(a.max_selected,ncand)):
        new=best([E]+[('E',0.,w,tuple(sorted(E[3]+(i,)))) for i in range(ncand) if i not in E[3] for w in a.extra_weights])
        if new==E or ev(new)[0]>=ev(E)[0]-1e-12:break
        E=new
    return [(c,*ev(c)) for c in [A,B,C,D,E]],len(cache)

def reference(d,a,folds):
    p=a.input_4b or a.root/'5_latent_4b_outputs/5_latent_4b_selective_multimodal_kernel_fusion.json'
    if a.self_test:return None,None,None
    if not p.is_file():
        if a.input_4b:raise FileNotFoundError(p)
        return None,None,None
    j=json.loads(p.read_text(encoding='utf-8'));c=j['cohort'];pa=j['parameters'];keys=['seeds','outer_folds','inner_folds','teacher_folds','alphas','gamma_factors','scaling_mode','scale_floor_relative','z_limit']
    if not (j['experiment']=='5_latent_4b_selective_multimodal_kernel_fusion' and c['item_ids']==np.asarray(d['ids']).tolist() and c['canonical_groups']==np.asarray(d['groups']).tolist() and np.allclose(c['CO2_log10_barrer'],d['y']) and np.array_equal(j['oof']['outer_fold_id'],folds) and all(pa.get(k)==getattr(a,k) for k in keys) and all(j['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a'])):raise ValueError('4b reference does not match cohort, source hashes, folds or shared settings')
    q=np.asarray(j['oof']['predictions'],float);s=np.asarray(j['oof']['nested_selected_predictions'],float)
    if q.shape!=(len(a.seeds),6,len(d['y'])) or s.shape!=folds.shape or not np.isfinite(q).all() or not np.isfinite(s).all():raise ValueError('Invalid 4b reference predictions')
    return q[:,2],s,{'path':str(p.resolve()),'sha256':sha(p),'matched':True}

def fit(d,a,e,b):
    y=np.asarray(d['y'],float);g=np.asarray(d['groups']);n=len(y);ns=len(a.seeds)
    if len(d['A'])!=6:raise ValueError('Expected six Stage 3e spaces')
    # Match semantics, not exact capitalization of the parent labels.
    def key(s):
        s=re.sub(r'[^a-z0-9]','',str(s).lower())
        if 'fine' in s:return 'finecore' if 'core' in s else 'finefull' if 'full' in s else s
        if 'ftir' in s:return 'ftir'
        if 'rdkit' in s:return 'rdkit'
        if 'polymer' in s:return 'polymer'
        if 'chain' in s:return 'chain'
        return s
    if [key(s) for s in e.SPACES]!=[key(s) for s in ['FTIR full','FTIR fine_core','FTIR fine_full','RDKit','Polymer','Chain']]:raise ValueError(f'Unexpected space order: {e.SPACES}')
    wn,gridinfo=wave_grid(d,a);parts,labs=windows(wn,a);nw=len(parts);clabs=['Local '+v for v in labs]+['Residual '+v for v in SPACES]+['Conditional '+v for v in labs];nc=len(clabs)
    pred=np.full((ns,5,n),np.nan);chosen=np.full((ns,n),np.nan);folds=np.full((ns,n),-1,int);distance=np.full((ns,n),np.nan);adpct=np.full((ns,n),np.nan)
    bs=np.full((ns,6,n),np.nan);ls=np.full((ns,nw,n),np.nan);rs=np.full((ns,6,n),np.nan);ws=np.full((ns,nw,n),np.nan)
    rec=[];counts=np.zeros(nc,int);selected=np.zeros(5,int);dims=[];eig=[];align=[];extras=[];ab=np.full((ns,3,n),np.nan)
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(e.splits(g,np.arange(n),a.outer_folds,seed)):
            tr=np.asarray(tr);te=np.asarray(te);assert not set(g[tr])&set(g[te]);assert np.all(folds[si,te]<0);folds[si,te]=fi
            print(f'[4c] seed {seed} | outer {fi+1}/{a.outer_folds}',flush=True);inner=[]
            for ii,(it,iv) in enumerate(e.splits(g,tr,a.inner_folds,seed*1009+fi*37+17)):
                it=np.asarray(it);iv=np.asarray(iv);assert (set(it)|set(iv))<=set(tr) and not set(g[it])&set(g[iv]);inner.append((bank(d,it,iv,a,e,b,parts,seed*100003+fi*1009+ii*37+23),y[it],y[iv]))
            results,nconfig=optimize(inner,a,b,nc);aa=copy(a);aa.teacher_folds=a.inner_folds;z=bank(d,tr,te,aa,e,b,parts,seed*1009+fi*37+17)
            bs[si][:,te]=z['base_scores'];ls[si][:,te]=z['local_scores'];rs[si][:,te]=z['res_scores'];ws[si][:,te]=z['wr_scores'];eig.append(z['eigenvalues']);align.append(z['train_alignment']);dims.append(z['dims'][results[1][0][1]])
            choices=[]
            for m,(c,loss,alpha) in enumerate(results):
                K,L,_=fused(z,c,b);pred[si,m,te]=b.krr_path(K,L,y[tr],[alpha])[:,0];choices.append({'model':MODELS[m],'cutoff':c[1],'extra_weight':c[2],'candidate_indices':list(c[3]),'candidate_labels':[clabs[i] for i in c[3]],'alpha':alpha,'inner_mse':loss})
            best=int(np.argmin([v[1] for v in results]));selected[best]+=1;chosen[si,te]=pred[si,best,te];c,_,alpha=results[-1];extras.append(c[2]);counts[list(c[3])]+=1
            K,L,diag=fused(z,c,b);distance[si,te]=np.sqrt(np.maximum(diag[:,None]+np.diag(K)[None,:]-2*L,0.).min(1))
            adpct[si,te],adquant=train_ad_percentile(K,distance[si,te],g[tr])
            # Drop selected candidate classes, redistribute extra budget among surviving selected axes.
            for j,keep in enumerate([lambda i:i>=nw,lambda i:not nw<=i<nw+6,lambda i:i<nw+6]):
                ids=tuple(i for i in c[3] if keep(i));kk,ll,_=fused(z,('E',0.,c[2],ids),b);ab[si,j,te]=b.krr_path(kk,ll,y[tr],[alpha])[:,0]
            rec.append({'seed':seed,'fold':fi,'train_indices':tr,'test_indices':te,'choices':choices,'nested_selected':MODELS[best],'n_inner_configs':nconfig,'E_train_group_excluded_distance_quantiles_50_75_90_95_99':adquant,'retained_B_dimensions':dims[-1],'axis_eigenvalues':z['eigenvalues'],'train_axis_alignment':z['train_alignment'],'nuisance_crossfit_R2':z['nuisance_R2'],'teacher_audit':z['teacher_audit']})
            print(f'  E: {[clabs[i] for i in c[3]]} | extra={c[2]:.2f} | inner winner {MODELS[best]}',flush=True)
    if np.any(folds<0) or not all(np.isfinite(v).all() for v in [pred,chosen,distance,adpct,bs,ls,rs,ws,ab]):raise RuntimeError('Incomplete OOF')
    met=np.asarray([[b.metrics(y,p) for p in z] for z in pred]);sm=np.array([b.metrics(y,p) for p in chosen]);pairs=[(1,0),(2,0),(3,0),(4,0),(4,2),(4,3)];P=np.stack([pred[:,i] for i,j in pairs],1);Q=np.stack([pred[:,j] for i,j in pairs],1)
    refC,refF,refinfo=reference(d,a,folds);refmet=None;refboot=None
    if refC is not None:
        delta=float(np.max(np.abs(refC-pred[:,0])));refinfo['A_vs_4b_C_max_abs_oof_delta']=delta
        if delta>1e-7:raise ValueError(f'4c A does not reproduce matched 4b C: max abs difference {delta}')
        refmet=b.summary([b.metrics(y,v) for v in refF]);refboot=b.paired_boot(y,g,chosen[:,None,:],refF[:,None,:],a.bootstrap,429)
    # Spearman diagnostics: each seed separately (axes fitted fold-locally; no pooled train score claims).
    local_corr=np.asarray([[safe_corr(v,y) for v in row] for row in ls]);res_corr=np.asarray([[safe_corr(v,y) for v in row] for row in rs]);wr_corr=np.asarray([[safe_corr(v,y) for v in row] for row in ws]);cross=np.asarray([[[safe_corr(v,u) for u in q] for v in l] for l,q in zip(ls,bs)])
    # Axis sign: base follows parent Ridge; conditional directions follow nuisance residual target, not necessarily y.
    rank=np.zeros_like(distance)
    for si in range(ns):
        for fi in range(a.outer_folds):
            ix=np.flatnonzero(folds[si]==fi);rank[si,ix]=(rankdata(distance[si,ix])-.5)/len(ix)
    bins=np.minimum((rank*4).astype(int),3);err=np.abs(pred[:,-1]-y);domain={'rank_bin_mae':[float(err[bins==i].mean()) if np.any(bins==i) else None for i in range(4)],'rank_bin_n':[int((bins==i).sum()) for i in range(4)]}
    abmet=np.array([[b.metrics(y,p) for p in row] for row in ab]);drop=met[:,-1,0,None]-abmet[:,:,0]
    pars={k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','teacher_folds','alphas','gamma_factors','axis_alpha','residual_alpha','redundancy_cutoffs','extra_weights','max_selected','window_width','window_origin','min_window_points','bootstrap','scaling_mode','scale_floor_relative','z_limit']}
    return {'experiment':NAME,'revision':'1','target':a.target,'source':d['source'],'parent_script_sha256':sha(PARENT),'reference_4b':refinfo,'parameters':pars,'cohort':{'item_ids':d['ids'],'canonical_groups':g,'CO2_log10_barrer':y,'n_items':n,'n_canonical_groups':len(set(g))},'spectral_grid':{'wavenumbers_cm_inverse':wn,'provenance':gridinfo,'windows':[{'label':l,'column_indices':ix,'min_cm_inverse':wn[ix].min(),'max_cm_inverse':wn[ix].max()} for l,ix in zip(labs,parts)]},'panel_data':{'models':MODELS,'spaces':SPACES,'window_labels':labs,'candidate_labels':clabs,'metric_order':['R2','MAE','Spearman'],'metrics_per_seed':met,'metrics':b.summary(met),'nested_selected_metrics_per_seed':sm,'nested_selected_metrics':b.summary(sm),'nested_selection_counts':selected,'contrasts':{'labels':[f'{chr(65+i)} - {chr(65+j)}' for i,j in pairs],'delta_R2':b.summary(met[:,[i for i,j in pairs],0]-met[:,[j for i,j in pairs],0]),'bootstrap':b.paired_boot(y,g,P,Q,a.bootstrap)},'base_axis_train_alignment':b.summary(align),'base_axis_oof_alignment':b.summary([alignment(z.T) for z in bs]),'axis_eigenvalues':b.summary(eig),'B_retained_dimensions':dims,'local_oof_spearman':b.summary(local_corr),'conditional_window_oof_spearman':b.summary(wr_corr),'conditional_space_oof_spearman':b.summary(res_corr),'local_vs_base_oof_alignment':b.summary(cross),'E_candidate_selection_counts':counts,'E_extra_weights':extras,'E_ablation':{'labels':['Local FTIR','Space residual','Window residual'],'delta_R2':b.summary(drop),'bootstrap':b.paired_boot(y,g,np.repeat(pred[:,-1,None,:],3,axis=1),ab,a.bootstrap,427)},'reference_4b_metrics':refmet,'nested_vs_4b_bootstrap':refboot,'domain':domain},'oof':{'predictions':pred,'nested_selected_predictions':chosen,'outer_fold_id':folds,'base_axis_scores':bs,'local_axis_scores':ls,'conditional_space_scores':rs,'conditional_window_scores':ws,'E_ablation_predictions':ab,'E_nearest_kernel_distance':distance,'E_distance_within_fold_rank':rank,'E_train_distance_percentile':adpct},'outer_folds':rec,'plot_style':{'font':'Arial','dpi':a.plot_dpi,'palette':COLORS},'limitations':['A is matched 4b C (equal six-view linear Ridge1 kernels); B truncates score covariance eigenvectors, which changes regularization and is not proof of unique information.','Local windows are fixed physical bins without historical CO2-sensitive windows/weights; per-window preprocessing is independent train-only median/scale/clip, not a claim of exact parent preprocessing. Grid order must match original feature columns.','Conditional directions learn group-cross-fitted residuals of a fixed other-family linear HD nuisance model; then remove training linear projection onto the six base axes. They are conditional on that estimator, not causal or statistically independent information.','C and D add equal-weight banks to A with inner-selected extra budget. E selects at most K axes by greedy nested inner validation; empty set allowed. No generalization claim from selection counts alone.','Residual normalization can amplify small remaining variation; numerically degenerate axes set to zero. No RBF search in 4c: isolates information selection rather than kernel effects.','Ablation holds E choices and alpha fixed, redistributes extra budget among surviving candidates; not best retrained comparison.','Conditional group bootstrap uses fixed OOF predictions, not refitted models; multiple contrasts exploratory. Same cohort reused across stages, not independent confirmation.','OOF axis scores combine fold-specific supervised directions; correlation is descriptive. Domain ranks are relative to each held-out fold, not calibrated uncertainty.']}

def draw(r,path):
    p=r['panel_data'];colors=r['plot_style']['palette'];m=np.asarray(p['metrics']['mean']);sd=np.asarray(p['metrics']['sd']);labs=p['window_labels'];nw=len(labs);xx=np.arange(nw);nl=len(r['outer_folds']);x=np.arange(5)
    fig,axes=plt.subplots(3,3,figsize=(17,13),layout='constrained');ax=axes.ravel()
    def bars(a,v,s,labels,cs,ylabel):
        a.bar(range(len(v)),v,yerr=s,color=cs,edgecolor='white',linewidth=.5,error_kw={'ecolor':'#263754','capsize':3,'elinewidth':.8});a.set_xticks(range(len(v)),labels);a.set_ylabel(ylabel);a.grid(axis='y',alpha=.15);a.axhline(0,color='#8491B4',lw=.7)
    for i,(metric,title) in enumerate([(r'OOF $R^2$','(a) Group-split prediction'),('OOF MAE (log10 Barrer)','(b) Prediction error')]):
        bars(ax[i],m[:,i],sd[:,i],list('ABCDE'),colors[:5],metric);ax[i].set_title(title,loc='left')
        if p['reference_4b_metrics'] is not None:
            ax[i].axhline(p['reference_4b_metrics']['mean'][i],ls='--',lw=.9,color='#263754',label='4b nested selected');ax[i].legend(frameon=False,fontsize=8)
        for j,v in enumerate(m[:,i]):ax[i].annotate(f'{v:.3f}',(j,v+sd[j,i]),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
        ax[i].margins(y=.18)
    ax[0].axhline(.7,ls=':',lw=.8,color=colors[0])
    def delta(a,q,title):
        v=np.asarray(q['delta_R2']['mean']);x=np.arange(len(v));a.bar(x,v,color=[colors[2] if z>=0 else colors[0] for z in v]);boot=q['bootstrap']
        if boot is not None:
            ci=np.asarray(boot['ci95']);a.vlines(x,ci[:,0],ci[:,1],color='#263754',lw=.9);a.hlines(ci[:,0],x-.08,x+.08,color='#263754',lw=.9);a.hlines(ci[:,1],x-.08,x+.08,color='#263754',lw=.9)
        a.axhline(0,color='#8491B4',lw=.8);a.set_xticks(x,q['labels'],rotation=30,ha='right');a.set_ylabel(r'Paired $\Delta R^2$');a.set_title(title,loc='left');a.grid(axis='y',alpha=.15)
    delta(ax[2],p['contrasts'],'(c) Fusion contrasts (95% group CI)')
    cmap=LinearSegmentedColormap.from_list('signed',[colors[3],'#ffffff',colors[0]])
    a=ax[3];v=np.asarray(p['base_axis_oof_alignment']['mean']);im=a.imshow(v,vmin=-1,vmax=1,cmap=cmap);a.set_xticks(range(6),SPACES,rotation=40,ha='right');a.set_yticks(range(6),SPACES);a.set_title('(d) Ridge1 OOF score redundancy',loc='left')
    for i,j in np.ndindex(v.shape):a.text(j,i,f'{v[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(v[i,j])>.7 else '#263754')
    fig.colorbar(im,ax=a,shrink=.8,label='Spearman rho')
    a=ax[4]
    for k,c,label in [('local_oof_spearman',colors[0],'Local Ridge1'),('conditional_window_oof_spearman',colors[2],'Conditional residual')]:
        q=p[k];v=np.asarray(q['mean']);s=np.asarray(q['sd']);a.plot(xx,v,'o-',ms=3,lw=1,color=c,label=label);a.fill_between(xx,v-s,v+s,color=c,alpha=.15)
    a.axhline(0,color='#8491B4',lw=.8);a.set_xticks(xx,labs,rotation=65,ha='right',fontsize=7);a.set_xlabel(r'Wavenumber window (cm$^{-1}$)');a.set_ylabel('OOF Spearman rho vs. CO2');a.set_title('(e) Property information across FTIR',loc='left');a.legend(frameon=False,fontsize=8);a.grid(axis='y',alpha=.15)
    a=ax[5];v=np.asarray(p['local_vs_base_oof_alignment']['mean']).T;im=a.imshow(v,vmin=-1,vmax=1,cmap=cmap,aspect='auto');a.set_yticks(range(6),SPACES);a.set_xticks(xx,labs,rotation=65,ha='right',fontsize=7);a.set_xlabel(r'Wavenumber window (cm$^{-1}$)');a.set_title('(f) Local-to-global OOF alignment',loc='left');fig.colorbar(im,ax=a,shrink=.8,label='Spearman rho')
    a=ax[6];count=np.asarray(p['E_candidate_selection_counts']);a.bar(xx-.19,count[:nw],.37,color=colors[0],label='Local FTIR');a.bar(xx+.19,count[nw+6:],.37,color=colors[2],label='Conditional FTIR');a.set_xticks(xx,labs,rotation=65,ha='right',fontsize=7);a.set_xlabel(r'Wavenumber window (cm$^{-1}$)');a.set_ylabel('Selected outer folds');a.set_ylim(0,max(1,count.max())*1.22);a.set_title('(g) E sparse direction selections',loc='left');a.legend(frameon=False,fontsize=8);a.grid(axis='y',alpha=.15)
    # Inset reports the six non-window residual selections without hiding zeros.
    inset=a.inset_axes([.61,.56,.37,.39]);v=count[nw:nw+6];inset.bar(range(6),v,color=colors);inset.set_xticks(range(6),['Full','Core','Fine','RD','Poly','Chain'],rotation=55,ha='right',fontsize=6);inset.tick_params(axis='y',labelsize=6);inset.set_title('Space residuals',fontsize=7);inset.set_ylim(0,max(1,v.max())*1.2)
    delta(ax[7],p['E_ablation'],'(h) E fixed-config removal (95% CI)')
    a=ax[8];y=np.asarray(r['cohort']['CO2_log10_barrer']);pr=np.asarray(r['oof']['predictions'])[:,-1];sel=np.asarray(r['oof']['nested_selected_predictions']);a.scatter(np.tile(y,len(pr)),pr.ravel(),s=9,alpha=.28,color=colors[3],label=f"E: {m[-1,0]:.3f}");a.scatter(np.tile(y,len(sel)),sel.ravel(),s=8,alpha=.18,color=colors[0],label=f"Nested: {p['nested_selected_metrics']['mean'][0]:.3f}");lo=min(y.min(),pr.min(),sel.min());hi=max(y.max(),pr.max(),sel.max());a.plot([lo,hi],[lo,hi],'--',color='#8491B4',lw=.8);a.set_xlabel('Measured log10 CO2 (Barrer)');a.set_ylabel('OOF predicted log10 CO2');a.set_title('(i) Held-out group predictions',loc='left');a.legend(frameon=False,title=r'$R^2$',fontsize=8)
    fig.suptitle(f"5_latent | Stage 4c: Property-complementary latent fusion | {r['cohort']['n_items']} Items / {r['cohort']['n_canonical_groups']} groups\nNested grouped validation | A: Ridge1; B: redundancy; C: local FTIR; D: conditional residual; E: sparse complementary\nError bars: seed SD; intervals: conditional group bootstrap",fontsize=13,fontweight='bold');fig.savefig(path,dpi=r['plot_style']['dpi'],bbox_inches='tight');plt.close(fig)

def draw_diagnostics(r,path):
    p=r['panel_data'];colors=r['plot_style']['palette'];fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained');a=axes.ravel();eig=p['axis_eigenvalues'];a[0].errorbar(range(1,7),eig['mean'],yerr=eig['sd'],fmt='o-',color=colors[3],capsize=3);a[0].set_xticks(range(1,7));a[0].set_xlabel('Eigen-axis index');a[0].set_ylabel('Training score covariance eigenvalue');a[0].set_title('(a) Shared-axis spectrum',loc='left')
    dims=np.asarray(p['B_retained_dimensions']);a[1].bar(range(1,7),[(dims==k).sum() for k in range(1,7)],color=colors[1]);a[1].set_xticks(range(1,7));a[1].set_xlabel('B retained dimensions');a[1].set_ylabel('Outer folds');a[1].set_title('(b) Redundancy compression stability',loc='left')
    v=np.asarray(p['conditional_space_oof_spearman']['mean']);s=np.asarray(p['conditional_space_oof_spearman']['sd']);a[2].bar(range(6),v,yerr=s,color=colors,capsize=3);a[2].set_xticks(range(6),SPACES,rotation=35,ha='right');a[2].axhline(0,color='#8491B4',lw=.8);a[2].set_ylabel('OOF Spearman rho vs. CO2');a[2].set_title('(c) Conditional space directions',loc='left')
    q=p['domain'];v=q['rank_bin_mae'];a[3].bar(range(4),[np.nan if z is None else z for z in v],color=[colors[i] for i in [1,2,3,0]]);a[3].set_xticks(range(4),['Q1 near','Q2','Q3','Q4 far']);a[3].set_ylabel('E MAE (log10 Barrer)');a[3].set_title('(d) Error vs. relative kernel distance',loc='left')
    for i,(z,n) in enumerate(zip(v,q['rank_bin_n'])):
        if z is not None:a[3].annotate(f'n={n}',(i,z),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
    a[3].margins(y=.15)
    for q in a:q.grid(axis='y',alpha=.15)
    fig.suptitle('5_latent | Stage 4c: Additional latent and domain diagnostics',fontweight='bold');fig.savefig(path,dpi=r['plot_style']['dpi'],bbox_inches='tight');plt.close(fig)

def ad_metrics(y,p,mask):
    """Seed-specific subset metrics, never pool repeated predictions as independent data."""
    yy=y[mask];pp=p[mask];n=len(yy)
    if not n:return [np.nan]*4
    se=(yy-pp)**2;sst=np.sum((yy-yy.mean())**2)
    return [1-se.sum()/sst if n>1 and sst>EPS else np.nan,np.mean(np.abs(yy-pp)),np.sqrt(np.mean(se)),se.sum()]


def ad_clean(v):
    if isinstance(v,np.ndarray) and v.ndim==0:return ad_clean(v.item())
    if isinstance(v,dict):return {str(k):ad_clean(w) for k,w in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)):return [ad_clean(w) for w in v]
    if isinstance(v,(np.integer,np.bool_)):return v.item()
    if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
    return v


def ad_summary(v):
    v=np.asarray(v,float);good=np.isfinite(v);n=good.sum(0);mu=np.divide(np.where(good,v,0).sum(0),n,out=np.full(n.shape,np.nan,dtype=float),where=n>0)
    sd=np.sqrt(np.divide(np.where(good,(v-mu)**2,0).sum(0),np.maximum(n-1,1),out=np.full(n.shape,np.nan,dtype=float),where=n>0))
    return {'mean':mu,'sd':sd,'n_valid':n}


def train_ad_percentile(K,dist,groups):
    """Reference: training nearest neighbour outside own canonical group.
    Fitted representation is supervised; this is a heuristic, not calibrated coverage.
    """
    diag=np.diag(K);dd=np.sqrt(np.maximum(diag[:,None]+diag[None,:]-2*K,0.))
    dd[groups[:,None]==groups[None,:]]=np.inf
    ref=dd.min(1)
    if not np.isfinite(ref).all():raise ValueError('Need at least two training groups for AD')
    return np.searchsorted(np.sort(ref),dist,side='right')/len(ref),np.quantile(ref,[.5,.75,.9,.95,.99])


def analyze_ad(r):
    o=r['oof'];c=r['cohort'];y=np.asarray(c['CO2_log10_barrer'],float);pred=np.asarray(o['predictions'],float);folds=np.asarray(o['outer_fold_id'],int);rank=np.asarray(o['E_distance_within_fold_rank'],float);dist=np.asarray(o['E_nearest_kernel_distance'],float)
    ns,nm,n=pred.shape;g=np.asarray(c['canonical_groups']);ids=np.asarray(c['item_ids']);yy=np.broadcast_to(y,(ns,n))
    if nm!=5 or any(v.shape!=(ns,n) for v in [folds,rank,dist]) or len(y)!=n or len(g)!=n or len(ids)!=n or not all(np.isfinite(v).all() for v in [pred,y,rank,dist]) or np.any((rank<0)|(rank>1)) or np.any(dist<0):raise ValueError('Invalid 4c OOF arrays')
    for si in range(ns):
        for group in np.unique(g):
            if len(np.unique(folds[si,g==group]))!=1:raise ValueError('Group leakage in saved fold assignments')
    # Common E-defined masks for fair A-E comparisons; not model-specific ADs.
    calibrated='E_train_distance_percentile' in o
    score=np.asarray(o['E_train_distance_percentile'],float) if calibrated else rank
    if score.shape!=(ns,n) or not np.isfinite(score).all() or np.any((score<0)|(score>1)):raise ValueError('Invalid AD percentile')
    cuts=np.array([.25,.50,.75,.90,.95,1.]);masks=[score<=t for t in cuts]
    def collect(masks):
        v=np.array([[[ad_metrics(y,pred[s,m],mask[s]) for m in range(nm)] for mask in masks] for s in range(ns)])
        counts=np.array([[mask[s].sum() for mask in masks] for s in range(ns)])
        return {'metrics_per_seed':v,'metrics':ad_summary(v),'counts_per_seed':counts,'coverage_mean':counts.mean(0)/n}
    # Quartiles always use relative test-fold ranks, to preserve old panel comparability.
    qbin=np.minimum((rank*4).astype(int),3);quart=collect([qbin==k for k in range(4)])
    # Target extremes defined by training-fold quantiles, never using held-out labels to fit cuts.
    tail=np.zeros((ns,n),int);limits=[]
    for s in range(ns):
        for f in np.unique(folds[s]):
            te=folds[s]==f;tr=~te;lo,hi=np.quantile(y[tr],[.1,.9]);tail[s,te]=np.where(y[te]<lo,0,np.where(y[te]>hi,2,1));limits.append({'seed_index':s,'fold':int(f),'low':lo,'high':hi})
    target=collect([tail==k for k in range(3)])
    cross=np.array([[(qbin==i).__and__(tail==j).sum() for j in range(3)] for i in range(4)])
    err=pred-yy[:,None,:];se=err**2;ae=np.abs(err);item_sse=se.mean(0);item_share=item_sse/np.maximum(item_sse.sum(1,keepdims=True),EPS);order=np.argsort(-item_share[-1]);top=order[:min(10,n)]
    # Post-hoc deletion is an influence diagnostic ONLY, not a validated model improvement.
    klist=sorted(set([0,1,min(3,n-2),min(5,n-2),min(10,n-2)]));drop=[]
    for k in klist:
        mask=np.broadcast_to(~np.isin(np.arange(n),order[:k]),(ns,n));drop.append(mask)
    influence=collect(drop);rho=[safe_corr(score[s],ae[s,-1]) for s in range(ns)]
    records=[{'item_id':ids[i],'group':g[i],'target':y[i],'pred_mean':pred[:,:,i].mean(0),'mae':ae[:,:,i].mean(0),'sse_share':item_share[:,i],'E_rank_mean':rank[:,i].mean(),'E_AD_score_mean':score[:,i].mean(),'tail_fraction':np.bincount(tail[:,i],minlength=3)/ns} for i in range(n)]
    return ad_clean({'mode':'train_reference_percentile' if calibrated else 'heldout_fold_relative_rank','metric_order':['R2','MAE','RMSE','SSE'],'models':r['panel_data']['models'],'thresholds':cuts,'coverage_risk':collect(masks),'quartiles':quart,'target_bins':target,'target_bin_labels':['Low tail','Central','High tail'],'target_thresholds_train_fold':limits,'quartile_target_counts':cross,'E_abs_error_vs_AD_spearman_per_seed':rho,'E_abs_error_vs_AD_spearman':ad_summary(rho),'item_records':records,'top_E_error_item_indices':top,'influence_excluded_counts':klist,'influence':influence,'target_bin_E_SSE_share':[se[:,-1,:][tail==k].sum()/max(se[:,-1,:].sum(),EPS) for k in range(3)],'quartile_E_SSE_share':[se[:,-1,:][qbin==k].sum()/max(se[:,-1,:].sum(),EPS) for k in range(4)],'point_data':{'AD_score':score,'relative_rank':rank,'target_bin':tail,'E_abs_error':ae[:,-1,:]},'limitations':['All calculations use fixed OOF predictions; no models refitted or samples removed during training.','Common masks are defined by E geometry, not separate A-E domains.','Subset R2 uses subset target variance and can decline even as MAE improves; compare coverage and errors jointly.','Relative test-fold ranks require a batch and do not provide a deployable AD threshold.','Training reference percentiles, if present, use supervised training geometry and group-excluded nearest neighbours; they are not calibrated prediction intervals.','Target-tail and highest-error deletion analyses use measured test outcomes and are retrospective only.','Counts pool seed-item predictions; these are not independent samples. Seed SD is descriptive, not a confidence interval.']})


def draw_ad(r,path):
    p=r['panel_data']['applicability_domain'];c=r['plot_style']['palette'];fig,axs=plt.subplots(2,3,figsize=(15,9),layout='constrained');a=axs.ravel();q=p['quartiles'];qr=np.asarray(q['metrics']['mean'],float);qs=np.asarray(q['metrics']['sd'],float);cov=p['coverage_risk'];x=np.asarray(cov['coverage_mean'])*100;v=np.asarray(cov['metrics']['mean'],float);s=np.asarray(cov['metrics']['sd'],float);labs=list('ABCDE');qc=[c[1],c[2],c[3],c[0]]
    a[0].bar(range(4),qr[:,-1,1],yerr=qs[:,-1,1],capsize=3,color=qc);a[0].set_xticks(range(4),['Q1 near','Q2','Q3','Q4 far']);a[0].set_ylabel('E MAE (log10 Barrer)');a[0].set_title('(a) Error by relative AD quartile',loc='left')
    for j in range(5):
        for ax,k in [(a[1],0),(a[2],1)]:
            ax.plot(x,v[:,j,k],'o-',color=c[j],label=labs[j],ms=4);ax.fill_between(x,v[:,j,k]-s[:,j,k],v[:,j,k]+s[:,j,k],color=c[j],alpha=.08)
    for ax in a[1:3]:ax.set_xlabel('Retained OOF coverage (%)');ax.legend(frameon=False,ncol=5,fontsize=8);ax.set_xlim(0,103)
    a[1].axhline(0,color=c[5],lw=.7);a[1].axhline(.7,color=c[0],ls=':',lw=.8);a[1].set_ylabel(r'Subset $R^2$');a[1].set_title('(b) Coverage vs. predictive performance',loc='left');a[2].set_ylabel('Subset MAE (log10 Barrer)');a[2].set_title('(c) Coverage vs. prediction error',loc='left')
    t=p['target_bins'];tv=np.asarray(t['metrics']['mean'],float);ts=np.asarray(t['metrics']['sd'],float);a[3].bar(range(3),tv[:,-1,1],yerr=ts[:,-1,1],capsize=3,color=[c[0],c[2],c[1]]);a[3].set_xticks(range(3),p['target_bin_labels']);a[3].set_ylabel('E MAE (log10 Barrer)');a[3].set_title('(d) Error by measured target range',loc='left')
    for j,share in enumerate(p['target_bin_E_SSE_share']):a[3].annotate(f'{share*100:.1f}% SSE',(j,tv[j,-1,1]),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8)
    rec=p['item_records'];top=p['top_E_error_item_indices'];sh=[100*rec[i]['sse_share'][-1] for i in top];a[4].bar(range(len(top)),sh,color=[c[0]]+[c[3]]*(len(top)-1));a[4].set_xticks(range(len(top)),[rec[i]['item_id'] for i in top],rotation=45);a[4].set_xlabel('Item ID (ranked by E squared error)');a[4].set_ylabel('Share of total E SSE (%)');a[4].set_title('(e) Individual error concentration',loc='left')
    iv=np.asarray(p['influence']['metrics']['mean'],float);isd=np.asarray(p['influence']['metrics']['sd'],float);k=p['influence_excluded_counts']
    for j in range(5):a[5].errorbar(k,iv[:,j,0],yerr=isd[:,j,0],fmt='o-',color=c[j],label=labs[j],ms=4,capsize=2,alpha=.85)
    a[5].set_xticks(k);a[5].axhline(.7,color=c[0],ls=':',lw=.8);a[5].set_xlabel('Highest-error E Items omitted (post hoc)');a[5].set_ylabel(r'Subset $R^2$');a[5].set_title('(f) Error influence (not validation)',loc='left');a[5].legend(frameon=False,ncol=5,fontsize=8)
    for ax in a:ax.grid(axis='y',alpha=.15)
    fig.suptitle('5_latent | Stage 4c: Applicability domain and extreme-value audit\n'+('Training-reference AD percentiles' if p['mode']=='train_reference_percentile' else 'Relative held-out fold ranks (retrospective AD proxy)')+' | Common E-defined subsets | Error bars: seed SD',fontweight='bold');fig.savefig(path,dpi=r['plot_style']['dpi'],bbox_inches='tight');plt.close(fig)


def main():
    global COLORS
    a=parse();a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.ad_only:
        from matplotlib import font_manager
        source=a.replot_json or a.out_dir/(NAME+'.json')
        r=json.loads(source.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Not a 4c JSON')
        try:font_manager.findfont('Arial',fallback_to_default=False);font='Arial'
        except ValueError:
            if not a.allow_font_fallback:raise ValueError('Arial unavailable; use --allow-font-fallback explicitly')
            font='DejaVu Sans'
        plt.rcParams.update({'font.family':font,'font.size':10,'axes.labelcolor':'#3C5488','xtick.color':'#3C5488','ytick.color':'#3C5488','axes.titlecolor':'#3C5488','text.color':'#3C5488','axes.spines.top':False,'axes.spines.right':False,'mathtext.fontset':'dejavusans' if font!='Arial' else 'custom','mathtext.rm':font})
        r['plot_style'].update(font_actual=font,dpi=a.plot_dpi)
        r['panel_data']['applicability_domain']=analyze_ad(r);r['ad_revision']='2';r['ad_source_json_sha256']=sha(source)
        out=a.out_dir/(NAME+'_ad.json');png=a.out_dir/(NAME+'_application_domain.png')
        buf=json.dumps(ad_clean(r),ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
        if len(buf)>LIMIT:raise ValueError(f'JSON exceeds 10 MB: {len(buf)} bytes; not truncated')
        draw_ad(r,png);out.write_bytes(buf);print(png);print(out);print_ad(r);return
    b=load4b();e=b.parent();COLORS=list(e.PALETTE);font=e.style(a)
    # Explicit mathtext settings: render physical units with a true superscript.
    plt.rcParams.update({'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','mathtext.bf':'Arial:bold'})
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8'))
        if r['experiment']!=NAME:raise ValueError('Not a 4c JSON')
    else:
        with threadpool_limits(limits=a.threads):
            d=e.synthetic() if a.self_test else e.load(a)
            if a.self_test and np.asarray(d['A'][0]).shape[1]<2*a.min_window_points:
                a.min_window_points=max(1,np.asarray(d['A'][0]).shape[1]//3);print(f'Synthetic-only min_window_points adjusted to {a.min_window_points}',flush=True)
            r=fit(d,a,e,b)
    r['panel_data']['applicability_domain']=analyze_ad(r);r['ad_revision']='2'
    r['plot_style'].update(font_actual=font,dpi=a.plot_dpi);r=b.clean(r);buf=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(buf)>LIMIT:raise ValueError(f'JSON exceeds 10 MB: {len(buf)} bytes; not truncated')
    png=a.out_dir/(NAME+'.png');diag=a.out_dir/(NAME+'_diagnostics.png');jp=a.out_dir/(NAME+'.json');draw(r,png);draw_diagnostics(r,diag)
    adpng=a.out_dir/(NAME+'_application_domain.png');draw_ad(r,adpng)
    if not a.replot_json:jp.write_bytes(buf)
    else:(a.out_dir/(NAME+'_ad.json')).write_bytes(buf)
    print(adpng);print_ad(r)
    print(f'JSON bytes: {len(buf)}');print(png);print(diag);print(a.replot_json or jp)
    for label,v in zip(MODELS,r['panel_data']['metrics']['mean']):print(f'{label}: R2={v[0]:.4f}, MAE={v[1]:.4f}, Spearman={v[2]:.4f}')
    print('Nested-selected R2:',r['panel_data']['nested_selected_metrics']['mean'][0]);print('B retained dimensions:',r['panel_data']['B_retained_dimensions']);print('E candidate counts:',dict(zip(r['panel_data']['candidate_labels'],r['panel_data']['E_candidate_selection_counts'])))
def print_ad(r):
    p=r['panel_data']['applicability_domain'];print('AD mode:',p['mode'])
    for coverage,vals in zip(p['coverage_risk']['coverage_mean'],p['coverage_risk']['metrics']['mean']):print(f'Coverage {coverage:.1%}: E R2={vals[-1][0]}, MAE={vals[-1][1]}')
    for i in p['top_E_error_item_indices'][:5]:
        q=p['item_records'][i];print('High-error Item:',q['item_id'],'target=',q['target'],'E SSE share=',q['sse_share'][-1])
if __name__=='__main__':main()
