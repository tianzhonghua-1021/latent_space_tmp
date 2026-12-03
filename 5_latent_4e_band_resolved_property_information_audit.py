#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 4e: band-resolved property information audit (no historical model fitting).
Requires unchanged 5_latent_3e_property_aligned_latent_manifold.py beside this file.
Fixed-window OOF maps are exploratory; only inner-selected rules are nested estimates.
All kernel trace matching and feature preprocessing are fit on training groups.
"""
from __future__ import annotations
import argparse, importlib.util, json, hashlib, warnings
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.integrate import trapezoid
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAME='5_latent_4e_band_resolved_property_information_audit'
PARENT='5_latent_3e_property_aligned_latent_manifold.py'
COL=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#8491B4']; INK=COL[3]; EPS=1e-12; LIMIT=10_000_000
ANCHORS=[(1120.,1200.),(1740.,1800.),(3200.,3400.)]
CONTEXT=['FTIR','FTIR + Chain RBF']; PARTS=['Removed','Raw band','Intensity','Shape','Coarse shape','Fine residual','Grid descriptors','Intensity + shape','Native descriptors']
WAVE=r'Wavenumber (cm$^{-1}$)'

def parent():
    p=Path(__file__).resolve().with_name(PARENT)
    if not p.is_file():raise FileNotFoundError('Place unchanged 3e beside 4e: '+str(p))
    s=importlib.util.spec_from_file_location('stage3e',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def parse(e):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--input-1a',type=Path);p.add_argument('--input-3a',type=Path);p.add_argument('--out-dir',type=Path);p.add_argument('--raw-ftir-dir',type=Path);p.add_argument('--require-raw',action='store_true');p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=e.SEEDS);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--alphas',nargs='+',type=float,default=e.ALPHAS)
    p.add_argument('--widths',nargs='+',type=float,default=[40,80,200]);p.add_argument('--weights',nargs='+',type=float,default=[2,4,8]);p.add_argument('--chain-weight',type=float,default=.1);p.add_argument('--chain-gamma-factor',type=float,default=1.);p.add_argument('--smooth-cm',type=float,default=20.,help='Gaussian sigma in physical wavenumbers, fixed before validation');p.add_argument('--matched-controls',type=int,default=5);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--scaling-mode',choices=['stable','original'],default='stable');p.add_argument('--scale-floor-relative',type=float,default=.001);p.add_argument('--z-limit',type=float,default=5.);p.add_argument('--plot-dpi',type=int,default=600);p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--replot-json',type=Path)
    a=p.parse_args();a.root=a.root.resolve();a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json';a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json';a.out_dir=a.out_dir or a.root/('5_latent_4e_self_test_outputs' if a.self_test else '5_latent_4e_outputs')
    for k in ['alphas','widths','weights']:
        v=sorted(set(getattr(a,k)));setattr(a,k,v)
        if not v or not np.isfinite(v).all() or min(v)<=0:p.error('Invalid '+k)
    if min(a.weights)<=1 or not 0<a.chain_weight<1 or a.chain_gamma_factor<=0 or a.smooth_cm<=0 or a.matched_controls<1 or min(a.outer_folds,a.inner_folds)<2 or a.threads<1 or a.bootstrap<0 or a.plot_dpi<72 or not 0<a.scale_floor_relative<=1 or a.z_limit<=0 or not a.seeds or len(set(a.seeds))!=len(a.seeds):p.error('Invalid settings')
    return a

def data(a,e):
    if a.self_test:
        d=e.synthetic();rng=np.random.default_rng(6);wn=np.linspace(400,4400,401);u=d['A'][0][:,0];v=d['A'][5][:,0];pe=lambda mu,s:np.exp(-.5*((wn-mu)/s)**2);d['A'][0]=.15+rng.normal(0,.015,(len(u),len(wn)))+(2+.3*u[:,None])*pe(1150,24)+(1+.2*v[:,None])*pe(1765,20)+.2*u[:,None]*pe(3300,50);return d,wn,None
    d=e.load(a);j=e.read(a.input_1a);wn=np.asarray(j['FTIR_grid_cm1'],float);X=d['A'][0];lookup={str(k):i for i,k in enumerate(j['cohort']['item_ids'])};ix=[lookup[str(k)] for k in d['ids']]
    if wn.shape!=(X.shape[1],) or not np.isfinite(wn).all() or not np.all(np.diff(wn)>0) or not np.array_equal(np.asarray(j['reconstructed_Item_blocks']['FTIR'],float)[ix],X,equal_nan=True):raise ValueError('FTIR grid/Item mapping mismatch')
    if not np.allclose(np.diff(wn),np.diff(wn)[0],rtol=1e-6,atol=1e-8):raise ValueError('Stage 1a grid must be uniform for grid smoothing')
    return d,wn,j

def mask_for(wn,lo,hi):return np.flatnonzero((wn>=lo)&(wn<hi))

def window_plan(wn,a):
    W=[]; seen=set()
    for width in a.widths:
        for lo in np.arange(np.floor(wn[0]/width)*width,wn[-1],width):
            ix=mask_for(wn,lo,lo+width)
            if len(ix)<3:continue
            key=tuple(ix)
            # keep width-specific entries for maps; duplicates do not need separate meaning
            W.append(dict(kind='scan',width=float(width),lo=float(lo),hi=float(lo+width),ix=ix))
    anchors=[]; controls=[]; rng=np.random.default_rng(417)
    avoid=np.concatenate([mask_for(wn,*b) for b in ANCHORS]);avoid=set(avoid.tolist())
    for lo,hi in ANCHORS:
        ix=mask_for(wn,lo,hi)
        if len(ix)<3:raise ValueError('Anchor has fewer than 3 grid points: '+str((lo,hi)))
        anchors.append(len(W));W.append(dict(kind='anchor',width=hi-lo,lo=lo,hi=hi,ix=ix))
        pool=[k for k in range(len(wn)-len(ix)+1) if not any(t in avoid for t in range(k,k+len(ix)))]
        cs=[]
        for k in rng.permutation(pool):
            jj=np.arange(k,k+len(ix));
            if any(np.intersect1d(jj,W[c]['ix']).size for c in cs):continue
            cs.append(len(W));W.append(dict(kind='control',matched_anchor=anchors[-1],width=hi-lo,lo=float(wn[jj[0]]),hi=float(wn[jj[-1]]+np.median(np.diff(wn))),ix=jj))
            if len(cs)==a.matched_controls:break
        if not cs:raise ValueError('No matched control windows')
        controls.append(cs)
    return W,anchors,controls

def descriptors(x,y):
    # Signed endpoint-linear baseline; absolute deviations for amplitude/moments.
    # No claim of resolved individual vibrational modes or absorbance calibration.
    z=y-np.interp(x,[x[0],x[-1]],[y[0],y[-1]]);b=np.abs(z);area=trapezoid(b,x);height=b.max()
    if area<=EPS or height<=EPS:return np.full(7,np.nan)
    mu=trapezoid(b*x,x)/area;sd=np.sqrt(max(0.,trapezoid(b*(x-mu)**2,x)/area));left=trapezoid(b[x<=mu],x[x<=mu])/area if np.sum(x<=mu)>1 else 0.
    return np.array([np.log1p(area),height,mu,sd,x[np.argmax(b)],left,trapezoid((b>=height/2).astype(float),x)])

def grid_parts(X,wn,ix,a):
    x=wn[ix];B=X[:,ix];baseline=B[:,[0]]+(B[:,[-1]]-B[:,[0]])*(x-x[0])/(x[-1]-x[0]);Z=B-baseline
    mag=np.sqrt(np.sum(Z*Z,axis=1,keepdims=True));shape=np.divide(Z,mag,out=np.zeros_like(Z),where=mag>EPS);coarse=gaussian_filter1d(shape,a.smooth_cm/np.median(np.diff(x)),axis=1,mode='nearest');fine=shape-coarse
    desc=np.stack([descriptors(x,b) for b in B]);intensity=np.c_[np.log1p(mag[:,0]),np.log1p(trapezoid(abs(Z),x,axis=1)),np.max(abs(Z),axis=1)]
    return dict(zip(PARTS[2:7],[intensity,shape,coarse,fine,desc]))

def raw_parts(j,d,a):
    # Original files are optional but, if used, every source hash is verified.
    audit={'status':'not available','source':None,'feature_names':['log1p absolute area','height','centroid','RMS width','peak position','left area fraction','half-height support width'],'limitations':'Native descriptors use signed endpoint baseline and absolute deviations; no peak assignment. Half-height support width is not fitted FWHM.'}
    if j is None:return [None]*3,audit
    paths=[a.raw_ftir_dir] if a.raw_ftir_dir else [a.root/'2_spec_stage1_reproduction/sources/ftir_prior/data',Path(j['source']['Bath_root'])/'sources/ftir_prior/data']
    folder=next((p for p in paths if p.is_dir()),None)
    if folder is None:
        if a.require_raw or a.raw_ftir_dir:raise FileNotFoundError('Raw FTIR directory unavailable: '+str(paths))
        return [None]*3,audit
    ids=list(map(str,j['cohort']['item_ids']));mapping=j['cohort']['spectrum_to_Item_index'];sid=j['source']['spectrum_ids'];hashes=j['source']['spectra_sha256'];lookup={str(k):i for i,k in enumerate(d['ids'])}; buckets=[[[] for _ in d['ids']] for _ in ANCHORS]; resolution=[[] for _ in ANCHORS];nfiles=0
    if len(mapping)!=len(sid):raise ValueError('Invalid spectrum mapping')
    for s,ii in zip(sid,mapping):
        item=ids[int(ii)]
        if item not in lookup:continue
        p=folder/f'{int(s)}.csv';buf=p.read_bytes()
        if hashlib.sha256(buf).hexdigest()!=hashes[str(s)]:raise ValueError('Raw FTIR provenance mismatch: '+str(p))
        z=np.loadtxt(p,delimiter=',');z=z[np.argsort(z[:,0])];x=z[:,0];y=z[:,1];nfiles+=1
        if not np.isfinite(z[:,:2]).all() or np.any(np.diff(x)<=0):raise ValueError('Invalid raw spectrum: '+str(p))
        for b,(lo,hi) in enumerate(ANCHORS):
            ix=mask_for(x,lo,hi)
            if len(ix)<5 or x[0]>lo or x[-1]<hi:continue
            dx=np.diff(x[ix]);resolution[b].append([len(ix),float(np.median(dx)),float(dx.max())]);buckets[b][lookup[item]].append(descriptors(x[ix],y[ix]))
    out=[];counts=[]
    for rows in buckets:
        arr=np.full((len(rows),7),np.nan)
        for i,v in enumerate(rows):
            if v:
                with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);arr[i]=np.nanmean(v,axis=0)
        out.append(arr);counts.append(np.isfinite(arr).sum(0))
    audit.update(status='verified native CSV',source=str(folder.resolve()),n_spectra=nfiles,valid_item_counts=counts,resolution_columns=['points','median spacing','max spacing'],resolution_observations=[np.asarray(v).reshape(-1,3) for v in resolution]);return out,audit

def gram(U,V):return U@U.T,V@U.T,np.sum(V*V,axis=1)
def trc(k):return np.trace(k[0])/len(k[0])
def scale(k,s):return tuple(v*s for v in k)
def plus(k,l):return tuple(x+y for x,y in zip(k,l))
def minus(k,l):return tuple(x-y for x,y in zip(k,l))
def unit(k):
    t=trc(k)
    if t<=EPS:return None
    return scale(k,1/t)
def prep_gram(X,tr,te,coverage,a,e):
    # Optional sparse/constant block: no usable features -> explicit zero kernel.
    try:Z,T=e.prepare(X,tr,te,coverage,a)['hd'];return gram(Z,T)
    except ValueError as exc:
        if str(exc) not in ['No eligible training columns','No varying training columns','Zero training block norm after guard','Zero training PCA norm','Zero training rank']:raise
        return None

def contexts(k,chain,a):
    return [k,plus(scale(k,1-a.chain_weight),scale(chain,a.chain_weight))]

def specs(W,anchors,a,raw):
    # Every candidate has a fixed semantic identity, identical across folds.
    S=[dict(kind='baseline',window=-1,part='Full',weight=1.)]; lookup={}
    def add(kind,w,part,weight):
        i=len(S);S.append(dict(kind=kind,window=w,part=part,weight=weight));lookup[kind,w,part,weight]=i;return i
    for w in range(len(W)):
        add('scan',w,'Only',1.);add('scan',w,'Removed',1.)
        for v in a.weights:add('scan',w,'Weighted',v)
    for b,w in enumerate(anchors):
        for part in PARTS[2:]:
            if part=='Native descriptors' and raw[b] is None:continue
            add('replace',w,part,1.)
            for v in a.weights:add('enhance',w,part,v)
    # Joint anchor hypothesis: the two previously upweighted bands, also all three anchors.
    for group in [(anchors[0],anchors[2]),tuple(anchors)]:
        for v in a.weights:
            S.append(dict(kind='joint',window=-1,windows=list(group),part='Joint weighted',weight=v))
    # Chain-only capacity/reference control (identical prediction in both contexts).
    S.append(dict(kind='chain_only',window=-1,part='Chain only',weight=1.))
    # Shared context-specific nested selection compares baseline and only weighting candidates.
    eligible=[0]+[i for i,s in enumerate(S) if s['kind']=='scan' and s['part']=='Weighted' and W[s['window']]['kind']!='control']+[i for i,s in enumerate(S) if s['kind']=='joint']
    return S,lookup,eligible

def fold_kernels(d,wn,W,anchors,S,raw,parts,tr,te,a,e):
    q=e.prepare(d['A'][0],tr,te,d['coverage'][0],a);Z,T=q['hd'];ix=q['feature_indices'];full=gram(Z,T);C,D=e.prepare(d['A'][5],tr,te,d['coverage'][5],a)['hd'];K,L,_=e.rbf_matrices(C,D,a.chain_gamma_factor);chain=(K,L,np.ones(len(te)))
    bands=[];rest=[];traces=[]
    for w in W:
        m=np.isin(ix,w['ix']);kb=gram(Z[:,m],T[:,m]);kr=minus(full,kb);bands.append(kb);rest.append(kr);traces.append(trc(kb))
    pmap={};valid={}
    for b,w in enumerate(anchors):
        pp=parts[b];
        for part in PARTS[2:]:
            if part=='Intensity + shape':
                z=[pmap[w,k] for k in ['Intensity','Shape'] if pmap[w,k] is not None];kp=scale(plus(*z),.5) if len(z)==2 else None
            elif part=='Native descriptors':kp=None if raw[b] is None else prep_gram(raw[b],tr,te,.6,a,e)
            else:kp=prep_gram(pp[part],tr,te,.6,a,e)
            pmap[w,part]=kp;valid[w,part]=kp is not None
    for s in S:
        w=s['window'];part=s['part'];weight=s['weight'];kind=s['kind'];ok=True
        if kind=='chain_only':
            yield [chain,chain],True;continue
        if kind=='baseline':k=full
        elif kind=='joint':
            k=full
            for j in s['windows']:k=plus(k,scale(bands[j],weight-1))
            k=unit(k)
        elif kind=='scan':
            kb,kr=bands[w],rest[w]
            if part=='Only':k=unit(kb)
            elif part=='Removed':k=unit(kr)
            elif W[w]['kind']=='control':
                # Equal added train trace to the corresponding anchor, not merely the same nominal multiplier.
                bunit=unit(kb);t=traces[W[w]['matched_anchor']];k=None if bunit is None or t<=EPS else unit(plus(full,scale(bunit,(weight-1)*t)))
            else:k=unit(plus(kr,scale(kb,weight)))
        else:
            kp=pmap[w,part];t=traces[w];ok=kp is not None and t>EPS
            # Replacement keeps the original outside block unchanged, matches original band trace.
            # Enhancement retains original raw band and adds only the chosen component, with same total added trace as full-band weighting.
            k=(plus(rest[w],scale(kp,t)) if kind=='replace' else unit(plus(full,scale(kp,(weight-1)*t)))) if ok else None
        if k is None:ok=False;k=full  # explicit fallback, invalid candidate excluded from inner selection; reported separately
        yield contexts(k,chain,a),ok

def path(k,y,a,e):
    K,C,_=k;return e.ridge_path(K,C,y,a.alphas)[0]

def ad_percentile(k,g):
    K,C,diag=k;dd=np.maximum(0,np.diag(K)[:,None]+np.diag(K)[None,:]-2*K);dd[g[:,None]==g[None,:]]=np.inf;near=np.sqrt(dd.min(1));ref=np.sort([np.median(near[g==v]) for v in np.unique(g)]);test=np.sqrt(np.maximum(0,diag[:,None]+np.diag(K)[None,:]-2*C).min(1));return np.searchsorted(ref,test,side='right')/len(ref)

def summarize(y,P,e):
    # P [seed, context, candidate, item]
    err=P-y;den=np.sum((y-y.mean())**2);r2=1-np.sum(err**2,axis=-1)/den;mae=np.mean(abs(err),axis=-1);r=rankdata(P,axis=-1);r-=r.mean(-1,keepdims=True);yy=rankdata(y);yy-=yy.mean();norm=np.linalg.norm(r,axis=-1)*np.linalg.norm(yy);rho=np.divide(r@yy,norm,out=np.full(norm.shape,np.nan),where=norm>EPS);return np.stack([r2,mae,rho],axis=-1)

def fit(d,wn,j,a,e):
    y=d['y'];g=d['groups'];n=len(y);ns=len(a.seeds);W,anchors,controls=window_plan(wn,a);raw,rawaudit=raw_parts(j,d,a);parts=[grid_parts(d['A'][0],wn,W[w]['ix'],a) for w in anchors];S,lookup,eligible=specs(W,anchors,a,raw);nc=len(S);na=len(a.alphas)
    P=np.full((ns,2,nc,n),np.nan);sel=np.full((ns,2,n),np.nan);ad=np.full((ns,2,2,n),np.nan);tails=np.zeros((ns,n),int);foldids=np.full((ns,n),-1);records=[];valid_count=np.zeros(nc,int);sel_count=np.zeros((2,nc),int)
    print(f'[4e] {n} Items / {len(np.unique(g))} groups; {len(W)} windows; {nc} candidates x 2 contexts',flush=True)
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(e.splits(g,np.arange(n),a.outer_folds,seed)):
            loss=np.zeros((2,nc,na));valid=np.ones(nc,bool);inner_seed=seed*1009+fi*37+17
            for it,iv in e.splits(g,tr,a.inner_folds,inner_seed):
                for ci,(ks,ok) in enumerate(fold_kernels(d,wn,W,anchors,S,raw,parts,it,iv,a,e)):
                    valid[ci]&=ok
                    for c,k in enumerate(ks):loss[c,ci]+=np.sum((path(k,y[it],a,e)-y[iv,None])**2,axis=0)
            alpha=loss.argmin(-1);best=loss.min(-1);best[:,~valid]=np.inf
            chosen=[min(eligible,key=lambda ci:best[c,ci]) for c in range(2)];foldids[si,te]=fi;lo,hi=np.quantile(y[tr],[.1,.9]);tails[si,te]=np.where(y[te]<lo,0,np.where(y[te]>hi,2,1));actual=chosen.copy()
            for ci,(ks,ok) in enumerate(fold_kernels(d,wn,W,anchors,S,raw,parts,tr,te,a,e)):
                valid_count[ci]+=int(ok and valid[ci])
                for c,k in enumerate(ks):
                    p=e.ridge_path(k[0],k[1],y[tr],[a.alphas[alpha[c,ci]]])[0][:,0];P[si,c,ci,te]=p
                    if ci==0:ad[si,c,0,te]=ad_percentile(k,g[tr])
                    if ci==chosen[c] and ok:sel[si,c,te]=p;ad[si,c,1,te]=ad_percentile(k,g[tr])
            for c in range(2):
                if not np.isfinite(sel[si,c,te]).all():actual[c]=0;sel[si,c,te]=P[si,c,0,te];ad[si,c,1,te]=ad[si,c,0,te]
                sel_count[c,actual[c]]+=1
            records.append({'seed':seed,'fold':fi,'selected_candidate':actual,'selected_alpha':[a.alphas[alpha[c,actual[c]]] for c in range(2)],'baseline_alpha':[a.alphas[alpha[c,0]] for c in range(2)],'candidate_alpha_indices':alpha,'inner_valid_candidates':valid});print(f'[4e] seed {seed} fold {fi+1}/{a.outer_folds}: selected {actual}',flush=True)
    assert np.isfinite(P).all() and np.isfinite(sel).all() and np.isfinite(ad).all() and (foldids>=0).all()
    met=summarize(y,P,e);sm=summarize(y,sel[:,:,None,:],e)[:,:,0];means=e.mean_sd(met);base=met[:,:,0,0];delta=met[:,:,:,0]-base[:,:,None];ds=e.mean_sd(delta);ok=valid_count==ns*a.outer_folds
    # Paired fixed OOF bootstrap only for anchor/control/selected contrasts (not full scan significance).
    keep=[0]+[i for i,s in enumerate(S) if s['kind'] in ('joint','chain_only') or s['window'] in anchors or (s['window']>=0 and W[s['window']]['kind']=='control' and s['part']=='Weighted')];keep=list(dict.fromkeys(keep));ci=np.full((2,len(keep),2),np.nan);sc=np.full((2,2),np.nan)
    for c in range(2):
        if a.bootstrap:
            basep=np.broadcast_to(P[:,c,0,None,:],(ns,len(keep),n));ci[c]=e.group_boot(y,g,P[:,c,keep,:],basep,a.bootstrap);sc[c]=e.group_boot(y,g,sel[:,c,None,:],P[:,c,0,None,:],a.bootstrap)[0]
    # Explicit contrasts at matched trace: enhanced component minus full-band weighted; replacement minus raw (baseline).
    compare=[];pairs=[]
    for w in anchors:
        for i,s in enumerate(S):
            if s['window']!=w or s['kind'] not in ('replace','enhance'):continue
            ref=0 if s['kind']=='replace' else lookup['scan',w,'Weighted',s['weight']];pairs.append((i,ref))
    if pairs:
        ii,jj=np.array(pairs).T
        for c in range(2):
            z=met[:,c,ii,0]-met[:,c,jj,0];q=e.group_boot(y,g,P[:,c,ii,:],P[:,c,jj,:],a.bootstrap) if a.bootstrap else None
            compare.append({'context':c,'candidate_indices':ii,'reference_indices':jj,'delta_R2':e.mean_sd(z),'ci95':q})
    # Prespecified direct component contrasts: fine vs coarse; shape vs intensity; joint vs each.
    direct=[];dpairs=[];dlabs=[]
    for b,w in enumerate(anchors):
        for kind,weight in [('replace',1.)]+[('enhance',v) for v in a.weights]:
            for left,right in [('Fine residual','Coarse shape'),('Shape','Intensity'),('Intensity + shape','Shape'),('Intensity + shape','Intensity')]:
                i=lookup[kind,w,left,weight];j0=lookup[kind,w,right,weight];dpairs.append((i,j0));dlabs.append(f'{W[w]["lo"]:g}-{W[w]["hi"]:g} | {kind} x{weight:g} | {left} - {right}')
        for v in a.weights:
            for ctrl in controls[b]:
                dpairs.append((lookup['scan',w,'Weighted',v],lookup['scan',ctrl,'Weighted',v]));dlabs.append(f'{W[w]["lo"]:g}-{W[w]["hi"]:g} | x{v:g} | anchor - equal-energy control {W[ctrl]["lo"]:.0f}-{W[ctrl]["hi"]:.0f}')
    ii,jj=np.array(dpairs).T
    for c in range(2):
        z=met[:,c,ii,0]-met[:,c,jj,0];q=e.group_boot(y,g,P[:,c,ii,:],P[:,c,jj,:],a.bootstrap) if a.bootstrap else None
        direct.append({'context':c,'labels':dlabs,'candidate_indices':ii,'reference_indices':jj,'fully_valid':ok[ii]&ok[jj],'delta_R2':e.mean_sd(z),'ci95':q})
    # Interaction contrasts: difference of paired weighting gains across the two contexts.
    # Fixed OOF conditional group bootstrap, using the same resampled groups in both contexts.
    inter_idx=[i for i in keep if S[i]['kind']=='joint' or S[i]['part']=='Weighted']
    inter_delta=delta[:,1,inter_idx]-delta[:,0,inter_idx]
    inter_ci=None
    if a.bootstrap and inter_idx:
        rng=np.random.default_rng(3103);ug=np.unique(g);ixs=[np.flatnonzero(g==v) for v in ug];se=(P-y)**2;diff=(se[:,1,0,None,:]-se[:,1,inter_idx,:])-(se[:,0,0,None,:]-se[:,0,inter_idx,:]);draws=[]
        for _ in range(a.bootstrap):
            jj=np.concatenate([ixs[k] for k in rng.integers(len(ug),size=len(ug))]);den=np.sum((y[jj]-y[jj].mean())**2)
            if den>EPS:draws.append(diff[:,:,jj].sum(-1).mean(0)/den)
        if draws:inter_ci=np.quantile(draws,[.025,.975],axis=0).T
    # AD and extreme target audit for baseline vs nested weighting, same baseline-domain masks.
    audit=ad_audit(y,P[:,:,0,:],sel,ad,tails,e)
    # Save only selected and fixed anchor/control predictions needed for downstream audit; scan maps retain exact per-seed metrics.
    return {'experiment':NAME,'revision':'1','target':a.target,'source':d['source'],'parent_sha256':e.sha(Path(__file__).with_name(PARENT)),'parameters':{k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','alphas','widths','weights','chain_weight','chain_gamma_factor','smooth_cm','matched_controls','bootstrap','scaling_mode','scale_floor_relative','z_limit']},'cohort':{'item_ids':d['ids'],'canonical_groups':g,'CO2_log10_barrer':y,'n_items':n,'n_canonical_groups':len(np.unique(g))},'spectral_grid':{'wavenumbers_cm_inverse':wn,'mapping':'exact 1a FTIR_grid_cm1, original column order verified' if j is not None else 'synthetic'},'raw_spectral_audit':rawaudit,'windows':W,'anchor_indices':anchors,'matched_control_indices':controls,'candidates':S,'fold_records':records,'panel_data':{'contexts':CONTEXT,'metric_order':['R2','MAE','Spearman'],'metrics_per_seed':met,'metrics':means,'delta_R2':ds,'fully_valid':ok,'valid_fold_counts':valid_count,'selected_metrics_per_seed':sm,'selected_metrics':e.mean_sd(sm),'selection_counts':sel_count,'anchor_control_candidate_indices':keep,'conditional_group_ci95_vs_full':ci,'selected_ci95_vs_full':sc,'matched_trace_contrasts':compare,'direct_component_and_control_contrasts':direct,'chain_interaction':{'candidate_indices':inter_idx,'delta_R2_difference':e.mean_sd(inter_delta),'ci95':inter_ci},'application_domain':audit},'oof':{'outer_fold_id':foldids,'baseline':P[:,:,0,:],'selected':sel,'anchor_control_predictions':P[:,:,keep,:],'anchor_control_candidate_indices':keep,'AD_percentiles':ad,'target_tail':tails},'limitations':['All fixed-window maps and rankings are exploratory on repeated splits of one dataset; no independent confirmation or multiple-testing correction. Only baseline-vs-inner-selected weighting is a nested comparison of the complete search rule.','Chain mixture and RBF bandwidth fixed a priori; alpha tuned separately. Kernel weight is a squared-feature multiplier; not the historical amplitude definition. Full FTIR and replacement trace matched on train. Deletion normalized back to unit trace; measures loss under energy redistribution, not physical causation.','Intensity and signed L2-normalized shape are derived from endpoint-detrended Item-average interpolated spectra; fine residual is a high-pass proxy at grid resolution, not proof of resolved vibrational peaks. Native descriptor results, if available, are separate per-spectrum averages.','Unavailable component kernels fall back to full and are flagged; do not interpret partially valid candidates. Matched controls are predetermined equal-grid-count windows and receive exactly the same added training kernel trace as their anchor, not independent replicates.','AD uses baseline training-group nearest distances for matched coverage; subset R2 changes denominator. Tail assignment uses held-out target values, diagnostic only. Bootstrap is conditional on fixed OOF predictions; no refitting or selection uncertainty.','Earlier historical windows are hypothesis anchors, not independent discoveries; no prior 4_latent results loaded.']}

def ad_audit(y,b,s,ad,tail,e):
    P=np.stack([b,s],axis=2);ns,nc,nm,n=P.shape;cuts=[.25,.5,.75,.9,.95,1.];cov=np.zeros((ns,nc,len(cuts)));risk=np.full((ns,nc,nm,len(cuts),2),np.nan);err=P-y;se=err**2;share=np.zeros((nc,nm,3));bias=np.full((ns,nc,nm,3),np.nan);mae=np.full_like(bias,np.nan);quart=np.full((ns,nc,nm,4),np.nan);rho=np.full((ns,nc,nm),np.nan);influence=np.full((ns,nc,nm,5),np.nan);drops=[0,1,3,5,10];top=np.argsort(-se[:,:,1,:].mean(0),axis=1)
    def metric(p,m):
        yy=y[m];q=p[m];den=np.sum((yy-yy.mean())**2) if len(yy) else 0.;return [1-np.sum((yy-q)**2)/den if den>EPS else np.nan,np.mean(abs(yy-q)) if len(yy) else np.nan]
    for i in range(ns):
        for c in range(nc):
            ref=ad[i,c,0];qb=np.minimum((ref*4).astype(int),3)
            for j,t in enumerate(cuts):
                m=ref<=t;cov[i,c,j]=m.mean()
                for k in range(nm):risk[i,c,k,j]=metric(P[i,c,k],m)
            for k in range(nm):
                rho[i,c,k]=e.rho(ad[i,c,k],abs(err[i,c,k]))
                for t in range(4):quart[i,c,k,t]=metric(P[i,c,k],qb==t)[1]
                for t in range(3):
                    m=tail[i]==t
                    if m.any():bias[i,c,k,t]=err[i,c,k,m].mean();mae[i,c,k,t]=abs(err[i,c,k,m]).mean()
                for j,num in enumerate(drops):influence[i,c,k,j]=metric(P[i,c,k],~np.isin(np.arange(n),top[c,:num]))[0]
    for t in range(3):share[:,:,t]=(se*(tail[:,None,None,:]==t)).sum((0,3))/np.maximum(se.sum((0,3)),EPS)
    return {'cuts':cuts,'coverage':e.mean_sd(cov),'risk':e.mean_sd(risk),'quartile_MAE':e.mean_sd(quart),'target_SSE_share':share,'target_bias':e.mean_sd(bias),'target_MAE':e.mean_sd(mae),'AD_error_rho':e.mean_sd(rho),'top_selected_item_indices':top[:,:10],'item_SSE_share':se.sum(0)/np.maximum(se.sum((0,3))[:,:,None],EPS),'posthoc_drops':drops,'posthoc_R2':e.mean_sd(influence)}

def draw(r,a):
    p=r['panel_data'];W=r['windows'];S=r['candidates'];anchors=r['anchor_indices'];controls=r['matched_control_indices'];M=np.asarray(p['metrics']['mean'],float);SD=np.asarray(p['metrics']['sd'],float);valid=np.asarray(p['fully_valid'],bool);M[:,~valid]=np.nan;D=M[:,:,0]-M[:,0,0,None];weights=r['parameters']['weights'];widths=r['parameters']['widths'];lookup={(s['kind'],s['window'],s['part'],s['weight']):i for i,s in enumerate(S)};ci_ids=p['anchor_control_candidate_indices'];ci=np.asarray(p['conditional_group_ci95_vs_full'],float);cimap={k:i for i,k in enumerate(ci_ids)};ns=r['cohort']['n_items'];ng=r['cohort']['n_canonical_groups']; labels=[f"{W[w]['lo']:.0f}-{W[w]['hi']:.0f}" for w in anchors]
    def finish(fig,suffix,title):
        fig.suptitle(f'5_latent | Stage 4e: {title} | {ns} Items / {ng} groups',fontsize=15,fontweight='bold');fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(a.out_dir/(NAME+suffix+'.png'),dpi=a.plot_dpi,facecolor='white');plt.close(fig)
    def title(ax,t):ax.set_title(t,loc='left');ax.grid(alpha=.18)
    def ci_lines(ax,x,v,cc):
        good=np.isfinite(v)&np.isfinite(cc).all(1);ax.vlines(np.asarray(x)[good],cc[good,0],cc[good,1],color=INK,lw=1);ax.scatter(np.asarray(x)[good],cc[good,0],marker='_',color=INK,s=20);ax.scatter(np.asarray(x)[good],cc[good,1],marker='_',color=INK,s=20)
    fig,ax=plt.subplots(len(widths),3,figsize=(19,4.4*len(widths)),squeeze=False);w0=weights[-1]
    for row,width in enumerate(widths):
        ids=[i for i,w in enumerate(W) if w['kind']=='scan' and w['width']==width];x=np.array([(W[i]['lo']+W[i]['hi'])/2 for i in ids])
        for col,(part,wt,lab) in enumerate([('Only',1.,'Local R2'),('Removed',1.,'Removal loss'),('Weighted',w0,f'Weight {w0:g} gain')]):
            aa=ax[row,col];k=[lookup['scan',i,part,wt] for i in ids]
            for c in range(2):
                v=M[c,k,0] if col==0 else (-D[c,k] if col==1 else D[c,k]);aa.plot(x,v,color=COL[c*3],lw=1.2,marker='.',ms=3,label=CONTEXT[c])
            if col>0:aa.axhline(0,color=INK,lw=.7)
            for lo,hi in ANCHORS:aa.axvspan(lo,hi,color=COL[4],alpha=.12)
            title(aa,f'({chr(97+row*3+col)}) {width:g} cm$^{{-1}}$ | {lab}');aa.set_xlabel(WAVE);aa.set_ylabel('OOF R2' if col==0 else 'Paired delta R2')
            if row==0 and col==0:aa.legend(frameon=False)
    finish(fig,'','Multiscale band contribution maps (fixed candidates; exploratory)')
    fig,ax=plt.subplots(3,3,figsize=(19,14));parts=PARTS[2:];short=['Intensity','Shape','Coarse','Fine resid.','Grid desc.','Int.+shape','Native desc. (N/A)' if r['raw_spectral_audit']['status']=='not available' else 'Native desc.']
    for b,w in enumerate(anchors):
        for row in range(2):
            aa=ax[row,b];kind='replace' if row==0 else 'enhance';wt=1. if row==0 else w0;idx=[lookup.get((kind,w,k,wt),-1) for k in parts];x=np.arange(len(idx)+2);rawref=0 if row==0 else lookup['scan',w,'Weighted',w0];rem=lookup['scan',w,'Removed',1.];ids=[rem,rawref]+idx
            for c in range(2):
                vv=np.array([D[c,i] if i>=0 else np.nan for i in ids]);cc=np.array([ci[c,cimap[i]] if i>=0 and i in cimap and valid[i] else [np.nan,np.nan] for i in ids]);pos=x+(c-.5)*.36;aa.bar(pos,vv,width=.34,color=COL[c*3],alpha=.83,label=CONTEXT[c]);ci_lines(aa,pos,vv,cc)
            aa.axhline(0,color=INK,lw=.8);aa.set_xticks(x,['Removed','Raw full' if row==0 else f'Raw x{w0:g}']+short,rotation=40,ha='right');aa.set_ylabel('Delta R2 vs full baseline');title(aa,f'({chr(97+row*3+b)}) {labels[b]} | '+('Trace-matched replacement' if row==0 else f'Selective enhancement x{w0:g}'))
            if b==0 and row==0:aa.legend(frameon=False)
        aa=ax[2,b];pairs=[('Fine residual','Coarse shape'),('Shape','Intensity'),('Intensity + shape','Shape'),('Intensity + shape','Intensity')];x=np.arange(len(pairs)*2);lab=[l+' - '+r for l,r in pairs]*2
        for c,z in enumerate(p['direct_component_and_control_contrasts']):
            ii=np.asarray(z['candidate_indices']);jj=np.asarray(z['reference_indices']);inds=[]
            for kind,wt in [('replace',1.),('enhance',w0)]:
                for l,rr in pairs:
                    i=lookup[kind,w,l,wt];j0=lookup[kind,w,rr,wt];inds.append(int(np.flatnonzero((ii==i)&(jj==j0))[0]))
            vv=np.asarray(z['delta_R2']['mean'],float)[inds].copy();vv[~np.asarray(z['fully_valid'])[inds]]=np.nan;cc=np.asarray(z['ci95'],float)[inds] if z['ci95'] is not None else np.full((len(inds),2),np.nan);pos=x+(c-.5)*.36;aa.bar(pos,vv,.34,color=COL[c*3],alpha=.83);ci_lines(aa,pos,vv,cc)
        aa.axhline(0,color=INK,lw=.8);aa.axvline(3.5,color=INK,ls=':',lw=.8);aa.set_xticks(x,['Replace: '+v if k<4 else 'Enhance: '+v for k,v in enumerate(lab)],rotation=50,ha='right');aa.set_ylabel('Paired delta R2');title(aa,f'({chr(103+b)}) {labels[b]} | Direct component contrasts')
    finish(fig,'_decomposition','Anchor intensity / shape / fine residual audit (95% conditional group CI)')
    fig,ax=plt.subplots(2,3,figsize=(18,10));ax=ax.ravel();sel=np.asarray(p['selected_metrics']['mean'],float);selsd=np.asarray(p['selected_metrics']['sd'],float);selci=np.asarray(p['selected_ci95_vs_full'],float)
    for b,w in enumerate(anchors):
        aa=ax[b];x=np.arange(len(weights)+1);k=[0]+[lookup['scan',w,'Weighted',v] for v in weights]
        for c in range(2):
            aa.plot(x,M[c,k,0],marker='o',color=COL[c*3],label=CONTEXT[c]);
            for ctrl in controls[b]:aa.plot(x,M[c,[0]+[lookup['scan',ctrl,'Weighted',v] for v in weights],0],color=COL[c*3],alpha=.16,lw=.9)
        aa.set_xticks(x,['1']+[f'{v:g}' for v in weights]);aa.set_xlabel('Anchor squared-feature weight');aa.set_ylabel('OOF R2');title(aa,f'({chr(97+b)}) {labels[b]} vs equal-energy controls');
        if b==0:aa.legend(frameon=False)
    aa=ax[3];x=np.arange(2);aa.bar(x-.18,M[:,0,0],.34,yerr=SD[:,0,0],color=COL[5],label='Full');aa.bar(x+.18,sel[:,0],.34,yerr=selsd[:,0],color=COL[2],label='Nested weighting');aa.set_xticks(x,CONTEXT);aa.set_ylabel('OOF R2');aa.legend(frameon=False);title(aa,'(d) Nested selection performance')
    aa=ax[4];v=sel[:,0]-M[:,0,0];aa.bar(x,v,color=COL[2]);ci_lines(aa,x,v,selci);aa.axhline(0,color=INK,lw=.7);aa.set_xticks(x,CONTEXT);aa.set_ylabel('Paired delta R2');title(aa,'(e) Nested weighting gain (95% CI)')
    aa=ax[5];cnt=np.asarray(p['selection_counts']);k=np.argsort(-cnt.sum(0))[:10];k=k[cnt.sum(0)[k]>0];xx=np.arange(len(k));lab=[]
    for i in k:
        s=S[i];w=W[s['window']] if s['window']>=0 else None;lab.append(('Joint '+ '+'.join(labels[anchors.index(v)] for v in s['windows'])+f" x{s['weight']:g}") if s['kind']=='joint' else ('Full' if w is None else f"{w['lo']:.0f}-{w['hi']:.0f} x{s['weight']:g}"))
    aa.bar(xx-.18,cnt[0,k],.34,color=COL[0],label=CONTEXT[0]);aa.bar(xx+.18,cnt[1,k],.34,color=COL[3],label=CONTEXT[1]);aa.set_xticks(xx,lab,rotation=50,ha='right');aa.set_ylabel('Outer folds');title(aa,'(f) Selected windows and weights');aa.legend(frameon=False)
    finish(fig,'_weighting','Anchor weighting, matched controls and nested performance')
    fig,ax=plt.subplots(2,2,figsize=(17,10));ax=ax.ravel();joint=[i for i,s in enumerate(S) if s['kind']=='joint'];chain_only=next(i for i,s in enumerate(S) if s['kind']=='chain_only');x=np.arange(len(weights)+1)
    for c in range(2):
        aa=ax[c]
        for b,w in enumerate(anchors):aa.plot(x,M[c,[0]+[lookup['scan',w,'Weighted',v] for v in weights],0],marker='o',ls='--',color=COL[b],alpha=.65,label=labels[b])
        for k,group in enumerate([(anchors[0],anchors[2]),tuple(anchors)]):
            idx=[i for i in joint if tuple(S[i]['windows'])==group];aa.plot(x,M[c,[0]+idx,0],marker='o',color=COL[3+k],lw=2,label=['Two anchors','Three anchors'][k])
        aa.axhline(M[c,chain_only,0],color=COL[5],ls=':',label='Chain only');aa.set_xticks(x,['1']+[f'{v:g}' for v in weights]);aa.set_ylabel('OOF R2');aa.set_xlabel('Squared-feature weight');title(aa,f'({chr(97+c)}) {CONTEXT[c]} | joint weighting');aa.legend(frameon=False)
    aa=ax[2];z=p['chain_interaction'];zi=z['candidate_indices'];ii=[lookup['scan',w,'Weighted',w0] for w in anchors]+[i for i in joint if S[i]['weight']==w0];k=[zi.index(i) for i in ii];v=np.asarray(z['delta_R2_difference']['mean'],float)[k];cc=np.asarray(z['ci95'],float)[k] if z['ci95'] is not None else np.full((len(k),2),np.nan);xx=np.arange(len(k));aa.bar(xx,v,color=COL[2]);ci_lines(aa,xx,v,cc);aa.axhline(0,color=INK,lw=.8);aa.set_xticks(xx,labels+['Two anchors','Three anchors'],rotation=25,ha='right');aa.set_ylabel('Delta gain with Chain minus without');title(aa,'(c) Chain-weighting interaction (95% CI)')
    aa=ax[3];z=p['matched_trace_contrasts'][1];ci0=np.asarray(z['candidate_indices']);refs=np.asarray(z['reference_indices']);vals=np.asarray(z['delta_R2']['mean'],float);cis=np.asarray(z['ci95'],float) if z['ci95'] is not None else np.full((len(vals),2),np.nan);k=[];labs=[]
    for w in anchors:
        for part in ['Intensity','Coarse shape','Fine residual']:
            i=lookup['enhance',w,part,w0];k.append(int(np.flatnonzero(ci0==i)[0]));labs.append(f'{W[w]["lo"]:g}-{W[w]["hi"]:g} | {part}')
    xx=np.arange(len(k));vv=vals[k].copy();vv[~(valid[ci0[k]]&valid[refs[k]])]=np.nan;aa.bar(xx,vv,color=[COL[0],COL[1],COL[2]]*3);ci_lines(aa,xx,vv,cis[k]);aa.axhline(0,color=INK,lw=.8);aa.set_xticks(xx,labs,rotation=55,ha='right');aa.set_ylabel('Delta R2 vs equally weighted raw band');title(aa,'(d) Selective vs full-band enhancement (+Chain)')
    finish(fig,'_interaction','Joint band weighting and conditional Chain interactions')
    ad=p['application_domain'];fig,ax=plt.subplots(2,3,figsize=(18,10));ax=ax.ravel();risk=np.asarray(ad['risk']['mean'],float);risk_sd=np.asarray(ad['risk']['sd'],float);cov=np.asarray(ad['coverage']['mean'],float)*100;quart=np.asarray(ad['quartile_MAE']['mean'],float);share=np.asarray(ad['target_SSE_share'],float);post=np.asarray(ad['posthoc_R2']['mean'],float)
    for c in range(2):
        aa=ax[c]
        for m in range(2):
            yy=risk[c,m,:,0];sd=risk_sd[c,m,:,0];aa.plot(cov[c],yy,marker='o',color=COL[m*2],label=['Full','Nested weighting'][m]);aa.fill_between(cov[c],yy-sd,yy+sd,color=COL[m*2],alpha=.14)
        aa.axhline(.7,color=COL[0],ls=':',lw=.8);aa.set_xlabel('Retained coverage (%)');aa.set_ylabel('Subset R2');title(aa,f'({chr(97+c)}) {CONTEXT[c]} | baseline AD');aa.legend(frameon=False)
    aa=ax[2];x=np.arange(4)
    for c in range(2):aa.plot(x,quart[c,1],marker='o',color=COL[c*3],label=CONTEXT[c]);
    aa.set_xticks(x,['Q1 near','Q2','Q3','Q4 far']);aa.set_ylabel('MAE (log10 Barrer)');title(aa,'(c) Nested error by reference AD');aa.legend(frameon=False)
    aa=ax[3];x=np.arange(4);bottom=np.zeros(4)
    for t in range(3):
        v=100*share[:,:,t].reshape(-1);aa.bar(x,v,bottom=bottom,color=[COL[0],COL[2],COL[1]][t],label=['Low tail','Central','High tail'][t]);bottom+=v
    aa.set_xticks(x,['FTIR full','FTIR weighted','+Chain full','+Chain weighted'],rotation=25,ha='right');aa.set_ylabel('SSE share (%)');title(aa,'(d) Target extremes');aa.legend(frameon=False)
    aa=ax[4];top=np.asarray(ad['top_selected_item_indices'])[1];ss=np.asarray(ad['item_SSE_share'])[1,1,top]*100;aa.bar(np.arange(len(top)),ss,color=COL[3]);aa.set_xticks(np.arange(len(top)),np.asarray(r['cohort']['item_ids'])[top],rotation=45);aa.set_ylabel('SSE share (%)');title(aa,'(e) Highest-error Items | FTIR + Chain')
    aa=ax[5]
    for c in range(2):
        for m in range(2):aa.plot(ad['posthoc_drops'],post[c,m],marker='o',ls=['--','-'][m],color=COL[c*3],label=CONTEXT[c]+[' full',' weighted'][m]);
    aa.axhline(.7,color=COL[0],ls=':',lw=.8);aa.set_xlabel('Highest-error Items omitted (post hoc)');aa.set_ylabel('Subset R2');title(aa,'(f) Error influence (not validation)');aa.legend(frameon=False)
    finish(fig,'_application_domain','Applicability domain and extreme-value audit')

def main():
    e=parent();a=parse(e);font=e.style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=e.read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Not a Stage 4e JSON')
    else:
        with threadpool_limits(limits=a.threads):
            d,wn,j=data(a,e);r=fit(d,wn,j,a,e)
    r['plot_style']={'palette':COL,'font_requested':'Arial','font_actual':font,'dpi':a.plot_dpi};r=e.clean(r)
    if not a.replot_json:
        def compact(v):
            if isinstance(v,float):return float(f'{v:.9g}')
            if isinstance(v,list):return [compact(x) for x in v]
            if isinstance(v,dict):return {k:compact(x) for k,x in v.items()}
            return v
        r=compact(r);buf=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
        if len(buf)>LIMIT:raise ValueError(f'JSON {len(buf):,} bytes > {LIMIT:,}; no silent truncation')
        (a.out_dir/(NAME+'.json')).write_bytes(buf);print(f'[4e] JSON {len(buf):,} bytes',flush=True)
    draw(r,a);print('[4e] Full / nested R2:',np.asarray(r['panel_data']['metrics']['mean'])[:,0,0],np.asarray(r['panel_data']['selected_metrics']['mean'])[:,0],flush=True)
    print('[4e] Native raw audit:',r['raw_spectral_audit']['status'],flush=True)
if __name__=='__main__':main()
