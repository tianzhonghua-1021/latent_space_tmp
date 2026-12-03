#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5_latent 4b: selective multimodal kernel fusion, nested grouped validation.
Place beside unchanged 5_latent_3e_property_aligned_latent_manifold.py.
No outer test labels enter feature fitting, kernel selection, or weight selection.
"""
from __future__ import annotations
import argparse, importlib.util, json, hashlib
from pathlib import Path
from collections import Counter
from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

NAME='5_latent_4b_selective_multimodal_kernel_fusion'
PARENT=Path(__file__).resolve().with_name('5_latent_3e_property_aligned_latent_manifold.py')
SPACES=['FTIR full','FTIR fine_core','FTIR fine_full','RDKit','Polymer','Chain']
SHORT=['FTIR full','Fine core','Fine full','RDKit','Polymer','Chain']
COLORS=['#E64B35','#4DBBD5','#00A087','#3C5488','#F39B7F','#8491B4']
MODELS=['A: HD concat RBF','B: HD additive RBF','C: Ridge1 additive','D: Mixed fixed','E: Selective equal','F: Selective weighted']
# Fixed hypothesis, not a claim about which view wins. Fine core/full are alternatives.
FIXED=('HD-RBF','OFF','HD-LIN','Ridge1-LIN','Ridge1-LIN','HD-RBF')
OPTIONS=('OFF','HD-LIN','HD-RBF','PCA3-RBF','Ridge1-LIN','Ridge1-RBF','Axis+Res')
EPS=1e-12; LIMIT=10_000_000

def parent():
    if not PARENT.is_file(): raise FileNotFoundError(f'Place unchanged 3e beside 4b: {PARENT}')
    s=importlib.util.spec_from_file_location('stage3e',PARENT); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def parse(e):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--input-1a',type=Path); p.add_argument('--input-3a',type=Path); p.add_argument('--input-4a',type=Path); p.add_argument('--out-dir',type=Path)
    p.add_argument('--target',choices=['CO2'],default='CO2'); p.add_argument('--threads',type=int,default=4); p.add_argument('--seeds',nargs='+',type=int,default=getattr(e,'SEEDS',[40,42,123,2025,2026])); p.add_argument('--outer-folds',type=int,default=5); p.add_argument('--inner-folds',type=int,default=3); p.add_argument('--teacher-folds',type=int,default=3)
    p.add_argument('--alphas',nargs='+',type=float,default=getattr(e,'ALPHAS',[.001,.01,.1,1.,10.])); p.add_argument('--gamma-factors',nargs='+',type=float,default=[.125,.5,1.,2.,8.]); p.add_argument('--fusion-gammas',nargs='+',type=float,default=[.5,1.,2.]); p.add_argument('--weights',nargs='+',type=float,default=[.5,1.,2.,4.]); p.add_argument('--rounds',type=int,default=2); p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--scaling-mode',choices=['stable','original'],default='stable'); p.add_argument('--scale-floor-relative',type=float,default=.001); p.add_argument('--z-limit',type=float,default=5.); p.add_argument('--residual-weight',type=float,default=.5)
    p.add_argument('--plot-dpi',type=int,default=600); p.add_argument('--allow-font-fallback',action='store_true'); p.add_argument('--self-test',action='store_true'); p.add_argument('--replot-json',type=Path)
    a=p.parse_args(); a.root=a.root.resolve(); a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json'; a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json'; a.out_dir=a.out_dir or a.root/('5_latent_4b_self_test_outputs' if a.self_test else '5_latent_4b_outputs')
    for k in ['alphas','gamma_factors','fusion_gammas','weights']:
        v=sorted(set(getattr(a,k))); setattr(a,k,v)
        if not v or not np.isfinite(v).all() or min(v)<=0:p.error(f'Invalid {k}')
    if min(a.outer_folds,a.inner_folds,a.teacher_folds)<2 or min(a.threads,a.rounds)<1 or a.bootstrap<0 or a.plot_dpi<72 or not 0<a.residual_weight<1 or not 0<a.scale_floor_relative<=1 or a.z_limit<=0 or not a.seeds or min(a.seeds)<0 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid settings')
    if 1. not in a.weights:p.error('--weights must include 1 for equal-weight reference')
    return a

def normalize(U,V):
    mu=U.mean(0); U=U-mu; V=V-mu; scale=np.sqrt(np.mean(np.sum(U*U,axis=1)))
    if scale<=EPS:return np.zeros_like(U),np.zeros_like(V)
    return U/scale,V/scale

def center_kernel(K,L,diag):
    """Train-only centering and mean train diagonal normalization (PSD)."""
    mu=K.mean(0); grand=mu.mean(); row=L.mean(1)
    K=K-mu[None,:]-mu[:,None]+grand; L=L-mu[None,:]-row[:,None]+grand
    diag=diag-2*row+grand; scale=np.trace(K)/len(K)
    if scale<=EPS:return np.zeros_like(K),np.zeros_like(L),np.zeros_like(diag)
    return (K+K.T)/(2*scale),L/scale,np.maximum(diag/scale,0.)

def kernel(U,V,kind,gamma):
    if kind=='LIN':return center_kernel(U@U.T,V@U.T,np.sum(V*V,axis=1))
    dd=pdist(U,'sqeuclidean'); positive=dd[dd>EPS]; med=float(np.median(positive)) if len(positive) else 1.
    h=gamma/med
    return center_kernel(np.exp(-h*cdist(U,U,'sqeuclidean')),np.exp(-h*cdist(V,U,'sqeuclidean')),np.ones(len(V)))

def combine(parts,weights):
    w=np.asarray(weights,float); w=w/w.sum(); return tuple(sum(v*p[k] for v,p in zip(w,parts) if v>0) for k in range(3))

def fit_maps(d,tr,te,a,e,seed):
    out=[]; audit=[]; y=d['y']; g=d['groups']
    for j,X in enumerate(d['A']):
        q=e.prepare(X,tr,te,d['coverage'][j],a); Z,T=q['hd']; sub=min(a.teacher_folds,len(set(g[tr])))
        if sub<2:raise ValueError('Not enough groups for fold-local teacher')
        h,l,ll,_,_=e.tune_teacher(X,y,g,tr,d['coverage'][j],a,seed,sub)
        b=e.coordinates(Z,T,y[tr],a.gamma_factors[h],a.alphas[l],a.alphas[ll]); w=np.asarray(b['w']).reshape(-1)
        u,v=Z@w[:,None],T@w[:,None]; R=Z-u@w[None,:]; S=T-v@w[None,:]
        out.append({'HD':normalize(Z,T),'PCA3':normalize(Z@b['P'][:3].T,T@b['P'][:3].T),'Ridge1':normalize(u,v),'Residual':normalize(R,S)})
        audit.append({'space':SPACES[j],'hd_dim':Z.shape[1],'ridge_alpha':a.alphas[ll],'teacher_alpha':a.alphas[l],'teacher_gamma_factor':a.gamma_factors[h],'test_clipped_fraction':q['stability_audit']['test_clipped_fraction']})
    return out,audit

@dataclass
class Bank:
    views: list
    concat: dict
    ntr: int
    nte: int

def make_bank(maps,a):
    views=[]; concat={}
    for m in maps:
        z={}
        z['HD-LIN',0.]=kernel(*m['HD'],'LIN',1.); z['Ridge1-LIN',0.]=kernel(*m['Ridge1'],'LIN',1.)
        for f in a.fusion_gammas:
            for name in ['HD','PCA3','Ridge1']:z[name+'-RBF',f]=kernel(*m[name],'RBF',f)
            z['Axis+Res',f]=combine([z['Ridge1-LIN',0.],kernel(*m['Residual'],'RBF',f)],[1-a.residual_weight,a.residual_weight])
        views.append(z)
    U=np.concatenate([m['HD'][0] for m in maps],axis=1)/np.sqrt(len(maps)); V=np.concatenate([m['HD'][1] for m in maps],axis=1)/np.sqrt(len(maps))
    for f in a.fusion_gammas:concat[f]=kernel(U,V,'RBF',f)
    return Bank(views,concat,len(U),len(V))

# Config = (mode, representations, unnormalized weights, common RBF multiplier).
# Equal-family normalization means FTIR family gets one share, split across active FTIR views.
# A/B/C intentionally use equal VIEW weights as references to the 4a design.
def effective(c):
    mode,rs,ws,f=c; w=np.asarray(ws,float).copy(); w[np.array(rs)=='OFF']=0
    if mode in ('mixed','select'):
        active=np.count_nonzero(w[:3]);
        if active:w[:3]/=active
    if w.sum()<=0:raise ValueError('Empty fusion')
    return w/w.sum()

def fused(bank,c):
    mode,rs,ws,f=c
    if mode=='concat':return bank.concat[f]
    w=effective(c); parts=[]; weights=[]
    for j,r in enumerate(rs):
        if w[j]<=0:continue
        k=(r,0. if r.endswith('-LIN') else f); parts.append(bank.views[j][k]); weights.append(w[j])
    return combine(parts,weights)

def krr_path(K,L,y,alphas):
    vals,Q=np.linalg.eigh(K); vals=np.maximum(vals,0.); mu=y.mean(); z=Q.T@(y-mu)
    return mu+(L@Q)@(z[:,None]/(vals[:,None]+np.asarray(alphas)[None,:]))

def cfg(mode,rs,f,ws=None):return (mode,tuple(rs),tuple([1.]*6 if ws is None else ws),float(f))
def serialize(c,alpha):return {'mode':c[0],'representations':list(c[1]),'raw_weights':list(c[2]),'effective_weights':effective(c).tolist(),'gamma_factor':c[3],'alpha':float(alpha)}

def optimize(inner,a):
    """All configuration/weight/alpha comparisons use pooled inner-validation SSE."""
    cache={}; al=np.asarray(a.alphas); denom=sum(len(yv) for _,_,yv in inner)
    def evaluate(c):
        if c not in cache:
            loss=np.zeros(len(al))
            for bank,yt,yv in inner:
                K,L,_=fused(bank,c); pred=krr_path(K,L,yt,al); loss+=np.sum((pred-yv[:,None])**2,axis=0)
            i=int(np.argmin(loss)); cache[c]=(float(loss[i]/denom),float(al[i]))
        return cache[c]
    def best(cs):return min(cs,key=lambda c:evaluate(c)[0])
    def gamma_search(c):return best([cfg(c[0],c[1],f,c[2]) for f in a.fusion_gammas])
    A=best([cfg('concat',['HD-RBF']*6,f) for f in a.fusion_gammas]); B=best([cfg('view',['HD-RBF']*6,f) for f in a.fusion_gammas]); C=cfg('view',['Ridge1-LIN']*6,a.fusion_gammas[0]); D=best([cfg('mixed',FIXED,f) for f in a.fusion_gammas])
    # E: all four physical families equal before normalization, with per-view representation choices.
    # Allow turning individual views off, but keep >=1 spectral view and all structural families in E.
    starts=[D,cfg('select',['HD-RBF','OFF','HD-RBF','HD-RBF','HD-RBF','HD-RBF'],B[3]),cfg('select',['Ridge1-LIN','OFF','Ridge1-LIN','Ridge1-LIN','Ridge1-LIN','Ridge1-LIN'],B[3])]
    E=best([cfg('select',x[1],x[3]) for x in starts]);
    for _ in range(a.rounds):
        prev=E
        for j in range(6):
            cs=[E]
            for r in OPTIONS:
                if j>=3 and r=='OFF':continue
                rr=list(E[1]);rr[j]=r
                if all(x=='OFF' for x in rr[:3]):continue
                cs.append(cfg('select',rr,E[3]))
            E=best(cs)
        E=gamma_search(E)
        if E==prev:break
    # F: joint representation/weight coordinate search; 0/OFF can remove a whole family.
    F=E
    for _ in range(a.rounds):
        prev=F
        for j in range(6):
            cs=[F]
            for r in OPTIONS:
                for w in ([0.] if r=='OFF' else a.weights):
                    rr=list(F[1]);ww=list(F[2]);rr[j]=r;ww[j]=w
                    if all(x=='OFF' for x in rr):continue
                    cs.append(cfg('select',rr,F[3],ww))
            F=best(cs)
        F=gamma_search(F)
        if F==prev:break
    results=[(c,*evaluate(c)) for c in (A,B,C,D,E,F)]
    return results,len(cache)

def metrics(y,p):
    return [1-np.sum((y-p)**2)/max(np.sum((y-y.mean())**2),EPS),np.mean(abs(y-p)),float(spearmanr(y,p).statistic) if np.std(p)>EPS and np.std(y)>EPS else 0.]

def summary(x):
    x=np.asarray(x); return {'mean':x.mean(0),'sd':x.std(0,ddof=1 if len(x)>1 else 0)}

def paired_boot(y,g,P,Q,n,seed=426):
    # P/Q: seed x model x sample; group resampling, same samples for all models/seeds.
    if not n:return None
    rng=np.random.default_rng(seed); groups=[np.flatnonzero(g==v) for v in np.unique(g)]; delta=[]
    for _ in range(n):
        ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))]); yy=y[ix]; den=np.sum((yy-yy.mean())**2)
        if den<=EPS:continue
        delta.append(((np.sum((Q[...,ix]-yy)**2,axis=-1)-np.sum((P[...,ix]-yy)**2,axis=-1))/den).mean(0))
    if not delta:return None
    v=np.asarray(delta);return {'ci95':np.quantile(v,[.025,.975],axis=0).T,'positive_fraction':(v>0).mean(0),'n_valid':len(v)}

def reference(a,d,folds):
    p=a.input_4a or a.root/'5_latent_4a_outputs/5_latent_4a_property_guided_multimodal_fusion.json'
    if a.self_test:return None,None
    if not p.is_file():
        if a.input_4a:raise FileNotFoundError(p)
        return None,None
    j=json.loads(p.read_text(encoding='utf-8')); c=j['cohort']; pars=j['parameters']; keys=['seeds','outer_folds','inner_folds','teacher_folds','scaling_mode','scale_floor_relative','z_limit','alphas','gamma_factors']
    ok=(j['experiment']=='5_latent_4a_property_guided_multimodal_fusion' and c['item_ids']==np.asarray(d['ids']).tolist() and c['canonical_groups']==np.asarray(d['groups']).tolist() and np.allclose(c['CO2_log10_barrer'],d['y']) and np.array_equal(j['oof']['outer_fold_id'],folds) and all(pars.get(k)==getattr(a,k) for k in keys) and all(j['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a']))
    if not ok:raise ValueError('4a reference does not match cohort, source hashes, splits or preprocessing/teacher settings; use matching JSON')
    q=np.asarray(j['oof']['nested_selected_predictions'],float)
    if q.shape!=folds.shape or not np.isfinite(q).all():raise ValueError('Invalid 4a OOF')
    return q,{'path':str(p.resolve()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'matched':True}

def fit(d,a,e):
    y=np.asarray(d['y'],float);g=np.asarray(d['groups']);n=len(y);ns=len(a.seeds);nm=len(MODELS)
    if len(d['A'])!=6:raise ValueError('Expected six spaces in 3e order')
    pred=np.full((ns,nm,n),np.nan); folds=np.full((ns,n),-1,int); chosen=np.full((ns,n),np.nan); domain=np.full((ns,n),np.nan); ab=np.full((ns,7,n),np.nan); records=[]; count=np.zeros((6,len(OPTIONS)),int); weights=[]; selected_count=np.zeros(nm,int)
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(e.splits(g,np.arange(n),a.outer_folds,seed)):
            tr=np.asarray(tr);te=np.asarray(te); assert not set(g[tr])&set(g[te]); folds[si,te]=fi
            print(f'[4b] seed {seed} | outer {fi+1}/{a.outer_folds}',flush=True); inner=[]
            for ii,(it,iv) in enumerate(e.splits(g,tr,a.inner_folds,seed*1009+fi*37+17)):
                it=np.asarray(it);iv=np.asarray(iv); assert not set(g[it])&set(g[iv]); assert not set(it)&set(te) and not set(iv)&set(te)
                maps,_=fit_maps(d,it,iv,a,e,seed*100003+fi*1009+ii*37+23);inner.append((make_bank(maps,a),y[it],y[iv]))
            results,nc=optimize(inner,a)
            from copy import copy
            aa=copy(a);aa.teacher_folds=a.inner_folds
            maps,audit=fit_maps(d,tr,te,aa,e,seed*1009+fi*37+17); bank=make_bank(maps,a); configs=[]
            for mi,(c,loss,alpha) in enumerate(results):
                K,L,diag=fused(bank,c); pred[si,mi,te]=krr_path(K,L,y[tr],[alpha])[:,0]; configs.append({**serialize(c,alpha),'model':MODELS[mi],'inner_mse':loss})
            mi=int(np.argmin([q[1] for q in results]));chosen[si,te]=pred[si,mi,te];selected_count[mi]+=1
            c,_,alpha=results[-1]; w=effective(c); weights.append(w)
            for j,r in enumerate(c[1]):count[j,OPTIONS.index(r)]+=1
            K,L,diag=fused(bank,c); dist=np.maximum(diag[:,None]+np.diag(K)[None,:]-2*L,0.); domain[si,te]=np.sqrt(dist.min(1))
            # Fixed-config removal: same learned alpha and remaining kernel settings, renormalized.
            for j,drop in enumerate([[i] for i in range(6)]+[[0,1,2]]):
                # Freeze learned effective weights, including the original FTIR allocation.
                rr=list(c[1]);ww=w.copy()
                for k in drop:rr[k]='OFF';ww[k]=0
                if ww.sum()<=EPS:ab[si,j,te]=y[tr].mean()
                else:
                    cc=cfg('view',rr,c[3],ww);kk,ll,_=fused(bank,cc);ab[si,j,te]=krr_path(kk,ll,y[tr],[alpha])[:,0]
            records.append({'seed':seed,'fold':fi,'train_indices':tr,'test_indices':te,'teacher_audit':audit,'choices':configs,'nested_selected':MODELS[mi],'n_inner_configs_evaluated':nc})
            print('  inner winner:',MODELS[mi], '| F:',c[1],np.round(w,2),flush=True)
    if np.any(folds<0) or not all(np.isfinite(q).all() for q in [pred,chosen,domain,ab]):raise RuntimeError('Incomplete OOF')
    met=np.array([[metrics(y,p) for p in row] for row in pred]); sm=np.array([metrics(y,p) for p in chosen]); abm=np.array([[metrics(y,p) for p in row] for row in ab]); full=pred[:,-1,:]; W=np.asarray(weights)
    pairs=[(1,0),(2,1),(3,1),(4,3),(5,4),(5,1)]; P=np.stack([pred[:,i] for i,j in pairs],1); Q=np.stack([pred[:,j] for i,j in pairs],1); boot=paired_boot(y,g,P,Q,a.bootstrap)
    drop=met[:,-1,0,None]-abm[:,:,0]; dropboot=paired_boot(y,g,np.repeat(full[:,None,:],7,axis=1),ab,a.bootstrap,427)
    ref,refinfo=reference(a,d,folds); refmetrics=None; refboot=None
    if ref is not None:
        refmetrics=summary([metrics(y,v) for v in ref]); refboot=paired_boot(y,g,chosen[:,None,:],ref[:,None,:],a.bootstrap,428)
    # Rank domain by distance within each outer fold (avoids arbitrary scales across kernels).
    domain_rank=np.zeros_like(domain)
    from scipy.stats import rankdata
    for si in range(ns):
        for fi in range(a.outer_folds):
            ix=np.flatnonzero(folds[si]==fi);domain_rank[si,ix]=(rankdata(domain[si,ix])-.5)/len(ix)
    err=abs(full-y); bins=np.minimum((domain_rank*4).astype(int),3); domain_mae=np.array([[err[s,bins[s]==k].mean() if np.any(bins[s]==k) else np.nan for k in range(4)] for s in range(ns)])
    domain_mean=[float(np.mean(err[bins==k])) if np.any(bins==k) else None for k in range(4)]; domain_n=[int((bins==k).sum()) for k in range(4)]
    params={k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','teacher_folds','alphas','gamma_factors','fusion_gammas','weights','rounds','bootstrap','scaling_mode','scale_floor_relative','z_limit','residual_weight']}
    return {'experiment':NAME,'revision':'1','target':a.target,'source':d['source'],'parent_script_sha256':hashlib.sha256(PARENT.read_bytes()).hexdigest() if PARENT.is_file() else None,'parameters':params,'reference_4a':refinfo,'cohort':{'item_ids':d['ids'],'canonical_groups':g,'CO2_log10_barrer':y,'n_items':n,'n_canonical_groups':len(set(g))},'panel_data':{'models':MODELS,'spaces':SPACES,'options':OPTIONS,'metric_order':['R2','MAE','Spearman'],'metrics_per_seed':met,'metrics':summary(met),'nested_selected_metrics_per_seed':sm,'nested_selected_metrics':summary(sm),'contrasts':{'labels':[f'{chr(65+i)} - {chr(65+j)}' for i,j in pairs],'delta_R2':summary(met[:,[i for i,j in pairs],0]-met[:,[j for i,j in pairs],0]),'bootstrap':boot},'selection_counts_F':count,'effective_weights_F':summary(W),'weights_per_outer_fold':W,'nested_selection_counts':selected_count,'ablation':{'labels':SHORT+['All FTIR'],'metrics_per_seed':abm,'delta_R2':summary(drop),'bootstrap':dropboot},'domain':{'rank_bin_mae':domain_mean,'rank_bin_n':domain_n},'reference_4a_metrics':refmetrics,'nested_vs_4a_bootstrap':refboot},'oof':{'predictions':pred,'nested_selected_predictions':chosen,'ablation_predictions':ab,'outer_fold_id':folds,'F_nearest_kernel_distance':domain,'F_distance_within_fold_rank':domain_rank},'outer_folds':records,'plot_style':{'font':'Arial','dpi':a.plot_dpi,'palette':COLORS},'limitations':['D is a fixed scientific hypothesis, not recovered historical per-view assignments. E/F use greedy coordinate search, not exhaustive global optimization.','A is a centered trace-normalized concatenated RBF comparator, not an exact reproduction of 4a.','A-C use equal view weighting; D-F divide spectral weights among active FTIR views (four-family baseline). FTIR fine_core and fine_full overlap.','E/F select using the same inner CV used for tuning; outer groups are held out. F is predeclared primary; selection among A-F is separately evaluated.','Group bootstrap is conditional on fixed OOF predictions and does not include refitting/selection uncertainty. Multiple contrasts exploratory, no multiplicity correction.','Ablation fixes representations and alpha and renormalizes surviving effective weights; not a retrained best-without-modality comparison.','Domain rank is relative to each test fold, not a prospective applicability-domain threshold or calibrated uncertainty.','Repeated use of this cohort across research stages is not independent confirmation.']}

def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x):raise ValueError('Nonfinite JSON number')
    if isinstance(x,Path):return str(x)
    return x

def draw(r,path):
    p=r['panel_data']; colors=r['plot_style']['palette']; labels=['A','B','C','D','E','F']; m=np.asarray(p['metrics']['mean']); sd=np.asarray(p['metrics']['sd']); x=np.arange(6)
    fig,axes=plt.subplots(3,3,figsize=(15,12),layout='constrained'); ax=axes.ravel()
    def bars(a,v,s,labs,cs,ylabel):
        a.bar(np.arange(len(v)),v,yerr=s,color=cs,edgecolor='white',linewidth=.5,error_kw={'ecolor':'#263754','capsize':3,'elinewidth':.8}); a.set_xticks(np.arange(len(v)),labs); a.set_ylabel(ylabel);a.grid(axis='y',alpha=.15);a.axhline(0,color='#8491B4',lw=.7)
    for i,(lab,title) in enumerate([(r'OOF $R^2$','(a) Group-split prediction'),('OOF MAE (log10 Barrer)','(b) Prediction error'),('OOF Spearman rho','(c) Ranking performance')]):
        bars(ax[i],m[:,i],sd[:,i],labels,colors,lab);ax[i].set_title(title,loc='left')
    ref=p['reference_4a_metrics']
    if ref is not None:
        for i in range(3):ax[i].axhline(ref['mean'][i],ls='--',color='#263754',lw=1,label='4a nested selected');ax[i].legend(frameon=False,fontsize=8)
    ax[0].axhline(.5,ls=':',color='#8491B4',lw=.7);ax[0].axhline(.7,ls=':',color=colors[0],lw=.7)
    for j,v in enumerate(m[:,0]):ax[0].annotate(f'{v:.3f}',(j,v+sd[j,0]),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
    ax[0].margins(y=.15)
    def delta(a,q,labs,title):
        v=np.asarray(q['delta_R2']['mean']);xx=np.arange(len(v));a.bar(xx,v,color=[colors[2] if z>=0 else colors[0] for z in v]);b=q['bootstrap']
        if b is not None:
            ci=np.asarray(b['ci95']);a.vlines(xx,ci[:,0],ci[:,1],color='#263754',lw=.9);a.hlines(ci[:,0],xx-.09,xx+.09,color='#263754',lw=.9);a.hlines(ci[:,1],xx-.09,xx+.09,color='#263754',lw=.9)
        a.set_xticks(xx,labs,rotation=30,ha='right');a.axhline(0,color='#8491B4',lw=.8);a.set_ylabel(r'Paired $\Delta R^2$');a.set_title(title,loc='left');a.grid(axis='y',alpha=.15)
    delta(ax[3],p['contrasts'],p['contrasts']['labels'],'(d) Fusion contrasts (95% group CI)')
    a=ax[4];ct=np.asarray(p['selection_counts_F']);im=a.imshow(ct,cmap=LinearSegmentedColormap.from_list('selection',['#ffffff',colors[3]]),aspect='auto',vmin=0,vmax=max(1,ct.sum(1).max()));a.set_xticks(range(len(OPTIONS)),OPTIONS,rotation=45,ha='right');a.set_yticks(range(6),SHORT);a.set_title('(e) F representation selections',loc='left')
    for i,j in np.ndindex(ct.shape):a.text(j,i,str(ct[i,j]),ha='center',va='center',fontsize=8,color='white' if ct[i,j]>.55*ct.sum(1).max() else '#263754')
    fig.colorbar(im,ax=a,shrink=.75,label='Outer folds')
    a=ax[5];W=np.asarray(p['weights_per_outer_fold']);q=a.boxplot(W,positions=x,widths=.56,patch_artist=True,showfliers=False,medianprops={'color':'#263754'});
    for patch,c in zip(q['boxes'],colors):patch.set_facecolor(c);patch.set_alpha(.65)
    for j in range(6):a.scatter(np.full(len(W),j)+np.linspace(-.09,.09,len(W)),W[:,j],s=9,color=colors[j],alpha=.45)
    a.set_xticks(x,SHORT,rotation=35,ha='right');a.set_ylabel('Effective kernel weight');a.set_ylim(-.03,1.04);a.set_title('(f) F learned weight stability',loc='left');a.grid(axis='y',alpha=.15)
    delta(ax[6],p['ablation'],p['ablation']['labels'],'(g) F fixed-config removal (95% CI)')
    a=ax[7];y=np.asarray(r['cohort']['CO2_log10_barrer']);pr=np.asarray(r['oof']['predictions'])[:,-1];sel=np.asarray(r['oof']['nested_selected_predictions']);a.scatter(np.tile(y,len(pr)),pr.ravel(),s=9,alpha=.28,color=colors[3],label=f"F: {m[-1,0]:.3f}");a.scatter(np.tile(y,len(sel)),sel.ravel(),s=8,alpha=.18,color=colors[0],label=f"Nested: {p['nested_selected_metrics']['mean'][0]:.3f}");lo=min(y.min(),pr.min(),sel.min());hi=max(y.max(),pr.max(),sel.max());a.plot([lo,hi],[lo,hi],'--',color='#8491B4',lw=.8);a.set_xlabel('Measured log10 CO2 (Barrer)');a.set_ylabel('OOF predicted log10 CO2');a.set_title('(h) Held-out group predictions',loc='left');a.legend(frameon=False,title=r'$R^2$',fontsize=8)
    a=ax[8];v=p['domain']['rank_bin_mae'];nn=p['domain']['rank_bin_n'];a.bar(range(4),[np.nan if z is None else z for z in v],color=[colors[i] for i in [1,2,3,0]]);a.set_xticks(range(4),['Q1 near','Q2','Q3','Q4 far']);a.set_ylabel('F MAE (log10 Barrer)');a.set_title('(i) Error vs. relative kernel distance',loc='left');a.grid(axis='y',alpha=.15)
    for i,(z,n) in enumerate(zip(v,nn)):
        if z is not None:a.annotate(f'n={n}',(i,z),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
    a.margins(y=.15)
    fig.suptitle(f"5_latent | Stage 4b: Selective multimodal kernel fusion | {r['cohort']['n_items']} Items / {r['cohort']['n_canonical_groups']} groups\nNested grouped validation | A: concat RBF; B: additive HD; C: Ridge1; D: mixed; E: selective equal; F: selective weighted\nError bars: seed SD; intervals: conditional group bootstrap",fontsize=13,fontweight='bold');fig.savefig(path,dpi=r['plot_style']['dpi'],bbox_inches='tight');plt.close(fig)

def main():
    global COLORS
    e=parent(); a=parse(e)
    # Preserve the exact project palette, font rules and data loading from 3e.
    COLORS=list(e.PALETTE); font=e.style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8'))
        if r['experiment']!=NAME:raise ValueError('Not a 4b JSON')
    else:
        if [str(s).lower().replace(' ','').replace('_','') for s in e.SPACES]!=[s.lower().replace(' ','').replace('_','') for s in SPACES]:
            # Parent order is expected from 3a/4a; do not silently reinterpret columns.
            print('Parent space labels:',list(e.SPACES),flush=True)
            if len(e.SPACES)!=6:raise ValueError('Expected six parent spaces')
            def key(s):
                s=str(s).lower().replace(' ','').replace('_','').replace('-','')
                if 'fine' in s and 'core' in s:return 'finecore'
                if 'fine' in s and 'full' in s:return 'finefull'
                if 'ftir' in s and 'fine' not in s:return 'ftir'
                if 'rdkit' in s:return 'rdkit'
                if 'polymer' in s:return 'polymer'
                if 'chain' in s:return 'chain'
                return s
            if [key(s) for s in e.SPACES]!=[key(s) for s in SPACES]:raise ValueError('Parent space order mismatch')
        with threadpool_limits(limits=a.threads):r=fit(e.synthetic() if a.self_test else e.load(a),a,e)
    r['plot_style'].update(font_actual=font,dpi=a.plot_dpi);r=clean(r);buf=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(buf)>LIMIT:raise ValueError(f'JSON exceeds 10 MB: {len(buf)} bytes; not truncated')
    png=a.out_dir/(NAME+'.png');jp=a.out_dir/(NAME+'.json');draw(r,png)
    if not a.replot_json:jp.write_bytes(buf)
    print(f'JSON bytes: {len(buf)}');print(png);print(a.replot_json or jp)
    for lab,v in zip(MODELS,r['panel_data']['metrics']['mean']):print(f'{lab}: R2={v[0]:.4f}, MAE={v[1]:.4f}, Spearman={v[2]:.4f}')
    print('Nested-selected R2:',r['panel_data']['nested_selected_metrics']['mean'][0]);print('F mean effective weights:',dict(zip(SPACES,r['panel_data']['effective_weights_F']['mean'])))
    if r['reference_4a'] is None:print('No matched 4a JSON; no direct comparison made.')
if __name__=='__main__':main()
