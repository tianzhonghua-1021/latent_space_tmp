#!/usr/bin/env python
"""11b: property-guided full FTIR window interaction mapping.
Run with the previous 7a/4b/5a/8d/9a/10a/10b scripts in polybench2026.
No physical-label supervision, no new shared/private decomposition. One PNG + JSON.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, itertools, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_11b_spectral_interaction_mapping'
EPS=1e-10
ALPHAS=np.array([.01,.1,1.,10.])
KINDS=('Linear','Additive','Interaction','C+Additive','C+Interaction')
COL=['#406D9B','#228577','#BE8844','#8D73AD','#64748b']

def load(p,n):
    if not p.is_file(): raise FileNotFoundError(f'Required upstream script: {p}')
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m

def windows(grid,width):
    if width<=0 or 3000%width:raise ValueError('window width must divide 3000')
    edges=np.arange(600,3601,width); masks=[]
    for i,(l,h) in enumerate(zip(edges[:-1],edges[1:])):
        masks.append(np.flatnonzero((grid>=l)&((grid<h) if i<len(edges)-2 else (grid<=h))))
    if not np.array_equal(np.concatenate(masks),np.arange(len(grid))):raise ValueError('Grid and windows must cover 600–3600 exactly once')
    if min(map(len,masks))<2:raise ValueError('Need at least two grid bins per window')
    return edges,masks

def profile(x,z):
    # Retain all supported local spectral bins; no peak picking, no local PCA.
    # One scale per block retains within-window variance geometry.
    x=np.asarray(x,float);z=np.asarray(z,float);ok=np.isfinite(x).sum(0)>=2
    if not ok.any():return np.zeros((len(x),1)),np.zeros((len(z),1)),0
    x=x[:,ok];z=z[:,ok];med=np.nanmedian(np.where(np.isfinite(x),x,np.nan),0)
    x=np.where(np.isfinite(x),x,med);z=np.where(np.isfinite(z),z,med);mu=x.mean(0);x=x-mu;z=z-mu
    scale=np.sqrt(np.mean(np.sum(x*x,axis=1)))
    if scale<=EPS:return np.zeros((len(x),1)),np.zeros((len(z),1)),0
    return x/scale,z/scale,int(ok.sum())

def center(K,L):
    m=K.mean(0);gm=m.mean();return (K-K.mean(1)[:,None]-m+gm,L-L.mean(1)[:,None]-m+gm)

def normalize(K,L):
    K,L=center(K,L);s=np.trace(K)/len(K)
    if s<=EPS:return np.zeros_like(K),np.zeros_like(L)
    return (K/s+K.T/s)/2,L/s

def kernel(x,z,kind,gamma):
    if kind=='Linear':K=x@x.T;L=z@x.T
    else:K=np.exp(-gamma*cdist(x,x,'sqeuclidean'));L=np.exp(-gamma*cdist(z,x,'sqeuclidean'))
    return normalize(K,L)

def add(*K):return tuple(sum(k[i] for k in K) for i in (0,1))
def mul(a,b):return normalize(a[0]*b[0],a[1]*b[1])
def weighted(a,w):return a[0]*w,a[1]*w

def predict(K,y):
    # y: train groups x (real and permuted targets); columns share kernel eigensystem.
    k,l=K;ym=y.mean(0);d,u=eigh(k,check_finite=False);d=np.maximum(d,0.)
    coeff=(u.T@(y-ym))[:,None,:]/(d[:,None,None]+ALPHAS[None,:,None]);return np.einsum('ij,jak->iak',l@u,coeff,optimize=True)+ym

def features(up,A,B,S,F,C,t,e,masks,a):
    assert not np.intersect1d(t,e).size
    parents,*_=B.parents(up,A,S,F,C,t,e,a)
    raw=profile(F[t],F[e]);blocks=[profile(F[t][:,m],F[e][:,m]) for m in masks]
    lin=[kernel(x,z,'Linear',a.window_gamma) for x,z,_ in blocks];rbf=[kernel(x,z,'RBF',a.window_gamma) for x,z,_ in blocks]
    kc=kernel(*parents['C'],'RBF',a.window_gamma)
    return parents,raw,blocks,lin,rbf,kc

def pair_kernels(lin,rbf,kc,i,j,weight):
    # Same main-effect weights in both nested models. Product of centered RBFs
    # is a PSD empirical interaction kernel, re-centered and trace-normalized.
    L=weighted(add(lin[i],lin[j]),.5);A=weighted(add(rbf[i],rbf[j]),.5)
    I=add(A,weighted(mul(rbf[i],rbf[j]),weight));CA=add(kc,A);CI=add(kc,I)
    return L,A,I,CA,CI

def baselines(A,p,raw,y):
    p=dict(p);p['RawFTIR']=raw[:2];p['C+RawFTIR']=A.combo(p['C'],raw[:2]);p['C+PCA24']=A.combo(p['C'],p['F'])
    out={}
    for k in ('C','S','C+S','F','RawFTIR','C+RawFTIR','C+PCA24'):
        for est in ('Ridge','KRR'):out[k+' / '+est]=A.predict(p[k],y,est)[0]
    return out

def split_eval(up,A,B,S,F,C,Y,t,e,masks,pairs,a):
    p,raw,bl,lin,rbf,kc=features(up,A,B,S,F,C,t,e,masks,a);nt=len(Y.T);ns=len(masks);npair=len(pairs);ne=len(e)
    # Only the real labels enter conventional property baselines; null targets
    # undergo the same complete window-pair search and alpha selection.
    single=np.empty((2,ns,ne,len(ALPHAS),nt));pair=np.empty((len(KINDS),npair,ne,len(ALPHAS),nt))
    for i in range(ns):
        single[0,i]=predict(lin[i],Y[t]);single[1,i]=predict(rbf[i],Y[t])
    for q,(i,j) in enumerate(pairs):
        for k,K in enumerate(pair_kernels(lin,rbf,kc,i,j,a.interaction_weight)):pair[k,q]=predict(K,Y[t])
    ck=predict(kc,Y[t]);base=baselines(A,p,raw,Y[t,0]);return single,pair,ck,base,(p,raw,bl)

def loss(P,y):return ((P-y[None,None,:,None,:])**2).sum(2)
def take(P,idx):
    # model x candidate x sample x alpha x target; idx model x candidate x target
    return np.take_along_axis(P,idx[:,:,None,None,:],axis=3).squeeze(3)

def selection(pl,sl):
    # pl/sl: pooled inner-validation errors after optimizing alpha separately.
    return {'Single':np.argmin(sl[1],axis=0), 'DirectGain':np.argmax(pl[1]-pl[2],axis=0),
            'DirectBest':np.argmin(pl[2],axis=0),'ConditionalGain':np.argmax(pl[3]-pl[4],axis=0),
            'ConditionalBest':np.argmin(pl[4],axis=0)}

def cat_readout(p,raw,bl,idx_c,idx_d,pairs,y,a,seed):
    from catboost import CatBoostRegressor
    def both(idx):
        i,j=pairs[idx];return tuple(np.column_stack((bl[i][k],bl[j][k])) for k in (0,1))
    d=both(idx_d);c=both(idx_c);x={'C':p['C'],'RawFTIR':raw[:2],'PCA24':p['F'],'DirectBest pair':d,'C+RawFTIR':tuple(np.column_stack((p['C'][k],raw[k])) for k in (0,1)),'C+ConditionalBest pair':tuple(np.column_stack((p['C'][k],c[k])) for k in (0,1))}
    out={}
    # Fixed preset, not a tuned CatBoost comparison; selected pairs came solely from inner KRR search.
    for k,(tr,te) in x.items():
        mod=CatBoostRegressor(depth=4,iterations=a.cat_iterations,learning_rate=.05,loss_function='RMSE',random_seed=int(seed)%2147483647,thread_count=1,verbose=False,allow_writing_files=False);mod.fit(tr,y);out[k]=mod.predict(te)
    return out

def run(up,A,B,S,F,C,y,groups,outer,grid,a):
    edges,masks=windows(grid,a.window_width);pairs=list(itertools.combinations(range(len(masks)),2));n=len(y);ns=len(a.seeds);nr=len(masks);npair=len(pairs);nt=1+a.permutations
    if npair<1:raise ValueError('Need at least two windows')
    rng=np.random.default_rng(a.search_seed);Y=np.column_stack([y,*[rng.permutation(y) for _ in range(a.permutations)]])
    # OOF arrays are internal; JSON exports only maps and selected-model predictions.
    sp=np.full((ns,2,nr,n),np.nan);pp=np.full((ns,len(KINDS),npair,n),np.nan);bmean=np.full((ns,n,nt),np.nan)
    sel={};base={};cat={};random_err={};records=[];coverage=[];used=np.zeros((ns,n),int)
    for si,seed in enumerate(a.seeds):
        for fi,(t,e) in enumerate(outer[seed]):
            t=np.asarray(t);e=np.asarray(e);assert not set(t)&set(e);used[si,e]+=1;fseed=int(seed)*1009+fi*107+a.search_seed
            sums=np.zeros((len(KINDS),npair,len(ALPHAS),nt));ss=np.zeros((2,nr,len(ALPHAS),nt));cs=np.zeros((len(ALPHAS),nt));bs={}
            for it,iv in KFold(a.audit_inner_folds,shuffle=True,random_state=fseed%2**32).split(t):
                tr,va=t[it],t[iv];s,p,c,b,_=split_eval(up,A,B,S,F,C,Y,tr,va,masks,pairs,a);sums+=loss(p,Y[va]);ss+=loss(s,Y[va]);cs+=((c-Y[va,None,:])**2).sum(0)
                for k,v in b.items():bs[k]=bs.get(k,0)+((v-y[va,None])**2).sum(0)
            ai=np.argmin(sums,axis=2);asi=np.argmin(ss,axis=2);aci=np.argmin(cs,axis=0)
            pl=np.min(sums,axis=2);sl=np.min(ss,axis=2);choice=selection(pl,sl)
            s,p,c,b,feat=split_eval(up,A,B,S,F,C,Y,t,e,masks,pairs,a);s=take(s,asi);p=take(p,ai);c=c[:,aci,np.arange(nt)]
            sp[si,:,:,e]=s[:,:,:,0].transpose(2,0,1);pp[si,:,:,e]=p[:,:,:,0].transpose(2,0,1)
            bmean[si,e]=((Y[e]-Y[t].mean(0))**2)
            def store(dic,key,val):
                if key not in dic:dic[key]=np.full((ns,n,*val.shape[1:]),np.nan)
                dic[key][si,e]=val
            for k,v in b.items():store(base,k,v[:,np.argmin(bs[k])]);
            store(sel,'C kernel',c)
            for tag,i in choice.items():
                if tag=='Single':store(sel,'Selected single',s[1,i,:,np.arange(nt)].T);continue
                ks=(3,4) if tag.startswith('Conditional') else (0,1,2)
                for k in ks:store(sel,tag+' / '+KINDS[k],p[k,i,:,np.arange(nt)].T)
            # Random pairs sampled uniformly without replacement; equal window count.
            # Tune their alpha independently using the same inner folds, average losses, not predictions.
            rr=np.random.default_rng(fseed);ri=rr.choice(npair,size=min(a.random_pairs,npair),replace=False)
            for k in (1,2,3,4):store(random_err,KINDS[k],((p[k,ri,:,0]-y[e][None,:])**2).mean(0))
            if not a.skip_catboost:
                for k,v in cat_readout(*feat,int(choice['ConditionalBest'][0]),int(choice['DirectBest'][0]),pairs,y[t],a,fseed).items():store(cat,k,v)
            records.append({'seed':seed,'fold':fi,'selected':{k:(int(v[0]) if k=='Single' else list(pairs[v[0]])) for k,v in choice.items()},'selected_alpha':{k:({KINDS[j]:float(ALPHAS[ai[j,v[0],0]]) for j in ((3,4) if k.startswith('Conditional') else (0,1,2))} if k!='Single' else {'RBF':float(ALPHAS[asi[1,v[0],0]])}) for k,v in choice.items()},'null_selected':{k:v[1:].tolist() for k,v in choice.items()},'random_pairs':[list(pairs[i]) for i in ri]})
            coverage.append([w[2] for w in feat[2]])
            print(f'[11b] seed={seed}, fold={fi+1}/{len(outer[seed])}; selected direct={pairs[choice["DirectGain"][0]]}; conditional={pairs[choice["ConditionalGain"][0]]}',flush=True)
    assert (used==1).all() and np.isfinite(sp).all() and np.isfinite(pp).all() and np.isfinite(bmean).all()
    for d in (sel,base,cat,random_err):assert all(np.isfinite(v).all() for v in d.values())
    den=bmean[:,:,0];draw=np.random.default_rng(a.search_seed+19).multinomial(n,np.ones(n)/n,size=a.bootstrap).astype(float)
    err=lambda p:(p-y)**2
    metric=lambda p:A.metrics(y,p,den)
    def small(p,keep=False):
        m=metric(p)
        if not keep:m.pop('OOF_prediction',None)
        return m
    def gain(p,q):return A.gain(err(p),err(q),den,draw)
    selected={k:small(v[:,:,0],True) for k,v in sel.items()};bas={k:small(v,True) for k,v in base.items()};cats={k:small(v,True) for k,v in cat.items()}
    gains={};null={};random={}
    for tag in ('DirectGain','DirectBest','ConditionalGain','ConditionalBest'):
        cond=tag.startswith('Conditional');ka='C+Additive' if cond else 'Additive';ki='C+Interaction' if cond else 'Interaction';v=sel[tag+' / '+ki];q=sel[tag+' / '+ka];gains[tag+' interaction vs additive']=gain(v[:,:,0],q[:,:,0]);gains[tag+' vs random interaction']=A.gain(err(v[:,:,0]),random_err[ki],den,draw)
        if cond:
            gains[tag+' vs C kernel']=gain(v[:,:,0],sel['C kernel'][:,:,0]);gains[tag+' vs C Ridge']=gain(v[:,:,0],base['C / Ridge']);gains[tag+' vs C KRR']=gain(v[:,:,0],base['C / KRR']);gains[tag+' vs C+PCA24 KRR']=gain(v[:,:,0],base['C+PCA24 / KRR']);gains[tag+' vs C+S Ridge']=gain(v[:,:,0],base['C+S / Ridge']);gains[tag+' vs C+RawFTIR KRR']=gain(v[:,:,0],base['C+RawFTIR / KRR'])
        else:
            gains[tag+' vs selected single']=gain(v[:,:,0],sel['Selected single'][:,:,0]);gains[tag+' vs raw FTIR KRR']=gain(v[:,:,0],base['RawFTIR / KRR'])
        # Null tests reproduce search/alpha tuning, then evaluate permuted outcomes on outer test.
        delta=(((q-Y[None,:,:])**2-(v-Y[None,:,:])**2).sum(1)/np.maximum(EPS,bmean.sum(1))).mean(0);null[tag]={'observed':float(delta[0]),'permuted':delta[1:],'empirical_one_sided_p':float((1+np.sum(delta[1:]>=delta[0]))/nt) if nt>1 else None}
    for k,v in random_err.items():random[k]={'skill':float(np.mean(1-v.sum(1)/den.sum(1))),'per_seed_skill':1-v.sum(1)/den.sum(1)}
    # All fixed pair maps: separate grouped OOF evaluation. These maps are exploratory,
    # not a valid estimate of post-hoc best pair performance; selection paths above are nested.
    es=err(sp);ep=err(pp);scale=np.sum((y-y.mean())**2);rd=den.sum(1)
    r2s=(1-es.sum(-1)/scale).mean(0);r2p=(1-ep.sum(-1)/scale).mean(0);skp=(1-ep.sum(-1)/rd[:,None,None]).mean(0)
    dg=((ep[:,1]-ep[:,2]).sum(-1)/rd[:,None]).mean(0);cg=((ep[:,3]-ep[:,4]).sum(-1)/rd[:,None]).mean(0);cbase=err(sel['C kernel'][:,:,0]);cu=((cbase[:,None,:]-ep[:,4]).sum(-1)/rd[:,None]).mean(0)
    sy=((np.minimum(es[:,1,np.array(pairs)[:,0]].sum(-1),es[:,1,np.array(pairs)[:,1]].sum(-1))-ep[:,2].sum(-1))/rd[:,None]).mean(0)
    # sy uses post-hoc better single by seed; only descriptive, not a selected-pair claim.
    return {'windows':{'edges':edges,'bounds':[[int(edges[i]),int(edges[i+1])] for i in range(nr)],'bin_counts':[len(m) for m in masks],'mean_train_supported_bins':np.mean(coverage,0)},'pairs':np.asarray(pairs),'maps':{'single_R2':r2s,'pair_R2':r2p,'pair_skill':skp,'nonlinear_additive_gain':((ep[:,0]-ep[:,1]).sum(-1)/rd[:,None]).mean(0),'interaction_gain':dg,'conditional_interaction_gain':cg,'conditional_total_gain':cu,'pair_vs_better_single_descriptive':sy},'baseline':bas,'selected':selected,'catboost_fixed':cats,'paired_gains':gains,'permutation_search':null,'random_pair_control':random,'fold_selection':records,'checks':{'group_isolation':True,'all_oof_filled_once':True,'inner_preprocessing_refit':True,'window_partition_exact':True,'number_pairs':npair,'permutations':a.permutations,'pair_alpha_tuned_inside_outer_train':True,'no_physical_labels':True}}

def plot(r,a,path):
    w=r['windows'];edges=np.asarray(w['edges']);mid=(edges[:-1]+edges[1:])/2;pairs=np.asarray(r['pairs']);m=r['maps'];n=len(mid);fig,axs=plt.subplots(3,4,figsize=(22,14),layout='constrained');ax=axs.ravel();fig.suptitle('4_latent_11b | Full-spectrum property interaction mapping',fontsize=18,fontweight='bold')
    def title(i,s):ax[i].set_title(chr(97+i)+'  '+s,loc='left',fontweight='bold',fontsize=11)
    def mat(v):
        z=np.full((n,n),np.nan);z[pairs[:,0],pairs[:,1]]=v;z[pairs[:,1],pairs[:,0]]=v;return z
    def heat(i,v,s,delta=False):
        z=mat(v);mx=max(.03,*[float(np.nanmax(abs(m[k]))) for k in ('interaction_gain','conditional_interaction_gain','conditional_total_gain')]) if delta else max(.3,float(np.nanmax(m['pair_R2'][:3])));mn=-mx if delta else min(-.2,float(np.nanmin(m['pair_R2'][:3])));im=ax[i].imshow(z,origin='lower',extent=[edges[0],edges[-1],edges[0],edges[-1]],aspect='auto',cmap='RdBu_r',vmin=mn,vmax=mx);ax[i].set_xlabel('cm$^{-1}$');ax[i].set_ylabel('cm$^{-1}$');ax[i].invert_xaxis();ax[i].invert_yaxis();fig.colorbar(im,ax=ax[i],shrink=.75);title(i,s)
    for i,k in enumerate(('Linear','RBF')):ax[0].plot(mid,m['single_R2'][i],label=k,color=COL[i]);
    ax[0].axhline(0,color='gray',lw=.7);ax[0].invert_xaxis();ax[0].legend(fontsize=8);ax[0].set_xlabel('Window center (cm$^{-1}$)');ax[0].set_ylabel('Grouped OOF $R^2$');title(0,'Single-window property utility')
    heat(1,m['pair_R2'][0],'Linear pair prediction');heat(2,m['pair_R2'][1],'Nonlinear additive pair');heat(3,m['pair_R2'][2],'Nonlinear interaction pair');heat(4,m['interaction_gain'],'Interaction minus additive | Δskill',True);heat(5,m['conditional_interaction_gain'],'With RDKit: interaction gain',True);heat(6,m['conditional_total_gain'],'With RDKit: total pair gain',True)
    f=r['fold_selection'];tags=('DirectGain','DirectBest','ConditionalGain','ConditionalBest');freq=np.array([[sum(int(x in z['selected'][k]) for z in f) for x in range(n)] for k in tags])/len(f)
    for k,v,c in zip(tags,freq,COL):ax[7].plot(mid,v,label=k,color=c)
    ax[7].invert_xaxis();ax[7].legend(fontsize=7);ax[7].set_xlabel('Window center (cm$^{-1}$)');ax[7].set_ylabel('Fraction of outer selections');title(7,'Training-selected window frequency')
    chosen={'C Ridge':r['baseline']['C / Ridge'],'C KRR':r['baseline']['C / KRR'],'S Ridge':r['baseline']['S / Ridge'],'PCA24 KRR':r['baseline']['F / KRR'],'Raw FTIR KRR':r['baseline']['RawFTIR / KRR'],'C+Raw KRR':r['baseline']['C+RawFTIR / KRR'],'Single selected':r['selected']['Selected single'],'Pair additive':r['selected']['DirectBest / Additive'],'Pair interaction':r['selected']['DirectBest / Interaction'],'C+selected additive':r['selected']['ConditionalBest / C+Additive'],'C+selected interaction':r['selected']['ConditionalBest / C+Interaction']}
    ax[8].barh(list(chosen),[v['R2'] for v in chosen.values()],color=[COL[0]]*6+[COL[1]]*5);ax[8].invert_yaxis();ax[8].tick_params(axis='y',labelsize=7);ax[8].axvline(0,color='gray',lw=.6);ax[8].set_xlabel('Grouped OOF $R^2$');title(8,'Nested selection vs full baselines')
    keys=[k for k in r['paired_gains'] if 'interaction vs additive' in k or ('ConditionalBest' in k and 'vs C ' in k) or 'vs random' in k];v=[r['paired_gains'][k] for k in keys];yy=np.arange(len(keys));ax[9].axvline(0,color='gray',lw=.8)
    for j,z in enumerate(v):ax[9].plot([z['lo95'],z['hi95']],[j,j],color=COL[1],lw=1.5);ax[9].scatter(z['mean'],j,color=COL[1],s=15)
    ax[9].set_yticks(yy,[k.replace('interaction vs additive','int−add').replace(' vs random interaction','−random') for k in keys],fontsize=7);ax[9].invert_yaxis();ax[9].set_xlabel('Paired Δskill | 95% CI');title(9,'Selected-pipeline gains')
    for j,k in enumerate(tags):
        v=r['permutation_search'][k];z=np.asarray(v['permuted']);ax[10].scatter(z,np.full(len(z),j),color='gray',alpha=.65,s=12);ax[10].scatter(v['observed'],j,color=COL[1],s=28,marker='D')
    ax[10].axvline(0,color='gray',lw=.7);ax[10].set_yticks(range(4),tags,fontsize=8);ax[10].invert_yaxis();ax[10].set_xlabel('Selected interaction − additive Δskill');title(10,'Full-search label permutation control')
    ax[11].axis('off');title(11,'Protocol / limits');cat=r['catboost_fixed'];lines=[f'Groups {r["checks"]["groups"]} | 10f: {r["reference_10f"]["status"]}',f'Outer {len(a.seeds)} × {a.folds}; inner {a.audit_inner_folds}',f'{n} windows; {len(pairs)} pairs; raw group spectra',f'RBF γ={a.window_gamma:g}; product weight={a.interaction_weight:g}',f'α grid {ALPHAS.tolist()}; train-only scaling',f'Null full searches {a.permutations}; random pairs {a.random_pairs}','Fixed-pair maps exploratory, not selected performance','Selected paths use only outer-train inner CV','Fine spectra retained; no physical labels','Kernel interaction ≠ causal vibrational interaction','Fixed-OOF bootstrap; no multiple-test correction']
    if cat:lines+=['Fixed CatBoost R² (no tuning):']+[f'{k}: {v["R2"]:.3f}' for k,v in cat.items()]
    ax[11].text(.02,.95,'\n'.join(lines),va='top',fontsize=9,transform=ax[11].transAxes)
    fig.savefig(path,dpi=a.dpi,bbox_inches='tight');plt.close(fig)

def main():
    here=Path(__file__).resolve().parent;p=argparse.ArgumentParser(add_help=False);p.add_argument('--upstream-dir');p.add_argument('--reference-10f');p.add_argument('--allow-unmatched-reference',action='store_true');p.add_argument('--audit-inner-folds',type=int,default=3);p.add_argument('--window-width',type=int,default=100);p.add_argument('--window-gamma',type=float,default=1.);p.add_argument('--interaction-weight',type=float,default=1.);p.add_argument('--permutations',type=int,default=19);p.add_argument('--random-pairs',type=int,default=5);p.add_argument('--search-seed',type=int,default=191119);p.add_argument('--cat-iterations',type=int,default=180);p.add_argument('--skip-catboost',action='store_true');p.add_argument('--spectral-view',choices=['raw','normalized'],default='raw');p.add_argument('--grid-step',type=float,default=5.);extra,rest=p.parse_known_args()
    if '--self-test' in rest:
        pa=argparse.ArgumentParser(parents=[p]);pa.add_argument('--self-test',action='store_true');pa.add_argument('--root');pa.add_argument('--output-dir');pa.add_argument('--seeds',nargs='+',type=int,default=[40]);pa.add_argument('--folds',type=int,default=3);pa.add_argument('--threads',type=int,default=2);pa.add_argument('--bootstrap',type=int,default=100);pa.add_argument('--dpi',type=int,default=110);pa.add_argument('--poly-dim',type=int,default=32);pa.add_argument('--ftir-dim',type=int,default=24);pa.add_argument('--target',default='CO2');pa.add_argument('--device',default='cpu');a=pa.parse_args()
    else:
        ud=Path(extra.upstream_dir).resolve() if extra.upstream_dir else here;u=load(ud/'4_latent_7a_task_specific_latent_sensitivity.py','up7a11b');sys.argv=[sys.argv[0],*rest];a=u.parse();vars(a).update(vars(extra))
    root=Path(a.root).resolve() if a.root else here;ud=Path(a.upstream_dir).resolve() if a.upstream_dir else root
    if a.grid_step!=5 or a.target!='CO2' or min(a.window_gamma,a.interaction_weight,a.random_pairs,a.cat_iterations,a.bootstrap)<=0 or a.permutations<0 or a.audit_inner_folds<2:raise ValueError('Invalid config')
    up=load(ud/'4_latent_9a_shared_private_descriptor_extraction.py','up9a11b');A=load(ud/'4_latent_10a_full_private_property_utility_audit.py','up10a11b');B=load(ud/'4_latent_10b_property_relevant_private_direction_extraction.py','up10b11b');out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_11b_self_test_outputs' if a.self_test else '4_latent_11b_outputs');out.mkdir(parents=True,exist_ok=True);hashes={};grid=np.arange(600.,3601.,5.);ref={'status':'synthetic' if a.self_test else 'missing'}
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            rng=np.random.default_rng(791);n=111;groups=np.arange(n);ids=groups.copy();S=rng.normal(size=(n,48));C=rng.normal(size=(n,35));aa=rng.normal(size=n);bb=rng.normal(size=n);F=.12*rng.normal(size=(n,len(grid)))+.15*C[:,[0]]@np.sin(grid[None,:]/90)+aa[:,None]*np.exp(-.5*((grid-1740)/13)**2)+bb[:,None]*np.exp(-.5*((grid-2940)/13)**2);y=aa*bb+.25*C[:,0]+.1*rng.normal(size=n);outer={s:list(KFold(a.folds,shuffle=True,random_state=s).split(groups)) for s in a.seeds};source={'synthetic':True};cov={'common_groups':n,'common_items':n,'common_item_ids':ids.tolist()};names=[f'C{i}' for i in range(35)]
        else:
            d8=load(ud/'4_latent_8d_spectral_provenance_heterogeneity_audit.py','up8d11b');b=load(ud/'4_latent_4b_paper_benchmark_reassessment.py','up4b11b');pr=load(ud/'4_latent_5a_chemical_latent_probing.py','up5a11b');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';ap=ap if ap.exists() or a.audit_json else root/ap.name;a.audit_json=str(ap);a.skip_historical=True
            d,_,source=b.read(a,root);X,_=pr.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a);common,cov=u.coverage(d,Y,a.gases);source['label_source']=lsrc;ids=d.ids[common];ig=d.groups[common];groups=np.unique(ig);rr=np.flatnonzero(np.isin(d.items,ids));rg=d.rg[rr];items=d.items[rr];raw=[d.raw[i] for i in rr];names=list(pr.NAMES)
            def agg(x):return np.stack([np.asarray(x)[ig==k].mean(0) for k in groups])
            C=agg(X[common]);S=agg(d.emb[common]);y=agg(d.y[common]);grid=np.unique(np.r_[grid,[v for q in d8.BANDS.values() for v in q]]);M,N,_=d8.raw_grid(raw,grid);F=d8.group_items(M if a.spectral_view=='raw' else N,items,rg,groups)
            outer={};idx={k:i for i,k in enumerate(groups)}
            for seed in a.seeds:
                H=hashlib.sha256();outer[seed]=[]
                for tr,te in b.splits(d.rg[rr],seed,a.folds):
                    H.update(np.asarray(rr[te],dtype='<i8').tobytes());gt=np.unique(rg[tr]);ge=np.unique(rg[te]);assert not set(gt)&set(ge);outer[seed].append((np.array([idx[k] for k in gt]),np.array([idx[k] for k in ge])))
                hashes[str(seed)]=H.hexdigest()
            rp=Path(a.reference_10f).resolve() if a.reference_10f else root/'4_latent_10f_outputs'/'4_latent_10f_carbonyl_spectral_fine_structure_audit.json';rp=rp if rp.is_file() or a.reference_10f else root/rp.name;ref['path']=str(rp)
            if rp.is_file():
                buf=rp.read_bytes();prev=json.loads(buf);checks={'partition_hashes':prev.get('partition_hashes')==hashes,'items':prev.get('coverage',{}).get('common_item_ids')==ids.tolist(),'groups':prev.get('group_ids')==groups.tolist(),'concept_names':prev.get('concept_names')==names,'label_hash':prev.get('source',{}).get('label_source',{}).get('sha256')==lsrc.get('sha256'),'grid':np.array_equal(prev.get('spectral_grid'),grid),'target_values':np.shape(prev.get('CO2_log10_reference'))==np.shape(np.asarray(y).reshape(-1)) and np.allclose(prev['CO2_log10_reference'],np.asarray(y).reshape(-1),atol=1e-12)};checks.update({k:bool(source.get(k)) and prev.get('source',{}).get(k)==source.get(k) for k in ('audit_sha256','checkpoint_sha256')});checks.update({k:prev.get('config',{}).get(k)==getattr(a,k) for k in ('spectral_view','grid_step','poly_dim','ftir_dim','seeds','folds','gases')});ref.update(status='matched' if all(checks.values()) else 'MISMATCH',checks=checks,sha256=hashlib.sha256(buf).hexdigest())
            if ref['status']!='matched' and not a.allow_unmatched_reference:raise ValueError(f'10f reference mismatch: {ref}. --allow-unmatched-reference for exploratory runs only.')
            if len(groups)<max(a.min_common_groups,3*a.folds):raise ValueError('Insufficient groups')
        y=np.asarray(y,float).reshape(-1);assert np.isfinite(y).all() and np.var(y)>EPS and len(y)==len(groups)==len(S)==len(C)==len(F)
        print(f'[11b] groups={len(y)}; windows={3000//a.window_width}; permutations={a.permutations}',flush=True)
        r=run(up,A,B,S,F,C,y,groups,outer,grid,a);r['checks']['groups']=len(y)
        if a.self_test:
            # Independently verify product-kernel PSD and regression equivalence.
            from sklearn.kernel_ridge import KernelRidge
            t,e=next(iter(outer.values()))[0];_,ms=windows(grid,a.window_width);_,_,_,ln,rb,kc=features(up,A,B,S,F,C,t,e,ms,a);kk,ll=pair_kernels(ln,rb,kc,0,1,a.interaction_weight)[2];assert np.linalg.eigvalsh(kk).min()>-1e-8;pred=predict((kk,ll),y[t,None])[:,0,0];ex=KernelRidge(alpha=ALPHAS[0],kernel='precomputed').fit(kk,y[t]-y[t].mean()).predict(ll)+y[t].mean();np.testing.assert_allclose(pred,ex,atol=1e-8);r['checks']['synthetic_kernel_equivalence']=True
        r.update(stage=STAGE,revision='v1.0',config=vars(a),source=source,coverage=cov,partition_hashes=hashes,reference_10f=ref,group_ids=groups,CO2_log10_reference=y,spectral_grid=grid,protocol={'windows':'Fixed disjoint 100 cm^-1 windows by default; last includes 3600 endpoint. Retain group-mean profiles, train-supported bins and training median imputation; each window centered and scaled by total train RMS energy. No individual peak assignments.','kernels':'Centered train-trace normalized linear/RBF kernels; pair linear and additive = mean of two window kernels; interaction = additive + weight × centered normalized elementwise product of centered window RBF kernels. Same main effects, fixed gamma and weight, same alpha search. C+ versions add same centered RDKit RBF kernel; no C-window product.','selection':'Every outer train is split again; each candidate and kernel gets independent alpha by pooled inner SSE. DirectGain/ConditionalGain choose greatest inner additive-to-interaction SSE reduction; DirectBest/ConditionalBest choose lowest inner interaction SSE; Selected single chooses lowest inner RBF SSE. Only selected pipelines estimate adaptive-search generalization. Fixed-pair maps are exploratory, no post-hoc top pair significance claim.','controls':'Global group-label permutations repeat entire pair/alpha search with permuted outcomes held out; empirical p is coarse and requires exchangeability. Global label permutations test a global signal-null, not a conditional null of no interaction given RDKit or the main effects. Random pairs selected independent of labels per outer fold, same two windows and nested tuning, loss averaged; not variance-matched. Fixed CatBoost readout uses inner-selected best pairs, identical untuned settings for full baselines; not evidence for isolated nonlinear interaction.','metrics':'R2 and MAE per seed averaged; paired skill = SSE reduction / outer train-mean prediction SSE. Fixed OOF group bootstrap resamples the same groups across seeds; unadjusted exploratory intervals, not refit or external validation.','limitations':'A product kernel can change regularization and capacity; positive results show predictive nonadditivity relative to these models, not physical interactions or unique information. Trace normalization may amplify weak/noisy bands. Nominal polymer identity pairing, not same-specimen spectroscopy and permeability. Prior research used same cohort; no independent validation. No Tg or other physical labels used.'})
        payload=json.dumps(up.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8');
        if len(payload)>=10_000_000:raise RuntimeError(f'JSON exceeds 10 MB: {len(payload)} bytes; reduce permutation detail or seeds')
        js=out/(STAGE+'.json');tmp=js.with_suffix('.json.tmp');tmp.write_bytes(payload);tmp.replace(js);plot(r,a,out/(STAGE+'.png'));print(f'[done] {js} ({len(payload)/1e6:.3f} MB)',flush=True)
if __name__=='__main__':main()
