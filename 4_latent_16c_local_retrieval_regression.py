#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""16c | Local retrieval regression, same cohort and outer folds as 16a.
Keep next to 4_latent_16a_pairwise_difference_regression.py. No TabPFN.
All neighbor searches use only the current training fold and no query labels.
Default: Local Ridge, Local GP, kNN; optional --local-catboost (expensive).
Inner CV selects K and models. Exactly one 600 dpi PNG and one JSON, <10 MB total.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

NAME='4_latent_16c_local_retrieval_regression'
BASE='Historical FTIR ensemble'
GLOBAL='Nested/global'; LOCAL='Nested/local'; ADAPT='Nested/adaptive'; BLEND='Nested/blend'
MODELS=('Ridge','GP','CatBoost')
COL={'Ridge':'#4779a9','GP':'#8b79a9','CatBoost':'#c57d57','kNN':'#9a9fa5','local':'#308e85','global':'#4779a9','blend':'#6498a4','historical':'#9a9fa5'}

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2','H2','He','N2','O2','CH4'],default='CO2')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--iterations',type=int,default=400);p.add_argument('--depth',type=int,default=6);p.add_argument('--learning-rate',type=float,default=.05);p.add_argument('--l2',type=float,default=5.)
    p.add_argument('--pair-iterations',type=int,default=200,help='Matched direct CatBoost and optional local CatBoost iterations');p.add_argument('--pair-depth',type=int,default=4)
    p.add_argument('--ridge-alpha',type=float,default=10.);p.add_argument('--low-threshold',type=float,default=-2.)
    p.add_argument('--neighbors',nargs='+',type=int,default=[5,10,20,40,60]);p.add_argument('--local-catboost',action='store_true',help='Include per-query CatBoost in nested search; much slower')
    p.add_argument('--cat-neighbors',nargs='+',type=int,default=[20,40],help='Local CatBoost K grid, only with --local-catboost')
    p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw')
    for k in ['input-dir','reference-script','reference-14e','reference-14f','reference-16a','manifest','out-dir','checkpoint']:
        p.add_argument('--'+k)
    p.add_argument('--encoder-mode',choices=['off','auto','require'],default='require');g=p.add_mutually_exclusive_group();g.add_argument('--embedding-npz');g.add_argument('--polymer-embeddings')
    p.add_argument('--embedding-prefix',default='emb_');p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--allow-no-manifest',action='store_true');p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or min(a.outer_folds,a.inner_folds)<2 or min(a.threads,a.ftir_dim,a.polymer_dim,a.bootstrap,a.iterations,a.pair_iterations,a.pair_depth)<1 or a.ridge_alpha<=0:p.error('Invalid configuration')
    if min(a.neighbors+a.cat_neighbors)<2 or len(set(a.neighbors))!=len(a.neighbors) or len(set(a.cat_neighbors))!=len(a.cat_neighbors):p.error('K must be unique integers >=2')
    a.neighbors=sorted(a.neighbors);a.cat_neighbors=sorted(a.cat_neighbors)
    if a.self_test:a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.ftir_dim=8;a.polymer_dim=6;a.iterations=15;a.pair_iterations=8;a.bootstrap=100;a.neighbors=[5,10];a.cat_neighbors=[5]
    return a

def load_ref(a,root):
    p=Path(a.reference_16a).resolve() if a.reference_16a else root/'4_latent_16a_pairwise_difference_regression.py'
    if not p.is_file():raise FileNotFoundError(f'Keep original 16a script next to 16c: {p}')
    s=importlib.util.spec_from_file_location('stage16c_ref16a',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m,p

def split_check(tr,te,subset):
    if np.intersect1d(tr,te).size or not np.array_equal(np.sort(np.r_[tr,te]),np.sort(subset)):raise AssertionError('Group split invalid')

def local_grid(a):
    g={m:a.neighbors for m in ('Ridge','GP','kNN')}
    if a.local_catboost:g['CatBoost']=a.cat_neighbors
    return g

def global_preds(ref,A,B,y,a,seed):
    return {'Ridge':Ridge(alpha=a.ridge_alpha).fit(A,y).predict(B),'GP':ref.gp(A,B,y),'CatBoost':ref.cat(a,seed).fit(A,y).predict(B)}

def local_name(m,k):return f'Local-{m}@{k}'

def local_preds(A,B,y,a,seed,grid):
    """Retrieve in standardized fold features; fit on unique training polymers.
    Cache models for identical neighbor sets. No validation labels accepted.
    All K values must be feasible (no silent clipping or global fallback).
    """
    n=len(A); D=cdist(B,A,'sqeuclidean'); order=np.argsort(D,axis=1,kind='stable')
    pred={}; meta={}
    for m,ks in grid.items():
        for k in ks:
            if k>n:raise ValueError(f'K={k} > training size {n}; reduce --neighbors/--cat-neighbors')
            if m=='kNN':out=y[order[:,:k]].mean(1)
            else:
                out=np.empty(len(B));cache={}
                for i,ix in enumerate(order[:,:k]):
                    key=tuple(sorted(ix.tolist()))
                    if key not in cache:
                        q=np.array(key);X=A[q];t=y[q]
                        if m=='Ridge':model=Ridge(alpha=a.ridge_alpha).fit(X,t)
                        elif m=='GP':
                            kernel=ConstantKernel(1.,constant_value_bounds='fixed')*Matern(length_scale=np.sqrt(A.shape[1]),length_scale_bounds='fixed',nu=1.5)+WhiteKernel(.3,noise_level_bounds='fixed')
                            model=GaussianProcessRegressor(kernel=kernel,optimizer=None,normalize_y=True,alpha=1e-6).fit(X,t)
                        elif m=='CatBoost':
                            # Same hyperparameters as matched global CatBoost, single thread for tiny fits.
                            if np.std(t)<1e-12 or not np.any(np.ptp(X,axis=0)>1e-12):model=float(t.mean())
                            else:model=CatBoostRegressor(iterations=a.pair_iterations,depth=a.pair_depth,learning_rate=a.learning_rate,l2_leaf_reg=a.l2,thread_count=1,random_seed=int(seed),verbose=False,allow_writing_files=False).fit(X,t)
                        else:raise ValueError(m)
                        cache[key]=model
                    model=cache[key];out[i]=model if isinstance(model,float) else float(model.predict(B[i:i+1])[0])
            key=local_name(m,k);pred[key]=out
            meta[key]={'mean_kth_RMS_distance':float(np.sqrt(np.take_along_axis(D,order[:,k-1:k],axis=1)/A.shape[1]).mean())}
    return pred,meta,order,D

def evaluate_block(ref,A,B,y,a,seed,grid):
    G=global_preds(ref,A,B,y,a,seed);L,info,order,D=local_preds(A,B,y,a,seed,grid)
    Q={f'Global-{m}':p for m,p in G.items()};Q.update(L)
    for m,ks in grid.items():
        if m in G:
            for k in ks:Q[f'Blend-{m}@{k}']=.5*(G[m]+L[local_name(m,k)])
    if not all(np.isfinite(p).all() and p.shape==(len(B),) for p in Q.values()):raise RuntimeError('Nonfinite or invalid predictions')
    return Q,info,order,D

def run(ref,d,a):
    ids,y=d['ids'],d['y'];views=['FTIR','RDKit','Fusion']+(['Polymer','All'] if d['S'] is not None else [])
    grid=local_grid(a);gkeys=[f'Global-{m}' for m in MODELS];lkeys=[local_name(m,k) for m,ks in grid.items() for k in ks];bkeys=[f'Blend-{m}@{k}' for m,ks in grid.items() if m in MODELS for k in ks];arms=gkeys+lkeys+bkeys
    # Fixed-K candidates are exploratory; tuned arms are genuine inner-selected estimators.
    tuned=[f'Tuned-{m}' for m in grid]+['Tuned-local','Tuned-global','Tuned-blend','Tuned-adaptive']
    keys=['Historical CatBoost',BASE]+[f'{v}/{m}' for v in views for m in arms+tuned]+[GLOBAL,LOCAL,BLEND,ADAPT,'Historical+Local']
    P={k:np.full((len(a.seeds),len(y)),np.nan) for k in keys};records=[]
    mf={(int(r['seed']),int(r['fold'])):r['test_items'] for r in d['manifest']['outer_folds']} if d['manifest'] else None
    allidx=np.arange(len(y))
    for si,seed in enumerate(a.seeds):
        coverage=np.zeros(len(y),int)
        for fold,(tr,te) in enumerate(ref.folds(d,seed,a.outer_folds)):
            split_check(tr,te,allidx);coverage[te]+=1
            if mf is not None and sorted(map(str,mf.get((seed,fold),[])))!=sorted(ids[te].tolist()):raise ValueError(f'14f fold mismatch {seed}/{fold}')
            fs=seed+1001*fold;inner_seed=seed*101+17*fold+71
            print(f'[16c] seed {seed} | fold {fold+1}/{a.outer_folds} | train {len(tr)} test {len(te)}',flush=True)
            loss={v:{m:0. for m in arms} for v in views};icov=np.zeros(len(y),int)
            for j,(it,iv) in enumerate(ref.folds(d,inner_seed,a.inner_folds,tr)):
                split_check(it,iv,tr);icov[iv]+=1;blocks,_=ref.features(d,it,iv,a,inner_seed+j*1093)
                # Default 60 can exceed a small inner-training fold: use min(K,n_train)
                # consistently in inner and outer, report the actual K for each fold.
                active={m:sorted(set(min(k,len(it)) for k in ks)) for m,ks in grid.items()}
                for v,(A,B) in blocks.items():
                    q,_,_,_=evaluate_block(ref,A,B,y[it],a,fs+j+1,active)
                    for key in arms:
                        actual=key
                        if '@' in key:
                            left,k=key.rsplit('@',1);actual=f'{left}@{min(int(k),len(it))}'
                        loss[v][key]+=float(np.sum((y[iv]-q[actual])**2))
                print(f'  inner {j+1}/{a.inner_folds} complete',flush=True)
            if not np.all(icov[tr]==1) or np.any(icov[te]):raise AssertionError('Invalid inner OOF coverage')
            best_by_view={v:{'Tuned-global':min(gkeys,key=loss[v].get),'Tuned-local':min(lkeys,key=loss[v].get),'Tuned-blend':min(bkeys,key=loss[v].get),'Tuned-adaptive':min(arms,key=loss[v].get),**{f'Tuned-{m}':min([local_name(m,k) for k in ks],key=loss[v].get) for m,ks in grid.items()}} for v in views}
            select=lambda choices:min(((v,m) for v in views for m in choices),key=lambda z:loss[z[0]][z[1]])
            chosen={GLOBAL:select(gkeys),LOCAL:select(lkeys),BLEND:select(bkeys),ADAPT:select(arms)}
            blocks,rs=ref.features(d,tr,te,a,fs);rt,rv,zt,zv=rs;yr=y[d['inv'][rt]]
            if d['e'] is not None:hist=d['e'].predict_cat(a,zt.astype(np.float32),zv.astype(np.float32),yr,fs)
            else:hist=CatBoostRegressor(iterations=a.iterations,depth=a.depth,learning_rate=a.learning_rate,l2_leaf_reg=a.l2,thread_count=a.threads,random_seed=fs,verbose=False,allow_writing_files=False).fit(zt,yr).predict(zv)
            P['Historical CatBoost'][si,te]=ref.ordered_pool(hist,d['inv'][rv],te)
            retrieval={};outer_grid={m:sorted(set(min(k,len(tr)) for k in ks)) for m,ks in grid.items()}
            for v,(A,B) in blocks.items():
                q,info,order,D=evaluate_block(ref,A,B,y[tr],a,fs,outer_grid)
                for key in arms:
                    actual=key
                    if '@' in key:
                        left,k=key.rsplit('@',1);actual=f'{left}@{min(int(k),len(tr))}'
                    P[f'{v}/{key}'][si,te]=q[actual]
                for key,arm in best_by_view[v].items():P[f'{v}/{key}'][si,te]=P[f'{v}/{arm}'][si,te]
                arm=best_by_view[v]['Tuned-local'];k=min(int(arm.rsplit('@',1)[1]),len(tr));ix=order[:,:k]
                retrieval[v]={'selected_local':arm,'effective_K':k,'neighbors':ids[tr[ix]].tolist(),'nearest_RMS_distance':np.sqrt(D[np.arange(len(B)),order[:,0]]/A.shape[1]).tolist(),'kth_RMS_distance':np.sqrt(D[np.arange(len(B)),ix[:,-1]]/A.shape[1]).tolist(),'distance_summary':info}
            P[BASE][si,te]=.5*(P['Historical CatBoost'][si,te]+P['FTIR/Global-Ridge'][si,te])
            for key,(v,m) in chosen.items():P[key][si,te]=P[f'{v}/{m}'][si,te]
            P['Historical+Local'][si,te]=.5*(P[BASE][si,te]+P[LOCAL][si,te])
            records.append({'seed':seed,'fold':fold,'train_items':ids[tr].tolist(),'test_items':ids[te].tolist(),'inner_SSE':loss,'selected_by_view':best_by_view,'selected_nested':chosen,'retrieval':retrieval,'inner_effective_K_policy':'min(n_train,K)','metrics':{k:ref.metrics(y[te],P[k][si,te]) for k in keys}})
        if not np.all(coverage==1) or any(not np.isfinite(p[si]).all() for p in P.values()):raise AssertionError('Incomplete OOF')
        print(f'[16c] seed {seed}: '+' | '.join(f'{k} {ref.metrics(y,P[k][si])["R2"]:.4f}' for k in (BASE,GLOBAL,LOCAL,BLEND,ADAPT,'Historical+Local')),flush=True)
    return views,P,records

def summarize(ref,y,P,a):
    rng=np.random.default_rng(1603);ix=rng.integers(len(y),size=(a.bootstrap,len(y)));var=np.var(y[ix],axis=1);ok=var>1e-12;low=y<a.low_threshold
    if not ok.any() or np.var(y)<=1e-12:raise ValueError('Target variance too small')
    def compare(p,b):
        delta=np.mean((b-y)**2-(p-y)**2,axis=0);q=delta[ix].mean(1)[ok]/var[ok]
        return {'delta_R2':float(delta.mean()/np.var(y)),'CI95':np.quantile(q,[.025,.975]).tolist(),'positive_seeds':int(np.sum(np.mean((b-y)**2-(p-y)**2,axis=1)>0))}
    out={}
    for k,p in P.items():
        per=[ref.metrics(y,r) for r in p];match=None
        if k in (LOCAL,BLEND,ADAPT):match=GLOBAL
        elif '/' in k and not k.startswith('Nested/'):
            v,m=k.split('/',1)
            if m.startswith(('Local-','Blend-')):
                model=m.split('-',1)[1].split('@')[0]
                if model in MODELS:match=f'{v}/Global-{model}'
            elif m.startswith('Tuned-'):
                model=m.split('-',1)[1]
                if model in MODELS:match=f'{v}/Global-{model}'
                elif model in ('local','blend','adaptive'):match=f'{v}/Tuned-global'
        out[k]={'mean_R2':float(np.mean([r['R2'] for r in per])),'mean_RMSE':float(np.mean([r['RMSE'] for r in per])),'mean_MAE':float(np.mean([r['MAE'] for r in per])),'per_seed':per,'vs_historical':compare(p,P[BASE]),'matched_global':{'reference':match,**compare(p,P[match])} if match else None,'mean_prediction_ensemble':ref.metrics(y,p.mean(0)),'mean_MSE_low':float(np.mean((p[:,low]-y[low])**2)) if low.any() else None,'mean_MSE_other':float(np.mean((p[:,~low]-y[~low])**2)) if (~low).any() else None}
    return out

def plot(report,d,P,path):
    y=d['y'];s=report['summary'];views=report['views'];rec=report['outer_folds'];x=np.arange(len(views));grid=report['local_grid'];params=report['parameters']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9,'axes.titleweight':'semibold','legend.frameon':False,'savefig.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(13.5,13),layout='constrained');ax=axs.ravel()
    w=.23
    for j,m in enumerate(('Tuned-global','Tuned-local','Tuned-blend')):ax[0].bar(x+(j-1)*w,[s[f'{v}/{m}']['mean_R2'] for v in views],w,color=[COL['global'],COL['local'],COL['blend']][j],label=m[6:])
    ax[0].axhline(s[BASE]['mean_R2'],color='.35',ls='--',lw=1,label='Historical');ax[0].set(xticks=x,xticklabels=views,ylabel='Mean seed OOF R²',title='a | Same-view local vs global');ax[0].legend(fontsize=7,ncol=2)
    for v,c in zip(views,['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']):
        ks=grid['GP'];ax[1].plot(ks,[s[f'{v}/Local-GP@{k}']['mean_R2'] for k in ks],marker='o',ms=3,lw=1.4,c=c,label=v)
    ax[1].axhline(s[BASE]['mean_R2'],c='.35',ls='--',lw=1);ax[1].set(xlabel='Requested K',ylabel='Mean seed OOF R²',title='b | Local GP sensitivity to K');ax[1].legend(fontsize=7,ncol=2)
    names=[BASE,GLOBAL,LOCAL,BLEND,ADAPT,'Historical+Local'];labels=['Hist.','Global','Local','Blend','Adaptive','Hist.+Local'];colors=[COL['historical'],COL['global'],COL['local'],COL['blend'],COL['GP'],COL['CatBoost']]
    ax[2].bar(range(len(names)),[s[k]['mean_R2'] for k in names],color=colors,width=.65)
    for j,k in enumerate(names):ax[2].scatter(j+np.linspace(-.1,.1,len(s[k]['per_seed'])),[r['R2'] for r in s[k]['per_seed']],c='k',s=12,zorder=3,alpha=.65)
    ax[2].set(xticks=range(len(names)),xticklabels=labels,ylabel='Mean seed OOF R²',title='c | Nested selection');ax[2].tick_params(axis='x',rotation=25)
    ci_names=[f'{v}/Tuned-local' for v in views]+[LOCAL,ADAPT]
    for j,k in enumerate(ci_names):
        q=s[k]['vs_historical'];lo,hi=q['CI95'];ax[3].plot([lo,hi],[j,j],c=COL['local'],lw=2);ax[3].scatter(q['delta_R2'],j,c=COL['local'],s=24,zorder=3)
    ax[3].axvline(0,c='.4',ls='--',lw=1);ax[3].set(yticks=range(len(ci_names)),yticklabels=views+['Nested local','Adaptive'],xlabel='ΔR² vs historical',title='d | Polymer bootstrap 95% CI');ax[3].invert_yaxis()
    for k,c,l in [(BASE,COL['historical'],'Historical'),(LOCAL,COL['local'],'Nested local')]:ax[4].scatter(y,P[k].mean(0),s=18,alpha=.65,c=c,label=l)
    lo=min(y.min(),P[LOCAL].min(),P[BASE].min());hi=max(y.max(),P[LOCAL].max(),P[BASE].max());ax[4].plot([lo,hi],[lo,hi],c='.4',ls='--',lw=1);ax[4].set(xlabel='Measured log10 P',ylabel='Mean OOF prediction',title='e | Unseen-polymer predictions');ax[4].legend(fontsize=8)
    picks=[r['selected_nested'][LOCAL] for r in rec];ks=sorted(set(int(m.rsplit('@',1)[1]) for _,m in picks));c=Counter((m.split('@')[0].replace('Local-',''),int(m.rsplit('@',1)[1])) for _,m in picks);bottom=np.zeros(len(ks));
    for m in grid:
        vals=np.array([c[m,k]/len(rec) for k in ks]);ax[5].bar(range(len(ks)),vals,bottom=bottom,color=COL[m],label=m);bottom+=vals
    ax[5].set(xticks=range(len(ks)),xticklabels=ks,ylim=(0,1),xlabel='Requested K',ylabel='Fraction of outer folds',title='f | Nested local choices');ax[5].legend(fontsize=7)
    delta=np.mean((P[BASE]-y)**2-(P[LOCAL]-y)**2,axis=0);o=np.argsort(delta);ax[6].bar(range(len(y)),delta[o],color=np.where(delta[o]>=0,COL['local'],COL['CatBoost']),width=1);ax[6].axhline(0,c='.4',lw=.8);ax[6].set(xlabel='Polymers sorted by gain',ylabel='Δ squared error',title='g | Per-polymer error gain')
    low=y<params['low_threshold'];xx=np.arange(2)
    for j,(k,c,l) in enumerate(zip(names[:3],colors[:3],labels[:3])):ax[7].bar(xx+(j-1)*.23,[np.mean((P[k][:,mask]-y[mask])**2) if mask.any() else np.nan for mask in (low,~low)],.23,color=c,label=l)
    ax[7].set(xticks=xx,xticklabels=['Low P','Other'],ylabel='Mean OOF MSE',title='h | Low-permeability robustness');ax[7].legend(fontsize=7)
    mm=[m for m in grid if m in MODELS];ww=.72/len(mm)
    for j,m in enumerate(mm):ax[8].bar(x+(j-(len(mm)-1)/2)*ww,[s[f'{v}/Tuned-{m}']['matched_global']['delta_R2'] for v in views],ww,color=COL[m],label=m)
    ax[8].axhline(0,c='.4',lw=.8);ax[8].set(xticks=x,xticklabels=views,ylabel='ΔR² vs same global model',title='i | Matched-model gains');ax[8].legend(fontsize=7)
    for aa in ax:aa.set_box_aspect(1);aa.grid(axis='y',alpha=.13);aa.set_axisbelow(True);aa.tick_params(labelsize=8)
    flag=' · SYNTHETIC' if report['source']['synthetic'] else ''
    fig.suptitle(f'4_latent_16c | Local retrieval regression — {report["target"]}\n{len(y)} polymers · {len(d["X"])} spectra · repeated nested grouped validation'+flag,fontsize=15,fontweight='bold');fig.savefig(path,dpi=600,bbox_inches='tight');plt.close(fig)

def main():
    a=parse();root=Path(__file__).resolve().parent;start=time.time();ref,refpath=load_ref(a,root)
    with threadpool_limits(limits=a.threads):
        d=ref.load(a,root);print(f'[16c] {len(d["y"])} polymers / {len(d["X"])} spectra | local grid {local_grid(a)}',flush=True)
        views,P,records=run(ref,d,a);summary=summarize(ref,d['y'],P,a)
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_16a':{'path':str(refpath),'sha256':ref.hashfile(refpath)},'cohort':{'n_polymers':len(d['y']),'n_spectra':len(d['X']),'Item':d['ids'],'actual_log10':d['y'],'spectra_per_polymer':np.bincount(d['inv'])},'views':views,'local_grid':local_grid(a),'summary':summary,'outer_folds':records,'OOF_predictions':P,'elapsed_seconds':time.time()-start,'caveats':['Retrieval uses Euclidean distance in fold-standardized input space, same feature recipe as 16a. Concatenated views are not dimension-balanced.','One training row per polymer; no query labels in retrieval or local fit. PCA/imputation and scaling fitted on training fold, not separately per local subset.','K is selected by inner absolute-property SSE. Effective K=min(requested K, training size) in each split; fixed K curves are exploratory.','Local Ridge/GP use same fixed hyperparameters as global counterparts; optional CatBoost uses same hyperparameters but single thread, with mean fallback for constant local targets/features.','Nested adaptive chooses global, local or fixed 50/50 blend on inner data only; no outer label gating. Historical+Local is a fixed 50/50 blend.','Paired polymer bootstrap on mean seed squared errors; repeated seeds are dependent. No external validation or claim of recovered missing features.','Historical FTIR ensemble recalculated; compare with 16a historical 0.40347339 for CO2.','Frozen Polymer embeddings only; no Stage 15 target-optimized coordinates.']}
    out=Path(a.out_dir).resolve() if a.out_dir else root/('16c_synthetic_outputs' if a.self_test else '4_latent_16c_outputs');out.mkdir(parents=True,exist_ok=True)
    data=json.dumps(ref.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8');png=out/f'{NAME}.png';js=out/f'{NAME}.json'
    plot(report,d,P,png)
    if len(data)+png.stat().st_size>=10_000_000:png.unlink();raise RuntimeError('PNG+JSON exceeds 10 MB')
    js.write_bytes(data);print(f'[16c] outputs: {out} | total {(len(data)+png.stat().st_size)/1e6:.3f} MB',flush=True)
    for k in (BASE,GLOBAL,LOCAL,BLEND,ADAPT,'Historical+Local'):print(f'  {k}: mean R2={summary[k]["mean_R2"]:.6f}')
    if a.self_test:print('[16c] SELF-TEST PASSED (synthetic data only)')

if __name__=='__main__':main()
