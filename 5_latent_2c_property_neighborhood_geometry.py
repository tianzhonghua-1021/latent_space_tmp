#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2c: held-out neighborhood geometry."""
import argparse, json, hashlib, warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
NAME='5_latent_2c_property_neighborhood_geometry'; DPI=600
PALETTE=['#458A74','#018B38','#D9A421','#F5A216','#57AF37','#41B9C1','#008B8B','#4E5689','#6A8EC9','#652884','#8A7355','#CC5B45','#848484','#F42320','#B46DA9']
NAMES=['FTIR','RDKit','Polymer','Chain','FTIR center']; COLORS=dict(zip(NAMES,[PALETTE[i] for i in [5,4,9,3,11]])); INK=PALETTE[7]; GRAY=PALETTE[12]
EDGES=[0,650,900,1200,1500,1800,2200,2500,2800,3100,3600,4000,np.inf]; BANDS=['<650','650-900','900-1200','1200-1500','1500-1800','1800-2200','2200-2500','2500-2800','2800-3100','3100-3600','3600-4000','>=4000']; WAVE=r'Wavenumber (cm$^{-1}$)'

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.bool_):return bool(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x

def load(a):
    raw=a.input_json.read_bytes();j=json.loads(raw.decode('utf-8-sig'));c=j['cohort'];s=j['source'];ids=np.array(c['item_ids'],str);ix=np.array(c['common_indices'],int);y=np.array(c['actual_log10_barrer'],float)
    if j['experiment']!='5_latent_1a_data_space_audit' or j['target']!=a.target or s['mode']!='fresh_from_original_sources' or s['historical_result_files_read']!=[]:raise ValueError('Require fresh 1a JSON')
    if len(set(ids))!=len(ids) or len(set(ix))!=len(ix) or np.any((ix<0)|(ix>=len(ids))) or ids[ix].tolist()!=c['common_item_ids'] or len(y)!=len(ids) or not np.isfinite(y[ix]).all():raise ValueError('Invalid alignment')
    A={k:np.array(j['reconstructed_Item_blocks'][k],float) for k in NAMES[:4]};grid=np.array(j['FTIR_grid_cm1'],float)
    for k,v in A.items():
        if v.shape!=(len(ids),j['coverage'][k]['raw_dim']) or np.isinf(v).any():raise ValueError('Invalid '+k)
    if len(grid)!=A['FTIR'].shape[1] or not np.isfinite(grid).all() or np.any(np.diff(grid)<=0):raise ValueError('Invalid grid')
    names={'FTIR':[f'{w:.8g}' for w in grid],'RDKit':s['RDKit_names'],'Polymer':[f'emb_{i}' for i in range(A['Polymer'].shape[1])],'Chain':s['chain']['geometry_names']+s['chain']['topology_names']}
    if any(len(names[k])!=v.shape[1] for k,v in A.items()):raise ValueError('Feature name mismatch')
    canon={str(r['Item']):r['canonical_psmiles'] for r in s['chain']['Item_audit']};g=np.array([canon.get(k) or 'Item:'+k for k in ids[ix]],str)
    A={k:v[ix] for k,v in A.items()};A['FTIR center']=A['FTIR'];names['FTIR center']=names['FTIR']
    return ids[ix],y[ix],g,A,grid,names,float(j['parameters']['min_column_coverage']),{'input_json':str(a.input_json.resolve()),'sha256':hashlib.sha256(raw).hexdigest(),'historical_4_latent_outputs_read':[]}

def corr(x,y):
    x=np.asarray(x)-np.mean(x);y=np.asarray(y)-np.mean(y);d=np.linalg.norm(x)*np.linalg.norm(y);return float(x@y/d) if d>1e-12 else np.nan

def unit(v):
    n=np.linalg.norm(v);return v/n if n>1e-12 else np.zeros_like(v)

def fit(A,y,standard,coverage,reg):
    ix=np.flatnonzero(np.isfinite(A).mean(0)>=coverage)
    if not len(ix):raise ValueError('No eligible features')
    B=A[:,ix];med=np.nanmedian(B,0);B=np.where(np.isfinite(B),B,med);mu=B.mean(0);sd=B.std(0);keep=sd>1e-12*np.maximum(np.abs(B).max(0),1.)
    ix=ix[keep];med=med[keep];mu=mu[keep];sd=sd[keep];B=B[:,keep]
    if not len(ix):raise ValueError('No varying features')
    scale=sd if standard else np.ones(len(sd));Z=(B-mu)/scale;ym=y.mean();U,S,V=np.linalg.svd(Z,full_matrices=False);rank=int((S>S[0]*max(Z.shape)*np.finfo(float).eps).sum());U,S,V=U[:,:rank],S[:rank],V[:rank]
    sign=np.where(V[np.arange(rank),np.argmax(abs(V),axis=1)]<0,-1.,1.);V*=sign[:,None];U*=sign;alpha=reg*S[0]**2;coef=V.T@((S/(S*S+alpha))*(U.T@(y-ym)));v=unit(coef);var=S*S/np.sum(S*S);energy=(V@v)**2
    if np.linalg.norm(coef)<=1e-12:raise ValueError('Degenerate direction')
    return dict(ix=ix,median=med,mean=mu,scale=scale,intercept=ym,alpha=alpha,coef=coef,variance=var,energy=energy,axis_variance=np.sum(energy*var),pc_corr=np.array([corr(U[:,k]*S[k],y) for k in range(rank)]),fitted=ym+Z@coef)

def predict(f,A):
    B=A[:,f['ix']];B=np.where(np.isfinite(B),B,f['median']);return f['intercept']+((B-f['mean'])/f['scale'])@f['coef']

def direction(f,base,d):
    # Full-data reference scaling ONLY for post-hoc geometric comparison.
    v=np.zeros(d);v[f['ix']]=f['coef']/f['scale'];sc=np.ones(d);sc[base['ix']]=base['scale'];return unit(v*sc)

def splits(g,seeds,n):
    keys,inv=np.unique(g,return_inverse=True);counts=np.bincount(inv)
    if len(keys)<n:raise ValueError('Too few groups')
    for s in seeds:
        rng=np.random.default_rng(s);order=rng.permutation(len(keys));order=order[np.argsort(-counts[order],kind='stable')];bins=[[] for _ in range(n)];sizes=np.zeros(n,int)
        for q in order:
            k=int(rng.choice(np.flatnonzero(sizes==sizes.min())));bins[k].append(q);sizes[k]+=counts[q]
        for k,b in enumerate(bins):
            test=np.isin(inv,b);tr=np.flatnonzero(~test);te=np.flatnonzero(test);assert not set(g[tr])&set(g[te]);yield s,k,tr,te

def metrics(y,p):return {'pearson':corr(y,p),'spearman':corr(rankdata(y),rankdata(p)),'R2':1-np.sum((y-p)**2)/np.sum((y-y.mean())**2),'MAE':np.mean(abs(y-p))}

def style(a):
    try:font_manager.findfont('Arial',fallback_to_default=False);f='Arial'
    except ValueError:
        if not a.allow_font_fallback:raise RuntimeError('Arial not installed; install Arial or use --allow-font-fallback for diagnostics')
        f='DejaVu Sans';warnings.warn('Diagnostic font fallback: '+f)
    plt.rcParams.update({'font.family':f,'font.sans-serif':[f],'mathtext.fontset':'custom','mathtext.rm':f,'mathtext.it':f+':italic','mathtext.bf':f+':bold','mathtext.sf':f,'mathtext.default':'regular','axes.unicode_minus':False,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.titlecolor':INK,'font.size':10,'axes.titlesize':12,'legend.fontsize':8});return f


KS=[1,2,4,8,16,32,64]; SHORT=['FTIR','RDKit','Polymer','Chain','FTIR cen.']; METHODS=['PCA','PLS','PLS_direct']; MC={'PCA':PALETTE[8],'PLS':PALETTE[0],'PLS_direct':PALETTE[9]}; TOL_R2=.05; TOL_MAE=.05

def pls_basis(X,yc,S,max_k):
    """Orthogonal basis of the PLS1 Krylov spaces K_k(X'X,X'y).
    Reorthogonalized Arnoldi on the diagonal Gram matrix in PCA coordinates.
    The unpenalized least-squares fit in this space equals PLS1 regression.
    No response from held-out samples is used.
    """
    b=X.T@yc; n=np.linalg.norm(b)
    if n<=1e-14:return np.empty((X.shape[1],0))
    q=b/n; gram=(S/S[0])**2; Q=[]
    for _ in range(min(max_k,len(S))):
        Q.append(q); B=np.column_stack(Q); v=gram*q
        for __ in range(2):v-=B@(B.T@v)
        nv=np.linalg.norm(v)
        if nv<1e-12:break
        q=v/nv
    return np.column_stack(Q)

def prepare(A,y,tr,te,standard,coverage,reg):
    B=A[tr]; ix=np.flatnonzero(np.isfinite(B).mean(0)>=coverage); B=B[:,ix]
    if not len(ix):raise ValueError('No eligible features')
    med=np.nanmedian(B,0); B=np.where(np.isfinite(B),B,med); mu=B.mean(0); sd=B.std(0)
    keep=sd>1e-12*np.maximum(np.abs(B).max(0),1.); ix=ix[keep]; med=med[keep]; mu=mu[keep]; sd=sd[keep]; B=B[:,keep]
    if not len(ix):raise ValueError('No varying features')
    sc=sd if standard else np.ones(len(sd)); Z=(B-mu)/sc
    allz=(np.where(np.isfinite(A[:,ix]),A[:,ix],med)-mu)/sc
    U,S,V=np.linalg.svd(Z,full_matrices=False); r=int((S>S[0]*max(Z.shape)*np.finfo(float).eps).sum()); U,S,V=U[:,:r],S[:r],V[:r]
    if not r:raise ValueError('Zero rank')
    X=U*S; allpc=allz@V.T; E=allpc[te]; ym=y[tr].mean(); yc=y[tr]-ym; alpha=reg*S[0]**2; beta=(X.T@yc)/(S*S+alpha)
    Q=pls_basis(X,yc,S,4); return X,E,allpc,yc,ym,alpha,beta,S,Q,ix,sc,V,allz

def orth(X):
    X=X-X.mean(0); U,S,_=np.linalg.svd(X,full_matrices=False)
    if not len(S) or S[0]<=1e-14:return U[:,:0]
    return U[:,S>S[0]*max(X.shape)*np.finfo(float).eps]

def overlap(A,B):
    return float(np.sum((A.T@B)**2)/min(A.shape[1],B.shape[1])) if min(A.shape[1],B.shape[1]) else np.nan


NK=[1,3,5,10]; MODES=['Full','PCA4','PLS4']; CL=1.; MC=dict(zip(MODES,[PALETTE[12],PALETTE[8],PALETTE[0]])); RC=PALETTE[11]
PAIRS=[('PCA4','Full'),('PLS4','Full'),('PLS4','PCA4')]
def analyze(a,ids,y,g,A,grid,names,coverage,source):
    n=len(y); ns=len(a.seeds); si={s:i for i,s in enumerate(a.seeds)}; fs=list(splits(g,a.seeds,a.folds)); keys,inv=np.unique(g,return_inverse=True)
    if a.reference_2b:
        raw=a.reference_2b.read_bytes(); ref=json.loads(raw); c=ref['cohort']
        if ref['experiment']!='5_latent_2b_global_linear_property_subspace' or ref['target']!=a.target or c['item_ids']!=ids.tolist() or c['canonical_group']!=g.tolist() or not np.array_equal(c['actual_log10_barrer'],y) or ref['source']['sha256']!=source['sha256']:raise ValueError('2b reference cohort mismatch')
        if len(ref['folds'])!=len(fs) or any((v['seed'],v['fold'],v['train_indices'],v['test_indices'])!=(s,f,tr.tolist(),te.tolist()) for v,(s,f,tr,te) in zip(ref['folds'],fs)):raise ValueError('2b reference folds mismatch')
        source['reference_2b']=str(a.reference_2b.resolve())
    W=np.random.default_rng(271828).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=a.bootstrap)[:,inv].astype(float); den=W@(y*y)-(W@y)**2/W.sum(1);den=np.where(den>1e-12,den,np.nan)
    def ci(b):return np.nanpercentile(b,[2.5,97.5]) if np.isfinite(b).any() else [np.nan,np.nan]
    def summary(v):
        ok=np.isfinite(v); c=ok.sum(0); z=np.divide(np.where(ok,v,0).sum(0),c,out=np.zeros(n),where=c>0); d=W@(c>0).astype(float); b=np.divide(W@z,d,out=np.full(len(W),np.nan),where=d>0);return dict(mean=z[c>0].mean() if (c>0).any() else np.nan,ci95=ci(b),bootstrap=b,n_items=int((c>0).sum()))
    def pred(p):
        if not np.isfinite(p).all():raise ValueError('Incomplete predictions')
        ms=[metrics(y,v) for v in p];o={k:dict(mean=np.mean([m[k] for m in ms]),by_seed=[m[k] for m in ms]) for k in ms[0]};b=1-W@np.mean((p-y)**2,axis=0)/den;o['R2'].update(ci95=ci(b),bootstrap=b);o['MAE'].update({k:v for k,v in summary(abs(p-y)).items() if k in ['ci95','bootstrap']});return o
    def short(z):return {k:z[k] for k in ['mean','ci95']}
    def arr(*tail):return np.full((ns,n,*tail),np.nan)
    fg=[]; rg=arr();rc=arr();rp=arr()
    for s,f,tr,te in fs:
        assert not set(g[tr])&set(g[te]); kg,gi=np.unique(g[tr],return_inverse=True);H=np.eye(len(kg))[gi].T;H/=H.sum(1,keepdims=True)
        if len(kg)<max(NK):raise ValueError('Too few training groups')
        gy=H@y[tr];diff=abs(y[te,None]-gy[None,:]);j=si[s];rg[j,te]=diff.mean(1);rc[j,te]=(diff>=CL).mean(1);rp[j,te]=gy.mean();fg.append((kg,H,gy,diff))
    rand=dict(gap=summary(rg),cliff=summary(rc),pred=pred(rp));results={};oof={};audits={};p={}
    for i,space in enumerate(NAMES):
        D={m:dict(gap=arr(len(NK)),cliff=arr(len(NK)),pred=arr(len(NK)),rho=arr(),profile=arr(5),neighbor_group=np.full((ns,n,10),-1,int),neighbor_distance=arr(10),neighbor_target=arr(10)) for m in MODES};ov={f'{u}_vs_{v}':arr() for u,v in PAIRS};audit=[]
        for (s,f,tr,te),(kg,H,gy,diff) in zip(fs,fg):
            X,E,allpc,yc,ym,alpha,beta,S,Q,ix,sc,V,allz=prepare(A[space],y,tr,te,space!='FTIR center',coverage,.1)
            if min(len(S),Q.shape[1])<4:raise ValueError(f'{space}: insufficient rank for fixed 4D comparison')
            j=si[s];coords={'Full':allz,'PCA4':allpc[:,:4],'PLS4':allpc@Q[:,:4]};orders={};audit.append(dict(seed=s,fold=f,rank=len(S),pls_rank=Q.shape[1],feature_indices=ix,feature_scale=sc,group_indices=np.searchsorted(keys,kg),group_target=gy,group_counts=(H>0).sum(1)))
            for m,Z in coords.items():
                dist=cdist(Z[te],H@Z[tr]);order=np.argsort(dist,axis=1,kind='stable');orders[m]=order;gap=np.take_along_axis(diff,order,axis=1);v=D[m]
                for q,k in enumerate(NK):v['gap'][j,te,q]=gap[:,:k].mean(1);v['cliff'][j,te,q]=(gap[:,:k]>=CL).mean(1);v['pred'][j,te,q]=gy[order[:,:k]].mean(1)
                v['neighbor_group'][j,te]=np.searchsorted(keys,kg)[order[:,:10]];v['neighbor_distance'][j,te]=np.take_along_axis(dist,order[:,:10],axis=1);v['neighbor_target'][j,te]=gy[order[:,:10]]
                v['rho'][j,te]=[corr(rankdata(d),rankdata(t)) for d,t in zip(dist,diff)];v['profile'][j,te]=np.column_stack([gap[:,b].mean(1) for b in np.array_split(np.arange(len(kg)),5)])
            for u,v in PAIRS:ov[f'{u}_vs_{v}'][j,te]=[len(set(x[:5])&set(z[:5]))/5 for x,z in zip(orders[u],orders[v])]
        for v in D.values():
            if not np.isfinite(v['gap']).all() or np.any(v['neighbor_group']<0):raise ValueError('Incomplete OOF')
        out={m:dict(gap={str(k):summary(v['gap'][:,:,q]) for q,k in enumerate(NK)},cliff={str(k):summary(v['cliff'][:,:,q]) for q,k in enumerate(NK)},pred={str(k):pred(v['pred'][:,:,q]) for q,k in enumerate(NK)},rho=summary(v['rho']),profile=[summary(v['profile'][:,:,q]) for q in range(5)]) for m,v in D.items()};q=NK.index(5)
        out['contrast']={m:summary(D['PLS4']['gap'][:,:,q]-D[m]['gap'][:,:,q]) for m in ['PCA4','Full']};out['random_contrast']={m:summary(v['gap'][:,:,q]-rg) for m,v in D.items()};out['overlap']={k:summary(v) for k,v in ov.items()};results[space]=out;oof[space]=dict(modes=D,overlap=ov);audits[space]=audit;p[chr(97+i)]=dict(space=space,k=NK,curves={m:[short(out[m]['gap'][str(k)]) for k in NK] for m in MODES},random=short(rand['gap']));print(space,'5-NN gap:',{m:round(out[m]['gap']['5']['mean'],3) for m in MODES},flush=True)
    for letter,m in [('f','PCA4'),('g','Full')]:p[letter]=dict(values={s:short(results[s]['contrast'][m]) for s in NAMES},k=5)
    p['h']=dict(values={s:{m:short(results[s][m]['cliff']['5']) for m in MODES} for s in NAMES},random=short(rand['cliff']),threshold=CL,k=5)
    p['i']=dict(values={s:{m:short(results[s][m]['rho']) for m in MODES} for s in NAMES})
    p['j']=dict(values={s:{m:short(results[s][m]['pred']['5']['R2']) for m in MODES} for s in NAMES},random=short(rand['pred']['R2']),k=5)
    p['k']=dict(values={s:{m:short(v) for m,v in results[s]['overlap'].items()} for s in NAMES},k=5)
    p['l']=dict(space='FTIR center',bins=['0-20','20-40','40-60','60-80','80-100'],values={m:[short(z) for z in results['FTIR center'][m]['profile']] for m in MODES},random=short(rand['gap']))
    return dict(experiment=NAME,target=a.target,source=source,parameters=dict(seeds=a.seeds,folds=a.folds,bootstrap=a.bootstrap,bootstrap_seed=271828,threads=a.threads,min_column_coverage=coverage,dimension=4,neighbor_k=NK,cliff_threshold_log10=CL,dpi=DPI,font_requested='Arial'),cohort=dict(item_ids=ids,actual_log10_barrer=y,canonical_group=g,canonical_group_keys=keys,n_items=n,n_canonical_groups=len(keys)),folds=[dict(seed=s,fold=f,train_indices=tr,test_indices=te) for s,f,tr,te in fs],spaces=results,fold_audit=audits,oof=dict(axis_order='seed,item,optional_k_or_neighbor_or_quintile',random_gap=rg,random_cliff=rc,random_prediction=rp,spaces=oof),random_reference=rand,panel_data=p,plot_style=dict(palette=PALETTE,space_colors=COLORS,mode_colors=MC,dpi=DPI,font='Arial',figsize=[19,13]),limitations=['All preprocessing and PCA/PLS1 Krylov basis fit in training folds only. Fixed 4D motivated by 2b; no independent dimension selection. PLS projection is not a Ridge prediction.','Candidate neighbors are training canonical-SMILES group centroids, with group mean log10 permeability; query is held-out Item. Within-group differences may be masked by averaging.','Random gap/cliff are exact expectations of uniform random training group; random prediction is expected group mean, not finite-k random predictor.','Cliff defined operationally as gap >=1 log10 unit among nearest groups; not a chemically validated activity cliff.','Bootstrap resamples canonical groups with fixed OOF values, averaged across seeds, retaining Item weights; no refitting, no multiple comparison correction.','Euclidean metric, no whitening, same 4D orthonormal projections. Rank profile compares relative distances within query, not absolute distances across representations. Group CV excludes identical canonical SMILES, not entire chemical families.'])

def draw(r,path):
    p=r['panel_data'];fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();titles=[f'{k}: neighbor property gap' for k in SHORT]+['5-NN gap: PLS4 minus PCA4','5-NN gap: PLS4 minus Full','5-NN property cliff fraction','Distance vs property-gap rank','5-NN prediction (diagnostic)','5-NN set overlap','Centered FTIR: distance rank profile']
    for i,t in enumerate(titles):
        ax[i].set_title(f'({chr(97+i)}) {t}',loc='left',fontweight='bold',fontsize=11);ax[i].spines[['top','right']].set_visible(False);ax[i].spines[['bottom','left']].set_color('#CCCCCC');ax[i].set_axisbelow(True);ax[i].grid(axis='y',alpha=.13,color=GRAY)
    def point(a,x,z,c):
        if z['mean'] is not None:a.vlines(x,*z['ci95'],color=c,lw=1.3);a.scatter(x,z['mean'],color=c,s=26,zorder=3)
    def line(a,x,z,c,lab):
        y=np.array([v['mean'] for v in z],float);b=np.array([v['ci95'] for v in z],float);a.plot(x,y,'o-',color=c,label=lab,lw=1.5,ms=3.5);a.fill_between(x,b[:,0],b[:,1],color=c,alpha=.10)
    def ref(a,z):a.axhline(z['mean'],color=RC,ls='--',lw=1.1,label='Random expectation');a.axhspan(*z['ci95'],color=RC,alpha=.05)
    lo=min(v['ci95'][0] for k in 'abcde' for m in MODES for v in p[k]['curves'][m]);hi=max([v['ci95'][1] for k in 'abcde' for m in MODES for v in p[k]['curves'][m]]+[p['a']['random']['ci95'][1]])
    gaplabel=r'Mean absolute gap (log$_{10}$ Barrer)'
    for i in range(5):
        a=ax[i];z=p[chr(97+i)];ref(a,z['random'])
        for m in MODES:line(a,z['k'],z['curves'][m],MC[m],m)
        a.set_xticks(z['k']);a.set_ylim(max(0,lo-.04),hi+.04);a.set_xlabel('Number of nearest training groups');a.set_ylabel(gaplabel)
        if i==0:a.legend(frameon=False,fontsize=8)
    def labels(a):a.set_xticks(range(5),SHORT,rotation=25)
    for i,k in [(5,'f'),(6,'g')]:
        a=ax[i];a.axhline(0,color=GRAY,ls='--',lw=.9)
        for j,s in enumerate(NAMES):point(a,j,p[k]['values'][s],COLORS[s])
        labels(a);a.set_ylabel(r'Paired gap change (log$_{10}$ Barrer)');a.text(.02,.98,'Negative = closer in property',transform=a.transAxes,va='top',fontsize=8)
    for i,k,yl in [(7,'h','Fraction with gap >= 1 log unit'),(8,'i','Mean query-wise Spearman r'),(9,'j',r'Mean OOF $R^2$')]:
        a=ax[i];z=p[k]
        if 'random' in z:ref(a,z['random'])
        else:a.axhline(0,color=GRAY,ls='--',lw=.9)
        for q,m in enumerate(MODES):
            for j,s in enumerate(NAMES):point(a,j+(q-1)*.19,z['values'][s][m],MC[m])
            a.plot([],[],'o',color=MC[m],label=m)
        labels(a);a.set_ylabel(yl);a.legend(frameon=False,fontsize=7,ncol=2)
        if k=='h':a.set_ylim(0,1)
        if k=='i':a.set_ylim(-1,1)
    a=ax[10];z=p['k']
    for q,((u,v),c) in enumerate(zip(PAIRS,[PALETTE[8],PALETTE[0],PALETTE[9]])):
        for j,s in enumerate(NAMES):point(a,j+(q-1)*.19,z['values'][s][f'{u}_vs_{v}'],c)
        a.plot([],[],'o',color=c,label=f'{u} vs {v}')
    labels(a);a.set_ylim(0,1.05);a.set_ylabel('Shared neighbors / 5');a.legend(frameon=False,fontsize=7)
    a=ax[11];z=p['l'];ref(a,z['random'])
    for m in MODES:line(a,range(5),z['values'][m],MC[m],m)
    a.set_xticks(range(5),z['bins'],rotation=20);a.set_xlabel('Distance rank percentile (near to far)');a.set_ylabel(gaplabel);a.legend(frameon=False,fontsize=7)
    fig.suptitle(f"5_latent | Stage 2c: Property neighborhood geometry | {r['cohort']['n_items']} matched Items",fontsize=17,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--input-json',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'));p.add_argument('--reference-2b',type=Path);p.add_argument('--out-dir',type=Path,default=Path('5_latent_2c_outputs'));p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--replot-json',type=Path);a=p.parse_args()
    if a.threads<1 or a.folds<2 or a.bootstrap<20 or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0:p.error('Invalid configuration')
    font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png')
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Wrong JSON')
        draw(r,png);return
    with threadpool_limits(limits=a.threads):r=analyze(a,*load(a))
    r['parameters']['font_actual']=font;r=clean(r);draw(r,png);(a.out_dir/(NAME+'.json')).write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');print('Saved',a.out_dir.resolve())
if __name__=='__main__':main()
