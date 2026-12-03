#!/usr/bin/env python
"""7a_3: information accessibility audit, nested group CV.
Requires the same upstream scripts/data as 7a_2. Only one PNG + compact JSON.
Every inner/outer/learning-subset split refits feature and property transforms.
No test labels enter any training, rank selection, or model selection.
"""
from __future__ import annotations
import sys, copy, json, hashlib, warnings, argparse
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import Ridge
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_7a_3_information_accessibility_audit'
MODS=('S','F','C'); NAMES=('Polymer','PCA-FTIR','RDKit'); COLORS=('#406D9B','#228577','#BE8844')
EPS=1e-10; METHODS=('Ridge','Quadratic','RBF','CatBoost'); SPACES=('PCA','PLS','Random')
RANKS=(1,2,4,8,12,16,24); SIZES=(20,40,60,80)
# Ridge uses native kernel scaling, matching 7a/7a_2 at alpha=10.
GRIDS={'Ridge':[(a,0.) for a in (.1,1.,10.,100.,1000.)],
       'Quadratic':[(a,1.) for a in (.01,.1,1.,10.,100.)],
       'RBF':[(a,g) for a in (.01,.1,1.,10.) for g in (.25,1.,4.)],
       'CatBoost':[(3,200),(5,200),(3,400)]}


def scale_pair(x,z):
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd>EPS,sd,1.)
    return (x-mu)/sd,(z-mu)/sd


def skill(loss,base):
    return np.divide(base-loss,base,out=np.full(np.broadcast_shapes(np.shape(loss),np.shape(base)),np.nan),where=base>EPS)


def mean(x,axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanmean(x,axis=axis)


def stats(v):
    v=np.asarray(v,float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning); sd=np.nanstd(v,axis=0,ddof=1) if len(v)>1 else np.zeros_like(v[0])
    return {'mean':mean(v),'seed_sd':sd,'per_seed':v}


def grouped_scores(loss,base):
    # shape seeds x groups x targets; optional leading variants after seed handled outside
    valid=np.isfinite(loss).all(axis=1)
    v=skill(np.nansum(loss,axis=1),base.sum(axis=1));return np.where(valid,v,np.nan)


def gain(u,v,base,draws):
    # Paired fixed-OOF group bootstrap, not refitting uncertainty.
    valid=np.isfinite(u).all(axis=(0,1))&np.isfinite(v).all(axis=(0,1))
    u=np.nan_to_num(u);v=np.nan_to_num(v)
    den=np.einsum('bg,sgt->sbt',draws,base);num=np.einsum('bg,sgt->sbt',draws,v-u)
    q=mean(np.divide(num,den,out=np.full_like(num,np.nan),where=den>EPS))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);lo,hi=np.nanquantile(q,[.025,.975],axis=0)
    return {'mean':np.where(valid,mean(grouped_scores(u,base)-grouped_scores(v,base)),np.nan),'lo95':np.where(valid,lo,np.nan),'hi95':np.where(valid,hi,np.nan)}


class Data:
    def __init__(self,a,u,h,c,v,b,p,d,X,Y,common,pairs):
        self.a=a;self.u=u;self.h=h;self.c=c;self.v=v;self.b=b;self.p=p;self.d=d;self.X=X;self.Y=Y;self.common=common;self.pairs=pairs
        self.groups=np.unique(d.groups[common]);self.index={g:i for i,g in enumerate(self.groups)}
        self.row=np.flatnonzero(np.isin(d.items,d.ids[common]));self.calls=0;self.capped=0
    def splits(self,rows,seed,n):
        for tr,te in self.b.splits(self.d.rg[rows],seed,n):
            tr,te=rows[tr],rows[te];assert not set(self.d.rg[tr])&set(self.d.rg[te]);yield tr,te
    def bundle(self,tr,te):
        a=copy.copy(self.a);d=self.d;h=self.h
        # For small inner/subsample fits the actual input PCA rank is capped by
        # training item/group support, never by validation data.
        ng=len(np.unique(d.rg[tr]));ni=len(np.unique(d.items[tr]));cap=min(ng-1,ni-1)
        a.poly_dim=min(a.poly_dim,cap);a.ftir_dim=min(a.ftir_dim,cap)
        if min(a.poly_dim,a.ftir_dim)<2:raise ValueError('Too few training groups for PCA')
        self.capped+=int(a.poly_dim!=self.a.poly_dim or a.ftir_dim!=self.a.ftir_dim)
        f,it,ie,xt,xe,verified=h.fold_data(self.b,d,a,tr,te)
        assert verified and self.common[it].all() and self.common[ie].all()
        gt,ge=d.groups[it],d.groups[ie];assert not set(gt)&set(ge)
        T,E,*_=self.v.property_transform(h.centroids(self.Y[it],gt),h.centroids(self.Y[ie],ge),a.gases,self.pairs)
        mu=T.mean(0);sd=T.std(0)
        if np.any(sd<=EPS):raise ValueError('Constant training property/contrast; cannot calibrate')
        ct=h.centroids(self.X[it],gt);mask=h.eligible(self.X[it],len(self.p.SMARTS),a)&(ct.std(0)>EPS)
        if not mask.any():raise ValueError('No eligible RDKit features in training split')
        feats={'S':f['s'],'F':f['v'],'C':(self.X[it][:,mask],self.X[ie][:,mask])}
        # Item standardization cancels algebraically after group standardization.
        # Explicitly reproduce 7a_2 standardization order to match fixed baseline.
        feats={m:scale_pair(h.centroids(h.standard(pair)[0],gt),h.centroids(h.standard(pair)[1],ge)) for m,pair in feats.items()}
        self.calls+=1
        return {'x':feats,'y':(T-mu)/sd,'T':T,'E':E,'mu':mu,'sd':sd,'base':(E-mu)**2,'ids':np.array([self.index[g] for g in np.unique(ge)]),'train_groups':len(T),'test_groups':len(E),'dims':[feats[m][0].shape[1] for m in MODS]}
    def inner(self,tr,seed,n):
        return [self.bundle(t,e) for t,e in self.splits(tr,seed,n)]


def kernel_predictions(x,z,y,method,grid):
    """Centered kernel ridge with unpenalized intercept; output [candidate,n_test,n_task]."""
    if method=='Ridge':
        return np.stack([Ridge(alpha=a).fit(x,y).predict(z).reshape(len(z),y.shape[1]) for a,g in grid])
    d=x.shape[1];result=[None]*len(grid)
    for g in sorted(set(g for a,g in grid)):
        if method=='Quadratic':K=(1+g*x@x.T/d)**2;L=(1+g*z@x.T/d)**2
        elif method=='RBF':K=np.exp(-g*cdist(x,x,'sqeuclidean')/d);L=np.exp(-g*cdist(z,x,'sqeuclidean')/d)
        else:raise ValueError(method)
        col=K.mean(0);grand=col.mean();K=K-col[None,:]-col[:,None]+grand;L=L-L.mean(1,keepdims=True)-col[None,:]+grand
        ev,U=np.linalg.eigh((K+K.T)*.5);ev=np.maximum(ev,0.);ym=y.mean(0);xy=U.T@(y-ym);lu=L@U
        for j,(a,gg) in enumerate(grid):
            if gg==g:result[j]=ym+lu@(xy/(ev[:,None]+a))
    return np.stack(result)


def candidates(bundle,m,method,focus,cat,seed):
    x,z=bundle['x'][m];y=bundle['y'];grid=GRIDS[method]
    if method!='CatBoost':return kernel_predictions(x,z,y,method,grid)
    out=np.full((len(grid),len(z),y.shape[1]),np.nan)
    for j,(depth,it) in enumerate(grid):
        for t in focus:
            model=cat(iterations=it,depth=depth,learning_rate=.04,l2_leaf_reg=5,loss_function='RMSE',random_seed=seed,thread_count=1,verbose=False,allow_writing_files=False)
            model.fit(x,y[:,t]);out[j,:,t]=model.predict(z)
    return out


def select(inners,m,method,focus,cat,seed):
    sums=None;den=0.
    for i,b in enumerate(inners):
        pred=candidates(b,m,method,focus,cat,seed+i)*b['sd']+b['mu'];err=((pred-b['E'])**2).sum(1)
        sums=err if sums is None else sums+err;den=den+b['base'].sum(0)
    val=skill(sums,den);valid=np.isfinite(val).any(0);ix=np.argmax(np.where(np.isfinite(val),val,-np.inf),axis=0)
    return ix,np.where(valid,val[ix,np.arange(val.shape[1])],np.nan)


def selected_pred(b,m,method,ix,focus,cat,seed):
    x,z=b['x'][m];y=b['y'];out=np.full((len(z),y.shape[1]),np.nan)
    if method=='CatBoost':
        for t in focus:
            depth,it=GRIDS[method][ix[t]];model=cat(iterations=it,depth=depth,learning_rate=.04,l2_leaf_reg=5,loss_function='RMSE',random_seed=seed,thread_count=1,verbose=False,allow_writing_files=False)
            model.fit(x,y[:,t]);out[:,t]=model.predict(z)
    else:
        for i in np.unique(ix):
            mask=ix==i;out[:,mask]=kernel_predictions(x,z,y[:,mask],method,[GRIDS[method][i]])[0]
    return out*b['sd']+b['mu']


def pls_basis(x,y,k):
    """PLS1 Krylov span, orthogonalized in the original standardized coordinates.
    Not the final full-model coefficient direction; stop on numerical breakdown.
    """
    A=x.T@x;v=x.T@(y-y.mean());Q=[]
    for _ in range(k):
        n0=np.linalg.norm(v)
        if n0<=EPS:break
        for j in range(2):
            for q in Q:v=v-q*(q@v)
        n=np.linalg.norm(v)
        if n<=max(EPS,1e-9*n0):break
        q=v/n;Q.append(q);v=A@q
    return np.column_stack(Q) if Q else np.empty((x.shape[1],0))


def bases(x,y,focus,random_count,seed):
    _,sv,V=np.linalg.svd(x,full_matrices=False);r=int(np.sum(sv>max(EPS,sv[0]*1e-9)))
    rng=np.random.default_rng(seed);random=[np.linalg.qr(rng.normal(size=(x.shape[1],r)))[0] for _ in range(random_count)]
    return V[:r].T,{t:pls_basis(x,y[:,t],r) for t in focus},random


def rank_candidates(b,m,focus,ranks,randn,seed):
    x,z=b['x'][m];y=b['y'];P,Q,R=bases(x,y,focus,randn,seed)
    # Loss averaged across random fits (not predictions or best random draw).
    shape=(len(SPACES),len(ranks),len(GRIDS['Ridge']),len(z),len(focus));out=np.full(shape,np.nan)
    for j,k in enumerate(ranks):
        if k>P.shape[1]:continue
        for s,vecs in ((0,[P]),(2,R)):
            err=[]
            for v in vecs:
                pred=kernel_predictions(x@v[:,:k],z@v[:,:k],y[:,focus],'Ridge',GRIDS['Ridge'])*b['sd'][focus]+b['mu'][focus]
                err.append((pred-b['E'][:,focus])**2)
            out[s,j]=mean(err)
        for tpos,t in enumerate(focus):
            v=Q[t]
            if v.shape[1]<k:continue
            pred=kernel_predictions(x@v[:,:k],z@v[:,:k],y[:,[t]],'Ridge',GRIDS['Ridge'])*b['sd'][t]+b['mu'][t]
            out[1,j,:,:,tpos]=(pred[:,:,0]-b['E'][:,t])**2
    return out


def rank_sweep(inners,b,m,focus,full_inner,randn,seed,ranks):
    sums=None;den=0.
    for j,v in enumerate(inners):
        e=rank_candidates(v,m,focus,ranks,randn,seed+j).sum(3);sums=e if sums is None else sums+e;den=den+v['base'][:,focus].sum(0)
    score=skill(sums,den);ix=np.argmax(np.where(np.isfinite(score),score,-np.inf),axis=2)
    best=np.take_along_axis(score,ix[:,:,None,:],axis=2)[:,:,0,:]
    er=rank_candidates(b,m,focus,ranks,randn,seed+611)
    o=np.full((len(SPACES),len(ranks),len(b['E']),len(focus)),np.nan)
    for s in range(len(SPACES)):
        for j in range(len(ranks)):
            for t in range(len(focus)):
                if np.isfinite(best[s,j,t]):o[s,j,:,t]=er[s,j,ix[s,j,t],:,t]
    # Rank threshold selection uses inner validation only. Full inner skill <= .05 is not meaningful.
    selected=np.full((len(SPACES),len(focus)),np.nan);valid=np.full_like(selected,np.nan);loss=np.full((len(SPACES),len(b['E']),len(focus)),np.nan)
    for s in range(len(SPACES)):
        for t in range(len(focus)):
            f=full_inner[focus[t]]
            if f<=.05:continue
            valid[s,t]=0
            for j,k in enumerate(ranks):
                if np.isfinite(best[s,j,t]) and best[s,j,t]>=.9*f:
                    selected[s,t]=k;loss[s,:,t]=o[s,j,:,t];valid[s,t]=1;break
    return o,selected,valid,loss


def signal(b,m,seed,randn,max_rank=35):
    x,_=b['x'][m];y=b['y'];U,s,_=np.linalg.svd(x,full_matrices=False);r=int(np.sum(s>max(EPS,s[0]*1e-9)));U=U[:,:r];s=s[:r]
    en=(U.T@y)**2/np.sum(y*y,axis=0);rng=np.random.default_rng(seed)
    null=mean([(U.T@y[rng.permutation(len(y))])**2/np.sum(y*y,axis=0) for _ in range(randn)])
    def pack(e):
        tot=e.sum(0);p=e/np.maximum(tot,EPS);cum=np.cumsum(p,axis=0);r80=np.argmax(cum>=.8,axis=0)+1
        return {'total':tot,'effective_rank':1/np.maximum((p*p).sum(0),EPS),'rank80':r80,'top5_fraction':p[:5].sum(0),'top5_absolute':e[:5].sum(0)}
    # Pad nan beyond supported rank; cumulative curve uses only supported ranks.
    K=max_rank;pad=lambda q:np.pad(q,((0,K-len(q)),(0,0)),constant_values=np.nan)
    cumulative=lambda q:np.cumsum(np.pad(q,((0,K-len(q)),(0,0))),axis=0)
    return {'spectrum':np.pad(s*s/(s@s),(0,K-r),constant_values=np.nan),'signal':pad(en),'null':pad(null),'cumulative':cumulative(en),'cumulative_null':cumulative(null),'summary':pack(en),'null_summary':pack(null),'numerical_rank':r}


def run(a,data,labels,focus,cat):
    G=len(data.groups);T=len(labels);J=len(focus);methods=METHODS if cat is not None else METHODS[:3];ranks=RANKS;sizes=SIZES
    maxrank=max(35,a.poly_dim,a.ftir_dim,len(data.p.NAMES))
    allbase=[];runs=[];foldlogs=[];signals={m:[] for m in MODS};hashes={};selections={m:{q:[] for q in methods} for m in MODS};selected_ranks={m:[] for m in MODS};rank_eligible={m:[] for m in MODS};lc_dims=[]
    for seed in a.seeds:
        H=hashlib.sha256();base=np.full((G,T),np.nan);seen=np.zeros(G,int)
        loss={m:{q:np.full((G,T),np.nan) for q in (*methods,'FixedRidge','ShuffleRidge')} for m in MODS}
        curves={m:np.full((len(sizes)+1,G,J),np.nan) for m in MODS}
        rloss={m:np.full((len(SPACES),len(ranks),G,J),np.nan) for m in MODS}
        sloss={m:np.full((len(SPACES),G,J),np.nan) for m in MODS}
        for fold,(tr,te) in enumerate(data.splits(data.row,seed,a.folds)):
            H.update(np.asarray(te,dtype='<i8').tobytes());ss=int(seed+1009*(fold+1));rng=np.random.default_rng(ss)
            b=data.bundle(tr,te);inds=b['ids'];seen[inds]+=1;base[inds]=b['base'];inner=data.inner(tr,ss+71,a.access_inner_folds)
            # Equal groups across all modalities, task-specific inner hyperparameters.
            for mi,m in enumerate(MODS):
                x,z=b['x'][m];y=b['y'];full_inner=None
                for method in methods:
                    ix,iv=select(inner,m,method,focus,cat,ss+19);pred=selected_pred(b,m,method,ix,focus,cat,ss+19)
                    loss[m][method][inds]=(pred-b['E'])**2
                    selections[m][method].append(ix if method!='CatBoost' else np.where(np.isin(np.arange(T),focus),ix,-1))
                    if method=='Ridge':full_inner=iv
                fixed=Ridge(alpha=a.alpha).fit(x,y).predict(z)*b['sd']+b['mu'];loss[m]['FixedRidge'][inds]=(fixed-b['E'])**2
                # Joint permutation preserves cross-gas relationships; refit fixed Ridge, not tuned null.
                permrng=np.random.default_rng(ss+202);shuffle=[]
                for j in range(a.random_controls):
                    pr=Ridge(alpha=a.alpha).fit(x,y[permrng.permutation(len(y))]).predict(z)*b['sd']+b['mu'];shuffle.append((pr-b['E'])**2)
                loss[m]['ShuffleRidge'][inds]=mean(shuffle)
                signals[m].append((seed,signal(b,m,ss+512,a.random_controls,maxrank)))
                rl,sel,eligible,selected=rank_sweep(inner,b,m,focus,full_inner,a.rank_random_controls,ss+801,ranks)
                rloss[m][:,:,inds,:]=rl;sloss[m][:,inds,:]=selected;selected_ranks[m].append(sel);rank_eligible[m].append(eligible)
                curves[m][-1,inds,:]=loss[m]['Ridge'][inds][:,focus]
            # Nested learning curve: each subsample and its inner fits refit PCA,
            # label decomposition and RDKit masks. All modalities use identical groups.
            # Evaluation target definition uses the outer reference to permit comparable
            # residual/PC1 scores across sizes. Convert predictions of six RAW gases
            # using the outer train property transform, never any test label.
            ug=np.unique(data.d.rg[tr]);order=rng.permutation(ug);sizes_actual=[]
            for si,n in enumerate(sizes):
                if n>=len(ug):sizes_actual.append(None);continue
                sub=tr[np.isin(data.d.rg[tr],order[:n])];lc=data.bundle(sub,te);lcinner=data.inner(sub,ss+1601,a.learning_inner_folds);sizes_actual.append(n)
                # The subset target PCA is not the same as the outer target PCA.
                # For comparable LC, predict raw gas vectors using independently
                # tuned raw gas Ridge heads and apply OUTER TRAIN definition.
                # For full curve same pipeline is used below (not direct residual fit).
                for m in MODS:
                    ix,_=select(lcinner,m,'Ridge',focus,cat,ss);pr=selected_pred(lc,m,'Ridge',ix,focus,cat,ss)
                    pp=outer_targets(data,b,pr[:,:len(a.gases)])
                    curves[m][si,inds,:]=(pp[:,focus]-b['E'][:,focus])**2
                lc_dims.append({'seed':seed,'fold':fold+1,'n':n,'dimensions':lc['dims'],'inner_min_dimensions':np.min([v['dims'] for v in lcinner],axis=0)})
            # Full-size LC same raw-head reconstruction as subset learning curves.
            for m in MODS:
                ix,_=select(inner,m,'Ridge',focus,cat,ss+19);pr=selected_pred(b,m,'Ridge',ix,focus,cat,ss+19)
                curves[m][-1,inds,:]=(outer_targets(data,b,pr[:,:len(a.gases)])[:,focus]-b['E'][:,focus])**2
            foldlogs.append({'seed':seed,'fold':fold+1,'train_groups':b['train_groups'],'test_groups':b['test_groups'],'dimensions':b['dims'],'inner_min_dimensions':np.min([v['dims'] for v in inner],axis=0),'learning_sizes':sizes_actual})
            print(f'[{STAGE}] seed {seed} fold {fold+1}/{a.folds} | {b["train_groups"]}/{b["test_groups"]} groups | verified feature fits {data.calls}',flush=True)
        assert np.all(seen==1) and np.isfinite(base).all()
        for m in MODS:
            for q in methods[:3]+('FixedRidge','ShuffleRidge'):assert np.isfinite(loss[m][q]).all(),(m,q)
        allbase.append(base);runs.append((loss,curves,rloss,sloss));hashes[str(seed)]=H.hexdigest()
    base=np.stack(allbase);fb=base[:,:,focus];draws=np.random.default_rng(71234).multinomial(G,np.full(G,1/G),size=a.bootstrap).astype(float)
    out={};LL={m:{q:np.stack([r[0][m][q] for r in runs]) for q in (*methods,'FixedRidge','ShuffleRidge')} for m in MODS}
    for m in MODS:
        ll=LL[m];ss={q:stats(grouped_scores(v,base)) for q,v in ll.items()};gains={q+'_minus_Ridge':gain(ll[q],ll['Ridge'],base,draws) for q in methods if q!='Ridge'};gains['Ridge_minus_fixed']=gain(ll['Ridge'],ll['FixedRidge'],base,draws);gains['fixed_minus_shuffle']=gain(ll['FixedRidge'],ll['ShuffleRidge'],base,draws)
        lc=np.stack([r[1][m] for r in runs]);rs=np.stack([r[2][m] for r in runs]);sl=np.stack([r[3][m] for r in runs]);lcstat=stats(np.stack([grouped_scores(lc[:,j],fb) for j in range(len(sizes)+1)],axis=1));rstat=stats(np.stack([np.stack([grouped_scores(rs[:,s,j],fb) for j in range(len(ranks))],axis=1) for s in range(len(SPACES))],axis=1));sst=stats(np.stack([grouped_scores(sl[:,s],fb) for s in range(len(SPACES))],axis=1))
        # Full OOF requirement for curves: if any fold lacks a rank/size, omit aggregate.
        for q,arr in ((lcstat,lc),(rstat,rs),(sst,sl)):
            avail=np.isfinite(arr).all(axis=(0,-2));q['complete_support']=avail;q['mean']=np.where(avail,q['mean'],np.nan);q['seed_sd']=np.where(avail,q['seed_sd'],np.nan)
        rec=signals[m];summ={k:stats([mean([v[k] for s,v in rec if s==seed]) for seed in a.seeds]) for k in ('spectrum','signal','null','cumulative','cumulative_null')};
        for k in ('summary','null_summary'):
            summ[k]={n:stats([mean([v[k][n] for s,v in rec if s==seed]) for seed in a.seeds]) for n in rec[0][1][k]}
        # rank-bin support explicitly logged; averaging only folds supporting that bin.
        summ['rank_bin_support']=[int(sum(v['numerical_rank']>j for _,v in rec)) for j in range(maxrank)]
        sel=np.stack(selected_ranks[m]);elig=np.stack(rank_eligible[m]);
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(sel,axis=0)
        rankselect={'median_selected_rank':med,'eligible_folds':np.isfinite(elig).sum(0),'selected_folds':np.nansum(elig,axis=0),'heldout_skill_if_complete':sst,'rank_histogram':[{str(r):np.sum(sel[:,s]==r,axis=0) for r in ranks} for s in range(len(SPACES))]}
        counts={q:[dict(Counter(str(GRIDS[q][i]) for i in np.array(v)[:,t] if i>=0)) for t in range(T)] for q,v in selections[m].items()}
        # Policy fallback: use tuned full Ridge if threshold selection fails.
        fallback=np.where(np.isfinite(sl),sl,ll['Ridge'][:,:,focus][:,None,:,:])
        rankselect['heldout_policy_with_full_fallback']=stats(np.stack([grouped_scores(fallback[:,s],fb) for s in range(len(SPACES))],axis=1))
        # Sample efficiency metrics over identical training sizes, not extrapolated.
        lcv=lcstat['mean'];auc=np.full(J,np.nan);threshold=np.full(J,np.nan)
        for j in range(J):
            if np.isfinite(lcv[:-1,j]).all():
                yy=lcv[:-1,j];xx=np.asarray(sizes,float);auc[j]=np.sum(np.diff(xx)*(yy[:-1]+yy[1:])/2)/(xx[-1]-xx[0])
            ok=np.flatnonzero(np.isfinite(lcv[:-1,j]) & (lcv[:-1,j]>=.2))
            if len(ok):threshold[j]=sizes[ok[0]]
        lcstat['mean_skill_auc_20_to_80']=auc;lcstat['first_tested_size_skill_ge_0_2_descriptive']=threshold
        out[m]={'scores':ss,'paired_gains':gains,'learning_curve':lcstat,'rank_sweep':rstat,'rank_selection':rankselect,'task_signal':summ,'selected_hyperparameter_counts':counts}
    comparison={}
    for q in methods:
        for m,n in (('S','C'),('S','F'),('F','C')):comparison[f'{q}:{m}-{n}']=gain(LL[m][q],LL[n][q],base,draws)
    return {'status':'ok','task_names':labels,'focus_tasks':[labels[t] for t in focus],'focus_indices':focus,'methods':methods,'rank_grid':ranks,'learning_sizes':list(sizes)+['Full'],'subspace_names':SPACES,'representations':out,'between_representation_gains':comparison,'fold_log':foldlogs,'learning_dimensions':lc_dims,'checks':{'partition_hashes':hashes,'outer_folds':len(foldlogs),'verified_feature_fits':data.calls,'rank_capped_feature_fits':data.capped,'structure_overlap':0,'complete_group_oof':True}}


def outer_targets(data,b,raw):
    # Freeze property transform on outer training labels, use ONLY predicted raw gas
    # labels here; exact same scoring definition for all learning sizes.
    k=len(data.a.gases);T=b['T'][:,:k];_,E,*_=data.v.property_transform(T,raw,data.a.gases,data.pairs);return E


def reference(r,a,root,source,lsrc,cov):
    if a.self_test or r['status']!='ok':return {'status':'not applicable'}
    name='4_latent_7a_2_common_specific_property_decomposition.json';paths=[root/'4_latent_7a_2_outputs'/name,root/name];path=next((p for p in paths if p.exists()),None)
    if path is None:return {'status':'reference not found'}
    old=json.loads(path.read_text(encoding='utf-8'));cfg=old.get('config',{});same=all(cfg.get(k)==getattr(a,k) for k in ('seeds','folds','poly_dim','ftir_dim','alpha','min_positive')) and old.get('gases')==a.gases
    if not same:return {'status':'different configuration','path':str(path)}
    for k in ('audit_sha256','checkpoint_sha256'):
        if k in old.get('source',{}) and old['source'][k]!=source.get(k):raise AssertionError(f'7a_2 source hash mismatch: {k}')
    if old.get('label_source',{}).get('sha256')!=lsrc.get('sha256'):raise AssertionError('7a_2 label source hash mismatch')
    if old.get('coverage',{}).get('common_item_ids')!=np.asarray(cov['common_item_ids']).tolist():raise AssertionError('7a_2 common cohort mismatch')
    try:
        # 7a_2 preserves aggregate full Ridge scores in the same target ordering.
        hashes=old['checks']['partition_hashes'];new=r['checks']['partition_hashes'];assert hashes==new,'partition hash mismatch'
        diff={}
        for m in MODS:
            q=old['representations'][m]['scores']['full']['mean'];z=r['representations'][m]['scores']['FixedRidge']['mean'];diff[m]=float(np.max(np.abs(np.asarray(q)-z)))
        if max(diff.values())>3e-5:raise AssertionError(f'Fixed Ridge reference mismatch {diff}')
        return {'status':'matched','max_abs_skill_diff':diff,'path':str(path)}
    except KeyError as e:return {'status':'reference schema unavailable','missing':str(e),'path':str(path)}


def plot(r,a,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8})
    fig,axs=plt.subplots(4,4,figsize=(23,18),layout='constrained');ax=axs.ravel()
    for i,t in enumerate(ax):t.text(-.11,1.04,chr(97+i),transform=t.transAxes,fontweight='bold',fontsize=12)
    cov=r['coverage'];ax[0].bar(a.gases,cov['per_gas_groups'],color=COLORS[0]);ax[0].axhline(cov['common_groups'],color='tomato',ls='--');ax[0].set_title('Complete trusted groups');ax[0].set_ylabel('Union groups')
    if r['status']!='ok':
        for t in ax[1:]:t.axis('off')
        ax[1].text(0,.8,r['reason'],wrap=True,transform=ax[1].transAxes);fig.savefig(path,dpi=a.dpi);plt.close(fig);return
    R=r['representations'];focus=r['focus_indices'];labs=r['focus_tasks'];methods=r['methods'];K=len(focus);ranks=r['rank_grid'];x=np.arange(K)
    def heat(t,v,rows,cols,title,cmap='viridis',lim=None):
        im=t.imshow(v,aspect='auto',cmap=cmap,vmin=None if lim is None else lim[0],vmax=None if lim is None else lim[1]);t.set_xticks(np.arange(len(cols)),cols,rotation=35,ha='right');t.set_yticks(np.arange(len(rows)),rows);t.set_title(title);fig.colorbar(im,ax=t,shrink=.7)
    def line(t,X,Y,lab,color,sd=None,ls='-'):
        t.plot(X,Y,'o',ls=ls,color=color,label=lab,ms=3)
        if sd is not None:t.fill_between(X,Y-sd,Y+sd,color=color,alpha=.10)
    for m,n,col in zip(MODS,NAMES,COLORS):
        v=R[m]['task_signal']['spectrum']['mean'];ax[1].plot(np.arange(1,len(v)+1),v,'o-',ms=2,label=n,color=col)
    ax[1].set_yscale('log');ax[1].set_xlabel('Train standardized covariance rank');ax[1].set_title('Feature eigenspectrum');ax[1].legend()
    # Macro over focal tasks; CatBoost tested only on these tasks.
    for i,(m,n,col) in enumerate(zip(MODS,NAMES,COLORS)):
        V=np.stack([R[m]['scores'][q]['per_seed'][:,focus] for q in methods]);P=mean(V,axis=2);line(ax[2],np.arange(len(methods)),mean(P,axis=1),n,col,np.std(P,axis=1,ddof=1) if len(a.seeds)>1 else None)
    ax[2].set_xticks(np.arange(len(methods)),methods,rotation=25);ax[2].set_title('Complexity | focal-task macro skill');ax[2].legend();ax[2].axhline(0,color='.5',lw=.7)
    vals=np.stack([R[m]['paired_gains']['RBF_minus_Ridge']['mean'][focus] for m in MODS]);lim=max(.1,float(np.nanmax(np.abs(vals))));heat(ax[3],vals,NAMES,labs,'RBF − tuned Ridge | paired skill','RdBu_r',(-lim,lim))
    for j in range(min(4,K)):
        t=ax[4+j]
        for m,n,col in zip(MODS,NAMES,COLORS):
            lc=R[m]['learning_curve'];line(t,np.arange(len(r['learning_sizes'])),lc['mean'][:,j],n,col,lc['seed_sd'][:,j])
        t.set_xticks(np.arange(len(r['learning_sizes'])),r['learning_sizes']);t.set_title(labs[j]+' | learning curve');t.set_xlabel('Training groups');t.axhline(0,color='.5',lw=.7);t.legend()
    lim=max(.01,max(float(np.nanmax(R[m]['task_signal']['signal']['mean'][:,focus])) for m in MODS))
    for i,(m,n,col) in enumerate(zip(MODS,NAMES,COLORS)):
        t=ax[8+i];v=R[m]['task_signal']['signal']['mean'][:,focus].T;heat(t,v,labs,[str(q) if q%4==1 else '' for q in range(1,v.shape[1]+1)],n+' | train task energy','YlOrRd',(0,lim));t.set_xlabel('Covariance eigen-rank, not aligned axes')
    for m,n,col in zip(MODS,NAMES,COLORS):
        v=R[m]['task_signal']['cumulative']['mean'][:,focus[0]];w=R[m]['task_signal']['cumulative_null']['mean'][:,focus[0]];nrank=np.count_nonzero(R[m]['task_signal']['rank_bin_support']);ax[11].plot(np.arange(1,nrank+1),v[:nrank],color=col,label=n);ax[11].plot(np.arange(1,nrank+1),w[:nrank],color=col,ls='--',alpha=.65)
    ax[11].set_title(labs[0]+' | cumulative train energy');ax[11].set_ylabel('Fraction of total target energy');ax[11].set_xlabel('Covariance rank | dashed: shuffle');ax[11].legend()
    for s,t in enumerate(ax[12:14]):
        for m,n,col in zip(MODS,NAMES,COLORS):
            v=R[m]['rank_sweep']['mean'];line(t,np.arange(len(ranks)),v[s,:,0],n,col);t.plot(np.arange(len(ranks)),v[2,:,0],ls='--',color=col,alpha=.65);t.axhline(R[m]['scores']['Ridge']['mean'][focus[0]],color=col,ls=':',alpha=.65)
        t.set_xticks(np.arange(len(ranks)),ranks);t.set_xlabel('Rank | dashed random, dotted full');t.set_title(labs[0]+' | '+SPACES[s]+' rank sweep');t.axhline(0,color='.5',lw=.7);t.legend()
    V=np.stack([R[m]['rank_selection']['median_selected_rank'][0] for m in MODS]);heat(ax[14],V,NAMES,labs,'PCA k90 | inner-selected median','YlGnBu',(0,max(ranks)))
    for i,m in enumerate(MODS):
        for j in range(K):
            q=R[m]['rank_selection'];n=q['selected_folds'][0,j];d=q['eligible_folds'][0,j];v=V[i,j];ax[14].text(j,i,(f'{v:g}' if np.isfinite(v) else 'NA')+f'\n{int(n)}/{int(d)}',ha='center',va='center',fontsize=8,color='white' if np.isfinite(v) and v>12 else 'black')
    ax[15].axis('off');lines=['Protocol / interpretation',f"Outer: {len(a.seeds)} seeds × {a.folds} folds",f"Inner: {a.access_inner_folds}; learning: {a.learning_inner_folds}",f"Verified feature fits: {r['checks']['verified_feature_fits']}",f"Rank-capped fits: {r['checks']['rank_capped_feature_fits']}",'All PCA / RDKit masks train-only','LC: raw heads, outer-defined evaluation targets','LC feature ranks may vary at small N','Rank90 selected on inner CV only','Train signal includes noise; shuffled control','No inference of intrinsic information volume','No random encoder / Morgan control']
    ax[15].text(.02,.98,'\n'.join(lines),transform=ax[15].transAxes,va='top',fontsize=10,linespacing=1.4)
    fig.suptitle(f'4_latent_7a_3 | Information accessibility | {cov["common_groups"]} trusted groups\nNested grouped model calibration · sample efficiency · functional rank (exploratory)',fontsize=17,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)


def main():
    here=Path(__file__).resolve().parent
    # Extra CLI flags parsed separately; remaining arguments use 7a's exact CLI.
    extra=argparse.ArgumentParser(add_help=False);extra.add_argument('--access-inner-folds',type=int,default=3);extra.add_argument('--learning-inner-folds',type=int,default=3);extra.add_argument('--rank-random-controls',type=int,default=5);extra.add_argument('--skip-catboost',action='store_true')
    e,rest=extra.parse_known_args();sys.argv=[sys.argv[0],*rest]
    import importlib.util
    def load(path,name):
        if not path.is_file():raise FileNotFoundError(f'Required script: {path}')
        spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
    u=load(here/'4_latent_7a_task_specific_latent_sensitivity.py','up7a73');a=u.parse();vars(a).update(vars(e));root=Path(a.root).resolve() if a.root else here
    if min(a.access_inner_folds,a.learning_inner_folds)<2 or a.rank_random_controls<1:raise ValueError('Invalid nested CV options')
    h=load(root/'4_latent_6a_dual_modal_semantic_probe.py','up6a73');v=load(root/'4_latent_7a_2_common_specific_property_decomposition.py','up72_73')
    ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    if not ap.exists() and not a.audit_json:ap=root/ap.name
    a.audit_json=str(ap);pairs=[(x,y) for x,y in v.PAIR_CANDIDATES if x in a.gases and y in a.gases]
    labels=a.gases+['Common PC1']+['res '+g for g in a.gases]+[x+'/'+y for x,y in pairs]
    focus=[labels.index(t) for t in ('CO2','Common PC1','res CH4','H2/He') if t in labels]
    if len(focus)!=4:raise ValueError('7a_3 focal tasks require CO2, CH4, H2 and He. Use default six-gas cohort.')
    cat=None;catstatus='disabled by flag'
    if not a.skip_catboost and not a.self_test:
        try:from catboost import CatBoostRegressor as cat;catstatus='available; focal tasks only'
        except ImportError:catstatus='not installed; omitted (Ridge, quadratic, RBF still compared)'
    if a.self_test:
        a.seeds=[40,42];a.folds=3;a.poly_dim=10;a.ftir_dim=10;a.min_positive=3;a.access_inner_folds=2;a.learning_inner_folds=2;a.random_controls=3;a.rank_random_controls=2;a.bootstrap=100;a.dpi=100;a.threads=2;catstatus='synthetic test excludes CatBoost'
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            b,p,d,X=h.synthetic(a);rng=np.random.default_rng(723);q=X[:,4:];common=q[:,0]+q[:,1];directions=np.array([[1.,0,0,0],[0,0,1,0],[0,0,1,.1],[0,1,0,0],[0,1,0,.1],[0,0,0,1.]])
            Y=np.column_stack([common*2+q@directions[list(u.GAS_COL).index(g)]*.5+rng.normal(size=len(X))*.25 for g in a.gases]);Y[::19,-1]=np.nan;source={'synthetic':True};lsrc={'synthetic':True}
        else:
            b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','up4b73');p=load(root/'4_latent_5a_chemical_latent_probing.py','up5a73');d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a)
        X=np.asarray(X,float);assert X.shape==(len(d.ids),len(p.NAMES)) and np.isfinite(X).all();common,cov=u.coverage(d,Y,a.gases)
        print(f'[{STAGE}] trusted common groups: {cov["common_groups"]}; CatBoost: {catstatus}',flush=True)
        if cov['common_groups']<max(a.min_common_groups,3*a.folds):r={'status':'audit_only','reason':'Insufficient common groups; no label imputation.'}
        else:r=run(a,Data(a,u,h,None,v,b,p,d,X,Y,common,pairs),labels,focus,cat)
        ref=reference(r,a,root,source,lsrc,cov)
    r.update(stage=STAGE,revision='v1.0',gases=a.gases,coverage=cov,config=vars(a),catboost_status=catstatus,source={k:source[k] for k in ('source','audit_sha256','checkpoint','checkpoint_sha256','synthetic') if k in source},label_source=lsrc,reference_7a_2=ref,protocol={
        'cohort':'Same 7a_2 complete trusted A+B cohort, union groups and group means of log10 permeability. Same splits across all models / tasks.',
        'targets':'Six raw, fold-local common PC1, six fold-local residual gas tasks, six database log-ratio contrasts by default. No test labels as features. Ratios not verified experimental selectivities.',
        'models':'Nested CV separately selects each model/representation/task hyperparameter on inner validation. Input and target transforms are fit again inside every inner split. Ridge alpha grid .1 to 1000, quadratic centered kernel (1+xz/d)^2, RBF centered exp(-gamma*distance^2/d). CatBoost optional, same 4 focal targets only; different grids/model families are not a mathematical hierarchy. Fixed Ridge alpha10 and joint-label permutation fixed Ridge controls.',
        'learning':'One shared group subsample per size per outer fold, nested tuning + train-only feature preprocessing. Six raw heads then property transform defined by outer train for evaluation only (no actual outer test gas as input); same construction at full size. Subset rank capped by group/item support and may change, so curve is end-to-end pipeline sample efficiency not fixed-dimensional estimation. Missing sizes not extrapolated. Inner fold count differs from full when configured. No outer test-based threshold selection.',
        'task_signal':'Train standardized feature SVD; signal = squared projection onto left singular vectors / total centered target energy. Includes sampling noise; joint row shuffle diagnostic. Effective rank and k80 describe projected energy conditional on nonzero total, not retained total information; support varies by fold. Near-degenerate eigenvectors can rotate.',
        'rank':'PCA covariance eigenbasis vs PLS1 Krylov basis vs same-rank random orthonormal directions; all trained locally, identical Ridge alpha grid selected within nested CV, random loss averaged not ensemble. k90 is smallest tested rank attaining >=90% of tuned full INNER skill when full inner skill >.05; unavailable marked null, no outer optimization. Plot shows selection frequency among eligible folds, selected held-out skill only when all folds selected. No intrinsic information-volume claim. PLS and PCA rank not comparable to tautological native Ridge rank1.',
        'inference':'OOF skill relative to each fold training target mean; seed averages and SD descriptive. Paired group bootstrap conditional on fitted OOF and partitions; multiple comparisons exploratory. Relative scores of different variance targets do not quantify absolute error. No attribution to pretraining without independent controls.',
        'compact':'No per-fold vectors, embeddings, OOF losses or predictions saved. Aggregate summaries, selected parameter counts, group audit and per-seed prediction metrics only. Not sufficient to reconstruct all bootstrap draws.'})
    # Save aggregates for large diagnostic tensors, retaining seed scores for key comparisons.
    for m in r.get('representations',{}).values():
        for k in ('spectrum','signal','null','cumulative','cumulative_null'):m['task_signal'][k].pop('per_seed',None)
        for k in ('summary','null_summary'):
            for v0 in m['task_signal'][k].values():v0.pop('per_seed',None)
        m['rank_sweep'].pop('per_seed',None)
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_7a_3_self_test_outputs' if a.self_test else '4_latent_7a_3_outputs');out.mkdir(parents=True,exist_ok=True)
    png=out/(STAGE+'.png');js=out/(STAGE+'.json');plot(r,a,png);js.write_text(json.dumps(v.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');print(f'[done] {png}\n{js} | {js.stat().st_size/1024:.1f} KiB | 7a_2 reference {ref["status"]}',flush=True)

if __name__=='__main__':main()
