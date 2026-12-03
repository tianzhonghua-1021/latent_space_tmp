#!/usr/bin/env python3
"""12c | Frozen Transformer: nonlinear information entanglement and metric learning.
Requires 12b and its existing 11d/11c loaders beside this file.
One PNG and one JSON (<10 MB); no Transformer training or saved weights.
"""
from __future__ import annotations
import argparse, importlib.util, sys, json, itertools, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr
from scipy.linalg import eigh
from sklearn.cross_decomposition import PLSRegression
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_12c_nonlinear_entanglement_metric_learning'
PREV='4_latent_12b_variance_property_relevance_audit'
EPS=1e-12
ALPHAS=(.01,.1,1.,10.,100.)
GAMMAS=(.25,1.,4.)
DEC=['S_linear','S_high_linear','S_square','S_interaction','S_quadratic','S_random_expand','S_poly2','S_RBF','C_linear','C_poly2','C_RBF','F_linear','F_poly2','F_RBF']
MET=['Native','High','White','PLS','Diagonal','LowRank','Residual','HighResidual','Quadratic','Nonlinear','RandomNonlinear','ShuffledNonlinear']
COL=['#527da6','#238776','#b28b49','#85769f','#ac6261']

def load(p,name):
    if not p.is_file():raise FileNotFoundError(f'Required existing script: {p}')
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def args():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','reference-11c','reference-11d','input-dir','checkpoint','audit-json','output-dir'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu',help='Device for historical embedding loader; tiny metric models run on CPU.')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--high-dim',type=int,default=8);p.add_argument('--rank',type=int,default=4);p.add_argument('--hidden',type=int,default=16);p.add_argument('--metric-epochs',type=int,default=60);p.add_argument('--metric-lr',type=float,default=.01);p.add_argument('--metric-reg',type=float,default=.05);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dpi',type=int,default=300);p.add_argument('--self-test',action='store_true')
    a=p.parse_args();a.cached_geometry=False;a.grade_a_only=False
    if a.folds<3 or a.inner_folds<2 or a.high_dim<2 or min(a.rank,a.hidden,a.metric_epochs,a.threads,a.bootstrap,a.dpi)<1 or min(a.metric_lr,a.metric_reg)<=0 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid configuration')
    return a

def rms(x):return max(float(np.sqrt(np.mean(np.sum(x*x,axis=1)))),EPS)
def normalize(x,z):
    mu=x.mean(0);s=rms(x-mu);return (x-mu)/s,(z-mu)/s

def pca(x,z,k=None):
    mu=x.mean(0);x=x-mu;z=z-mu
    _,s,V=np.linalg.svd(x,full_matrices=False);r=int(np.sum(s>max(s[0]*1e-7,1e-10)))
    if r<2:raise ValueError('Effective rank <2')
    r=min(r,k) if k else r
    return x@V[:r].T,z@V[:r].T,s[:r]

def pair_rows(x,idx,n,E,delta):
    if not delta:return x
    e=np.searchsorted(n,E[idx]);assert np.array_equal(n[e],E[idx]);return x[e[:,1]]-x[e[:,0]]

def pair_indices(idx,n,E,delta):
    if not delta:return None
    ix=np.searchsorted(n,E[idx]);assert np.array_equal(n[ix],E[idx]);return ix

def obs_kernel(K,L,e,f):
    if e is None:return K,L
    def diff(A,u,v):
        return A[np.ix_(u[:,1],v[:,1])]-A[np.ix_(u[:,1],v[:,0])]-A[np.ix_(u[:,0],v[:,1])]+A[np.ix_(u[:,0],v[:,0])]
    return diff(K,e,e),diff(L,f,e)

def kernel(x,z,kind,gamma=1.):
    # normalization shared by all methods, train node RMS only
    x,z=normalize(x,z)
    if kind=='linear':return x@x.T,z@x.T
    if kind=='poly2':return (1+x@x.T)**2,(1+z@x.T)**2
    A=cdist(x,x,'sqeuclidean');B=cdist(z,x,'sqeuclidean');med=np.median(A[np.triu_indices(len(x),1)]);med=max(float(med),EPS)
    return np.exp(-gamma*A/med),np.exp(-gamma*B/med)

def kernel_grid(x,z,e,f,yt,delta,kind):
    # Center absolute training observation Gram and test-to-train Gram. For deltas
    # kernel differencing automatically cancels all constants and enforces antisymmetry.
    pp={};mu=0. if delta else yt.mean()
    for g in GAMMAS if kind=='RBF' else (1.,):
        K,L=obs_kernel(*kernel(x,z,kind,g),e,f)
        if not delta:
            row=K.mean(0);grand=row.mean();L=L-L.mean(1)[:,None]-row[None,:]+grand;K=K-row[:,None]-row[None,:]+grand
        scale=max(float(np.trace(K)/len(K)),EPS);K=(K+K.T)/(2*scale);L=L/scale
        ev,U=eigh(K,check_finite=False);ev=np.maximum(ev,0);proj=U.T@(yt-mu);V=L@U
        for al in ALPHAS:pp[(float(g),float(al))]=V@(proj/(ev+al))+mu
    return pp

def blocks(x,z,b):
    # Use a common global RMS for high PC inputs; do not whiten tail directions.
    x,z=normalize(x[:,:b],z[:,:b]);k=x.shape[1];ij=list(itertools.combinations(range(k),2))
    def cross(q):return np.stack([q[:,i]*q[:,j] for i,j in ij],1)
    return x,z,normalize(x*x,z*z),normalize(cross(x),cross(z)),ij

def augment(x,z,u,v):return np.c_[x,u],np.c_[z,v]

def safe_pls(x,z,e,y,r):
    # Low rank only. Guard PLS rotation spectral norm/finite values; fall back to
    # regularized supervised covariance subspace if numerical rank is inadequate.
    A=x if e is None else x[e[:,1]]-x[e[:,0]];Y=y
    if e is not None:A=np.r_[A,-A];Y=np.r_[Y,-Y]
    A=A-A.mean(0);sing=np.linalg.svd(A,compute_uv=False);eff=int(np.sum(sing>max(sing[0]*1e-5,1e-10)));k=max(1,min(r,eff,len(A)-2))
    fallback=False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');m=PLSRegression(n_components=k,scale=False,max_iter=500).fit(A,Y)
        W=m.x_rotations_;assert np.isfinite(W).all() and np.linalg.norm(W,2)<30
        # Orthonormalize the span: avoid ill-conditioned PLS rotations (12b failure).
        U,s,_=np.linalg.svd(W,full_matrices=False);W=U[:,s>max(s[0]*1e-7,1e-10)]
        assert W.shape[1]>0
    except (ValueError,AssertionError,np.linalg.LinAlgError):
        w=A.T@(Y-Y.mean());norm=np.linalg.norm(w);W=(w/max(norm,EPS))[:,None] if norm>EPS else np.eye(A.shape[1],1);fallback=True
    return normalize(x@W,z@W),{'rank':W.shape[1],'fallback':fallback}

class Metric(nn.Module):
    def __init__(self,mode,d,h,q,r,seed):
        super().__init__();torch.manual_seed(seed);self.mode=mode
        if mode=='Diagonal':self.w=nn.Parameter(torch.zeros(d))
        elif mode=='LowRank' or mode=='Residual':self.linear=nn.Linear(d,r,bias=False)
        elif mode=='HighResidual':self.linear=nn.Linear(h,r,bias=False)
        elif mode=='Quadratic':self.linear=nn.Linear(q,r,bias=False)
        else:self.net=nn.Sequential(nn.Linear(h,q),nn.Tanh(),nn.Linear(q,r,bias=False))
    def forward(self,x,h,q):
        if self.mode=='Diagonal':return x*torch.exp(.5*torch.clamp(self.w,-3,3))
        if self.mode=='LowRank':return self.linear(x)
        if self.mode=='Residual':return torch.cat([x,self.linear(x)],1)
        if self.mode=='HighResidual':return torch.cat([x,self.linear(h)],1)
        if self.mode=='Quadratic':return torch.cat([x,self.linear(q)],1)
        return torch.cat([x,self.net(h)],1)

def fit_metric(mode,x,z,h,j,q,w,edges,yy,a,seed,shuffle=False,random=False):
    # Fit only on training nodes and training edges. Normalize pair RMS in loss
    # to compare relative distance structures, not arbitrary overall length scale.
    t=lambda b:torch.as_tensor(b,dtype=torch.float32);xt,zt,ht,jt,qt,wt=map(t,(x,z,h,j,q,w));ij=torch.as_tensor(edges,dtype=torch.long)
    r=min(a.rank,x.shape[1]);model=Metric(mode,x.shape[1],h.shape[1],q.shape[1] if mode=='Quadratic' else a.hidden,r,seed)
    target=t(np.abs(yy));target=target/torch.sqrt(torch.mean(target**2)+1e-8)
    start=[v.detach().clone() for v in model.parameters()];opt=torch.optim.Adam(model.parameters(),lr=a.metric_lr);initial=None;last=None
    def lossfun():
        emb=model(xt,ht,qt);d=torch.sqrt(torch.sum((emb[ij[:,1]]-emb[ij[:,0]])**2,1)+1e-10);d=d/torch.sqrt(torch.mean(d*d)+1e-8)
        fit=torch.mean((d-target)**2);reg=torch.stack([torch.mean((p-p0)**2) for p,p0 in zip(model.parameters(),start)]).mean();return fit+a.metric_reg*reg
    initial=float(lossfun().detach());last=initial
    if not random:
        for _ in range(a.metric_epochs):
            opt.zero_grad();loss=lossfun();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
        last=float(lossfun().detach())
    with torch.no_grad():xx=model(xt,ht,qt).numpy().astype(float);zz=model(zt,jt,wt).numpy().astype(float)
    assert np.isfinite(xx).all() and np.isfinite(zz).all() and np.isfinite(last)
    drift=float(sum(torch.sum((p-p0)**2).item() for p,p0 in zip(model.parameters(),start))**.5)
    return normalize(xx,zz),{'loss_initial':initial,'loss_final':last,'parameter_drift':drift,'parameters':sum(p.numel() for p in model.parameters()),'rank':r,'shuffle':shuffle,'random':random}

def corr(a,b):
    if len(a)<3 or np.ptp(a)<EPS or np.ptp(b)<EPS:return np.nan
    return float(spearmanr(a,b).statistic)

def cka(x,z):
    x=x-x.mean(0);z=z-z.mean(0);return float(np.linalg.norm(x.T@z,'fro')**2/max(np.linalg.norm(x.T@x,'fro')*np.linalg.norm(z.T@z,'fro'),EPS))

def geometry(rep,native,nt,nv,y,e,f,delta):
    x,z=rep;aa,bb=native
    # Held-out geometry on edges for delta, all held-out node pairs for absolute.
    ij=f if delta else np.array(list(itertools.combinations(range(len(z)),2)),int).reshape(-1,2)
    gaps=np.abs(y[nv[ij[:,1]]]-y[nv[ij[:,0]]]);d=np.linalg.norm(z[ij[:,1]]-z[ij[:,0]],axis=1)
    ds=cdist(z,x);near=np.argmin(ds,axis=1);ng=np.abs(y[nv]-y[nt[near]])
    return {'distance_property_rho':corr(d,gaps),'native_CKA':cka(z,bb),'nearest_train_gap_sum':float(ng.sum()),'n_nearest':len(ng),'n_geometry_pairs':len(ij)}

def build(S,C,F,y,E,tr,te,delta,a,seed,b,outer=False):
    nt,nv=b.nodes(tr,te,E,delta);e=pair_indices(tr,nt,E,delta);f=pair_indices(te,nv,E,delta);yt=y[E[tr,1]]-y[E[tr,0]] if delta else y[tr]
    x,z=normalize(S[nt],S[nv]);P,Q,s=pca(S[nt],S[nv]);P,Q=normalize(P,Q);k=min(a.high_dim,P.shape[1]);h,j,sq,inter,ij=blocks(P,Q,k)
    q,w=np.c_[sq[0],inter[0]],np.c_[sq[1],inter[1]];q,w=normalize(q,w)
    rng=np.random.default_rng(seed);R=rng.normal(size=(k,2*len(ij)+2*k));R/=np.maximum(np.linalg.norm(R,axis=0),EPS);rx=h@R;rz=j@R;rx,rz=normalize(rx[:,::2]*rx[:,1::2],rz[:,::2]*rz[:,1::2]);rand=augment(h,j,rx,rz)
    ct,cv,_=b.prep_target(C,nt,nv);ct,cv=normalize((ct-ct.mean(0))/ct.std(0),(cv-ct.mean(0))/ct.std(0));ft,fv,_=b.prep_target(F,nt,nv);ft,fv,_=pca(ft,fv,24);ft,fv=normalize(ft,fv)
    dec={'S_linear':((x,z),'linear'),'S_high_linear':((h,j),'linear'),'S_square':(augment(h,j,*sq),'linear'),'S_interaction':(augment(h,j,*inter),'linear'),'S_quadratic':(augment(h,j,q,w),'linear'),'S_random_expand':(rand,'linear'),'S_poly2':((x,z),'poly2'),'S_RBF':((x,z),'RBF')}
    for key,data in [('C',(ct,cv)),('F',(ft,fv))]:
        for kind in ('linear','poly2','RBF'):dec[key+'_'+kind]=(data,kind)
    white=normalize(P/np.maximum(P.std(0),1e-7),Q/np.maximum(P.std(0),1e-7));pls,plinfo=safe_pls(P,Q,e,yt,a.rank)
    met={'Native':(x,z),'High':(h,j),'White':white,'PLS':pls};details={'PLS':plinfo}
    edges=e if delta else np.array(list(itertools.combinations(range(len(x)),2)),int)
    yn=y[nt];dd=yn[edges[:,1]]-yn[edges[:,0]];perm=rng.permutation(yn);sh=perm[edges[:,1]]-perm[edges[:,0]]
    for mode in MET[4:]:
        base='Nonlinear' if mode in ('RandomNonlinear','ShuffledNonlinear') else mode
        # Exactly the same initialization for true, shuffled, and random MLPs.
        pair,info=fit_metric(base,x,z,h,j,q,w,edges,sh if mode=='ShuffledNonlinear' else dd,a,seed,shuffle=mode=='ShuffledNonlinear',random=mode=='RandomNonlinear');met[mode]=pair;details[mode]=info
    # Cross-task metric transfer on the SAME delta split; only its train endpoints.
    if delta:
        all_edges=np.array(list(itertools.combinations(range(len(x)),2)),int);ay=yn[all_edges[:,1]]-yn[all_edges[:,0]]
        for mode in ('Residual','Nonlinear'):
            key='AllPairs_'+mode;met[key],details[key]=fit_metric(mode,x,z,h,j,q,w,all_edges,ay,a,seed)
    pred={}
    for key,(data,kind) in dec.items():pred['D:'+key]=kernel_grid(*data,e,f,yt,delta,kind)
    for key,data in met.items():
        pred['K:'+key]=kernel_grid(*data,e,f,yt,delta,'RBF')
        pred['L:'+key]=kernel_grid(*data,e,f,yt,delta,'linear')
    extra={}
    if outer:
        extra['geometry']={key:geometry(data,(x,z),nt,nv,y,e,f,delta) for key,data in met.items()};extra['metric_fit']=details;extra['interaction_indices']=ij
        # Conditional pairwise interaction vs same additive-square baseline, fixed
        # alpha supplied at outer evaluation via a shared nested-selected alpha.
        base=augment(h,j,*sq);extra['interaction_grids']={str((i1,i2)):kernel_grid(*augment(*base,*normalize(h[:,i1:i1+1]*h[:,i2:i2+1],j[:,i1:i1+1]*j[:,i2:i2+1])),e,f,yt,delta,'linear') for i1,i2 in ij}
    return pred,extra

def synthetic(a,u):
    rng=np.random.default_rng(1203);n=84;S=rng.normal(size=(n,24));S[:,:8]*=np.linspace(3.,1.6,8);S[:,8:]*=.35
    y=S[:,0]*S[:,1]/8.4+.15*rng.normal(size=n);C=np.c_[S[:,:8],y]+.15*rng.normal(size=(n,9));grid=np.linspace(600,3600,151);F=np.c_[S[:,:4],y]@rng.normal(size=(5,len(grid)))+.2*rng.normal(size=(n,len(grid)));g=np.arange(n);E=np.array([(i,j) for i in range(n) for j in range(i+1,min(i+5,n))]);cells=[]
    for seed in a.seeds:
        cs,_=u.split_edges(E,a.folds,seed)
        for i,(tr,te,c) in enumerate(cs):cells.append({'seed':seed,'cell':c,'train_pairs':tr,'test_pairs':te,'inner_pairs':[{'train':x,'validation':v} for x,v in u.inner_splits(E,tr,a.inner_folds,seed*1000+i)]})
    return C,S,F,y,g,grid,E,cells,{'source_mode':'synthetic planted nonlinear product'},[f'concept_{i}' for i in range(C.shape[1])]

def audit(S,C,F,y,E,cells,a,b,delta):
    Y=y[E[:,1]]-y[E[:,0]] if delta else y;n=len(Y);ns=len(a.seeds);pred={};base=np.full((ns,n),np.nan);cover=np.zeros((ns,n),int);records=[];edgepred={};label='delta' if delta else 'absolute'
    for num,(seed,cell,tr,te,inn) in enumerate(b.splits(a,y,E,cells,delta)):
        si=a.seeds.index(seed);tr=np.asarray(tr,int);te=np.asarray(te,int);b.nodes(tr,te,E,delta);loss={}
        for ii,(it,iv) in enumerate(inn):
            assert np.isin(it,tr).all() and np.isin(iv,tr).all();b.nodes(it,iv,E,delta)
            pred0,_=build(S,C,F,y,E,it,iv,delta,a,(seed*100000+num*101+ii)%2**32,b)
            for key,grid in pred0.items():
                if key not in loss:loss[key]=defaultdict(float)
                for hp,v in grid.items():loss[key][hp]+=float(np.sum((v-Y[iv])**2))
        pg,extra=build(S,C,F,y,E,tr,te,delta,a,(seed*100000+num*101+99)%2**32,b,True);choice={}
        for key,grid in pg.items():
            hp=min(loss[key],key=lambda h:(loss[key][h],-h[1],h[0]));choice[key]={'gamma':hp[0],'alpha':hp[1]}
            if key not in pred:pred[key]=np.full((ns,n),np.nan)
            pred[key][si,te]=grid[hp]
        hp=(1.,choice['D:S_square']['alpha'])
        for key,grid in extra.pop('interaction_grids').items():
            if key not in edgepred:edgepred[key]=np.full((ns,n),np.nan)
            edgepred[key][si,te]=grid[hp]
        base[si,te]=0. if delta else Y[tr].mean();cover[si,te]+=1
        records.append({'seed':seed,'cell':cell,'n_train':len(tr),'n_test':len(te),'selected':choice,**extra})
        if (num+1)%5==0:print(f'[12c {label}] {num+1} outer cells complete',flush=True)
    assert np.all(cover==1) and all(np.isfinite(p).all() for p in pred.values())
    den=(Y-base)**2;err={k:(Y-p)**2 for k,p in pred.items()};metrics={}
    for key,p in pred.items():
        sse=err[key].sum(1);skill=1-sse/np.maximum(den.sum(1),EPS);r2=1-sse/max(np.sum((Y-Y.mean())**2),EPS)
        metrics[key]={'skill':float(skill.mean()),'skill_by_seed':skill,'R2':float(r2.mean()),'MAE':float(np.abs(p-Y).mean()),'RMSE':float(np.sqrt(np.mean(err[key]))),'direction_accuracy':float(np.mean(np.sign(p[:,np.abs(Y)>1e-10])==np.sign(Y[np.abs(Y)>1e-10]))) if delta and np.any(np.abs(Y)>1e-10) else None}
    rng=np.random.default_rng(1203);unique=np.unique(E) if delta else np.arange(n);w=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=a.bootstrap)
    if delta:
        ii=np.searchsorted(unique,E);w=w[:,ii[:,0]]*w[:,ii[:,1]]
    def gain(d,mask=None):
        if mask is None:mask=np.ones_like(base,dtype=bool)
        v=np.where(mask,d,0).mean(0);dd=np.where(mask,den,0).mean(0);bd=w@dd;q=(w@v)/np.where(bd>EPS,bd,np.nan)
        return {'gain':float(v.sum()/max(dd.sum(),EPS)),'CI95':np.nanpercentile(q,[2.5,97.5]),'support':int(mask.sum())}
    cmp=[('D:S_square','D:S_high_linear'),('D:S_interaction','D:S_high_linear'),('D:S_quadratic','D:S_square'),('D:S_quadratic','D:S_random_expand'),('D:S_poly2','D:S_linear'),('D:S_RBF','D:S_linear'),('D:C_poly2','D:C_linear'),('D:C_RBF','D:C_linear'),('D:F_poly2','D:F_linear'),('D:F_RBF','D:F_linear')]
    cmp += [('K:'+k,'K:Native') for k in MET if k!='Native']+[('K:Nonlinear','K:HighResidual'),('K:Nonlinear','K:Residual'),('K:Nonlinear','K:RandomNonlinear'),('K:Nonlinear','K:ShuffledNonlinear'),('K:Quadratic','K:HighResidual'),('L:Nonlinear','L:Native'),('L:Quadratic','L:Native')]
    if delta:cmp += [('K:AllPairs_'+k,'K:'+k) for k in ('Residual','Nonlinear')]
    gains={k+' - '+l:gain(err[l]-err[k]) for k,l in cmp}
    diff={kind+' S-'+ref:gain((err['D:S_linear']-err['D:S_'+kind])-(err['D:'+ref+'_linear']-err['D:'+ref+'_'+kind])) for kind in ('poly2','RBF') for ref in ('C','F')}
    interaction=np.full((a.high_dim,a.high_dim),np.nan);support=np.zeros((a.high_dim,a.high_dim),int);intres={}
    for key,p in edgepred.items():
        i,j=map(int,key.strip('()').split(','));mask=np.isfinite(p);gg=gain(err['D:S_square']-(Y-p)**2,mask);interaction[i,j]=interaction[j,i]=gg['gain'];support[i,j]=support[j,i]=gg['support'];intres[key]=gg
    ge={}
    for key in records[0]['geometry']:
        rows=[r['geometry'][key] for r in records];rho=np.array([v['distance_property_rho'] for v in rows]);ww=np.array([v['n_geometry_pairs'] for v in rows]);ok=np.isfinite(rho)
        ge[key]={'rho_weighted':float(np.average(rho[ok],weights=ww[ok])) if ok.any() else np.nan,'rho_cells':rho,'rho_support_cells':int(ok.sum()),'native_CKA':float(np.mean([v['native_CKA'] for v in rows])),'nearest_train_gap':float(sum(v['nearest_train_gap_sum'] for v in rows)/sum(v['n_nearest'] for v in rows))}
    return {'task':label,'observed':Y,'baseline':base,'metrics':metrics,'OOF_predictions':pred,'paired_gains':gains,'nonlinear_gain_difference':diff,'interaction_matrix':interaction,'interaction_support':support,'interaction_gains':intres,'geometry':ge,'cells':records,'checks':{'complete_once_per_seed':True,'outer_endpoint_or_group_disjoint':True,'inner_subset_outer_train':True,'finite_predictions':True,'delta_antisymmetry_by_node_kernel_differences':True}}

def plot(r,path,a):
    fig,axs=plt.subplots(4,3,figsize=(20,17),layout='constrained');axs=axs.ravel();fig.suptitle('4_latent_12c | Nonlinear entanglement & property-aware metric learning'+(' | SYNTHETIC' if a.self_test else ''),fontsize=20,fontweight='bold');ts=[r['absolute'],r['delta']];labs=['Absolute logP','Matched ΔlogP']
    def title(i,s):axs[i].set_title(chr(97+i)+'  '+s,loc='left',fontweight='bold')
    def bars(i,t,keys,prefixes,labels):
        x=np.arange(len(keys));width=.8/len(prefixes)
        for j,(p,l) in enumerate(zip(prefixes,labels)):axs[i].bar(x+(j-(len(prefixes)-1)/2)*width,[t['metrics'][p+k]['skill'] for k in keys],width,label=l,color=COL[j])
        axs[i].set_xticks(x,keys,rotation=35,ha='right',fontsize=8);axs[i].axhline(0,color='.5',lw=.7);axs[i].set_ylabel('Nested OOF skill');axs[i].legend(fontsize=8)
    for j,t in enumerate(ts):
        i=j;title(i,labs[j]+' | decoder ladder');bars(i,t,DEC,['D:'],['Same split / nested tuning'])
        i=3+j;title(i,labs[j]+' | conditional PC interactions');mat=t['interaction_matrix'];v=max(.02,float(np.nanmax(np.abs(mat)))) if np.isfinite(mat).any() else .02;im=axs[i].imshow(mat,cmap='RdBu_r',vmin=-v,vmax=v);axs[i].set_xticks(range(a.high_dim),range(1,a.high_dim+1));axs[i].set_yticks(range(a.high_dim),range(1,a.high_dim+1));axs[i].set(xlabel='Fold-local PC rank',ylabel='Fold-local PC rank');fig.colorbar(im,ax=axs[i],fraction=.04,label='Gain vs additive-square baseline')
        i=6+j;title(i,labs[j]+' | learned metric');bars(i,t,MET,['K:','L:'],['RBF KRR','Linear probe'])
        i=9+j;title(i,labs[j]+' | key paired gains');keys=['D:S_quadratic - D:S_square','D:S_quadratic - D:S_random_expand','D:S_RBF - D:S_linear','K:Nonlinear - K:Native','K:Nonlinear - K:HighResidual','K:Nonlinear - K:RandomNonlinear','K:Nonlinear - K:ShuffledNonlinear','K:Quadratic - K:HighResidual','L:Nonlinear - L:Native']
        for q,k in enumerate(keys):v=t['paired_gains'][k];lo,hi=v['CI95'];axs[i].plot([lo,hi],[q,q],color=COL[1]);axs[i].plot(v['gain'],q,'o',color=COL[1],ms=4)
        axs[i].set_yticks(range(len(keys)),keys,fontsize=8);axs[i].invert_yaxis();axs[i].axvline(0,color='.5');axs[i].set_xlabel('Pooled fixed-OOF gain (95% bootstrap CI)')
    title(2,'Nonlinear gain beyond RDKit / FTIR');keys=['poly2 S-C','RBF S-C','poly2 S-F','RBF S-F']
    for j,t in enumerate(ts):
        for i,k in enumerate(keys):v=t['nonlinear_gain_difference'][k];lo,hi=v['CI95'];yy=i+(j-.5)*.25;axs[2].plot([lo,hi],[yy,yy],color=COL[j]);axs[2].plot(v['gain'],yy,'o',color=COL[j],label=labs[j] if i==0 else None)
    axs[2].set_yticks(range(len(keys)),keys);axs[2].invert_yaxis();axs[2].axvline(0,color='.5');axs[2].legend(fontsize=8);axs[2].set_xlabel('Difference in nonlinear skill gains')
    title(5,'Held-out property-distance concordance');x=np.arange(len(MET))
    for j,t in enumerate(ts):axs[5].bar(x+(j-.5)*.35,[t['geometry'][k]['rho_weighted'] for k in MET],.35,color=COL[j],label=labs[j])
    axs[5].set_xticks(x,MET,rotation=35,ha='right',fontsize=8);axs[5].axhline(0,color='.5');axs[5].set_ylabel('Within-cell Spearman ρ');axs[5].legend(fontsize=8)
    title(8,'Nearest-neighbour property gap vs geometry change')
    for j,t in enumerate(ts):
        for i,k in enumerate(MET):
            v=t['geometry'][k];axs[8].scatter(1-v['native_CKA'],v['nearest_train_gap'],color=COL[j],s=25,alpha=.8,label=labs[j] if i==0 else None)
        for k in ['Native','High','Nonlinear','Quadratic','White']:
            v=t['geometry'][k];axs[8].annotate(k,(1-v['native_CKA'],v['nearest_train_gap']),fontsize=7,xytext=(3,2),textcoords='offset points')
    axs[8].set(xlabel='1 − held-out native CKA',ylabel='Mean nearest-train |ΔlogP|');axs[8].legend(fontsize=8)
    title(11,'All-pairs vs matched-edge metric supervision');bars(11,ts[1],['Residual','AllPairs_Residual','Nonlinear','AllPairs_Nonlinear'],['K:','L:'],['RBF KRR','Linear probe'])
    fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=args();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_12c_self_test_outputs' if a.self_test else '4_latent_12c_outputs');out.mkdir(parents=True,exist_ok=True)
    b=load(root/(PREV+'.py'),'up12b12c');u=b.load(root/(b.UP+'.py'));torch.set_num_threads(a.threads)
    with threadpool_limits(limits=a.threads):
        C,S,F,y,g,grid,E,cells,source,names=synthetic(a,u) if a.self_test else b.read(a,root,u);C,S,F,y=map(lambda x:np.asarray(x,float),(C,S,F,y));assert np.isfinite(S).all() and np.isfinite(y).all();print(f'[12c] {len(g)} groups | native dim {S.shape[1]} | {len(E)} matched pairs | {source["source_mode"]}',flush=True)
        r={'stage':STAGE,'revision':'v1.0','config':vars(a),'source':source,'group_ids':g,'pairs':E,'native_dim':S.shape[1],'absolute':audit(S,C,F,y,E,cells,a,b,False),'delta':audit(S,C,F,y,E,cells,a,b,True),'protocol':{'splits':'Exact 12b loader, absolute seeded KFold, 11d endpoint-disjoint outer and inner cells. All transformations and metric fits train-only. No Transformer updates.','decoder':'Linear Ridge, top-PC square and interaction features, equal-dimensional random products, degree-2 polynomial and RBF KRR. RDKit standardized, FTIR PCA24. Feature blocks train RMS normalized. Absolute kernel centered; observation Gram normalized by trace. Alpha and RBF gamma nested selected.','metric':'Relative distances fitted to normalized absolute property differences; fixed rank, epochs, learning rate and regularization toward initialization. Diagonal weights positive; LowRank pure linear projection; Residual/HighResidual/Quadratic/Nonlinear append learned block to native representation (not preserved distance ranking after normalization). RandomNonlinear untrained identical initialization; ShuffledNonlinear trained on permuted node property only for metric, decoder true labels. PLS low-rank orthonormalized span with numeric guard and fallback.','delta':'Node kernel difference cancels intercept and is antisymmetric. AllPairs supervision uses all pair differences among SAME train endpoints, not a full cross-task transfer experiment.','interaction':'One cross-product added to square baseline, same nested-selected alpha, compared on same available support. Fold-local PC rank not shared axis. Exploratory, no test-selected features.','geometry':'Held-out within-cell Spearman weighted by pair count among valid cells, CKA and nearest train gap descriptive. Repeated edges not independent.','uncertainty':'Fixed OOF paired group bootstrap or endpoint multiplicity products; pooled seed-averaged loss gain with exploratory unadjusted intervals, no refit.','limits':'Small reused cohort. No proof of absent information or identifiable disentanglement; no chemical attribution, external validation or FTIR causality. Metric hyperparameters fixed and not optimized; same linear and RBF probes. No saved model weights.'}}
        payload=json.dumps(b.plain(r),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')
        if len(payload)>=10_000_000:raise ValueError(f'JSON {len(payload)} exceeds 10 MB; reduce seeds')
        png=out/(STAGE+'.png');js=out/(STAGE+'.json');plot(r,png,a);js.write_bytes(payload);print(f'[done] {png}\n[done] {js} ({len(payload)/1e6:.3f} MB)',flush=True)
if __name__=='__main__':main()
