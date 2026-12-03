#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Restarted Stage 20c: relative native-grid spectral geometry, not CO2 prediction.
Requires the restarted 20b script and its existing 19-series dependencies.
--self-test uses synthetic data; --check-inputs validates actual 20a/20b JSON only.
"""
import argparse, hashlib, importlib.util, json, os, sys, time, warnings
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
STEM='4_latent_20c_pairwise_structural_spectral_similarity'
BNAME='4_latent_20b_raw_spectral_feature_backmapping'
ANAME='4_latent_20a_raw_ftir_feature_extraction_audit'
P='local_strict'; A='als_strict'
FOCUS=('1120-1200','1740-1800','3200-3400')
SHOW=('area','centroid','effective_width','rms_width','quantile_width_10_90','skewness','peak_height','prominence','fwhm_isolated','fwhm_apparent')
KS=(1,3,5,10)

def imp(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def parse():
    pre=argparse.ArgumentParser(add_help=False);pre.add_argument('--threads',type=int,default=4);pre.add_argument('--self-test',action='store_true');pre.add_argument('--check-inputs',action='store_true');pre.add_argument('--reference-20b');pre.add_argument('--reference-19i');z,_=pre.parse_known_args()
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]=str(z.threads)
    b=imp(Path(z.reference_20b or ROOT/(BNAME+'.py')),'native20b_for_20c');b.imports()
    h=None
    if z.self_test or z.check_inputs:
        p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=4);p.add_argument('--self-test',action='store_true');p.add_argument('--check-inputs',action='store_true');p.add_argument('--bootstrap',type=int,default=50)
        p.add_argument('--out-dir',type=Path)
    else:
        h=b.imp(Path(z.reference_19i or ROOT/'4_latent_19i_chain_recoverable_residual_audit.py'),'native19i_for_20c');p=h.parser();p.add_argument('--check-inputs',action='store_true')
    for key in ('reference-20b','reference-19i','reference-20a-json','reference-20b-json','dataset'):p.add_argument('--'+key)
    p.add_argument('--permutations',type=int,default=999);p.add_argument('--min-items',type=int,default=25);p.add_argument('--min-train',type=int,default=15);p.add_argument('--alpha',type=float,default=.1);p.add_argument('--rff-dim',type=int,default=128);p.add_argument('--dpi',type=int,default=600)
    a=p.parse_args()
    if min(a.threads,a.bootstrap,a.permutations,a.min_items,a.min_train,a.rff_dim,a.dpi)<1 or a.alpha<=0:p.error('Invalid parameters')
    if h and (a.bundle or a.skip_reference_check or a.allow_generated_splits or a.allow_other_cohort or a.preprocess!='raw' or 'canonical' in a.protocols):p.error('Exact Stage 19 cohort and splits required')
    return a,b,h

def imports():
    global np,cdist,rankdata,solve,plt,tqdm,threadpool_limits
    import numpy as np
    from scipy.spatial.distance import cdist
    from scipy.stats import rankdata
    from scipy.linalg import solve
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tqdm import tqdm
    from threadpoolctl import threadpool_limits

def finite(v):return float(v) if np.isfinite(v) else None

def unit(v):
    z=np.asarray(v,float)-np.mean(v);n=np.linalg.norm(z);return z/n if n>1e-12 else np.zeros_like(z)

def ranks(v):return unit(rankdata(v))

def distances(b,data,tr,te):
    D={};E={};Z={}
    for name,X in data.items():
        if name=='Morgan':
            x=X[tr];z=X[te];t=x@x.T;q=z@x.T
            D[name]=1-t/np.maximum(x.sum(1)[:,None]+x.sum(1)[None,:]-t,1e-12)
            E[name]=1-q/np.maximum(z.sum(1)[:,None]+x.sum(1)[None,:]-q,1e-12)
            np.fill_diagonal(D[name],0)
        else:
            x,z,_,_=b.prep(X,tr,te);D[name]=cdist(x,x,'euclidean');E[name]=cdist(z,x,'euclidean');Z[name]=(x,z)
    return D,E,Z

def rsa(b,data,Y,ids,a,seed):
    # Descriptive full-cohort geometry. Permute whole Item labels, not edges.
    n=len(ids);ij=np.triu_indices(n,1);D,_,_=distances(b,data,ids,ids)
    names=list(D);X=np.column_stack([ranks(D[k][ij]) for k in names]);out=[]
    rng=np.random.default_rng(seed);perms=np.asarray([rng.permutation(n) for _ in range(a.permutations)])
    for y in Y[ids].T:
        if np.std(y)<=1e-12:out.append({'status':'constant target'});continue
        dy=abs(y[:,None]-y[None,:]);R=rankdata(dy[ij]);R=unit(R);rho=R@X
        # Rank matrix is symmetric; the multiset of upper-triangle ranks is permutation invariant.
        M=np.zeros((n,n));M[ij]=R;M[(ij[1],ij[0])]=R
        exceed=np.zeros(len(names),int)
        for s in range(0,len(perms),64):
            p=perms[s:s+64];null=M[p[:,ij[0]],p[:,ij[1]]]@X;exceed+=(abs(null)>=abs(rho)[None,:]-1e-12).sum(0)
        vals={k:{'rho':finite(rho[i]) if np.linalg.norm(X[:,i])>0 else None,'p_item_permutation':float((exceed[i]+1)/(a.permutations+1)) if np.linalg.norm(X[:,i])>0 else None} for i,k in enumerate(names)}
        out.append({'status':'ok','n':n,'n_pairs':len(ij[0]),'views':vals})
    return out

def partial_rsa(b,data,Y,ids):
    # Conditional descriptive rank correlation only; not a conditional permutation p-value.
    n=len(ids);ij=np.triu_indices(n,1);D,_,_=distances(b,{k:data[k] for k in ('RDKit','FG','Morgan','Chain')},ids,ids)
    C=np.column_stack([np.ones(len(ij[0])),*[ranks(D[k][ij]) for k in ('RDKit','FG','Morgan')]])
    x=ranks(D['Chain'][ij]);xr=x-C@np.linalg.lstsq(C,x,rcond=None)[0];out=[]
    # Predeclared top 25% Morgan-similar pairs; ties may yield >25%.
    m=D['Morgan'][ij];near=m<=np.quantile(m,.25)
    for y in Y[ids].T:
        v=abs(y[ij[0]]-y[ij[1]]);r=ranks(v);yr=r-C@np.linalg.lstsq(C,r,rcond=None)[0]
        def cor(x,y):return finite(unit(x)@unit(y)) if np.std(x)>1e-12 and np.std(y)>1e-12 else None
        out.append({'n':n,'n_pairs':len(v),'partial_rho':cor(xr,yr),'morgan_near_n_pairs':int(near.sum()),'morgan_near_rho':cor(rankdata(D['Chain'][ij][near]),rankdata(v[near]))})
    return out

def ridge_design(x,z,y,alpha,n_item,center=False):
    # Fixed regularization relative to number of pair observations / independent training Items.
    # No intercept for antisymmetric signed differences; intercept for magnitude model.
    mu=x.mean(0) if center else np.zeros(x.shape[1]);ym=y.mean(0) if center else np.zeros(y.shape[1]);x=x-mu;z=z-mu
    scale=np.sqrt(np.mean(np.sum(x*x,axis=1)))
    if scale<=1e-12 or not x.shape[1]:return np.broadcast_to(ym,(len(z),y.shape[1])).copy()
    x=x/scale;z=z/scale;pen=alpha*len(x)/max(n_item,1)
    if x.shape[1]<=len(x):w=solve(x.T@x+pen*np.eye(x.shape[1]),x.T@(y-ym),assume_a='pos',check_finite=False);return z@w+ym
    w=solve(x@x.T+pen*np.eye(len(x)),y-ym,assume_a='pos',check_finite=False);return z@x.T@w+ym

def pair_rff(x,z,D,a,seed):
    # Odd random Fourier basis: f(-delta)=-f(delta), f(0)=0.
    v=D[np.triu_indices(len(D),1)]**2;v=v[v>1e-12]
    if not len(v) or not x.shape[1]:return np.zeros((len(x),1)),np.zeros((len(z),1))
    W=np.random.default_rng(seed).normal(size=(x.shape[1],a.rff_dim))*np.sqrt(2/np.median(v))
    return np.sin(x@W),np.sin(z@W)

def pair_metrics(Y,rec,a,seed):
    # Aggregate repeated held-out edges; bootstrap endpoint Items, NOT individual edges.
    ii=np.concatenate([r[0] for r in rec]);jj=np.concatenate([r[1] for r in rec]);truth=Y[ii]-Y[jj];n=len(Y);pairs=np.unique(ii*n+jj);pi,pj=pairs//n,pairs%n;inv=np.searchsorted(pairs,ii*n+jj)
    rng=np.random.default_rng(seed);observed=np.unique(np.r_[ii,jj]);weights=rng.multinomial(len(observed),np.full(len(observed),1/len(observed)),size=a.bootstrap);lookup=np.zeros((a.bootstrap,n),np.int16);lookup[:,observed]=weights;W=lookup[:,pi]*lookup[:,pj]
    # Symmetric signed R², denominator about zero (both orientations implied).
    def agg(v):
        o=np.zeros((len(pairs),v.shape[1]));np.add.at(o,inv,v);return o
    den=agg(truth**2);D=W@den;D=np.where(D>1e-14,D,np.nan);total=den.sum(0);total=np.where(total>1e-14,total,np.nan)
    models=list(rec[0][2]);errs={};metrics={}
    for k in models:
        pred=np.concatenate([r[2][k] for r in rec]);err=agg((pred-truth)**2);errs[k]=err;metrics[k]=1-err.sum(0)/total
    out=[]
    for j in range(Y.shape[1]):
        q={'n_test_pair_occurrences':len(ii),'n_unique_test_pairs':len(pairs),'n_test_endpoints':len(observed),'r2_zero_centered':{k:finite(v[j]) for k,v in metrics.items()},'rmse':{k:finite(np.sqrt(v[:,j].sum()/len(ii))) for k,v in errs.items()}}
        contrasts={}
        for label,ref,new in [('direct_vs_absolute_rbf','Absolute/RBF','Delta/odd-RFF'),('direct_linear_vs_absolute_linear','Absolute/Linear','Delta/Linear'),('direct_vs_zero','Zero','Delta/odd-RFF')]:
            diff=errs[ref][:,j]-errs[new][:,j];v=(W@diff)/D[:,j];v=v[np.isfinite(v)];contrasts[label]={'delta_r2':finite(diff.sum()/total[j]),'ci95':np.quantile(v,[.025,.975]).tolist() if len(v) else [None,None]}
        q['contrasts']=contrasts;out.append(q)
    return out

def magnitude_metrics(Y,rec,a,seed):
    ii=np.concatenate([r[0] for r in rec]);jj=np.concatenate([r[1] for r in rec]);truth=abs(Y[ii]-Y[jj]);n=len(Y);pairs=np.unique(ii*n+jj);pi,pj=pairs//n,pairs%n;inv=np.searchsorted(pairs,ii*n+jj);obs=np.unique(np.r_[ii,jj]);rng=np.random.default_rng(seed);ww=np.zeros((a.bootstrap,n),np.int16);ww[:,obs]=rng.multinomial(len(obs),np.full(len(obs),1/len(obs)),size=a.bootstrap);W=ww[:,pi]*ww[:,pj]
    errs={};preds={}
    for k in rec[0][2]:
        pred=np.concatenate([r[2][k] for r in rec]);e=np.zeros((len(pairs),Y.shape[1]));np.add.at(e,inv,(pred-truth)**2);errs[k]=e
    den=errs['Train mean'];base=errs['2D+mask'];new=errs['2D+mask+Chain'];cap=errs['2D+mask+capacity'];out=[]
    for j in range(Y.shape[1]):
        d=den[:,j].sum();D=W@den[:,j];D=np.where(D>1e-14,D,np.nan);r={'n_test_pair_occurrences':len(ii),'n_unique_test_pairs':len(pairs),'skill_vs_train_mean':{k:finite(1-v[:,j].sum()/d) if d>1e-14 else None for k,v in errs.items()}}
        for label,ref in [('gain_vs_2D',base),('gain_vs_capacity',cap)]:
            diff=ref[:,j]-new[:,j];v=(W@diff)/D;v=v[np.isfinite(v)];r[label]={'delta_skill':finite(diff.sum()/d) if d>1e-14 else None,'ci95':np.quantile(v,[.025,.975]).tolist() if len(v) else [None,None]}
        out.append(r)
    return out

def cv(b,data,Y,ids,splits,a,conditional=False):
    mask=np.zeros(len(Y),bool);mask[ids]=True;n=len(ids);p=len(Y[0]);rec=[];near={};fold_counts=[]
    # No test endpoint appears in train pairs. For kNN only, test anchors query TRAIN references.
    for seed,folds in splits:
        for fi,(tr,te) in enumerate(folds):
            tr=np.asarray(tr,int);te=np.asarray(te,int);tr=tr[mask[tr]];te=te[mask[te]]
            if not len(te):continue
            if np.intersect1d(tr,te).size:raise ValueError('Item leakage')
            if len(tr)<a.min_train:return [{'status':'insufficient training Items','n':n} for _ in range(p)]
            names=('RDKit','FG','Morgan','Chain') if conditional else tuple(k for k in ('Chain','RDKit','Polymer') if k in data)
            D,E,Z=distances(b,{k:data[k] for k in names},tr,te)
            absdiff=abs(Y[te,None,:]-Y[tr][None,:,:]);random=absdiff.mean(1)
            # Ties weighted uniformly by distance rank boundary, not arbitrary Item order.
            def knn_mean(d,k):
                k=min(k,len(tr));t=np.partition(d,k-1,axis=1)[:,k-1,None];lo=d<t;eq=d==t;w=lo+eq*((k-lo.sum(1))/np.maximum(eq.sum(1),1))[:,None];return np.einsum('ij,ijp->ip',w,absdiff)/k
            for name in names:
                for k in KS:
                    v=knn_mean(E[name],k);near.setdefault(name+'/'+str(k),[]).append((te,v,random))
            if conditional:
                # Chemistry-matched neighborhood: closest quartile by Morgan, then Chain.
                m=E['Morgan'];cut=np.partition(m,max(0,int(np.ceil(len(tr)*.25))-1),axis=1)[:,max(0,int(np.ceil(len(tr)*.25))-1),None];allowed=m<=cut
                rr=np.einsum('ij,ijp->ip',allowed,absdiff)/allowed.sum(1)[:,None]
                for k in KS:
                    vals=[]
                    for l in range(len(te)):
                        ix=np.flatnonzero(allowed[l]);d=E['Chain'][l,ix];kk=min(k,len(ix));t=np.partition(d,kk-1)[kk-1];lo=d<t;eq=d==t;w=lo+eq*(kk-lo.sum())/max(eq.sum(),1);vals.append(w@absdiff[l,ix]/kk)
                    near.setdefault('Chain within Morgan/'+str(k),[]).append((te,np.asarray(vals),rr))
            if len(te)<2:continue
            I,J=np.triu_indices(len(tr),1);U,V=np.triu_indices(len(te),1);ii,jj=te[U],te[V];sign=np.where(ii<jj,1.,-1.)[:,None];left=np.minimum(ii,jj);right=np.maximum(ii,jj);y=Y[tr[I]]-Y[tr[J]];fold_counts.append([int(seed),fi,len(tr),len(te),len(I),len(U)])
            if conditional:
                # Fit absolute spectral differences on pair distances, same endpoints and mask.
                testD,_,_=distances_from_train(b,data,tr,te,Z,names)
                M=[];N=[]
                for name in ('RDKit','FG','Morgan','Chain'):
                    d=D[name][I,J];e=testD[name][U,V];s=max(np.median(d[d>1e-12]) if (d>1e-12).any() else 1.,1e-12);M.append(np.clip(d/s,0,50));N.append(np.clip(e/s,0,50))
                # Missingness distances control: derived only from training-valid columns.
                _,_,mt,me=b.prep(data['Chain'],tr,te);M.append(cdist(mt,mt)[I,J]);N.append(cdist(me,me)[U,V]);M=np.column_stack(M);N=np.column_stack(N)
                base=[0,1,2,4];pred={'Train mean':np.broadcast_to(abs(y).mean(0),(len(U),p)).copy()}
                for label,cols in [('2D+mask',base),('2D+mask+Chain',base+[3]),('2D+mask+capacity',base)]:
                    x=M[:,cols];z=N[:,cols];features=np.c_[x,x*x];test=np.c_[z,z*z]
                    if label.endswith('capacity'):features=np.c_[features,x[:,0]**3,x[:,2]**3];test=np.c_[test,z[:,0]**3,z[:,2]**3]
                    # Normalize each column on training pairs to avoid dominance by mask scale.
                    sd=features.std(0);keep=sd>1e-10;features=features[:,keep]/sd[keep];test=test[:,keep]/sd[keep];pred[label]=np.maximum(0,ridge_design(features,test,abs(y),a.alpha,len(tr),True))
                rec.append((left,right,pred))
            else:
                x,z=Z['Chain'];dx=x[I]-x[J];dz=z[U]-z[V];ks=b.kernels(data['Chain'],tr,te);pred={'Zero':np.zeros((len(U),p))}
                for typ in ('Linear','RBF'):
                    v=b.predict(ks[typ],Y[tr],a.alpha);pred['Absolute/'+typ]=(v[U]-v[V])*sign
                pred['Delta/Linear']=ridge_design(dx,dz,y,a.alpha,len(tr))*sign
                r,s=pair_rff(dx,dz,D['Chain'],a,seed=20261201+int(seed)*17+fi);pred['Delta/odd-RFF']=ridge_design(r,s,y,a.alpha,len(tr))*sign
                # Also compare nonlinear signed difference for other structural views.
                for name in ('RDKit','Polymer'):
                    if name not in Z:continue
                    x,z=Z[name];r,s=pair_rff(x[I]-x[J],z[U]-z[V],D[name],a,20261201+int(seed)*17+fi);pred[name+'/Delta/odd-RFF']=ridge_design(r,s,y,a.alpha,len(tr))*sign
                rec.append((left,right,pred))
    if not rec:return [{'status':'no held-out pairs','n':n} for _ in range(p)]
    out=magnitude_metrics(Y,rec,a,431) if conditional else pair_metrics(Y,rec,a,431)
    for j,r in enumerate(out):
        r.update(status='ok',n=n,fold_counts=fold_counts);r['neighbors']={}
        for name,records in near.items():
            # Average within test anchor across repeats, then equal weight Items.
            nn=np.zeros(n if False else len(Y));rr=nn.copy();cnt=nn.copy()
            for te,v,rand in records:np.add.at(nn,te,v[:,j]);np.add.at(rr,te,rand[:,j]);np.add.at(cnt,te,1)
            valid=cnt>0;v=nn[valid]/cnt[valid];ref=rr[valid]/cnt[valid];den=ref.mean();rng=np.random.default_rng(444);boot=rng.integers(0,len(v),(a.bootstrap,len(v)));dd=ref[boot].mean(1);ok=dd>1e-14;rat=1-v[boot].mean(1)[ok]/dd[ok]
            r['neighbors'][name]={'n_anchors':len(v),'mean_abs_delta':finite(v.mean()),'random_expected_abs_delta':finite(den),'reduction':finite(1-v.mean()/den) if den>1e-14 else None,'ci95_anchor_bootstrap':np.quantile(rat,[.025,.975]).tolist() if len(rat) else [None,None]}
    return out

def distances_from_train(b,data,tr,te,Z,names):
    D={}
    for k in names:
        if k=='Morgan':
            z=data[k][te];t=z@z.T;D[k]=1-t/np.maximum(z.sum(1)[:,None]+z.sum(1)[None,:]-t,1e-12);np.fill_diagonal(D[k],0)
        else:D[k]=cdist(Z[k][1],Z[k][1])
    return D,None,None


def group_targets(T,b,valid,paired=False):
    groups=defaultdict(list)
    for i,w in enumerate(b.WINDOWS):
        for j,f in enumerate(b.FEATURES):
            y=T[P][:,i,j];z=T[A][:,i,j];m=valid&np.isfinite(y)
            if paired:m &= np.isfinite(z)
            groups[m.tobytes()].append((w+'/'+f,y,z,m))
    return groups

def analyze(b,data,T,sets,valid,a):
    result={'geometry':{},'conditional_geometry':{},'protocols':{p:{'primary':{},'baseline_sensitivity':{},'conditional':{}} for p in sets}}
    # Full views RSA excludes invalid Morgan separately; all other views use full observed cohort.
    views={k:v for k,v in data.items() if k not in ('FG','Morgan')};n=len(valid);allvalid=np.ones(n,bool)
    for paired in (False,True):
        groups=group_targets(T,b,allvalid,paired)
        for tasks in tqdm(groups.values(),desc='Matched ALS' if paired else 'Primary pairwise',unit='cohort'):
            ids=np.flatnonzero(tasks[0][3]);labels=[r[0] for r in tasks];Y=np.column_stack([r[1] for r in tasks]+([r[2] for r in tasks] if paired else []));l=len(labels)
            if len(ids)<a.min_items:continue
            G=rsa(b,views,Y,ids,a,711)
            for j,k in enumerate(labels):
                if paired:result['geometry'][k]['matched_baseline']={P:G[j],A:G[j+l]}
                else:result['geometry'][k]={P:G[j]}
            for name,sp in sets.items():
                R=cv(b,data,Y,ids,sp,a)
                for j,k in enumerate(labels):
                    if paired:result['protocols'][name]['baseline_sensitivity'][k]={P:R[j],A:R[j+l]}
                    else:result['protocols'][name]['primary'][k]=R[j]
    for tasks in tqdm(group_targets(T,b,valid).values(),desc='Strong 2D matched cohorts',unit='cohort'):
        ids=np.flatnonzero(tasks[0][3]);labels=[r[0] for r in tasks];Y=np.column_stack([r[1] for r in tasks]);
        if len(ids)<a.min_items:continue
        G=partial_rsa(b,data,Y,ids);R=rsa(b,{k:data[k] for k in ('RDKit','FG','Morgan','Chain')},Y,ids,a,711)
        for j,k in enumerate(labels):result['conditional_geometry'][k]={**G[j],'matched_views':R[j]}
        for name,sp in sets.items():
            C=cv(b,data,Y,ids,sp,a,True)
            for j,k in enumerate(labels):result['protocols'][name]['conditional'][k]=C[j]
    # BH across all primary window x feature x view tests; conditional descriptive ranks have no p-values.
    refs=[d for r in result['geometry'].values() for d in r[P].get('views',{}).values() if d['p_item_permutation'] is not None];pv=np.array([r['p_item_permutation'] for r in refs]);order=np.argsort(pv)
    if len(pv):
        q=np.minimum.accumulate((pv[order]*len(pv)/np.arange(1,len(pv)+1))[::-1])[::-1]
        for ix,v in zip(order,q):refs[ix]['q_BH_exploratory']=float(min(v,1))
    return result


def draw(b,r,ref,a,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
    fig,ax=plt.subplots(2,3,figsize=(17,9.5),layout='constrained');ax=ax.ravel();pr='fresh' if 'fresh' in r['protocols'] else next(iter(r['protocols']));q=r['protocols'][pr];keys=[w+'/'+f for w in FOCUS for f in ('centroid','effective_width','skewness','peak_height','fwhm_isolated')];fs=SHOW
    def num(v):return np.nan if v is None else v
    def rho(k,view,arm=P):return num(r['geometry'].get(k,{}).get(arm,{}).get('views',{}).get(view,{}).get('rho'))
    def heat(aa,M,rows,cols,title):
        M=np.asarray(M,float);im=aa.imshow(np.ma.masked_invalid(M),aspect='auto',cmap='RdBu_r',vmin=-.7,vmax=.7);aa.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(len(rows)),yticklabels=rows,title=title);plt.setp(aa.get_xticklabels(),rotation=42,ha='right')
        for i,j in np.ndindex(M.shape):
            v=M[i,j];aa.text(j,i,'–' if not np.isfinite(v) else f'{v:.2f}',ha='center',va='center',fontsize=7,color='white' if abs(v)>.45 else '#222')
        fig.colorbar(im,ax=aa,shrink=.72)
    heat(ax[0],[[rho(w+'/'+f,'Chain') for f in fs] for w in b.WINDOWS],b.WINDOWS,[b.LABEL[f] for f in fs],'a | Chain–FTIR distance rank correlation')
    views=['RDKit','Polymer','Chain','N3','N5','Geometry','Contacts','Topology'];heat(ax[1],[[rho('1740-1800/'+f,k) for f in fs] for k in views],views,[b.LABEL[f] for f in fs],'b | Carbonyl-window structural views')
    colors=['#4779a9','#29877e','#c57d57'];aa=ax[2];xx=np.arange(len(keys));bw=.25
    for i,view in enumerate(('RDKit','Polymer','Chain')):
        aa.bar(xx+(i-1)*bw,[num(q['primary'].get(k,{}).get('neighbors',{}).get(view+'/5',{}).get('reduction')) for k in keys],bw,label=view,color=colors[i])
    aa.set(title='c | 5-NN spectral difference reduction',ylabel='1 − MAE / random MAE',xticks=xx,xticklabels=[k[:4]+' '+b.LABEL[k.split('/')[1]] for k in keys]);plt.setp(aa.get_xticklabels(),rotation=55,ha='right');aa.axhline(0,color='.5',lw=.8);aa.legend(fontsize=8)
    aa=ax[3]
    for i,m in enumerate(('Absolute/RBF','Delta/Linear','Delta/odd-RFF')):
        aa.bar(xx+(i-1)*bw,[num(q['primary'].get(k,{}).get('r2_zero_centered',{}).get(m)) for k in keys],bw,label=m,color=colors[i])
    aa.set(title='d | Signed Δ: both endpoints held out',ylabel='Pairwise R² (zero baseline)',xticks=xx,xticklabels=[k[:4]+' '+b.LABEL[k.split('/')[1]] for k in keys]);plt.setp(aa.get_xticklabels(),rotation=55,ha='right');aa.axhline(0,color='.5',lw=.8);aa.legend(fontsize=8)
    aa=ax[4]
    for i,(name,v) in enumerate(r['protocols'].items()):
        first=True
        for j,k in enumerate(keys):
            d=v['conditional'].get(k,{}).get('gain_vs_2D',{});x=d.get('delta_skill');ci=d.get('ci95',[None,None]);y=j+(i-(len(r['protocols'])-1)/2)*.2
            if x is None or ci[0] is None:continue
            aa.hlines(y,*ci,color=colors[i%3]);aa.scatter(x,y,s=16,color=colors[i%3],label=name if first else None);first=False
    aa.axvline(0,color='.5',ls='--');aa.set(title='e | Conditional magnitude prediction gain',xlabel='Δ skill vs strong 2D + mask (95% CI)',yticks=range(len(keys)),yticklabels=[k[:4]+' '+b.LABEL[k.split('/')[1]] for k in keys]);aa.invert_yaxis();aa.legend(fontsize=8) if aa.get_legend_handles_labels()[0] else None
    aa=ax[5];fs2=('centroid','effective_width','skewness','peak_height','fwhm_isolated');M=[]
    for w in FOCUS:
        for arm in (P,A):
            row=[]
            for f in fs2:
                t=r['geometry'].get(w+'/'+f,{}).get('matched_baseline',{}).get(arm,{});row.append(num(t.get('views',{}).get('Chain',{}).get('rho')))
            M.append(row)
    heat(aa,M,[w+' '+('Local' if arm==P else 'ALS') for w in FOCUS for arm in (P,A)],[b.LABEL[f] for f in fs2],'f | Matched baseline sensitivity (RSA)')
    fig.suptitle('4_latent_20c | Pairwise structural–spectral similarity & Δ-learning\nNative-grid descriptors · '+pr+' CV · Strict Local primary · no CO₂ prediction',fontsize=16,fontweight='bold');fig.savefig(path,dpi=a.dpi,facecolor='white');plt.close(fig)


def read_targets(a,b):
    src=Path(a.reference_20a_json or ROOT/'4_latent_20a_outputs'/(ANAME+'.json'));p20=Path(a.reference_20b_json or ROOT/'4_latent_20b_outputs'/(BNAME+'.json'));j=b.load_json(src);old=b.load_json(p20)
    if old['revision']!='native-v2-backmapping' or old['reference_hashes']['20a_json']!=b.digest(src):raise ValueError('20b reference does not match native 20a JSON')
    ids=list(map(str,old['cohort']['item_ids']));T,c=b.native_targets(j,ids)
    if not np.array_equal((c[P]>0).sum(0),old['coverage'][P]):raise ValueError('20b feature coverage mismatch')
    return src,p20,j,old,ids,T,c

def selftest(a,b):
    from sklearn.model_selection import KFold
    import tempfile
    rng=np.random.default_rng(17);n=40;x=rng.normal(size=(n,4));y=2*x[:,0]+.05*rng.normal(size=n);z=rng.normal(size=(n,3));data={'Chain':x,'RDKit':z,'Polymer':z,'FG':z,'Morgan':(rng.random((n,24))>.7).astype(float),'N3':x[:,:2]};T={P:np.broadcast_to(y[:,None,None],(n,6,15)).copy(),A:np.broadcast_to(y[:,None,None],(n,6,15)).copy()};T[A][:3]=np.nan;T[P][3:5]=np.nan;sets={'fresh':[(1,list(KFold(4,shuffle=True,random_state=1).split(y)))]};a.permutations=min(a.permutations,31);a.rff_dim=min(a.rff_dim,32)
    r=analyze(b,data,T,sets,np.ones(n,bool),a);k='1740-1800/centroid';v=r['protocols']['fresh']['primary'][k];assert v['n']==38 and v['r2_zero_centered']['Delta/Linear']>.85;assert r['protocols']['fresh']['baseline_sensitivity'][k][P]['n']==35;assert r['geometry'][k][P]['views']['Chain']['rho']>0
    with tempfile.TemporaryDirectory() as td:draw(b,r,{},a,Path(td)/'test.png');json.dumps(r,allow_nan=False)
    print('SELF-TEST PASSED: disjoint endpoints, missing target intersection, known linear delta, serialization and plotting')

def main():
    a,b,h=parse();imports();start=time.time()
    with threadpool_limits(limits=a.threads):
        if a.self_test:return selftest(a,b)
        src,p20,j,old,ids,T,c=read_targets(a,b)
        if a.check_inputs:print('INPUT CHECK PASSED:',len(ids),'Items;',T[P].shape,'; primary coverage agrees with 20b');return
        dpi=a.dpi;perms=a.permutations;h.args=a;d,masks=h.load_native();a.dpi=dpi;a.permutations=perms
        ref=Path(a.reference_19h_json or ROOT/'4_latent_19h_outputs'/'4_latent_19h_overfitting_audit_and_ftir_landscape.json');r19=b.load_json(ref);b.validate_reference(d,r19,a)
        if old['reference_hashes']['19h_json']!=b.digest(ref) or j['source']['reference_sha256']!=b.digest(ref) or j['source']['graphs_sha256']!=r19['source']['graphs_sha256']:raise ValueError('Historical reference mismatch')
        if ids!=d['item_ids'].tolist():raise ValueError('Item order mismatch')
        X=d['native_blocks'];data={'RDKit':np.asarray(X['RDKit'],float),'Polymer':np.asarray(X['Polymer'],float)}
        for k,idx in old['chain_groups'].items():data[k]=np.asarray(X['Chain'][:,np.asarray(idx,int)],float)
        if not np.array_equal(old['chain_groups']['Chain'],np.flatnonzero(masks['N3+N5'])):raise ValueError('Chain mask mismatch')
        ds=Path(a.dataset or Path(d['native_source']['Bath_root'])/'data'/'bath1709'/'Dataset.csv');
        if b.digest(ds)!=d['native_source']['Dataset_sha256']:raise ValueError('Dataset hash differs from 19h')
        data['FG'],data['Morgan'],valid,smarts=b.chemistry(ds,ids)
        if not np.array_equal(valid,old['cohort']['valid_chemistry']):raise ValueError('Chemistry validity mismatch')
        print('Primary cohort:',len(ids),'Items; valid chemistry:',valid.sum(),'; views:',list(data),flush=True)
        sets={k:d['native_sets'][k] for k in a.protocols};r=analyze(b,data,T,sets,valid,a)
    # Stage 19 and 20b references are saved for narrative comparison, not fit or used as model inputs.
    ref_summary={'19h':old['historical_19h_reference'],'19i':old['stored_19i_property_substitution'],'20b':{p:{k:{'absolute_chain_r2':old['protocols'][p]['primary'][k+'/'+P].get('arms',{}).get(P,{}).get('r2',{}).get('Chain/RBF'),'matched_grid_r2':(old['protocols'][p]['primary'][k+'/'+P].get('matched_grid_intensity') or {}).get('mean_wavenumber_r2')} for k in r['geometry']} for p in sets}}
    report={'experiment':STEM,'revision':'native-v2-pairwise','parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'reference_hashes':{'20a':b.digest(src),'20b':b.digest(p20),'19h':b.digest(ref),'Dataset':b.digest(ds)},'cohort':{'item_ids':ids,'valid_chemistry':valid.tolist()},'windows':b.WINDOWS,'features':b.FEATURES,'chain_groups':old['chain_groups'],'reference_comparison_descriptive_only':ref_summary,**r,'elapsed_seconds':time.time()-start,'notes':['No CO2 target regression; target selects inherited cohort only. Native-grid descriptors are Item means. Missing spectral targets never imputed. Primary Local strict; ALS sensitivity uses common observed Items, not independent cohorts.','RSA uses full observed cohort and is descriptive, not an out-of-sample metric. Item-label permutations preserve pair dependence under exchangeability; not guaranteed for chemically clustered Items. BH values exploratory under dependent tests. Conditional partial RSA descriptive only.','Signed pair delta: train pairs both training endpoints, test pairs both held-out endpoints. Odd random Fourier basis guarantees reversal symmetry. Pair R2 denominator sum of squared signed differences (zero baseline; both orientations implicit). Repeated test edges weighted by occurrence. Endpoint multinomial bootstrap on fixed OOF predictions is nominal, not model-refit inference.','Absolute difference baseline uses fold-local 20b kernel mapping; direct Linear has same linear hypothesis class, regularization may differ. Odd-RFF is a fixed approximation, not exhaustive nonlinear delta learning. No OOF hyperparameter selection.','kNN queries held-out anchors against training references; equal anchor weighting and random expected absolute difference from same training pool. Chemistry-matched neighbors use nearest Morgan quartile and same-pool random reference. Anchor bootstrap intervals nominal; shared training neighbors create dependence.','Conditional magnitude task predicts |delta FTIR| using train-pair RDKit/FG/Morgan distances and Chain missingness distance, then adds Chain distance. Capacity control adds two cubic 2D terms. Skill denominator is squared error of training-fold mean magnitude predictor. Positive gain may occur with poor absolute skill. Partial RSA or conditional gain does not establish 3D causality.','90 tasks; no target imputation. Pair counts are not independent sample sizes. Historical 19h/19i and 20b metrics not directly equivalent to pair metrics. No property prediction.']}
    # Keep fold metadata once per cohort instead of repeating it for every descriptor.
    foldmeta={}
    for protocol,blocks in r['protocols'].items():
        for block,rows in blocks.items():
            for k,v in rows.items():
                for row in (v.values() if block=='baseline_sensitivity' else [v]):
                    if 'fold_counts' in row:
                        f=row.pop('fold_counts');token=hashlib.sha256(json.dumps(f).encode()).hexdigest()[:16];foldmeta[token]=f;row['fold_counts_ref']=token
    report['fold_counts_table']=foldmeta
    dest=Path(a.out_dir or ROOT/'4_latent_20c_outputs');dest.mkdir(parents=True,exist_ok=True);png=dest/(STEM+'.png');js=dest/(STEM+'.json');draw(b,r,ref_summary,a,png);payload=json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf8')
    if len(payload)+png.stat().st_size>10_000_000:raise ValueError('Output exceeds 10 MB; no JSON written. Reduce output detail.')
    js.write_bytes(payload);print('PNG:',png,'\nJSON:',js,flush=True)
if __name__=='__main__':main()
