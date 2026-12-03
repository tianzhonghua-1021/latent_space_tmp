#!/usr/bin/env python3
"""4_latent_12d | Mechanistic audit of negative multimodal transfer.

C=RDKit, S=frozen pretrained polymer Transformer, F=experimental FTIR.
The study distinguishes chemical recoverability from *conditional* CO2 utility,
regularization competition, kernel geometry, redundant dimensions and spectral
inconsistency proxies. Not a claim of causal identification.

Requirements: same directory as 4_latent_12b_variance_property_relevance_audit.py
and 4_latent_11d_matched_polymer_property_delta_learning.py, plus historical
11c/11d JSON and the original pretrained checkpoint loader for real runs.
Outputs exactly one PNG and one JSON (hard limit <10 MB).
"""
from __future__ import annotations
import argparse, json, sys, importlib.util, math, warnings, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_12d_mechanistic_negative_transfer_audit'
UP='4_latent_12b_variance_property_relevance_audit'
ALPHA=(.03,.3,3.,30.)
GAMMA=(.5,2.)
WEIGHTS=(0.,.1,.25,.5,.75,1.)
RWEIGHTS=(0.,.1,.5,1.,3.)
EPS=1e-12
COL=('#4e7fa3','#228676','#bb8852','#8f75a3','#a9a9ac')
RFEATS=('C','S','F','C+S','C+F','C+S+F','C+Sshared','C+Sprivate',
        'C+Fshared','C+Fprivate','C+Shat','C+Sres','C+Fhat','C+Fres',
        'C+Sres+Fres','C+Srepeat','C+Sgaussian','C+Spermuted')
KFEATS=('C','S','F','C+S','C+F','C+S+F','C+Sshared','C+Sprivate',
        'C+Fshared','C+Fprivate','C+Sres','C+Fres')
GAIN_PAIRS=(('R:C+S','R:C'),('R:C+F','R:C'),('R:C+S+F','R:C'),
            ('R:C+Sshared','R:C'),('R:C+Sprivate','R:C'),
            ('R:C+Shat','R:C'),('R:C+Sres','R:C'),('R:C+Fhat','R:C'),
            ('R:C+Fres','R:C'),('R:C+Srepeat','R:C'),('R:C+Sgaussian','R:C'),
            ('K:C+S','K:C'),('K:C+F','K:C'),('K:C+S+F','K:C'),
            ('BK:CS','K:C'),('BK:CF','K:C'),('BK:CSF','K:C'),
            ('BR:CS','R:C'),('BR:CF','R:C'),('BR:CSF','R:C'),
            ('EC:Sres','R:C'),('EC:Fres','R:C'),('EC:Both','R:C'))

def args():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','reference-11c','reference-11d','input-dir','checkpoint','audit-json','output-dir'):
        p.add_argument('--'+name)
    p.add_argument('--target',choices=['CO2'],default='CO2')
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026])
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--s-dim',type=int,default=32)
    p.add_argument('--f-dim',type=int,default=24)
    p.add_argument('--shared-rank',type=int,default=4)
    p.add_argument('--map-alpha',type=float,default=3.)
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--dpi',type=int,default=280)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    a.cached_geometry=False;a.grade_a_only=False
    if min(a.folds,a.inner_folds,a.threads,a.bootstrap,a.dpi,a.s_dim,a.f_dim,a.shared_rank)<1 or a.folds<3 or a.inner_folds<2 or a.shared_rank>=min(a.s_dim,a.f_dim) or a.map_alpha<=0:
        p.error('Bad CV/rank/scale configuration')
    if len(set(a.seeds))!=len(a.seeds):p.error('Seeds must be distinct')
    return a

def get_module(path,name):
    if not path.is_file():raise FileNotFoundError(f'Missing project dependency: {path}')
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def plain(v):
    if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
    if isinstance(v,np.ndarray):return plain(v.tolist())
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    if isinstance(v,np.generic):return plain(v.item())
    if isinstance(v,float):return round(v,8) if np.isfinite(v) else None
    return v

def normalize_block(x,z):
    mu=x.mean(0);x=x-mu;z=z-mu
    scale=max(float(np.sqrt(np.mean(np.sum(x*x,axis=1)))),1e-9)
    return x/scale,z/scale

def pca_train(x,z,k):
    mu=x.mean(0);u,s,vt=np.linalg.svd(x-mu,full_matrices=False)
    r=max(1,min(int(k),int(np.sum(s>max(float(s[0])*1e-7,1e-10)))))
    return (x-mu)@vt[:r].T,(z-mu)@vt[:r].T

def solve_ridge(x,y,al):
    # Dual when there are more targets/features than samples; fixed intercept
    xx=np.asarray(x,float);yy=np.asarray(y,float)
    mu=yy.mean(0);Y=yy-mu
    if xx.shape[1]>xx.shape[0]:
        coef=xx.T@np.linalg.solve(xx@xx.T+al*np.eye(len(xx)),Y)
    else:coef=np.linalg.solve(xx.T@xx+al*np.eye(xx.shape[1]),xx.T@Y)
    return coef,mu

def apply_ridge(x,z,y,al):
    xt,zt=normalize_block(x,z);co,mu=solve_ridge(xt,y,al)
    return zt@co+mu

def map_train_predict(x,z,t,alpha,seed,inner=3):
    # Cross-fit the *training nodes* of a representation mapper so residual
    # features are not artificially small on train relative to test.
    x=np.asarray(x);n=len(x);k=min(inner,n//3)
    if k<2:raise ValueError('Insufficient nodes for mapper cross-fitting')
    pred=np.empty_like(t,float)
    for it,iv in KFold(k,shuffle=True,random_state=int(seed%2147483647)).split(x):
        pred[iv]=apply_ridge(x[it],x[iv],t[it],alpha)
    val=apply_ridge(x,z,t,alpha)
    return pred,val

def regcca(s,f,r,lam=.25):
    s=s-s.mean(0);f=f-f.mean(0);n=len(s)
    def invsqrt(A):
        d,U=eigh(A,check_finite=False);return (U*(np.maximum(d,1e-9)**-.5))@U.T
    As=invsqrt(s.T@s/n+lam*np.eye(s.shape[1]))
    Af=invsqrt(f.T@f/n+lam*np.eye(f.shape[1]))
    u,sv,vt=np.linalg.svd(As@s.T@f@Af/n,full_matrices=False)
    su,_=np.linalg.qr(As@u[:,:r],mode='complete')
    fu,_=np.linalg.qr(Af@vt[:r].T,mode='complete')
    return su,fu,sv[:r]

def synthetic(a):
    rng=np.random.default_rng(12004);n=70
    C=rng.normal(size=(n,12));noise=rng.normal(size=(n,12))
    S=np.c_[C@rng.normal(size=(12,14))*.3+rng.normal(size=(n,14))*.08,rng.normal(size=(n,10))]
    F=np.c_[C@rng.normal(size=(12,10))*.5+noise[:,:10]*.5,rng.normal(size=(n,15))]
    y=1.5*C[:,0]-.9*C[:,1]+.5*np.tanh(S[:,1])+.35*rng.normal(size=n)
    return C,S,F,y,np.arange(n),np.arange(F.shape[1]),{'source_mode':'synthetic; planted partly redundant chemistry and nonlinear residual'},[f'concept_{i}' for i in range(C.shape[1])]

def representations(C,S,F,tr,te,a,seed,b):
    c,cv,valid=b.prep_target(C,tr,te)
    mean=c.mean(0);sd=c.std(0);good=sd>1e-10
    c=(c[:,good]-mean[good])/sd[good];cv=(cv[:,good]-mean[good])/sd[good]
    c,cv=normalize_block(c,cv)
    # Native S is never finetuned, its variance structure preserved.
    s,sv=normalize_block(S[tr],S[te]);sp,spv=pca_train(s,sv,a.s_dim)
    sp,spv=normalize_block(sp,spv)
    f,fv,ind=b.prep_target(F,tr,te);fp,fpv=pca_train(f,fv,a.f_dim)
    fp,fpv=normalize_block(fp,fpv)
    rr=min(a.shared_rank,sp.shape[1]-1,fp.shape[1]-1)
    if rr<1:raise ValueError('CCA shared rank too high for training sample')
    US,UF,canonical=regcca(sp,fp,rr)
    ss,ssv=normalize_block(sp@US[:,:rr],spv@US[:,:rr]);ps,psv=normalize_block(sp@US[:,rr:],spv@US[:,rr:])
    fs,fsv=normalize_block(fp@UF[:,:rr],fpv@UF[:,:rr]);pf,pfv=normalize_block(fp@UF[:,rr:],fpv@UF[:,rr:])
    s_hat_t,s_hat_v=map_train_predict(c,cv,sp,a.map_alpha,seed+1,a.inner_folds)
    f_hat_t,f_hat_v=map_train_predict(c,cv,fp,a.map_alpha,seed+2,a.inner_folds)
    fs_hat_t,fs_hat_v=map_train_predict(np.c_[c,sp],np.c_[cv,spv],fp,a.map_alpha,seed+3,a.inner_folds)
    sh,shv=normalize_block(s_hat_t,s_hat_v)
    sr,srv=normalize_block(sp-s_hat_t,spv-s_hat_v)
    fh,fhv=normalize_block(f_hat_t,f_hat_v)
    fr,frv=normalize_block(fp-f_hat_t,fpv-f_hat_v)
    frs,frsv=normalize_block(fp-fs_hat_t,fpv-fs_hat_v)
    rng=np.random.default_rng(seed);A=rng.normal(size=(c.shape[1],s.shape[1]))/max(np.sqrt(c.shape[1]),1)
    dup,dupv=normalize_block(c@A,cv@A)
    gauss=rng.normal(size=s.shape);gaussv=rng.normal(size=sv.shape)
    gauss,gaussv=normalize_block(gauss,gaussv)
    perm=s[rng.permutation(len(s))];permv=sv[rng.permutation(len(sv))]
    pairs={'C':(c,cv),'S':(s,sv),'F':(fp,fpv),
           'S32':(sp,spv),'F24':(fp,fpv),
           'Sshared':(ss,ssv),'Sprivate':(ps,psv),
           'Fshared':(fs,fsv),'Fprivate':(pf,pfv),
           'Shat':(sh,shv),'Sres':(sr,srv),
           'Fhat':(fh,fhv),'Fres':(fr,frv),
           'FresCS':(frs,frsv),'Srepeat':(dup,dupv),
           'Sgaussian':(gauss,gaussv),'Spermuted':(perm,permv)}
    def joined(*keys):return tuple(np.concatenate([pairs[k][j] for k in keys],axis=1) for j in (0,1))
    for keys in [('C','S'),('C','F'),('C','S','F'),
                 ('C','Sshared'),('C','Sprivate'),('C','Fshared'),('C','Fprivate'),
                 ('C','Shat'),('C','Sres'),('C','Fhat'),('C','Fres'),
                 ('C','Sres','Fres'),('C','Srepeat'),('C','Sgaussian'),('C','Spermuted')]:
        pairs['+'.join(keys)]=joined(*keys)
    def recovery(truth,estim):
        # Compare held-out to training mean, same processed coordinate geometry.
        return 1-float(np.sum((truth[1]-estim)**2))/max(float(np.sum((truth[1]-truth[0].mean(0))**2)),EPS)
    rec={'C_to_S32':recovery(pairs['S32'],s_hat_v),
         'C_to_F24':recovery(pairs['F24'],f_hat_v),
         'CS_to_F24':recovery(pairs['F24'],fs_hat_v),
         'canonical':canonical,
         'c_dim':c.shape[1],'s_dim':s.shape[1],'f_dim':fp.shape[1],
         'shared_rank':rr,
         'FTIR_conditional_residual_norm_test':np.linalg.norm(frsv,axis=1),
         'FTIR_C_residual_norm_test':np.linalg.norm(frv,axis=1)}
    return pairs,rec

def krr_grid(x,z,y,kind='RBF',gamma=1.):
    x,z=normalize_block(x,z)
    if kind=='RBF':
        dist=cdist(x,x,'sqeuclidean');dz=cdist(z,x,'sqeuclidean');
        m=max(float(np.median(dist[np.triu_indices(len(x),1)])),EPS)
        K=np.exp(-gamma*dist/m);L=np.exp(-gamma*dz/m)
    else:K=x@x.T;L=z@x.T
    return kernel_solve(K,L,y)

def kernel_solve(K,L,y):
    K=(K+K.T)/2;scale=max(float(np.trace(K)/len(K)),EPS)
    K=K/scale;L=L/scale;mu=float(np.mean(y));V,U=eigh(K,check_finite=False)
    V=np.maximum(V,0.);proj=U.T@(y-mu);out={}
    for al in ALPHA:out[al]=L@U@(proj/(V+al))+mu
    return out

def ridge_grids(x,z,y):
    x,z=normalize_block(x,z);mu=y.mean()
    gram=x.T@x
    if x.shape[1]>len(x):
        G=x@x.T;evals,U=eigh((G+G.T)/2,check_finite=False)
        evals=np.maximum(evals,0.);proj=U.T@(y-mu)
        return {al:z@x.T@U@(proj/(evals+al))+mu for al in ALPHA}
    evals,U=eigh((gram+gram.T)/2,check_finite=False)
    evals=np.maximum(evals,0.);proj=U.T@x.T@(y-mu)
    return {al:z@U@(proj/(evals+al))+mu for al in ALPHA}

def block_rbf(K,labels,weights):
    # Kernel sums with trace normalization and exact zero-weight options.
    ks=[];ls=[]
    for label,w in weights.items():
        if w>0:
            tr,te=K[label];scale=max(float(np.trace(tr)/len(tr)),EPS)
            ks.append(w*tr/scale);ls.append(w*te/scale)
    return sum(ks),sum(ls)

def rbf_pair(x,z,gamma=1.):
    x,z=normalize_block(x,z);d=cdist(x,x,'sqeuclidean');b=cdist(z,x,'sqeuclidean')
    med=max(float(np.median(d[np.triu_indices(len(x),1)])),EPS)
    return np.exp(-gamma*d/med),np.exp(-gamma*b/med)

def grid_models(feat,y):
    out={}
    for key in RFEATS:out['R:'+key]={(1.,al):pred for al,pred in ridge_grids(*feat[key],y).items()}
    for key in KFEATS:
        x,z=feat[key];kgrid={}
        for ga in GAMMA:
            kgrid.update({(ga,al):p for al,p in kernel_solve(*rbf_pair(x,z,ga),y).items()})
        out['K:'+key]=kgrid
    kernels={k:rbf_pair(*feat[k],1.) for k in ('C','S','F')}
    for label,new in [('CS',('S',)),('CF',('F',)),('CSF',('S','F'))]:
        out['BK:'+label]={};out['BR:'+label]={}
        for w in WEIGHTS:
            weights={'C':1.-w}
            for k in new:weights[k]=w/len(new)
            K,L=block_rbf(kernels,feat,weights)
            for al,pred in kernel_solve(K,L,y).items():out['BK:'+label][(w,al)]=pred
        # Independent block regularization in the linear kernel: features' own
        # Gram matrices weighted separately, including w=0 exact C-only.
        lineark={k:(feat[k][0]@feat[k][0].T,feat[k][1]@feat[k][0].T) for k in ('C','S','F')}
        for w in RWEIGHTS:
            K,L=block_rbf(lineark,feat,{'C':1.,**{k:w/len(new) for k in new}})
            for al,pred in kernel_solve(K,L,y).items():out['BR:'+label][(w,al)]=pred
    return out

def crossfit_C_predictions(x,y,al,seed,k):
    n=len(y);k=min(k,n//3)
    if k<2:raise ValueError('Too few training nodes to make C OOF residuals')
    z=np.empty(n)
    for ti,vi in KFold(k,shuffle=True,random_state=int(seed%2147483647)).split(x):
        z[vi]=ridge_grids(x[ti],x[vi],y[ti])[al]
    return z

def correction_grids(features,y,seed,base_alpha,inner_folds):
    # Train target is C-out-of-fold residual. Zero correction is always included.
    xC,zC=features['C'];Coo=crossfit_C_predictions(xC,y,base_alpha,seed,inner_folds)
    baseline=ridge_grids(xC,zC,y)[base_alpha];e=y-Coo
    ans={}
    for name,feat in [('Sres','Sres'),('Fres','Fres'),('Both','Sres+Fres')]:
        if feat=='Sres+Fres':xt=np.c_[features['Sres'][0],features['Fres'][0]];zt=np.c_[features['Sres'][1],features['Fres'][1]]
        else:xt,zt=features[feat]
        grid=ridge_grids(xt,zt,e);out={}
        for al,pred in grid.items():
            # ridge_grids predicts residual mean; make correction zero-mean
            # to avoid altering C intercept due to OOF bias.
            for w in (0.,.25,.5,1.):out[(al,w)]=baseline+w*(pred-e.mean())
        ans['EC:'+name]=out
    return ans

def stats(y,p,b):
    er=y-p;den=np.sum((y-b)**2,axis=1);tot=np.sum(er*er,axis=1)
    const=np.sum((y-y.mean())**2)
    return {'R2':float(np.mean(1-tot/max(const,EPS))),
            'zero_or_train_mean_skill':float(np.mean(1-tot/np.maximum(den,EPS))),
            'MAE':float(np.mean(np.abs(er))),
            'R2_by_seed':1-tot/max(const,EPS),
            'skill_by_seed':1-tot/np.maximum(den,EPS)}

def spearman_safe(a,b):
    if len(a)<4 or np.ptp(a)<1e-10 or np.ptp(b)<1e-10:return np.nan
    return float(spearmanr(a,b).statistic)

def geom(feat,ytr,yte):
    out={}
    for name in ['C','S','F','C+S','C+F','C+S+F']:
        xt,zt=feat[name];zt=zt[:];p=pdist(zt,'euclidean')
        if len(p)<3:continue
        dy=pdist(np.asarray(yte)[:,None],'cityblock')
        rho=spearman_safe(p,dy)
        near=np.argmin(cdist(zt,xt),axis=1)
        out[name]={'rho':rho,'nn_gap':float(np.mean(np.abs(yte-ytr[near])))}
    return out

def outer_audit(a,b,C,S,F,y):
    ns=len(a.seeds);n=len(y);output={};baseline=np.full((ns,n),np.nan);covered=np.zeros((ns,n),int)
    records=[];geom_rows=[];rec_rows=[];nuis_rows=[];curve=defaultdict(list)
    for nc,(seed,cell,tr,te,inn) in enumerate(b.splits(a,y,np.empty((0,2),int),[],False)):
        si=a.seeds.index(seed);tr=np.asarray(tr,int);te=np.asarray(te,int)
        losses=defaultdict(lambda:defaultdict(float));foldsel=[]
        for j,(it,iv) in enumerate(inn):
            ft,record=representations(C,S,F,np.asarray(it,int),np.asarray(iv,int),a,(seed*100003+cell*1009+j*57)%2147483647,b)
            gg=grid_models(ft,y[it]);foldsel.append((ft,it,iv))
            for name,opts in gg.items():
                for hp,p in opts.items():losses[name][hp]+=float(np.sum((p-y[iv])**2))
        selected={name:min(v,key=lambda hp:(v[hp],str(hp))) for name,v in losses.items()}
        # Residual correction candidates have extra inner CV and never fit base
        # on their own held-out inner-validation targets.
        c_alpha=selected['R:C'][1];closs=defaultdict(lambda:defaultdict(float))
        for j,(ft,it,iv) in enumerate(foldsel):
            corr=correction_grids(ft,y[it],seed*10001+cell*397+j,c_alpha,a.inner_folds)
            for name,opts in corr.items():
                for hp,p in opts.items():closs[name][hp]+=float(np.sum((p-y[iv])**2))
        selected.update({name:min(vals,key=lambda hp:(vals[hp],str(hp))) for name,vals in closs.items()})
        feat,rec=representations(C,S,F,tr,te,a,(seed*100003+cell*1009+999)%2147483647,b)
        preds=grid_models(feat,y[tr]);preds.update(correction_grids(feat,y[tr],seed*10001+cell*397+999,c_alpha,a.inner_folds))
        for name,opts in preds.items():
            if name not in output:output[name]=np.full((ns,n),np.nan)
            output[name][si,te]=opts[selected[name]]
        baseline[si,te]=y[tr].mean();covered[si,te]+=1
        record={'seed':int(seed),'fold':int(cell),'n_train':len(tr),'n_test':len(te),
                'selection':{k:[float(x) for x in v] for k,v in selected.items()},
                'recoverability':{k:rec[k] for k in ('C_to_S32','C_to_F24','CS_to_F24')},
                'canonical_correlations':rec['canonical']}
        rec_rows.append(record['recoverability']);records.append(record)
        geom_rows.append(geom(feat,y[tr],y[te]))
        # Spectral conditional residual is only a *proxy* for mismatch, not
        # measured within-polymer spectral heterogeneity (needs raw spectra).
        nuis_rows.extend([{'seed':int(seed),'id':int(i),'resid_norm':float(rr),
                           'gain':float((y[i]-output['R:C'][si,i])**2-(y[i]-output['R:C+F'][si,i])**2)}
                          for i,rr in zip(te,rec['FTIR_conditional_residual_norm_test'])])
        # Prespecified sample-fraction sensitivity (outer model's selected alpha
        # reused; descriptive, not a nested new hyperparameter search).
        for frac in (.4,.7,1.):
            subset=np.random.default_rng(seed*1000+cell*31+int(frac*100)).choice(tr,size=max(20,int(round(frac*len(tr)))),replace=False)
            subft,_=representations(C,S,F,subset,te,a,(seed*100003+cell*1009+999)%2147483647,b)
            for name in ('C','C+S','C+F'):
                hp=selected['R:'+name][1]
                p=ridge_grids(*subft[name],y[subset])[hp]
                curve[(name,frac)].append({'sse':float(np.sum((p-y[te])**2)),'base':float(np.sum((y[te]-y[subset].mean())**2)),'n':len(te)})
        if (nc+1)%5==0:print(f'[12d] {nc+1} outer cells complete',flush=True)
    assert np.all(covered==1),f'Coverage failed {np.unique(covered,return_counts=True)}'
    assert all(np.isfinite(p).all() for p in output.values())
    # Weighted endpoint bootstrap for OOF predictions: groups independent,
    # five seeds correlated. Avoid falsely treating all folds as independent.
    errs={name:(y-p)**2 for name,p in output.items()};den=(y-baseline)**2
    rng=np.random.default_rng(1204)
    weights=rng.multinomial(n,np.ones(n)/n,size=a.bootstrap)
    bootden=weights@den.mean(0)
    gain={}
    for better,base in GAIN_PAIRS:
        diff=(errs[base]-errs[better]).mean(0)
        boot=weights@diff/np.maximum(bootden,EPS)
        gain[f'{better} - {base}']={'gain':float(diff.sum()/max(den.mean(0).sum(),EPS)),
                                    'CI95':np.quantile(boot,[.025,.975]),
                                    'positive_seeds':int(np.sum(np.sum(errs[base]-errs[better],axis=1)>0))}
    decomp={}
    for name in ['R:C+S','R:C+F','R:C+S+F','K:C+S','K:C+F','K:C+S+F','BK:CS','BK:CF','BK:CSF','BR:CS','BR:CF','BR:CSF','EC:Sres','EC:Fres','EC:Both']:
        ref='K:C' if name.startswith(('K:','BK:')) else 'R:C';err=y-output[ref];d=output[name]-output[ref]
        sq=float(np.mean(d*d));align=float(np.mean(err*d));decomp[name]={'delta_squared':sq,'minus_twice_error_alignment':-2*align,
                  'delta_MSE':sq-2*align,'direct_delta_MSE':float(np.mean(errs[name]-errs[ref])),
                  'error_alignment':align,'correction_rho':spearman_safe(err.ravel(),d.ravel())}
        assert abs(decomp[name]['delta_MSE']-decomp[name]['direct_delta_MSE'])<1e-7
    gm={}
    for name in ['C','S','F','C+S','C+F','C+S+F']:
        rr=np.array([v[name]['rho'] for v in geom_rows]);nn=np.array([v[name]['nn_gap'] for v in geom_rows]);ok=np.isfinite(rr)
        gm[name]={'rho':float(np.nanmean(rr)) if ok.any() else None,'nn_gap':float(np.mean(nn))}
    rad=np.array([r['resid_norm'] for r in nuis_rows]);improve=np.array([r['gain'] for r in nuis_rows]);
    rel={'spearman_Fres_norm_vs_CplusF_gain':spearman_safe(rad,improve),
         'note':'C,S->FTIR held-out residual norm is NOT actual same-polymer spectral replicate variance; no raw replicate metadata available in 11c group centroid cohort.'}
    sel={}
    for name in ['BK:CS','BK:CF','BK:CSF','BR:CS','BR:CF','BR:CSF','EC:Sres','EC:Fres','EC:Both']:
        opts=[r['selection'][name] for r in records]
        chosen=[float(x[0] if not name.startswith('EC:') else x[1]) for x in opts]
        sel[name]={'zero_weight_fraction':float(np.mean(np.array(chosen)==0)),
                   'selected_weight':chosen}
    curve_metrics={f'{name}:{frac}':{'skill':float(1-sum(r['sse'] for r in arr)/max(sum(r['base'] for r in arr),EPS)),
                                   'avg_n_test':float(np.mean([r['n'] for r in arr]))} for (name,frac),arr in curve.items()}
    # Diagnostic single-test useful signal summary; train-only transformed features
    # are already out of sample at these nodes. No causal uniqueness inference.
    metrics={name:stats(y,p,baseline) for name,p in output.items()}
    return {'n_groups':n,'representations':{'C':C.shape[1],'S':S.shape[1],'F_original':F.shape[1]},
            'metrics':metrics,'paired_gains':gain,'error_decomposition':decomp,
            'recoverability':{k:float(np.mean([v[k] for v in rec_rows])) for k in rec_rows[0]},
            'geometry':gm,'FTIR_residual_proxy':rel,'selection':sel,'learning_curve':curve_metrics,
            'cells':records,'OOF_predictions':output,'y':y,
            'checks':{'group_disjoint_outer':True,'all_test_groups_exactly_once_per_seed':True,
                      'train_only_CCA_PCA':True,'mapper_crossfit_for_train_residual_features':True,
                      'test_labels_not_used_in_feature_transforms':True,
                      'nested_inner_choice':True,'conditional_correction_uses_train_C_OOF_errors':True,
                      'exact_error_decomposition':True,
                      'spectral_replicate_heterogeneity_not_directly_measured':True}}

def plot(r,path,a):
    fig,ax=plt.subplots(4,3,figsize=(20,17),layout='constrained');ax=ax.ravel()
    fig.suptitle('4_latent_12d | Mechanistic audit of negative multimodal transfer'+(' | SYNTHETIC' if a.self_test else ''),fontsize=19,fontweight='bold')
    def ttl(i,s):ax[i].set_title(chr(97+i)+'  '+s,loc='left',fontweight='bold')
    def bar(i,names,metric='R2',rot=35):
        vals=[r['metrics'][k][metric] for k in names];xx=np.arange(len(names))
        ax[i].bar(xx,vals,color=[COL[j%len(COL)] for j in range(len(names))]);ax[i].set_xticks(xx,names,rotation=rot,ha='right',fontsize=8);ax[i].axhline(0,color='.5',lw=.7);ax[i].set_ylabel('Held-out '+('R²' if metric=='R2' else 'skill'))
    ttl(0,'Unseen polymer | same-split R²');bar(0,['R:C','R:S','R:F','R:C+S','R:C+F','R:C+S+F','K:C','K:C+S','K:C+F','K:C+S+F'])
    ttl(1,'C + shared / private directions');bar(1,['R:C','R:C+Sshared','R:C+Sprivate','R:C+Fshared','R:C+Fprivate','K:C+Sshared','K:C+Sprivate','K:C+Fshared','K:C+Fprivate'])
    ttl(2,'Held-out chemical/spectral recoverability');z=r['recoverability'];ks=list(z);ax[2].bar(ks,[z[k] for k in ks],color=COL[:len(ks)]);ax[2].axhline(0,color='.5');ax[2].set_ylabel('Cross-modal recovery R²');ax[2].tick_params(axis='x',labelrotation=20)
    ttl(3,'RDKit-conditional features and error correction');bar(3,['R:C','R:C+Shat','R:C+Sres','R:C+Fhat','R:C+Fres','EC:Sres','EC:Fres','EC:Both'])
    ttl(4,'Fusion error decomposition: ΔMSE');choose=['R:C+S','R:C+F','R:C+S+F','K:C+S','K:C+F','K:C+S+F','EC:Sres','EC:Fres'];d=r['error_decomposition'];xx=np.arange(len(choose))
    ax[4].bar(xx,[d[k]['delta_squared'] for k in choose],color=COL[0],label='Correction magnitude E[δ²]')
    ax[4].bar(xx,[d[k]['minus_twice_error_alignment'] for k in choose],bottom=[d[k]['delta_squared'] for k in choose],color=COL[2],label='−2E[e·δ]')
    ax[4].plot(xx,[d[k]['delta_MSE'] for k in choose],'ko',markersize=3,label='ΔMSE total');ax[4].set_xticks(xx,choose,rotation=35,ha='right',fontsize=7);ax[4].axhline(0,color='.5');ax[4].legend(fontsize=7)
    ttl(5,'High-dimensional and redundancy controls');bar(5,['R:C','R:C+S','R:C+Shat','R:C+Srepeat','R:C+Sgaussian','R:C+Spermuted'])
    ttl(6,'Held-out property–distance concordance');kk=list(r['geometry']);ax[6].bar(kk,[r['geometry'][k]['rho'] for k in kk],color=COL[1]);ax[6].set_ylabel('Within-fold Spearman ρ');ax[6].tick_params(axis='x',labelrotation=35)
    ttl(7,'Separate modality weights / kernel gating');bar(7,['K:C','K:C+S','BK:CS','K:C+F','BK:CF','K:C+S+F','BK:CSF','R:C','BR:CS','BR:CF','BR:CSF'])
    ttl(8,'FTIR-conditional residual (proxy)');rr=r['FTIR_residual_proxy'];ax[8].text(.04,.75,'Spearman between F residual magnitude\nand added-value of C+F:',transform=ax[8].transAxes,fontsize=11)
    ax[8].text(.04,.48,f"ρ = {rr['spearman_Fres_norm_vs_CplusF_gain']:.3f}" if rr['spearman_Fres_norm_vs_CplusF_gain'] is not None else 'ρ unavailable',transform=ax[8].transAxes,fontsize=19,fontweight='bold')
    ax[8].text(.04,.13,'NOT a measured within-polymer replicate variance',transform=ax[8].transAxes,fontsize=9);ax[8].axis('off')
    ttl(9,'Learning curves | Ridge (diagnostic)');x=[.4,.7,1.];
    for j,k in enumerate(('C','C+S','C+F')):
        ax[9].plot(x,[r['learning_curve'][f'{k}:{v}']['skill'] for v in x],'o-',label=k,color=COL[j])
    ax[9].set(xlabel='Outer training fraction',ylabel='OOF skill; reused selected alpha');ax[9].legend(fontsize=9)
    ttl(10,'Paired gain vs C alone | group bootstrap');choose=['R:C+S - R:C','R:C+F - R:C','R:C+S+F - R:C','R:C+Sres - R:C','R:C+Fres - R:C','BK:CS - K:C','BK:CF - K:C','BR:CS - R:C','EC:Sres - R:C','EC:Fres - R:C'];xx=np.arange(len(choose))
    for j,k in enumerate(choose):
        g=r['paired_gains'][k];ax[10].plot(g['CI95'],[j,j],'-',color=COL[1]);ax[10].plot(g['gain'],j,'o',color=COL[1],ms=4)
    ax[10].axvline(0,color='.5');ax[10].set_yticks(xx,choose,fontsize=8);ax[10].invert_yaxis();ax[10].set_xlabel('Fixed-OOF Δskill | 95% CI (unadjusted)')
    ttl(11,'Protocol, interpretation limits, mechanism gate');ax[11].axis('off')
    items=[f"Groups: {r['n_groups']} | Seeds: {a.seeds}",f'Outer/inner: {a.folds}/{a.inner_folds}, train-only S/F/C decomposition',
           'Nested block weights include an exact zero-additional-view option',
           'Residual C error estimates: train-node cross-fitting',
           'Shared/private: regularized S–F CCA (not unique information)',
           'S and C derive from the same chemistry structure',
           'F group mean lacks raw within-polymer replicate metadata',
           'OOF group bootstrap; no external dataset; exploratory',
           'Mechanisms are associations, not causal proof']
    ax[11].text(.03,.96,'\n\n'.join(items),ha='left',va='top',fontsize=9,transform=ax[11].transAxes)
    fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=args();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_12d_self_test_outputs' if a.self_test else '4_latent_12d_outputs')
    out.mkdir(parents=True,exist_ok=True)
    b=get_module(root/(UP+'.py'),'up12b12d')
    if a.self_test:C,S,F,y,g,grid,source,names=synthetic(a)
    else:
        u=b.load(root/(b.UP+'.py'))
        C,S,F,y,g,grid,E,cells,source,names=b.read(a,root,u)
    C,S,F,y=map(lambda x:np.asarray(x,float),(C,S,F,y))
    assert len(C)==len(S)==len(F)==len(y)==len(g)
    assert np.isfinite(S).all() and np.isfinite(y).all()
    with threadpool_limits(limits=a.threads):r=outer_audit(a,b,C,S,F,y)
    r['stage']=STAGE;r['revision']='v1.0';r['config']=vars(a);r['source']=source
    r['protocol']={
        'outcome':'log10 CO2 permeability; one group-level label for each unknown structure group',
        'split':'Same 12b absolute-property seeded KFold 5x5; nested 3-fold model and weight selection.',
        'encoder':'Native pretrained polymer Transformer frozen. No finetuning, no property-label-guided S/F decomposition.',
        'views':'C: 35 RDKit chemistry features; S: native polymer embedding; F: training PCA24 of group-level experimental FTIR spectrum.',
        'negative_transfer_mechanisms':'Redundancy C->S/F, conditional residual utility, dimension-matched nuisance, RBF geometry, independently weighted linear and nonlinear block kernels, spectral residual magnitude proxy.',
        'shared_private':'Fold-train-only regularized S32–F24 CCA rank4, orthogonal complement in the local PCA coordinates. Private != statistically unique information or causal mechanism.',
        'C_conditional':'Cross-fit train C->S32/F24 mappers; test mappers fit outer train only. Recoverability of F and S in their respective PCA coordinates; not exact original-spectrum recovery.',
        'residual_correction':'Train C-only OOF residuals via further training-only KFold, fit correction to node labels, tune correction alpha and strength on outer inner splits; zero correction allowed.',
        'block_kernel':'RBF block kernel weights (including 0); linear block kernel weights (including 0) with nested regularization. All kernel blocks train RMS and train trace normalized.',
        'error_decomposition':'delta prediction is joint minus C; MSE difference = mean(delta squared) - 2 mean(C error times delta), exact.',
        'learning_curve':'Subsampled outer-training diagnostic with hyperparameters preselected on full outer train. Not standalone nested learning-curve benchmark.',
        'spectral_caution':'Within-polymer FTIR measurement heterogeneity not tested in this group-level input. FTIR residual magnitude only a proxy, not replicate variance.',
        'inference':'Seeded folds not independent; OOF fixed prediction group-bootstrap CIs exploratory and unadjusted; no external validation; can distinguish patterns consistent with causes, not prove causation.'}
    pic=out/(STAGE+'.png');jfile=out/(STAGE+'.json');plot(r,pic,a)
    payload=plain(r)
    # Retain full OOF grouped predictions for reproducible paired comparisons;
    # drop only if necessary to satisfy strict 10MB output cap.
    data=json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode('utf-8')
    if len(data)>=9_800_000:
        payload.pop('OOF_predictions',None);data=json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode('utf-8')
    if len(data)>=10_000_000:raise RuntimeError('JSON would exceed 10 MB: refused to write')
    jfile.write_bytes(data)
    print(f'[12d] {len(y)} groups | {len(r["metrics"])} models | PNG: {pic} | JSON: {jfile} ({len(data)/1e6:.3f} MB)',flush=True)
    print('[12d] C / C+S / C+F / C+S+F Ridge R2:',*[round(r['metrics'][k]['R2'],4) for k in ['R:C','R:C+S','R:C+F','R:C+S+F']],flush=True)

if __name__=='__main__':main()
