#!/usr/bin/env python
"""Chemical direction alignment audit on Bath CO2 (frozen encoder).
Requires 4_latent_4b and 4_latent_5a in the existing project. One PNG + JSON.
All fitted transformations/selection are train-fold local, including inner CV.
Chemical probes and CCA are operational linear explanations, not PID or causality.
"""
from __future__ import annotations
import argparse, hashlib, json, importlib.util, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from scipy.linalg import subspace_angles
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_5b_1_chemical_direction_alignment_audit'
STEM='4_latent_5b_1_co2_chemical_direction_alignment_audit'
EPS=1e-10
COL=['#406D9B','#228577','#BE8844','#8D73AD','#B75C61','#637580']
FOCUS=['aromatic_atom_frac','conjugated_bond_frac','ring_atom_frac','aliphatic_CH2','carbonyl','ester','amide','ether','backbone_atom_frac','backbone_rotatable_frac','hbd_per_heavy','tpsa_per_heavy']
SHORT=['Aromatic','Conjugated','Ring','CH2','Carbonyl','Ester','Amide','Ether','Backbone','Rotatable','HBD','TPSA']

def load(path,name):
    if not path.exists(): raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','input-dir','checkpoint','audit-json','output-dir'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed')
    for k,v in {'seeds':[40,42,123,2025,2026],'dims':[4,8,12]}.items():p.add_argument('--'+k,nargs='+',type=int,default=v)
    for k,v in {'folds':5,'inner-folds':4,'threads':4,'batch-size':64,'poly-dim':32,'ftir-dim':24,'cca-dim':4,'min-positive':5,'dpi':600,'random-controls':3,'stability-repeats':4}.items():p.add_argument('--'+k,type=int,default=v)
    for k,v in {'alphas':[.1,1,10],'gammas':[.25,1,4],'fg-weights':[.1,.25,.5],'betas':[.25,.5,.75],'strengths':[0,.1,.25,.5,.75,1.]}.items():p.add_argument('--'+k,nargs='+',type=float,default=v)
    for k,v in {'probe-alpha':10.,'cca-reg':.25,'control-alpha':10.,'beta':.75}.items():p.add_argument('--'+k,type=float,default=v)
    p.add_argument('--self-test',action='store_true');a=p.parse_args();a.skip_historical=True;a.skip_krr=False;a.iterations=400;a.alpha=10.;a.mapping_alpha=10.;a.regressor='ridge'
    if min(a.folds,a.inner_folds)<2 or min(a.threads,a.batch_size,a.poly_dim,a.ftir_dim,a.cca_dim,a.min_positive,a.dpi,a.random_controls,a.stability_repeats,*a.dims)<1:p.error('Invalid integer parameters')
    if min(a.alphas+a.gammas+[a.probe_alpha,a.cca_reg,a.control_alpha])<=0 or not 0<a.beta<1 or not all(0<w<1 for w in a.fg_weights+a.betas) or not all(0<=w<=1 for w in a.strengths):p.error('Invalid numeric parameters')
    a.strengths=sorted(set(a.strengths+[0.,1.]));a.dims=sorted(set(a.dims));return a

def stat(v):
    x=np.asarray(v,float);x=x[np.isfinite(x)];return {'mean':float(x.mean()) if len(x) else None,'sd':float(x.std(ddof=1)) if len(x)>1 else (0. if len(x) else None),'n':int(len(x)), 'per_seed':[float(t) if np.isfinite(t) else None for t in v]}

def nanmean(x,axis=0):
    x=np.asarray(x,float);n=np.isfinite(x).sum(axis);return np.divide(np.nansum(x,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)

def corr(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.ndim==1:x=x[:,None]
    if y.ndim==1:y=y[:,None]
    x=x-x.mean(0);y=y-y.mean(0);den=np.linalg.norm(x,axis=0)[:,None]*np.linalg.norm(y,axis=0)[None,:]
    return np.divide(x.T@y,den,out=np.full(den.shape,np.nan),where=den>EPS)

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=0,keepdims=True),EPS)

def standard(pair):
    x,z=pair;mu=x.mean(0);sd=x.std(0);sd=np.where(sd>EPS,sd,1.);return (x-mu)/sd,(z-mu)/sd

def normblock(pair):
    x,z=pair;x=x-x.mean(0);z=z-pair[0].mean(0);d=cdist(x,x,'sqeuclidean');v=d[np.triu_indices(len(x),1)];v=v[v>EPS];scale=np.sqrt(np.median(v)) if len(v) else 1.;return x/scale,z/scale

def join(*terms):return tuple(np.column_stack([np.sqrt(w)*v[j] for w,v in terms]) for j in range(2))
def mix(*terms):return tuple(sum(w*v[j] for w,v in terms) for j in range(2))
def wsqrt(x,reg):
    c=x.T@x/max(1,len(x)-1);v,u=np.linalg.eigh(c);return (u*(1/np.sqrt(np.maximum(v,0)+reg)))@u.T

def cca(S,F,k,reg,perm=None):
    s=S[0];f=F[0];A=wsqrt(s,reg);B=wsqrt(f,reg);fp=f if perm is None else f[perm]
    u,_,v=np.linalg.svd(A@(s.T@fp/max(1,len(s)-1))@B,full_matrices=False);k=min(k,u.shape[1]);U=A@u[:,:k];V=B@v.T[:,:k]
    U/=np.maximum((s@U).std(0),EPS);V/=np.maximum((f@V).std(0),EPS)
    return U,V

def align(S,F,U,V,lam):
    # Minimum-norm update to match canonical scores; orthogonal complement unchanged.
    pinv=np.linalg.pinv(V);return tuple(f+lam*((s@U-f@V)@pinv) for s,f in zip(S,F))

def valid_cols(X,p,a):
    valid=(X.std(0)>EPS)&((X>EPS).sum(0)>=a.min_positive);valid[:len(p.SMARTS)]&=((X[:,:len(p.SMARTS)]<=EPS).sum(0)>=a.min_positive);return valid

def projection(w):
    u,s,_=np.linalg.svd(w,full_matrices=False);k=int(np.sum(s>max(EPS,s[0]*1e-8))) if len(s) else 0;return u[:,:k]

def concept_probe(pair,x,a):return Ridge(alpha=a.probe_alpha).fit(pair[0],x)

def effective_rank(x):
    v=np.linalg.svd(x-x.mean(0),compute_uv=False)**2;v=v[v>EPS];p=v/v.sum() if len(v) else v;return float(np.exp(-np.sum(p*np.log(p)))) if len(p) else 0.

def build(b,p,d,X,a,tr,te,seed,diagnostic=False):
    f=d.features(tr,te,a,'item');it=np.searchsorted(d.ids,f['ti']);ie=np.searchsorted(d.ids,f['vi']);assert not set(d.groups[it])&set(d.groups[ie]);x,z=X[it],X[ie];valid=valid_cols(x,p,a);mask=d.trusted[ie]
    S=standard(f['s']);F=standard(f['v']);G=standard((x,z));Xs=standard((x,z));rng=np.random.default_rng(seed)
    ps=concept_probe(S,x,a);pf=concept_probe(F,x,a);U,V=cca(S,F,a.cca_dim,a.cca_reg);k=U.shape[1];C=S[0]@U;E=F[0]@V
    # Orient pair using strongest train-only S chemical association; flip both together.
    ca=corr(C,x);ca[:,~valid]=np.nan
    for j in range(k):
        if np.any(np.isfinite(ca[j])):
            ix=np.nanargmax(abs(ca[j]));sign=np.sign(ca[j,ix]);U[:,j]*=sign;V[:,j]*=sign
    C=S[0]@U;E=F[0]@V;cs=corr(C,x);cf=corr(E,x);cs[:,~valid]=np.nan;cf[:,~valid]=np.nan
    perm=rng.permutation(len(x));Ur,Vr=cca(S,F,a.cca_dim,a.cca_reg,perm)
    D={};families=defaultdict(list);reps={}
    def add(name,pair,family=None,dist=None):
        reps[name]=pair;D[name]=b.distance(*pair) if dist is None else dist;families[family or name].append(name)
    S0=normblock(b.scale(*f['s'],0));F0=normblock(F);G0=normblock(G);base=join((a.beta,S0),(1-a.beta,F0))
    add('S',S0);add('F',F0);add('FG',G0);add('SF',base)
    for w in a.fg_weights:add(f'SG/{w:g}',join((1-w,S0),(w,G0)),'SG_tuned',mix((1-w,b.distance(*S0)),(w,b.distance(*G0))))
    add('SGF',join((.45,S0),(.30,G0),(.25,F0)))
    diag={};aligned={}
    for lam in a.strengths:
        av=align(S,F,U,V,lam);rv=align(S,F,Ur,Vr,lam);aligned[lam]=av
        for label,pair in [('paired',av),('shuffled',rv)]:
            # fixed calibrated structural block and fold-local median spectral normalization
            key=f'{label}/{lam:g}';add(key,join((a.beta,S0),(1-a.beta,normblock(pair))));families[label+'_tuned'].append(key)
    np.testing.assert_allclose(D['paired/0'][0],D['SF'][0],atol=1e-9);np.testing.assert_allclose(D['paired/0'][1],D['SF'][1],atol=1e-9)
    # Chemical concept discovery: fixed candidate list, select strongest training-only
    # common concept for each CCA direction; for restoration use largest train decoder loss.
    av=aligned[1.];before=pf.predict(F[0]);after=pf.predict(av[0]);scale=np.maximum(x.std(0),EPS)
    loss=((after-x)**2-(before-x)**2).mean(0)/scale**2;loss[~valid]=-np.inf
    if not valid.any():raise ValueError('No eligible chemical concepts in training fold')
    j=int(np.argmax(loss));W=projection(pf.coef_[j:j+1].T);r=W.shape[1]
    if not r:raise ValueError('Selected concept has zero direction')
    def restore(Q):return tuple(t+(f-t)@Q@Q.T for t,f in zip(av,F))
    def remove(Q):return tuple(f-f@Q@Q.T for f in F)
    def candidate(n,pair):add(n,join((a.beta,S0),(1-a.beta,normblock(pair))))
    candidate('restore/concept',restore(W));candidate('remove/concept',remove(W))
    # Random directions: select, without target labels, closest projected train variance
    # and alignment-update energy from a fixed pool, to improve control matching.
    delta=F[0]-av[0];want=np.array([np.mean((F[0]@W)**2),np.mean((delta@W)**2)]);rand=[]
    for rep in range(a.random_controls):
        pool=[np.linalg.qr(rng.normal(size=(F[0].shape[1],r)))[0] for _ in range(48)]
        def cost(Q):
            got=np.array([np.mean((F[0]@Q)**2),np.mean((delta@Q)**2)]);return np.sum(abs(np.log((got+EPS)/(want+EPS))))
        Q=min(pool,key=cost);rand.append(float(cost(Q)));candidate(f'restore/random{rep}',restore(Q));candidate(f'remove/random{rep}',remove(Q))
    # Concept-space projections use identical S+F input and output dimension as PCA control.
    joint=base;probe=concept_probe(joint,x,a);nullprobe=concept_probe(joint,x[rng.permutation(len(x))],a)
    order=[p.NAMES.index(n) for n in FOCUS]+[i for i,n in enumerate(p.NAMES) if n not in FOCUS];order=[i for i in order if valid[i]]
    # Greedily retain independent concept scores on train only; ordering fixed a priori.
    def choose(model):
        chosen=[];t=model.predict(joint[0]);t=t-t.mean(0)
        for i in order:
            if np.linalg.matrix_rank(t[:,chosen+[i]],tol=1e-8)>len(chosen):chosen.append(i)
        return chosen
    ids=choose(probe);idsnull=choose(nullprobe);pc=b.pca(joint[0],max(a.dims));pca=tuple(pc.transform(v) for v in joint)
    # Same k, fixed decoder regularization, same KRR tuning grid. Concept axes are not orthogonal.
    for dim in a.dims:
        if dim>min(len(ids),len(idsnull),pca[0].shape[1]):continue
        for name,model,ix in [('Concept',probe,ids),('ShuffledConcept',nullprobe,idsnull)]:
            # standardize concept scores to comparable scale; PCA has separate whitened control
            pair=standard(tuple(model.predict(v)[:,ix[:dim]] for v in joint));add(f'{name}/{dim}',pair);families[name+'_tuned'].append(f'{name}/{dim}')
        for name,pair in [('PCA',(pca[0][:,:dim],pca[1][:,:dim])),('PCAwhite',standard((pca[0][:,:dim],pca[1][:,:dim])))]:add(f'{name}/{dim}',pair);families[name+'_tuned'].append(f'{name}/{dim}')
    if diagnostic:
        # Test labels are used only in reporting below. No diagnostic result affects predictions.
        def cm(v,w):return corr(v[mask],w[mask]) if mask.sum()>=3 else np.full((v.shape[1],w.shape[1]),np.nan)
        def maskconcept(M):M[...,~valid]=np.nan;return M
        conceptS=ps.predict(S[1]);conceptF=pf.predict(F[1]);ss=S[1]@U;ff=F[1]@V
        diag['canonical_r']=np.diag(cm(ss,ff));diag['canonical_r_shuffled']=np.diag(cm(S[1]@Ur,F[1]@Vr));diag['S_canonical_concepts']=maskconcept(cm(ss,z));diag['F_canonical_concepts']=maskconcept(cm(ff,z));diag['concept_agreement']=np.where(valid,np.diag(cm(conceptS,conceptF)),np.nan);diag['concept_direct_r']=np.vstack([np.where(valid,np.diag(cm(conceptS,z)),np.nan),np.where(valid,np.diag(cm(conceptF,z)),np.nan)]);diag['canonical_common_strength']=np.where(np.isfinite(diag['S_canonical_concepts'])&np.isfinite(diag['F_canonical_concepts']),np.sign(diag['S_canonical_concepts']*diag['F_canonical_concepts'])*np.minimum(abs(diag['S_canonical_concepts']),abs(diag['F_canonical_concepts'])),np.nan)
        # Partial association of canonical scores after controlling the strongest shared TRAIN concept.
        # Compare before and after residualization on held-out polymers. Also concept-specific
        # conditional agreement after conditioning on the other eligible RDKit descriptors.
        partial=[];anchor=[]
        for q in range(k):
            strength=np.minimum(abs(cs[q]),abs(cf[q]));ix=int(np.nanargmax(strength)) if np.isfinite(strength).any() else j;anchor.append(p.NAMES[ix]);tx,ex=standard((x[:,ix:ix+1],z[:,ix:ix+1]));ms=Ridge(alpha=a.control_alpha).fit(tx,C[:,q]);mf=Ridge(alpha=a.control_alpha).fit(tx,E[:,q]);partial.append(cm((ss[:,q]-ms.predict(ex))[:,None],(ff[:,q]-mf.predict(ex))[:,None])[0,0])
        diag['canonical_partial_r']=np.asarray(partial);diag['selected_anchors']=anchor
        pcorr=np.full(x.shape[1],np.nan);pspec=np.full((2,x.shape[1]),np.nan)
        for ix in np.flatnonzero(valid):
            others=valid.copy();others[ix]=False
            if not others.any():continue
            tx,ex=standard((x[:,others],z[:,others]));st=ps.predict(S[0])[:,ix];ft=pf.predict(F[0])[:,ix];zt=x[:,ix]
            rr=[]
            for q,v in [(st,conceptS[:,ix]),(ft,conceptF[:,ix]),(zt,z[:,ix])]:rr.append(v-Ridge(alpha=a.control_alpha).fit(tx,q).predict(ex))
            pcorr[ix]=cm(rr[0][:,None],rr[1][:,None])[0,0];pspec[:,ix]=[cm(rr[0][:,None],rr[2][:,None])[0,0],cm(rr[1][:,None],rr[2][:,None])[0,0]]
        diag['concept_partial_agreement']=pcorr;diag['concept_specific_partial']=pspec
        # Fold-local fixed coordinate stability under train-group subsampling. This estimates
        # sensitivity of probes/CCA conditional on the outer training PCA, not whole-pipeline stability.
        stS=[];stF=[];stCCA=[];ug=np.unique(d.groups[it]);nsub=max(2,int(.8*len(ug)))
        for rep in range(a.stability_repeats):
            sub=np.isin(d.groups[it],rng.choice(ug,nsub,replace=False));bs=Ridge(alpha=a.probe_alpha).fit(S[0][sub],x[sub]);bf=Ridge(alpha=a.probe_alpha).fit(F[0][sub],x[sub]);stS.append(np.sum(unit(bs.coef_.T)*unit(ps.coef_.T),axis=0));stF.append(np.sum(unit(bf.coef_.T)*unit(pf.coef_.T),axis=0));u,v=cca((S[0][sub]-S[0][sub].mean(0),),(F[0][sub]-F[0][sub].mean(0),),k,a.cca_reg);stCCA.append([np.mean(np.cos(subspace_angles(U,u))),np.mean(np.cos(subspace_angles(V,v)))])
        diag['stability_S']=np.where(valid,nanmean(stS),np.nan);diag['stability_F']=np.where(valid,nanmean(stF),np.nan);diag['stability_CCA']=nanmean(stCCA)
        diag['selected_restoration_concept']=p.NAMES[j];diag['random_match_log_error']=rand;diag['concept_space_order']=[p.NAMES[i] for i in ids]
        diag['trace']={};dec={'S':conceptS,'F':conceptF};diag['valid']=valid;diag['ie']=ie
        for lam,av in aligned.items():
            key=f'{lam:g}';pred=concept_probe(av,x,a).predict(av[1]);dec['aligned/'+key]=pred;dec['fixed/'+key]=pf.predict(av[1]);scoreS=S[1]@U;scoreF=av[1]@V
            # Realized score agreement and held-out geometry; use fixed baseline probe and refitted probe separately.
            qF=projection(V);err=np.max(abs(((av[1]-F[1])-(av[1]-F[1])@qF@qF.T)))
            assert err<1e-7
            dist=D['paired/'+key][1][mask];near=np.argmin(dist,axis=1);gap=abs(f['ye'][mask]-f['yt'][near]);diag['trace'][key]={'mismatch':float(np.mean((scoreS[mask]-scoreF[mask])**2)) if mask.any() else np.nan,'rank':effective_rank(av[1][mask]) if mask.sum()>1 else np.nan,'cliff':float(np.mean(gap>=1)) if len(gap) else np.nan,'top1_gap':float(gap.mean()) if len(gap) else np.nan,'private_update_error':float(err),'canonical_r':np.diag(cm(scoreS,scoreF)),'F_canonical_concepts':maskconcept(cm(scoreF,z))}
        for key in ['restore/concept','remove/concept']:
            pair=restore(W) if key.startswith('restore') else remove(W);dec[key]=concept_probe(pair,x,a).predict(pair[1])
        # Concept-specific FTIR coefficients backprojected to original training-grid spectrum.
        # Linear probe gradient in spectral input coordinates, not an absorption assignment.
        g=b.grid(d.raw,tr);xt=b.agg(b.resample(d.raw,tr,g),d.items[tr],f['ti']);fpca=b.pca(xt,a.ftir_dim);sd=f['v'][0].std(0);sd=np.where(sd>EPS,sd,1.);rawW=(pf.coef_/sd)@fpca.components_;bands={}
        for nm in FOCUS:
            ix=p.NAMES.index(nm)
            if valid[ix]:
                w=rawW[ix];peaks=np.argsort(abs(w))[-3:][::-1];bands[nm]=[float(g[i]) for i in peaks]
        diag['spectral_top_grid_locations']=bands;diag['decoded']=dec
    return f,D,families,diag

def tune(b,a,inner):
    common=set.intersection(*(set(D) for f,D,F,_ in inner));loss=defaultdict(float)
    for f,D,F,_ in inner:
        for name in common:
            for gam in a.gammas:
                for al in a.alphas:
                    r=f['ye']-b.kp(D[name],f['yt'],gam,al);loss[name,gam,al]+=float(r@r)
    return {fam:min(((n,g,al) for n in names if n in common for g in a.gammas for al in a.alphas),key=lambda t:(round(loss[t],12),-t[2],str(t))) for fam,names in inner[0][2].items() if any(t in common for t in names)}

def run(b,p,d,X,a):
    N=len(d.ids);runs=[];dec_runs=[];diag_runs=[];hashes={};choice=defaultdict(Counter);anchors=defaultdict(Counter);rest=Counter();band_samples=defaultdict(list);max_private=0.
    for seed in a.seeds:
        pred={};decoded={};validmask=np.zeros_like(X,dtype=bool);fd=[];h=hashlib.sha256()
        for fold,(tr,te) in enumerate(b.splits(d.rg,seed,a.folds)):
            assert not set(d.rg[tr])&set(d.rg[te]) and not set(d.items[tr])&set(d.items[te]);h.update(np.asarray(te,dtype='<i8').tobytes());s=seed+1009*(fold+1)
            f,D,F,diag=build(b,p,d,X,a,tr,te,s,True);ie=diag.pop('ie');validmask[ie]=diag.pop('valid');inn=[]
            for i,(tt,vv) in enumerate(b.splits(d.rg[tr],s,a.inner_folds)):
                assert not set(d.rg[tr[tt]])&set(d.rg[te]) and not set(d.rg[tr[vv]])&set(d.rg[te]);inn.append(build(b,p,d,X,a,tr[tt],tr[vv],s+7919*(i+1)))
            selection=tune(b,a,inn)
            for fam,(name,g,al) in selection.items():
                if name not in D:continue
                pred.setdefault(fam,np.full(N,np.nan))[ie]=b.kp(D[name],f['yt'],g,al);choice[fam][name]+=1
            # Frozen KRR hyperparameters selected only on unaligned SF; isolates alignment intervention.
            _,g0,a0=selection['SF']
            for name in D:
                if name.startswith(('paired/','shuffled/','restore/','remove/')):
                    pred.setdefault('locked/'+name,np.full(N,np.nan))[ie]=b.kp(D[name],f['yt'],g0,a0)
            for name,v in diag.pop('decoded').items():decoded.setdefault(name,np.full_like(X,np.nan))[ie]=v
            for k,n in enumerate(diag.pop('selected_anchors')):anchors[str(k+1)][n]+=1
            rest[diag.pop('selected_restoration_concept')]+=1
            for nm,v in diag.pop('spectral_top_grid_locations').items():band_samples[nm].append(v)
            max_private=max(max_private,max(v['private_update_error'] for v in diag['trace'].values()));fd.append(diag)
            print(f'seed {seed} fold {fold+1}/{a.folds} | {len(D)} candidates',flush=True)
        hashes[str(seed)]=h.hexdigest();runs.append({k:b.score(d.y[d.trusted],v[d.trusted]) for k,v in pred.items() if np.isfinite(v[d.trusted]).all()})
        # Common validity mask by concept across all probes; no cherry-picking individual views.
        dr={}
        for name,v in decoded.items():
            row=[]
            for i in range(X.shape[1]):
                m=d.trusted&validmask[:,i]&np.isfinite(v[:,i]);row.append(b.score(X[m,i],v[m,i])['R2'] if m.sum()>=10 and (X[m,i]>EPS).sum()>=a.min_positive and np.ptp(X[m,i])>EPS else np.nan)
            dr[name]=row
        dec_runs.append(dr);diag_runs.append(fd)
    keys=sorted(set.intersection(*(set(m) for m in runs)));metrics={k:{m:stat([r[k][m] for r in runs]) for m in ['R2','MAE','RMSE']} for k in keys}
    # paired mean of random controls per seed; don't choose best on test.
    for prefix in ['restore','remove']:
        kk=[k for k in keys if k.startswith(prefix+'/random')];
        if kk:
            name=prefix+'/random_mean';metrics[name]={m:stat([np.mean([r[k][m] for k in kk]) for r in runs]) for m in ['R2','MAE','RMSE']};
            for r in runs:r[name]={m:float(np.mean([r[k][m] for k in kk])) for m in ['R2','MAE','RMSE']}
    pairs={}
    for k in metrics:
        ref=None
        if k.startswith(('paired/','shuffled/','locked/paired/','locked/shuffled/')):ref='SF'
        if k.startswith('restore/'):ref='paired/1'
        if k.startswith('remove/'):ref='SF'
        if k.startswith('locked/restore/'):ref='locked/paired/1'
        if k.startswith('locked/remove/'):ref='SF'
        if k.startswith('Concept/'):ref=k.replace('Concept/','PCAwhite/')
        if ref in metrics:pairs[k+' minus '+ref]=stat([r[k]['R2']-r[ref]['R2'] for r in runs])
    for k,ref in [('restore/concept','restore/random_mean'),('remove/concept','remove/random_mean'),('paired_tuned','SF'),('paired_tuned','SG_tuned')]:
        if k in metrics and ref in metrics:pairs[k+' minus '+ref]=stat([r[k]['R2']-r[ref]['R2'] for r in runs])
    dk=sorted(set.intersection(*(set(r) for r in dec_runs)));dec={k:{n:stat([r[k][j] for r in dec_runs]) for j,n in enumerate(p.NAMES)} for k in dk}
    # Mean of fold-local signed correlations (canonical rank labels are not global axes).
    matkeys=['canonical_r','canonical_r_shuffled','canonical_partial_r','S_canonical_concepts','F_canonical_concepts','concept_agreement','concept_direct_r','canonical_common_strength','concept_partial_agreement','concept_specific_partial','stability_S','stability_F','stability_CCA']
    diagnostics={k:nanmean([nanmean([q[k] for q in seed]) for seed in diag_runs]).tolist() for k in matkeys}
    trace={}
    for lam in a.strengths:
        key=f'{lam:g}';trace[key]={m:stat([float(nanmean([q['trace'][key][m] for q in seed])) for seed in diag_runs]) for m in ['mismatch','rank','cliff','top1_gap']};trace[key]['canonical_r']=nanmean([nanmean([q['trace'][key]['canonical_r'] for q in seed]) for seed in diag_runs]).tolist();trace[key]['FTIR_canonical_concept_r']=nanmean([nanmean([q['trace'][key]['F_canonical_concepts'] for q in seed]) for seed in diag_runs]).tolist()
    # Compact semantic map summaries; report fold-local rank, not identity of a global axis.
    semantic=[]
    for q,row in enumerate(diagnostics['canonical_common_strength']):
        finite=[i for i,v in enumerate(row) if np.isfinite(v) and v>0];ix=sorted(finite,key=lambda i:row[i],reverse=True)[:5]
        semantic.append({'canonical_rank':q+1,'paired_r':diagnostics['canonical_r'][q],'partial_after_train_selected_anchor_r':diagnostics['canonical_partial_r'][q],'top_shared_concepts':[{'name':p.NAMES[i],'S_r':diagnostics['S_canonical_concepts'][q][i],'F_r':diagnostics['F_canonical_concepts'][q][i],'mean_signed_min_abs_r':row[i]} for i in ix]})
    concept_summary=[{'concept':n,'S_score_vs_descriptor_r':diagnostics['concept_direct_r'][0][i],'F_score_vs_descriptor_r':diagnostics['concept_direct_r'][1][i],'S_F_score_r':diagnostics['concept_agreement'][i],'S_F_partial_r':diagnostics['concept_partial_agreement'][i],'S_decoding_R2':dec['S'][n]['mean'],'F_decoding_R2':dec['F'][n]['mean'],'S_stability':diagnostics['stability_S'][i],'F_stability':diagnostics['stability_F'][i]} for i,n in enumerate(p.NAMES)]
    return {'canonical_semantic_map':semantic,'concept_direction_summary':concept_summary,'metrics':metrics,'paired_delta_R2':pairs,'chemical_decoding':dec,'direction_diagnostics':diagnostics,'alignment_trace':trace,'selected_anchors':{k:dict(v) for k,v in anchors.items()},'restoration_concept_frequency':dict(rest),'random_control_match_log_error_mean':float(np.mean([q['random_match_log_error'] for seed in diag_runs for q in seed])),'spectral_top_grid_bins_cm-1':{k:dict(Counter(str(int(round(w/100)*100)) for row in v for w in row).most_common(8)) for k,v in band_samples.items()},'selected_candidates':{k:dict(v) for k,v in choice.items()},'checks':{'partition_hashes':hashes,'structure_overlap':0,'max_private_update_error':max_private,'zero_alignment_equals_SF':True}}

def ref_check(root,a,r):
    if a.self_test:return {'status':'synthetic'}
    path=root/'4_latent_5a_2_outputs/4_latent_5a_2_co2_compact_latent_geometry_audit.json'
    if not path.exists():path=root/path.name
    if not path.exists():return {'status':'reference not found'}
    j=json.loads(path.read_text(encoding='utf-8-sig'));h=j.get('checks',{}).get('partition_hashes',{});matches={k:h[k]==v for k,v in r['checks']['partition_hashes'].items() if k in h}
    if matches and not all(matches.values()):raise ValueError('Partition mismatch against 5a_2: '+str(matches))
    return {'status':'matched' if matches else 'no shared hashes','matches':matches}

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.bool_):return bool(x)
    return x

def plot(r,p,a,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelsize':11,'axes.titlesize':12,'axes.linewidth':1.1,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8,'lines.linewidth':1.8,'lines.markersize':5,'savefig.facecolor':'white','figure.facecolor':'white'})
    fig,axes=plt.subplots(3,4,figsize=(20,13),layout='constrained');ax=axes.ravel();M=r['metrics'];D=r['direction_diagnostics'];C=r['chemical_decoding'];focus=[p.NAMES.index(n) for n in FOCUS];lam=a.strengths;lk=[f'{v:g}' for v in lam]
    def val(k,m='R2',s='mean'):
        v=M.get(k,{}).get(m,{}).get(s);return np.nan if v is None else v
    def cv(k,n):
        v=C.get(k,{}).get(n,{}).get('mean');return np.nan if v is None else v
    def hm(z,axis,xlab,ylab,label,vmin=-1,vmax=1,cmap='RdBu_r'):
        z=np.asarray(z,float);c=plt.get_cmap(cmap).copy();c.set_bad('#eeeeee');im=axis.imshow(np.ma.masked_invalid(z),aspect='auto',vmin=vmin,vmax=vmax,cmap=c,interpolation='nearest');axis.set_xticks(range(len(xlab)),xlab,rotation=55,ha='right');axis.set_yticks(range(len(ylab)),ylab);fig.colorbar(im,ax=axis,shrink=.72,label=label,pad=.02);return im
    chem=np.asarray(r['descriptor_correlation']);hm(chem[np.ix_(focus,focus)],ax[0],SHORT,SHORT,'Pearson r')
    k=len(D['canonical_r']);cl=[f'CV{i+1}' for i in range(k)];s=np.asarray(D['S_canonical_concepts'],float);f=np.asarray(D['F_canonical_concepts'],float)
    hm(s[:,focus].T,ax[1],cl,SHORT,'Held-out r');hm(f[:,focus].T,ax[2],cl,SHORT,'Held-out r')
    xx=np.arange(k);w=.25
    for j,(n,label) in enumerate([('canonical_r','Paired'),('canonical_r_shuffled','Shuffled fit'),('canonical_partial_r','Control anchor')]):ax[3].bar(xx+(j-1)*w,np.asarray(D[n],float),w,color=COL[j],label=label)
    ax[3].set_xticks(xx,cl);ax[3].set_ylabel('Held-out Pearson r');ax[3].axhline(0,color='.5',lw=.8);ax[3].legend()
    assoc=np.asarray([D['concept_direct_r'][0],D['concept_direct_r'][1],D['concept_agreement'],D['concept_partial_agreement'],D['concept_specific_partial'][0],D['concept_specific_partial'][1]],float)[:,focus]
    hm(assoc,ax[4],SHORT,['S vs RDKit','F vs RDKit','S-F scores','S-F | others','S | others','F | others'],'Held-out r')
    for i,(n,label) in enumerate([('stability_S','Structure'),('stability_F','FTIR')]):ax[5].plot(np.arange(len(focus)),np.asarray(D[n],float)[focus],marker='o',color=COL[i],label=label)
    ax[5].set_xticks(range(len(focus)),SHORT,rotation=55,ha='right');ax[5].set_ylabel('Coefficient cosine');ax[5].set_ylim(-.1,1.06);ax[5].legend(loc='lower left')
    z=np.array([[cv('aligned/'+l,n)-cv('aligned/0',n) for l in lk] for n in FOCUS]);hm(z,ax[6],lk,SHORT,'Δ held-out decoding R²',-.6,.6);ax[6].set_xlabel('Alignment strength λ')
    labs=['SF','paired/1','restore/concept','restore/random_mean','remove/concept','remove/random_mean'];xl=['Unaligned','Strong','Restore\nconcept','Restore\nrandom','Remove\nconcept','Remove\nrandom'];ax[7].bar(range(len(labs)),[val(k) for k in labs],yerr=[val(k,s='sd') for k in labs],color=[COL[0],COL[4],COL[1],COL[2],COL[1],COL[2]],capsize=3);ax[7].set_xticks(range(len(labs)),xl,rotation=30,ha='right');ax[7].set_ylabel('Item OOF R²');ax[7].axhline(0,color='.5',lw=.8)
    for j,name in enumerate(['Concept','PCA','PCAwhite','ShuffledConcept']):ax[8].errorbar(a.dims,[val(f'{name}/{k}') for k in a.dims],yerr=[val(f'{name}/{k}',s='sd') for k in a.dims],marker='o',capsize=3,color=COL[j],label=name)
    ax[8].axhline(val('SF'),color='.4',ls='--',label='Full SF');ax[8].set(xlabel='Matched dimension',ylabel='Item OOF R²');ax[8].legend()
    for j,name in enumerate(['paired','shuffled']):ax[9].errorbar(lam,[val(name+'/'+l) for l in lk],yerr=[val(name+'/'+l,s='sd') for l in lk],marker='o',capsize=3,color=COL[j],label=name)
    ax[9].plot(lam,[val('locked/paired/'+l) for l in lk],ls=':',marker='x',color=COL[3],label='Paired fixed KRR');ax[9].axhline(val('SG_tuned'),color=COL[4],ls='--',label='FG+S tuned');ax[9].set(xlabel='Alignment strength λ',ylabel='Item OOF R²');ax[9].legend()
    trace=r['alignment_trace'];ax[10].plot(lam,[trace[l]['mismatch']['mean'] for l in lk],color=COL[0],marker='o',label='Score mismatch');ax[10].set(xlabel='Alignment strength λ',ylabel='Canonical score MSE');ay=ax[10].twinx();ay.plot(lam,[trace[l]['top1_gap']['mean'] for l in lk],color=COL[4],marker='s',label='Top-1 gap');ay.set_ylabel('Nearest-neighbour property gap');ax[10].legend(loc='upper right');ay.legend(loc='lower left')
    dd=np.array([[cv('S',n),cv('F',n),cv('aligned/1',n),cv('fixed/1',n)] for n in FOCUS]);hm(dd,ax[11],['S','F','Aligned/refit','Aligned/fixed'],SHORT,'Held-out decoding R²')
    titles=['RDKit concept correlation','Structure canonical semantics','FTIR canonical semantics','Canonical alignment & controls','Chemical semantic alignment map','Concept direction stability','Chemical information tracing','Direction removal / restoration','Concept space vs matched PCA','Alignment response','Alignment and property geometry','Fixed vs refitted chemical probes']
    for i,z in enumerate(ax):
        z.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='bold');z.spines[['top','right']].set_visible(False)
        if i not in [0,1,2,4,6,11]:z.grid(axis='y',alpha=.12);z.set_axisbelow(True)
    fig.suptitle('4_latent_5b_1 | CO2 | Chemical direction alignment audit\nD4 matched | A+B test | frozen representations | nested grouped KRR'+(' | SYNTHETIC' if a.self_test else ''),fontsize=19,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','base4b5b1');p=load(root/'4_latent_5a_chemical_latent_probing.py','probe5a5b1')
    ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    if not ap.exists() and not a.audit_json:ap=root/ap.name
    a.audit_json=str(ap)
    if a.self_test:
        a.seeds=[40,42];a.folds=3;a.inner_folds=2;a.poly_dim=5;a.ftir_dim=5;a.cca_dim=2;a.dims=[2,4];a.alphas=[.1,1.];a.gammas=[.5,1.];a.fg_weights=[.1,.25];a.min_positive=2;a.random_controls=2;a.stability_repeats=2;a.strengths=[0,.5,1.];a.dpi=110;a.threads=2
    rng=np.random.default_rng(987);s=rng.normal(size=(30,6));f=rng.normal(size=(30,5));u,v=cca((s,),(f,),2,a.cca_reg);z=align((s,),(f,),u,v,1.)[0];np.testing.assert_allclose(z@v,s@u,atol=1e-8);Q=projection(v);np.testing.assert_allclose((z-f)@(np.eye(5)-Q@Q.T),0,atol=1e-8)
    with threadpool_limits(limits=a.threads):
        if a.self_test:d,X=p.self_data(b,a);source={'synthetic':True}
        else:d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids)
        assert len(X)==len(d.ids) and X.shape[1]==len(p.NAMES) and np.isfinite(X).all()
        r=run(b,p,d,X,a)
    r.update(stage=STAGE,target='log10(CO2 permeability / Barrer)',config=vars(a),source=source,coverage={'matched_items':len(d.ids),'spectra':len(d.raw),'groups':len(np.unique(d.groups)),'AB_test_items':int(d.trusted.sum()),'descriptors':len(p.NAMES)},descriptor_names=p.NAMES,descriptor_correlation=corr(X[d.trusted],X[d.trusted]),chemistry_checks=p.chemistry_tests(),protocol={
        'cohort':'4b D4 matched union structure groups, A+B scoring, C eligible for training; same row partitions and item centroid features.',
        'concepts':'Ridge decoders in train standardized fold-local PCA coordinates, fixed regularization. Valid train coverage required; correlated concepts not unique axes. Full RDKit correlation is descriptive only, not used for selection.',
        'cca':'Regularized covariance whitening then cross-covariance SVD; paired and train row-permuted controls. Signs oriented by strongest S train chemical association. Report fold-local correlations averaged first across folds then seeds, ranks may exchange; not global direction IDs. No test labels fit directions.',
        'conditional':'Train ridge residualization, canonical score agreement controlling strongest shared train-selected concept; concept-specific score agreement and descriptor correlations controlling other eligible descriptors. Partial associations are regularized linear diagnostics, not causal attribution.',
        'alignment':'Frozen standardized S and F; F updated only in canonical decoder span toward S scores. λ=1 score equality by construction, not evidence of prediction value. All λ values independently nested KRR tuned; tuned family selects λ inside inner CV. Locked controls reuse unaligned SF hyperparameters selected in inner CV. Fixed structural-to-spectral weight beta, spectral median distance rescaled on train after intervention.',
        'stability':'80% training group subsamples, outer train PCA coordinate system fixed. Probe coefficient cosine and CCA subspace-angle cosine; conditional stability, not across independently fitted PCA bases.',
        'restoration':'Train-only choose eligible concept with largest normalized fixed-probe error increase under strong alignment. Restore original F component along its decoder direction; removal from original F. Same-rank random direction controls chosen by approximate train projected variance/update energy matching; log match discrepancy recorded. Does not use target label to choose direction; not a physical causal claim.',
        'compression':'Concept score projection from identical calibrated joint S/F features; fixed candidate ordering with train rank screening. Compare equal k PCA, whitened PCA and shuffled-label concept space; all KRR hyperparameters and tuned dimension selected in inner CV. FG+S full baseline separately tuned, no structure descriptors directly added to concept/PCA comparison.',
        'spectral':'Top 3 absolute coefficients per fold after backprojecting standardized FTIR probe to training interpolation grid. JSON aggregates locations into 100 cm^-1 bins; diagnostic, not verified vibrational peak assignment. Nearby locations may represent one band.',
        'limits':'Repeated seeds and folds correlated. Rare concepts excluded from decoding; no PID, no fine-tuning, no information-theoretic or mesoscale identification. No claim that an optimum is internal or that high alignment proves useful chemical information.'})
    r['reference_5a_2_check']=ref_check(root,a,r);out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_5b_1_self_test_outputs' if a.self_test else '4_latent_5b_1_outputs');out.mkdir(parents=True,exist_ok=True);j=out/(STEM+'.json');im=out/(STEM+'.png');r=clean(r);plot(r,p,a,im);j.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(f'[done] {j} ({j.stat().st_size/1024:.1f} KiB)\n{im}',flush=True)

if __name__=='__main__':main()
