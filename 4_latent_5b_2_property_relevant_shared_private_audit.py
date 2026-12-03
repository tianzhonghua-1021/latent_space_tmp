#!/usr/bin/env python
"""Bath CO2: operational shared/residual subspace and conditional prediction audit.
Requires the existing 4_latent_4b and 4_latent_5a scripts and their inputs.
One PNG + one JSON. All learned transforms and candidate selection are fold-local.
CCA residual != statistical independence; predictive gain != information-theoretic PID.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_5b_2_property_relevant_shared_private_audit'
STEM='4_latent_5b_2_co2_property_relevant_shared_private_audit'
EPS=1e-10
FOCUS=['aromatic_atom_frac','conjugated_bond_frac','ring_atom_frac','aliphatic_CH2','carbonyl','ester','amide','ether','backbone_atom_frac','backbone_rotatable_frac','hbd_per_heavy','tpsa_per_heavy']
SHORT=['Aromatic','Conjugated','Ring','CH2','Carbonyl','Ester','Amide','Ether','Backbone','Rotatable','HBD','TPSA']
COL=['#406D9B','#228577','#BE8844','#8D73AD','#B75C61','#637580']

def load(path,name):
    if not path.exists(): raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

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

def valid_cols(X,p,a):
    valid=(X.std(0)>EPS)&((X>EPS).sum(0)>=a.min_positive);valid[:len(p.SMARTS)]&=((X[:,:len(p.SMARTS)]<=EPS).sum(0)>=a.min_positive);return valid

def projection(w):
    u,s,_=np.linalg.svd(w,full_matrices=False);k=int(np.sum(s>max(EPS,s[0]*1e-8))) if len(s) else 0;return u[:,:k]

def concept_probe(pair,x,a):return Ridge(alpha=a.probe_alpha).fit(pair[0],x)

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.bool_):return bool(x)
    return x

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','input-dir','checkpoint','audit-json','output-dir','reference-json'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed')
    for k,v in {'seeds':[40,42,123,2025,2026],'dims':[4,8,12]}.items():p.add_argument('--'+k,nargs='+',type=int,default=v)
    for k,v in {'folds':5,'inner-folds':4,'threads':4,'batch-size':64,'poly-dim':32,'ftir-dim':24,'cca-dim':4,'min-positive':5,'dpi':600,'random-controls':3,'stability-repeats':4}.items():p.add_argument('--'+k,type=int,default=v)
    for k,v in {'alphas':[.1,1,10],'gammas':[.25,1,4],'fg-weights':[.1,.25,.5],'betas':[.25,.5,.75],'f-weights':[.1,.25,.5]}.items():p.add_argument('--'+k,nargs='+',type=float,default=v)
    for k,v in {'probe-alpha':10.,'cca-reg':.25,'control-alpha':10.,'beta':.75}.items():p.add_argument('--'+k,type=float,default=v)
    p.add_argument('--self-test',action='store_true',help='Run synthetic data through the real upstream modules')
    a=p.parse_args();a.skip_historical=True;a.skip_krr=False;a.iterations=400;a.alpha=10.;a.mapping_alpha=10.;a.regressor='ridge';a.strengths=[0.,.1,.25,.5,.75,1.]
    if min(a.folds,a.inner_folds)<2 or min(a.threads,a.batch_size,a.poly_dim,a.ftir_dim,a.cca_dim,a.min_positive,a.dpi,a.random_controls)<1:p.error('Invalid integer parameters')
    if min(a.alphas+a.gammas+[a.probe_alpha,a.cca_reg,a.control_alpha])<=0 or not all(0<w<1 for w in a.fg_weights+a.f_weights+[a.beta]):p.error('Invalid numeric parameters')
    if len(set(a.seeds))!=len(a.seeds):p.error('Duplicate seeds')
    return a


def split_pair(pair,q):
    # q is an orthonormal basis in the actual calibrated baseline coordinates.
    # Use complementary orthonormal coordinates, not a redundant full-size residual.
    if q.shape[1]>=q.shape[0]:raise ValueError('CCA rank must be smaller than both latent dimensions')
    full=np.linalg.qr(q,mode='complete')[0];q=full[:,:q.shape[1]];r=full[:,q.shape[1]:]
    shared=tuple(x@q for x in pair);private=tuple(x@r for x in pair)
    err=max(float(np.max(np.abs(x-s@q.T-t@r.T))) for x,s,t in zip(pair,shared,private))
    if err>1e-8:raise AssertionError(f'Reconstruction error {err}')
    return shared,private,err


def scale_std(x):return np.where(x.std(0)>EPS,x.std(0),1.)

def sumdist(*terms):return tuple(sum(w*d[i] for w,d in terms) for i in range(2))

def maxerr(a,b):return max(float(np.max(np.abs(x-y))) for x,y in zip(a,b))


def squared_distances(pair):
    tr,te=(np.asarray(v,dtype=np.float64) for v in pair)
    return cdist(tr,tr,'sqeuclidean'),cdist(te,tr,'sqeuclidean')


def check_distance(got,want,label):
    for x,y in zip(got,want):
        if not np.allclose(x,y,rtol=1e-7,atol=1e-8):
            raise AssertionError(f'{label}: max absolute distance error {maxerr(got,want):.6g}')
    return maxerr(got,want)


def distance_contract(pair,upstream,label):
    # Learn the upstream distance convention on TRAIN distances only. The same
    # scalar/power must reproduce held-out distances too; never renormalize a
    # projected block or fit the scale on a validation/test set.
    raw=squared_distances(pair)
    tr=np.asarray(upstream[0],dtype=np.float64)
    mask=raw[0]>EPS
    if not np.any(mask):
        raise ValueError(f'{label}: all training distances are zero; cannot verify distance convention')
    for power in (1.,.5):
        scale=float(np.median(tr[mask]/raw[0][mask]**power))
        if not np.isfinite(scale) or scale<=0:continue
        def convert(dd,scale=scale,power=power):
            return tuple(scale*np.maximum(q,0.)**power for q in dd)
        predicted=convert(raw)
        if all(np.allclose(x,y,rtol=1e-7,atol=1e-8) for x,y in zip(predicted,upstream)):
            return raw,convert,{'metric':'sqeuclidean' if power==1. else 'euclidean','scale':scale,'max_error':maxerr(predicted,upstream)}
    raise ValueError(f'{label}: upstream b.distance is not a scalar multiple of Euclidean or squared Euclidean distance. Inspect 4_latent_4b distance() before using this audit; no unchecked reconstruction will be used.')


def pca_basis(pair,k):return np.linalg.svd(pair[0]-pair[0].mean(0),full_matrices=False)[2][:k].T


def build(b,p,d,X,a,tr,te,seed,diagnostic=False):
    f=d.features(tr,te,a,'item');it=np.searchsorted(d.ids,f['ti']);ie=np.searchsorted(d.ids,f['vi'])
    assert np.array_equal(d.ids[it],f['ti']) and np.array_equal(d.ids[ie],f['vi'])
    assert not set(d.groups[it])&set(d.groups[ie]);x,z=X[it],X[ie];valid=valid_cols(x,p,a);mask=d.trusted[ie]
    rng=np.random.default_rng(seed)
    # Exact 5b_1 calibrated baseline blocks.
    S0=normblock(b.scale(*f['s'],0));F=standard(f['v']);F0=normblock(F);G0=normblock(standard((x,z)))
    S=standard(S0);FF=standard(F0)
    k=min(a.cca_dim,S0[0].shape[1]-1,F0[0].shape[1]-1,len(x)-1)
    if k<1:raise ValueError('Insufficient dimensions for shared/residual decomposition')
    U,V=cca(S,FF,k,a.cca_reg)
    # Map standardized CCA linear functionals back into calibrated geometry before QR.
    QS=projection(U/scale_std(S0[0])[:,None]);QF=projection(V/scale_std(F0[0])[:,None]);assert QS.shape[1]==QF.shape[1]==k
    shS,prS,es=split_pair(S0,QS);shF,prF,ef=split_pair(F0,QF)
    D={};families=defaultdict(list);meta={};blocks={}
    def dist(v):return b.distance(*v)
    def add(n,dd,family=None,**kwargs):
        D[n]=dd;families[family or n].append(n);meta[n]=kwargs
    # Baselines must preserve the upstream distance() convention EXACTLY.
    # Its output can be normalized independently per call, or Euclidean rather
    # than squared Euclidean. Only raw squared Euclidean distances are additive.
    ds,df,dg=map(dist,(S0,F0,G0));beta=a.beta
    sf_pair=join((beta,S0),(1-beta,F0));sf=dist(sf_pair)
    rs,convert_s,contract_s=distance_contract(S0,ds,'S')
    rf,convert_f,contract_f=distance_contract(F0,df,'F')
    rsf,convert_sf,contract_sf=distance_contract(sf_pair,sf,'SF')
    rss,rsp,rfs,rfp=map(squared_distances,(shS,prS,shF,prF))
    raw_full=sumdist((beta,rss),(beta,rsp),(1-beta,rfs),(1-beta,rfp))
    eraw=max(check_distance(sumdist((1,rss),(1,rsp)),rs,'S raw squared reconstruction'),
             check_distance(sumdist((1,rfs),(1,rfp)),rf,'F raw squared reconstruction'),
             check_distance(raw_full,rsf,'SF raw squared reconstruction'))
    full=convert_sf(raw_full)
    e=check_distance(full,sf,'SF upstream distance reconstruction')
    dss,dsp=convert_s(rss),convert_s(rsp);dfs,dfp=convert_f(rfs),convert_f(rfp)
    def sf_distance(sq_s,sq_f):return convert_sf(sumdist((beta,sq_s),(1-beta,sq_f)))
    add('S',ds);add('F',df);add('FG',dg);add('SF',sf);add('ReconstructedSF',full)
    add('SGF_fixed',dist(join((.45,S0),(.30,G0),(.25,F0))))
    for n,dd in [('S_shared',dss),('S_private',dsp),('F_shared',dfs),('F_private',dfp),('Shared',sf_distance(rss,rfs)),('Both_private',sf_distance(rsp,rfp)),('Shared_plus_Sprivate',sf_distance(rs,rfs)),('Shared_plus_Fprivate',sf_distance(rss,rf))]:add(n,dd)
    # Match parent geometry and rank in all controls. Do NOT call upstream
    # distance() on components, which may apply a new component-specific scale.
    controls={}
    for name in ['PCA']+[f'Random{i+1}' for i in range(a.random_controls)]:
        if name=='PCA':qs,qf=pca_basis(S0,k),pca_basis(F0,k)
        else:qs=np.linalg.qr(rng.normal(size=(S0[0].shape[1],k)))[0];qf=np.linalg.qr(rng.normal(size=(F0[0].shape[1],k)))[0]
        s1,s2,_=split_pair(S0,qs);f1,f2,_=split_pair(F0,qf);c1,c2,c3,c4=map(squared_distances,(s1,s2,f1,f2));controls[name]=(convert_s(c1),convert_s(c2),convert_f(c3),convert_f(c4))
        check_distance(sumdist((1,c1),(1,c2)),rs,name+' S raw squared reconstruction')
        check_distance(sumdist((1,c3),(1,c4)),rf,name+' F raw squared reconstruction')
        add(name+'_shared',sf_distance(c1,c3));add(name+'_private',sf_distance(c2,c4))
    # Identical nested grids for S+FG and S+FG+each candidate F block.
    # F weight is strictly positive for conditional comparisons; separate gate includes wF=0.
    variants={'FullF':df,'SharedF':dfs,'PrivateF':dfp,'PCAprivateF':controls['PCA'][3]}
    variants.update({n+'privateF':v[3] for n,v in controls.items() if n.startswith('Random')})
    for wg in a.fg_weights:
        sg=sumdist((1-wg,ds),(wg,dg));bn=f'SG/{wg:g}';add(bn,sg,'SG_tuned',wg=wg,wf=0.,variant='none');families['SG_gate'].append(bn)
        for variant,dd in variants.items():
            for wf in a.f_weights:
                n=f'SG+{variant}/{wg:g}/{wf:g}';add(n,sumdist((1-wf,sg),(wf,dd)),f'SG+{variant}',wg=wg,wf=wf,variant=variant)
        # only scientifically motivated private F vs no F in the gate
                if variant=='PrivateF':families['SG_gate'].append(n)
    diag={'ie':ie,'valid':valid,'reconstruction_error':max(es,ef),'distance_error':e,'raw_squared_distance_error':eraw,'distance_contract':{'S':contract_s,'F':contract_f,'SF':contract_sf},'k':k}
    if diagnostic:
        # CCA relevance of residual coordinates: train fit, test score; not independence test.
        def can(ss,ff):
            ss=standard(ss);ff=standard(ff);u,v=cca(ss,ff,min(k,ss[0].shape[1],ff[0].shape[1]),a.cca_reg)
            return np.diag(corr((ss[1]@u)[mask],(ff[1]@v)[mask])).tolist() if mask.sum()>=3 else [np.nan]*u.shape[1]
        diag['canonical_r']=np.diag(corr((S[1]@U)[mask],(FF[1]@V)[mask])).tolist() if mask.sum()>=3 else [np.nan]*k
        perm=rng.permutation(len(x));ur,vr=cca(S,FF,k,a.cca_reg,perm);diag['shuffled_r']=np.diag(corr((S[1]@ur)[mask],(FF[1]@vr)[mask])).tolist() if mask.sum()>=3 else [np.nan]*k
        diag['residual_canonical_r']=can(prS,prF)
        diag['energy_fraction']=[float(np.sum(shS[0]**2)/max(EPS,np.sum(S0[0]**2))),float(np.sum(shF[0]**2)/max(EPS,np.sum(F0[0]**2)))]
        diag['decoded']={}
        for n,v in [('S',standard(f['s'])),('F',F),('S_shared',standard(shS)),('S_private',standard(prS)),('F_shared',standard(shF)),('F_private',standard(prF))]:
            diag['decoded'][n]=concept_probe(v,x,a).predict(v[1])
        # Same coefficient backprojection procedure as 5b_1, in original FTIR PCA basis.
        pf=concept_probe(F,x,a);g=b.grid(d.raw,tr);xt=b.agg(b.resample(d.raw,tr,g),d.items[tr],f['ti']);fpca=b.pca(xt,a.ftir_dim)
        # Reconstruct the PCA scores to check whether refitting reproduces the feature basis.
        xp=fpca.transform(xt);actual=f['v'][0]
        # Accept identical PCA coordinates up to per-component sign/scale/offset.
        # Standardized probe inputs are invariant to positive scale and offset.
        basis_ok=False;sign=None
        if xp.shape==actual.shape:
            xpz=standard((xp,xp))[0];az=F[0];sign=np.where(np.sum(xpz*az,axis=0)<0,-1.,1.)
            basis_ok=np.allclose(xpz*sign,az,rtol=1e-5,atol=1e-7)
        diag['spectral_basis_verified']=bool(basis_ok);diag['spectral_bins']={}
        if basis_ok:
            rawW=(pf.coef_*sign/scale_std(xp))@fpca.components_
            for nm in FOCUS:
                ix=p.NAMES.index(nm)
                if valid[ix]:
                    peaks=np.argsort(np.abs(rawW[ix]))[-3:][::-1];diag['spectral_bins'][nm]=[int(round(float(g[i])/100)*100) for i in peaks]
    return f,D,dict(families),meta,diag


def tune(b,a,inner):
    common=set.intersection(*(set(t[1]) for t in inner));loss=defaultdict(float)
    for f,D,_,_,_ in inner:
        for name in sorted(common):
            for gam in a.gammas:
                for al in a.alphas:
                    r=f['ye']-b.kp(D[name],f['yt'],gam,al);loss[name,gam,al]+=float(r@r)
    return {fam:min(((n,g,al) for n in names if n in common for g in a.gammas for al in a.alphas),key=lambda t:(round(loss[t],12),-t[2],str(t))) for fam,names in inner[0][2].items() if any(t in common for t in names)}


def run(b,p,d,X,a):
    N=len(d.ids);runs=[];georuns=[];decruns=[];diags=[];hashes={};selection_log=defaultdict(Counter);weight_log=defaultdict(Counter);spectral=defaultdict(Counter);spectral_n=Counter();fold_log=[]
    for seed in a.seeds:
        pred={};geo={};decoded={};validmask=np.zeros_like(X,dtype=bool);fd=[];h=hashlib.sha256()
        for fold,(tr,te) in enumerate(b.splits(d.rg,seed,a.folds)):
            assert not set(d.rg[tr])&set(d.rg[te]) and not set(d.items[tr])&set(d.items[te]);h.update(np.asarray(te,dtype='<i8').tobytes());s=seed+1009*(fold+1)
            f,D,F,meta,diag=build(b,p,d,X,a,tr,te,s,True);ie=diag.pop('ie');validmask[ie]=diag.pop('valid');inn=[]
            if seed==a.seeds[0] and fold==0:
                print('[distance contract] '+', '.join(f"{n}: {v['metric']} (scale={v['scale']:.6g})" for n,v in diag['distance_contract'].items())+f" | raw reconstruction={diag['raw_squared_distance_error']:.2e} | upstream reconstruction={diag['distance_error']:.2e}",flush=True)
            for i,(tt,vv) in enumerate(b.splits(d.rg[tr],s,a.inner_folds)):
                assert not set(d.rg[tr[tt]])&set(d.rg[te]) and not set(d.rg[tr[vv]])&set(d.rg[te]);inn.append(build(b,p,d,X,a,tr[tt],tr[vv],s+7919*(i+1)))
            sel=tune(b,a,inn);_,g0,al0=sel['SF'];sel['ReconstructedSF']=('ReconstructedSF',g0,al0);fl={}
            for fam,(name,g,al) in sel.items():
                if name not in D:continue
                pred.setdefault(fam,np.full(N,np.nan))[ie]=b.kp(D[name],f['yt'],g,al)
                m=meta[name];selection_log[fam][name]+=1
                if 'wf' in m:weight_log[fam][f"{m['wf']:g}"]+=1
                near=np.argmin(D[name][1],axis=1);gap=np.abs(f['ye']-f['yt'][near]);geo.setdefault(fam,np.full(N,np.nan))[ie]=gap
                fl[fam]={'candidate':name,'gamma':g,'alpha':al,**m}
            # Exact distance reconstruction implies identical predictions with locked SF parameters.
            _,g,al=sel['SF'];np.testing.assert_allclose(b.kp(D['SF'],f['yt'],g,al),b.kp(D['ReconstructedSF'],f['yt'],g,al),atol=1e-7,rtol=1e-7)
            for n,v in diag.pop('decoded').items():decoded.setdefault(n,np.full_like(X,np.nan))[ie]=v
            for n,v in diag.pop('spectral_bins').items():spectral[n].update(v);spectral_n[n]+=1
            fd.append(diag);fold_log.append({'seed':seed,'fold':fold+1,'selection':fl,'test_items':len(ie),'trusted_test_items':int(d.trusted[ie].sum()),'distance_contract':diag['distance_contract'],'raw_squared_distance_error':diag['raw_squared_distance_error'],'distance_error':diag['distance_error']})
            print(f'seed {seed} fold {fold+1}/{a.folds} | {len(D)} candidates',flush=True)
        hashes[str(seed)]=h.hexdigest();mask=d.trusted
        rr={n:b.score(d.y[mask],v[mask]) for n,v in pred.items() if np.isfinite(v[mask]).all()};gg={n:{'top1_gap':float(v[mask].mean()),'cliff_ratio':float((v[mask]>=1).mean())} for n,v in geo.items() if np.isfinite(v[mask]).all()}
        # Aggregate metrics of independently tuned random controls, not ensemble predictions.
        for stem,suffix in [('Random_shared_mean','_shared'),('Random_private_mean','_private'),('SG+RandomprivateF_mean','privateF')]:
            prefix='SG+Random' if stem.startswith('SG+') else 'Random';ks=[n for n in rr if n.startswith(prefix) and n.endswith(suffix)]
            if len(ks)==a.random_controls:
                rr[stem]={m:float(np.mean([rr[n][m] for n in ks])) for m in ['R2','MAE','RMSE']};gg[stem]={m:float(np.mean([gg[n][m] for n in ks])) for m in ['top1_gap','cliff_ratio']}
        runs.append(rr);georuns.append(gg);diags.append(fd)
        dr={}
        for n,v in decoded.items():
            row=[]
            for j in range(X.shape[1]):
                m=mask&validmask[:,j]&np.isfinite(v[:,j]);row.append(b.score(X[m,j],v[m,j])['R2'] if m.sum()>=10 and (X[m,j]>EPS).sum()>=a.min_positive and np.ptp(X[m,j])>EPS else np.nan)
            dr[n]=row
        decruns.append(dr)
    # Average random-replicate fold counts, rather than display a missing/zero bar.
    random_weight_keys=[k for k in weight_log if k.startswith('SG+Random') and k.endswith('privateF')]
    if len(random_weight_keys)==a.random_controls:
        weight_log['SG+RandomprivateF_mean']=Counter({w:float(np.mean([weight_log[k].get(w,0) for k in random_weight_keys])) for w in {w for k in random_weight_keys for w in weight_log[k]}})
    keys=sorted(set.intersection(*(set(r) for r in runs)));metrics={n:{m:stat([r[n][m] for r in runs]) for m in ['R2','MAE','RMSE']} for n in keys};geometry={n:{m:stat([r[n][m] for r in georuns]) for m in ['top1_gap','cliff_ratio']} for n in keys if all(n in r for r in georuns)}
    comparisons=[(n,'SG_tuned') for n in keys if n.startswith('SG+') or n=='SG_gate']+[(n,'SF') for n in ['Shared','Both_private','Shared_plus_Sprivate','Shared_plus_Fprivate','ReconstructedSF']]+[('Shared','Random_shared_mean'),('Shared','PCA_shared'),('Both_private','Random_private_mean'),('Both_private','PCA_private'),('SG+PrivateF','SG+FullF'),('SG+PrivateF','SG+SharedF'),('SG+PrivateF','SG+RandomprivateF_mean'),('SG+PrivateF','SG+PCAprivateF'),('Shared_plus_Sprivate','S'),('Shared_plus_Fprivate','F')]
    delta={}
    for n,ref in comparisons:
        if n not in metrics or ref not in metrics:continue
        v=[r[n]['R2']-r[ref]['R2'] for r in runs];delta[n+' minus '+ref]={**stat(v),'positive_seeds':int(sum(q>0 for q in v)),'negative_seeds':int(sum(q<0 for q in v))}
    dec={n:{name:stat([r[n][j] for r in decruns]) for j,name in enumerate(p.NAMES)} for n in decruns[0]}
    diagflat=[q for fd in diags for q in fd]
    summary={n:nanmean([nanmean([q[n] for q in fd]) for fd in diags]).tolist() for n in ['canonical_r','shuffled_r','residual_canonical_r','energy_fraction']}
    return {'metrics':metrics,'paired_delta_R2':delta,'geometry':geometry,'chemical_decoding':dec,'direction_diagnostics':summary,'spectral_top_grid_bins_cm-1':{n:dict(sorted(v.items())) for n,v in spectral.items()},'spectral_eligible_folds':dict(spectral_n),'spectral_basis_verified_folds':sum(q['spectral_basis_verified'] for q in diagflat),'spectral_total_folds':len(diagflat),'selected_candidates':{n:dict(v) for n,v in selection_log.items()},'selected_F_weights':{n:dict(v) for n,v in weight_log.items()},'fold_selection':fold_log,'checks':{'partition_hashes':hashes,'structure_overlap':0,'max_reconstruction_error':max(q['reconstruction_error'] for q in diagflat),'max_distance_reconstruction_error':max(q['distance_error'] for q in diagflat),'max_raw_squared_distance_reconstruction_error':max(q['raw_squared_distance_error'] for q in diagflat),'upstream_distance_metrics':{n:dict(Counter(q['distance_contract'][n]['metric'] for q in diagflat)) for n in ['S','F','SF']},'locked_SF_predictions_equal':True,'cca_ranks':dict(Counter(q['k'] for q in diagflat))}}


def reference(root,a,r):
    if a.self_test:return {'status':'synthetic'}
    name='4_latent_5b_1_co2_chemical_direction_alignment_audit.json';path=Path(a.reference_json).resolve() if a.reference_json else root/'4_latent_5b_1_outputs'/name
    if not path.exists() and not a.reference_json:path=root/name
    if not path.exists():
        if a.reference_json:raise FileNotFoundError(path)
        return {'status':'reference not found','expected':str(path)}
    j=json.loads(path.read_text(encoding='utf-8-sig'));h=j.get('checks',{}).get('partition_hashes',{});matches={k:h.get(k)==v for k,v in r['checks']['partition_hashes'].items()};shared=set(h)&set(matches)
    if any(not matches[k] for k in shared):raise ValueError('Partition mismatch against 5b_1: '+str(matches))
    c=j.get('config',{});cfgkeys=['poly_dim','ftir_dim','folds','inner_folds','alphas','gammas','fg_weights','beta','attachment_mode'];same=all(c.get(k)==getattr(a,k) for k in cfgkeys)
    diffs={};same_seed_order=c.get('seeds')==a.seeds
    for n,old in [('S','S'),('F','F'),('FG','FG'),('SF','SF'),('SG_tuned','SG_tuned'),('SGF_fixed','SGF')]:
        if old in j.get('metrics',{}) and n in r['metrics']:
            x=r['metrics'][n]['R2'];y=j['metrics'][old]['R2'];diffs[n]={'new':x['mean'],'old':y['mean'],'delta':x['mean']-y['mean']}
            if same_seed_order:diffs[n]['max_abs_per_seed_delta']=float(np.max(np.abs(np.asarray(x['per_seed'])-np.asarray(y['per_seed']))))
    exact=bool(diffs) and all(abs(v['delta'])<1e-7 and v.get('max_abs_per_seed_delta',np.inf)<1e-7 for v in diffs.values())
    return {'status':'matched' if shared==set(matches) else 'partial/no matching seed IDs','path':str(path),'partition_matches':matches,'same_core_config':same,'same_seed_order':same_seed_order,'baseline_reproduced':exact if same and same_seed_order and all(matches.values()) else None,'baseline_R2_comparison':diffs}


def plot(r,p,a,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8,'savefig.facecolor':'white','figure.facecolor':'white'})
    fig,axes=plt.subplots(3,4,figsize=(21,13),layout='constrained');ax=axes.ravel();M=r['metrics'];D=r['direction_diagnostics'];C=r['chemical_decoding'];G=r['geometry'];P=r['paired_delta_R2']
    def val(n,m='R2',s='mean',source=M):
        v=source.get(n,{}).get(m,{}).get(s);return np.nan if v is None else v
    def bars(axis,keys,labs,metric='R2',source=M):
        x=np.arange(len(keys));axis.bar(x,[val(n,metric,source=source) for n in keys],yerr=[val(n,metric,'sd',source) for n in keys],color=[COL[i%len(COL)] for i in x],capsize=3);axis.set_xticks(x,labs,rotation=35,ha='right');axis.set_ylabel('Item OOF R²' if metric=='R2' else metric);axis.axhline(0,color='.5',lw=.7)
    def hm(z,axis,xlab,ylab,label,vmin=-1,vmax=1,cmap='RdBu_r'):
        c=plt.get_cmap(cmap).copy();c.set_bad('#eeeeee');im=axis.imshow(np.ma.masked_invalid(np.asarray(z,float)),aspect='auto',vmin=vmin,vmax=vmax,cmap=c,interpolation='nearest');axis.set_xticks(range(len(xlab)),xlab,rotation=50,ha='right');axis.set_yticks(range(len(ylab)),ylab);fig.colorbar(im,ax=axis,shrink=.72,label=label,pad=.02)
    bars(ax[0],['S','F','FG','SF','SG_tuned','SGF_fixed'],['S','F','FG','SF','SG tuned','SGF fixed'])
    keys=['S_shared','F_shared','Shared','S_private','F_private','Both_private','Shared_plus_Sprivate','Shared_plus_Fprivate','ReconstructedSF'];labs=['S sh','F sh','Both sh','S res','F res','Both res','Sh+S res','Sh+F res','Full recon'];bars(ax[1],keys,labs);ax[1].axhline(val('SF'),ls='--',color='.4',label='SF');ax[1].legend()
    ck=['SG_tuned','SG+FullF','SG+SharedF','SG+PrivateF','SG+PCAprivateF','SG+RandomprivateF_mean','SG_gate'];cl=['SG','+Full F','+Shared F','+Residual F','+PCA res','+Random res','Gated res'];bars(ax[2],ck,cl);ax[2].axhline(val('SG_tuned'),ls='--',color='.4')
    for i,n in enumerate(ck[1:]):
        v=P.get(n+' minus SG_tuned',{}).get('per_seed',[]);v=np.asarray(v,float);ax[3].scatter(np.full(len(v),i)+np.linspace(-.11,.11,len(v)),v,color=COL[i%len(COL)],s=24,alpha=.8);ax[3].plot([i-.22,i+.22],[np.mean(v)]*2,color='black',lw=1.5) if len(v) else None
    ax[3].set_xticks(range(len(ck)-1),cl[1:],rotation=40,ha='right');ax[3].axhline(0,color='.4');ax[3].axhline(.02,color='.4',ls=':',label='ΔR² = +0.02');ax[3].set_ylabel('Paired seed ΔR² vs SG');ax[3].legend()
    x=np.arange(2);w=.25
    for j,(lab,prefix) in enumerate([('CCA',''),('PCA','PCA_'),('Random mean','Random_')]):
        keys=['Shared','Both_private'] if not prefix else ([prefix+'shared',prefix+'private'] if j==1 else ['Random_shared_mean','Random_private_mean']);ax[4].bar(x+(j-1)*w,[val(n) for n in keys],w,yerr=[val(n,s='sd') for n in keys],capsize=2,color=COL[j],label=lab)
    ax[4].set_xticks(x,['Shared span','Complement']);ax[4].set_ylabel('Item OOF R²');ax[4].axhline(0,color='.5',lw=.7);ax[4].legend()
    xx=np.arange(len(ck));ax[5].bar(xx,[val(n,'top1_gap',source=G) for n in ck],color=COL[0],alpha=.8,yerr=[val(n,'top1_gap','sd',G) for n in ck],capsize=2);ax[5].set_xticks(xx,cl,rotation=40,ha='right');ax[5].set_ylabel('Top-1 property gap');ay=ax[5].twinx();ay.plot(xx,[100*val(n,'cliff_ratio',source=G) for n in ck],color=COL[4],marker='o');ay.set_ylabel('Cliff ratio (%)',color=COL[4]);ax[5].set_ylim(bottom=0)
    x=np.arange(len(D['canonical_r']));w=.25
    for j,(n,lab) in enumerate([('canonical_r','Paired'),('shuffled_r','Shuffled fit'),('residual_canonical_r','Residual refit')]):ax[6].bar(x+(j-1)*w,np.asarray(D[n],float),w,color=COL[j],label=lab)
    ax[6].set_xticks(x,[f'CV{i+1}' for i in x]);ax[6].set_ylabel('Held-out Pearson r');ax[6].axhline(0,color='.5');ax[6].legend()
    vkeys=['S','S_shared','S_private','F','F_shared','F_private'];hm([[C[n][c]['mean'] for n in vkeys] for c in FOCUS],ax[7],['S','S sh','S res','F','F sh','F res'],SHORT,'Held-out decoding R²')
    # Per-concept fractions of top-3 coefficient locations, NOT peak intensities.
    spec=r['spectral_top_grid_bins_cm-1'];nf=r['spectral_eligible_folds'];bins=sorted({int(k) for v in spec.values() for k in v},reverse=True)
    if bins:
        # Include empty intermediate bins, so the wavenumber axis is linear.
        bins=list(range(max(bins),min(bins)-1,-100));imdata=np.array([[float(spec.get(n,{}).get(str(b),0))/(3*nf[n]) if nf.get(n,0) else np.nan for b in bins] for n in FOCUS]);cmap=plt.get_cmap('YlOrRd').copy();cmap.set_bad('#eeeeee');im=ax[8].imshow(np.ma.masked_invalid(imdata),aspect='auto',interpolation='nearest',cmap=cmap,vmin=0,vmax=1,extent=[bins[0]+50,bins[-1]-50,len(FOCUS)-.5,-.5]);ax[8].set_yticks(range(len(SHORT)),SHORT);ax[8].set_xlabel('Wavenumber (cm⁻¹)');fig.colorbar(im,ax=ax[8],shrink=.72,label='Fraction of top-3 bins');ax[8].text(.02,.02,f"Verified PCA basis: {r['spectral_basis_verified_folds']}/{r['spectral_total_folds']} folds",transform=ax[8].transAxes,fontsize=8,bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
    else:ax[8].text(.5,.5,'No verified FTIR basis\nNo spectral attribution shown',ha='center',va='center',transform=ax[8].transAxes);ax[8].set_axis_off()
    weights=r['selected_F_weights'];wk=ck[1:];ww=sorted({float(k) for n in wk for k in weights.get(n,{})});bottom=np.zeros(len(wk));xx=np.arange(len(wk))
    for i,wgt in enumerate(ww):
        z=np.array([weights.get(n,{}).get(f'{wgt:g}',0) for n in wk]);ax[9].bar(xx,z,bottom=bottom,label=f'{wgt:g}',color=COL[i%len(COL)]);bottom+=z
    ax[9].set_xticks(xx,cl[1:],rotation=40,ha='right');ax[9].set_ylabel('Outer fold count (random mean)');ax[9].legend(title='F weight',ncol=2)
    e=np.asarray(D['energy_fraction']);ax[10].bar([0,1],e,color=COL[2],label='Shared span');ax[10].bar([0,1],1-e,bottom=e,color=COL[0],label='Complement');ax[10].set_xticks([0,1],['Structure','FTIR']);ax[10].set_ylim(0,1.05);ax[10].set_ylabel('Train squared-energy fraction');ax[10].legend()
    ax[11].axis('off');checks=r['checks'];ref=r['reference_5b_1_check'];lines=[f"Items / groups: {r['coverage']['matched_items']} / {r['coverage']['groups']}",f"A+B scored: {r['coverage']['AB_test_items']}",f"CV: {a.folds} outer × {a.inner_folds} inner × {len(a.seeds)} seeds",f"Latent dims: {a.poly_dim} S / {a.ftir_dim} F",f"CCA rank counts: {checks['cca_ranks']}",f"Max reconstruction error: {checks['max_reconstruction_error']:.2e}",f"Max raw squared distance error: {checks['max_raw_squared_distance_reconstruction_error']:.2e}",f"Max upstream distance error: {checks['max_distance_reconstruction_error']:.2e}",f"Locked SF predictions equal: {checks['locked_SF_predictions_equal']}",f"5b_1 partitions: {ref['status']}",f"5b_1 baseline match: {ref.get('baseline_reproduced','n/a')}",f"FTIR PCA basis verified: {r['spectral_basis_verified_folds']}/{r['spectral_total_folds']}", 'Residual ≠ independent/private information', 'Seed SD ≠ independent-repeat uncertainty'];ax[11].text(.02,.96,'\n'.join(lines),transform=ax[11].transAxes,va='top',fontsize=10,linespacing=1.6)
    titles=['Baseline reproduction','Shared / residual ablation','Conditional FTIR contribution','Paired conditional gains','Dimension-matched controls','Property neighbourhood geometry','Residual cross-modal association','Chemical information by subspace','FTIR chemical probe locations','Nested F-weight selection','Variance allocation','Audit checks and limits']
    for i,z in enumerate(ax):
        z.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='bold');z.spines[['top','right']].set_visible(False)
        if i not in [7,8,11]:z.grid(axis='y',alpha=.12);z.set_axisbelow(True)
    fig.suptitle('4_latent_5b_2 | CO2 | Property-relevant shared / residual audit\nD4 matched | A+B test | frozen representations | nested grouped KRR'+(' | SYNTHETIC' if a.self_test else ''),fontsize=19,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)


def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent
    print(f'[{STAGE}] distance_contract_fix_v2',flush=True)
    b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','base4b5b2');p=load(root/'4_latent_5a_chemical_latent_probing.py','probe5a5b2')
    ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    if not ap.exists() and not a.audit_json:ap=root/ap.name
    a.audit_json=str(ap)
    if a.self_test:
        a.seeds=[40,42];a.folds=3;a.inner_folds=2;a.poly_dim=5;a.ftir_dim=5;a.cca_dim=2;a.dims=[2,4];a.alphas=[.1,1.];a.gammas=[.5,1.];a.fg_weights=[.1,.25];a.f_weights=[.1,.25];a.min_positive=2;a.random_controls=2;a.dpi=110;a.threads=2
    with threadpool_limits(limits=a.threads):
        if a.self_test:d,X=p.self_data(b,a);source={'synthetic':True}
        else:d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids)
        assert len(X)==len(d.ids) and X.shape[1]==len(p.NAMES) and np.isfinite(X).all()
        r=run(b,p,d,X,a)
    r.update(stage=STAGE,revision='distance_contract_fix_v2',target='log10(CO2 permeability / Barrer)',config=vars(a),source=source,coverage={'matched_items':len(d.ids),'spectra':len(d.raw),'groups':len(np.unique(d.groups)),'AB_test_items':int(d.trusted.sum()),'descriptors':len(p.NAMES)},descriptor_names=p.NAMES,chemistry_checks=p.chemistry_tests(),protocol={
        'cohort':'Same 4b D4 matched union groups and trusted A+B evaluation as 5b_1; C eligible for training; identical item centroids, outer and inner split seeds.',
        'baseline':'Exact 5b_1 S0/F0/G0 median-distance calibration; beta fixed for SF. SG tuned with original FG weight grid. SGF_fixed reproduces original fixed 0.45/0.30/0.25 weights. Reference hashes and baseline scores checked against 5b_1 when provided.',
        'decomposition':'Regularized CCA on standardized calibrated S/F blocks. Map linear functionals into calibrated coordinates before orthonormal QR; orthogonal complementary coordinates; Raw squared distances reconstruct each block and full SF. Detect the upstream distance metric and its train-fitted scalar separately for each parent S/F/SF, verify on both train and held-out coordinates, then apply the parent convention to projected distances. Do not independently renormalize decomposed blocks. Full reconstructed SF uses locked original SF hyperparameters. Shared contains both modality projections (not consensus average). Residual is operational linear complement, not independent information.',
        'controls':'Separate train-only PCA leading subspaces and random orthonormal spans with same rank in each modality; complements match residual dimension. Random replicates separately nested tuned then average metrics per seed, never choose best outer-test replicate. Not variance-matched controls.',
        'conditional':'Nested tune FG weight, strictly positive F weight, gamma and alpha for SG+each F variant. F variants: full, shared, residual, PCA complement, random complement. SG_gate selects between no FTIR and CCA residual FTIR in inner CV. Baseline SG is independently nested tuned. SG retains the upstream weighted-distance convention; conditional fusion uses a weighted sum of SG and parent-calibrated F distances. F blocks inherit parent calibration; realized distance contribution may differ by variance.',
        'prediction':'Outer trusted item OOF R2/MAE/RMSE for each seed; paired deltas and positive counts. Reconstructed SF predictions asserted with locked original SF hyperparameters. No outer test label drives model selection.',
        'geometry':'Nearest training item in selected fold-local calibrated distance, absolute log10 property gap, cliff threshold >=1. Aggregated per trusted test item per seed (not equal-fold averaging). Target used for reporting only.',
        'chemistry':'Same Ridge probe alpha and eligible concept masks as 5b_1; standardize each subspace within training fold; report OOF descriptor decoding R2. Orthogonal coordinate basis is not necessarily unique. Residual cross-modal CCA refitted on train residual, evaluated held out; residual association does not imply independence.',
        'spectral':'Refit FTIR PCA on training aggregate spectra and verify standardized transformed train coordinates agree up to component signs with features used by chemical probes. Only verified folds backproject standardized probe coefficients; count top three absolute grid coefficients into 100 cm-1 bins, normalize by three times eligible verified fold count per concept. No peak identification, sign or causal attribution.',
        'limits':'Repeated seed splits share samples. No IID significance claims, strict PID, physical mesoscale identification, fine-tuning, or causal effects. Positive conditional gain measures model/protocol-specific predictive utility; a null result does not establish absence of information.'})
    r['reference_5b_1_check']=reference(root,a,r)
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_5b_2_self_test_outputs' if a.self_test else '4_latent_5b_2_outputs');out.mkdir(parents=True,exist_ok=True);j=out/(STEM+'.json');im=out/(STEM+'.png');r=clean(r);plot(r,p,a,im);j.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(f'[done] {j} ({j.stat().st_size/1024:.1f} KiB)\n{im}',flush=True)

if __name__=='__main__':main()
