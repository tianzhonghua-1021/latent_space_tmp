#!/usr/bin/env python
"""8c: periodic local-environment reach, quantitative spectral observables, and utility.
Requires 8b/8a and their upstream scripts. One PNG and compact JSON.
Graph-shell statistics are 2D proxies, not physical distances or causal effects.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, warnings
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Lipinski, rdFingerprintGenerator
STAGE='4_latent_8c_local_chemical_environment_audit'
EPS=1e-10
FG=('OH/NH','Carbonyl','CH2')
WINDOWS={'OH/NH':(3100,3600),'Carbonyl':(1600,1800),'CH2':(2800,3000)}
# Carbonyl window is deliberately wider than 8b; compare both where appropriate.
SHELL_TYPES=('hetero','aromatic','acceptor','donor','branch','conjugated')
SHELLS=range(1,5)
NAMES=[f'{f}|abundance' for f in FG]+[f'{f}|{t}|r{r}' for f in FG for r in SHELLS for t in SHELL_TYPES]+['OH/NH|N_fraction','Carbonyl|N_neighbor','Carbonyl|O_neighbor']
OBS=[f'{f}|{k}' for f in FG for k in ('area','centroid','width','low_fraction')]
# Predeclared, small hypothesis set; effects per +0.1 anchor fraction.
CONTRASTS=[('OH/NH|acceptor|r2','OH/NH|centroid'),('OH/NH|acceptor|r2','OH/NH|width'),('OH/NH|N_fraction','OH/NH|centroid'),('Carbonyl|aromatic|r1','Carbonyl|centroid'),('Carbonyl|N_neighbor','Carbonyl|centroid'),('Carbonyl|conjugated|r2','Carbonyl|width'),('CH2|hetero|r1','CH2|centroid'),('CH2|branch|r2','CH2|low_fraction')]
MODS=('G','C','C+context','S','C+L1','C+L2','C+L3','C+L4','C+L4+S','C+Morgan')
PROP=('C','S','F','C+F','C+L4','C+L4+S','C+Morgan','Obs','C+Obs','C+L4+Obs','C+L4+F','C+predObs','C+L4+predObs','C+predObs+resObs','C+Obs:OH/NH','C+Obs:Carbonyl','C+Obs:CH2')
ALPHAS=(1.,10.,100.,1000.)
COLORS=['#BE8844','#406D9B','#228577','#8D73AD','#A9A9A9']

def load(path,name):
    import importlib.util
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def oligomer(s,n):
    # Same two-port head-to-tail convention as 5a; require equal bond types.
    m=Chem.MolFromSmiles(s)
    if m is None or len(Chem.GetMolFrags(m))!=1:raise ValueError('invalid/disconnected repeat')
    ports=sorted([a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()==0],key=lambda i:(m.GetAtomWithIdx(i).GetAtomMapNum(),i))
    if len(ports)!=2 or any(m.GetAtomWithIdx(i).GetDegree()!=1 for i in ports):raise ValueError('requires two terminal ports')
    ht=[m.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() for i in ports];bt=[m.GetBondBetweenAtoms(i,j).GetBondType() for i,j in zip(ports,ht)]
    if bt[0]!=bt[1]:raise ValueError('mismatched port bonds')
    rw=Chem.RWMol(m)
    for i in sorted(ports,reverse=True):rw.RemoveAtom(i)
    core=rw.GetMol();Chem.SanitizeMol(core);h,t=[i-sum(j<i for j in ports) for i in ht];q=core.GetNumAtoms()
    mol=core
    for _ in range(n-1):mol=Chem.CombineMols(mol,core)
    rw=Chem.RWMol(mol)
    for i in range(n-1):rw.AddBond(i*q+t,(i+1)*q+h,bt[0])
    mol=rw.GetMol();Chem.SanitizeMol(mol);return mol,list(range(n//2*q,(n//2+1)*q))

def describe(s,n):
    m,ix=oligomer(s,n);atoms=list(m.GetAtoms());q=len(ix);aidx={x[0] for x in Lipinski._HAcceptors(m)};didx={x[0] for x in Lipinski._HDonors(m)}
    co={a.GetIdx():{b.GetOtherAtomIdx(a.GetIdx()) for b in a.GetBonds() if b.GetBondType()==Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum()==8} for a in atoms if a.GetAtomicNum()==6}
    centers={'OH/NH':[i for i in ix if atoms[i].GetAtomicNum() in (7,8) and atoms[i].GetTotalNumHs()>0], 'Carbonyl':[i for i in ix if co.get(i)], 'CH2':[i for i in ix if atoms[i].GetAtomicNum()==6 and atoms[i].GetTotalNumHs()==2 and atoms[i].GetHybridization()==Chem.HybridizationType.SP3]}
    result={f'{f}|abundance':len(v)/q for f,v in centers.items()}
    for f,ids in centers.items():
        stats=np.zeros((len(ids),4,len(SHELL_TYPES)))
        for k,i in enumerate(ids):
            seen={i};front={i};exclude=co.get(i,set()) if f=='Carbonyl' else set()
            for r in SHELLS:
                front={j.GetIdx() for a in front for j in atoms[a].GetNeighbors()}-seen;seen|=front
                shell=[atoms[j] for j in front-exclude]
                checks=[any(a.GetAtomicNum() not in (1,6) for a in shell),any(a.GetIsAromatic() for a in shell),any(a.GetIdx() in aidx for a in shell),any(a.GetIdx() in didx for a in shell),any(a.GetDegree()>2 for a in shell),any(any(b.GetIsConjugated() for b in a.GetBonds()) for a in shell)]
                stats[k,r-1]=checks
        for r in SHELLS:
            for t,l in enumerate(SHELL_TYPES):result[f'{f}|{l}|r{r}']=stats[:,r-1,t].mean() if len(ids) else 0.
    ids=centers['OH/NH'];result['OH/NH|N_fraction']=sum(atoms[i].GetAtomicNum()==7 for i in ids)/max(1,len(ids))
    ids=centers['Carbonyl']
    for el,z in [('N',7),('O',8)]:result[f'Carbonyl|{el}_neighbor']=sum(any(a.GetAtomicNum()==z and a.GetIdx() not in co[i] for a in atoms[i].GetNeighbors()) for i in ids)/max(1,len(ids))
    # Center-restricted count fingerprint includes repeat boundaries; no terminal artifacts within radius 2.
    fp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=512).GetCountFingerprintAsNumPy(m,fromAtoms=ix).astype(float)/q
    return np.array([result[n] for n in NAMES]),fp

def verified(s):
    x,f=describe(s,11);z,g=describe(s,13)
    np.testing.assert_allclose(x,z,atol=1e-9);np.testing.assert_allclose(f,g,atol=1e-9);return z,g

def chemistry_tests():
    for a,b in [('*CC*','*CCCC*'),('*OCC*','*OCCOCC*'),('*NCCCCCC(=O)*','*NCCCCCC(=O)NCCCCCC(=O)*')]:
        x,f=verified(a);y,g=verified(b);np.testing.assert_allclose(x,y,atol=1e-9);np.testing.assert_allclose(f,g,atol=1e-9)
    assert verified('*NCCCCCC(=O)*')[0][NAMES.index('Carbonyl|N_neighbor')]==1
    assert verified('*CC*')[0][NAMES.index('CH2|abundance')]==1

def observations(x,g):
    result=[]
    for f,(lo,hi) in WINDOWS.items():
        mask=(g>=lo)&(g<=hi);v=g[mask];s=x[:,mask]
        if len(v)<5 or g[0]>lo or g[-1]<hi:raise ValueError('insufficient spectral grid for '+f)
        y=np.maximum(s-s[:,:1]-(s[:,-1:]-s[:,:1])*(v-v[0])/(v[-1]-v[0]),0);w=np.gradient(v);mass=y@w;ok=mass>EPS
        mu=np.divide(y@(w*v),mass,out=np.full(len(x),np.nan),where=ok);width=np.sqrt(np.divide(np.nansum(y*w*(v-mu[:,None])**2,axis=1),mass,out=np.full(len(x),np.nan),where=ok));low=np.divide(y[:,v<=(lo+hi)/2]@w[v<=(lo+hi)/2],mass,out=np.full(len(x),np.nan),where=ok)
        result.extend([mass/(v[-1]-v[0]),mu,width,low])
    return np.column_stack(result)

def supported_pair(t,e,minn=5):
    ok=(np.isfinite(t).sum(0)>=minn)&(np.nanstd(t,axis=0)>EPS)
    if not ok.any():return (np.zeros((len(t),1)),np.zeros((len(e),1)))
    t=t[:,ok].copy();e=e[:,ok].copy();mu=np.nanmedian(t,0);mt=~np.isfinite(t);me=~np.isfinite(e);t=np.where(mt,mu,t);e=np.where(me,mu,e);miss=mt.any(0)
    if miss.any():t=np.column_stack((t,mt[:,miss]));e=np.column_stack((e,me[:,miss]))
    sd=t.std(0);return (t-t.mean(0))/np.where(sd>EPS,sd,1),(e-t.mean(0))/np.where(sd>EPS,sd,1)

def shell_indices(r):return [i for i,n in enumerate(NAMES) if n.count('|')==1 or int(n.rsplit('r',1)[1])<=r]

def sfeatures(P,b,m,factor):
    if m in ('G','C','S','C+context'):return P.v8.spectral_x(b,m,factor)
    C=b['spectral_x']['C'];inds=4 if m=='C+L4+S' else int(m[-1]) if m.startswith('C+L') else 0
    blocks=[b['local'][inds]] if inds else [b['morgan']]
    if m=='C+L4+S':blocks.append(b['spectral_x']['S'])
    return P.v8.augmented(C,blocks,factor)

def predict(P,b,m,cfg,kind='spectrum'):
    alpha,factor=cfg;x,z=sfeatures(P,b,m,factor)
    if kind=='spectrum':return Ridge(alpha=alpha).fit(x,b['raw'][0]).predict(z)
    # Each observable has independent finite support. All-valid target area is retained.
    y=b['obs'][0];out=np.full((len(z),y.shape[1]),np.nan)
    for j in range(y.shape[1]):
        good=np.isfinite(y[:,j])&b['valid_obs'][0][:,j]
        if good.sum()>=P.a.min_positive and np.ptp(y[good,j])>EPS:out[:,j]=Ridge(alpha=alpha).fit(x[good],y[good,j]).predict(z)
    return out

def select(P,inner,m):
    cfgs=[(a,f) for a in ALPHAS for f in ((.25,1.) if '+' in m else (0.,))];loss=[]
    for cfg in cfgs:loss.append(sum(np.sum(q['int2'](predict(P,q,m,cfg)-q['raw'][1],q['w'])) for q in inner))
    return cfgs[int(np.argmin(loss))]

def bundle(P,tr,te):
    b=P.parent.bundle(tr,te);L=tuple(np.stack([P.local_by_group[g] for g in ss]) for ss in (b['ut'],b['ue']));M=tuple(np.stack([P.morgan_by_group[g] for g in ss]) for ss in (b['ut'],b['ue']));b['Lraw']=L;b['local']={r:supported_pair(L[0][:,shell_indices(r)],L[1][:,shell_indices(r)]) for r in SHELLS};b['morgan']=supported_pair(*M);b['obs']=tuple(observations(x,b['g']) for x in b['raw']);b['valid_obs']=tuple(np.repeat(l[:,:3]>EPS,4,axis=1)&np.isfinite(o) for l,o in zip(L,b['obs']))
    # Area is meaningful as a region measurement even without assigned anchor, but all
    # quantitative FG fits below restrict to anchor-present groups. Property inputs do not.
    C=b['x']['C'];S=b['x']['S'];F=b['x']['F'];O=supported_pair(*b['obs']);LL=b['local'][4];B=P.v8.balanced
    b['x'].update({'C+L4':B(C,LL),'C+L4+S':B(C,LL,S),'C+Morgan':B(C,b['morgan']),'Obs':O,'C+Obs':B(C,O),'C+L4+Obs':B(C,LL,O),'C+L4+F':B(C,LL,F)})
    for j,f in enumerate(FG):
        b['x']['C+Obs:'+f]=B(C,supported_pair(b['obs'][0][:,4*j:4*j+4],b['obs'][1][:,4*j:4*j+4]))
    return b

def pred_obs_feature(P,b,tr,seed):
    # Deeper group cross-fitting within every property training split. Child grids can
    # differ; the actual observable units, not PCA coordinates, are transferred.
    ids={g:i for i,g in enumerate(b['ut'])};o=np.full_like(b['obs'][0],np.nan);filled=np.zeros(len(ids),bool)
    # Fixed preregistered translator to avoid additional model selection leakage.
    for t,e in P.parent.splits(tr,seed,P.a.audit_inner_folds):
        q=bundle(P,t,e);p=predict(P,q,'C+L4',(100.,.25),'observable');ix=[ids[g] for g in q['ue']];o[ix]=p;filled[ix]=True
    assert filled.all();test=predict(P,b,'C+L4',(100.,.25),'observable')
    # Prediction-only inputs use structural presence, never measured test intensity.
    o=np.where(np.repeat(b['Lraw'][0][:,:3]>EPS,4,axis=1),o,np.nan);test=np.where(np.repeat(b['Lraw'][1][:,:3]>EPS,4,axis=1),test,np.nan)
    pred=supported_pair(o,test);res=supported_pair(b['obs'][0]-o,b['obs'][1]-test);C=b['x']['C'];B=P.v8.balanced
    b['x']['C+predObs']=B(C,pred);b['x']['C+L4+predObs']=B(C,b['local'][4],pred);b['x']['C+predObs+resObs']=B(C,pred,res);P.crossfits+=P.a.audit_inner_folds

def spec_summary(arr,mean):
    den=np.nansum(mean,axis=1);num=np.nansum(arr,axis=1);s=np.divide(num,den,out=np.full_like(num,np.nan),where=den>EPS);return stat(1-s)

def stat(x):
    x=np.asarray(x,float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return {'mean':np.nanmean(x,axis=0),'sd':np.nanstd(x,axis=0,ddof=1),'per_seed':x}

def paired(a,b,base,draws):
    # Only matched finite support; fixed-prediction group bootstrap across seeds.
    mask=np.isfinite(a)&np.isfinite(b)&np.isfinite(base);aa=np.where(mask,b-a,0);bb=np.where(mask,base,0);num=aa.sum(1);den=bb.sum(1);v=np.divide(num,den,out=np.full_like(num,np.nan),where=den>EPS);bn=np.einsum('bg,sgt->sbt',draws,aa);bd=np.einsum('bg,sgt->sbt',draws,bb);z=np.divide(bn,bd,out=np.full_like(bn,np.nan),where=bd>EPS)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);z=np.nanmean(z,axis=0);return {**stat(v),'lo95':np.nanquantile(z,.025,axis=0),'hi95':np.nanquantile(z,.975,axis=0),'support_per_seed':mask.sum(1)}

def contrasts(P,b):
    # Train-only nuisance models, held-out residual products. Include composition and
    # anchor abundance, and exclude target-local descriptor from nuisance.
    T,E=b['obs'];lt,le=b['Lraw'];out=np.full((len(E),len(CONTRASTS),2),np.nan);matches=[]
    for k,(name,obs) in enumerate(CONTRASTS):
        i=NAMES.index(name);j=OBS.index(obs);f=FG.index(name.split('|')[0]);ok=b['valid_obs'][0][:,j];ev=b['valid_obs'][1][:,j]
        if ok.sum()<max(8,P.a.min_positive) or np.std(lt[ok,i])<.03:matches.append(None);continue
        x,z=P.v8.concat(b['x']['C'],P.v8.scale(lt[:,f:f+1],le[:,f:f+1]));A=np.column_stack((lt[:,i],T[:,j]));fit=Ridge(alpha=10.).fit(x[ok],A[ok]);res=np.column_stack((le[:,i],E[:,j]))-fit.predict(z);out[ev,k]=res[ev]
        # Disjoint matched held-out pairs chosen without spectra/labels: same FG,
        # closer chemistry in train-standardized C, local contrast >= .2.
        # Report all pairs meeting thresholds, not the most successful chemical examples.
        ix=np.flatnonzero(le[:,f]>EPS);dist=cdist(x[ok],x[ok]) # only for train support caliper
        np.fill_diagonal(dist,np.inf);cal=min(1.,float(np.quantile(dist.min(1)/np.sqrt(x.shape[1]),.75)))
        D=cdist(z[ix],z[ix])/np.sqrt(z.shape[1]);cand=[]
        for a in range(len(ix)):
            for c in range(a+1,len(ix)):
                u,v=ix[a],ix[c]
                if D[a,c]<=cal and abs(le[u,i]-le[v,i])>=.2 and abs(le[u,f]-le[v,f])<=.05:cand.append((D[a,c],u,v))
        used=set();pairs=[]
        for dd,u,v in sorted(cand):
            if u in used or v in used:continue
            used|={u,v}
            if not(ev[u] and ev[v]):continue
            dx=le[u,i]-le[v,i];dy=E[u,j]-E[v,j];pairs.append([str(b['ue'][u]),str(b['ue'][v]),float(dd),float(dx),float(dy)])
        matches.append(pairs)
    return out,matches

def run(P):
    a=P.a;ns=len(a.seeds);ng=len(P.parent.groups);nt=len(P.parent.labels);no=len(OBS);nb=4
    slots=lambda n:np.full((ns,ng,n),np.nan)
    spec={m:slots(nb) for m in MODS};sbase=slots(nb);obs={m:slots(no) for m in MODS};obase=slots(no);oabs={m:slots(no) for m in MODS};prop={m:slots(nt) for m in PROP};pabs={m:slots(nt) for m in PROP};pbase=slots(nt);truth=slots(nt);res=np.full((ns,ng,len(CONTRASTS),2),np.nan);hashes={};folds=[];matched=[[] for _ in CONTRASTS];sel={m:Counter() for m in MODS};ex=None
    for si,seed in enumerate(a.seeds):
        H=hashlib.sha256()
        for fi,(tr,te) in enumerate(P.parent.splits(P.parent.rows,seed,a.folds)):
            H.update(np.asarray(te,dtype='<i8').tobytes());b=bundle(P,tr,te);inner=[]
            for i,(t,e) in enumerate(P.parent.splits(tr,seed+3701*(fi+1),a.audit_inner_folds)):
                q=bundle(P,t,e);pred_obs_feature(P,q,t,seed+7919*(fi+1)+i);inner.append(q)
            pred_obs_feature(P,b,tr,seed+1879*(fi+1));ix=b['ids'];rt,re=b['raw'];g=b['g'];w=b['w'];masks=[np.ones(len(g),bool)]+[(g>=lo)&(g<=hi) for lo,hi in WINDOWS.values()];base=rt.mean(0)-re
            assert np.isnan(pbase[si,ix]).all();pbase[si,ix]=b['base'];truth[si,ix]=b['E']
            for j,mask in enumerate(masks):sbase[si,ix,j]=b['int2'](base[:,mask],w[mask])
            T,E=b['obs'];good=b['valid_obs'][1];mu=np.array([np.mean(T[b['valid_obs'][0][:,j],j]) if b['valid_obs'][0][:,j].sum()>=a.min_positive else np.nan for j in range(no)]);obase[si,ix]=np.where(good,(E-mu)**2,np.nan)
            preds={}
            for m in MODS:
                cfg=select(P,inner,m);sel[m][str(cfg)]+=1;pr=predict(P,b,m,cfg);preds[m]=pr
                for j,mask in enumerate(masks):spec[m][si,ix,j]=b['int2']((pr-re)[:,mask],w[mask])
                # Direct observable prediction, same spectral-selected config; no test target tuning.
                v=predict(P,b,m,cfg,'observable');valid=good&np.isfinite(obase[si,ix]);obs[m][si,ix]=np.where(valid,(v-E)**2,np.nan);oabs[m][si,ix]=np.where(valid,abs(v-E),np.nan)
            for m in PROP:
                pr,_=P.v8.property_predict(inner,b,m,P.parent.k,P.parent.old.GRID);prop[m][si,ix]=(pr-b['E'])**2;pabs[m][si,ix]=abs(pr-b['E'])
            rr,mm=contrasts(P,b);res[si,ix]=rr
            for j,v in enumerate(mm):
                if v:matched[j].extend([(seed,fi,*x) for x in v])
            if ex is None:
                j=int(np.argmin(np.linalg.norm(b['x']['S'][1],axis=1)));ex={'group':str(b['ue'][j]),'grid':g,'measured':re[j],**{m:preds[m][j] for m in ('G','C','C+L4','C+L4+S')}}
            folds.append({'seed':seed,'fold':fi+1,'train':len(b['ut']),'test':len(ix)});print(f'{seed} fold {fi+1}/{a.folds} | fits {P.parent.calls} | crossfits {P.crossfits}',flush=True)
        hashes[str(seed)]=H.hexdigest()
    assert np.isfinite(pbase).all() and all(np.isfinite(v).all() for v in [*spec.values(),*prop.values()]);draws=np.random.default_rng(809).multinomial(ng,np.full(ng,1/ng),size=a.bootstrap).astype(float)
    # Common matched observable support across all model families per seed/group.
    mask=np.isfinite(obase)&np.logical_and.reduce([np.isfinite(v) for v in obs.values()]);obase=np.where(mask,obase,np.nan);obs={m:np.where(mask,x,np.nan) for m,x in obs.items()};oabs={m:np.where(mask,x,np.nan) for m,x in oabs.items()}
    effects={}
    for j,(nm,ob) in enumerate(CONTRASTS):
        x,y=res[:,:,j,0],res[:,:,j,1];good=np.isfinite(x)&np.isfinite(y);xx=np.where(good,x*x,0);xy=np.where(good,x*y,0);n=good.sum(1);den=xx.sum(1);beta=np.divide(xy.sum(1),den,out=np.full(ns,np.nan),where=(den>.03)&(n>=10))*.1;bn=xy@draws.T;bd=xx@draws.T;bst=np.divide(bn,bd,out=np.full_like(bn,np.nan),where=(bd>.03)&(n[:,None]>=10))*.1
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);boot=np.nanmean(bst,axis=0);lo,hi=np.nanquantile(boot,[.025,.975]);vals=stat(beta)
        pairs=matched[j];sign=[np.sign(p[5]*p[6]) for p in pairs];effects[nm+' -> '+ob]={**vals,'lo95':lo,'hi95':hi,'support_per_seed':n,'partial_x_rms':np.sqrt(den/np.maximum(n,1)),'pair_records':len(pairs),'unique_pairs':len({tuple(sorted((p[2],p[3]))) for p in pairs}),'pair_median_slope_per_0p1':np.median([.1*p[6]/p[5] for p in pairs]) if pairs else np.nan,'pair_examples':pairs[:5]}
    pg={m:paired(prop[m],prop['C'],pbase,draws) for m in PROP if m!='C'};sg={m:paired(spec[m],spec['C'],sbase,draws) for m in MODS if m!='C'};og={m:paired(obs[m],obs['C'],obase,draws) for m in MODS if m!='C'};step={f'L{r} minus '+('C' if r==1 else f'L{r-1}'):paired(spec[f'C+L{r}'],spec['C' if r==1 else f'C+L{r-1}'],sbase,draws) for r in SHELLS};step['Polymer beyond L4']=paired(spec['C+L4+S'],spec['C+L4'],sbase,draws)
    den=((truth-truth.mean(1,keepdims=True))**2).sum(1);return {'tasks':P.parent.labels,'bands':['All',*FG],'observables':OBS,'spectral_skill':{m:spec_summary(v,sbase) for m,v in spec.items()},'spectral_gain':sg,'shell_increment':step,'observable_skill':{m:spec_summary(v,obase) for m,v in obs.items()},'observable_MAE':{m:stat(np.divide(np.nansum(v,axis=1),mask.sum(1),out=np.full_like(np.nansum(v,axis=1),np.nan),where=mask.sum(1)>0)) for m,v in oabs.items()},'observable_gain':og,'observable_support_per_seed':mask.sum(1),'effects_per_0p1':effects,'property_skill':{m:spec_summary(v,pbase) for m,v in prop.items()},'property_R2':{m:stat(1-v.sum(1)/np.maximum(den,EPS)) for m,v in prop.items()},'property_MAE':{m:stat(v.mean(1)) for m,v in pabs.items()},'property_gain_vs_C':pg,'targeted_property_gains':{m+' minus '+n:paired(prop[m],prop[n],pbase,draws) for m,n in [('C+L4+S','C+L4'),('C+L4+predObs','C+L4'),('C+predObs+resObs','C+predObs'),('C+L4+Obs','C+L4'),('C+L4+F','C+F')]},'property_gain_vs_F':{m:paired(prop[m],prop['F'],pbase,draws) for m in ('C+F','C+L4+F','C+Obs','C+L4+Obs')},'example':{k:v[::max(1,len(v)//400)] if isinstance(v,np.ndarray) else v for k,v in ex.items()},'selected_spectral_parameters':{m:dict(c) for m,c in sel.items()},'partition_hashes':hashes,'fold_count':len(folds),'checks':{'feature_fits':P.parent.calls,'crossfit_splits':P.crossfits,'rank_capped':P.parent.capped,'all_group_isolated':True}}

def plot(r,a,path):
    fig,axs=plt.subplots(4,4,figsize=(19,14),layout='constrained');ax=axs.ravel()
    def title(i,s):ax[i].set_title(f'{chr(97+i)}  {s}',loc='left',fontsize=10,fontweight='bold')
    def heat(i,arr,rows,cols,s,lim=1.):
        title(i,s);im=ax[i].imshow(np.asarray(arr,float),aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim);ax[i].set_xticks(range(len(cols)),cols,rotation=55,ha='right',fontsize=7);ax[i].set_yticks(range(len(rows)),rows,fontsize=8);fig.colorbar(im,ax=ax[i],fraction=.046,pad=.02)
    title(0,'Anchor coverage');ax[0].bar(FG,r['anchor_coverage'],color=COLORS[:3]);ax[0].set_ylabel('Groups with anchor');ax[0].set_ylim(0,r['coverage']['common_groups']*1.07)
    title(1,'Overall spectral skill');ax[1].bar(range(len(MODS)),[r['spectral_skill'][m]['mean'][0] for m in MODS],color=COLORS[0]);ax[1].set_xticks(range(len(MODS)),MODS,rotation=60,ha='right',fontsize=7);ax[1].axhline(0,color='.5',lw=.6)
    heat(2,[r['spectral_skill'][m]['mean'] for m in MODS],MODS,r['bands'],'Band spectral skill')
    title(3,'Environment reach | cumulative shells')
    for j,f in enumerate(FG):
        q=[r['spectral_skill'][m]['mean'][j+1] for m in ('C','C+L1','C+L2','C+L3','C+L4')];ax[3].plot(range(5),q,'o-',label=f,color=COLORS[j])
    ax[3].set_xticks(range(5),['C','1','2','3','4']);ax[3].set_xlabel('Max graph distance (bonds)');ax[3].legend(fontsize=8);ax[3].axhline(0,color='.5',lw=.6)
    heat(4,[v['mean'] for v in r['shell_increment'].values()],list(r['shell_increment']),r['bands'],'Paired incremental spectral skill',.3)
    keys=('G','C','C+context','C+L4','C+L4+S','C+Morgan');heat(5,[r['observable_skill'][m]['mean'] for m in keys],keys,OBS,'Observable skill')
    keys=('C','C+L4','C+L4+S','C+Morgan');xx=np.arange(3)
    for i,off,name in [(6,1,'Band centroid MAE'),(7,2,'Band RMS width MAE')]:
        title(i,name+' (cm$^{-1}$)')
        for j,m in enumerate(keys):ax[i].bar(xx+(j-1.5)*.19,np.asarray(r['observable_MAE'][m]['mean'])[off::4],width=.19,color=COLORS[j],label=m)
        ax[i].set_xticks(xx,FG);ax[i].legend(fontsize=7);ax[i].set_ylabel('cm$^{-1}$')
    for i,fraction in [(8,False),(9,True)]:
        title(i,'Conditional effects per +10 pp' + (' | fraction' if fraction else ' | cm$^{-1}$'));rows=[(k,v) for k,v in r['effects_per_0p1'].items() if ('low_fraction' in k)==fraction]
        for j,(k,v) in enumerate(rows):
            if np.isfinite(v['mean']):ax[i].plot([v['lo95'],v['hi95']],[j,j],color=COLORS[1]);ax[i].plot(v['mean'],j,'o',color=COLORS[1])
        ax[i].set_yticks(range(len(rows)),[k.replace(' -> ',' → ').replace('|',' ') for k,v in rows],fontsize=6.5);ax[i].invert_yaxis();ax[i].axvline(0,color='.5',lw=.7)
    title(10,'Composition-matched held-out pairs');rows=list(r['effects_per_0p1'].items());ax[10].barh(range(len(rows)),[v['unique_pairs'] for k,v in rows],color=COLORS[0]);ax[10].set_yticks(range(len(rows)),[k.replace(' -> ',' → ').replace('|',' ') for k,v in rows],fontsize=6.5);ax[10].invert_yaxis();ax[10].set_xlabel('Distinct pairs (exploratory)')
    title(11,'Held-out spectrum | fixed example');e=r['example']
    for j,m in enumerate(('measured','G','C','C+L4','C+L4+S')):ax[11].plot(e['grid'],e[m],lw=1,label=m,color=['black',*COLORS][j])
    ax[11].invert_xaxis();ax[11].legend(fontsize=7);ax[11].set_xlabel('Wavenumber (cm$^{-1}$)')
    j=r['tasks'].index('CO2');title(12,'CO2 | grouped OOF R²');ax[12].bar(range(len(PROP)),[r['property_R2'][m]['mean'][j] for m in PROP],color=[COLORS[0] if m in ('C','S','C+L4','C+L4+S','C+Morgan','C+predObs','C+L4+predObs') else COLORS[2] for m in PROP]);ax[12].set_xticks(range(len(PROP)),PROP,rotation=55,ha='right',fontsize=7);ax[12].axhline(0,color='.5',lw=.6)
    ts=[t for t in ('CO2','Common PC1','res CO2','res CH4','H2/He','He/CH4') if t in r['tasks']];ti=[r['tasks'].index(t) for t in ts];heat(13,[np.asarray(r['property_skill'][m]['mean'])[ti] for m in PROP],PROP,ts,'Property skill | selected tasks')
    title(14,'CO2 gains vs C / vs F');rows=[(m,v) for m,v in r['property_gain_vs_C'].items() if m in ('C+L4','C+L4+S','C+Morgan','C+Obs','C+predObs','C+Obs:OH/NH','C+Obs:Carbonyl','C+Obs:CH2')]+[(m,v) for m,v in r['targeted_property_gains'].items()]+[(m+' vs F',v) for m,v in r['property_gain_vs_F'].items()]
    for i,(m,v) in enumerate(rows):ax[14].plot([v['lo95'][j],v['hi95'][j]],[i,i],color=COLORS[1]);ax[14].plot(v['mean'][j],i,'o',color=COLORS[1])
    ax[14].set_yticks(range(len(rows)),[m for m,v in rows],fontsize=7);ax[14].invert_yaxis();ax[14].axvline(0,color='.5',lw=.6)
    title(15,'Checks and scope');ax[15].axis('off');ax[15].text(0,1,'\n'.join([f"Trusted groups: {r['coverage']['common_groups']}",f"Outer: {len(a.seeds)} x {a.folds}; inner: {a.audit_inner_folds}",f"Feature fits: {r['checks']['feature_fits']}; crossfits: {r['checks']['crossfit_splits']}",f"Historical split: {r['reference_8b']}",'Graph shells: exact bond distance','Fractions: sites within repeat; item mean','OH/NH: not verified H-bond geometry','Carbonyl: 1600–1800; mixed modes','Centroid / width: moments, not fitted peaks','C+predObs: structure only, nested crossfit','Fixed OOF CIs; no multiplicity correction','No causal claims; reused cohort']),va='top',fontsize=8,linespacing=1.5)
    fig.suptitle('4_latent_8c | Local environment reach & observable spectral relationships\nPeriodic graph shells · grouped nested OOF · quantitative association, not causal mechanism'+(' | SYNTHETIC' if a.self_test else ''),fontsize=16,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    from types import SimpleNamespace
    here=Path(__file__).resolve().parent;extra=argparse.ArgumentParser(add_help=False);extra.add_argument('--audit-inner-folds',type=int,default=3);e,rest=extra.parse_known_args();sys.argv=[sys.argv[0],*rest];u=load(here/'4_latent_7a_task_specific_latent_sensitivity.py','up7a8c');a=u.parse();vars(a).update(vars(e));a.band_rank=6;root=Path(a.root).resolve() if a.root else here
    h=load(root/'4_latent_6a_dual_modal_semantic_probe.py','up6a8c');c=load(root/'4_latent_6c_cross_modal_spectral_grounding.py','up6c8c');v=load(root/'4_latent_7a_2_common_specific_property_decomposition.py','up728c');k=load(root/'4_latent_7a_3_information_accessibility_audit.py','up738c');old=load(root/'4_latent_8a_spectral_residual_property_prediction.py','up8a8c');v8=load(root/'4_latent_8b_functional_group_additivity_audit.py','up8b8c');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';ap=ap if ap.exists() or a.audit_json else root/ap.name;a.audit_json=str(ap)
    if a.audit_inner_folds<2 or 'CO2' not in a.gases:raise ValueError('Need >=2 inner folds and CO2')
    if a.self_test:a.seeds=[40,42];a.folds=3;a.poly_dim=a.ftir_dim=8;a.audit_inner_folds=2;a.min_positive=2;a.bootstrap=80;a.threads=2;a.dpi=100
    chemistry_tests()
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            b,p,d,X,Y=v8.synthetic(a,h);source={'synthetic':True};lsrc={};rng=np.random.default_rng(236);gg=np.unique(d.groups);L=rng.uniform(0,1,(len(gg),len(NAMES)))[d.groups];L[:,:3]=.1+.2*L[:,:3];M=rng.normal(size=(len(gg),30))[d.groups];grid=np.linspace(400,4500,d.raw.shape[1]);z=L[:,NAMES.index('Carbonyl|aromatic|r1')];d.raw[:]+=.6*np.exp(-.5*((grid[None,:]-(1690+70*z[:,None]))/19)**2)
        else:
            b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','up4b8c');p=load(root/'4_latent_5a_chemical_latent_probing.py','up5a8c');d,_,source=b.read(a,root);X,records=p.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a);L=np.zeros((len(d.ids),len(NAMES)));M=np.zeros((len(d.ids),512));cache={}
        common,cov=u.coverage(d,Y,a.gases)
        if cov['common_groups']<max(a.min_common_groups,3*a.folds):raise ValueError('Too few complete trusted groups')
        if not a.self_test:
            for ii in np.flatnonzero(common):
                rec=records[int(d.ids[ii])];s=rec['selected_psmiles'] if rec['grade']=='B' else rec['original_psmiles']
                if s not in cache:
                    try:cache[s]=verified(s)
                    except Exception as err:raise ValueError(f'Graph descriptor failed for Item {d.ids[ii]}: {s}') from err
                L[ii],M[ii]=cache[s]
        parent=v8.Data(a,u,h,c,v,k,old,b,p,d,X,Y,common);groups=np.unique(d.groups[common]);lg=h.centroids(L[common],d.groups[common]);mg=h.centroids(M[common],d.groups[common]);P=SimpleNamespace(a=a,parent=parent,v8=v8,local_by_group=dict(zip(groups,lg)),morgan_by_group=dict(zip(groups,mg)),crossfits=0);r=run(P)
    ref=root/'4_latent_8b_outputs'/('4_latent_8b_functional_group_additivity_audit.json');ref=ref if ref.is_file() else root/ref.name;r['reference_8b']='not checked'
    if ref.is_file() and not a.self_test:
        q=json.loads(ref.read_text(encoding='utf-8'));r['reference_8b']='matched' if q.get('partition_hashes')==r['partition_hashes'] and q.get('coverage',{}).get('common_item_ids')==np.asarray(cov['common_item_ids']).tolist() else 'MISMATCH';r['reference_hash_match']={s:q.get('source',{}).get(s)==source.get(s) for s in ('audit_sha256','checkpoint_sha256')};r['reference_label_hash_match']=q.get('label_source',{}).get('sha256')==lsrc.get('sha256')
    r.update(stage=STAGE,revision='v1.0',config=vars(a),coverage=cov,anchor_coverage=(lg[:,:3]>EPS).sum(0),local_descriptor_names=NAMES,windows=WINDOWS,source={key:source[key] for key in ('source','checkpoint_sha256','audit_sha256','synthetic') if key in source},label_source=lsrc,protocol={'local':'Central repeat sites in 11/13 head-to-tail oligomers; exact shell r=1..4, exclude anchor O for carbonyl. Each feature is fraction of sites with >=1 atom of given type in shell. Site means then item group means. Missing anchor represented as zero with abundance channel. Morgan count radius2 from central sites, 512 bins. No 3D geometry. Invariance checked against doubled repeats.','spectral':'Direct processed spectra, nested pooled integral SSE chooses alpha and block strength. Shell blocks cumulative, not a nested physical causal law. G,C,S,C+context reuse 8b features; alpha grid is narrower than 8b. Carbonyl 1600–1800 overlaps other modes.','observables':'Local linear endpoint baseline, positive area / window span, centroid and RMS width (cm^-1), low-half area fraction. Conditional evaluation anchor present and nonzero area, same support across models. Direct fit using spectral-selected hyperparameters, not individually tuned. Not individual peak assignments.','effects':'Fixed Ridge10 crossfit residual-on-residual through origin, controlling C and anchor density, slopes per 0.1 local fraction. Descriptive conditional regression, regularization can leave confounding; partial rms and n support. Fixed OOF group bootstrap across seeds, not retrained, unadjusted. Pair contrast: same anchor, density difference <=.05, local fraction difference >=.2; train-derived nearest-neighbor caliper <=1 RMS z units, disjoint greedily within held-out fold; no label selection, finite observed outcome required. Pairs may recur across seeds and are not causal.','property':'Same nested Ridge/Quadratic/RBF grid as 8a. Obs measured moments require test FTIR; C+predObs uses fixed C+L4 translator alpha100 factor.25 and train-only deeper cross-fitting inside inner/outer training. Predicted moments use no test spectra; absent structural anchor masked for predicted moments. C+predObs+resObs adds measured-minus-predicted observable discrepancies (requires measured FTIR). C+Obs:FG uses one region. Missing measured/pred moments median filled train only with indicators when present. No target property supervision in translator.','limits':'Reused cohort; no independent family holdout, external validation, microscopic force constant, true H-bond distance, or causal mechanism inferred; shell effects confounded by descriptor count and local chemical coverage. No pretraining-specific attribution without random encoder. Ratios conditions unverified.'})
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_8c_self_test_outputs' if a.self_test else '4_latent_8c_outputs');out.mkdir(parents=True,exist_ok=True);png=out/(STAGE+'.png');js=out/(STAGE+'.json');plot(r,a,png);js.write_text(json.dumps(v.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');print(f'[done] {png}\n{js} ({js.stat().st_size/1024:.1f} KiB)')
if __name__=='__main__':main()
