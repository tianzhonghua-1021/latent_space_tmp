#!/usr/bin/env python
"""8a: cross-fitted spectral decomposition for unseen-polymer property prediction.
One PNG + compact JSON. Reuses 4b/5a/6a/6c/7a/7a_2/7a_3. No test property
labels used in fits. Measured-FTIR models require FTIR at inference.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, sys, warnings
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_8a_spectral_residual_property_prediction'
EPS=1e-10
BANDS={'OH/NH':(3100,3600),'CH stretch':(2800,3000),'Carbonyl':(1650,1800),'Amide II':(1510,1580),'Aromatic':(1450,1600),'CH bend':(1350,1480),'C-O region':(1000,1300),'Fingerprint':(650,1000)}
STRUCT=('C','S','C+S','Cpred','Spred','C+Spred')
MEASURED=('F','F+meta','C+F','S+F','C+S+F','Resid','C+Resid','S+Resid','Bands','C+Bands','C+Bands+Resid','MultiKernel')
MODELS=STRUCT+MEASURED
SPECTRAL=('C','S','PCA oracle')
COLORS={'C':'#BE8844','S':'#406D9B','F':'#228577','Resid':'#8D73AD'}

def scale(x,z):
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd>EPS,sd,1.)
    return (x-mu)/sd,(z-mu)/sd

def join(*pairs):return tuple(np.column_stack(v) for v in zip(*pairs))
def balanced(*pairs):return join(*(tuple(v/np.sqrt(p[0].shape[1]) for v in p) for p in pairs))
def pca_pair(x,z,k):
    n=min(k,x.shape[1],len(x)-1)
    if n<1:raise ValueError('Insufficient rank')
    p=PCA(n_components=n,svd_solver='full').fit(x)
    return scale(p.transform(x),p.transform(z))
def spectral_scores(x,z,zero,basis):
    # Standardized parent PCA scores using the exact affine inverse basis.
    inv=np.linalg.pinv(basis);return (x-zero)@inv,(z-zero)@inv

def remap(x,g,target):
    outside=np.mean((target<g[0]-1e-8)|(target>g[-1]+1e-8))
    if outside>.05:raise ValueError(f'Crossfit grid mismatch: {outside:.1%} outside child grid')
    return np.stack([np.interp(target,g,row) for row in x]),float(outside)

def band_features(x,g):
    # Local linear baseline, positive part, area/centroid/RMS width. Not fitted peaks.
    out=[]
    for lo,hi in BANDS.values():
        sel=(g>=lo)&(g<=hi);v=g[sel];a=x[:,sel]
        if len(v)<3:
            out.extend([np.full(len(x),np.nan)]*3);continue
        base=a[:,:1]+(a[:,-1:]-a[:,:1])*(v-v[0])/(v[-1]-v[0]);q=np.maximum(a-base,0)
        w=np.gradient(v);mass=q@w;area=mass/(v[-1]-v[0]);cent=np.divide(q@(v*w),mass,out=np.full(len(x),np.nan),where=mass>EPS)
        width=np.sqrt(np.divide(np.sum(q*w*(v[None,:]-cent[:,None])**2,axis=1),mass,out=np.full(len(x),np.nan),where=mass>EPS))
        out.extend([area,cent,width])
    return np.column_stack(out)

def band_pair(x,z,g):
    x,z=band_features(x,g),band_features(z,g);ok=np.isfinite(x).sum(0)>=max(3,len(x)//5)
    if not ok.any():raise ValueError('No supported band descriptors in training fold')
    x,z=x[:,ok],z[:,ok];med=np.nanmedian(x,axis=0);mx,mz=~np.isfinite(x),~np.isfinite(z)
    return scale(np.column_stack([np.where(mx,med,x),mx]),np.column_stack([np.where(mz,med,z),mz]))

class Pipeline:
    def __init__(self,a,u,h,c,v,k,b,p,d,X,Y,common):
        self.a=a;self.u=u;self.h=h;self.c=c;self.v=v;self.k=k;self.b=b;self.p=p;self.d=d;self.X=X;self.Y=Y;self.common=common
        self.groups=np.unique(d.groups[common]);self.idx={g:i for i,g in enumerate(self.groups)}
        self.rows=np.flatnonzero(np.isin(d.items,d.ids[common]));self.calls=0;self.edge=0.;self.crossfits=0;self.capped=0
        self.pairs=[(x,y) for x,y in v.PAIR_CANDIDATES if x in a.gases and y in a.gases]
        self.labels=list(a.gases)+['Common PC1']+['res '+g for g in a.gases]+[x+'/'+y for x,y in self.pairs]
    def splits(self,rows,seed,n):
        for tr,te in self.b.splits(self.d.rg[rows],seed,n):
            tr,te=rows[tr],rows[te];assert not set(self.d.rg[tr])&set(self.d.rg[te]);yield tr,te
    def raw(self,tr,te):
        a=copy.copy(self.a);h=self.h;d=self.d
        cap=min(len(np.unique(d.rg[tr]))-1,len(np.unique(d.items[tr]))-1);a.poly_dim=min(a.poly_dim,cap);a.ftir_dim=min(a.ftir_dim,cap)
        if min(a.poly_dim,a.ftir_dim)<2:raise ValueError('Insufficient independent training groups')
        self.capped+=int(a.poly_dim!=self.a.poly_dim or a.ftir_dim!=self.a.ftir_dim)
        f,it,ie,xt,xe,verified=h.fold_data(self.b,d,a,tr,te);assert verified and self.common[it].all() and self.common[ie].all()
        g,order,zero,basis,_,F=self.c.pca_contract(h,self.b,d,a,tr,te,f,xt,xe)
        gt,ge=d.groups[it],d.groups[ie];ut,ue=np.unique(gt),np.unique(ge);assert not set(ut)&set(ue)
        def group(pair):return h.centroids(pair[0],gt),h.centroids(pair[1],ge)
        C=h.centroids(self.X[it],gt);mask=h.eligible(self.X[it],len(self.p.SMARTS),a)&(C.std(0)>EPS)
        if not mask.any():raise ValueError('No eligible RDKit concepts')
        s=scale(*group(f['s']));c=scale(*group((self.X[it][:,mask],self.X[ie][:,mask])))
        fr=group(F);fs=scale(*fr);raw=group((xt[:,order],xe[:,order]));np.testing.assert_allclose(spectral_scores(*raw,zero,basis)[0],fr[0],atol=1e-6,rtol=1e-5)
        pred={}
        # scale() uses 1 for degenerate axes; the actual inverse uses the identical convention.
        for m,pair in [('C',c),('S',s)]:
            sd=np.where(fr[0].std(0)>EPS,fr[0].std(0),1.);pr=Ridge(alpha=a.spectral_alpha).fit(pair[0],fs[0]).predict(pair[1]);pred[m]=(pr*sd+fr[0].mean(0))@basis+zero
        pred['PCA oracle']=fr[1]@basis+zero
        if 'm' in f:meta=group(f['m']);f95=group(f['f'])
        elif hasattr(d,'meta'):
            meta=group((d.meta[it],d.meta[ie]));pc=PCA(n_components=.95,svd_solver='full').fit(xt);f95=group((pc.transform(xt),pc.transform(xe)))
        else:raise ValueError('Missing metadata: expected 4b feature m and f (PCA95)')
        self.calls+=1
        return dict(g=g,zero=zero,basis=basis,raw=raw,pred=pred,features={'C':c,'S':s,'F':fs},meta=meta,f95=f95,ut=ut,ue=ue,Y=group((self.Y[it],self.Y[ie])))
    def bundle(self,tr,te,seed):
        r=self.raw(tr,te);g=r['g'];n=len(r['ut']);index={x:i for i,x in enumerate(r['ut'])};oof={m:np.full_like(r['raw'][0],np.nan) for m in ('C','S')};seen=np.zeros(n,int)
        # Each parent's training spectral features generated independently by group crossfit.
        for ct,cv in self.splits(tr,seed,self.a.spectral_crossfit_folds):
            q=self.raw(ct,cv);ix=[index[x] for x in q['ue']];seen[ix]+=1
            for m in oof:
                oof[m][ix],edge=remap(q['pred'][m],q['g'],g);self.edge=max(self.edge,edge)
            self.crossfits+=1
        assert np.all(seen==1) and all(np.isfinite(x).all() for x in oof.values())
        X=r['features'];C,S,F=X['C'],X['S'],X['F'];rt,re=r['raw'];cp,sp=(oof['C'],r['pred']['C']),(oof['S'],r['pred']['S']);res=(rt-cp[0],re-cp[1]);np.testing.assert_allclose(cp[0]+res[0],rt);np.testing.assert_allclose(cp[1]+res[1],re)
        Cpred=scale(*spectral_scores(*cp,r['zero'],r['basis']));Spred=scale(*spectral_scores(*sp,r['zero'],r['basis']));Resid=pca_pair(*res,self.a.ftir_dim);Bands=band_pair(rt,re,g);Meta=scale(*r['meta'])
        features={'C':C,'S':S,'C+S':balanced(C,S),'Cpred':Cpred,'Spred':Spred,'C+Spred':balanced(C,Spred),'F':F,'F+meta':balanced(F,Meta),'C+F':balanced(C,F),'S+F':balanced(S,F),'C+S+F':balanced(C,S,F),'Resid':Resid,'C+Resid':balanced(C,Resid),'S+Resid':balanced(S,Resid),'Bands':Bands,'C+Bands':balanced(C,Bands),'C+Bands+Resid':balanced(C,Bands,Resid)}
        T,E,*_=self.v.property_transform(*r['Y'],self.a.gases,self.pairs);mu=T.mean(0);sd=T.std(0)
        if np.any(sd<=EPS):raise ValueError('Constant train property')
        # Property labels only for fitting/scoring. Spectral construction above does not use them.
        r.update(x=features,blocks=(C,Bands,Resid),T=T,E=E,mu=mu,sd=sd,y=(T-mu)/sd,base=(E-mu)**2,ids=np.array([self.idx[x] for x in r['ue']]),paper=join(r['f95'],r['meta']),res=res,cp=cp,sp=sp)
        return r

# Centered KRR, same families for all feature variants; block-balanced fusion.
GRID=[('Ridge',a,0.) for a in (.1,1,10,100,1000)]+[('Quadratic',a,1.) for a in (.1,1,10,100)]+[('RBF',a,g) for a in (.01,.1,1,10) for g in (.25,1,4)]
MKGRID=[(a,g,w) for a in (.01,.1,1,10) for g in (.5,2.) for w in ((1,1,1),(4,1,1),(1,4,1),(1,1,4))]

def centered_krr(K,L,y,alphas):
    col=K.mean(0);grand=col.mean();K=K-col[None,:]-col[:,None]+grand;L=L-L.mean(1,keepdims=True)-col[None,:]+grand
    ev,U=np.linalg.eigh((K+K.T)/2);ev=np.maximum(ev,0);mu=y.mean(0);rhs=U.T@(y-mu);lu=L@U
    return [mu+lu@(rhs/(ev[:,None]+a)) for a in alphas]

def predictions(b,m):
    if m=='MultiKernel':
        out=[None]*len(MKGRID);y=b['y']
        for g in (.5,2.):
            K=[];L=[]
            for x,z in b['blocks']:
                K.append(np.exp(-g*cdist(x,x,'sqeuclidean')/x.shape[1]));L.append(np.exp(-g*cdist(z,x,'sqeuclidean')/x.shape[1]))
            for w in ((1,1,1),(4,1,1),(1,4,1),(1,1,4)):
                ii=[i for i,(_,gg,ww) in enumerate(MKGRID) if gg==g and ww==w];wt=np.array(w)/sum(w);p=centered_krr(np.tensordot(wt,K,1),np.tensordot(wt,L,1),y,[MKGRID[i][0] for i in ii])
                for i,v in zip(ii,p):out[i]=v
        return np.stack(out)*b['sd']+b['mu']
    x,z=b['x'][m];out=[None]*len(GRID)
    for method in ('Ridge','Quadratic','RBF'):
        ii=[i for i,(name,_,_) in enumerate(GRID) if name==method];grid=[GRID[i][1:] for i in ii]
        # For block-balanced concatenations, retain comparable avg per-block distance;
        # restore sqrt(d) to standardize kernel distance scale used in 7a_3.
        if '+' in m:x0,z0=x*np.sqrt(x.shape[1]/len(m.split('+'))),z*np.sqrt(z.shape[1]/len(m.split('+')))
        else:x0,z0=x,z
        # Ridge block weights are intentionally balanced, not identical to raw concatenation.
        p=b['_k'].kernel_predictions(x0,z0,b['y'],method,grid)
        for i,v in zip(ii,p):out[i]=v
    return np.stack(out)*b['sd']+b['mu']

def select_eval(inner,b,m):
    loss=sum(np.sum((predictions(q,m)-q['E'])**2,axis=1) for q in inner);ix=np.argmin(loss,axis=0);p=predictions(b,m);out=p[ix,:,np.arange(len(ix))].T
    return out,ix,loss

def summary(x):
    x=np.asarray(x,float);return {'mean':np.mean(x,axis=0),'seed_sd':np.std(x,axis=0,ddof=1) if len(x)>1 else np.zeros_like(x[0]),'per_seed':x}

def score(loss,base):return 1-loss.sum(1)/np.maximum(base.sum(1),EPS)
def delta(a,b,base,draws):
    vals=score(a,base)-score(b,base);num=np.einsum('bg,sgt->sbt',draws,b-a);den=np.einsum('bg,sgt->sbt',draws,base);z=np.mean(num/np.maximum(den,EPS),axis=0)
    return {**summary(vals),'lo95':np.quantile(z,.025,axis=0),'hi95':np.quantile(z,.975,axis=0)}

def run(P,cat):
    a=P.a;names=list(MODELS)+(['PaperCat'] if cat else []);ns=len(a.seeds);ng=len(P.groups);nt=len(P.labels);shape=(ns,ng,nt)
    loss={m:np.full(shape,np.nan) for m in names};yp={m:np.full(shape,np.nan) for m in names};truth=np.full(shape,np.nan);base=np.full(shape,np.nan);abs_err={m:np.full(shape,np.nan) for m in names};sel={m:[Counter() for _ in range(nt)] for m in MODELS};fixed={m:np.full(shape,np.nan) for m in ('C','S','F')};sl={m:np.full((ns,ng),np.nan) for m in (*SPECTRAL,'Mean')};curve=[];example=None;hashes={};fold_log=[]
    for si,seed in enumerate(a.seeds):
        H=hashlib.sha256()
        for fi,(tr,te) in enumerate(P.splits(P.rows,seed,a.folds)):
            H.update(np.asarray(te,dtype='<i8').tobytes());b=P.bundle(tr,te,seed+991*(fi+1));b['_k']=P.k
            inner=[P.bundle(t,e,seed+271*(fi+1)+j) for j,(t,e) in enumerate(P.splits(tr,seed+3701*(fi+1),a.spectral_inner_folds))]
            for q in inner:q['_k']=P.k
            ix=b['ids'];assert np.isnan(base[si,ix]).all();truth[si,ix]=b['E'];base[si,ix]=b['base']
            for m in MODELS:
                pr,choice,_=select_eval(inner,b,m);assert pr.shape==b['E'].shape and np.isfinite(pr).all();yp[m][si,ix]=pr;loss[m][si,ix]=(pr-b['E'])**2;abs_err[m][si,ix]=abs(pr-b['E'])
                for t,j in enumerate(choice):sel[m][t][str((MKGRID if m=='MultiKernel' else GRID)[j])]+=1
                if m in fixed:
                    x,z=b['x'][m];fp=Ridge(alpha=10).fit(x,b['y']).predict(z)*b['sd']+b['mu'];fixed[m][si,ix]=(fp-b['E'])**2
            if cat:
                x,z=b['paper'];pr=np.empty_like(b['E'])
                # fixed historical CatBoost hyperparameters, group-level adaptation; all tasks.
                for t in range(nt):
                    model=cat(depth=6,iterations=a.iterations,learning_rate=.05,l2_leaf_reg=5,loss_function='RMSE',random_seed=42,verbose=False,thread_count=a.threads,allow_writing_files=False);model.fit(x,b['T'][:,t]);pr[:,t]=model.predict(z)
                yp['PaperCat'][si,ix]=pr;loss['PaperCat'][si,ix]=(pr-b['E'])**2;abs_err['PaperCat'][si,ix]=abs(pr-b['E'])
            rt,re=b['raw'];g=b['g'];w=P.c.weights(g);spe={'Mean':np.broadcast_to(rt.mean(0),re.shape),**b['pred']}
            for m,p in spe.items():sl[m][si,ix]=P.c.int2(p-re,w)
            # Wavenumber-wise errors on fixed display grid; interpolation for diagnostics only.
            display=np.linspace(500,4000,351);ok=(display>=g[0])&(display<=g[-1]);cv={}
            for m,p in spe.items():
                e=np.mean((p-re)**2,axis=0);u=np.full(len(display),np.nan);u[ok]=np.interp(display[ok],g,e);cv[m]=u
            curve.append((si,len(ix),cv))
            if example is None:
                # Select by structure proximity, not prediction errors or property labels.
                j=int(np.argmin(np.linalg.norm(b['x']['S'][1],axis=1)));example={'group':str(b['ue'][j]),'grid':g,'measured':re[j],'C':spe['C'][j],'S':spe['S'][j],'residual':b['res'][1][j]}
            fold_log.append({'seed':seed,'fold':fi+1,'train_groups':len(b['ut']),'test_groups':len(ix)})
            print(f'seed {seed} fold {fi+1}/{a.folds} | groups {len(ix)} | feature fits {P.calls}',flush=True)
        hashes[str(seed)]=H.hexdigest()
    assert np.isfinite(base).all() and all(np.isfinite(v).all() for v in loss.values())
    den=np.sum((truth-truth.mean(1,keepdims=True))**2,axis=1);draws=np.random.default_rng(813).multinomial(ng,np.full(ng,1/ng),size=a.bootstrap).astype(float)
    metrics={m:{'skill':summary(score(v,base)),'R2':summary(1-v.sum(1)/np.maximum(den,EPS)),'MAE':summary(abs_err[m].mean(1)),'RMSE':summary(np.sqrt(v.mean(1)))} for m,v in loss.items()}
    comparisons=[('Spred','S'),('Cpred','C'),('C+Spred','C+S'),('Resid','F'),('C+Resid','C'),('C+Resid','C+F'),('C+Bands','C+F'),('C+Bands+Resid','C+F'),('MultiKernel','C+F'),('MultiKernel','F'),('C+F','F')]
    if cat:comparisons += [('C+Resid','PaperCat'),('MultiKernel','PaperCat'),('F','PaperCat')]
    dlt={f'{m} minus {n}':delta(loss[m],loss[n],base,draws) for m,n in comparisons}
    # Fixed-Ridge checks make historical protocol changes auditable.
    fixed_stats={m:summary(score(v,base)) for m,v in fixed.items()}
    spectral={m:summary(1-v.sum(1)/np.maximum(sl['Mean'].sum(1),EPS)) for m,v in sl.items()}
    curves={}
    for m in sl:
        arr=[]
        for s in range(ns):
            a0=np.stack([c[m] for si,n,c in curve if si==s]);w=np.array([n for si,n,c in curve if si==s])[:,None];den0=np.sum(w*np.isfinite(a0),axis=0);arr.append(np.divide(np.nansum(w*a0,axis=0),den0,out=np.full(len(display),np.nan),where=den0>0))
        with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);curves[m]=np.nanmean(arr,axis=0)
    band_stats={}
    for name,(lo,hi) in BANDS.items():
        mask=(display>=lo)&(display<=hi)&np.isfinite(curves['Mean']);den0=np.sum(curves['Mean'][mask])
        band_stats[name]={m:1-np.sum(curves[m][mask])/den0 if den0>EPS else np.nan for m in SPECTRAL}
    # Compact illustrative OOF scatter, only one prespecified seed, CO2 target.
    t=P.labels.index('CO2');scatter={'truth':truth[0,:,t],'models':{m:yp[m][0,:,t] for m in ('C','F','C+Resid','MultiKernel')}}
    return {'status':'complete','tasks':P.labels,'metrics':metrics,'paired_skill_gain':dlt,'fixed_ridge':fixed_stats,'selected_params':{m:{t:dict(c) for t,c in zip(P.labels,cs)} for m,cs in sel.items()},'spectral_skill':spectral,'spectral_curve':{'grid':display,'mse':curves,'band_skill_diagnostic':band_stats},'example':{k:(v[::max(1,len(v)//400)] if isinstance(v,np.ndarray) else v) for k,v in example.items()},'scatter_seed0':scatter,'fold_log':fold_log,'partition_hashes':hashes,'checks':{'verified_feature_fits':P.calls,'crossfit_splits':P.crossfits,'rank_capped_fits':P.capped,'max_crossfit_grid_edge_fraction':P.edge,'group_coverage':'all once per seed','spectral_reconstruction_identity':'passed'}}

def plot(r,a,path):
    fig,axes=plt.subplots(3,4,figsize=(17,11),layout='constrained');ax=axes.ravel();t=r['tasks'].index('CO2');met=r['metrics'];names=list(met)
    def title(i,s):ax[i].set_title(f'{chr(97+i)}  {s}',loc='left',fontweight='bold',fontsize=10)
    def bars(i,keys,field='skill',ti=t):
        values=[met[m][field]['mean'][ti] for m in keys];err=[met[m][field]['seed_sd'][ti] for m in keys];ax[i].bar(range(len(keys)),values,yerr=err,capsize=2,color=['#BE8844' if m in STRUCT else '#228577' if m!='PaperCat' else '#888888' for m in keys]);ax[i].set_xticks(range(len(keys)),keys,rotation=45,ha='right',fontsize=8);ax[i].axhline(0,color='.5',lw=.7);ax[i].set_ylabel(field)
    title(0,'Structure-only | CO2 R²');bars(0,STRUCT,'R2');title(1,'With measured FTIR | CO2 R²');bars(1,[m for m in names if m not in STRUCT],'R2')
    title(2,'CO2 MAE (log10 Barrer)');bars(2,['S','C','F','Spred','C+F','C+Resid','C+Bands+Resid','MultiKernel']+(['PaperCat'] if 'PaperCat' in met else []),'MAE')
    title(3,'Paired CO2 skill gains (95% CI)');D=r['paired_skill_gain'];keys=list(D);v=np.array([D[k]['mean'][t] for k in keys]);lo=np.array([D[k]['lo95'][t] for k in keys]);hi=np.array([D[k]['hi95'][t] for k in keys]);ax[3].errorbar(v,range(len(keys)),xerr=np.maximum(0,[v-lo,hi-v]),fmt='o',color='#406D9B',capsize=2);ax[3].set_yticks(range(len(keys)),keys,fontsize=6.8);ax[3].axvline(0,color='.5',lw=.8);ax[3].invert_yaxis()
    title(4,'Six gases | OOF skill');raw=[r['tasks'].index(g) for g in a.gases];ks=['S','C','F','Spred','C+F','C+Resid','C+Bands','MultiKernel'];im=ax[4].imshow([[met[m]['skill']['mean'][j] for j in raw] for m in ks],aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1);ax[4].set_xticks(range(len(raw)),a.gases);ax[4].set_yticks(range(len(ks)),ks,fontsize=8);fig.colorbar(im,ax=ax[4],shrink=.7)
    title(5,'Common / residual / ratio tasks');ts=[j for j in range(len(r['tasks'])) if j not in raw];im=ax[5].imshow([[met[m]['skill']['mean'][j] for j in ts] for m in ks],aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1);ax[5].set_xticks(range(len(ts)),[r['tasks'][j] for j in ts],rotation=65,ha='right',fontsize=7);ax[5].set_yticks(range(len(ks)),ks,fontsize=8);fig.colorbar(im,ax=ax[5],shrink=.7)
    title(6,'Structure → processed spectrum');sk=r['spectral_skill'];ax[6].bar(range(3),[sk[m]['mean'] for m in SPECTRAL],yerr=[sk[m]['seed_sd'] for m in SPECTRAL],color=['#BE8844','#406D9B','#637580'],capsize=2);ax[6].set_xticks(range(3),SPECTRAL);ax[6].set_ylabel('OOF spectral skill');ax[6].axhline(0,color='.5')
    title(7,'Wavenumber-wise spectral skill');cur=r['spectral_curve'];g=cur['grid'];den=cur['mse']['Mean'];forplot=[]
    for m in ('C','S','PCA oracle'):
        val=np.divide(cur['mse'][m],den,out=np.full_like(den,np.nan),where=den>EPS);ax[7].plot(g,1-val,label=m,lw=1)
    ax[7].set_ylim(-2,1.05);ax[7].invert_xaxis();ax[7].legend(fontsize=7);ax[7].set_xlabel('Wavenumber (cm⁻¹)');ax[7].set_ylabel('Skill (clipped for display)')
    title(8,'Held-out processed spectrum');e=r['example'];
    for m in ('measured','C','S'):ax[8].plot(e['grid'],e[m],label=m,lw=1)
    ax[8].invert_xaxis();ax[8].legend(fontsize=7);ax[8].set_xlabel('Wavenumber (cm⁻¹)')
    title(9,'Measured − RDKit predicted');ax[9].plot(e['grid'],e['residual'],color='#8D73AD',lw=1);ax[9].axhline(0,color='.5',lw=.7);ax[9].invert_xaxis();ax[9].set_xlabel('Wavenumber (cm⁻¹)')
    title(10,'CO2 OOF predictions | first seed');s=r['scatter_seed0'];y=s['truth'];lim=[min(y.min(),*(v.min() for v in s['models'].values())),max(y.max(),*(v.max() for v in s['models'].values()))];ax[10].plot(lim,lim,'--',color='.5',lw=.8)
    for m,v in s['models'].items():ax[10].scatter(y,v,s=9,alpha=.55,label=m)
    ax[10].legend(fontsize=7);ax[10].set_xlabel('Measured log P');ax[10].set_ylabel('Predicted log P')
    title(11,'Audit and interpretation');ax[11].axis('off');c=r['checks'];ax[11].text(0,1,f"Trusted groups: {r['coverage']['common_groups']}\nOuter: {len(a.seeds)} × {a.folds}; inner: {a.spectral_inner_folds}\nSpectral crossfit: {a.spectral_crossfit_folds} folds per fit\nPCA verified: {c['verified_feature_fits']}\nCrossfit splits: {c['crossfit_splits']}\nRank capped: {c['rank_capped_fits']}\nMax grid edge fraction: {c['max_crossfit_grid_edge_fraction']:.3f}\nAll fits group isolated\nRidge / quadratic / RBF selected inside CV\nBands: local area / centroid / RMS width proxies\nRatios: database contrasts, conditions unverified\nResidual is not a causal mechanism\nNo FTIR required for structure-only models",va='top',fontsize=9,linespacing=1.45)
    fig.suptitle('4_latent_8a | Cross-fitted spectral residual property prediction\nStructure-only vs measured FTIR | nested grouped OOF | exploratory',fontweight='bold',fontsize=16);fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    here=Path(__file__).resolve().parent;extra=argparse.ArgumentParser(add_help=False);extra.add_argument('--spectral-inner-folds',type=int,default=3);extra.add_argument('--spectral-crossfit-folds',type=int,default=3);extra.add_argument('--spectral-alpha',type=float,default=10);extra.add_argument('--skip-catboost',action='store_true');e,rest=extra.parse_known_args();sys.argv=[sys.argv[0],*rest]
    import importlib.util
    def load(p,name):
        if not p.is_file():raise FileNotFoundError(f'Required upstream: {p}')
        s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
    u=load(here/'4_latent_7a_task_specific_latent_sensitivity.py','up7a8');a=u.parse();vars(a).update(vars(e));root=Path(a.root).resolve() if a.root else here
    if min(a.spectral_inner_folds,a.spectral_crossfit_folds)<2 or a.spectral_alpha<=0:raise ValueError('Invalid nested options')
    h=load(root/'4_latent_6a_dual_modal_semantic_probe.py','up6a8');c=load(root/'4_latent_6c_cross_modal_spectral_grounding.py','up6c8');v=load(root/'4_latent_7a_2_common_specific_property_decomposition.py','up728');k=load(root/'4_latent_7a_3_information_accessibility_audit.py','up738')
    ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    if not ap.exists() and not a.audit_json:ap=root/ap.name
    a.audit_json=str(ap);cat=None;catstatus='disabled'
    if not a.skip_catboost and not a.self_test:
        try:from catboost import CatBoostRegressor as cat;catstatus='available; fixed paper-style group adaptation'
        except ImportError:catstatus='not installed; paper-style baseline omitted'
    if a.self_test:a.seeds=[40,42];a.folds=3;a.poly_dim=a.ftir_dim=10;a.min_positive=3;a.spectral_inner_folds=2;a.spectral_crossfit_folds=2;a.bootstrap=100;a.threads=2;a.dpi=100
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            b,p,d,X=h.synthetic(a);rng=np.random.default_rng(732);d.meta=np.eye(3)[np.asarray(d.groups)%3];q=X[:,4:];common=q[:,0]+q[:,1];Y=np.column_stack([common*2+q[:,j%4]*.5+rng.normal(size=len(X))*.25 for j,g in enumerate(a.gases)]);Y[::19,-1]=np.nan;source={'synthetic':True};lsrc={'synthetic':True}
        else:
            b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','up4b8');p=load(root/'4_latent_5a_chemical_latent_probing.py','up5a8');d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a)
        X=np.asarray(X,float);assert X.shape==(len(d.ids),len(p.NAMES)) and np.isfinite(X).all();common,cov=u.coverage(d,Y,a.gases)
        if cov['common_groups']<max(a.min_common_groups,3*a.folds):raise ValueError('Too few complete trusted groups; no imputation')
        P=Pipeline(a,u,h,c,v,k,b,p,d,X,Y,common);r=run(P,cat)
    r.update(stage=STAGE,revision='v1.0',coverage=cov,config=vars(a),source={key:source[key] for key in ('source','checkpoint','checkpoint_sha256','audit_sha256','synthetic') if key in source},label_source=lsrc,catboost_status=catstatus,bands=BANDS,protocol={
      'cohort':'Same complete trusted A+B cohort and restricted-row union-group splits as 7a_2/7a_3. Group averages of item log10 labels; test property labels never input. All 19 tasks by default; CO2 primary, remaining exploratory.',
      'spectral':'Fixed alpha=10 default translator on paired group-standardized polymer or RDKit and FTIR PCA scores. Parent train spectral basis only; actual inverse transform verified via 6c. Every parent (inner or outer) training group gets a prediction from a separate grouped crossfit child with its own PCA/descriptor mask/grid; outer/inner validation gets prediction from whole parent training fit. Child spectra interpolated onto parent train grid, endpoint clipping <=5% and tracked. Parent feature transformation fits on parent train only, not fully leave-one-out for train preprocessing. Residual = processed measured minus C-predicted; training residuals cross-fitted, not in-sample. No target-property label in spectral translator.',
      'features':'Cpred/Spred are predicted spectra projected into parent train FTIR basis; Resid uses PCA of crossfit spectral residuals. Bands = mean local positive area, centroid and RMS width after endpoint baseline subtraction; missing indicators/median imputation train only. Not unique assignments, absolute absorbance, actual fitted peaks or direct morphology. Structure-only C,S,C+S,Cpred,Spred,C+Spred require no measured test FTIR as input; code audits measured test spectra but prediction features for these variants only use structure and fitted training transforms. Other models require measured FTIR; meta variants additionally require known category/family. No local environment/Morgan/DFT yet.',
      'prediction':'All variants independently select model family and hyperparameters in grouped inner CV, scored by pooled validation SSE in target units. Ridge/Quadratic/RBF common grid; concatenations block-balanced, not raw concat; MultiKernel nonnegative predeclared normalized mixture of C/Bands/Resid RBF kernels, tuned internally. PaperCat fixed original-style PCA95 + metadata CatBoost adapted to group grain/cohort, not exact paper reproduction. Fixed alpha10 S/F/C archived for reference. No outer model winner selected as final deployable model.',
      'metrics':'Skill relative to fold train mean; R2 relative to pooled per-seed held-out mean; MAE/RMSE target units. Common/residual targets fold-defined; cross-fold R2 there is descriptive. Group bootstrap paired fixed OOF, same group draws across seeds, no retraining or multiplicity correction. Wavenumber curve interpolated for diagnostics, not fitted, clipped display only. Ratio labels not verified same experimental conditions. Spectral oracle uses measured FTIR, not deployable. Example selected by S proximity instead of error.',
      'limits':'Residual is unexplained by chosen C translator, not automatically physical non-additivity, morphology or independent information. RBF mixing and spectral parameterization are inductive biases, not evidence of new inputs. No external test or chemical-family holdout in 8a. No attribution to pretraining absent random encoder/Morgan controls. Compact aggregate JSON; no full OOF except small illustration.'})
    # Verify same outer partitions with historical result if available. Different source/CLI may legitimately differ.
    ref=root/'4_latent_7a_3_outputs/4_latent_7a_3_information_accessibility_audit.json';ref=ref if ref.is_file() else root/ref.name
    if ref.is_file() and not a.self_test:
        q=json.loads(ref.read_text(encoding='utf-8'));old=q.get('checks',{}).get('partition_hashes',{});r['reference_7a_3']={'path':str(ref),'status':'matched' if old==r['partition_hashes'] else 'hash absent or differs; inspect protocol','common_groups_match':q.get('coverage',{}).get('common_groups')==cov['common_groups'],'common_items_match':q.get('coverage',{}).get('common_item_ids')==np.asarray(cov['common_item_ids']).tolist(),'source_hash_matches':{key:q.get('source',{}).get(key)==source.get(key) for key in ('audit_sha256','checkpoint_sha256')},'label_hash_match':q.get('label_source',{}).get('sha256')==lsrc.get('sha256')}
        if q.get('task_names')==r['tasks'] and old==r['partition_hashes']:
            r['reference_7a_3']['fixed_ridge_max_abs_skill_diff']={m:float(np.max(np.abs(np.asarray(q['representations'][m]['scores']['FixedRidge']['mean'])-r['fixed_ridge'][m]['mean']))) for m in ('S','F','C')}
    else:r['reference_7a_3']={'status':'not checked (self-test or missing)'}
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_8a_self_test_outputs' if a.self_test else '4_latent_8a_outputs');out.mkdir(parents=True,exist_ok=True);png=out/(STAGE+'.png');js=out/(STAGE+'.json');plot(r,a,png);js.write_text(json.dumps(v.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');print(f'[done] {png}\n{js} ({js.stat().st_size/1024:.1f} KiB)',flush=True)
if __name__=='__main__':main()
