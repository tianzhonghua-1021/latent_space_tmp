#!/usr/bin/env python
"""8b: functional-group additivity and spectral/property utility audit.
One PNG and compact JSON. All learned transforms are nested/group isolated.
Spectral responses are associations on processed spectra, not unique normal modes.
Requires earlier 4b/5a/6a/6c/7a/7a_2/7a_3/8a scripts and their data.
"""
from __future__ import annotations
import argparse, copy, hashlib, itertools, json, sys, warnings
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_8b_functional_group_additivity_audit'
EPS=1e-10
ALPHAS=(.1,1.,10.,100.,1000.)
SPECS=('G','C','G+square','G+pair','C+context','S')
ALLSPECS=SPECS+('C fixed PCA','PCA oracle')
GAIN_PAIRS=(('C','G'),('G+square','G'),('G+pair','G+square'),('G+pair','G'),('C+context','C'),('C','C fixed PCA'))
COLORS={'G':'#D3A35B','C':'#BE8844','G+square':'#9A7449','G+pair':'#8D73AD','C+context':'#B75C61','S':'#406D9B','C fixed PCA':'#A0A0A0','PCA oracle':'#637580'}

def load(p,n):
    import importlib.util
    if not p.is_file():raise FileNotFoundError(f'Required upstream: {p}')
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m

def scale(x,z):
    sd=x.std(0);sd=np.where(sd>EPS,sd,1.);return (x-x.mean(0))/sd,(z-x.mean(0))/sd

def concat(x,z):return tuple(np.column_stack(v) for v in zip(x,z))
def balanced(*pairs):return tuple(np.column_stack([v/np.sqrt(v.shape[1]) for v in vv])*np.sqrt(sum(v.shape[1] for v in vv)/len(vv)) for vv in zip(*pairs))
def pca_pair(x,z,k):
    n=min(k,x.shape[1],len(x)-1);p=PCA(n_components=n,svd_solver='full').fit(x);return scale(p.transform(x),p.transform(z))

def augmented(base,blocks,factor):
    # Preserve the main-effect penalty scale. Each additional block receives a
    # dimension-adjusted common penalty; all alphas and factors chosen inside CV.
    p=base[0].shape[1];out=base
    for bl in blocks:
        if bl[0].shape[1]:out=concat(out,tuple(v*factor*np.sqrt(p/bl[0].shape[1]) for v in bl))
    return out

def product_block(x,z,ii,jj,raw,minpos):
    # Use standardized main effects; select co-occurrence in TRAIN raw group data.
    # This describes group-level co-abundance, not a local bond environment.
    pairs=[(i,j) for i,j in zip(ii,jj) if np.sum((raw[:,i]>EPS)&(raw[:,j]>EPS))>=minpos]
    if not pairs:return (np.empty((len(x),0)),np.empty((len(z),0))),[]
    i,j=np.asarray(pairs).T;t=x[:,i]*x[:,j];e=z[:,i]*z[:,j];ok=t.std(0)>EPS
    return scale(t[:,ok],e[:,ok]),[v for v,k in zip(pairs,ok) if k]

def spectral_configs(m):
    return [(a,b) for b in ((.25,1.) if m in ('G+square','G+pair','C+context') else (0.,)) for a in ALPHAS]

def spectral_x(b,m,factor):
    x=b['spectral_x'];bl=b['blocks']
    if m=='G+square':return augmented(x['G'],[bl['square']],factor)
    if m=='G+pair':return augmented(x['G'],[bl['square'],bl['pair']],factor)
    if m=='C+context':return augmented(x['C'],[bl['context']],factor)
    return x[m]

def spectral_fit(b,m,config):
    a,f=config;x,z=spectral_x(b,m,f);model=Ridge(alpha=a).fit(x,b['raw'][0]);return model.predict(z),model

def spectral_select(inner,m):
    configs=spectral_configs(m);errs=[]
    for config in configs:
        errs.append(sum(np.sum(q['int2'](spectral_fit(q,m,config)[0]-q['raw'][1],q['w'])) for q in inner))
    return configs[int(np.argmin(errs))]

class Data:
    def __init__(self,a,u,h,c,v,k,old,b,p,d,X,Y,common):
        self.a=a;self.u=u;self.h=h;self.c=c;self.v=v;self.k=k;self.old=old;self.b=b;self.p=p;self.d=d;self.X=X;self.Y=Y;self.common=common
        self.groups=np.unique(d.groups[common]);self.idx={g:i for i,g in enumerate(self.groups)};self.rows=np.flatnonzero(np.isin(d.items,d.ids[common]));self.calls=0;self.capped=0
        self.pairs=[(x,y) for x,y in v.PAIR_CANDIDATES if x in a.gases and y in a.gases];self.labels=list(a.gases)+['Common PC1']+['res '+g for g in a.gases]+[x+'/'+y for x,y in self.pairs];self.bands=old.BANDS
        self.pmods=['C','S','F','C+F','Fgroup']+[f'{p}:{n}' for n in self.bands for p in ('Band','C+Band','Drop')]
    def splits(self,rows,seed,n):
        for tr,te in self.b.splits(self.d.rg[rows],seed,n):
            tr,te=rows[tr],rows[te];assert not set(self.d.rg[tr])&set(self.d.rg[te]);yield tr,te
    def bundle(self,tr,te):
        a=copy.copy(self.a);d=self.d;h=self.h;n=min(len(np.unique(d.rg[tr]))-1,len(np.unique(d.items[tr]))-1);a.poly_dim=min(a.poly_dim,n);a.ftir_dim=min(a.ftir_dim,n);self.capped+=int(a.poly_dim!=self.a.poly_dim or a.ftir_dim!=self.a.ftir_dim)
        f,it,ie,xt,xe,verified=h.fold_data(self.b,d,a,tr,te);assert verified and self.common[it].all() and self.common[ie].all()
        g,order,zero,basis,_,F=self.c.pca_contract(h,self.b,d,a,tr,te,f,xt,xe)
        gt,ge=d.groups[it],d.groups[ie];ut,ue=np.unique(gt),np.unique(ge);assert not set(ut)&set(ue)
        def group(pair):return h.centroids(pair[0],gt),h.centroids(pair[1],ge)
        rt,re=group((xt[:,order],xe[:,order]));ct,ce=group((self.X[it],self.X[ie]));S=scale(*group(f['s']));fr=group(F);Fs=scale(*fr)
        # Match 8a full C exactly. In addition, enforce group-level support for
        # group model effects/interaction blocks, not merely item counts.
        m=h.eligible(self.X[it],len(self.p.SMARTS),a)&(ct.std(0)>EPS);names=np.asarray(self.p.NAMES);smart=len(self.p.SMARTS)
        if not m.any():raise ValueError('No supported RDKit descriptors')
        C=scale(ct[:,m],ce[:,m]);ix=np.flatnonzero(m);raw=ct[:,m];gix=np.flatnonzero((ix<smart)&((raw>EPS).sum(0)>=a.min_positive)&((raw<=EPS).sum(0)>=a.min_positive));cix=np.flatnonzero(ix>=smart)
        if not len(gix):raise ValueError('No supported SMARTS groups; inspect min-positive')
        G=(C[0][:,gix],C[1][:,gix]);sq,sqnames=product_block(*C,gix,gix,raw,a.min_positive)
        ij=list(itertools.combinations(gix,2));pair,pairnames=product_block(*C,[i for i,j in ij],[j for i,j in ij],raw,a.min_positive)
        ij=list(itertools.product(gix,cix));ctx,ctxnames=product_block(*C,[i for i,j in ij],[j for i,j in ij],raw,a.min_positive)
        x={'C':C,'S':S,'F':Fs,'C+F':balanced(C,Fs),'Fgroup':pca_pair(rt,re,a.ftir_dim)};bandmask={}
        for name,(lo,hi) in self.bands.items():
            mask=(g>=lo)&(g<=hi)
            if mask.sum()<3 or (~mask).sum()<3 or g[0]>lo or g[-1]<hi:raise ValueError(f'Incomplete grid for {name}: {g[0]:g}–{g[-1]:g}, {mask.sum()} points')
            B=pca_pair(rt[:,mask],re[:,mask],self.a.band_rank);x[f'Band:{name}']=B;x[f'C+Band:{name}']=balanced(C,B);x[f'Drop:{name}']=pca_pair(rt[:,~mask],re[:,~mask],a.ftir_dim);bandmask[name]=mask
        T,E,*_=self.v.property_transform(*group((self.Y[it],self.Y[ie])),a.gases,self.pairs);mu=T.mean(0);sd=T.std(0)
        if np.any(sd<=EPS):raise ValueError('Constant target in training fold')
        # Historical C->FTIR fixed alpha 10 and PCA reconstruction, exactly like 8a.
        sdF=np.where(fr[0].std(0)>EPS,fr[0].std(0),1.);pred=(Ridge(alpha=10).fit(C[0],Fs[0]).predict(C[1])*sdF+fr[0].mean(0))@basis+zero
        self.calls+=1
        return dict(g=g,w=self.c.weights(g),int2=self.c.int2,raw=(rt,re),spectral_x={'C':C,'G':G,'S':S},blocks={'square':sq,'pair':pair,'context':ctx},interaction_names={'square':[(str(names[ix[i]]),str(names[ix[j]])) for i,j in sqnames],'pair':[(str(names[ix[i]]),str(names[ix[j]])) for i,j in pairnames],'context':[(str(names[ix[i]]),str(names[ix[j]])) for i,j in ctxnames]},interaction_counts=[len(sqnames),len(pairnames),len(ctxnames)],names=names[ix],gnames=names[ix[gix]],gix=gix,rawC=(ct[:,m],ce[:,m]),baseline_spectra={'C fixed PCA':pred,'PCA oracle':fr[1]@basis+zero},x=x,T=T,E=E,mu=mu,sd=sd,y=(T-mu)/sd,base=(E-mu)**2,ids=np.array([self.idx[x] for x in ue]),ut=ut,ue=ue,bandmask=bandmask)

def property_candidates(b,m,k,grid):
    x,z=b['x'][m];out=[None]*len(grid)
    for method in ('Ridge','Quadratic','RBF'):
        ii=[i for i,(n,_,_) in enumerate(grid) if n==method];p=k.kernel_predictions(x,z,b['y'],method,[grid[i][1:] for i in ii])
        for i,v in zip(ii,p):out[i]=v
    return np.stack(out)*b['sd']+b['mu']

def property_predict(inner,b,m,k,grid):
    loss=sum(np.sum((property_candidates(q,m,k,grid)-q['E'])**2,axis=1) for q in inner);ii=np.argmin(loss,axis=0);p=property_candidates(b,m,k,grid);return p[ii,:,np.arange(len(ii))].T,ii

def fit_response(b,models,anchors,display,rng,randomn,minheld):
    """Signed additive coefficient and independent test contrast (nuisance TRAIN only).
    Curves stored in processed intensity per training SD; contrast is descriptive.
    Window enrichment compared with same-width random shifted windows.
    """
    g=b['g'];rt,re=b['raw'];out={};C=b['spectral_x']['C'];raw=b['rawC']
    in_grid=(display>=g[0])&(display<=g[-1]);
    def interp(x):
        q=np.full(len(display),np.nan);q[in_grid]=np.interp(display[in_grid],g,x);return q
    for nm,(label,windows,role) in anchors.items():
        entry={};out[nm]=entry
        for model in ('G','C'):
            names=b['gnames'] if model=='G' else b['names'];
            if nm not in names:continue
            j=list(names).index(nm);coef=models[model].coef_[:,j];entry[model]=interp(coef)
            if not windows:continue
            mask=np.zeros(len(g),bool)
            for lo,hi in windows:mask|=(g>=lo)&(g<=hi)
            w=b['w'];energy=np.sum(coef**2*w);frac=w[mask].sum()/w.sum()
            if energy<=EPS or frac<=EPS:continue
            enrich=lambda mm:np.sum(coef[mm]**2*w[mm])/energy/max(EPS,w[mm].sum()/w.sum())
            null=[]
            # Circular random shifts preserve window widths and multiplicity on index grid;
            # irregular wavenumber spacing means widths are approximate; weights correct fraction.
            for _ in range(randomn):null.append(enrich(np.roll(mask,int(rng.integers(1,len(g))))))
            entry[model+'_enrich']=[enrich(mask),float(np.quantile(null,.95))]
        if nm not in b['names']:continue
        j=list(b['names']).index(nm);x,z=C;keep=np.arange(x.shape[1])!=j
        if np.sum(raw[1][:,j]>EPS)<minheld or np.sum(raw[1][:,j]<=EPS)<minheld:continue
        if keep.any():
            mx=Ridge(alpha=10).fit(x[:,keep],x[:,j]);my=Ridge(alpha=10).fit(x[:,keep],rt);u=z[:,j]-mx.predict(z[:,keep]);v=re-my.predict(z[:,keep])
        else:u=z[:,j]-x[:,j].mean();v=re-rt.mean(0)
        u=u-u.mean();v=v-v.mean(0);den=u@u
        if den<=EPS or den/max(EPS,np.sum((z[:,j]-z[:,j].mean())**2))<.05:continue
        response=u@v/den;entry['heldout']=interp(response)
        if 'C' in entry:
            coef=models['C'].coef_[:,j];w=b['w'];dd=np.sqrt(np.sum(coef**2*w)*np.sum(response**2*w));entry['cosine']=float(np.sum(coef*response*w)/dd) if dd>EPS else np.nan
    return out

def nanmean(a,axis=0):
    a=np.asarray(a,float);n=np.isfinite(a).sum(axis=axis);return np.divide(np.nansum(a,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)

def run(P):
    a=P.a;old=P.old;ns=len(a.seeds);ng=len(P.groups);nt=len(P.labels);bn=list(P.bands);nb=len(bn);display=np.linspace(500,4000,351)
    shape=(ns,ng,nt);loss={m:np.full(shape,np.nan) for m in P.pmods};ab={m:np.full(shape,np.nan) for m in P.pmods};base=np.full(shape,np.nan);truth=np.full(shape,np.nan)
    sl={m:np.full((ns,ng,nb+1),np.nan) for m in (*ALLSPECS,'Mean')};curve={m:np.zeros((ns,len(display))) for m in sl};cw=np.zeros((ns,len(display)));responses=[];folds=[];hashes={};interactions={};selected={m:Counter() for m in SPECS};pselected={m:Counter() for m in P.pmods};example=None;fixed={m:np.full(shape,np.nan) for m in ('C','S','F')}
    # Same candidate list as 8a, property task selection by inner pooled SSE.
    for si,seed in enumerate(a.seeds):
        H=hashlib.sha256()
        for fi,(tr,te) in enumerate(P.splits(P.rows,seed,a.folds)):
            H.update(np.asarray(te,dtype='<i8').tobytes());b=P.bundle(tr,te);inner=[P.bundle(t,e) for t,e in P.splits(tr,seed+3701*(fi+1),a.audit_inner_folds)]
            ix=b['ids'];assert np.isnan(base[si,ix]).all();truth[si,ix]=b['E'];base[si,ix]=b['base'];rt,re=b['raw'];g=b['g'];w=b['w']
            predictions={'Mean':np.broadcast_to(rt.mean(0),re.shape),**b['baseline_spectra']};models={}
            for m in SPECS:
                cfg=spectral_select(inner,m);pr,model=spectral_fit(b,m,cfg);predictions[m]=pr;models[m]=model;selected[m][str(cfg)]+=1
                # Effective response to a +1 SD perturbation of the centered product feature.
                # These are not atomic effects; all other fitted feature coordinates held fixed.
                if m in ('G+pair','C+context'):
                    p=b['spectral_x']['G' if m=='G+pair' else 'C'][0].shape[1];offset=p
                    for key in (('square','pair') if m=='G+pair' else ('context',)):
                        nn=b['interaction_names'][key];n=len(nn)
                        if n:
                            coef=model.coef_[:,offset:offset+n]*cfg[1]*np.sqrt(p/n)
                            for row,name in enumerate(nn):
                                vv=coef[:,row];ee=vv**2*w;total=ee.sum();frac=[ee[b['bandmask'][band]].sum()/max(EPS,total) for band in bn]
                                interactions.setdefault((m,key,*name),[]).append([np.sqrt(total/w.sum()),*frac])
                        offset+=n
            masks=[np.ones(len(g),bool)]+[b['bandmask'][n] for n in bn]
            valid=(display>=g[0])&(display<=g[-1]);cw[si,valid]+=len(ix)
            for m,pr in predictions.items():
                err=pr-re;assert np.isfinite(err).all()
                for j,mask in enumerate(masks):sl[m][si,ix,j]=b['int2'](err[:,mask],w[mask])
                curve[m][si,valid]+=len(ix)*np.interp(display[valid],g,np.mean(err**2,axis=0))
            for m in P.pmods:
                pr,ii=property_predict(inner,b,m,P.k,old.GRID);loss[m][si,ix]=(pr-b['E'])**2;ab[m][si,ix]=abs(pr-b['E']);pselected[m][str(old.GRID[ii[P.labels.index('CO2')]])]+=1
                if m in fixed:
                    x,z=b['x'][m];q=Ridge(alpha=10).fit(x,b['y']).predict(z)*b['sd']+b['mu'];fixed[m][si,ix]=(q-b['E'])**2
            responses.append((si,fit_response(b,models,P.c.ANCHORS,display,np.random.default_rng(seed+fi*1009),a.window_controls,a.min_heldout_positive)))
            if example is None:
                j=int(np.argmin(np.linalg.norm(b['spectral_x']['S'][1],axis=1)));example={'group':str(b['ue'][j]),'grid':g,'measured':re[j],**{m:predictions[m][j] for m in ('G','C','G+pair','C+context','S')}}
            folds.append({'seed':seed,'fold':fi+1,'train_groups':len(b['ut']),'test_groups':len(ix),'groups_supported':list(b['gnames']),'interaction_counts':b['interaction_counts']})
            print(f'seed {seed} fold {fi+1}/{a.folds} | feature fits {P.calls} | square/pair/context {b["interaction_counts"]}',flush=True)
        hashes[str(seed)]=H.hexdigest()
    assert np.isfinite(base).all() and all(np.isfinite(v).all() for v in [*loss.values(),*sl.values()]);draws=np.random.default_rng(813).multinomial(ng,np.full(ng,1/ng),size=a.bootstrap).astype(float)
    den=np.sum((truth-truth.mean(1,keepdims=True))**2,axis=1);metrics={m:{'skill':old.summary(old.score(v,base)),'R2':old.summary(1-v.sum(1)/np.maximum(den,EPS)),'MAE':old.summary(ab[m].mean(1))} for m,v in loss.items()}
    sp={m:old.summary(old.score(sl[m],sl['Mean'])) for m in ALLSPECS};spgain={f'{m} minus {n}':old.delta(sl[m],sl[n],sl['Mean'],draws) for m,n in GAIN_PAIRS}
    gains={};drop={}
    for n in bn:
        gains[n]=old.delta(loss[f'C+Band:{n}'],loss['C'],base,draws);drop[n]=old.delta(loss['Fgroup'],loss[f'Drop:{n}'],base,draws)
    # Paired spectral gain vs same-group property gain in separate quantities.
    response={};support={}
    for nm in P.c.ANCHORS:
        response[nm]={};support[nm]={}
        for key in ('G','C','heldout','G_enrich','C_enrich','cosine'):
            vals=[q[nm][key] for _,q in responses if nm in q and key in q[nm]];support[nm][key]=len(vals)
            if not vals:continue
            if key in ('G','C','heldout'):
                response[nm][key]=nanmean(vals)
                # Sign agreement measured across folds only at each displayed coordinate.
                if key!='heldout':response[nm][key+'_abs']=nanmean(np.abs(vals))
            else:
                seedvals=[nanmean([q[nm][key] for s,q in responses if s==i and nm in q and key in q[nm]]) if any(s==i and nm in q and key in q[nm] for s,q in responses) else np.full(np.shape(vals[0]),np.nan) for i in range(ns)];response[nm][key]={'mean':nanmean(seedvals),'per_seed':seedvals,'fold_support':len(vals)}
    curves={m:nanmean(np.divide(v,cw,out=np.full_like(v,np.nan),where=cw>0)) for m,v in curve.items()}
    spec_curve={m:1-np.divide(v,curves['Mean'],out=np.full_like(v,np.nan),where=curves['Mean']>EPS) for m,v in curves.items() if m!='Mean'}
    return {'status':'complete','tasks':P.labels,'spectral_band_order':['All']+bn,'spectral_skill':sp,'paired_spectral_gain':spgain,'property_metrics':metrics,'conditional_band_gain':gains,'band_removal_gain':drop,'spectral_curve':{'grid':display,'skill':spec_curve},'response':response,'response_support':support,'interaction_response_summary':{ '|'.join(key):{'supported_folds':len(vals),'mean_RMS_intensity_per_product_SD':float(np.mean(np.asarray(vals)[:,0])),'mean_energy_fraction_by_band':np.mean(np.asarray(vals)[:,1:],axis=0)} for key,vals in sorted(interactions.items(),key=lambda kv:-np.mean(np.asarray(kv[1])[:,0]))[:50]},'example':{k:(v[::max(1,len(v)//400)] if isinstance(v,np.ndarray) else v) for k,v in example.items()},'selected_spectral_params':{m:dict(c) for m,c in selected.items()},'selected_CO2_property_params':{m:dict(c) for m,c in pselected.items()},'fixed_ridge':{m:old.summary(old.score(v,base)) for m,v in fixed.items()},'partition_hashes':hashes,'fold_log':folds,'checks':{'verified_feature_fits':P.calls,'rank_capped_fits':P.capped,'group_coverage':'all groups once per seed','all_outer_inner_fits_group_isolated':True}}

def plot(r,a,path):
    fig,axes=plt.subplots(4,4,figsize=(21,16),layout='constrained');ax=axes.ravel();sp=r['spectral_skill'];ts=r['tasks'];bn=r['spectral_band_order'][1:];co=ts.index('CO2');pm=r['property_metrics'];g=r['spectral_curve']['grid'];anc=r['response'];focus=[t for t in ('CO2','Common PC1','res CH4','res CO2','H2/He','He/CH4') if t in ts];ti=[ts.index(t) for t in focus]
    def title(i,s):ax[i].set_title(f'{chr(97+i)}  {s}',loc='left',fontweight='bold',fontsize=10)
    def heat(i,z,rows,cols,label,lim=None):
        z=np.asarray(z,float);lim=lim or max(.1,np.nanmax(abs(z)) if np.isfinite(z).any() else .1);im=ax[i].imshow(z,aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim);ax[i].set_yticks(range(len(rows)),rows,fontsize=8);ax[i].set_xticks(range(len(cols)),cols,rotation=40,ha='right',fontsize=8);fig.colorbar(im,ax=ax[i],shrink=.75,label=label)
    def errbar(i,keys,vals,lo,hi):
        vals=np.asarray(vals);ax[i].errorbar(vals,range(len(keys)),xerr=np.maximum(0,[vals-np.asarray(lo),np.asarray(hi)-vals]),fmt='o',capsize=2,color='#406D9B');ax[i].set_yticks(range(len(keys)),keys,fontsize=8);ax[i].invert_yaxis();ax[i].axvline(0,color='.5',lw=.8)
    title(0,'Global spectral predictability');ax[0].bar(range(len(sp)),[s['mean'][0] for s in sp.values()],yerr=[s['seed_sd'][0] for s in sp.values()],color=[COLORS[m] for m in sp],capsize=2);ax[0].set_xticks(range(len(sp)),list(sp),rotation=40,ha='right',fontsize=8);ax[0].axhline(0,color='.5');ax[0].set_ylabel('OOF spectral skill')
    title(1,'Band spectral skill');heat(1,[sp[m]['mean'][1:] for m in ALLSPECS],ALLSPECS,bn,'Skill',1)
    title(2,'Spectral gains | paired bootstrap');D=r['paired_spectral_gain'];ks=list(D);errbar(2,ks,[D[k]['mean'][0] for k in ks],[D[k]['lo95'][0] for k in ks],[D[k]['hi95'][0] for k in ks]);ax[2].set_xlabel('Δ spectral skill (95% CI)')
    title(3,'Statistical gain by band');heat(3,[D[k]['mean'][1:] for k in ks],ks,bn,'Δ skill')
    title(4,'Wavenumber-dependent predictability')
    for m in ('G','C','G+pair','C+context','S','PCA oracle'):ax[4].plot(g,r['spectral_curve']['skill'][m],lw=1,color=COLORS[m],label=m)
    ax[4].set_xlim(g[-1],g[0]);ax[4].set_ylim(-1.5,1.05);ax[4].axhline(0,color='.5');ax[4].legend(fontsize=7,ncol=2);ax[4].set_xlabel('Wavenumber (cm⁻¹)');ax[4].set_ylabel('Skill (display clipped)')
    for i,m in ((5,'G'),(6,'C')):
        title(i,('Group' if m=='G' else 'Full chemistry')+' anchor-response map');keys=[n for n in anc if m in anc[n]]
        if keys:
            zz=np.asarray([anc[n][m] for n in keys]);lim=max(EPS,np.nanmax(abs(zz)));im=ax[i].imshow(zz,aspect='auto',extent=[g[0],g[-1],len(keys)-.5,-.5],cmap='RdBu_r',vmin=-lim,vmax=lim);ax[i].invert_xaxis();ax[i].set_yticks(range(len(keys)),keys,fontsize=7);fig.colorbar(im,ax=ax[i],shrink=.7,label='Intensity / train SD')
        ax[i].set_xlabel('Wavenumber (cm⁻¹)')
    title(7,'Target-band energy enrichment');keys=[n for n in anc if 'C_enrich' in anc[n]];xx=np.arange(len(keys));ax[7].bar(xx-.25,[anc[n].get('G_enrich',{}).get('mean',[np.nan,np.nan])[0] for n in keys],.25,label='G',color=COLORS['G']);ax[7].bar(xx,[anc[n]['C_enrich']['mean'][0] for n in keys],.25,label='C',color=COLORS['C']);ax[7].bar(xx+.25,[anc[n]['C_enrich']['mean'][1] for n in keys],.25,label='Shift-window 95% (C)',color='.65');ax[7].axhline(1,color='.5',ls='--');ax[7].set_xticks(xx,keys,rotation=45,ha='right',fontsize=7);ax[7].legend(fontsize=7)
    title(8,'Held-out spectrum | fixed example');e=r['example'];ax[8].plot(e['grid'],e['measured'],color='k',lw=1.4,label='Measured')
    for m in ('G','C','G+pair','C+context'):ax[8].plot(e['grid'],e[m],color=COLORS[m],lw=1,label=m)
    ax[8].invert_xaxis();ax[8].legend(fontsize=7,ncol=2);ax[8].set_xlabel('Wavenumber (cm⁻¹)');ax[8].set_ylabel('Processed intensity')
    title(9,'Held-out residual vs additive model')
    for m in ('G','G+pair','C','C+context'):ax[9].plot(e['grid'],e['measured']-e[m],color=COLORS[m],lw=1,label=m)
    ax[9].invert_xaxis();ax[9].axhline(0,color='.5');ax[9].legend(fontsize=7);ax[9].set_xlabel('Wavenumber (cm⁻¹)')
    title(10,'Property baseline | CO2 R²');ks=['C','S','F','C+F','Fgroup'];ax[10].bar(range(len(ks)),[pm[m]['R2']['mean'][co] for m in ks],yerr=[pm[m]['R2']['seed_sd'][co] for m in ks],color=['#BE8844','#406D9B','#228577','#8D73AD','#637580'],capsize=2);ax[10].set_xticks(range(len(ks)),ks);ax[10].axhline(0,color='.5');ax[10].set_ylabel('R²')
    title(11,'Single measured band | property skill');heat(11,[pm['Band:'+n]['skill']['mean'][ti] for n in bn],bn,focus,'Skill',1)
    title(12,'Conditional utility | C + band minus C');heat(12,[r['conditional_band_gain'][n]['mean'][ti] for n in bn],bn,focus,'Δ skill')
    title(13,'CO2 band add / drop | paired 95% CI');D=r['conditional_band_gain'];dd=r['band_removal_gain'];yy=np.arange(len(bn));
    for q,shift,color,label in ((D,-.13,'#406D9B','C+band − C'),(dd,.13,'#BE8844','Full − drop')):
        vv=np.array([q[n]['mean'][co] for n in bn]);lo=np.array([q[n]['lo95'][co] for n in bn]);hi=np.array([q[n]['hi95'][co] for n in bn]);ax[13].errorbar(vv,yy+shift,xerr=np.maximum(0,[vv-lo,hi-vv]),fmt='o',ms=3,color=color,capsize=2,label=label)
    ax[13].set_yticks(yy,bn,fontsize=8);ax[13].invert_yaxis();ax[13].axvline(0,color='.5');ax[13].legend(fontsize=7);ax[13].set_xlabel('Δ skill')
    title(14,'Spectral predictability vs property utility');D=r['conditional_band_gain'];drop=r['band_removal_gain']
    for j,n in enumerate(bn):
        x=sp['G']['mean'][j+1];y=D[n]['mean'][co];ax[14].scatter(x,y,s=38+200*abs(drop[n]['mean'][co]),color='#228577' if drop[n]['mean'][co]>0 else '#BE8844');ax[14].annotate(n,(x,y),xytext=(3,4 if j%2==0 else -8),textcoords='offset points',fontsize=7)
    ax[14].axhline(0,color='.5',lw=.7);ax[14].axvline(0,color='.5',lw=.7);ax[14].set_xlabel('Group-additive spectral skill');ax[14].set_ylabel('CO2 incremental skill | C + band − C');ax[14].text(.02,.98,'Marker size: |full − drop skill|\nGreen: drop hurts; ochre: drop helps',transform=ax[14].transAxes,fontsize=7,va='top')
    title(15,'Audit / interpretation');ax[15].axis('off');ch=r['checks'];ref=r.get('reference_8a',{});cs=[f'{n}: {q.get("cosine",0)}/{len(r["fold_log"])}' for n,q in r['response_support'].items() if n in ('carbonyl','ester','amide','aliphatic_CH2')];ax[15].text(0,1,'\n'.join([f'Trusted groups: {r["coverage"]["common_groups"]}',f'Outer: {len(a.seeds)} × {a.folds}; inner: {a.audit_inner_folds}',f'PCA verified: {ch["verified_feature_fits"]}; capped: {ch["rank_capped_fits"]}',f'Historical partitions: {ref.get("status","not checked")}',f'Band PCA max rank: {a.band_rank}',f'Window shifts per fold: {a.window_controls}', 'All property labels excluded from spectral fits','Group bootstrap: fixed OOF; unadjusted CIs','Overlapping SMARTS / overlapping windows','Pair terms ≠ identified physical coupling','Context proxy ≠ local graph environment','C contrast valid folds: '+', '.join(cs),'Drop uses matched group-level PCA baseline','Measured bands needed at inference','Ratios: conditions unverified']),va='top',fontsize=8.5,linespacing=1.45)
    fig.suptitle(f'4_latent_8b | Functional-group additivity and spectral–property utility | {r["coverage"]["common_groups"]} trusted groups\nNested grouped OOF | statistical responses on processed spectra | exploratory'+(' | SYNTHETIC' if a.self_test else ''),fontsize=17,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def synthetic(a,h):
    b,p,d,X=h.synthetic(a);rng=np.random.default_rng(839);g=np.linspace(400,4500,411);N=len(X);G=np.asarray(X[:,:4]);pks=np.array([np.exp(-.5*((g-v)/s)**2) for v,s in [(1720,40),(1735,24),(1660,44),(1120,65)]]);raw=.1+G@pks+(.7*G[:,0]*G[:,1])[:,None]*np.exp(-.5*((g-1700)/35)**2)+X[:,4:]@rng.normal(0,.03,(4,len(g)))+rng.normal(0,.02,(N,len(g)));S=X@rng.normal(size=(8,18))+.3*rng.normal(size=(N,18));d.raw=raw
    def features(tr,te,a,mode):
        s=PCA(n_components=a.poly_dim,svd_solver='full').fit(S[tr]);f=PCA(n_components=a.ftir_dim,svd_solver='full').fit(raw[tr]);return {'ti':d.ids[tr],'vi':d.ids[te],'s':(s.transform(S[tr]),s.transform(S[te])),'v':(f.transform(raw[tr]),f.transform(raw[te]))}
    d.features=features;b.grid=lambda raw,tr:g;b.resample=lambda raw,ix,grid:raw[ix];base=X[:,4]+X[:,5]+G[:,0]*G[:,1];Y=np.column_stack([base*2+X[:,4+j%4]*.45+rng.normal(0,.25,N) for j in range(len(a.gases))]);Y[::19,-1]=np.nan;return b,p,d,X,Y

def main():
    here=Path(__file__).resolve().parent;extra=argparse.ArgumentParser(add_help=False);extra.add_argument('--audit-inner-folds',type=int,default=3);extra.add_argument('--band-rank',type=int,default=6);extra.add_argument('--window-controls',type=int,default=100);extra.add_argument('--min-heldout-positive',type=int,default=2);e,rest=extra.parse_known_args();sys.argv=[sys.argv[0],*rest];u=load(here/'4_latent_7a_task_specific_latent_sensitivity.py','up7a8b');a=u.parse();vars(a).update(vars(e));root=Path(a.root).resolve() if a.root else here
    if min(a.audit_inner_folds,a.band_rank,a.window_controls,a.min_heldout_positive)<2 or 'CO2' not in a.gases:raise ValueError('Invalid options; CO2 required')
    h=load(root/'4_latent_6a_dual_modal_semantic_probe.py','up6a8b');c=load(root/'4_latent_6c_cross_modal_spectral_grounding.py','up6c8b');v=load(root/'4_latent_7a_2_common_specific_property_decomposition.py','up728b');k=load(root/'4_latent_7a_3_information_accessibility_audit.py','up738b');old=load(root/'4_latent_8a_spectral_residual_property_prediction.py','up8a8b')
    ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    if not ap.exists() and not a.audit_json:ap=root/ap.name
    a.audit_json=str(ap)
    if a.self_test:a.seeds=[40,42];a.folds=3;a.poly_dim=a.ftir_dim=10;a.min_positive=3;a.audit_inner_folds=2;a.bootstrap=100;a.window_controls=20;a.threads=2;a.dpi=100
    with threadpool_limits(limits=a.threads):
        if a.self_test:b,p,d,X,Y=synthetic(a,h);source={'synthetic':True};lsrc={'synthetic':True}
        else:
            b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','up4b8b');p=load(root/'4_latent_5a_chemical_latent_probing.py','up5a8b');d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a)
        X=np.asarray(X,float);assert X.shape==(len(d.ids),len(p.NAMES)) and np.isfinite(X).all();common,cov=u.coverage(d,Y,a.gases)
        if cov['common_groups']<max(a.min_common_groups,3*a.folds):raise ValueError('Too few complete trusted groups')
        P=Data(a,u,h,c,v,k,old,b,p,d,X,Y,common);r=run(P)
    r.update(stage=STAGE,revision='v1.0',coverage=cov,config=vars(a),source={key:source[key] for key in ('source','checkpoint','checkpoint_sha256','audit_sha256','synthetic') if key in source},label_source=lsrc,bands=P.bands,anchors=c.ANCHORS,descriptor_names=list(p.NAMES),SMARTS_names=list(p.NAMES[:len(p.SMARTS)]),protocol={
      'cohort':'Same complete trusted union groups as 8a; group averaging. All transforms fitted within each train split. No missing label imputation.',
      'spectral':'Direct multi-output Ridge on processed spectra, intercept fitted; no target-property labels. Train-standardized descriptors. G is supported SMARTS only; C exact 8a mask; S frozen polymer. G+square adds squares; G+pair adds squares and group-pair products; C+context adds SMARTS x other eligible global RDKit descriptor products, not local graph environments. Products of standardized variables with raw co-occurrence and variation; block penalty dimension-adjusted; alpha and block scale selected by nested pooled integrated spectral SSE. C fixed PCA replicates historical alpha10. PCA oracle uses measured test FTIR. Direct models bypass 24D bottleneck.',
      'responses':'Signed G/C coefficient per train SD. Overlapping SMARTS and correlations imply nonunique associative coefficients. Shift-window control preserves index mask approximately; not a p-value. Test contrasts use train-only nuisance Ridge alpha10, independent test covariance, min group support and partial variance ratio >=.05. Signed cosine diagnostic, not a causal estimand. Top 50 square/pair/context terms by mean RMS effective coefficient reported with supported folds and band-energy fractions; ranking exploratory, not significance. No missing concepts zero-filled.',
      'property':'19 targets by default. C,S,F,C+F baselines. Fgroup uses group-level PCA; Band uses at most 6 train PCs per measured band; C+Band block-balanced; Drop removes window then refits matched Fgroup PCA. Same nested grid as 8a. Conditional gain C+Band minus C; removal gain Fgroup minus Drop. Neither is causal; windows overlap. Band models require measured test FTIR.',
      'metrics':'Spectral skill integrated SSE relative to fold train mean, window-specific denominator. Property skill fold train mean; R2 pooled test mean per seed. Ratios conditions unverified. Paired fixed-OOF bootstrap same groups across seeds, no retraining or multiplicity correction. Wavenumber plot interpolated pooled diagnostic. Example selected by S norm in first fold.',
      'limits':'Predictive gains from products may reflect nonlinear conditional means, preprocessing, collinearity or composition proxies, not physical non-additivity. No explicit local environment, family holdout, or external test; no absolute concentration or unique peak assignments. Exploratory reused cohort.'})
    ref=root/'4_latent_8a_outputs'/('4_latent_8a_spectral_residual_property_prediction.json');ref=ref if ref.is_file() else root/ref.name
    if ref.is_file() and not a.self_test:
        q=json.loads(ref.read_text(encoding='utf-8'));same=q.get('partition_hashes')==r['partition_hashes'];r['reference_8a']={'status':'matched' if same else 'partition mismatch; inspect protocol','common_items_match':q.get('coverage',{}).get('common_item_ids')==np.asarray(cov['common_item_ids']).tolist(),'source_hash_matches':{key:q.get('source',{}).get(key)==source.get(key) for key in ('audit_sha256','checkpoint_sha256')},'label_hash_match':q.get('label_source',{}).get('sha256')==lsrc.get('sha256')}
        if same and q.get('tasks')==r['tasks']:
            r['reference_8a']['fixed_ridge_max_abs_skill_diff']={m:float(np.max(abs(np.asarray(q['fixed_ridge'][m]['mean'])-r['fixed_ridge'][m]['mean']))) for m in ('C','S','F')};r['reference_8a']['fixed_C_PCA_spectral_skill_diff']=float(r['spectral_skill']['C fixed PCA']['mean'][0]-q['spectral_skill']['C']['mean']);r['reference_8a']['nested_baseline_CO2_skill_diff']={m:float(r['property_metrics'][m]['skill']['mean'][0]-q['metrics'][m]['skill']['mean'][0]) for m in ('C','S','F','C+F')}
    else:r['reference_8a']={'status':'not checked (self-test or missing)'}
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_8b_self_test_outputs' if a.self_test else '4_latent_8b_outputs');out.mkdir(parents=True,exist_ok=True);png=out/(STAGE+'.png');js=out/(STAGE+'.json');plot(r,a,png);js.write_text(json.dumps(v.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');print(f'[done] {png}\n{js} ({js.stat().st_size/1024:.1f} KiB)',flush=True)
if __name__=='__main__':main()
