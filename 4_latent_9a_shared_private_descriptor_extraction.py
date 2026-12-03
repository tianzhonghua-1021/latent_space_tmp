#!/usr/bin/env python
"""9a | Statistical shared/private latent descriptors (frozen encoders).
Run alongside 8d, 7a, 4b, 5a and their upstream scripts. One PNG + JSON.
Fixed ranks, nested grouped Ridge; all fitted transformations train-only.
JIVE and AJIVE-style are operational fixed-rank variants, not reference packages.
"""
from __future__ import annotations
import argparse, json, sys, hashlib, importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.linalg import svd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_9a_shared_private_descriptor_extraction'
EPS=1e-10
METHODS=('rCCA','JIVE','AJIVE-style')
ALPHAS=(.1,1.,10.,100.)
COL=['#406D9B','#228577','#BE8844','#8D73AD','#A9A9A9']
PARTS=('H','PS','PF','ALL')

def load(p,n):
    if not p.is_file():raise FileNotFoundError(p)
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m

def compact(v):
    if isinstance(v,dict):return {str(k):compact(x) for k,x in v.items()}
    if isinstance(v,np.ndarray) and v.ndim==0:return compact(v.item())
    if isinstance(v,(tuple,list,np.ndarray)):return [compact(x) for x in v]
    if isinstance(v,np.generic):return compact(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v

def safe_mean(x,axis=0):
    x=np.asarray(x,float);m=np.isfinite(x);n=m.sum(axis=axis);return np.divide(np.where(m,x,0).sum(axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)

def top(x,k):
    u,s,v=svd(x,full_matrices=False);return u[:,:k],s[:k],v[:k]

def standard(x,z,block=True):
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd>EPS,sd,1.);factor=np.sqrt(x.shape[1]) if block else 1.;return (x-mu)/sd/factor,(z-mu)/sd/factor

def pca_fit(x,z,k,whiten=False):
    # No extrapolated spectral data. Impute only training-supported coordinates.
    mask=np.isfinite(x).sum(0)>=2
    if not mask.any():raise ValueError('No supported features')
    x=x[:,mask];z=z[:,mask];mu=np.nanmedian(np.where(np.isfinite(x),x,np.nan),0);x=np.where(np.isfinite(x),x,mu);z=np.where(np.isfinite(z),z,mu)
    keep=x.std(0)>EPS
    if not keep.any():raise ValueError('Constant input block')
    x=x[:,keep];z=z[:,keep];p=PCA(n_components=min(k,len(x)-1,x.shape[1]),svd_solver='full').fit(x);a,b=p.transform(x),p.transform(z)
    # Keep PCA variance geometry for decomposition; equal total train energy by block.
    scale=np.sqrt(np.mean(np.sum(a*a,1)));scale=max(scale,EPS)
    if whiten:scale=np.where(a.std(0)>EPS,a.std(0),1.)*np.sqrt(a.shape[1])
    return a/scale,b/scale,{'finite_mask':mask,'variable_mask':keep,'imputer':mu,'mean':p.mean_,'components':p.components_,'scale':scale}

def ridge_map(x,y,alpha):
    m=Ridge(alpha=alpha).fit(x,y);return m

def cka(x,y):
    x=x-x.mean(0);y=y-y.mean(0);d=np.linalg.norm(x.T@x)*np.linalg.norm(y.T@y);return float(np.linalg.norm(x.T@y)**2/d) if d>EPS else np.nan

def total_skill(y,p,base):
    d=np.sum((y-base)**2);return 1-np.sum((y-p)**2)/d if d>EPS else np.nan

def shared_target(s,f,r,p,method):
    n=len(s);info={}
    if method=='rCCA':
        def inv(x):
            a,b=np.linalg.eigh(x.T@x/n+.01*np.eye(x.shape[1]));return (b*(1/np.sqrt(a)))@b.T
        ws,wf=inv(s),inv(f);u,d,v=svd(ws@(s.T@f/n)@wf,full_matrices=False);a=s@ws@u[:,:r];b=f@wf@v[:r].T;a,b=standard(a,a,False)[0],standard(b,b,False)[0];h=(a+b)/2;info['regularized_canonical_singular_values']=d[:r]
    elif method=='JIVE':
        # Alternating joint low-rank fit with individual scores orthogonal to joint scores.
        # Blocks are samples x features; fixed rank, equal energy. Objective tracked.
        ps=np.zeros_like(s);pf=np.zeros_like(f);history=[]
        for _ in range(80):
            h=top(np.column_stack((s-ps,f-pf)),r)[0]
            js=h@(h.T@s);jf=h@(h.T@f)
            us,ds,vs=top(s-js,p);uf,df,vf=top(f-jf,p);ps=(us*ds)@vs;pf=(uf*df)@vf
            obj=np.sum((s-js-ps)**2)+np.sum((f-jf-pf)**2);history.append(obj)
            if len(history)>1 and abs(history[-2]-obj)<1e-7*max(history[-2],EPS):break
        info.update(iterations=len(history),objective=history,converged=len(history)<80)
    else:
        # AJIVE-style: leading score spaces and principal-angle joint extraction.
        # Fixed rank rather than AJIVE's random-direction/Wedin rank selection.
        us=top(s,min(r+p,s.shape[1],n-1))[0];uf=top(f,min(r+p,f.shape[1],n-1))[0];ang=svd(us.T@uf,compute_uv=False);h=top(np.column_stack((us,uf)),r)[0];info['principal_angle_cosines']=ang
    h=standard(h,h,False)[0]
    # Orient training target deterministically only for saved full-data view.
    return h,info

def decompose(s,f,se,fe,r,p,method):
    h,info=shared_target(s,f,r,p,method)
    # Explicit modality-local OOS map; consensus is only defined for paired samples.
    # Private scores use ONLY their own view and local shared score estimate.
    maps=[];ht=[];he=[];pt=[];pe=[];rec=[]
    for x,z in ((s,se),(f,fe)):
        m=ridge_map(x,h,.01);a=m.predict(x);b=m.predict(z);q=ridge_map(a,x,.01);ra=x-q.predict(a);rb=z-q.predict(b)
        pc=PCA(n_components=p,svd_solver='full').fit(ra);pa,pb=pc.transform(ra),pc.transform(rb)
        ht.append(a);he.append(b);pt.append(pa);pe.append(pb)
        rec.append((q.predict(b),q.predict(b)+pc.inverse_transform(pb)))
        maps.append({'shared_encoder_coef':m.coef_,'shared_encoder_intercept':m.intercept_,'shared_decoder_coef':q.coef_,'shared_decoder_intercept':q.intercept_,'private_mean':pc.mean_,'private_components':pc.components_})
    htr=(ht[0]+ht[1])/2;hte=(he[0]+he[1])/2
    train={'H':htr,'PS':pt[0],'PF':pt[1]};test={'H':hte,'PS':pe[0],'PF':pe[1]};train['ALL']=np.column_stack(list(train.values()));test['ALL']=np.column_stack(list(test.values()))
    return train,test,ht,he,rec,info,maps

def build(S,F,C,t,e,a,diagnostic=False):
    s,se,sp=pca_fit(S[t],S[e],a.poly_dim);f,fe,fp=pca_fit(F[t],F[e],a.ftir_dim)
    r,p=a.shared_rank,a.private_rank;k=r+2*p
    if min(s.shape[1],f.shape[1])<r+p or len(t)<=k:raise ValueError('Requested ranks exceed training support; lower --shared-rank/--private-rank')
    def pair(x,z):return standard(x,z)
    def combine(*blocks):return tuple(np.column_stack([b[i] for b in blocks])/np.sqrt(len(blocks)) for i in (0,1))
    c=C[t].copy();ce=C[e].copy();valid=np.isfinite(c).all(0)&(np.nanstd(c,0)>EPS)
    if not valid.any():raise ValueError('No supported C descriptors')
    ce=np.where(np.isfinite(ce[:,valid]),ce[:,valid],c[:,valid].mean(0));cc=pair(c[:,valid],ce)
    sx=pair(s,se);fx=pair(f,fe);joint=np.column_stack((s,f));joint_e=np.column_stack((se,fe));pp=PCA(n_components=k,svd_solver='full').fit(joint);pax=pair(pp.transform(joint),pp.transform(joint_e))
    features={'C':cc,'S':sx,'F':fx,'S+F':combine(sx,fx),'PCAconcat':pax,'C+PCAconcat':combine(cc,pax)};diag={};export={}
    for m in METHODS:
        tr,te,ht,he,rec,info,maps=decompose(s,f,se,fe,r,p,m)
        for key in PARTS:
            if key=='ALL':features[m+':ALL']=combine(*[features[m+':'+q] for q in PARTS[:-1]])
            else:features[m+':'+key]=pair(tr[key],te[key])
        features['C+'+m]=combine(cc,features[m+':ALL']);features[m+':HS']=pair(ht[0],he[0]);features[m+':HF']=pair(ht[1],he[1])
        if diagnostic:
            # Test-space reconstruction of the already reduced frozen representations.
            # Private cross-predictability measured OUT OF SAMPLE, not training orthogonality.
            a1,b1=features[m+':PS'];a2,b2=features[m+':PF'];cross=[]
            for x,z,y,v in ((a1,b1,f,fe),(a2,b2,s,se)):
                cross.append((v-ridge_map(x,y,1.).predict(z))**2)
            diag[m]={'shared_error':np.column_stack([np.sum((x-z[0])**2,1) for x,z in zip((se,fe),rec)]),'full_error':np.column_stack([np.sum((x-z[1])**2,1) for x,z in zip((se,fe),rec)]),'cross_error':np.column_stack([x.sum(1) for x in cross]),'shared_CKA':cka(he[0],he[1]),'private_CKA':cka(te['PS'],te['PF']),'private_to_shared_CKA':[cka(te['PS'],te['H']),cka(te['PF'],te['H'])],'shared_permuted_CKA':np.array([cka(he[0],he[1][np.random.default_rng(1741+j).permutation(len(he[1]))]) for j in range(20)]),'fit':info}
            export[m]={'maps':maps,'scores':tr,'local_shared_scores':ht,'fit':info}
    base=np.column_stack([np.sum((z-x.mean(0))**2,1) for x,z in ((s,se),(f,fe))]);pcr=pp.inverse_transform(pp.transform(joint_e));pcerr=np.column_stack([np.sum((se-pcr[:,:s.shape[1]])**2,1),np.sum((fe-pcr[:,s.shape[1]:])**2,1)])
    if diagnostic:return features,diag,base,pcerr,{'S_preprocess':sp,'F_preprocess':fp,'methods':export,'PCAconcat':{'mean':pp.mean_,'components':pp.components_}}
    return features

def gain(e1,e0,base,draws):
    d=e0-e1;b=base.sum(1);v=d.sum(1)/np.maximum(b,EPS);den=base@draws.T;boot=safe_mean(np.divide(d@draws.T,den,out=np.full_like(den,np.nan),where=den>EPS),0);return {'mean':v.mean(),'lo95':np.nanquantile(boot,.025),'hi95':np.nanquantile(boot,.975),'per_seed':v}

def run(S,F,C,y,groups,outer,names,a):
    n=len(y);ns=len(outer);preds={};chem={};bases=np.full((ns,n),np.nan);cb=np.full((ns,n,C.shape[1]),np.nan);diag={m:[] for m in METHODS};recbase=np.full((ns,n,2),np.nan);pcaerr=recbase.copy();errors={m:{k:recbase.copy() for k in ('shared_error','full_error','cross_error')} for m in METHODS};stability={m:{q:[] for q in PARTS} for m in METHODS};selected={};foldlog=[]
    for si,(seed,folds) in enumerate(outer.items()):
        for fi,(t,e) in enumerate(folds):
            assert not set(t)&set(e);ff,dd,base,pc,_=build(S,F,C,t,e,a,True);recbase[si,e]=base;pcaerr[si,e]=pc;bases[si,e]=(y[e]-y[t].mean())**2
            models=[m for m in ff if not m.endswith((':HS',':HF'))];probe=[m for m in ff if m not in ('C','C+PCAconcat') and not m.startswith('C+')]
            inner=[]
            for ii,jj in KFold(a.audit_inner_folds,shuffle=True,random_state=seed+137*(fi+1)).split(t):inner.append((t[ii],t[jj],build(S,F,C,t[ii],t[jj],a)))
            for m in models:
                if m not in preds:preds[m]=np.full((ns,n),np.nan);selected[m]=Counter()
                losses=[sum(np.sum((ridge_map(f[m][0],y[tt],al).predict(f[m][1])-y[ee])**2) for tt,ee,f in inner) for al in ALPHAS];al=ALPHAS[int(np.argmin(losses))];selected[m][str(al)]+=1;preds[m][si,e]=ridge_map(ff[m][0],y[t],al).predict(ff[m][1])
            # Same fixed linear probe capacity, each concept scored on identical finite held-out support.
            good=np.isfinite(C[t]).all(0)&(np.nanstd(C[t],0)>EPS);ix=np.flatnonzero(good);cb[si,e[:,None],ix]=(C[e[:,None],ix]-C[t][:,ix].mean(0))**2
            for m in probe:
                if m not in chem:chem[m]=np.full_like(cb,np.nan)
                if len(ix):chem[m][si,e[:,None],ix]=(ridge_map(ff[m][0],C[t][:,ix],1.).predict(ff[m][1])-C[e[:,None],ix])**2
            for m in METHODS:
                for k in errors[m]:errors[m][k][si,e]=dd[m][k]
                diag[m].append({k:v for k,v in dd[m].items() if k not in errors[m]})
            # Unlabelled delete-20% training perturbations: independently refit entire pipeline,
            # compare held-out score geometry (CKA invariant to sign/rotation, not axis identity).
            rng=np.random.default_rng(seed+1009*(fi+1));size=max(a.shared_rank+2*a.private_rank+2,int(.8*len(t)))
            for _ in range(a.stability_repeats9):
                tt=np.sort(rng.choice(t,min(size,len(t)),replace=False));alt=build(S,F,C,tt,e,a)
                for m in METHODS:
                    for q in PARTS:stability[m][q].append(cka(ff[m+':'+q][1],alt[m+':'+q][1]))
            foldlog.append({'seed':seed,'fold':fi+1,'train':len(t),'test':len(e)});print(f'{seed} fold {fi+1}/{a.folds} | descriptors & grouped prediction',flush=True)
    assert np.isfinite(bases).all() and all(np.isfinite(v).all() for v in preds.values());den=np.sum((y-y.mean())**2);errs={m:(v-y)**2 for m,v in preds.items()};draws=np.random.default_rng(809).multinomial(n,np.full(n,1/n),size=a.bootstrap).astype(float)
    prop={m:{'R2':(1-v.sum(1)/max(den,EPS)).mean(),'MAE':np.abs(preds[m]-y).mean(),'skill':(1-v.sum(1)/np.maximum(bases.sum(1),EPS)).mean(),'per_seed_R2':1-v.sum(1)/max(den,EPS),'selected_alpha':dict(selected[m]),'OOF_prediction':preds[m]} for m,v in errs.items()}
    contrasts={}
    for m in METHODS:
        for x,z in [(m+':ALL','PCAconcat'),(m+':ALL','S+F'),(m+':ALL',m+':H'),('C+'+m,'C'),('C+'+m,'C+PCAconcat')]:contrasts[x+' minus '+z]=gain(errs[x],errs[z],bases,draws)
    chemres={};mask=np.isfinite(cb)&np.logical_and.reduce([np.isfinite(q) for q in chem.values()]);base=np.where(mask,cb,0).sum(1)
    for m,v in chem.items():
        num=np.where(mask,v,0).sum(1);score=1-np.divide(num,base,out=np.full_like(base,np.nan),where=base>EPS);chemres[m]={'concept_skill':safe_mean(score,0),'macro_skill':safe_mean(score,axis=None),'per_seed_concept_skill':score,'support_per_seed':mask.sum(1)}
    reconstruction={};quality={}
    for m in METHODS:
        reconstruction[m]={k:safe_mean(1-v.sum(1)/np.maximum((recbase[:,:,::-1] if k=='cross_error' else recbase).sum(1),EPS),0) for k,v in errors[m].items()};quality[m]={k:safe_mean([v[k] for v in diag[m]],0) for k in ('shared_CKA','private_CKA','private_to_shared_CKA')};quality[m]['shared_permuted_CKA']=safe_mean(np.concatenate([v['shared_permuted_CKA'] for v in diag[m]]),axis=None);quality[m]['shared_CKA_excess']=quality[m]['shared_CKA']-quality[m]['shared_permuted_CKA'];quality[m]['stability_CKA']={q:safe_mean(v) for q,v in stability[m].items()};quality[m]['stability_values']=stability[m];quality[m]['fit_diagnostics']=[v['fit'] for v in diag[m]]
    reconstruction['PCAconcat']={'full_error':safe_mean(1-pcaerr.sum(1)/np.maximum(recbase.sum(1),EPS),0)}
    return {'property':prop,'paired_skill_gain':contrasts,'chemical_probes':chemres,'concept_names':names,'reconstruction_skill':reconstruction,'geometry':quality,'folds':foldlog,'checks':{'all_group_isolated':True,'all_property_predictions_finite':True,'train_only_preprocessing':True,'fixed_ranks':True}}

def plot(r,a,path):
    fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();mth=METHODS;parts=PARTS
    def title(i,s):ax[i].set_title(f'{chr(97+i)}  {s}',loc='left',fontsize=11,fontweight='bold')
    def heat(i,x,rows,cols,s,vmin=-.2,vmax=1.):
        title(i,s);im=ax[i].imshow(np.asarray(x,float),aspect='auto',cmap='RdBu_r',vmin=vmin,vmax=vmax);ax[i].set_yticks(range(len(rows)),rows,fontsize=8);ax[i].set_xticks(range(len(cols)),cols,rotation=65,ha='right',fontsize=7);fig.colorbar(im,ax=ax[i],fraction=.046)
    title(0,'Descriptor dimensionality');keys=['S','F','S+F','PCAconcat',*parts];v=[a.poly_dim,a.ftir_dim,a.poly_dim+a.ftir_dim,a.shared_rank+2*a.private_rank,a.shared_rank,a.private_rank,a.private_rank,a.shared_rank+2*a.private_rank];ax[0].bar(keys,v,color=[COL[0],COL[1],COL[4],COL[4],COL[2],COL[0],COL[1],COL[3]]);ax[0].tick_params(axis='x',rotation=40);ax[0].set_ylabel('Nominal dimensions')
    q=r['reconstruction_skill'];heat(1,[np.r_[q[m]['shared_error'],q[m]['full_error']] for m in mth]+[np.r_[[np.nan,np.nan],q['PCAconcat']['full_error']]],list(mth)+['PCAconcat'],['HS→S','HF→F','HS+PS→S','HF+PF→F'],'Held-out local reconstruction skill')
    g=r['geometry'];heat(2,[[g[m]['shared_CKA'],g[m]['shared_permuted_CKA'],g[m]['private_CKA'],*g[m]['private_to_shared_CKA']] for m in mth],mth,['HS/HF','HS/HF perm','PS/PF','PS/H','PF/H'],'Held-out score CKA',0,1)
    heat(3,[q[m]['cross_error'] for m in mth],mth,['PS→F','PF→S'],'Private cross-predictability (skill)')
    heat(4,[[g[m]['stability_CKA'][p] for p in parts] for m in mth],mth,parts,'Refit stability | test CKA',0,1)
    cr=r['chemical_probes'];keys=['S','F','PCAconcat']+[m+':'+p for m in mth for p in parts];title(5,'Macro chemical decoding skill');ax[5].barh(range(len(keys)),[cr[k]['macro_skill'] for k in keys],color=COL[0]);ax[5].set_yticks(range(len(keys)),keys,fontsize=7);ax[5].invert_yaxis();ax[5].axvline(0,color='.6',lw=.7)
    # All concepts in JSON; show fixed first 16 for readability, never selected by performance.
    nn=r['concept_names'][:16];heat(6,[cr[k]['concept_skill'][:len(nn)] for k in keys],keys,nn,'Chemical decoding | first 16 concepts',-.5,1)
    title(7,'Shared local score chemical decoding');kk=[m+':'+p for m in mth for p in ('HS','HF','H')];ax[7].barh(range(len(kk)),[cr[k]['macro_skill'] for k in kk],color=[COL[j%3] for j in range(len(kk))]);ax[7].set_yticks(range(len(kk)),kk,fontsize=8);ax[7].invert_yaxis();ax[7].axvline(0,color='.6',lw=.6)
    prop=r['property'];keys=['C','S','F','S+F','PCAconcat']+[m+':'+p for m in mth for p in parts]+['C+PCAconcat']+['C+'+m for m in mth];title(8,'CO2 | grouped OOF R²');ax[8].barh(range(len(keys)),[prop[k]['R2'] for k in keys],color=[COL[4]]*5+[COL[j//4] for j in range(12)]+[COL[4],*COL[:3]]);ax[8].set_yticks(range(len(keys)),keys,fontsize=7);ax[8].invert_yaxis();ax[8].axvline(0,color='.5',lw=.6)
    title(9,'Paired skill gain | group bootstrap');d=r['paired_skill_gain'];ks=list(d);yy=np.arange(len(ks));
    for i,k in enumerate(ks):v=d[k];ax[9].plot([v['lo95'],v['hi95']],[i,i],color=COL[i//5]);ax[9].plot(v['mean'],i,'o',color=COL[i//5],ms=4)
    ax[9].set_yticks(yy,ks,fontsize=6.5);ax[9].invert_yaxis();ax[9].axvline(0,color='.5',lw=.7)
    title(10,'AJIVE-style principal angles');angles=np.array([v['principal_angle_cosines'] for v in g['AJIVE-style']['fit_diagnostics']]);ax[10].plot(np.arange(1,angles.shape[1]+1),angles.mean(0),'o-',color=COL[2]);ax[10].fill_between(np.arange(1,angles.shape[1]+1),np.min(angles,0),np.max(angles,0),alpha=.15,color=COL[2]);ax[10].axvline(a.shared_rank+.5,color='.5',ls='--');ax[10].set_ylabel('Cosine (mean and fold range)');ax[10].set_xlabel('Principal direction');ax[10].set_ylim(0,1.05)
    title(11,'Checks and interpretation');ax[11].axis('off');ax[11].text(0,1,'\n'.join([f"Groups: {r['coverage']['common_groups']} | Items: {r['coverage']['common_items']}",f"8d partition: {r['reference_8d']}",f"Outer {len(a.seeds)} × {a.folds}; inner {a.audit_inner_folds}",f"Ranks H/PS/PF = {a.shared_rank}/{a.private_rank}/{a.private_rank}",f"FTIR aggregation: {a.spectral_view}; no extrapolation",'All decomposition / projection fit train-only','Private = local residual score, not proven unique chemistry','H = paired consensus; HS/HF = modality-local','JIVE fixed-rank; AJIVE-style not official rank selection','Probe alpha=1; OOF matched support','Full-cohort scores in JSON: descriptive, not OOF','No sample-state or causal attribution']),va='top',fontsize=8.5,linespacing=1.55)
    fig.suptitle('4_latent_9a | Shared/private statistical latent descriptors'+(' | SYNTHETIC' if a.self_test else ''),fontsize=16,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def synthetic():
    rng=np.random.default_rng(324);n=48;h=rng.normal(size=(n,4));ps=rng.normal(size=(n,4));pf=rng.normal(size=(n,4));s=np.column_stack((h,ps))@rng.normal(size=(8,16))+.08*rng.normal(size=(n,16));f=np.column_stack((h,pf))@rng.normal(size=(8,20))+.08*rng.normal(size=(n,20));c=np.column_stack((h,ps,pf));y=h[:,0]+ps[:,0]+pf[:,0]+.2*rng.normal(size=n);return s,f,c,y,np.arange(n),[f'Known_{k}' for k in range(c.shape[1])]

def main():
    here=Path(__file__).resolve().parent;extra=argparse.ArgumentParser(add_help=False);extra.add_argument('--shared-rank',type=int,default=4);extra.add_argument('--private-rank',type=int,default=4);extra.add_argument('--audit-inner-folds',type=int,default=3);extra.add_argument('--stability-repeats9',type=int,default=2);extra.add_argument('--spectral-view',choices=['raw','normalized'],default='raw');extra.add_argument('--grid-step',type=float,default=5.);e,rest=extra.parse_known_args()
    if '--self-test' in rest:
        p=argparse.ArgumentParser(parents=[extra]);p.add_argument('--self-test',action='store_true');p.add_argument('--output-dir');p.add_argument('--root');p.add_argument('--target',default='CO2');p.add_argument('--device',default='cpu');p.add_argument('--seeds',nargs='+',type=int,default=[40,42]);p.add_argument('--folds',type=int,default=3);p.add_argument('--bootstrap',type=int,default=100);p.add_argument('--threads',type=int,default=2);p.add_argument('--dpi',type=int,default=100);p.add_argument('--ftir-dim',type=int,default=12);p.add_argument('--poly-dim',type=int,default=12);a=p.parse_args();a.audit_inner_folds=2
    else:
        sys.argv=[sys.argv[0],*rest];u=load(here/'4_latent_7a_task_specific_latent_sensitivity.py','up7a9a');a=u.parse();vars(a).update(vars(e))
    if min(a.shared_rank,a.private_rank,a.stability_repeats9)<1 or a.audit_inner_folds<2 or a.target!='CO2' or not 1<=a.grid_step<=10:raise ValueError('Invalid rank, CV or grid parameters')
    root=Path(a.root).resolve() if a.root else here;out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_9a_self_test_outputs' if a.self_test else '4_latent_9a_outputs');out.mkdir(parents=True,exist_ok=True);source={};hashes={};ref='not checked';refchecks={};grid=None
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            S,F,C,y,groups,names=synthetic();ids=groups.copy();cov={'common_groups':len(groups),'common_items':len(ids),'common_item_ids':ids.tolist()};outer={s:list(KFold(a.folds,shuffle=True,random_state=s).split(groups)) for s in a.seeds};source={'synthetic':True}
        else:
            d8=load(root/'4_latent_8d_spectral_provenance_heterogeneity_audit.py','up8d9a');b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','up4b9a');p=load(root/'4_latent_5a_chemical_latent_probing.py','up5a9a');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';ap=ap if ap.exists() or a.audit_json else root/ap.name;a.audit_json=str(ap);a.skip_historical=True
            d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a);common,cov=u.coverage(d,Y,a.gases);source['label_source']=lsrc
            ids=d.ids[common];ig=d.groups[common];groups=np.unique(ig);rows=np.flatnonzero(np.isin(d.items,ids));rg=d.rg[rows];items=d.items[rows];raw=[d.raw[i] for i in rows];names=list(p.NAMES)
            def agg(x):return np.stack([np.asarray(x)[ig==k].mean(0) for k in groups])
            C=agg(X[common]);S=agg(d.emb[common]);y=agg(d.y[common]);grid=np.linspace(600,3600,int(round(3000/a.grid_step))+1);grid=np.unique(np.r_[grid,[v for q in d8.BANDS.values() for v in q]]);M,N,_=d8.raw_grid(raw,grid);F=d8.group_items(M if a.spectral_view=='raw' else N,items,rg,groups)
            outer={};idx={k:i for i,k in enumerate(groups)}
            for seed in a.seeds:
                H=hashlib.sha256();outer[seed]=[]
                for tr,te in b.splits(d.rg[rows],seed,a.folds):
                    H.update(np.asarray(rows[te],dtype='<i8').tobytes());gt=np.unique(rg[tr]);ge=np.unique(rg[te]);assert not set(gt)&set(ge);outer[seed].append((np.array([idx[k] for k in gt]),np.array([idx[k] for k in ge])))
                hashes[str(seed)]=H.hexdigest()
            rp=root/'4_latent_8d_outputs/4_latent_8d_spectral_provenance_heterogeneity_audit.json';rp=rp if rp.is_file() else root/rp.name
            if rp.is_file():
                prev=json.loads(rp.read_text(encoding='utf-8'));ref='matched' if prev.get('partition_hashes')==hashes and prev.get('coverage',{}).get('common_item_ids')==ids.tolist() else 'MISMATCH';refchecks={k:prev.get('source',{}).get(k)==source.get(k) for k in ('audit_sha256','checkpoint_sha256')};refchecks['label_hash']=prev.get('source',{}).get('label_source',{}).get('sha256')==lsrc.get('sha256')
            if len(groups)<max(a.min_common_groups,3*a.folds):raise ValueError('Insufficient trusted common groups')
        y=np.asarray(y,float).reshape(-1);C=np.asarray(C,float);assert len(names)==C.shape[1] and len(y)==len(S)==len(F)==len(C)==len(groups) and np.isfinite(y).all()
        r=run(S,F,C,y,groups,outer,names,a)
        # Full-cohort deployment/descriptive fit. Never used in CV or probe reporting.
        ix=np.arange(len(groups));_,_,_,_,full=build(S,F,C,ix,ix,a,True);full.update(group_ids=groups,scope='Full-cohort descriptive fit only; never used in OOF metrics; all coordinates unstandardized descriptor scores, not comparable across independently fitted bases.',spectral_grid=grid)
        r.update(stage=STAGE,revision='v1.0',config=vars(a),source=source,coverage=cov,partition_hashes=hashes,reference_8d=ref,reference_source_checks=refchecks,full_data_descriptors=full,group_ids=groups,CO2_log10_reference=y,protocol={'preprocess':'Equal item weight per structure group. 8d grid no extrapolation; training median imputation, PCA 32/24, block energy normalized for extraction. Model score columns standardized and blocks balanced train-only. Raw FTIR includes intensity/offset information. S/F baselines are reduced frozen representations.','decomposition':'rCCA covariance ridge .01; JIVE alternating fixed joint and individual ranks with orthogonal training sample scores; AJIVE-style concatenated leading sample spaces, fixed joint rank. All methods use same modality-local Ridge .01 shared encoders/decoders and residual PCA for private scores; this is an inductive adaptation, not exact reference implementations. H averages two local shared predictions. PS/PF computed from their modality alone. No assertion of statistical independence or exact uniqueness.','reconstruction':'Held-out local H and local H+private reconstruct reduced S/F; PCAconcat reconstructs using both modalities, so comparator has greater access. Skill relative to training mean. Private cross-predictability uses Ridge1 and opposite reduced block; low score does not prove independence.','geometry':'Linear CKA on held-out scores; 20 fixed held-out pairing permutations per fold provide a descriptive finite-sample reference, not a training null or p-value.','stability':'Delete-20% training groups, refit complete pipeline, CKA of held-out descriptor geometry. No claim of fixed axis identity.','chemistry':'Unsupervised extraction (no RDKit or CO2 supervision); fixed Ridge1 probe, continuous/count/binary concepts as regression, common OOF support, fold train mean skill, nonconstant finite train concepts only. Macro equal concepts. Not independent chemistry validation.','property':'Same structure groups all models, nested Ridge .1/1/10/100; paired fixed OOF group bootstrap 2000 default, exploratory unadjusted intervals. No hyperparameter tuning on test. Rank fixed to ensure dimension-matched comparison (12 default). Full S+F uses both entire reduced blocks, not original raw embedding.','limits':'Private scores are operational, model-relative; CKA not proof of chemical identity. No metadata or sample-level labels, independent external validation, pretraining attribution, or nonlinear decomposition. Full-cohort descriptors exported for inspection, not unbiased performance or future independent evaluation.'})
    js=out/(STAGE+'.json');png=out/(STAGE+'.png');tmp=js.with_suffix('.json.tmp');tmp.write_text(json.dumps(compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');tmp.replace(js);print(f'[saved results] {js}',flush=True);plot(r,a,png);print(f'[done] {png}',flush=True)
if __name__=='__main__':main()
