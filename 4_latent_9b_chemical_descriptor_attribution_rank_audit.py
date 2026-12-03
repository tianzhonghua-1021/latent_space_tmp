#!/usr/bin/env python
"""9b | Chemical attribution and rank sensitivity of shared/private descriptors.
Run beside 9a and its upstream scripts. One PNG + JSON. Statistical attribution,
not uniquely identified chemical factors or causal vibrational assignments.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, sys, warnings, importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_9b_chemical_descriptor_attribution_rank_audit'
EPS=1e-10
METHODS=('rCCA','JIVE','AJIVE-style')
PARTS=('H','PS','PF')
DEFAULT_RANKS=('2:2','4:2','2:4','4:4','6:3','4:6','6:6')
ALPHAS=(.1,1.,10.,100.)
COL=['#406D9B','#228577','#BE8844','#8D73AD','#A9A9A9']
FG_FOCUS=('carbonyl','ester','amide','aliphatic_CH2','aromatic_atom_frac','ring_atom_frac','branch_atom_frac','hbd_per_heavy','frac_O','frac_N','conjugated_bond_frac','backbone_rotatable_frac')

def load(path,name):
    if not path.is_file():raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def mean(x,axis=None):
    x=np.asarray(x,float);q=np.isfinite(x);n=q.sum(axis=axis);return np.divide(np.where(q,x,0).sum(axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)

def med(x,axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanmedian(x,axis=axis)

def correlation(x,y):
    x=np.asarray(x,float)-np.mean(x,axis=0);y=np.asarray(y,float)-np.mean(y,axis=0);den=np.linalg.norm(x,axis=0)[:,None]*np.linalg.norm(y,axis=0)[None,:];return np.divide(x.T@y,den,out=np.zeros((x.shape[1],y.shape[1])),where=den>EPS)

def eligible(C,t,minn):
    # Require enough observations on both sides. Zero-rich concepts must have
    # >=minn nonzero AND zero support; dense continuous concepts require variation
    # and >=minn observations away from their modal value. No test labels used.
    x=C[t];out=np.zeros(x.shape[1],bool)
    for j,v in enumerate(x.T):
        if not np.isfinite(v).all() or len(v)<2*minn or np.std(v)<=EPS:continue
        zero=np.abs(v)<=EPS;nz=int((~zero).sum());z=int(zero.sum())
        if z:out[j]=nz>=minn and (z>=minn or len(v)-np.unique(np.round(v,10),return_counts=True)[1].max()>=minn)
        else:out[j]=len(v)-np.unique(np.round(v,10),return_counts=True)[1].max()>=minn
    return out

def ridge(x,y,a):return Ridge(alpha=a).fit(x,y)

def pairs(x,z):
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd>EPS,sd,1.);return (x-mu)/sd,(z-mu)/sd

def combo(*blocks):return tuple(np.column_stack([b[i] for b in blocks])/np.sqrt(len(blocks)) for i in (0,1))

def add_features(ff):
    # block-scale as in 9a; conditional chemistry adds private scores to H.
    for m in METHODS:
        for q in ('PS','PF'):ff[m+':H+'+q]=combo(ff[m+':H'],ff[m+':'+q])
    return ff

def build(up,S,F,C,t,e,a,r,p):
    cfg=copy.copy(a);cfg.shared_rank=r;cfg.private_rank=p
    return add_features(up.build(S,F,C,t,e,cfg))

def rankname(r,p):return f'{r}:{p}'

def skill(err,base):
    mask=np.isfinite(err)&np.isfinite(base);num=np.where(mask,err,0).sum(1);den=np.where(mask,base,0).sum(1);return 1-np.divide(num,den,out=np.full_like(den,np.nan),where=den>EPS)

def paired(err,ref,base,draws):
    m=np.isfinite(err)&np.isfinite(ref)&np.isfinite(base);d=np.where(m,ref-err,0);b=np.where(m,base,0);den=b.sum(1);point=np.divide(d.sum(1),den,out=np.full(len(den),np.nan),where=den>EPS);den=b@draws.T;boot=mean(np.divide(d@draws.T,den,out=np.full_like(den,np.nan),where=den>EPS),0);valid=boot[np.isfinite(boot)];return {'mean':mean(point),'lo95':np.quantile(valid,.025) if len(valid) else np.nan,'hi95':np.quantile(valid,.975) if len(valid) else np.nan,'per_seed':point,'support_per_seed':m.sum(1)}

def probe_alphas(inner,key,C,minn):
    # Inner-fold concept-specific Ridge tuning; SSE / common train-mean SSE is
    # identical ordering for each concept; no outer test chemistry enters tuning.
    q=C.shape[1];loss=np.zeros((len(ALPHAS),q));support=np.zeros(q,int)
    for t,e,ff in inner:
        ix=np.flatnonzero(eligible(C,t,minn));target=C[e][:,ix];ok=np.isfinite(target);support[ix]+=ok.sum(0)
        if not len(ix):continue
        for i,alpha in enumerate(ALPHAS):
            pred=ridge(ff[key][0],C[t][:,ix],alpha).predict(ff[key][1]).reshape(len(e),len(ix));loss[i,ix]+=np.where(ok,(pred-target)**2,0).sum(0)
    return np.asarray(ALPHAS)[np.where(support>0,np.argmin(loss,axis=0),2)]

def probe_predict(ff,key,C,t,e,ix,alph):
    pred=np.full((len(e),C.shape[1]),np.nan)
    for alpha in np.unique(alph[ix]):
        jj=ix[alph[ix]==alpha]
        if len(jj):pred[:,jj]=ridge(ff[key][0],C[t][:,jj],alpha).predict(ff[key][1]).reshape(len(e),len(jj))
    return pred

def axis_attribution(ff,C,t,e,ix,names,key,rng):
    # Each concept chooses a single axis on TRAIN ONLY. Held-out scores use
    # its own train sign, regression, and selected index. No cross-fold axis
    # identity assumption. All-axis train anchor labels are also recorded.
    x,z=ff[key];xt,xe=pairs(x,z);ct=C[t][:,ix];rho=correlation(xt,ct);chosen=np.argmax(abs(rho),axis=0);signed=np.sign(rho[chosen,np.arange(len(ix))]);signed[signed==0]=1
    out=np.full((len(e),C.shape[1]),np.nan);null=out.copy();train_corr=np.full(C.shape[1],np.nan);test_corr=train_corr.copy();selection=[]
    for i,j in enumerate(ix):
        k=int(chosen[i]);sc=xt[:,k:k+1]*signed[i];sz=xe[:,k:k+1]*signed[i];out[:,j]=ridge(sc,C[t,j],1.).predict(sz);train_corr[j]=abs(rho[k,i]);ok=np.isfinite(C[e,j]);
        if ok.sum()>=4 and np.std(C[e[ok],j])>EPS and np.std(sz[ok])>EPS:test_corr[j]=correlation(sz[ok],C[e[ok],j,None])[0,0]
        # Null repeats the axis selection on shuffled TRAIN chemistry, then
        # predicts the actual test chemistry with the shuffled-label probe.
        cy=C[t,j][rng.permutation(len(t))];k0=int(np.argmax(abs(correlation(xt,cy[:,None])[:,0])));null[:,j]=ridge(xt[:,k0:k0+1],cy,1.).predict(xe[:,k0:k0+1]);selection.append({'concept':names[j],'axis':k+1,'train_r':float(rho[k,i])})
    labels=[]
    for k,row in enumerate(rho):
        j=int(np.argmax(abs(row)));jj=int(ix[j]);sign=1 if row[j]>=0 else -1;ok=np.isfinite(C[e,jj]);te_r=correlation(xe[ok,k:k+1]*sign,C[e[ok],jj,None])[0,0] if ok.sum()>=4 and np.std(C[e[ok],jj])>EPS and np.std(xe[ok,k])>EPS else np.nan
        labels.append({'axis':k+1,'concept':names[jj],'train_r':abs(row[j]),'test_signed_r':te_r,'sign':sign})
    return out,null,train_corr,test_corr,selection,labels

def align_refits(up,ff,alt,positions,keys):
    result={}
    for k in keys:
        # Match axes by |correlation| on common TRAIN groups only; test is
        # independent evaluation. Signed matching distinguishes axis identity
        # from subspace stability (CKA). Rotating axes may still yield high CKA.
        x,z=ff[k];u,v=alt[k];R=correlation(x[positions],u);i,j=linear_sum_assignment(-abs(R));sgn=np.sign(R[i,j]);sgn[sgn==0]=1;T=correlation(z,v[:,j]*sgn);result[k]={'train_abs_r':abs(R[i,j]),'test_signed_r':T[i,np.arange(len(j))],'test_CKA':up.cka(z,v),'permutation':j,'sign':sgn}
    return result

def run(up,S,F,C,y,groups,outer,names,a):
    n=len(y);q=C.shape[1];ns=len(outer);ranks=[tuple(map(int,s.split(':'))) for s in a.rank_pairs];rankkeys=[rankname(*rp) for rp in ranks];base9='4:4';assert base9 in rankkeys
    base=np.full((ns,n),np.nan);cb=np.full((ns,n,q),np.nan);pred={};chem={};oldprobe={};axerr={};axnull={};axcorr={};axsel=[];stability=[];foldlog=[];counts={};alpha_counts={};chem_alpha_counts={};fixed_keys=[m+':'+p for m in METHODS for p in PARTS];minn=a.min_concept_support
    # Preflight all rank choices before doing expensive work.
    for _,folds in outer.items():
        for t,e in folds:
            smallest=len(t)-int(np.ceil(len(t)/a.audit_inner_folds))
            for r,p in ranks:
                if min(a.poly_dim,a.ftir_dim,smallest-1)<r+p or smallest<=r+2*p:raise ValueError(f'Rank {r}:{p} exceeds inner training support ({smallest})')
    def slot(di,key,shape):
        if key not in di:di[key]=np.full(shape,np.nan)
        return di[key]
    for si,(seed,folds) in enumerate(outer.items()):
        for fi,(t,e) in enumerate(folds):
            assert not set(t)&set(e);base[si,e]=(y[e]-y[t].mean())**2;ix=np.flatnonzero(eligible(C,t,minn));allix=np.flatnonzero(np.isfinite(C[t]).all(0)&(C[t].std(0)>EPS));cb[si,e[:,None],ix]=(C[e[:,None],ix]-C[t][:,ix].mean(0))**2
            splits=[(t[i],t[j]) for i,j in KFold(a.audit_inner_folds,shuffle=True,random_state=seed+137*(fi+1)).split(t)];rng=np.random.default_rng(seed+911*(fi+1));counts[f'{seed}:{fi+1}']=dict(eligible=[names[j] for j in ix],excluded=[names[j] for j in range(q) if j not in ix],train_nonzero=np.sum(abs(C[t])>EPS,axis=0),train_n=len(t))
            for r,p in ranks:
                rk=rankname(r,p);ff=build(up,S,F,C,t,e,a,r,p);inner=[(tt,ee,build(up,S,F,C,tt,ee,a,r,p)) for tt,ee in splits]
                # Each rank gets its own equal-total-dimension PCA comparator.
                # Baseline rank checks use same 9a scaling and Ridge grids.
                pkeys=['PCAconcat','C+PCAconcat']+[m+':ALL' for m in METHODS]+['C+'+m for m in METHODS]
                ckeys=['PCAconcat']+[m+':'+s for m in METHODS for s in ('H','PS','PF','ALL','H+PS','H+PF')]
                if rk==base9:pkeys+=['C','S','F','S+F']+[m+':'+s for m in METHODS for s in PARTS];ckeys+=['S','F','S+F']+[m+':'+s for m in METHODS for s in ('HS','HF')]
                for key in pkeys:
                    k=rk+'|'+key;loss=[sum(np.sum((ridge(v[key][0],y[tt],al).predict(v[key][1])-y[ee])**2) for tt,ee,v in inner) for al in ALPHAS];al=ALPHAS[int(np.argmin(loss))];alpha_counts.setdefault(k,Counter())[str(al)]+=1;slot(pred,k,(ns,n))[si,e]=ridge(ff[key][0],y[t],al).predict(ff[key][1])
                for key in ckeys:
                    k=rk+'|'+key;al=probe_alphas(inner,key,C,minn);pr=probe_predict(ff,key,C,t,e,ix,al);slot(chem,k,(ns,n,q))[si,e]=(pr-C[e])**2;chem_alpha_counts.setdefault(k,Counter()).update(map(str,al[ix]))
                    if rk==base9 and key in ['S','F','PCAconcat']+[m+':ALL' for m in METHODS]:
                        v=slot(oldprobe,key,(ns,n,q));v[si,e[:,None],allix]=(ridge(ff[key][0],C[t][:,allix],1.).predict(ff[key][1]).reshape(len(e),len(allix))-C[e[:,None],allix])**2
                if rk==base9:
                    for key in fixed_keys:
                        if not len(ix):continue
                        pp,pn,cr,ce,sel,lab=axis_attribution(ff,C,t,e,ix,names,key,rng);slot(axerr,key,(ns,n,q))[si,e]=(pp-C[e])**2;slot(axnull,key,(ns,n,q))[si,e]=(pn-C[e])**2;axcorr.setdefault(key,[]).append(ce);axsel.append({'seed':seed,'fold':fi+1,'block':key,'concept_to_axis':sel,'axis_to_concept':lab})
                    for rep in range(a.axis_refits):
                        tt=np.sort(rng.choice(t,max(r+2*p+2,int(.8*len(t))),replace=False));alt=build(up,S,F,C,tt,e,a,r,p);positions=np.searchsorted(t,tt) if np.all(np.diff(t)>=0) else np.array([list(t).index(j) for j in tt]);assert np.array_equal(t[positions],tt);stability.append({'seed':seed,'fold':fi+1,'refit':rep,'blocks':align_refits(up,ff,alt,positions,fixed_keys)})
            foldlog.append({'seed':seed,'fold':fi+1,'train':len(t),'test':len(e),'eligible_concepts':len(ix)});print(f'{seed} fold {fi+1}/{a.folds} | {len(ranks)} ranks | chemistry & property done',flush=True)
    assert np.isfinite(base).all() and all(np.isfinite(v).all() for v in pred.values());draws=np.random.default_rng(809).multinomial(n,np.full(n,1/n),size=a.bootstrap).astype(float);den=np.sum((y-y.mean())**2);errs={k:(v-y)**2 for k,v in pred.items()};prop={k:{'R2':mean(1-v.sum(1)/max(den,EPS)),'MAE':mean(abs(pred[k]-y)),'skill':mean(skill(v,base)),'per_seed_R2':1-v.sum(1)/max(den,EPS),'selected_alpha':dict(alpha_counts[k])} for k,v in errs.items()}
    # All rank comparisons use identical chemistry target support. No clipping.
    mask=np.isfinite(cb)&np.logical_and.reduce([np.isfinite(v) for v in chem.values()]);cb=np.where(mask,cb,np.nan);chem={k:np.where(mask,v,np.nan) for k,v in chem.items()};support=mask.sum(1);scores={}
    for k,v in chem.items():
        sc=skill(v,cb);scores[k]={'concept_skill':mean(sc,0),'macro':mean(sc),'median':med(mean(sc,0)),'per_seed':sc,'support_per_seed':support,'alpha_counts':dict(chem_alpha_counts[k])}
    contrasts={};conditional={};conditional_ci={};focus_ix=[i for i,k in enumerate(names) if k in FG_FOCUS] or list(range(min(12,len(names))))
    for rk in rankkeys:
        for m in METHODS:
            for akey,bkey in [(m+':ALL','PCAconcat'),('C+'+m,'C+PCAconcat'),('C+'+m,'C')]:
                k=rk+'|'+akey;ref=(base9 if bkey=='C' else rk)+'|'+bkey;contrasts[k+' minus '+bkey]=paired(errs[k],errs[ref],base,draws)
            # Conditional gain on each concept, normalized by common train-mean SSE.
            for z in ('PS','PF'):
                k=rk+'|'+m+':H+'+z;ref=rk+'|'+m+':H';conditional[k]=mean(skill(chem[k],cb)-skill(chem[ref],cb),0)
                if rk==base9:conditional_ci[k]={names[j]:paired(chem[k][:,:,j],chem[ref][:,:,j],cb[:,:,j],draws) for j in focus_ix}
    # Recompute 9a fixed-alpha scores on original eligibility, then same support
    # to isolate the effect of rare-label exclusion from regularization tuning.
    oldbase=np.full((ns,n,q),np.nan)
    for si,(_,folds) in enumerate(outer.items()):
        for t,e in folds:
            ix=np.flatnonzero(np.isfinite(C[t]).all(0)&(C[t].std(0)>EPS));oldbase[si,e[:,None],ix]=(C[e[:,None],ix]-C[t][:,ix].mean(0))**2
    rare={}
    for k,v in oldprobe.items():
        s0=skill(v,oldbase);s1=skill(np.where(mask,v,np.nan),cb);s2=scores[base9+'|'+k];rare[k]={'9a_like_macro':mean(s0),'support_filtered_fixed_alpha_macro':mean(s1),'support_filtered_tuned_macro':s2['macro'],'old_concept_skill':mean(s0,0),'filtered_fixed_concept_skill':mean(s1,0),'tuned_concept_skill':s2['concept_skill'],'old_support_per_seed':(np.isfinite(v)&np.isfinite(oldbase)).sum(1)}
    axes={}
    for k,v in axerr.items():
        sc=skill(np.where(mask,v,np.nan),cb);nc=skill(np.where(mask,axnull[k],np.nan),cb);axes[k]={'single_axis_concept_skill':mean(sc,0),'shuffle_selected_axis_skill':mean(nc,0),'mean_signed_test_r':mean(axcorr[k],0),'full_block_concept_skill':scores[base9+'|'+k]['concept_skill'],'support_per_seed':support,'selection_records':sum(x['block']==k for x in axsel),'axis_vs_shuffle_CI':{names[j]:paired(v[:,:,j],axnull[k][:,:,j],cb[:,:,j],draws) for j in focus_ix}}
    stab={k:{'mean_train_matched_abs_r':mean([v['blocks'][k]['train_abs_r'] for v in stability]),'mean_test_matched_signed_r':mean([v['blocks'][k]['test_signed_r'] for v in stability]),'mean_test_CKA':mean([v['blocks'][k]['test_CKA'] for v in stability]),'per_axis_test_r':mean([v['blocks'][k]['test_signed_r'] for v in stability],0)} for k in fixed_keys}
    return {'rank_pairs':rankkeys,'concept_names':names,'concept_total_nonzero':np.sum(abs(C)>EPS,axis=0),'concept_support_per_seed':support,'fold_concept_support':counts,'chemical_probes':scores,'rare_concept_audit':rare,'conditional_private_gain':conditional,'conditional_private_gain_CI_fixed_rank':conditional_ci,'axis_attribution':axes,'fold_axis_assignments':axsel,'axis_refit_stability':stab,'axis_refit_records':stability,'property':prop,'paired_property_gain':contrasts,'folds':foldlog}

def full_attribution(up,S,F,C,groups,names,a,grid):
    ix=np.arange(len(groups));cfg=copy.copy(a);cfg.shared_rank=cfg.private_rank=4;_,_,_,_,full=up.build(S,F,C,ix,ix,cfg,True);ok=eligible(C,ix,a.min_concept_support);names_ok=np.asarray(names)[ok];result={}
    for m,v in full['methods'].items():
        result[m]={}
        for part in PARTS:
            x=v['scores'][part];R=correlation(x,C[:,ok]);anchors=[]
            for i,row in enumerate(R):
                j=np.argsort(-abs(row))[:3];anchors.append({'axis':i+1,'top_concepts':names_ok[j],'r':row[j]})
            result[m][part]={'scores':x,'correlation':R,'anchors':anchors}
        if grid is not None:
            fp=full['F_preprocess'];mapping=v['maps'][1];B=np.asarray(fp['components'])/np.asarray(fp['scale']);W=np.asarray(mapping['shared_encoder_coef']);D=np.asarray(mapping['shared_decoder_coef']);P=np.asarray(mapping['private_components']);private=P@(np.eye(B.shape[0])-D@W)@B;shared=W@B;mask=np.flatnonzero(fp['finite_mask'])[fp['variable_mask']];res={}
            for k,coeff in [('HF',shared),('PF',private)]:
                z=np.zeros((len(coeff),len(grid)));z[:,mask]=coeff;mass=z*z;res[k]={'coefficients':z,'band_fraction':{n:mass[:,(grid>=lo)&(grid<=hi)].sum(1)/np.maximum(mass.sum(1),EPS) for n,(lo,hi) in {'Fingerprint':(900,1300),'Carbonyl':(1600,1800),'CH2':(2800,3000),'OH/NH':(3100,3600)}.items()}}
            result[m]['FTIR_sensitivity']=res
    return {'scope':'Full-cohort exploratory axes, not OOF. Sensitivity is conditional on observed/imputed inputs, not a vibration assignment.','group_ids':groups,'concept_names':names_ok,'grid':grid,'methods':result}

def plot(r,a,path):
    fig,axs=plt.subplots(3,4,figsize=(20,14),layout='constrained');ax=axs.ravel();rk=r['rank_pairs'];names=r['concept_names'];base='4:4|';keys=['S','F','PCAconcat']+[m+':'+q for m in METHODS for q in ('H','PS','PF','ALL')];cr=r['chemical_probes'];focus=[n for n in FG_FOCUS if n in names] or names[:min(12,len(names))];ii=[names.index(n) for n in focus]
    def title(i,s):ax[i].set_title(f'{chr(97+i)}  {s}',loc='left',fontsize=11,fontweight='bold')
    def heat(i,x,rows,cols,s,lim=(-.5,1)):
        title(i,s);im=ax[i].imshow(np.asarray(x,float),aspect='auto',cmap='RdBu_r',vmin=lim[0],vmax=lim[1]);ax[i].set_yticks(range(len(rows)),rows,fontsize=7);ax[i].set_xticks(range(len(cols)),cols,rotation=65,ha='right',fontsize=7);fig.colorbar(im,ax=ax[i],fraction=.046)
    title(0,'Concept support | nonzero groups');order=np.argsort(r['concept_total_nonzero']);ax[0].barh(range(len(names)),np.asarray(r['concept_total_nonzero'])[order],color=COL[0]);ax[0].set_yticks(range(len(names)),np.asarray(names)[order],fontsize=6);ax[0].axvline(a.min_concept_support,color='.4',ls='--');ax[0].set_xlabel('Groups (full cohort, descriptive)')
    title(1,'Rare-concept / probe audit');rr=r['rare_concept_audit'];xx=np.arange(len(rr));fields=['9a_like_macro','support_filtered_fixed_alpha_macro','support_filtered_tuned_macro']
    for j,k in enumerate(fields):ax[1].bar(xx+(j-1)*.25,[v[k] for v in rr.values()],.24,color=COL[j],label=['9a-like','Support filter','Filter + tuning'][j])
    ax[1].set_xticks(xx,list(rr),rotation=55,ha='right',fontsize=7);ax[1].legend(fontsize=7);ax[1].axhline(0,color='.5',lw=.6)
    title(2,'Chemical decoding | mean / median');xx=np.arange(len(keys));ax[2].barh(xx-.17,[cr[base+k]['macro'] for k in keys],.32,color=COL[0],label='Macro');ax[2].barh(xx+.17,[cr[base+k]['median'] for k in keys],.32,color=COL[1],label='Median');ax[2].set_yticks(xx,keys,fontsize=7);ax[2].invert_yaxis();ax[2].legend(fontsize=7);ax[2].axvline(0,color='.5',lw=.6)
    heat(3,[np.asarray(cr[base+k]['concept_skill'])[ii] for k in keys],keys,focus,'Chemical attribution | full block')
    aks=list(r['axis_attribution']);heat(4,[np.asarray(r['axis_attribution'][k]['single_axis_concept_skill'])[ii] for k in aks],aks,focus,'Best train-selected axis | OOF skill')
    heat(5,[np.asarray(r['axis_attribution'][k]['mean_signed_test_r'])[ii] for k in aks],aks,focus,'Concept-aligned axis | held-out signed r',(-1,1))
    cks=[m+':H+'+p for m in METHODS for p in ('PS','PF')];heat(6,[np.asarray(r['conditional_private_gain'][base+k])[ii] for k in cks],cks,focus,'Private incremental chemical skill',(-.4,.4))
    stab=r['axis_refit_stability'];heat(7,[[v['mean_train_matched_abs_r'],v['mean_test_matched_signed_r'],v['mean_test_CKA']] for v in stab.values()],list(stab),['Train axis |r|','Test signed r','Test CKA'],'Refit stability | axis vs geometry',(0,1))
    title(8,'Rank vs chemical median skill');x=np.arange(len(rk))
    for j,k in enumerate(['PCAconcat']+[m+':ALL' for m in METHODS]):ax[8].plot(x,[cr[z+'|'+k]['median'] for z in rk],'o-',label=k,color=COL[j])
    ax[8].set_xticks(x,[z+'\n'+str(int(z.split(':')[0])+2*int(z.split(':')[1]))+'D' for z in rk],fontsize=8);ax[8].legend(fontsize=7);ax[8].set_xlabel('H:P rank (P per modality)');ax[8].axhline(0,color='.5',lw=.6)
    title(9,'Rank vs CO2 grouped OOF R²');pr=r['property']
    for j,k in enumerate(['PCAconcat']+[m+':ALL' for m in METHODS]):ax[9].plot(x,[pr[z+'|'+k]['R2'] for z in rk],'o-',label=k,color=COL[j])
    for k,l in [('C','RDKit'),('S+F','Full reduced S+F')]:ax[9].axhline(pr[base+k]['R2'],ls='--',lw=.9,label=l,color=COL[4] if k=='C' else 'black')
    ax[9].set_xticks(x,rk,fontsize=8);ax[9].legend(fontsize=7);ax[9].set_xlabel('H:P rank')
    title(10,'Paired gain vs equal-dimensional PCA');keys2=[z+'|'+m+':ALL minus PCAconcat' for z in rk for m in METHODS];d=r['paired_property_gain']
    for i,k in enumerate(keys2):v=d[k];ax[10].plot([v['lo95'],v['hi95']],[i,i],color=COL[i%3]);ax[10].plot(v['mean'],i,'o',color=COL[i%3],ms=3)
    ax[10].set_yticks(range(len(keys2)),[k.split(' minus')[0] for k in keys2],fontsize=6);ax[10].invert_yaxis();ax[10].axvline(0,color='.5',lw=.6)
    title(11,'Checks & scope');ax[11].axis('off');ax[11].text(0,1,'\n'.join([f"Groups: {r['coverage']['common_groups']} | 9a reference: {r['reference_9a']}",f"Outer {len(a.seeds)} × {a.folds}; inner {a.audit_inner_folds}",f"Concept support threshold: {a.min_concept_support}",'Rare labels retained in legacy diagnostic','Axis matching on common training groups only','Axis labels selected train-only; no global axis ID','Paired gains: fixed OOF group bootstrap','Private gain = conditional probe utility','Ranks fixed independently; no best-rank claim','Full-data axis maps: descriptive only','No causal or unique chemical assignment']),va='top',fontsize=8.5,linespacing=1.5)
    fig.suptitle('4_latent_9b | Chemical attribution of shared/private descriptors & rank sensitivity'+(' | SYNTHETIC' if a.self_test else ''),fontsize=16,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    here=Path(__file__).resolve().parent;extra=argparse.ArgumentParser(add_help=False);extra.add_argument('--rank-pairs',nargs='+',default=list(DEFAULT_RANKS));extra.add_argument('--min-concept-support',type=int,default=5);extra.add_argument('--axis-refits',type=int,default=2);extra.add_argument('--audit-inner-folds',type=int,default=3);extra.add_argument('--spectral-view',choices=['raw','normalized'],default='raw');extra.add_argument('--grid-step',type=float,default=5.);e,rest=extra.parse_known_args()
    if '--self-test' in rest:
        p=argparse.ArgumentParser(parents=[extra]);p.add_argument('--self-test',action='store_true');p.add_argument('--output-dir');p.add_argument('--root');p.add_argument('--target',default='CO2');p.add_argument('--device',default='cpu');p.add_argument('--seeds',nargs='+',type=int,default=[40,42]);p.add_argument('--folds',type=int,default=3);p.add_argument('--bootstrap',type=int,default=100);p.add_argument('--threads',type=int,default=2);p.add_argument('--dpi',type=int,default=100);p.add_argument('--ftir-dim',type=int,default=12);p.add_argument('--poly-dim',type=int,default=12);a=p.parse_args();a.audit_inner_folds=2
    else:
        sys.argv=[sys.argv[0],*rest];u=load(here/'4_latent_7a_task_specific_latent_sensitivity.py','up7a9a');a=u.parse();vars(a).update(vars(e))
    if min(a.min_concept_support,a.axis_refits)<1 or '4:4' not in a.rank_pairs or len(set(a.rank_pairs))!=len(a.rank_pairs) or any(len(x.split(':'))!=2 or min(map(int,x.split(':')))<1 for x in a.rank_pairs) or a.audit_inner_folds<2 or a.target!='CO2' or not 1<=a.grid_step<=10:raise ValueError('Invalid rank, CV or grid parameters')
    root=Path(a.root).resolve() if a.root else here;up=load(root/'4_latent_9a_shared_private_descriptor_extraction.py','up9a9b');out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_9b_self_test_outputs' if a.self_test else '4_latent_9b_outputs');out.mkdir(parents=True,exist_ok=True);source={};hashes={};ref='not checked';refchecks={};grid=None
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            rng=np.random.default_rng(324);n=72;h,ps,pf=[rng.normal(size=(n,4)) for _ in range(3)];S=np.column_stack((h,ps))@rng.normal(size=(8,16))+.08*rng.normal(size=(n,16));F=np.column_stack((h,pf))@rng.normal(size=(8,20))+.08*rng.normal(size=(n,20));C=np.column_stack((h,ps,pf));y=h[:,0]+ps[:,0]+pf[:,0]+.2*rng.normal(size=n);groups=np.arange(n);names=[f'Known_{j}' for j in range(C.shape[1])];rare=np.zeros((len(groups),2));rare[0,0]=1;rare[:6,1]=1;C=np.column_stack((C,rare));names=list(names)+['Rare singleton','Rare six'];ids=groups.copy();cov={'common_groups':len(groups),'common_items':len(ids),'common_item_ids':ids.tolist()};outer={s:list(KFold(a.folds,shuffle=True,random_state=s).split(groups)) for s in a.seeds};source={'synthetic':True}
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
            rp=root/'4_latent_9a_outputs/4_latent_9a_shared_private_descriptor_extraction.json';rp=rp if rp.is_file() else root/rp.name
            if rp.is_file():
                prev=json.loads(rp.read_text(encoding='utf-8'));ref='matched' if prev.get('partition_hashes')==hashes and prev.get('coverage',{}).get('common_item_ids')==ids.tolist() else 'MISMATCH';refchecks={k:prev.get('source',{}).get(k)==source.get(k) for k in ('audit_sha256','checkpoint_sha256')};refchecks['label_hash']=prev.get('source',{}).get('label_source',{}).get('sha256')==lsrc.get('sha256');refchecks['preprocess_match']=all(prev.get('config',{}).get(k)==getattr(a,k) for k in ('spectral_view','grid_step','poly_dim','ftir_dim'));refchecks['concept_names_match']=prev.get('concept_names')==names
            if len(groups)<max(a.min_common_groups,3*a.folds):raise ValueError('Insufficient trusted common groups')
        y=np.asarray(y,float).reshape(-1);C=np.asarray(C,float);assert len(names)==C.shape[1] and len(y)==len(S)==len(F)==len(C)==len(groups) and np.isfinite(y).all()
        r=run(up,S,F,C,y,groups,outer,names,a);r['full_data_attribution']=full_attribution(up,S,F,C,groups,names,a,grid)
        r.update(stage=STAGE,revision='v1.0',config=vars(a),source=source,coverage=cov,partition_hashes=hashes,reference_9a=ref,reference_checks=refchecks,group_ids=groups,protocol={'extraction':'Exact 9a inductive decomposition via upstream build; ranks fixed before evaluation. H paired consensus; PS/PF modality-local residual PCA, not unique information.','chemistry':'Training-only minimum support filter; zero-rich concepts require adequate nonzero support and variation, dense concepts enough deviations from modal value. Nested Ridge alpha per concept; matched OOF support across ranks; mean and median unclipped. Legacy fixed-alpha diagnostic recomputed, support reported.','axis':'At 4:4, concept selects maximum absolute train Pearson correlation axis; sign oriented on train, univariate Ridge1 tested on unseen groups. Train-label shuffle repeats selection, descriptive null not significance. Fold-local axis labels not assumed global. Hungarian refit matching uses overlap training groups; signed test correlation and CKA on untouched test.','conditional':'H+PS / H+PF versus H, same OOF chemistry; nested tuning. Fixed 4:4 rank focus concepts receive unadjusted fixed OOF group bootstrap CIs. Gain not proof of uniqueness or causality.','property':'Nested Ridge; equal-dimension PCA and full reduced S+F baselines; fixed ranks evaluated separately with paired fixed OOF group bootstrap; no best-rank selection or external claim.','limits':'Reused cohort, no independent dataset or sample-level properties; no multiplicity-adjusted inferential claims. Full-data projection and chemical fingerprint exploratory only.'})
        if a.self_test:assert not np.any(r['concept_support_per_seed'][:,-2]);assert len(r['axis_attribution'])==9
    js=out/(STAGE+'.json');png=out/(STAGE+'.png');tmp=js.with_suffix('.json.tmp');tmp.write_text(json.dumps(up.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');tmp.replace(js);print(f'[saved results] {js}',flush=True);plot(r,a,png);print(f'[done] {png}',flush=True)
if __name__=='__main__':main()
