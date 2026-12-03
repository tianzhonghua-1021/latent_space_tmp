#!/usr/bin/env python
"""10e: carbonyl spectral observables, cross-modal recovery and matched band ablation.
Requires 10d and its upstream scripts/data. One PNG and one compact JSON.
All property fits nested/grouped; fitted translators and ablated PCA/GCCA refit within each fit.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
STAGE='4_latent_10e_carbonyl_shared_private_spectral_audit'
MODELS=('Ridge','KRR','CatBoost'); SOURCES=('C','S','CS'); OBS=('area_per_cm','centroid_cm','width_cm','skewness'); EPS=1e-10
COL=['#406D9B','#228577','#BE8844']

def load(p,n):
    import importlib.util
    if not p.is_file():raise FileNotFoundError(f'Required upstream: {p}')
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m

def band_moments(M,grid,polarity=1):
    mask=(grid>=1600)&(grid<=1800);g=grid[mask];z=polarity*M[:,mask];valid=np.isfinite(z).all(1)
    if len(g)<3 or g[0]!=1600 or g[-1]!=1800:raise ValueError('Carbonyl window endpoints 1600,1800 required')
    baseline=z[:,:1]+(z[:,-1:]-z[:,:1])*(g-g[0])/(g[-1]-g[0]);h=np.maximum(z-baseline,0)
    w=np.gradient(g);w[[0,-1]]*=.5;mass=h@w;good=valid&(mass>EPS)
    m=np.full((len(M),4),np.nan);m[good,0]=mass[good]/(g[-1]-g[0]);m[good,1]=(h[good]@(w*g))/mass[good]
    dx=g[None,:]-m[good,1,None];m[good,2]=np.sqrt(np.sum(h[good]*w*dx**2,1)/mass[good]);q=np.flatnonzero(good);wide=m[q,2]>EPS
    m[q[wide],3]=np.sum(h[q[wide]]*w*dx[wide]**3,1)/mass[q[wide]]/m[q[wide],2]**3
    # A single-node signal has undefined skewness; do not invent a shape.
    return m,good&np.isfinite(m).all(1),h,g

def make_observables(M,grid,items,rg,groups,positive,polarity):
    m,ok,h,g=band_moments(M,grid,polarity);out=np.full((len(groups),4),np.nan);counts=[];profiles=[]
    for i,k in enumerate(groups):
        idx=np.flatnonzero((rg==k)&ok);counts.append(int(len(idx)))
        if len(idx):
            # equal item weight within structure; only valid spectra contribute.
            it=np.unique(items[idx]);out[i]=np.mean([m[idx[items[idx]==q]].mean(0) for q in it],0)
            if positive[i]:profiles.append(np.mean([h[idx[items[idx]==q]].mean(0) for q in it],0))
    cohort=positive&np.isfinite(out).all(1);neg=band_moments(M,grid,-polarity)[1]
    qc={'positive_groups':int(positive.sum()),'eligible_groups':int(cohort.sum()),'valid_spectra_by_group':counts,'orientation_valid_spectra':int(ok.sum()),'opposite_orientation_valid_spectra':int(neg.sum()),'complete_coverage_spectra':int(np.isfinite(M[:,(grid>=1600)&(grid<=1800)]).all(1).sum()),'window_grid':g,'mean_positive_profile':np.mean(profiles,0) if profiles else np.zeros(len(g))}
    return out,cohort,qc

def struct(up,A,S,C,t,e,a):
    s,se,_=up.pca_fit(S[t],S[e],a.poly_dim);st=A.scale((s,se));x=C[t];v=np.isfinite(x).all(0)&(x.std(0)>EPS)
    if not v.any():raise ValueError('No varying RDKit concepts in train split')
    cc=A.scale((x[:,v],np.where(np.isfinite(C[e][:,v]),C[e][:,v],x[:,v].mean(0))))
    return {'C':cc,'S':st,'CS':A.combo(cc,st)}

def mapping(x,z,y,kind,a):
    # Fixed translator hyperparameters, no property data. Each outcome predicted independently with same kernel.
    mu=x.mean(0);ym=y.mean(0);xx=x-mu;zz=z-mu
    if kind=='Ridge':return zz@solve(xx.T@xx+a.map_alpha*np.eye(x.shape[1]),xx.T@(y-ym),assume_a='pos')+ym
    K=np.exp(-a.map_gamma*cdist(x,x,'sqeuclidean'));L=np.exp(-a.map_gamma*cdist(z,x,'sqeuclidean'))
    km=K.mean(0);gm=km.mean();K=K-K.mean(1)[:,None]-km[None,:]+gm;L=L-L.mean(1)[:,None]-km[None,:]+gm
    return L@solve(K+a.map_alpha*np.eye(len(x)),y-ym,assume_a='pos')+ym

def scale_obs(t,e):
    mu=t.mean(0);sd=np.where(t.std(0)>EPS,t.std(0),1.)*np.sqrt(t.shape[1]);return (t-mu)/sd,(e-mu)/sd

def feat_build(up,A,S,C,O,t,e,a,seed,diag=False):
    assert not set(t)&set(e)
    B=struct(up,A,S,C,t,e,a);Mt=O[t];Me=O[e];P={k:B[k] for k in SOURCES};P['Obs']=scale_obs(Mt,Me);P['CS+Obs']=A.cat(B['CS'],P['Obs']);P['C+Obs']=A.cat(B['C'],P['Obs'])
    # Generate train recovered observations out of fold, to match out-of-sample test residuals.
    pp={k:np.full_like(Mt,np.nan) for k in SOURCES};test={};kd=a.residual_translator
    for it,iv in KFold(a.audit_inner_folds,shuffle=True,random_state=seed%2**32).split(t):
        sub=struct(up,A,S,C,t[it],t[iv],a)
        for k in SOURCES:pp[k][iv]=mapping(*sub[k],Mt[it],kd,a)
    for k in SOURCES:
        test[k]=mapping(*B[k],Mt,kd,a);assert np.isfinite(pp[k]).all()
        P['Pred_'+k]=scale_obs(pp[k],test[k]);P['Res_'+k]=scale_obs(Mt-pp[k],Me-test[k]);P[k+'+Res']=A.cat(B[k],P['Res_'+k]);P[k+'+Obs']=A.cat(B[k],P['Obs'])
    for j,n in enumerate(OBS):
        p=tuple(z[:,j:j+1] for z in P['Obs']);r=tuple(z[:,j:j+1] for z in P['Res_CS']);P['Obs_'+n]=p;P['CS+Obs_'+n]=A.cat(B['CS'],p);P['CS+Res_'+n]=A.cat(B['CS'],r)
    diagout=None
    if diag:
        diagout={'mean':Mt.mean(0),'predict':{k:{m:mapping(*B[k],Mt,m,a) for m in ('Ridge','KRR')} for k in SOURCES}}
    return P,diagout

def windows(grid,a):
    # Same exact number of grid coordinates as the primary band. Random windows fixed before any property fit.
    target=np.flatnonzero((grid>=1600)&(grid<=1800));n=len(target);candidates=[i for i in range(len(grid)-n+1) if not np.intersect1d(np.arange(i,i+n),target).size and np.isclose(grid[i+n-1]-grid[i],200)]
    rng=np.random.default_rng(a.window_seed);chosen=[]
    # Non-overlapping equal-width windows avoid counting essentially the same control twice.
    fp=np.flatnonzero((grid>=900)&(grid<=1100));occupied=set(target.tolist())|set(fp.tolist())
    for j in rng.permutation(candidates):
        inds=set(range(j,j+n))
        if inds&occupied:continue
        chosen.append(j);occupied.update(inds)
        if len(chosen)==a.band_controls:break
    if len(chosen)!=a.band_controls:raise ValueError('Too many requested disjoint control windows; reduce --band-controls.')
    d={'Carbonyl':target};d.update({f'Random{i+1}':np.arange(j,j+n) for i,j in enumerate(chosen)})
    # Primary comparison is random windows; additional fingerprint control fixed in advance.
    if len(fp)==n:d['Fingerprint']=fp
    assert all(len(v)==n for v in d.values());return d

def ablation_build(up,A,b,c,d,S,F,C,t,e,a,win):
    P={};err=[]
    for k,ids in [('Full',np.array([],int)),*win.items()]:
        keep=np.ones(F.shape[1],bool);keep[ids]=False;Q,D=d.build(up,A,b,c,S,F[:,keep],C,t,e,a,False);err.append(D['max_reconstruction_error'])
        P['F/'+k]=Q['F'];P['CS+PF/'+k]=Q['base_F+P_F']
        if k=='Full':P.update(C=Q['C'],CS=Q['C+S'],**{'CS+F/Full':Q['C+S+F'],'PF/Full':Q['P_F']})
    return P,max(err)

def evaluate(up,A,d,y,outer,build,a,label):
    ns=len(outer);n=len(y);pred={m:{} for m in MODELS};base=np.full((ns,n),np.nan);sels={m:{} for m in MODELS};diags=[]
    for si,(seed,fs) in enumerate(outer.items()):
        cover=np.zeros(n,int)
        for fi,(t,e) in enumerate(fs):
            assert not set(t)&set(e);cover[e]+=1;sb=int(seed)+137*(fi+1);P,diag=build(t,e,sb,True);diags.append((si,e,diag));base[si,e]=(y[e]-y[t].mean())**2;loss={m:{} for m in MODELS}
            for j,(it,iv) in enumerate(d.folds(len(t),a.audit_inner_folds,sb)):
                tt,ee=t[it],t[iv];Q,_=build(tt,ee,sb+j+893,False)
                assert P.keys()==Q.keys()
                for k,z in Q.items():
                    for m in MODELS:
                        p,_=d.model_grid(A,z,y[tt],m,a,sb+j);v=((p-y[ee,None])**2).sum(0);loss[m][k]=loss[m].get(k,0)+v
            for k,z in P.items():
                for m in MODELS:
                    p,h=d.model_grid(A,z,y[t],m,a,sb);ix=int(np.argmin(loss[m][k]));pred[m].setdefault(k,np.full((ns,n),np.nan))[si,e]=p[:,ix];sels[m].setdefault(k,Counter())[str(h[ix])]+=1
            print(f'[10e {label}] seed={seed} fold={fi+1}/{len(fs)}',flush=True)
        assert np.all(cover==1)
    assert np.isfinite(base).all() and all(np.isfinite(x).all() for p in pred.values() for x in p.values())
    out={}
    for m,p in pred.items():
        out[m]={}
        for k,v in p.items():
            r=A.metrics(y,v,base);r.pop('OOF_prediction');r['selected_hyperparameters']=dict(sels[m][k]);out[m][k]=r
    return out,pred,base,diags

def draws(n,a):return np.random.default_rng(77123).multinomial(n,np.full(n,1/n),size=a.bootstrap).astype(float)
def compare(A,p,y,b,a,pairs,subset=None):
    ii=np.arange(len(y)) if subset is None else np.flatnonzero(subset);dr=draws(len(ii),a);return {m:{name:A.gain((p[m][v][:,ii]-y[ii])**2,(p[m][r][:,ii]-y[ii])**2,b[:,ii],dr) for name,v,r in pairs} for m in MODELS}

def run(up,A,b,c,d,S,F,C,y,groups,outer,names,grid,O,eligible,qc,a):
    ids=np.flatnonzero(eligible);idx=np.full(len(y),-1,int);idx[ids]=np.arange(len(ids));sub={seed:[(idx[t[eligible[t]]],idx[e[eligible[e]]]) for t,e in fs] for seed,fs in outer.items()}
    if len(ids)<max(18,3*a.folds) or any(len(t)<max(12,2*a.audit_inner_folds) or len(e)<1 for fs in sub.values() for t,e in fs):raise ValueError('Too few carbonyl-positive valid groups in inherited folds; cannot support nested evaluation.')
    Y=y[ids];oo=O[ids];s=S[ids];cc=C[ids]
    fm,fp,fb,fd=evaluate(up,A,d,Y,sub,lambda t,e,se,di:feat_build(up,A,s,cc,oo,t,e,a,se,di),a,'observables')
    errors={k:{m:np.zeros((len(sub),len(ids),4)) for m in ('Ridge','KRR')} for k in SOURCES};den=np.zeros((len(sub),len(ids),4));transfer_preds={k:{m:np.zeros_like(den) for m in ('Ridge','KRR')} for k in SOURCES}
    for si,e,z in fd:
        den[si,e]=(oo[e]-z['mean'])**2
        for k in SOURCES:
            for m,p in z['predict'][k].items():errors[k][m][si,e]=(oo[e]-p)**2;transfer_preds[k][m][si,e]=p
    transfer={k:{} for k in SOURCES};dr=draws(len(ids),a)
    for k in SOURCES:
        for m,er in errors[k].items():
            sku=1-er.sum(1)/np.maximum(EPS,den.sum(1));boots=1-np.einsum('sno,bn->sbo',er,dr)/np.maximum(EPS,np.einsum('sno,bn->sbo',den,dr));transfer[k][m]={'skill':sku.mean(0),'lo95':np.quantile(boots.mean(0),.025,axis=0),'hi95':np.quantile(boots.mean(0),.975,axis=0),'MAE':abs(transfer_preds[k][m]-oo).mean((0,1)),'per_seed_skill':sku}
    # For validity, constant outcome columns are explicitly marked not estimable.
    for k in SOURCES:
        for m in ('Ridge','KRR'):
            for fld in ('skill','lo95','hi95'):
                transfer[k][m][fld]=np.where(den.sum((0,1))>EPS,transfer[k][m][fld],np.nan)
    feat_pairs=[(k+'+Res vs '+k,k+'+Res',k) for k in SOURCES]+[(k+'+Obs vs '+k,k+'+Obs',k) for k in SOURCES]+[('CS+Res '+n,'CS+Res_'+n,'CS') for n in OBS]+[('CS+Obs '+n,'CS+Obs_'+n,'CS') for n in OBS]
    fg=compare(A,fp,Y,fb,a,feat_pairs)
    win=windows(grid,a);am,ap,ab,ad=evaluate(up,A,d,y,outer,lambda t,e,se,di:ablation_build(up,A,b,c,d,S,F,C,t,e,a,win),a,'ablation')
    # Positive delta means deleting a band worsens prediction. All models are independently tuned.
    pairs=[(prefix+'/'+k,prefix+'/Full',prefix+'/'+k) for prefix in ('F','CS+PF') for k in win]
    ag=compare(A,ap,y,ab,a,pairs);agpos=compare(A,ap,y,ab,a,pairs,eligible)
    inc=compare(A,ap,y,ab,a,[(k,'CS+PF/'+k,'CS') for k in ('Full',*win)])
    ctr=[k for k in win if k.startswith('Random')];contrast={}
    for m in MODELS:
        contrast[m]={}
        for prefix in ('F','CS+PF'):
            et=(ap[m][prefix+'/Carbonyl']-y)**2;ec=np.mean([(ap[m][prefix+'/'+k]-y)**2 for k in ctr],0);contrast[m][prefix]=A.gain(ec,et,ab,draws(len(y),a))
    # Descriptive raw-input window variability & coverage (not matched for spectral information content).
    bandqc={}
    for k,v in win.items():
        z=F[:,v];var=np.nanvar(z,axis=0);bandqc[k]={'bounds':[grid[v[0]],grid[v[-1]]],'bins':len(v),'finite_fraction':np.isfinite(z).mean(),'mean_variance':np.nanmean(var)}
    density=C[ids,names.index('carbonyl')];corr=[spearmanr(density,oo[:,i]).statistic for i in range(4)]
    return dict(observables={'names':OBS,'group_ids':groups[ids],'values':oo,'carbonyl_descriptor':density,'spearman_carbonyl':corr,'qc':qc,'transfer':transfer,'property':fm,'conditional_gains':fg,'OOF_prediction':{m:{k:fp[m][k] for k in ('CS','CS+Obs','CS+Res','Obs','Pred_CS','Res_CS')} for m in MODELS}},ablation={'property':am,'deletion_loss':ag,'deletion_loss_carbonyl_positive':agpos,'private_increment':inc,'carbonyl_vs_mean_random_loss':contrast,'windows':bandqc,'OOF_prediction':{m:{k:ap[m][k] for k in ('CS','F/Full','F/Carbonyl','CS+PF/Full','CS+PF/Carbonyl')} for m in MODELS}},checks={'group_isolation':True,'complete_oof':True,'inner_refit':True,'max_reconstruction_error':max(z for _,_,z in ad),'carbonyl_group_count':len(ids),'cohort_count':len(y)})

def plot(r,a,path):
    o=r['observables'];ab=r['ablation'];q=o['qc'];fig,ax=plt.subplots(3,4,figsize=(21,13),layout='constrained');ax=ax.ravel();fig.suptitle(STAGE.replace('_',' '),fontsize=17,fontweight='bold')
    def heat(a0,rows,cols,mat,title,cmap='RdBu_r',lim=None):
        kw={} if lim is None else {'vmin':lim[0],'vmax':lim[1]};im=a0.imshow(mat,aspect='auto',cmap=cmap,**kw);a0.set_xticks(range(len(cols)),cols,rotation=35,ha='right');a0.set_yticks(range(len(rows)),rows);a0.set_title(title,loc='left',fontweight='bold');fig.colorbar(im,ax=a0,shrink=.75)
        for i in range(len(rows)):
            for j in range(len(cols)):a0.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=8)
    ax[0].bar(['All','C=O present','Valid C=O'],[r['checks']['cohort_count'],q['positive_groups'],q['eligible_groups']],color=COL);ax[0].set_title('a  Cohort and spectral support',loc='left',fontweight='bold');ax[0].set_ylabel('Structure groups')
    ax[1].plot(q['window_grid'],q['mean_positive_profile'],color=COL[1]);ax[1].invert_xaxis();ax[1].set_title('b  Mean baseline-corrected band',loc='left',fontweight='bold');ax[1].set_xlabel('Wavenumber (cm$^{-1}$)');ax[1].set_ylabel('Processed intensity')
    vals=np.asarray(o['values']);std=(vals-vals.mean(0))/np.where(vals.std(0)>EPS,vals.std(0),1);ax[2].boxplot(std,showfliers=True);ax[2].set_xticks(range(1,5),['Area','Center','Width','Skew']);ax[2].set_title('c  Band observables (z-score)',loc='left',fontweight='bold')
    rows=[k+' '+m for k in SOURCES for m in ('Ridge','KRR')];v=np.array([o['transfer'][k][m]['skill'] for k in SOURCES for m in ('Ridge','KRR')]);heat(ax[3],rows,['Area','Center','Width','Skew'],v,'d  Held-out band learnability',lim=(-1,1))
    ax[4].bar(range(4),o['spearman_carbonyl'],color=COL[0]);ax[4].axhline(0,color='gray',lw=.8);ax[4].set_xticks(range(4),['Area','Center','Width','Skew']);ax[4].set_ylim(-1,1);ax[4].set_title('e  RDKit carbonyl vs band feature',loc='left',fontweight='bold');ax[4].set_ylabel('Spearman r (descriptive)')
    rows=['Obs','Pred_C','Res_C','Pred_S','Res_S','Pred_CS','Res_CS'];heat(ax[5],rows,MODELS,np.array([[o['property'][m][k]['R2'] for m in MODELS] for k in rows]),'f  Observed / recovered / residual R²',lim=(-.3,.6))
    rows=['C','C+Obs','C+Res','S','S+Obs','S+Res','CS','CS+Obs','CS+Res'];heat(ax[6],rows,MODELS,np.array([[o['property'][m][k]['R2'] for m in MODELS] for k in rows]),'g  Conditional band property R²',lim=(-.3,.6))
    rows=['CS+Obs '+n for n in OBS]+['CS+Res '+n for n in OBS];heat(ax[7],rows,MODELS,np.array([[o['conditional_gains'][m][k]['mean'] for m in MODELS] for k in rows]),'h  Individual feature increment',lim=(-.12,.12))
    keys=['Full',*ab['windows']];x=np.arange(len(keys));
    for i,m in enumerate(MODELS):ax[8].plot(x,[ab['property'][m]['CS+PF/'+k]['R2'] for k in keys],marker='o',label=m,color=COL[i]);ax[8].axhline(ab['property'][m]['CS']['R2'],color=COL[i],ls=':',alpha=.6)
    ax[8].set_xticks(x,keys,rotation=35,ha='right');ax[8].set_title('i  Refit private after deleting bands',loc='left',fontweight='bold');ax[8].set_ylabel('Grouped OOF R²');ax[8].legend(fontsize=8)
    for i,m in enumerate(MODELS):
        for j,k in enumerate(ab['windows']):
            z=ab['deletion_loss'][m]['CS+PF/'+k];p=j+(i-1)*.19;ax[9].errorbar(z['mean'],p,xerr=[[max(0,z['mean']-z['lo95'])],[max(0,z['hi95']-z['mean'])]],fmt='o',color=COL[i],label=m if j==0 else None,ms=4)
    ax[9].axvline(0,color='gray');ax[9].set_yticks(range(len(ab['windows'])),list(ab['windows']));ax[9].invert_yaxis();ax[9].set_title('j  Deletion loss (paired Δskill)',loc='left',fontweight='bold');ax[9].legend(fontsize=8);ax[9].set_xlabel('Positive = band helps')
    for i,m in enumerate(MODELS):
        for j,k in enumerate(('F','CS+PF')):
            z=ab['carbonyl_vs_mean_random_loss'][m][k];p=j+(i-1)*.19;ax[10].errorbar(z['mean'],p,xerr=[[max(0,z['mean']-z['lo95'])],[max(0,z['hi95']-z['mean'])]],fmt='o',color=COL[i],label=m if j==0 else None)
    ax[10].axvline(0,color='gray');ax[10].set_yticks([0,1],['FTIR','CS+Private F']);ax[10].set_title('k  Carbonyl loss minus random mean',loc='left',fontweight='bold');ax[10].legend(fontsize=8);ax[10].set_xlabel('Paired Δskill')
    ax[11].axis('off');ax[11].set_title('l  Protocol / limits',loc='left',fontweight='bold');ax[11].text(0,.96,f"Full groups: {r['checks']['cohort_count']} | positive valid: {q['eligible_groups']}\n{len(a.seeds)} × {a.folds} outer; inner {a.audit_inner_folds}\n10d: {r['reference_10d']['status']}\nBand: 1600–1800 cm⁻¹; polarity: {a.band_polarity}\nEndpoint baseline; positive area and moments\nEqual item weight; no peak fitting\nFeature residual: cross-fitted {a.residual_translator}\nMask raw bins BEFORE PCA / GCCA / CCA\nSame group partitions; random window seed {a.window_seed}\nReconstruction error {r['checks']['max_reconstruction_error']:.2e}\nCI fixed OOF, exploratory, unadjusted\nNot a causal vibrational attribution",va='top',fontsize=10,linespacing=1.5)
    fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    here=Path(__file__).resolve().parent;p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--primary-rank',type=int,default=4);p.add_argument('--cca-reg10',type=float,default=.25);p.add_argument('--audit-inner-folds',type=int,default=3);p.add_argument('--map-alpha',type=float,default=.1);p.add_argument('--map-gamma',type=float,default=1.);p.add_argument('--cat-iterations-scale',type=float,default=1.);p.add_argument('--grid-step',type=float,default=5.);p.add_argument('--spectral-view',choices=['raw','normalized'],default='raw');p.add_argument('--band-polarity',choices=['up','down'],default='up');p.add_argument('--residual-translator',choices=['KRR','Ridge'],default='KRR');p.add_argument('--band-controls',type=int,default=4);p.add_argument('--window-seed',type=int,default=190611);p.add_argument('--reference-10d');p.add_argument('--allow-unmatched-reference',action='store_true');p.add_argument('--upstream-dir');extra,rest=p.parse_known_args()
    if '--self-test' in rest:
        pa=argparse.ArgumentParser(parents=[p]);pa.add_argument('--self-test',action='store_true');pa.add_argument('--root');pa.add_argument('--output-dir');pa.add_argument('--seeds',nargs='+',type=int,default=[40]);pa.add_argument('--folds',type=int,default=3);pa.add_argument('--threads',type=int,default=2);pa.add_argument('--bootstrap',type=int,default=100);pa.add_argument('--dpi',type=int,default=110);pa.add_argument('--poly-dim',type=int,default=32);pa.add_argument('--ftir-dim',type=int,default=24);pa.add_argument('--target',default='CO2');pa.add_argument('--device',default='cpu');a=pa.parse_args()
    else:
        ud=Path(extra.upstream_dir).resolve() if extra.upstream_dir else here;sys.argv=[sys.argv[0],*rest];u=load(ud/'4_latent_7a_task_specific_latent_sensitivity.py','up7a10e');a=u.parse();vars(a).update(vars(extra))
    if not (a.primary_rank>0 and min(a.cca_reg10,a.map_alpha,a.map_gamma,a.cat_iterations_scale)>0 and a.audit_inner_folds>=2 and a.band_controls>=1 and a.grid_step==5 and a.target=='CO2'):raise ValueError('Invalid config; 5 cm^-1 grid required for equal-width ablation.')
    root=Path(a.root).resolve() if a.root else here;ud=Path(a.upstream_dir).resolve() if a.upstream_dir else root
    up=load(ud/'4_latent_9a_shared_private_descriptor_extraction.py','up9a10e');A=load(ud/'4_latent_10a_full_private_property_utility_audit.py','up10a10e');b10=load(ud/'4_latent_10b_property_relevant_private_direction_extraction.py','up10b10e');c10=load(ud/'4_latent_10c_trimodal_learnability_property_attribution.py','up10c10e');d10=load(ud/'4_latent_10d_model_comparison_spectral_mapping.py','up10d10e')
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_10e_self_test_outputs' if a.self_test else '4_latent_10e_outputs');out.mkdir(parents=True,exist_ok=True);hashes={};ref={'status':'synthetic' if a.self_test else 'missing'};prev=None
    with threadpool_limits(limits=a.threads):
        if a.self_test:
            rng=np.random.default_rng(19);n=111;h,cf,cs,sf,pc,ps,pf=[rng.normal(size=(n,4)) for _ in range(7)];grid=np.arange(600.,3601.,5.)
            def view(*v,dim=20):return np.column_stack(v)@rng.normal(size=(sum(x.shape[1] for x in v),dim))+.15*rng.normal(size=(n,dim))
            C=view(h,cf,cs,pc,dim=35);C[:,0]=np.where(np.arange(n)%5!=0,np.exp(.2*h[:,0]),0.);S=view(h,cs,sf,ps,dim=48);F=.08*view(h,cf,sf,pf,dim=len(grid));groups=np.arange(n);ids=groups.copy();items=rg=np.repeat(groups,2);M=np.repeat(F,2,axis=0)+rng.normal(0,.03,(2*n,len(grid)));cent=np.repeat(1730+8*pf[:,0],2);amp=np.repeat(C[:,0]+.25,2);M+=amp[:,None]*np.exp(-.5*((grid-cent[:,None])/18.)**2);F=M.reshape(n,2,-1).mean(1);O,eligible,qc=make_observables(M,grid,items,rg,groups,C[:,0]>0,1 if a.band_polarity=='up' else -1);y=.6*h[:,0]+1.1*pf[:,0]+.8*pc[:,0]*pf[:,1]+.15*rng.normal(size=n);outer={s:d10.folds(n,a.folds,s) for s in a.seeds};source={'synthetic':True};cov={'common_groups':n,'common_items':n,'common_item_ids':ids.tolist()};names=['carbonyl']+[f'C{i}' for i in range(34)]
        else:
            d8=load(ud/'4_latent_8d_spectral_provenance_heterogeneity_audit.py','up8d10e');b=load(ud/'4_latent_4b_paper_benchmark_reassessment.py','up4b10e');pr=load(ud/'4_latent_5a_chemical_latent_probing.py','up5a10e');ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';ap=ap if ap.exists() or a.audit_json else root/ap.name;a.audit_json=str(ap);a.skip_historical=True
            d,_,source=b.read(a,root);X,_=pr.read_descriptors(ap,d.ids);Y,lsrc=u.read_labels(d,source,a);common,cov=u.coverage(d,Y,a.gases);source['label_source']=lsrc;ids=d.ids[common];ig=d.groups[common];groups=np.unique(ig);rr=np.flatnonzero(np.isin(d.items,ids));rg=d.rg[rr];items=d.items[rr];raw=[d.raw[i] for i in rr];names=list(pr.NAMES)
            def agg(x):return np.stack([np.asarray(x)[ig==k].mean(0) for k in groups])
            C=agg(X[common]);S=agg(d.emb[common]);y=agg(d.y[common]);grid=np.linspace(600,3600,601);grid=np.unique(np.r_[grid,[v for q in d8.BANDS.values() for v in q]]);M,N,_=d8.raw_grid(raw,grid);M=M if a.spectral_view=='raw' else N;F=d8.group_items(M,items,rg,groups)
            carbon=X[common,names.index('carbonyl')];positive=np.array([np.isfinite(carbon[ig==k]).all() and (carbon[ig==k]>EPS).all() for k in groups]);O,eligible,qc=make_observables(M,grid,items,rg,groups,positive,1 if a.band_polarity=='up' else -1)
            outer={};idx={k:i for i,k in enumerate(groups)}
            for seed in a.seeds:
                H=hashlib.sha256();outer[seed]=[]
                for tr,te in b.splits(d.rg[rr],seed,a.folds):
                    H.update(np.asarray(rr[te],dtype='<i8').tobytes());gt=np.unique(rg[tr]);ge=np.unique(rg[te]);assert not set(gt)&set(ge);outer[seed].append((np.array([idx[k] for k in gt]),np.array([idx[k] for k in ge])))
                hashes[str(seed)]=H.hexdigest()
            rp=Path(a.reference_10d).resolve() if a.reference_10d else root/'4_latent_10d_outputs'/'4_latent_10d_model_comparison_spectral_mapping.json';rp=rp if rp.is_file() or a.reference_10d else root/rp.name;ref['path']=str(rp)
            if rp.is_file():
                rawref=rp.read_bytes();prev=json.loads(rawref);checks={'partition_hashes':prev.get('partition_hashes')==hashes,'items':prev.get('coverage',{}).get('common_item_ids')==ids.tolist(),'groups':prev.get('group_ids')==groups.tolist(),'concept_names':prev.get('concept_names')==names,'label_hash':prev.get('source',{}).get('label_source',{}).get('sha256')==lsrc.get('sha256'),'spectral_grid':np.array_equal(prev.get('spectral_grid'),grid),'target_values':len(prev.get('CO2_log10_reference',[]))==len(y) and np.allclose(prev.get('CO2_log10_reference',[]),np.asarray(y).reshape(-1),atol=1e-12)};checks.update({k:bool(source.get(k)) and prev.get('source',{}).get(k)==source.get(k) for k in ('audit_sha256','checkpoint_sha256')});checks.update({k:prev.get('config',{}).get(k)==getattr(a,k) for k in ('spectral_view','grid_step','poly_dim','ftir_dim','primary_rank','cca_reg10','audit_inner_folds','seeds','folds','gases','cat_iterations_scale')});ref.update(status='matched' if all(checks.values()) else 'MISMATCH',checks=checks,sha256=hashlib.sha256(rawref).hexdigest())
            if ref['status']!='matched' and not a.allow_unmatched_reference:raise ValueError(f'10d reference mismatch: {ref}. --allow-unmatched-reference for exploratory runs only.')
            if len(groups)<max(a.min_common_groups,3*a.folds):raise ValueError('Insufficient trusted groups')
        y=np.asarray(y,float).reshape(-1);assert len(y)==len(S)==len(F)==len(C)==len(groups) and np.isfinite(y).all() and np.var(y)>EPS
        print(f'[10e] groups={len(groups)}; positive valid={int(eligible.sum())}; positive structure={qc["positive_groups"]}',flush=True)
        r=run(up,A,b10,c10,d10,S,F,C,y,groups,outer,names,grid,O,eligible,qc,a)
        if ref['status']=='matched':
            links={'C':'C','CS':'C+S','F/Full':'F','PF/Full':'P_F','CS+PF/Full':'base_F+P_F','CS+F/Full':'C+S+F'};ref['baseline_comparison']={m:{k:{'10d_R2':prev['property'][m][v]['R2'],'10e_R2':r['ablation']['property'][m][k]['R2'],'delta':r['ablation']['property'][m][k]['R2']-prev['property'][m][v]['R2']} for k,v in links.items()} for m in MODELS}
        r.update(stage=STAGE,revision='v1.0',config=vars(a),source=source,coverage=cov,group_ids=groups,CO2_log10_reference=y,partition_hashes=hashes,reference_10d=ref,concept_names=names,spectral_grid=grid,protocol={'cohort':'Observables only on groups whose every matched item has positive RDKit carbonyl count/density and at least one full-window spectrum with nonzero positive area and defined width/skewness; independent of CO2 labels. Equal item weight per group among valid spectra. Full-cohort ablation preserves 10d splits; positive-subset deletion scores are evaluation slices of full-trained models, not independent positive-only fits.','band':'1600–1800 cm^-1; linear endpoint baseline; clip oriented intensity to nonnegative; trapezoid area divided by width; first moment, RMS width, standardized third central moment. Default positive-up convention follows 8d; source ordinate units and absorbance/transmittance not independently verified. --band-polarity down is a sensitivity option, not automatically chosen. Composite window includes non-carbonyl modes; not fitted individual peaks. Mean band shape uses valid eligible groups only.','transfer':'Fixed Ridge and centered RBF-KRR maps from training-only C, S and C+S to measured moments, same alpha/gamma as 10d. Held-out per-feature skill vs training mean. Property decomposition uses KRR by default, train predicted moments strictly cross-fitted including structure preprocessing; test predicted from full fit train; residual observed minus predicted. No property labels in these translators. Low skill can reflect limited model/measurement quality, not unique information.','property':'Ridge, KRR, CatBoost, identical nested grids as 10d, inner SSE. All feature transforms and residual cross-fitting refit inside inner folds. Predicted features derive from structure, cannot be claimed to add new input information. Fixed OOF group bootstrap unadjusted exploratory confidence intervals. CO2 log10 Barrer.','ablation':'Delete complete input grid columns before spectral imputation, PCA, triple GCCA and pair rCCA; use exact 10d geometry. Refit models and retune individually. Random controls same 200 cm^-1 width and number of bins, sampled greedily without overlap by fixed seed outside carbonyl and fingerprint; not matched in variance, coverage or chemical content. Fingerprint separate control. Positive deletion loss indicates greater prediction error after removing band. Carbonyl vs random contrast positive means carbonyl deletion hurts more than mean control deletion. Cannot isolate direct causal contribution or distinguish correlated neighboring information.','limits':'Nominal polymer matched spectra and permeability rather than same specimens. Sample conditions unavailable. No external validation or multiple testing correction. Single fixed-rank geometric private is not statistical independence. No interpretation as bond-specific causal effect. Nonlinear predictors compared for utility, no nonlinear coefficient backprojection.'})
        payload=json.dumps(up.compact(r),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8');js=out/(STAGE+'.json');png=out/(STAGE+'.png')
        if len(payload)>=10_000_000:raise RuntimeError('JSON exceeds 10 MB hard cap')
        tmp=js.with_suffix('.json.tmp');tmp.write_bytes(payload);tmp.replace(js);plot(r,a,png);print(f'[saved] {js} ({len(payload)/1e6:.3f} MB) | {png}',flush=True)
if __name__=='__main__':main()
