#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""19g: interpretation of frozen 19f linear-FTIR / RBF-Chain KRR.
Same 14f manifest, no property-model hyperparameter search. A/B anchors are
post-selected historical models, not independent validation. One PNG + JSON.
Dependencies: original 19a, 19b, 19f scripts and their existing data dependencies.
"""
from __future__ import annotations
import argparse, json, sys, time, importlib.util
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

NAME='4_latent_19g_kernel_latent_space_interpretation'
MODELS={'A':(.05,10,'Independent/LR/0.05/10'),'B':(.1,30,'Independent/LR/0.1/30')}
WINDOWS={'860-920':(860,920),'1120-1200':(1120,1200),'1740-1800':(1740,1800),'2200-2280':(2200,2280),'2800-3000':(2800,3000),'3200-3400':(3200,3400)}
DIMS=[2,4,8,16,24,32,48,64,80]
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dpi',type=int,default=600);p.add_argument('--self-test',action='store_true');p.add_argument('--skip-single-feature',action='store_true')
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_')
    for k in ('input-dir','reference-script','reference-14e','reference-14f','manifest','reference-16a','reference-17e','reference-18c','reference-19a','reference-19b','reference-19c','reference-19f','reference-19f-json','checkpoint','embedding-npz','polymer-embeddings','out-dir'):p.add_argument('--'+k)
    a=p.parse_args();a.allow_no_manifest=False
    if a.self_test:a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.bootstrap=100
    if min(a.threads,a.bootstrap,a.dpi)<1 or min(a.outer_folds,a.inner_folds)<2 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid settings')
    return a

def imp(p,name):
    p=Path(p).resolve();s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m,p

def center(K,J):
    mu=K.mean(0);g=mu.mean();return K-K.mean(1)[:,None]-mu[None,:]+g,J-J.mean(1)[:,None]-mu[None,:]+g

def eig(K):
    s,U=np.linalg.eigh((K+K.T)*.5);j=np.argsort(s)[::-1];s=s[j];U=U[:,j];keep=s>max(1e-10,1e-12*max(s[0],0));return s[keep],U[:,keep]

def coef(K,y,alpha):
    s,U=np.linalg.eigh((K+K.T)*.5);return U@((U.T@(y-y.mean()))/(np.maximum(s,0)+alpha))

def pred(pair,y,alpha):
    K,J=pair;return y.mean()+J@solve((K+K.T)*.5+alpha*np.eye(len(K)),y-y.mean(),assume_a='pos',check_finite=False)

def rbf(D,E,gamma):return center(np.exp(-gamma*D),np.exp(-gamma*E))

def r2(y,p):return float(1-np.mean((p-y)**2)/np.var(y))

def alignment(K,L):
    den=np.linalg.norm(K)*np.linalg.norm(L);return float(np.sum(K*L)/den) if den>1e-12 else None

def paircorr(K,L):
    i=np.triu_indices(len(K),1);x=rankdata(K[i]);y=rankdata(L[i]);return float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else None

def latent(pair,y,alpha):
    K,J=pair;s,U=eig(K);proj=J@U;v=U.T@(y-y.mean());pr={};energy=[];target=[]
    for k in DIMS:
        kk=min(k,len(s));pr[str(k)]=y.mean()+proj[:,:kk]@(v[:kk]/(s[:kk]+alpha));energy.append(float(s[:kk].sum()/s.sum()) if len(s) else 0.);target.append(float(np.sum(v[:kk]**2)/max(np.sum((y-y.mean())**2),1e-12)))
    pr['All']=y.mean()+proj@(v/(s+alpha));return pr,{'rank':len(s),'variance_cumulative':energy,'train_target_energy_cumulative':target,'eigenvalues':s,'train_target_projection_squared':v**2,'test_coordinates_first24':proj[:,:min(24,len(s))]/np.sqrt(s[:min(24,len(s))]),'coordinate_convention':'fold-specific; eigenvector signs/axes are not aligned across folds'},(s,U,proj)

def translate(pair,F,alpha=.1):
    # Label-free spectral translator: normalize training trace to n, alpha fixed.
    K,J=pair;scale=len(K)/max(np.trace(K),1e-12);mu=F.mean(0);return mu+scale*J@solve(scale*(K+K.T)*.5+alpha*np.eye(len(K)),F-mu,assume_a='pos',check_finite=False)

def kp_pair(e,k):
    s,U,J=e;k=min(k,len(s));return (U[:,:k]*s[:k])@U[:,:k].T,J[:,:k]@U[:,:k].T

def spectral_r2(Y,P):
    out=[]
    for p in P:
        ok=np.isfinite(Y);count=ok.sum(0);mu=np.divide(np.where(ok,Y,0).sum(0),count,out=np.zeros(Y.shape[1]),where=count>0);den=np.where(ok,(Y-mu)**2,0).sum(0);num=np.where(ok,(Y-p)**2,0).sum(0);out.append(np.divide(den-num,den,out=np.full(Y.shape[1],np.nan),where=(den>1e-12)&(count>2)))
    v=np.array(out);n=np.isfinite(v).sum(0);return np.divide(np.nansum(v,axis=0),n,out=np.full(Y.shape[1],np.nan),where=n>0)

def runs(grid,r,threshold=.3):
    idx=np.where(np.isfinite(r)&(r>=threshold))[0];blocks=np.split(idx,np.where(np.diff(idx)!=1)[0]+1);return [[float(grid[b].min()),float(grid[b].max()),len(b)] for b in blocks if len(b)>=3]

def boot(y,p,q,ids,idx,dv):
    e=(q-y)**2-(p-y)**2;v=e.mean(0);z=v[idx].mean(1)/dv;keep=ids!='193';return {'delta_R2':float(v.mean()/np.var(y)),'CI95':np.nanpercentile(z,[2.5,97.5]),'positive_seeds':int((e.mean(1)>0).sum()),'improved_items':int((v>0).sum()),'delta_R2_excluding_193_metric_only':float(v[keep].mean()/np.var(y[keep])) if np.var(y[keep])>0 else None}

def run(m,b,f,folds,d,X,a):
    ids=np.asarray(d['ids'],str);y=np.asarray(d['y']);grid=np.asarray(d['grid']);ns=len(a.seeds);n=len(y);P={};T={};parts={};records=[];co={k:[] for k in MODELS};gr={k:[] for k in MODELS};grad_items={k:[] for k in MODELS};single={};groups=m.groups();selected=np.sort(np.r_[groups['N3'],groups['N5']]);gdict={k:np.intersect1d(v,selected) for k,v in groups.items() if k!='N1'}
    for length in ['N3','N5']:
        for fam in ['Geometry','Topology']:gdict[length+' '+fam]=np.intersect1d(groups[length],groups[fam])
    for name in ['Mean','SD']:
        gdict[name]=np.array([i for i in selected if m.CN[i].endswith('_'+name.lower())],int)
    gdict={k:v for k,v in gdict.items() if len(v)}
    mf={(int(r['seed']),int(r['fold'])):sorted(map(str,r['test_items'])) for r in d['manifest']['outer_folds']} if d.get('manifest') else None
    def save(dst,k,si,te,v,tail=()):
        z=dst.setdefault(k,np.full((ns,n)+tail,np.nan));assert not np.isfinite(z[si,te]).any() and np.isfinite(v).all(),k;z[si,te]=v
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(n,int)
        for fi,(tr,te) in enumerate(folds(d,seed,a.outer_folds)):
            tr=np.asarray(tr,int);te=np.asarray(te,int);b.checksplit(tr,te,np.arange(n));seen[te]+=1
            if mf is not None and mf.get((seed,fi))!=sorted(ids[te].tolist()):raise ValueError('14f fold mismatch')
            print(f'[19g] seed={seed} fold={fi+1}/{a.outer_folds}',flush=True)
            F,H,FM,FN,ix=m.prep(X['FTIR'],tr,te);g=grid[ix];j=(g>=1120)&(g<=1200);k=(g>=3200)&(g<=3400);assert j.any() and k.any();w=np.ones(len(ix));w[j]=8;w[k]=4
            K0=b.gram(np.c_[F[:,~(j|k)],FM],np.c_[H[:,~(j|k)],FN]);K1=b.gram(F[:,j],H[:,j]);K2=b.gram(F[:,k],H[:,k]);KF=b.plus(K0,b.scale(K1,8),b.scale(K2,4));Fmask=b.gram(FM,FN)
            A,Z,M,N,cix=m.prep(X['Chain'],tr,te);z=np.isin(cix,selected);A,Z,cix=A[:,z],Z[:,z],cix[z];assert len(cix)>0
            CL=b.gram(A,Z);CM=b.gram(M,N);D=cdist(A,A,'sqeuclidean');E=cdist(Z,A,'sqeuclidean');dd=D[np.triu_indices(len(A),1)];dd=dd[dd>1e-12];assert len(dd)>0;gamma=1/np.median(dd);R=rbf(D,E,gamma);s=np.trace(CL[0])/np.trace(R[0]);CR=b.scale(R,s);KC=b.plus(CR,CM);t=np.trace(KF[0])/np.trace(KC[0]);
            old=b.plus(f.mixed(b,A,Z,CL,1,1),CM)
            if not all(np.allclose(x,v,atol=1e-8,rtol=1e-10) for x,v in zip(old,KC)):raise ValueError('19f kernel mismatch')
            # Train-only raw spectral target imputation; target values are never CO2 labels.
            Y=X['FTIR'];Ytr=Y[tr].copy();med=np.nanmedian(np.where(np.isfinite(Ytr),Ytr,np.nan),axis=0);med=np.where(np.isfinite(med),med,0);Ytr=np.where(np.isfinite(Ytr),Ytr,med)
            for label,q in [('Chain linear numeric',CL),('Chain RBF numeric',CR),('Chain mask',CM)]:save(T,label,si,te,translate(q,Ytr), (len(grid),))
            r={'seed':seed,'fold':fi,'test_items':ids[te].tolist(),'train_items':ids[tr].tolist(),'gamma':float(gamma),'chain_rbf_scale':float(s),'chain_to_ftir_scale':float(t),'effective_FTIR':len(ix),'effective_Chain':len(cix),'chain_mask_dim':M.shape[1],'FTIR_mask_dim':FM.shape[1],'CKA_FTIR_Chain_numeric':alignment(KF[0],CR[0]),'rank_similarity_FTIR_Chain':paircorr(KF[0],CR[0]),'models':{}}
            yt=y[tr];yy=np.outer(yt-yt.mean(),yt-yt.mean())
            for model,(cw,al,_) in MODELS.items():
                full=b.plus(KF,b.scale(KC,cw*t));p=b.dual(*full,yt,[al])[al];aa=coef(full[0],yt,al);assert np.allclose(p,yt.mean()+full[1]@aa,atol=1e-8);save(P,model+'/Full',si,te,p)
                for label,q in [('FTIR only',KF),('Mask only addition',b.plus(KF,b.scale(CM,cw*t))),('Numeric only addition',b.plus(KF,b.scale(CR,cw*t))),('Chain only',b.scale(KC,cw*t)),('Linear Chain',b.plus(KF,b.scale(b.plus(CL,CM),cw*t)))]:save(P,model+'/'+label,si,te,pred(q,yt,al))
                cf=KF[1]@aa;cc=cw*t*CR[1]@aa;cm=cw*t*CM[1]@aa;assert np.allclose(p,yt.mean()+cf+cc+cm,atol=1e-8)
                save(parts,model,si,te,np.c_[np.repeat(yt.mean(),len(te)),cf,cc,cm],(4,))
                # Actual coefficient for one standardized FTIR intensity unit. Mask excluded.
                v=np.full(len(grid),np.nan);v[ix]=w*((F-F.mean(0)).T@aa);co[model].append(v)
                # Exact derivative of centered test kernel; fixed train fit & masks.
                Q=np.exp(-gamma*E);ac=aa-aa.mean();V=Q*ac[None,:];der=2*gamma*s*t*cw*(V@A-Z*V.sum(1)[:,None]);valid=np.isfinite(X['Chain'][te][:,cix])&(np.abs(Z)<50-1e-10);der=np.where(valid,der,np.nan)
                # Finite-difference check of the analytic derivative at an observed held-out point.
                if valid.any():
                    ii,jj=np.argwhere(valid)[0];step=1e-5;zp=Z[ii:ii+1].copy();zm=zp.copy();zp[0,jj]+=step;zm[0,jj]-=step
                    Rplus=rbf(D,cdist(zp,A,'sqeuclidean'),gamma)[1];Rminus=rbf(D,cdist(zm,A,'sqeuclidean'),gamma)[1];fd=float((cw*t*s*(Rplus-Rminus)@aa).item()/(2*step));err=abs(fd-der[ii,jj])
                    if err>1e-6+1e-4*abs(fd):raise ValueError('Analytic Chain gradient finite-difference mismatch')
                else:err=None
                gvec=np.full(X['Chain'].shape[1],np.nan);cnt=np.isfinite(der).sum(0);gvec[cix]=np.divide(np.nansum(np.abs(der),0),cnt,out=np.full(len(cix),np.nan),where=cnt>0);gr[model].append(gvec)
                itemgrad=np.full((len(te),X['Chain'].shape[1]),np.nan);itemgrad[:,cix]=der;grad_items[model].append((si,te,itemgrad))
                # Fixed-scale refitted ablations: freeze the original gamma and both trace factors.
                for name,(lo,hi) in WINDOWS.items():
                    jj=(g>=lo)&(g<=hi);drop=b.gram(F[:,jj]*np.sqrt(w[jj]),H[:,jj]*np.sqrt(w[jj]));q=b.plus(full,b.scale(drop,-1));save(P,model+'/FTIR drop/'+name,si,te,pred(q,yt,al))
                    if name in ['1120-1200','3200-3400']:
                        down=b.gram(F[:,jj]*np.sqrt(w[jj]-1),H[:,jj]*np.sqrt(w[jj]-1));save(P,model+'/FTIR deweight/'+name,si,te,pred(b.plus(full,b.scale(down,-1)),yt,al))
                for name,inds in gdict.items():
                    jj=np.isin(cix,inds);DA=cdist(A[:,~jj],A[:,~jj],'sqeuclidean');EA=cdist(Z[:,~jj],A[:,~jj],'sqeuclidean');q=b.plus(KF,b.scale(b.plus(b.scale(rbf(DA,EA,gamma),s),CM),cw*t));save(P,model+'/Chain drop/'+name,si,te,pred(q,yt,al))
                # One feature at a time: only A, descriptive, fixed scales and mask retained.
                if model=='A' and not a.skip_single_feature:
                    for col,ind in enumerate(cix):
                        DA=np.maximum(D-(A[:,col,None]-A[None,:,col])**2,0);EA=np.maximum(E-(Z[:,col,None]-A[None,:,col])**2,0);q=b.plus(KF,b.scale(b.plus(b.scale(rbf(DA,EA,gamma),s),CM),cw*t));save(single,str(ind),si,te,pred(q,yt,al))
                meta={}
                for label,q in [('FTIR',KF),('Chain',b.scale(KC,cw*t)),('Fused',full)]:
                    pp,ev,ee=latent(q,yt,al);meta[label]=ev;meta[label]['target_CKA_train']=alignment(q[0],yy)
                    for kk,vv in pp.items():save(P,model+'/KPCA/'+label+'/'+kk,si,te,vv)
                    if label=='Fused':
                        assert np.allclose(pp['All'],p,atol=1e-7);save(T,model+' fused KPCA24 self reconstruction',si,te,translate(kp_pair(ee,24),Ytr),(len(grid),))
                    if label=='FTIR' and model=='A':save(T,'FTIR KPCA24 self reconstruction',si,te,translate(kp_pair(ee,24),Ytr),(len(grid),))
                meta['gradient_finite_difference_abs_error']=err;r['models'][model]=meta
            records.append(r)
        assert np.all(seen==1)
    # For filtered single-feature columns, a missing entry means the original model was unchanged.
    for key,z in single.items():single[key]=np.where(np.isfinite(z),z,P['A/Full'])
    for dst in (P,T,parts,single):assert all(np.isfinite(v).all() for v in dst.values())
    return P,T,parts,records,co,gr,grad_items,single,gdict

def audit(m,d,a,root,P,rec,src,paths):
    if a.self_test:return {'status':'synthetic only'}
    path=Path(a.reference_19f_json or root/'4_latent_19f_outputs'/'4_latent_19f_focused_kernel_refinement.json');j=json.loads(path.read_text(encoding='utf-8-sig'))
    if j['experiment']!='4_latent_19f_focused_kernel_refinement' or j['target']!=a.target or j['cohort']['Item']!=d['ids'].tolist() or not np.allclose(j['cohort']['actual_log10'],d['y'],atol=1e-7,rtol=0):raise ValueError('19f cohort mismatch')
    for key in ['Dataset_sha256','graphs_sha256','manifest_sha256']:
        if j['source'][key]!=d['source'][key]:raise ValueError('19f source mismatch: '+key)
    for key in ['seeds','outer_folds','inner_folds','preprocess']:
        if j['parameters'][key]!=getattr(a,key):raise ValueError('19f protocol mismatch: '+key)
    if j['reference_18c_17e']['sha256']!=src['sha256']:raise ValueError('17e cache mismatch')
    for key in ['19a','19b']:
        if j['reference_scripts'][key]['sha256']!=m.sha(paths[key]):raise ValueError('Helper changed: '+key)
    old={(r['seed'],r['fold']):r for r in j['outer_folds']};err={}
    for r in rec:
        q=old[r['seed'],r['fold']];assert sorted(q['test_items'])==sorted(r['test_items']) and sorted(q['train_items'])==sorted(r['train_items'])
    for model,(_,_,key) in MODELS.items():
        e=float(np.max(np.abs(P[model+'/Full']-np.array(j['OOF_predictions'][key]))));err[model]=e
        if e>1e-6:raise ValueError(f'19f reproduction failed: {model} {e}')
    return {'status':'Both frozen 19f OOF predictions reproduced','path':str(path),'sha256':m.sha(path),'max_abs_difference':err}

def stats(x):
    x=np.asarray(x);ok=np.isfinite(x);n=ok.sum(0);mu=np.divide(np.nansum(x,0),n,out=np.full(x.shape[1],np.nan),where=n>0);ab=np.divide(np.nansum(abs(x),0),n,out=np.full(x.shape[1],np.nan),where=n>0);sd=np.sqrt(np.divide(np.nansum((x-mu)**2,0),n,out=np.full(x.shape[1],np.nan),where=n>0));pos=(x>0).sum(0);neg=(x<0).sum(0);sign=np.divide(np.maximum(pos,neg),n,out=np.full(x.shape[1],np.nan),where=n>0);return {'mean':mu,'mean_abs':ab,'sd':sd,'eligible_folds':n,'sign_consistency':sign}

def summarize(d,m,a,P,T,parts,rec,co,gr,grad_items,single,gdict):
    y=d['y'];ids=np.asarray(d['ids'],str);idx=np.random.default_rng(1907).integers(0,len(y),(a.bootstrap,len(y)));dv=np.var(y[idx],axis=1);dv=np.where(dv>1e-12,dv,np.nan);S={};D={}
    for k,p in P.items():
        v=1-np.mean((p-y)**2,axis=1)/np.var(y);keep=ids!='193';S[k]={'mean_R2':float(v.mean()),'seed_R2':v,'RMSE':float(np.sqrt(np.mean((p-y)**2))),'MAE':float(np.mean(abs(p-y))),'R2_excluding_193_metric_only':r2(y[keep],p[:,keep])};mod=k.split('/')[0]
        D[k]=boot(y,P[mod+'/Full'],p,ids,idx,dv) # positive means full outperforms this arm
    ss={k:{'feature':m.CN[int(k)],'R2':r2(y,p),'delta_R2_full_minus_drop':r2(y,P['A/Full'])-r2(y,p)} for k,p in single.items()}
    C={k:stats(v) for k,v in co.items()};G={k:{n:z for n,z in stats(v).items() if n!='sign_consistency'} for k,v in gr.items()};Y=np.asarray(d['Y']);RR={k:spectral_r2(Y,p) for k,p in T.items()};R={k:{'R2_wavenumber':v,'median_R2':float(np.nanmedian(v)),'mean_R2':float(np.nanmean(v)),'recoverable_intervals':runs(d['grid'],v),'window_R2':{name:float(np.nanmean(v[(d['grid']>=lo)&(d['grid']<=hi)])) for name,(lo,hi) in WINDOWS.items()}} for k,v in RR.items()}
    # Per-Item OOF contributions, no alignment of eigenvector coordinates across folds.
    pm={k:{'mean_components':v.mean(0),'component_names':['train_mean','FTIR','Chain_numeric','Chain_mask'],'full_error':np.mean((P[k+'/Full']-y)**2,0),'matched_FTIR_error':np.mean((P[k+'/FTIR only']-y)**2,0),'numeric_beyond_mask':boot(y,P[k+'/Full'],P[k+'/Mask only addition'],ids,idx,dv)} for k,v in parts.items()}
    # Pooled held-out gradients: each observed Item/seed equally weighted, unlike fold summaries.
    local={}
    for k,ls in grad_items.items():
        arr=np.full((len(a.seeds),len(y),len(m.CN)),np.nan)
        for si,te,v in ls:arr[si,te]=v
        with np.errstate(invalid='ignore'):
            valid=np.isfinite(arr);cnt=valid.sum((0,1));absmean=np.divide(np.nansum(abs(arr),(0,1)),cnt,out=np.full(len(m.CN),np.nan),where=cnt>0);item_count=valid.sum(0);item_abs=np.divide(np.nansum(abs(arr),0),item_count,out=np.full((len(y),len(m.CN)),np.nan),where=item_count>0)
        local[k]={'pooled_mean_abs':absmean,'valid_item_seed_count':cnt,'per_item_mean_abs':item_abs}
    # Descriptive overlap between spectral model importance and recoverability.
    g=np.asarray(d['grid']);recovery=RR['Chain RBF numeric'];overlap={}
    for k in MODELS:
        v=C[k]['mean_abs'];valid=np.isfinite(v)&np.isfinite(recovery);top=np.argsort(np.where(valid,v,-np.inf))[-min(50,int(valid.sum())):] if valid.any() else np.array([],int)
        overlap[k]={'spearman_abs_coefficient_vs_chain_RBF_recovery':float(np.corrcoef(rankdata(v[valid]),rankdata(recovery[valid]))[0,1]) if valid.sum()>2 and np.std(v[valid])>0 and np.std(recovery[valid])>0 else None,'top50_indices':top,'top50_fraction_chain_R2_ge_0.3':float(np.mean(recovery[top]>=.3)) if len(top) else None,'windows':{name:{'mean_abs_coefficient':float(np.nanmean(v[(g>=lo)&(g<=hi)])),'mean_chain_recovery_R2':float(np.nanmean(recovery[(g>=lo)&(g<=hi)])),'fraction_recovered_R2_ge_0.3':float(np.mean(recovery[(g>=lo)&(g<=hi)]>=.3))} for name,(lo,hi) in WINDOWS.items()}}
    return S,D,ss,C,G,R,pm,local,overlap

def plot(d,m,a,S,D,ss,C,G,R,pm,local,rec,path):
    plt.rcParams.update({'font.size':8.5,'axes.titlesize':10,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85,'legend.fontsize':7,'xtick.labelsize':8,'ytick.labelsize':8,'figure.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(13.2,12.3),layout='constrained');ax=axs.ravel();grid=np.asarray(d['grid']);ref=S['A/Full']['mean_R2'];colors=COL
    def shade(aa):
        for lo,hi in [(1120,1200),(3200,3400)]:aa.axvspan(lo,hi,color='#308e85',alpha=.10,lw=0)
    def delta(aa,keys,labels,title):
        for i,k in enumerate(keys):
            rr=D[k];v=rr['delta_R2'];lo,hi=rr['CI95'];aa.barh(i,v,color=colors[1] if v>=0 else colors[2],alpha=.85);aa.hlines(i,lo,hi,color='#263b49',lw=.9);aa.plot([lo,hi],[i,i],'|',c='#263b49',ms=4)
        aa.axvline(0,c='#777',lw=.8);aa.set(yticks=range(len(labels)),yticklabels=labels,title=title,xlabel='ΔR² (full − ablated)');aa.invert_yaxis()
    labels=['FTIR only','Mask only addition','Numeric only addition','Linear Chain','Full'];ypos=np.arange(len(labels));
    for i,mod in enumerate(MODELS):ax[0].barh(ypos+(i-.5)*.33,[S[mod+'/'+k]['mean_R2'] for k in labels],height=.32,color=colors[i],label='Model '+mod)
    ax[0].set(yticks=ypos,yticklabels=['FTIR only','FTIR + mask','FTIR + numeric','FTIR + linear Chain','Full LR'],xlabel='Mean OOF R²',title='a | Frozen model and controls');ax[0].invert_yaxis();ax[0].legend();ax[0].axvline(ref,c=colors[3],ls=':',lw=.8)
    for i,mod in enumerate(MODELS):
        v=C[mod]['mean'];ax[1].plot(grid,v,color=colors[i],lw=.9,label='Model '+mod)
        if i==0:ax[1].fill_between(grid,v-C[mod]['sd'],v+C[mod]['sd'],color=colors[i],alpha=.13,lw=0)
    shade(ax[1]);ax[1].axhline(0,c='#777',lw=.7);ax[1].set(title='b | FTIR coefficient backprojection',xlabel='Wavenumber (cm⁻¹)',ylabel='Coefficient / train SD');ax[1].legend()
    ks=['A/FTIR drop/'+k for k in WINDOWS]+['A/FTIR deweight/1120-1200','A/FTIR deweight/3200-3400'];delta(ax[2],ks,list(WINDOWS)+['1120 weight→1','3200 weight→1'],'c | Conditional spectral necessity')
    v=local['A']['pooled_mean_abs'];top=np.argsort(np.nan_to_num(v,nan=-np.inf))[-12:][::-1];top=top[np.isfinite(v[top])];yy=np.arange(len(top));ax[3].barh(yy,v[top],color=colors[2]);ax[3].set(yticks=yy,yticklabels=[m.CN[i].replace('nonlocal_contact_fraction','nonlocal contact').replace('interrepeat','interrep').replace('per_atom','/atom') for i in top],title='d | Chain held-out gradient',xlabel='Mean |∂ prediction / ∂ z|');ax[3].tick_params(axis='y',labelsize=6);ax[3].invert_yaxis()
    groups=['N3','N5','Geometry','Topology','Size','Shape','Backbone angles','Conformer variation','Contacts','Betti numbers','Energy'];ks=['A/Chain drop/'+k for k in groups];delta(ax[4],ks,groups,'e | Conditional Chain necessity');ax[4].tick_params(axis='y',labelsize=7)
    for i,k in enumerate(['FTIR','Chain','Fused']):
        v=np.mean([r['models']['A'][k]['variance_cumulative'] for r in rec],axis=0);q=np.mean([r['models']['A'][k]['train_target_energy_cumulative'] for r in rec],axis=0);ax[5].plot(DIMS,v,'-',c=colors[i],lw=1.4,label=k+' variance');ax[5].plot(DIMS,q,'--',c=colors[i],lw=1.1,label=k+' target')
    ax[5].set(title='f | Kernel eigenmode information',xlabel='Leading eigenmodes',ylabel='Cumulative fraction',ylim=(0,1.04));ax[5].legend(fontsize=6,ncol=2)
    for i,k in enumerate(['FTIR','Chain','Fused']):ax[6].plot(DIMS,[S['A/KPCA/'+k+'/'+str(j)]['mean_R2'] for j in DIMS],'-o',ms=3,color=colors[i],label=k)
    ax[6].axhline(ref,c=colors[3],ls=':',lw=.9,label='Full model');ax[6].set(title='g | Kernel latent learnability',xlabel='Leading eigenmodes',ylabel='Mean OOF R²');ax[6].legend()
    for i,k in enumerate(['Chain linear numeric','Chain RBF numeric','Chain mask','A fused KPCA24 self reconstruction','FTIR KPCA24 self reconstruction']):ax[7].plot(grid,R[k]['R2_wavenumber'],color=colors[i],lw=.9,label=k.replace(' numeric','').replace(' self reconstruction',' self'))
    shade(ax[7]);ax[7].axhline(.3,c='#777',ls=':',lw=.8);ax[7].set(title='h | FTIR recovery (held-out Items)',xlabel='Wavenumber (cm⁻¹)',ylabel='OOF R² per wavenumber');ax[7].set_ylim(bottom=max(-1,ax[7].get_ylim()[0]),top=1.03);ax[7].legend(fontsize=6,loc='lower right')
    p=pm['A'];gain=p['matched_FTIR_error']-p['full_error'];vv=p['mean_components'];sc=ax[8].scatter(vv[:,1],vv[:,2],c=gain,cmap='coolwarm',s=18,alpha=.8,edgecolor='none');ax[8].axhline(0,c='#777',lw=.7);ax[8].axvline(0,c='#777',lw=.7);ax[8].set(title='i | OOF modality contributions',xlabel='FTIR component (log₁₀)',ylabel='Chain numeric component (log₁₀)');fig.colorbar(sc,ax=ax[8],shrink=.62,label='FTIR-only error² − full error²')
    for aa in ax:aa.set_box_aspect(1);aa.grid(alpha=.12,axis='y');aa.set_axisbelow(True)
    fig.suptitle('4_latent_19g | Frozen kernel latent-space interpretation'+(' [SYNTHETIC]' if a.self_test else '')+f'\n{len(d["ids"])} polymer Items · {len(a.seeds)} × {a.outer_folds} outer folds · fixed models A/B',fontsize=14,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def clean(v):
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,float):return round(v,8) if np.isfinite(v) else None
    return v

def main():
    a=parse();root=Path(__file__).resolve().parent;start=time.time();m,mp=imp(a.reference_19a or root/'4_latent_19a_property_learnability_audit.py','stage19g_19a');b,bp=imp(a.reference_19b or root/'4_latent_19b_full_spectrum_conditional_learnability.py','stage19g_19b');f,fp=imp(a.reference_19f or root/'4_latent_19f_focused_kernel_refinement.py','stage19g_19f')
    with threadpool_limits(limits=a.threads):
        folds,d,src=m.load(a,root);X=m.blocks(d)
        if not a.self_test and (len(d['ids'])!=129 or len(d['X'])!=854 or X['FTIR'].shape[1]!=714 or X['Chain'].shape[1]!=291):raise ValueError('Unexpected cohort/dimensions')
        P,T,parts,rec,co,gr,grad_items,single,gdict=run(m,b,f,folds,d,X,a);check=audit(m,d,a,root,P,rec,src,{'19a':mp,'19b':bp});S,D,ss,C,G,R,pm,local,overlap=summarize(d,m,a,P,T,parts,rec,co,gr,grad_items,single,gdict)
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_18c_17e':src,'reference_scripts':{k:{'path':str(p),'sha256':m.sha(p)} for k,p in [('19a',mp),('19b',bp),('19f',fp)]},'reference_19f_audit':check,'cohort':{'Item':d['ids'],'actual_log10':d['y'],'n_spectra':len(d['X'])},'frozen_models':MODELS,'feature_names':{'FTIR_wavenumber_cm-1':d['grid'],'Chain':m.CN},'chain_groups':gdict,'windows_cm-1':WINDOWS,'latent_dims_requested':DIMS,'summary':S,'full_minus_arm_paired':D,'FTIR_coefficients':C,'FTIR_coefficients_by_fold':co,'Chain_gradient_fold_summary':G,'Chain_gradient_heldout':local,'Chain_single_feature_drop_A':ss,'spectral_recovery':R,'spectral_importance_recovery_overlap':overlap,'OOF_modality_contributions':pm,'outer_folds':rec,'OOF_predictions':P,'OOF_components':parts,'elapsed_seconds':time.time()-start,'caveats':['Historical folds repeatedly used for model design; frozen A/B are exploratory post-selected models. No new property hyperparameter search; no inner CV is needed for fixed arms.','Ablations refit KRR using original train-fold gamma and trace scale factors, keeping missing masks fixed; they isolate feature removal under fixed calibration, not optimally retuned ablations. Feature families overlap.','Coefficient per training SD; signed mean across folds and dispersion are descriptive, not causal. Gradients held-out, observed and unclipped Chain numeric features only, fixed masks and scaling.','Single-feature ablation A only; unavailable or filtered features leave original prediction unchanged. No multiplicity correction.','Kernel eigenmodes ordered by train eigenvalues; no coordinate averaging across folds. Target energy is train-only projection, not test R2. KPCA truncation retains original alpha and kernel scale.','Spectral recovery uses label-free train-only kernel Ridge, normalized trace to n, fixed alpha=.1; raw spectral targets median-filled within train fold; evaluation only observed test points. Fused/FTIR self-reconstruction has direct access to spectral input and is not cross-modal evidence.','Mask-only and numeric-only arms use original full Chain trace scale. Linear Chain comparison keeps RBF-derived outer trace scale; both numeric kernels are trace-matched internally.','Bootstrap resamples polymer Items with fixed OOF predictions; no retraining, no multiplicity correction. Item193 exclusion is metric-only.','Not a physical mechanism or causal identification; no new data or interaction kernel.']}
    out=Path(a.out_dir) if a.out_dir else root/('4_latent_19g_synthetic_outputs' if a.self_test else '4_latent_19g_outputs');out.mkdir(parents=True,exist_ok=True);png=out/(NAME+'.png');js=out/(NAME+'.json');plot(d,m,a,S,D,ss,C,G,R,pm,local,rec,png)
    data=json.dumps(clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(data)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined PNG + JSON exceeds 10 MB')
    js.write_bytes(data)
    for mod in MODELS:print(f'[19g] {mod} full R2={S[mod+"/Full"]["mean_R2"]:.6f}; FTIR only={S[mod+"/FTIR only"]["mean_R2"]:.6f}; numeric beyond mask={pm[mod]["numeric_beyond_mask"]["delta_R2"]:.6f}',flush=True)
    print(f'[19g] saved {png} + {js} | {(len(data)+png.stat().st_size)/1e6:.3f} MB',flush=True)
    if a.self_test:print('[19g] SELF-TEST PASSED (synthetic only)',flush=True)
if __name__=='__main__':main()
