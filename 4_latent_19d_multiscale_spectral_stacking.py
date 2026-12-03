#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""19d | Multiscale FTIR and conservative multimodal stacking.
All feature construction is per spectrum/Item or fit inside training folds.
Fixed dual-band FTIR alpha=100; derivatives, peak summaries, residual correction,
block kernels and convex stacking using training-only OOF predictions.
Requires the existing 19a/19b/19c scripts and 14f manifest, corrected 17e JSON.
One PNG + one JSON, combined <10 MB. Synthetic self-test is not Bath validation.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.signal import savgol_filter
from scipy.integrate import trapezoid
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import importlib.util, sys
NAME='4_latent_19d_multiscale_spectral_stacking'
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']
WINDOWS=[(860,920),(1120,1200),(1740,1800),(2200,2280),(2800,3000),(3200,3400)]
VIEWS=['Chain','N5','N3+N5','RDKit','Polymer','RDKit+Polymer','All']
BASES=['Dual','Dual+D1','Dual+D2','Dual+Peak','Dual+D1+D2']

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--residual-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dpi',type=int,default=600);p.add_argument('--self-test',action='store_true')
    p.add_argument('--sg-windows',nargs='+',type=int,default=[9,21]);p.add_argument('--residual-alphas',nargs='+',type=float,default=[300,1000,3000]);p.add_argument('--correction-weights',nargs='+',type=float,default=[.25,.5,.75,1]);p.add_argument('--stack-shrinkage',type=float,default=.1)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_')
    for k in ('input-dir','reference-script','reference-14e','reference-14f','manifest','reference-16a','reference-17e','reference-18c','reference-19a','reference-19b','reference-19c','reference-19c-json','checkpoint','embedding-npz','polymer-embeddings','out-dir'):p.add_argument('--'+k)
    a=p.parse_args();a.allow_no_manifest=False
    if a.self_test:a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.residual_folds=2;a.bootstrap=100;a.dpi=150
    if min(a.outer_folds,a.inner_folds,a.residual_folds)<2 or min(a.threads,a.bootstrap,a.dpi)<1 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid CV settings')
    if len(a.sg_windows)!=2 or len(set(a.sg_windows))!=2 or any(w<5 or w%2==0 for w in a.sg_windows):p.error('Specify two distinct odd SG windows >=5')
    if not a.residual_alphas or not a.correction_weights or not all(np.isfinite(x) and x>0 for x in a.residual_alphas+a.correction_weights) or max(a.correction_weights)>1 or not np.isfinite(a.stack_shrinkage) or a.stack_shrinkage<0:p.error('Invalid regularization')
    return a

def imp(path,name):
    p=Path(path).resolve();s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m,p

def derive(X,grid,a):
    F=X['FTIR'];dx=float(np.median(np.diff(grid)))
    if not np.allclose(np.diff(grid),dx,rtol=1e-5,atol=1e-7) or dx<=0 or not np.isfinite(F).all():raise ValueError('Need finite uniform ascending FTIR grid')
    for k in (1,2):
        X['D'+str(k)]=np.concatenate([savgol_filter(F,w,3,deriv=k,delta=dx,axis=1,mode='interp') for w in a.sg_windows],axis=1)
    cols=[];names=[]
    for lo,hi in WINDOWS:
        j=(grid>=lo)&(grid<=hi);g=grid[j];z=F[:,j]
        if len(g)<3:raise ValueError('Insufficient window points')
        # Baseline removal by straight line connecting local endpoints. No sign assumption.
        base=z[:,[0]]+(z[:,[-1]]-z[:,[0]])*(g-g[0])/(g[-1]-g[0]);q=z-base
        area=trapezoid(q,g,axis=1)/(g[-1]-g[0]);absarea=trapezoid(abs(q),g,axis=1)/(g[-1]-g[0]);amp=np.max(abs(q),axis=1);loc=g[np.argmax(abs(q),axis=1)];width=(abs(q)>=amp[:,None]/2).sum(1)*dx
        width=np.where(amp>1e-12,width,0)
        for n,v in [('mean',z.mean(1)),('sd',z.std(1)),('range',np.ptp(z,axis=1)),('signed_area',area),('abs_area',absarea),('amplitude',amp),('extremum_cm1',loc),('half_height_occupancy_cm1',width)]:cols.append(v);names.append(f'{lo}-{hi}/{n}')
    X['Peak']=np.column_stack(cols);return names

def kernels(m,b,c,X,d,tr,te):
    K,_,_=c.spectral(m,b,X,d,tr,te);F=K['Dual4x2'];out={'Full':K['Full'],'Dual':F,'W1120x8':K['W1120x8']};trace=max(np.trace(F[0]),1e-12)
    G={};M={}
    for v in ['D1','D2','Peak','RDKit','Polymer','Chain']:
        A,B,U,V,ix=m.prep(X[v],tr,te);G[v]=b.gram(A,B);M[v]=b.gram(U,V)
        if v=='Chain':
            gs=m.groups()
            for tag,idx in [('N5',gs['N5']),('N3+N5',np.r_[gs['N3'],gs['N5']])]:
                z=np.isin(ix,idx);G[tag]=b.gram(A[:,z],B[:,z]);M[tag]=M[v]
    for v in ['D1','D2','Peak']:
        q=b.plus(G[v],M[v]);q=b.scale(q,trace/max(np.trace(q[0]),1e-12));out[v]=q;out['Dual+'+v]=b.plus(F,b.scale(q,.25))
    out['Dual+D1+D2']=b.plus(F,b.scale(out['D1'],.125),b.scale(out['D2'],.125))
    for tag,parts in [('RDKit+Polymer',['RDKit','Polymer']),('All',['RDKit','Polymer','Chain'])]:
        G[tag]=b.plus(*(G[v] for v in parts));M[tag]=b.plus(*(M[v] for v in parts))
    S={v:b.plus(G[v],M[v]) for v in VIEWS}
    return out,S,M

def crossfit(m,b,c,folds,d,X,tr,a,seed):
    pos={int(g):i for i,g in enumerate(tr)};y=d['y'];P={v:np.full(len(tr),np.nan) for v in BASES}
    for it,iv in folds(d,seed,a.residual_folds,tr):
        b.checksplit(it,iv,tr);jj=[pos[int(g)] for g in iv];K,_,_=kernels(m,b,c,X,d,it,iv)
        for v in BASES:
            if np.isfinite(P[v][jj]).any():raise ValueError('duplicate residual fold')
            P[v][jj]=b.dual(*K[v],y[it],[100.])[100.]
    if not all(np.isfinite(x).all() for x in P.values()):raise ValueError('incomplete cross-fitting')
    return {k:y[tr]-v for k,v in P.items()}

def evaluate(m,b,c,folds,d,X,tr,te,a,seed):
    K,S,M=kernels(m,b,c,X,d,tr,te);y=d['y'][tr];P={};B={};C={}
    def add(k,conf,p,base=None,mask=None):
        z=(k,tuple(conf));P[z]=p
        if base is not None:B[z]=base;C[z]=mask
    fp={v:b.dual(*g,y,[100.])[100.] for v,g in K.items()}
    for v,p in fp.items():add('FTIR/'+v,(),p)
    # Individual regressors; alpha=100 fixed for structure; matching numeric/mask controls.
    for v,g in S.items():add('Only/'+v,(),b.dual(*g,y,[100.])[100.])
    res=crossfit(m,b,c,folds,d,X,tr,a,seed+541)
    for f in BASES:
        # Fixed FTIR anchor; only the dual base is crossed with all structure views.
        views=VIEWS if f=='Dual' else ['Chain','N3+N5','All']
        for v in views:
            g=S[v];mask=M[v];r=res[f];als=sorted(set(a.residual_alphas+[1000.]));rp=b.dual(*g,r,als);mp=b.dual(*mask,r,als)
            for al in a.residual_alphas:
                for w in a.correction_weights:add('Residual/'+f+'/'+v,(al,w),fp[f]+w*rp[al],fp[f],fp[f]+w*mp[al])
            add('FixedResidual/'+f+'/'+v,(),fp[f]+rp[1000.],fp[f],fp[f]+mp[1000.])
        for v in ['D1','D2','Peak']:
            if f!='Dual':continue
            q=b.dual(*K[v],res[f],[1000.])[1000.];add('SpectralResidual/'+v,(),fp[f]+.5*q,fp[f],fp[f])
    for v in ['Chain','N5','N3+N5','All']:
        g=S[v];mask=M[v];fac=np.trace(K['Dual'][0])/max(np.trace(g[0]),1e-12)
        for w in [.1,.3,1.]:
            q=b.dual(*b.plus(K['Dual'],b.scale(g,w*fac)),y,[100.])[100.];qm=b.dual(*b.plus(K['Dual'],b.scale(mask,w*fac)),y,[100.])[100.]
            add('Block/'+v,(w,),q,fp['Dual'],qm)
        # Fixed equal-weight prediction blend with an independent structure Ridge.
        s=b.dual(*g,y,[100.])[100.];ms=b.dual(*mask,y,[100.])[100.]
        add('Blend/'+v,(),.5*(fp['Dual']+s),fp['Dual'],.5*(fp['Dual']+ms))
    return P,B,C

def stack_weights(Z,y,shrink):
    n=Z.shape[1];prior=np.full(n,1/n);scale=max(np.var(y),1e-12)
    def obj(w):return np.mean((Z@w-y)**2)/scale+shrink*np.sum((w-prior)**2)
    def jac(w):return 2*Z.T@(Z@w-y)/len(y)/scale+2*shrink*(w-prior)
    r=minimize(obj,prior,jac=jac,method='SLSQP',bounds=[(0,1)]*n,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)}],options={'ftol':1e-11,'maxiter':300})
    if not r.success or not np.isfinite(r.x).all() or abs(r.x.sum()-1)>1e-6:return prior,False
    w=np.maximum(r.x,0);return w/w.sum(),True

STACKS={
 'Spectral':['FTIR/Dual','FTIR/Dual+D1','FTIR/Dual+D2','FTIR/Dual+Peak','FTIR/Dual+D1+D2'],
 'Independent':['FTIR/Dual','FTIR/Dual+D1','FTIR/Dual+D2','Only/RDKit','Only/Polymer','Only/N3+N5'],
 'Strong':['FTIR/Dual','FTIR/Dual+D1+D2','FixedResidual/Dual/Chain','FixedResidual/Dual/N3+N5','FixedResidual/Dual/N5','FixedResidual/Dual+D1+D2/N3+N5','Blend/All'],
}

def run(m,b,c,folds,d,X,a):
    ids=np.asarray(d['ids'],str);y=d['y'];n=len(y);P={};B={};M={};rec=[];mf={(int(r['seed']),int(r['fold'])):sorted(map(str,r['test_items'])) for r in d['manifest']['outer_folds']} if d.get('manifest') else None
    def save(dst,k,si,te,v):
        arr=dst.setdefault(k,np.full((len(a.seeds),n),np.nan));
        if np.isfinite(arr[si,te]).any():raise ValueError('Duplicate OOF')
        arr[si,te]=v
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(n,int)
        for f,(tr,te) in enumerate(folds(d,seed,a.outer_folds)):
            tr=np.asarray(tr,int);te=np.asarray(te,int);b.checksplit(tr,te,np.arange(n));seen[te]+=1
            if mf is not None and mf.get((seed,f))!=sorted(ids[te].tolist()):raise ValueError('14f fold mismatch')
            print(f'[19d] seed={seed} fold={f+1}/{a.outer_folds}',flush=True);ins=seed*101+17*f+71;pos={int(g):i for i,g in enumerate(tr)};inner={}
            for j,(it,iv) in enumerate(folds(d,ins,a.inner_folds,tr)):
                b.checksplit(it,iv,tr);q,_,_=evaluate(m,b,c,folds,d,X,it,iv,a,ins+109*j);ii=[pos[int(g)] for g in iv]
                for k,p in q.items():
                    z=inner.setdefault(k,np.full(len(tr),np.nan));
                    if np.isfinite(z[ii]).any():raise ValueError('Duplicate inner OOF')
                    z[ii]=p
            if not all(np.isfinite(z).all() for z in inner.values()):raise ValueError('Incomplete inner OOF')
            q,base,mask=evaluate(m,b,c,folds,d,X,tr,te,a,seed+1009*f+99991)
            if set(q)!=set(inner):raise ValueError('Candidate mismatch')
            loss={k:float(np.mean((p-y[tr])**2)) for k,p in inner.items()};r={'seed':seed,'fold':f,'train_items':ids[tr].tolist(),'test_items':ids[te].tolist(),'chosen':{},'stack_weights':{}}
            def choose(label,keys):
                z=min(keys,key=lambda k:loss[k]);save(P,label,si,te,q[z]);r['chosen'][label]={'arm':z[0],'config':z[1],'inner_MSE':loss[z]}
                if z in base:save(B,label,si,te,base[z]);save(M,label,si,te,mask[z])
            for k in dict.fromkeys(z[0] for z in q):choose(k,[z for z in q if z[0]==k])
            choose('Nested/Spectral',[z for z in q if z[0].startswith('FTIR/') and z[0].split('/')[1] in BASES]);choose('Nested/Residual',[z for z in q if z[0].startswith('Residual/')]);choose('Nested/Block',[z for z in q if z[0].startswith('Block/')])
            for tag,parts in STACKS.items():
                keys=[(k,()) for k in parts];Z=np.column_stack([inner[k] for k in keys]);Q=np.column_stack([q[k] for k in keys]);w,ok=stack_weights(Z,y[tr],a.stack_shrinkage);save(P,'Stack/'+tag,si,te,Q@w);save(P,'Mean/'+tag,si,te,Q.mean(1));r['stack_weights'][tag]={'components':parts,'weights':w.tolist(),'optimizer_success':ok}
                # All bases in Strong either have a matched mask or are spectral-only.
                if tag=='Strong':
                    C0=np.column_stack([mask.get(k,q[k]) for k in keys]);F0=np.column_stack([base.get(k,q[k]) for k in keys]);save(B,'Stack/'+tag,si,te,F0@w);save(M,'Stack/'+tag,si,te,C0@w)
            rec.append(r)
        if not np.all(seen==1):raise ValueError('Incomplete outer coverage')
    if not all(np.isfinite(z).all() for h in [P,B,M] for z in h.values()):raise ValueError('Incomplete predictions')
    return P,B,M,rec

def references(m,d,a,root,P,rec,src,paths):
    if a.self_test:
        for label in ['19c consensus','19c residual']:P['Reference/'+label]=P['FTIR/Dual'].copy()
        return {'status':'synthetic placeholder references, not historical results'}
    p=Path(a.reference_19c_json or root/'4_latent_19c_outputs'/'4_latent_19c_performance_first_optimization.json');j=json.loads(p.read_text(encoding='utf-8-sig'))
    if j['experiment']!='4_latent_19c_performance_first_optimization' or j['target']!=a.target or j['cohort']['Item']!=d['ids'].tolist() or not np.allclose(j['cohort']['actual_log10'],d['y'],atol=1e-7,rtol=0):raise ValueError('19c cohort mismatch')
    for k in ['Dataset_sha256','graphs_sha256','manifest_sha256']:
        if j['source'][k]!=d['source'][k]:raise ValueError('19c source mismatch: '+k)
    for k in ['seeds','outer_folds','inner_folds','residual_folds','preprocess']:
        if j['parameters'][k]!=getattr(a,k):raise ValueError('19c protocol mismatch: '+k)
    if j['reference_18c_17e']['sha256']!=src['sha256']:raise ValueError('17e descriptor source mismatch')
    for tag in ['19a','19b']:
        if j['reference_scripts'][tag]['sha256']!=m.sha(paths[tag]):raise ValueError(tag+' helper changed')
    old={(r['seed'],r['fold']):r for r in j['outer_folds']}
    for r in rec:
        if sorted(old[r['seed'],r['fold']]['test_items'])!=sorted(r['test_items']):raise ValueError('19c fold mismatch')
    diff=float(np.max(abs(P['FTIR/Dual']-np.asarray(j['OOF_predictions']['FTIR100/Dual4x2']))))
    if diff>1e-6:raise ValueError(f'19c Dual FTIR reproduction mismatch: {diff}')
    for label,k in [('19c consensus','Consensus/Primary methods'),('19c residual','Residual100/N3+N5')]:
        z=np.asarray(j['OOF_predictions'][k],float)
        if z.shape!=P['FTIR/Dual'].shape or not np.isfinite(z).all():raise ValueError('Invalid reference OOF')
        P['Reference/'+label]=z
    # Prespecified equal means; old OOF never used to fit or choose stacking weights.
    return {'status':'verified source, cohort, folds; dual reproduced; other reference OOF reused, not retrained','path':str(p),'sha256':m.sha(p),'dual_max_abs_difference':diff}

def summarize(y,P,B,M,a):
    den=np.var(y);E={k:(v-y)**2 for k,v in P.items()};idx=np.random.default_rng(1904).integers(0,len(y),size=(a.bootstrap,len(y)));dv=np.var(y[idx],axis=1);S={};D={}
    for k,p in P.items():
        r=1-E[k].mean(1)/den;S[k]={'mean_R2':float(r.mean()),'seed_R2':r,'RMSE':float(np.sqrt(E[k].mean())),'MAE':float(np.abs(p-y).mean())}
        refs={'Dual FTIR':P['FTIR/Dual'],'19c consensus':P['Reference/19c consensus']}
        if k in B:refs.update({'matched FTIR':B[k],'matched mask':M[k]})
        for ref,q in refs.items():
            e=(q-y)**2-E[k];v=e.mean(0);bt=v[idx].mean(1)/np.where(dv>1e-12,dv,np.nan);D[k+' vs '+ref]={'delta_R2':float(v.mean()/den),'CI95':np.nanpercentile(bt,[2.5,97.5]),'positive_seeds':int((e.mean(1)>0).sum()),'improved_items':int((v>0).sum()),'reference_R2':float(1-np.mean((q-y)**2)/den)}
    return S,D

def plot(d,S,D,rec,a,path):
    plt.rcParams.update({'font.size':8.5,'axes.titlesize':10,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85,'legend.fontsize':7,'xtick.labelsize':8,'ytick.labelsize':8,'figure.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(12.6,11.5),layout='constrained');ax=axs.ravel();R=lambda k:S[k]['mean_R2'];base=R('FTIR/Dual');ref=R('Reference/19c consensus')
    def bar(aa,ks,ls,title,color):
        yy=np.arange(len(ks));aa.barh(yy,[R(k) for k in ks],color=color);aa.set(yticks=yy,yticklabels=ls,title=title,xlabel='Mean OOF R²');aa.invert_yaxis();aa.axvline(base,c='#263b49',ls='--',lw=.8);aa.axvline(ref,c=COL[3],ls=':',lw=.9)
    bar(ax[0],['FTIR/'+k for k in ['Full','W1120x8']+BASES],['Full','1120×8']+BASES,'a | Multiscale FTIR',COL[0])
    bar(ax[1],['FTIR/'+k for k in ['D1','D2','Peak']]+['SpectralResidual/'+k for k in ['D1','D2','Peak']],['D1 only','D2 only','Peak only','Dual + D1 residual','Dual + D2 residual','Dual + peak residual'],'b | Peak-shape information',COL[0])
    bar(ax[2],['FixedResidual/Dual/'+k for k in VIEWS],VIEWS,'c | Fixed dual residual',COL[1])
    bar(ax[3],['Residual/Dual/'+k for k in VIEWS],VIEWS,'d | Nested residual',COL[1])
    bar(ax[4],['Block/'+k for k in ['Chain','N5','N3+N5','All']]+['Blend/'+k for k in ['Chain','N5','N3+N5','All']],['Block Chain','Block N5','Block N3+N5','Block All','Blend Chain','Blend N5','Blend N3+N5','Blend All'],'e | Block and blend',[COL[2]]*4+[COL[0]]*4)
    bar(ax[5],['Only/'+k for k in VIEWS],VIEWS,'f | Independent predictors',COL[4])
    bar(ax[6],['Mean/'+k for k in STACKS]+['Stack/'+k for k in STACKS]+['Consensus/19c+19d'],['Mean '+k for k in STACKS]+['Stack '+k for k in STACKS]+['19c + 19d mean'],'g | Stacking and consensus',[COL[4]]*3+[COL[3]]*4)
    aa=ax[7];parts=STACKS['Strong'];w=np.mean([r['stack_weights']['Strong']['weights'] for r in rec],axis=0);yy=np.arange(len(w));aa.barh(yy,w,color=COL[3]);aa.set(yticks=yy,yticklabels=['Dual','Dual+D1+D2','Res Chain','Res N3+N5','Res N5','Derivative res','Blend All'],title='h | Strong stacking weights',xlabel='Mean outer-fold weight');aa.invert_yaxis()
    aa=ax[8];ks=['Nested/Spectral','Nested/Residual','Nested/Block','Stack/Strong','Mean/Strong','Consensus/19c+19d'];rs=[D[k+' vs 19c consensus'] for k in ks];v=np.array([r['delta_R2'] for r in rs]);ci=np.array([r['CI95'] for r in rs]);yy=np.arange(len(v));aa.barh(yy,v,color=np.where(v>=0,COL[1],COL[2]));aa.hlines(yy,ci[:,0],ci[:,1],color='#263b49',lw=.9);aa.plot(ci[:,0],yy,'|',c='#263b49');aa.plot(ci[:,1],yy,'|',c='#263b49');aa.axvline(0,c='#777777',lw=.8);aa.set(yticks=yy,yticklabels=['Spectral','Residual','Block','Stack','Mean','19c + 19d'],title='i | Gain vs 19c consensus',xlabel='ΔR² (paired 95% CI)');aa.invert_yaxis()
    for aa in ax:aa.set_box_aspect(1);aa.grid(alpha=.14,axis='y');aa.set_axisbelow(True)
    fig.suptitle('4_latent_19d | Multiscale FTIR and stacking'+(' [SYNTHETIC]' if a.self_test else '')+f'\n{len(d["ids"])} polymer Items · {len(a.seeds)} × {a.outer_folds} outer folds · {a.inner_folds} inner folds',fontsize=14,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=parse();root=Path(__file__).resolve().parent;t=time.time();m,mp=imp(a.reference_19a or root/'4_latent_19a_property_learnability_audit.py','stage19d_19a');b,bp=imp(a.reference_19b or root/'4_latent_19b_full_spectrum_conditional_learnability.py','stage19d_19b');c,cp=imp(a.reference_19c or root/'4_latent_19c_performance_first_optimization.py','stage19d_19c')
    with threadpool_limits(limits=a.threads):
        folds,d,src=m.load(a,root);X=m.blocks(d)
        if not a.self_test and (len(d['ids'])!=129 or len(d['X'])!=854 or {k:v.shape[1] for k,v in X.items()}!={'FTIR':714,'RDKit':10,'Polymer':128,'Chain':291}):raise ValueError('Unexpected cohort or feature dimensions')
        names=derive(X,d['grid'],a);P,B,M,rec=run(m,b,c,folds,d,X,a);audit=references(m,d,a,root,P,rec,src,{'19a':mp,'19b':bp});P['Consensus/19c+19d']=.5*(P['Reference/19c consensus']+P['Stack/Strong']);S,D=summarize(d['y'],P,B,M,a)
    rank=sorted(S,key=lambda k:S[k]['mean_R2'],reverse=True);report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_18c_17e':src,'reference_scripts':{k:{'path':str(p),'sha256':m.sha(p)} for k,p in [('19a',mp),('19b',bp),('19c',cp)]},'reference_19c_audit':audit,'coverage':d['coverage'],'cohort':{'Item':d['ids'],'actual_log10':d['y'],'n_spectra':len(d['X'])},'raw_dims':{k:v.shape[1] for k,v in X.items()},'peak_names':names,'windows':WINDOWS,'stack_components':STACKS,'summary':S,'paired_contrasts':D,'outer_folds':rec,'OOF_predictions':P,'matched_FTIR_OOF':B,'matched_mask_OOF':M,'exploratory_ranked_arms':rank,'elapsed_seconds':time.time()-t,'caveats':['Same Bath dataset reused across stages: fixed arms informed by earlier OOF; no independent validation. Outer ranking is exploratory.','SG derivatives calculated on Item-mean spectra, two scales; no new measurement. Peak half-height occupancy is not a fitted FWHM; signed/absolute areas use local endpoint baseline.','Dual FTIR alpha=100; derivative/peak kernels trace matched to dual and assigned fixed weights. Standalone derivative kernels also trace matched.','Residual labels generated by inner cross-fitting only; fixed residual alpha=1000; nested arms select residual alpha and correction strength.','Stack weights constrained nonnegative and sum to one, penalized toward equal weights, fitted solely on outer-training inner OOF of fixed candidates. No historical outer predictions used to fit weights.','19c consensus and residual reference OOF reused after provenance and split checks; only dual FTIR independently reproduced. Final 19c+19d mean is fixed equal weight.','Matched mask uses same fitted hyperparameters and removes numeric block; not retuned. Spectral-only residual mask contrast duplicates spectral baseline.','Bootstrap resamples Items and averages seed errors, descriptive intervals without retraining or multiplicity correction.']}
    out=Path(a.out_dir) if a.out_dir else root/('4_latent_19d_synthetic_outputs' if a.self_test else '4_latent_19d_outputs');out.mkdir(parents=True,exist_ok=True);png=out/f'{NAME}.png';js=out/f'{NAME}.json';plot(d,S,D,rec,a,png);data=json.dumps(m.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(data)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined PNG + JSON exceeds 10 MB')
    js.write_bytes(data)
    for k in rank[:12]:print(f'  {k}: R2={S[k]["mean_R2"]:.6f}',flush=True)
    print(f'[19d] saved {png} + {js} | {(len(data)+png.stat().st_size)/1e6:.3f} MB',flush=True)
    if a.self_test:print('[19d] SELF-TEST PASSED (synthetic only)',flush=True)
if __name__=='__main__':main()
