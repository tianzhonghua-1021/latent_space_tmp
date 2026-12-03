#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""19b | Full-spectrum conditional CO2 learnability.
Requires 19a and its existing 18c/16a/14f/17e dependencies. No new simulations.
All candidate selection uses inner validation only. Residual training labels use
an additional train-only cross-fit. One PNG + JSON, combined <10 MB.
"""
from __future__ import annotations
import argparse, importlib.util, sys, json, time
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from threadpoolctl import threadpool_limits

NAME='4_latent_19b_full_spectrum_conditional_learnability'
WINDOWS={'860-920':(860,920),'1120-1200':(1120,1200),'1740-1800':(1740,1800),'2200-2280':(2200,2280),'2800-3000':(2800,3000),'3200-3400':(3200,3400)}
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--residual-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dpi',type=int,default=600);p.add_argument('--self-test',action='store_true')
    p.add_argument('--alphas',nargs='+',type=float,default=[1,10,100,1000]);p.add_argument('--pca-dims',nargs='+',type=int,default=[8,16,24,32,48,64,80]);p.add_argument('--pls-dims',nargs='+',type=int,default=[2,4,8,16,24,32]);p.add_argument('--enet-dims',nargs='+',type=int,default=[8,16,24,32,48,64]);p.add_argument('--enet-alphas',nargs='+',type=float,default=[.01,.05,.1]);p.add_argument('--enet-l1-ratio',type=float,default=.5)
    p.add_argument('--block-weights',nargs='+',type=float,default=[.1,1,10]);p.add_argument('--blend-weights',nargs='+',type=float,default=[0,.1,.25,.5,.75,1]);p.add_argument('--window-weights',nargs='+',type=float,default=[2,4,8]);p.add_argument('--residual-base-alpha',type=float,default=100.)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_')
    for x in ('input-dir','reference-script','reference-14e','reference-14f','manifest','reference-16a','reference-17e','reference-18c','reference-19a','reference-19a-json','out-dir','checkpoint','embedding-npz','polymer-embeddings'):p.add_argument('--'+x)
    a=p.parse_args();a.allow_no_manifest=False
    if a.self_test:
        a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.residual_folds=2;a.bootstrap=100;a.dpi=150;a.pca_dims=[8,16,24];a.pls_dims=[2,4,8];a.enet_dims=[8,16];a.enet_alphas=[.05];a.alphas=[10,100];a.block_weights=[.1,1];a.window_weights=[2,4];a.blend_weights=[0,.25,.5,1]
    if min(a.outer_folds,a.inner_folds,a.residual_folds)<2 or len(set(a.seeds))!=len(a.seeds) or min(a.alphas+a.pca_dims+a.pls_dims+a.enet_dims+a.enet_alphas+a.block_weights+a.window_weights+[a.threads,a.bootstrap,a.dpi,a.residual_base_alpha])<=0 or not all(0<=w<=1 for w in a.blend_weights) or not 0<a.enet_l1_ratio<=1 or min(a.window_weights)<=1:p.error('Invalid configuration')
    if a.embedding_npz and a.polymer_embeddings:p.error('Specify only one embedding source')
    for k in ('alphas','pca_dims','pls_dims','enet_dims','enet_alphas','block_weights','blend_weights','window_weights'):setattr(a,k,sorted(set(getattr(a,k))))
    return a

def import19(a,root):
    p=Path(a.reference_19a or root/'4_latent_19a_property_learnability_audit.py').resolve()
    spec=importlib.util.spec_from_file_location('stage19b_19a',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m,p

def gram(A,B):
    mu=A.mean(0);A=A-mu;B=B-mu;return A@A.T,B@A.T

def plus(*pairs):return tuple(sum(q[i] for q in pairs) for i in (0,1))
def scale(pair,w):return tuple(w*v for v in pair)

def dual(K,J,y,alphas):
    # Linear kernel ridge with unpenalized intercept, equivalent to primal Ridge.
    s,U=np.linalg.eigh((K+K.T)*.5);s=np.maximum(s,0);v=U.T@(y-y.mean());Z=J@U
    return {al:y.mean()+Z@(v/(s+al)) for al in alphas}

def checksplit(tr,te,universe):
    if len(np.unique(tr))!=len(tr) or len(np.unique(te))!=len(te) or np.intersect1d(tr,te).size or not np.array_equal(np.sort(np.r_[tr,te]),np.sort(universe)):raise ValueError('Invalid group split')

def crossfit_base(m,folds,d,X,tr,a,seed):
    r=np.full(len(tr),np.nan);pos={g:i for i,g in enumerate(tr)}
    for it,iv in folds(d,seed,a.residual_folds,tr):
        checksplit(it,iv,tr);A,B,M,N,_=m.prep(X['FTIR'],it,iv);q=m.ridge_grid(np.c_[A,M],np.c_[B,N],d['y'][it],[a.residual_base_alpha])[a.residual_base_alpha];ii=[pos[g] for g in iv]
        if np.isfinite(r[ii]).any():raise ValueError('Residual cross-fit duplicate')
        r[ii]=q
    if not np.isfinite(r).all():raise ValueError('Incomplete residual cross-fit')
    return d['y'][tr]-r

def evaluate(m,folds,d,X,tr,te,a,seed):
    y=d['y'][tr];P={};meta={};F,H,FM,FN,fi=m.prep(X['FTIR'],tr,te);fullA,fullB=np.c_[F,FM],np.c_[H,FN];base=gram(fullA,fullB)
    def store(label,config,q,info=None):
        P.setdefault(label,{})[config]=q
        if info is not None:meta[(label,config)]=info
    def grid(label,A,B,extra=(),info=None):
        for al,q in m.ridge_grid(A,B,y,a.alphas).items():store(label,(*extra,al),q,info)
    def kg(label,pair,extra=()):
        for al,q in dual(*pair,y,a.alphas).items():store(label,(*extra,al),q)
    basep=m.ridge_grid(fullA,fullB,y,a.alphas)
    for al,q in basep.items():store('FTIR/Full',(al,),q)
    fixed=m.ridge_grid(fullA,fullB,y,[a.residual_base_alpha])[a.residual_base_alpha];store('FTIR/Fixed residual base',(a.residual_base_alpha,),fixed)
    # PCA uses the same standardized original features as 19a. No-whiten and
    # standardized score arms isolate the effect of rescaling after rotation.
    mu=F.mean(0);_,s,Vt=np.linalg.svd(F-mu,full_matrices=False);rank=int(np.sum(s>max(F.shape)*np.finfo(float).eps*s[0]));U=(F-mu)@Vt[:rank].T;V=(H-mu)@Vt[:rank].T;Us,Vs=m.std(U,V)
    err=0.
    for k in a.pca_dims+[0]:
        kk=min(k,rank) if k else rank;tag=str(k) if k else 'all'
        for name,A,B in [('PCA unscaled',U,V),('PCA scaled',Us,Vs)]:
            grid(f'{name}/{tag}',np.c_[A[:,:kk],FM],np.c_[B[:,:kk],FN],info={'effective_dim':kk,'rank':rank,'variance_ratio':float((s[:kk]**2).sum()/(s**2).sum())})
        if k==0:
            err=max(float(np.max(np.abs(P['PCA unscaled/all'][(al,)]-basep[al]))) for al in a.alphas)
            if err>1e-7:raise RuntimeError(f'Full-rank Ridge equivalence failed: {err}')
    for k in a.pls_dims:
        kk=min(k,rank);pls=PLSRegression(n_components=kk,scale=False,max_iter=1000).fit(F,y);A,B=m.std(pls.transform(F),pls.transform(H));grid(f'PLS/{k}',np.c_[A,FM],np.c_[B,FN],info={'effective_dim':kk})
    for ea in a.enet_alphas:
        order,nz,bad=m.enet_rank(F,y,ea,a.enet_l1_ratio)
        for k in a.enet_dims:
            jj=order[:min(k,len(order))];grid(f'ElasticNet/{k}',np.c_[F[:,jj],FM],np.c_[H[:,jj],FN],(ea,),{'effective_dim':len(jj),'nonzero':nz,'fallback':max(0,len(jj)-nz),'convergence_warning':bad,'selected':fi[jj].tolist()})
    # Fixed, pre-specified wavelength candidates from 19a/18c, not reselected on test labels.
    for name,(lo,hi) in WINDOWS.items():
        j=(d['grid'][fi]>=lo)&(d['grid'][fi]<=hi)
        if not j.any():raise ValueError('Empty FTIR window '+name)
        win=gram(F[:,j],H[:,j]);comp=plus(gram(F[:,~j],H[:,~j]),gram(FM,FN));kg('Window drop/'+name,comp);kg('Window only/'+name,win)
        for w in a.window_weights:kg('Window enhance/'+name,plus(comp,scale(win,w)),(w,))
    # All Chain subgroup tests retain the same Chain masks (including dropped columns).
    blocks={};masks={};numeric={}
    for v in ('RDKit','Polymer','Chain'):
        A,B,M,N,ix=m.prep(X[v],tr,te);masks[v]=gram(M,N);numeric[v]=(A,B,ix);blocks[v]=plus(gram(A,B),masks[v])
    for name,idx in m.groups().items():
        A,B,ix=numeric['Chain'];j=np.isin(ix,idx);blocks['Chain '+name]=plus(gram(A[:,j],B[:,j]),masks['Chain']);blocks['Drop '+name]=plus(gram(A[:,~j],B[:,~j]),masks['Chain'])
    blocks['All']=plus(*(blocks[v] for v in ('RDKit','Polymer','Chain')));blocks['All masks']=plus(*masks.values())
    for v in masks:blocks[v+' mask']=masks[v]
    # For matched masks in weighted fusion, use normalization of the corresponding
    # parent full block, NOT the mask-only or subgroup trace. This keeps weights comparable.
    def parent(v):return 'Chain' if v.startswith(('Chain ','Drop ')) else v.replace(' mask','') if v!='All masks' else 'All'
    def norm(v):return max(float(np.trace(blocks[parent(v)][0])),1e-12)
    focus=['RDKit','Polymer','Chain','Chain Geometry','Chain Size','Chain Betti numbers','Chain N5','All','RDKit mask','Polymer mask','Chain mask','All masks']
    # Direct and block-normalized linear fusion. All groups share same parent norm.
    resid=crossfit_base(m,folds,d,X,tr,a,seed+541)
    for v in focus:
        g=blocks[v];kg('Direct/'+v,plus(base,g))
        factor=float(np.trace(base[0]))/norm(v)
        for w in a.block_weights:kg('Block/'+v,plus(base,scale(g,w*factor)),(w,))
        qg=dual(*g,y,a.alphas);qr=dual(*g,resid,a.alphas)
        for al,q in qg.items():
            store('Only/'+v,(al,),q)
            for fa,fq in basep.items():
                for w in a.blend_weights:store('Ensemble/'+v,(fa,al,w),(1-w)*fq+w*q)
                store('Ensemble50/'+v,(fa,al),.5*(fq+q))
        for al,q in qr.items():store('Residual/'+v,(al,),fixed+q)
    for name in m.groups():
        v='Drop '+name;kg('Direct/'+v,plus(base,blocks[v]));factor=float(np.trace(base[0]))/norm(v)
        for w in a.block_weights:kg('Block/'+v,plus(base,scale(blocks[v],w*factor)),(w,))
    return P,meta,err

def run(m,folds,d,a):
    X=m.blocks(d);y=d['y'];ids=np.asarray(d['ids']).astype(str);n=len(ids);P={};records=[]
    if not a.self_test and (n!=129 or len(d['X'])!=854 or {k:v.shape[1] for k,v in X.items()}!={'FTIR':714,'RDKit':10,'Polymer':128,'Chain':291}):raise ValueError('Unexpected 19a cohort/dimensions')
    mf={(int(r['seed']),int(r['fold'])):sorted(map(str,r['test_items'])) for r in d['manifest']['outer_folds']} if d.get('manifest') else None
    def save(k,si,te,q):
        if k not in P:P[k]=np.full((len(a.seeds),n),np.nan)
        if not np.isfinite(q).all() or np.isfinite(P[k][si,te]).any():raise ValueError('Invalid OOF '+k)
        P[k][si,te]=q
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(n,int)
        for f,(tr,te) in enumerate(folds(d,seed,a.outer_folds)):
            tr=np.asarray(tr,int);te=np.asarray(te,int);checksplit(tr,te,np.arange(n));seen[te]+=1
            if mf is not None and mf.get((seed,f))!=sorted(ids[te].tolist()):raise ValueError('14f fold mismatch')
            print(f'[19b] seed={seed} fold={f+1}/{a.outer_folds} train={len(tr)} test={len(te)}',flush=True)
            ins=seed*101+17*f+71;L={};inner=list(folds(d,ins,a.inner_folds,tr));ivall=[]
            for j,(it,iv) in enumerate(inner):
                checksplit(it,iv,tr);ivall.extend(iv);q,_,_=evaluate(m,folds,d,X,it,iv,a,ins+109*j)
                for k,v in q.items():
                    for c,p in v.items():L[k,c]=L.get((k,c),0.)+float(np.sum((p-y[iv])**2))
            if not np.array_equal(np.sort(ivall),np.sort(tr)):raise ValueError('Invalid inner coverage')
            q,meta,err=evaluate(m,folds,d,X,tr,te,a,seed+1009*f+99991);rec={'seed':seed,'fold':f,'test_items':ids[te].tolist(),'train_items':ids[tr].tolist(),'equivalence_max_abs':err,'chosen':{}}
            def select(label,cands):
                k,c=min(cands,key=lambda z:L[z]);save(label,si,te,q[k][c]);rec['chosen'][label]={'arm':k,'config':c,**meta.get((k,c),{})}
            for k,v in q.items():select(k,[(k,c) for c in v])
            for method in ('PCA unscaled','PCA scaled','PLS','ElasticNet'):
                select(method+'/nested',[(k,c) for k,c in L if k.startswith(method+'/')])
            select('FTIR/Nested selected',[(k,c) for k,c in L if k=='FTIR/Full' or k.startswith(('PCA unscaled/','PCA scaled/','PLS/','ElasticNet/','Window drop/','Window enhance/'))])
            # Only these predeclared numeric arms compete; mask/drop controls excluded.
            for method in ('Direct','Block','Ensemble','Residual'):
                select(method+'/nested',[(k,c) for k,c in L if k.startswith(method+'/') and 'mask' not in k and not k.startswith(method+'/Drop ')])
            select('Nested best overall',[(k,c) for k,c in L if k=='FTIR/Full' or (k.startswith(('Direct/','Block/','Ensemble/','Residual/')) and 'mask' not in k and '/Drop ' not in k)])
            records.append(rec)
        if not np.all(seen==1):raise ValueError('Incomplete outer coverage')
    if not all(np.isfinite(v).all() for v in P.values()):raise ValueError('Incomplete OOF')
    return P,records

def summary(y,P,a):
    den=np.var(y);S={};D={};idx=np.random.default_rng(1902).integers(0,len(y),size=(a.bootstrap,len(y)));dv=np.var(y[idx],axis=1)
    E={k:(p-y)**2 for k,p in P.items()}
    for k,p in P.items():
        r=1-E[k].mean(1)/den;S[k]={'mean_R2':float(r.mean()),'seed_R2':r.tolist(),'RMSE':float(np.sqrt(E[k].mean())),'MAE':float(np.abs(p-y).mean())}
    def add(label,k,b):
        e=E[b]-E[k];v=e.mean(0);bt=v[idx].mean(1)/np.where(dv>1e-12,dv,np.nan);D[label]={'arm':k,'reference':b,'delta_R2':float(v.mean()/den),'CI95':np.nanpercentile(bt,[2.5,97.5]).tolist(),'positive_seeds':int(np.sum(e.mean(1)>0))}
    for k in P:
        if k!='FTIR/Full':add(k+' vs Full',k,'FTIR/Full')
    for k in P:
        if k.startswith('Residual/'):add(k+' vs Fixed base',k,'FTIR/Fixed residual base')
        if k.startswith(('Direct/','Block/','Ensemble/','Ensemble50/','Residual/')):
            method,v=k.split('/',1)
            if v in ('RDKit','Polymer','Chain','All') or v.startswith('Chain ') and v!='Chain mask':
                ctrl='Chain mask' if v.startswith('Chain ') else ('All masks' if v=='All' else v+' mask')
                if method+'/'+ctrl in P:add(k+' vs mask',k,method+'/'+ctrl)
        if k.startswith(('Direct/Drop ','Block/Drop ')):
            method,v=k.split('/',1);add(method+'/necessity/'+v[5:],method+'/Chain',k)
        if k.startswith('Window drop/'):
            name=k.split('/')[1];add('Window necessity/'+name,'FTIR/Full',k)
            add('Window enhance vs drop/'+name,'Window enhance/'+name,k)
    return S,D

def validate_reference(m,d,a,P,rec,root):
    if a.self_test:return {'status':'synthetic'}
    path=Path(a.reference_19a_json or root/'4_latent_19a_outputs'/'4_latent_19a_property_learnability_audit.json')
    if not path.is_file():
        if a.reference_19a_json:raise FileNotFoundError(path)
        return {'status':'19a JSON not found; historical reference not verified'}
    j=json.loads(path.read_text(encoding='utf-8-sig'))
    if j.get('experiment')!='4_latent_19a_property_learnability_audit' or j.get('target')!=a.target or j['cohort']['Item']!=d['ids'].tolist() or not np.allclose(j['cohort']['actual_log10'],d['y'],atol=1e-7,rtol=0):raise ValueError('19a reference cohort/target mismatch')
    for k in ('Dataset_sha256','graphs_sha256','manifest_sha256'):
        if j['source'][k]!=d['source'][k]:raise ValueError('19a source mismatch '+k)
    if j['parameters']['preprocess']!=a.preprocess:raise ValueError('19a preprocess mismatch')
    old={int(s):np.asarray(p,float) for s,p in zip(j['parameters']['seeds'],j['OOF_predictions']['FTIR/Full/nested'])};of={(r['seed'],r['fold']):r for r in j['outer_folds']}
    dif=[];alpha_matches=[]
    for r in rec:
        v=of.get((r['seed'],r['fold']))
        if v is None or sorted(v['test_items'])!=sorted(r['test_items']):raise ValueError('19a fold mismatch')
        alpha_matches.append(v['views']['FTIR']['Full/nested']['ridge_alpha']==r['chosen']['FTIR/Full']['config'][0])
    for i,s in enumerate(a.seeds):dif.append(float(np.max(np.abs(P['FTIR/Full'][i]-old[s]))))
    return {'status':'verified sources and fold IDs','path':str(path),'sha256':m.sha(path),'historical_R2':j['summary']['FTIR/Full/nested']['mean_R2'],'max_abs_OOF_difference':max(dif),'same_alpha_folds':sum(alpha_matches),'n_folds':len(rec),'exact_reproduction':max(dif)<1e-6}

def plot(d,S,D,a,path):
    plt.rcParams.update({'font.size':8.5,'axes.titlesize':10,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85,'legend.fontsize':7,'xtick.labelsize':8,'ytick.labelsize':8,'figure.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(12.4,11.4),layout='constrained');ax=axs.ravel();R=lambda k:S[k]['mean_R2'];base=R('FTIR/Full')
    def line(aa,method,dims,color,label):aa.plot(dims,[R(f'{method}/{k}') for k in dims],'-o',ms=3.5,lw=1.4,c=color,label=label)
    aa=ax[0]
    for j,name in enumerate(('PCA unscaled','PCA scaled')):
        x=a.pca_dims;line(aa,name,x,COL[j],name);aa.scatter([max(x)+8],[R(name+'/all')],marker='D',c=COL[j],s=19)
    aa.axhline(base,ls='--',c=COL[3],label='Full Ridge');aa.set(title='a | PCA capacity and scaling',xlabel='Requested PCs (all = fold rank)',ylabel='Mean OOF R²',xticks=a.pca_dims+[max(a.pca_dims)+8],xticklabels=[str(k) for k in a.pca_dims]+['all']);aa.legend()
    aa=ax[1];line(aa,'PLS',a.pls_dims,COL[1],'PLS');line(aa,'ElasticNet',a.enet_dims,COL[2],'Elastic Net');aa.axhline(base,ls='--',c=COL[3],label='Full Ridge');aa.set(title='b | Supervised FTIR compression',xlabel='Requested dimensions',ylabel='Mean OOF R²');aa.legend()
    aa=ax[2];keys=['FTIR/Full','PCA unscaled/nested','PCA scaled/nested','PLS/nested','ElasticNet/nested','FTIR/Nested selected'];labels=['Full','PCA raw','PCA scaled','PLS','EN','Selected'];aa.barh(np.arange(len(keys)),[R(k) for k in keys],color=[COL[3],COL[0],COL[0],COL[1],COL[2],COL[4]]);aa.set(yticks=np.arange(len(keys)),yticklabels=labels,xlabel='Mean OOF R²',title='c | Nested FTIR selection');aa.invert_yaxis();aa.axvline(base,ls='--',c='#263b49',lw=.8)
    views=['RDKit','Polymer','Chain','Chain Geometry','Chain Size','Chain Betti numbers','Chain N5','All'];short=['RDKit','Polymer','Chain','Geometry','Size','Betti','N5','All']
    def bars(aa,views,labels,methods,title):
        xx=np.arange(len(views));w=.8/len(methods)
        for i,method in enumerate(methods):aa.bar(xx+(i-(len(methods)-1)/2)*w,[R(method+'/'+v) for v in views],w,color=COL[i],label=method)
        aa.axhline(base,c='#263b49',ls='--',lw=.85,label='Full FTIR');aa.set(xticks=xx,xticklabels=labels,title=title,ylabel='Mean OOF R²');aa.tick_params(axis='x',rotation=40);aa.legend(ncol=2)
    bars(ax[3],views,short,['Direct','Block'],'d | Full FTIR: feature fusion')
    bars(ax[4],views,short,['Ensemble','Residual'],'e | Prediction fusion / residual')
    def forest(aa,keys,labels,title,xlabel):
        vv=[D[k] for k in keys];y=np.arange(len(keys));v=np.array([r['delta_R2'] for r in vv]);ci=np.array([r['CI95'] for r in vv]);aa.barh(y,v,color=np.where(v>=0,COL[1],COL[2]),alpha=.8);aa.hlines(y,ci[:,0],ci[:,1],color='#263b49',lw=.8);aa.plot(ci[:,0],y,'|',c='#263b49',ms=4);aa.plot(ci[:,1],y,'|',c='#263b49',ms=4);aa.axvline(0,c='#777777',lw=.8);aa.set(yticks=y,yticklabels=labels,title=title,xlabel=xlabel);aa.invert_yaxis()
    forest(ax[5],['Block/'+v+' vs mask' for v in views],short,'f | Numeric gain beyond masks','ΔR² (block vs matched mask)')
    kk=['N1','N3','N5','Geometry','Topology','Size','Shape','Backbone angles','Conformer variation','Contacts','Betti numbers','Energy'];forest(ax[6],['Block/necessity/'+k for k in kk],kk,'g | Chain necessity given full FTIR','ΔR² (full minus drop)')
    aa=ax[7];ks=list(WINDOWS);xx=np.arange(len(ks));aa.bar(xx-.22,[D['Window necessity/'+k]['delta_R2'] for k in ks],.42,color=COL[0],label='Full − drop');aa.bar(xx+.22,[D['Window enhance/'+k+' vs Full']['delta_R2'] for k in ks],.42,color=COL[1],label='Enhance − full');aa.axhline(0,c='#263b49',lw=.8);aa.set(title='h | Local FTIR windows',xticks=xx,xticklabels=ks,ylabel='ΔR²',xlabel='Wavenumber (cm⁻¹)');aa.tick_params(axis='x',rotation=40);aa.legend()
    keys=['Direct/nested','Block/nested','Ensemble/nested','Residual/nested','Nested best overall'];forest(ax[8],[k+' vs Full' for k in keys],['Direct','Block','Ensemble','Residual','Overall'],'i | Nested gain vs full FTIR','ΔR² (paired 95% CI)')
    for aa in ax:aa.set_box_aspect(1);aa.grid(alpha=.14,axis='y');aa.set_axisbelow(True)
    fig.suptitle('4_latent_19b | Full-spectrum conditional CO₂ learnability'+(' [SYNTHETIC SELF-TEST]' if a.self_test else '')+f'\n{len(d["ids"])} polymer Items · {len(a.seeds)} × {a.outer_folds} outer folds · {a.inner_folds} inner folds',fontsize=14,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=parse();root=Path(__file__).resolve().parent;t=time.time();m,mp=import19(a,root)
    with threadpool_limits(limits=a.threads):
        folds,d,src=m.load(a,root);print(f'[19b] {len(d["ids"])} Items / {len(d["X"])} spectra',flush=True);P,rec=run(m,folds,d,a);S,D=summary(d['y'],P,a);audit=validate_reference(m,d,a,P,rec,root)
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_18c_17e':src,'reference_19a_script':{'path':str(mp),'sha256':m.sha(mp)},'reference_19a_audit':audit,'coverage':d['coverage'],'cohort':{'Item':d['ids'],'actual_log10':d['y'],'n_spectra':len(d['X'])},'raw_dims':{k:v.shape[1] for k,v in m.blocks(d).items()},'wavenumber_cm-1':d['grid'],'chain_groups':{k:{'indices':v,'n_features':len(v)} for k,v in m.groups().items()},'windows':{k:{'range_cm-1':v,'n_grid_points':int(((d['grid']>=v[0])&(d['grid']<=v[1])).sum())} for k,v in WINDOWS.items()},'summary':S,'paired_contrasts':D,'outer_folds':rec,'OOF_predictions':P,'max_full_rank_pca_equivalence_error':max(r['equivalence_max_abs'] for r in rec),'historical_context_only':{'14g':.403473,'17e':.459933,'18b':.470105,'19a_full_FTIR':.44572686},'elapsed_seconds':time.time()-t,'caveats':['Polymer-mean FTIR and original-column scaling match 19a, not 14g. Historical results are contextual only.','Unscaled full-rank PCA and Full Ridge must agree at identical alpha; score standardization changes the regularization geometry. Requested components are capped by training numerical rank.','Direct concatenation and block Ridge use linear kernels; block weight multiplies the Gram matrix after scaling by FTIR trace / parent full block trace. Subgroups and mask controls use parent normalization. All is a single aggregate structural block, not independently tuned per modality.','Each arm independently selects hyperparameters in inner folds. Paired mask and drop comparisons therefore compare tuned procedures, not fixed coefficients.','Residual learner uses additional within-training cross-fitting with fixed FTIR alpha; compare against both fixed residual base and nested Full Ridge. Ensemble weights and both alphas selected only in inner folds; Ensemble50 is a fixed blend control.','Window enhancement weights multiply the original standardized spectral Gram contribution, not measured intensity. Windows are post-19a candidates on the same dataset, not independent validation.','Fixed arm curves and contrasts exploratory; overall nested selector estimates a selection procedure, not best outer score.','Paired bootstrap resamples Items and averages seed errors; descriptive CI, no retraining uncertainty or multiplicity adjustment. Overlapping Chain groups not additive.','FTIR/Chain missing flags retained in matching drop comparisons. WPSMILES proxy and isolated oligomer limitations remain.']}
    out=Path(a.out_dir) if a.out_dir else root/('4_latent_19b_synthetic_outputs' if a.self_test else '4_latent_19b_outputs');out.mkdir(parents=True,exist_ok=True);png=out/f'{NAME}.png';js=out/f'{NAME}.json';plot(d,S,D,a,png);data=json.dumps(m.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(data)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined PNG + JSON exceeds 10 MB')
    js.write_bytes(data)
    for k in ('FTIR/Full','FTIR/Nested selected','Direct/nested','Block/nested','Ensemble/nested','Residual/nested','Nested best overall'):print(f'  {k}: R2={S[k]["mean_R2"]:.6f}',flush=True)
    print(f'[19b] Full-rank PCA equivalence max error={report["max_full_rank_pca_equivalence_error"]:.3e}; 19a audit={audit}',flush=True);print(f'[19b] Saved {png} + {js} | {(len(data)+png.stat().st_size)/1e6:.3f} MB',flush=True)
    if a.self_test:print('[19b] SELF-TEST PASSED (synthetic only)',flush=True)

if __name__=='__main__':main()
