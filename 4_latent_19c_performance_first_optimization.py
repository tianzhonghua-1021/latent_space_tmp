#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""19c | Performance-first CO2 optimization. Reuse 19a/19b and corrected 17e.
Strict nested group CV, train-only residual cross-fitting, matched controls.
One PNG (600 dpi) and one JSON, combined <10 MB.
"""
from __future__ import annotations
import argparse, importlib.util, json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
NAME='4_latent_19c_performance_first_optimization'
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']
OLD=[1.,10.,100.,1000.]
SPECTRAL={'Full':(1.,1.),'W1120x2':(2.,1.),'W1120x4':(4.,1.),'W1120x8':(8.,1.),'W3200x2':(1.,2.),'Dual4x2':(4.,2.)}
VIEWS=['Chain','N5','N3+N5','Geometry','All'];PRIMARY=['Chain','N5','All']

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--residual-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dpi',type=int,default=600);p.add_argument('--self-test',action='store_true');p.add_argument('--no-nonlinear',action='store_true')
    for k,v in [('base-alphas',[10,30,100,300,1000]),('residual-alphas',[30,100,300]),('structure-alphas',[10,30,100,300,1000]),('correction-weights',[.5,1,1.5]),('blend-weights',[.25,.5,.75]),('block-weights',[.1,.3,1,3])]:p.add_argument('--'+k,nargs='+',type=float,default=v)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_')
    for k in ('input-dir','reference-script','reference-14e','reference-14f','manifest','reference-16a','reference-17e','reference-18c','reference-19a','reference-19b','reference-19b-json','checkpoint','embedding-npz','polymer-embeddings','out-dir'):p.add_argument('--'+k)
    a=p.parse_args();a.allow_no_manifest=False
    if a.self_test:
        a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.residual_folds=2;a.bootstrap=100;a.dpi=150;a.base_alphas=[30,100,300];a.residual_alphas=[100];a.structure_alphas=[10,100,1000];a.correction_weights=[.5,1];a.block_weights=[.3,1]
    for k in ('base_alphas','residual_alphas','structure_alphas','correction_weights','blend_weights','block_weights'):
        v=sorted(set(getattr(a,k)));setattr(a,k,v)
        if not v or not all(np.isfinite(x) and x>0 for x in v):p.error('Invalid '+k)
    if min(a.outer_folds,a.inner_folds,a.residual_folds)<2 or min(a.threads,a.bootstrap,a.dpi)<1 or len(set(a.seeds))!=len(a.seeds) or 100 not in a.residual_alphas or 1 not in a.correction_weights or max(a.blend_weights)>=1:p.error('Invalid configuration; require residual alpha 100 and correction weight 1')
    if a.embedding_npz and a.polymer_embeddings:p.error('Specify only one embedding source')
    return a

def imp(path,name):
    p=Path(path).resolve();s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m,p

def mixed(A,B,L):
    # Centered median-distance RBF, matched linear trace, fixed 50:50 mix.
    if not A.shape[1]:return L
    aa=(A*A).sum(1);bb=(B*B).sum(1);D=np.maximum(aa[:,None]+aa[None,:]-2*A@A.T,0);E=np.maximum(bb[:,None]+aa[None,:]-2*B@A.T,0)
    v=D[np.triu_indices(len(A),1)];v=v[v>1e-12]
    if not len(v):return L
    g=1/np.median(v);K=np.exp(-g*D);J=np.exp(-g*E);c=K.mean(0);mu=c.mean();K=K-K.mean(1)[:,None]-c[None,:]+mu;J=J-J.mean(1)[:,None]-c[None,:]+mu
    if np.trace(K)<=1e-12:return L
    w=np.trace(L[0])/np.trace(K);return (.5*(L[0]+w*K),.5*(L[1]+w*J))

def spectral(m,b,X,d,tr,te):
    F,H,M,N,ix=m.prep(X['FTIR'],tr,te);w=d['grid'][ix];j=(w>=1120)&(w<=1200);k=(w>=3200)&(w<=3400)
    if not j.any() or not k.any():raise ValueError('Missing sensitive spectral windows')
    g0=b.gram(np.c_[F[:,~(j|k)],M],np.c_[H[:,~(j|k)],N]);g1=b.gram(F[:,j],H[:,j]);g2=b.gram(F[:,k],H[:,k]);full=b.gram(np.c_[F,M],np.c_[H,N])
    K={v:b.plus(g0,b.scale(g1,x),b.scale(g2,z)) for v,(x,z) in SPECTRAL.items()};K['Full']=full
    return K,np.c_[F,M],np.c_[H,N]

def structures(m,b,X,tr,te,a):
    lin={};mix={};mask={}
    for v in ['RDKit','Polymer','Chain']:
        A,B,M,N,ix=m.prep(X[v],tr,te);lin[v]=b.gram(A,B);mask[v]=b.gram(M,N)
        if not a.no_nonlinear:mix[v]=mixed(A,B,lin[v])
    A,B,M,N,ix=m.prep(X['Chain'],tr,te);gs=m.groups()
    for v,idx in [('N5',gs['N5']),('N3+N5',np.r_[gs['N3'],gs['N5']]),('Geometry',gs['Geometry'])]:
        j=np.isin(ix,idx);lin[v]=b.gram(A[:,j],B[:,j]);mask[v]=mask['Chain']
        if not a.no_nonlinear:mix[v]=mixed(A[:,j],B[:,j],lin[v])
    for dic in [lin,mask]+([] if a.no_nonlinear else [mix]):dic['All']=b.plus(*(dic[v] for v in ['RDKit','Polymer','Chain']))
    G={};C={}
    for v in VIEWS:
        for k,dic in [('linear',lin),('mixed',mix)]:
            if v in dic and (k=='linear' or v in PRIMARY):G[v,k]=b.plus(dic[v],mask[v]);C[v,k]=mask[v]
    return G,C

def crossfit(m,b,folds,d,X,tr,a,seed):
    y=d['y'];pos={int(g):i for i,g in enumerate(tr)};P={(v,al):np.full(len(tr),np.nan) for v in SPECTRAL for al in a.residual_alphas}
    for it,iv in folds(d,seed,a.residual_folds,tr):
        b.checksplit(it,iv,tr);jj=[pos[int(g)] for g in iv];K,A,B=spectral(m,b,X,d,it,iv)
        for v,g in K.items():
            q=m.ridge_grid(A,B,y[it],a.residual_alphas) if v=='Full' else b.dual(*g,y[it],a.residual_alphas)
            for al,p in q.items():
                if np.isfinite(P[v,al][jj]).any():raise ValueError('Duplicate residual OOF')
                P[v,al][jj]=p
    if not all(np.isfinite(v).all() for v in P.values()):raise ValueError('Incomplete residual OOF')
    return {k:y[tr]-p for k,p in P.items()}

def evaluate(m,b,folds,d,X,tr,te,a,seed):
    y=d['y'][tr];K,A,H=spectral(m,b,X,d,tr,te);G,C=structures(m,b,X,tr,te,a);P={};B={};M={}
    def put(k,c,q,base=None,mask=None):
        c=tuple(c);P.setdefault(k,{})[c]=q
        if base is not None:B[k,c]=base;M[k,c]=mask
    ba=sorted(set(a.base_alphas+a.residual_alphas+OLD));sa=sorted(set(a.structure_alphas+OLD))
    fp={v:(m.ridge_grid(A,H,y,ba) if v=='Full' else b.dual(*g,y,ba)) for v,g in K.items()}
    for v,q in fp.items():
        for al in a.base_alphas:put('FTIR/'+v,(al,),q[al])
        put('FTIR100/'+v,(100.,),q[100.])
    for al in OLD:put('Reference/Full nested',(al,),fp['Full'][al])
    put('Reference/Fixed100',(100.,),fp['Full'][100.])
    for v in ['W1120x2','W1120x4','W1120x8']:
        for al in OLD:put('Reference/W1120',(v,al),fp[v][al])
    res=crossfit(m,b,folds,d,X,tr,a,seed+541)
    for (v,kind),g in G.items():
        c=C[v,kind];sy=b.dual(*g,y,sa);sm=b.dual(*c,y,sa)
        if v in PRIMARY and kind=='linear':
            rr=b.dual(*g,res['Full',100.],OLD);rm=b.dual(*c,res['Full',100.],OLD)
            for al in OLD:
                f=fp['Full'][100.];put('Reference/Residual '+v,(al,),f+rr[al],f,f+rm[al])
                for fa in OLD:
                    f=fp['Full'][fa];put('Reference/Ensemble50 '+v,(fa,al),.5*(f+sy[al]),f,.5*(f+sm[al]))
        for f in SPECTRAL:
            if kind=='mixed' and f not in ['Full','W1120x4']:continue
            for fa in a.residual_alphas:
                fq=fp[f][fa];r=res[f,fa];rr=b.dual(*g,r,a.structure_alphas);rm=b.dual(*c,r,a.structure_alphas)
                for al in a.structure_alphas:
                    for w in a.correction_weights:
                        put('Residual/'+v,(f,kind,fa,al,w),fq+w*rr[al],fq,fq+w*rm[al])
                        if fa==100 and w==1 and kind=='linear':put('Residual100/'+v,(f,al),fq+rr[al],fq,fq+rm[al])
                    for w in a.blend_weights:put('Ensemble/'+v,(f,kind,fa,al,w),(1-w)*fq+w*sy[al],fq,(1-w)*fq+w*sm[al])
            if v not in PRIMARY or f not in ['Full','W1120x4','Dual4x2']:continue
            fac=np.trace(K[f][0])/max(np.trace(g[0]),1e-12)
            for w in a.block_weights:
                q=b.dual(*b.plus(K[f],b.scale(g,w*fac)),y,a.residual_alphas);qm=b.dual(*b.plus(K[f],b.scale(c,w*fac)),y,a.residual_alphas)
                for al in a.residual_alphas:put('Block/'+v,(f,kind,w,al),q[al],fp[f][al],qm[al])
    return P,B,M

def run(m,b,folds,d,a):
    X=m.blocks(d);ids=np.asarray(d['ids'],str);y=d['y'];n=len(y);P={};B={};M={};rec=[]
    if not a.self_test and (n!=129 or len(d['X'])!=854 or {k:v.shape[1] for k,v in X.items()}!={'FTIR':714,'RDKit':10,'Polymer':128,'Chain':291}):raise ValueError('Unexpected cohort or feature dimensions')
    mf={(int(r['seed']),int(r['fold'])):sorted(map(str,r['test_items'])) for r in d['manifest']['outer_folds']} if d.get('manifest') else None
    if not a.self_test and mf is None:raise ValueError('14f manifest required')
    def save(dest,k,si,te,p):
        if k not in dest:dest[k]=np.full((len(a.seeds),n),np.nan)
        if not np.isfinite(p).all() or np.isfinite(dest[k][si,te]).any():raise ValueError('Invalid OOF '+k)
        dest[k][si,te]=p
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(n,int)
        for f,(tr,te) in enumerate(folds(d,seed,a.outer_folds)):
            tr=np.asarray(tr,int);te=np.asarray(te,int);b.checksplit(tr,te,np.arange(n));seen[te]+=1
            if mf is not None and mf.get((seed,f))!=sorted(ids[te].tolist()):raise ValueError('14f fold mismatch')
            print(f'[19c] seed={seed} fold={f+1}/{a.outer_folds} train={len(tr)} test={len(te)}',flush=True)
            ins=seed*101+17*f+71;L={};ivall=[]
            for j,(it,iv) in enumerate(folds(d,ins,a.inner_folds,tr)):
                b.checksplit(it,iv,tr);ivall.extend(iv);q,_,_=evaluate(m,b,folds,d,X,it,iv,a,ins+109*j)
                for k,cs in q.items():
                    for c,p in cs.items():L[k,c]=L.get((k,c),0.)+float(np.sum((p-y[iv])**2))
            if not np.array_equal(np.sort(ivall),np.sort(tr)):raise ValueError('Incomplete inner coverage')
            q,base,mask=evaluate(m,b,folds,d,X,tr,te,a,seed+1009*f+99991)
            if set(L)!={(k,c) for k,cs in q.items() for c in cs}:raise ValueError('Candidate mismatch')
            r={'seed':seed,'fold':f,'train_items':ids[tr].tolist(),'test_items':ids[te].tolist(),'chosen':{}};picked={}
            def select(label,cs):
                k,c=min(cs,key=lambda z:L[z]);save(P,label,si,te,q[k][c]);picked[label]=(k,c);r['chosen'][label]={'arm':k,'config':c,'inner_MSE':L[k,c]/len(tr)}
                if (k,c) in base:save(B,label,si,te,base[k,c]);save(M,label,si,te,mask[k,c])
                elif label=='Nested overall':save(B,label,si,te,q[k][c]);save(M,label,si,te,q[k][c])
            for k,cs in q.items():select(k,[(k,c) for c in cs])
            select('FTIR/Nested selected',[(k,c) for k,c in L if k.startswith('FTIR/')])
            for meth in ['Residual','Ensemble','Block']:
                cs=[(k,c) for k,c in L if k.startswith(meth+'/') and k.split('/',1)[1] in PRIMARY]
                select(meth+'/Primary nested',cs);select(meth+'/Linear nested',[(k,c) for k,c in cs if c[1]=='linear'])
                if not a.no_nonlinear:select(meth+'/Mixed nested',[(k,c) for k,c in cs if c[1]=='mixed'])
            select('Nested overall',[(k,c) for k,c in L if k.startswith('FTIR/') or (k.startswith(('Residual/','Ensemble/','Block/')) and k.split('/',1)[1] in PRIMARY)])
            def average(label,parts):
                cs=[picked[k] for k in parts];save(P,label,si,te,np.mean([q[k][c] for k,c in cs],0));r['chosen'][label]={'components':parts}
                if all(z in base for z in cs):save(B,label,si,te,np.mean([base[z] for z in cs],0));save(M,label,si,te,np.mean([mask[z] for z in cs],0))
            average('Consensus/19b references',['Reference/Residual Chain','Reference/Residual N5','Reference/Ensemble50 All'])
            average('Consensus/Enhanced residual',['Residual100/Chain','Residual100/N5','Residual100/All'])
            average('Consensus/Primary methods',['Residual/Primary nested','Ensemble/Primary nested','Block/Primary nested'])
            average('Consensus/N5 and All',['Residual/N5','Ensemble/All'])
            for v in PRIMARY:
                k='Residual100/'+v
                select('Focused/'+v+'/Full100',[(k,c) for c in q[k] if c[0]=='Full']);select('Focused/'+v+'/W1120-100',[(k,c) for c in q[k] if c[0].startswith('W1120')])
            rec.append(r)
        if not np.all(seen==1):raise ValueError('Incomplete outer coverage')
    if not all(np.isfinite(v).all() for dest in [P,B,M] for v in dest.values()):raise ValueError('Incomplete OOF arrays')
    return P,B,M,rec

def summarize(y,P,B,M,a):
    E={k:(p-y)**2 for k,p in P.items()};den=np.var(y);idx=np.random.default_rng(1903).integers(0,len(y),size=(a.bootstrap,len(y)));dv=np.var(y[idx],axis=1);S={};D={}
    for k,p in P.items():
        r=1-E[k].mean(1)/den;S[k]={'mean_R2':float(r.mean()),'seed_R2':r,'RMSE':float(np.sqrt(E[k].mean())),'MAE':float(np.abs(p-y).mean())}
    def add(label,k,ref,p):
        e=(p-y)**2-E[k];v=e.mean(0);bt=v[idx].mean(1)/np.where(dv>1e-12,dv,np.nan);D[label]={'arm':k,'reference':ref,'delta_R2':float(v.mean()/den),'CI95':np.nanpercentile(bt,[2.5,97.5]),'positive_seeds':int((e.mean(1)>0).sum()),'improved_items':int((v>0).sum()),'reference_R2':float(1-np.mean((p-y)**2)/den)}
    for k in P:
        for ref,suffix in [('Reference/Fixed100',' vs Fixed100'),('Reference/Full nested',' vs Nested FTIR'),('Reference/Residual Chain',' vs 19b residual Chain')]:
            if k!=ref:add(k+suffix,k,ref,P[ref])
        if k in B:add(k+' vs matched FTIR',k,'same spectral base and alpha',B[k]);add(k+' vs matched mask',k,'same configuration, structure numeric block removed',M[k])
    return S,D

def validate(m,d,a,P,rec,root):
    if a.self_test:return {'status':'synthetic'}
    p=Path(a.reference_19b_json or root/'4_latent_19b_outputs'/'4_latent_19b_full_spectrum_conditional_learnability.json');j=json.loads(p.read_text(encoding='utf-8-sig'))
    if j['experiment']!='4_latent_19b_full_spectrum_conditional_learnability' or j['target']!=a.target or j['cohort']['Item']!=d['ids'].tolist() or not np.allclose(j['cohort']['actual_log10'],d['y'],atol=1e-7,rtol=0):raise ValueError('19b cohort/target mismatch')
    for k in ['Dataset_sha256','graphs_sha256','manifest_sha256']:
        if j['source'][k]!=d['source'][k]:raise ValueError('19b source mismatch '+k)
    for k in ['preprocess','seeds','outer_folds','inner_folds','residual_folds']:
        if j['parameters'][k]!=getattr(a,k):raise ValueError('19b protocol mismatch '+k)
    of={(r['seed'],r['fold']):r for r in j['outer_folds']}
    for r in rec:
        if sorted(of[r['seed'],r['fold']]['test_items'])!=sorted(r['test_items']):raise ValueError('19b fold mismatch')
    pairs={'Reference/Full nested':'FTIR/Full','Reference/Fixed100':'FTIR/Fixed residual base','Reference/W1120':'Window enhance/1120-1200','Reference/Residual Chain':'Residual/Chain','Reference/Residual N5':'Residual/Chain N5','Reference/Ensemble50 All':'Ensemble50/All'};result={}
    for k,v in pairs.items():
        diff=float(np.max(np.abs(np.asarray(j['OOF_predictions'][v],float)-P[k])));result[k]={'old_arm':v,'old_R2':j['summary'][v]['mean_R2'],'max_abs_OOF_difference':diff,'exact_reproduction':diff<1e-6}
    if not all(result[k]['exact_reproduction'] for k in ['Reference/Full nested','Reference/Fixed100']):raise ValueError('FTIR reference reproduction failed; check source and software versions')
    return {'status':'verified source hashes, labels and folds','path':str(p),'sha256':m.sha(p),'arms':result}

def plot(d,S,D,a,path):
    plt.rcParams.update({'font.size':8.5,'axes.titlesize':10,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85,'legend.fontsize':7,'xtick.labelsize':8,'ytick.labelsize':8,'figure.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(12.6,11.5),layout='constrained');ax=axs.ravel();R=lambda k:S[k]['mean_R2'];base=R('Reference/Fixed100');ref=R('Reference/Residual Chain')
    def hbar(aa,keys,labels,title,color):
        xx=np.arange(len(keys));aa.barh(xx,[R(k) for k in keys],color=color);aa.set(yticks=xx,yticklabels=labels,title=title,xlabel='Mean OOF R²');aa.invert_yaxis();aa.axvline(base,c='#263b49',ls='--',lw=.85);aa.axvline(ref,c=COL[3],ls=':',lw=.9)
    tags=list(SPECTRAL);labels=['Full','1120×2','1120×4','1120×8','3200×2','Dual']
    hbar(ax[0],['FTIR100/'+k for k in tags],labels,'a | Fixed α=100 spectra',COL[0]);hbar(ax[1],['FTIR/'+k for k in tags]+['FTIR/Nested selected'],labels+['Selected'],'b | FTIR alpha selection',COL[0])
    xx=np.arange(len(PRIMARY));aa=ax[2]
    for i,(tag,l) in enumerate([('Full100','Full α100'),('W1120-100','1120 enhanced')]):aa.bar(xx+(i-.5)*.35,[R(f'Focused/{v}/{tag}') for v in PRIMARY],.35,color=COL[i],label=l)
    aa.set(xticks=xx,xticklabels=PRIMARY,title='c | Focused residual',ylabel='Mean OOF R²');aa.axhline(base,c='#263b49',ls='--',lw=.85);aa.axhline(ref,c=COL[3],ls=':',lw=.9);aa.legend()
    hbar(ax[3],['Residual/'+v for v in VIEWS],VIEWS,'d | Residual optimization',COL[1]);hbar(ax[4],['Ensemble/'+v for v in VIEWS],VIEWS,'e | Ensemble optimization',COL[0]);hbar(ax[5],['Block/'+v for v in PRIMARY],PRIMARY,'f | Block kernel fusion',COL[2])
    def forest(aa,keys,labels,title,suffix):
        rows=[D[k+suffix] for k in keys];x=np.array([r['delta_R2'] for r in rows]);ci=np.array([r['CI95'] for r in rows]);yy=np.arange(len(x));aa.barh(yy,x,color=np.where(x>=0,COL[1],COL[2]),alpha=.85);aa.hlines(yy,ci[:,0],ci[:,1],color='#263b49',lw=.9);aa.plot(ci[:,0],yy,'|',c='#263b49',ms=4);aa.plot(ci[:,1],yy,'|',c='#263b49',ms=4);aa.axvline(0,c='#777777',lw=.8);aa.set(yticks=yy,yticklabels=labels,title=title,xlabel='ΔR² (paired 95% CI)');aa.invert_yaxis()
    ks=['Residual/Primary nested','Ensemble/Primary nested','Block/Primary nested'];forest(ax[6],ks,['Residual','Ensemble','Block'],'g | Gain vs matched FTIR',' vs matched FTIR')
    hbar(ax[7],['Reference/Residual Chain','Reference/Residual N5','Reference/Ensemble50 All','Consensus/19b references','Consensus/Enhanced residual','Consensus/Primary methods','Consensus/N5 and All'],['19b Chain','19b N5','19b All 50:50','19b mean','Enhanced mean','Method mean','N5 + All'],'h | Consensus predictors',[COL[4]]*3+[COL[3]]*4)
    ks=['Residual/Primary nested','Ensemble/Primary nested','Block/Primary nested','Nested overall','Consensus/Primary methods','Consensus/N5 and All'];forest(ax[8],ks,['Residual','Ensemble','Block','Overall','Method mean','N5 + All'],'i | Gain vs 19b Chain residual',' vs 19b residual Chain')
    for aa in ax:aa.set_box_aspect(1);aa.grid(alpha=.14,axis='y');aa.set_axisbelow(True)
    fig.suptitle('4_latent_19c | Performance-first CO₂ optimization'+(' [SYNTHETIC SELF-TEST]' if a.self_test else '')+f'\n{len(d["ids"])} polymer Items · {len(a.seeds)} × {a.outer_folds} outer folds · {a.inner_folds} inner folds',fontsize=14,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=parse();root=Path(__file__).resolve().parent;t=time.time();m,mp=imp(a.reference_19a or root/'4_latent_19a_property_learnability_audit.py','stage19c_19a');b,bp=imp(a.reference_19b or root/'4_latent_19b_full_spectrum_conditional_learnability.py','stage19c_19b')
    with threadpool_limits(limits=a.threads):
        folds,d,src=m.load(a,root);P,B,M,rec=run(m,b,folds,d,a);S,D=summarize(d['y'],P,B,M,a);audit=validate(m,d,a,P,rec,root)
    counts={k:dict(Counter(str(r['chosen'][k].get('config',r['chosen'][k].get('components'))) for r in rec)) for k in rec[0]['chosen']};ranked=sorted(S,key=lambda k:S[k]['mean_R2'],reverse=True)
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_18c_17e':src,'reference_scripts':{'19a':{'path':str(mp),'sha256':m.sha(mp)},'19b':{'path':str(bp),'sha256':m.sha(bp)}},'reference_19b_audit':audit,'coverage':d['coverage'],'cohort':{'Item':d['ids'],'actual_log10':d['y'],'n_spectra':len(d['X'])},'spectral_weights':SPECTRAL,'structure_views':VIEWS,'chain_groups':m.groups(),'summary':S,'paired_contrasts':D,'outer_folds':rec,'selection_counts':counts,'OOF_predictions':P,'matched_FTIR_OOF':B,'matched_mask_OOF':M,'exploratory_ranked_arms':ranked,'elapsed_seconds':time.time()-t,'caveats':['Same 129-Item dataset as 19a/b; choices informed by prior results. No independent external validation. Ranking fixed arms by outer R2 is exploratory.','FTIR window weights multiply kernel contribution (feature scaling sqrt(weight)), not measured intensity.','Residual labels cross-fitted within each training subset at candidate fixed alpha and spectral weighting; same base configuration predicts held-out samples.','Mixed kernel is 50:50 linear and median-distance RBF with matched training trace; masks remain linear. All combines raw structure blocks.','Matched controls use chosen arm parameters without retuning; mask-only removes numeric kernel and retains original normalization. Not causal effects.','Reference arms re-run 19b choices; actual recomputed OOF, not historical constants. Discrepancies recorded.','Bootstrap resamples Items averaging seed errors; descriptive intervals, no retraining uncertainty or multiple-comparison correction.','Consensus uses prespecified equal weights over inner-selected components, no outer-score-based ensembling. No property-conditioned decomposition in this performance-first stage.']}
    out=Path(a.out_dir) if a.out_dir else root/('4_latent_19c_synthetic_outputs' if a.self_test else '4_latent_19c_outputs');out.mkdir(parents=True,exist_ok=True);png=out/f'{NAME}.png';js=out/f'{NAME}.json';plot(d,S,D,a,png);data=json.dumps(m.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(data)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined PNG + JSON exceeds 10 MB')
    js.write_bytes(data)
    for k in ranked[:10]:print(f'  {k}: R2={S[k]["mean_R2"]:.6f}',flush=True)
    print(f'[19c] nested overall R2={S["Nested overall"]["mean_R2"]:.6f}; 19b audit={audit}',flush=True);print(f'[19c] Saved {png} + {js} | {(len(data)+png.stat().st_size)/1e6:.3f} MB',flush=True)
    if a.self_test:print('[19c] SELF-TEST PASSED (synthetic only)',flush=True)

if __name__=='__main__':main()
