#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""19e: focused multiple-kernel optimization. One log10 CO2 label per Item.
Train-fold preprocessing, inner-only selection, same 14f manifest.
Requires original 19a, 19b, 19c, 19d scripts and repaired 17e cache.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import importlib.util,sys
NAME='4_latent_19e_focused_multiple_kernel_optimization'
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']
W=[0,.01,.025,.05,.075,.1,.15,.3]
WW=[.025,.05,.1,.15]
SPEC={'Dual':(4,2),'8x2':(8,2),'8x4':(8,4),'16x2':(16,2),'16x4':(16,4),'4x4':(4,4)}
RATIOS=[0,.25,.5,.75,1]
SUB=['N3G','N3T','N5G','N5T']
PROFILES={'equal':(.25,.25,.25,.25),'geometry':(.5,0,.5,0),'topology':(0,.5,0,.5),'N5-heavy':(.1,.15,.3,.45),'N3-heavy':(.3,.45,.1,.15),'G-heavy':(.4,.1,.4,.1),'T-heavy':(.1,.4,.1,.4)}
def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--residual-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dpi',type=int,default=600);p.add_argument('--self-test',action='store_true');p.add_argument('--skip-raw-kernel',action='store_true')
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_')
    for k in ('input-dir','reference-script','reference-14e','reference-14f','manifest','reference-16a','reference-17e','reference-18c','reference-19a','reference-19b','reference-19c','reference-19d-json','checkpoint','embedding-npz','polymer-embeddings','out-dir'):p.add_argument('--'+k)
    a=p.parse_args();a.allow_no_manifest=False
    if a.self_test:a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.residual_folds=2;a.bootstrap=100;a.dpi=150
    if min(a.outer_folds,a.inner_folds,a.residual_folds)<2 or min(a.threads,a.bootstrap,a.dpi)<1 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid CV settings')
    return a

def imp(p,name):
    p=Path(p).resolve();s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m,p

def raw_kernel(d,tr,te):
    # Uniform weight per Item, mean of all pairwise RBF spectrum similarities.
    X=np.asarray(d['X'],float);inv=np.asarray(d['inv'],int)
    if X.ndim!=2 or inv.shape!=(len(X),) or not np.isfinite(X).all() or np.any(inv<0) or np.any(inv>=len(d['ids'])):raise ValueError('Invalid raw spectra or Item mapping')
    def pack(ids):
        pos=np.full(len(d['ids']),-1,int);pos[ids]=np.arange(len(ids));rows=np.flatnonzero(pos[inv]>=0);j=pos[inv[rows]];cnt=np.bincount(j,minlength=len(ids))
        if (cnt==0).any():raise ValueError('Item has no spectrum')
        H=csr_matrix((1/cnt[j],(j,np.arange(len(j)))),shape=(len(ids),len(j)))
        return X[rows],H
    A,H=pack(tr);B,J=pack(te);mu=np.mean(H@A,axis=0);sd=np.sqrt(np.maximum(np.mean(H@((A-mu)**2),axis=0),0));keep=sd>1e-8*np.maximum(1,np.max(abs(A),axis=0))
    A=np.clip((A[:,keep]-mu[keep])/sd[keep],-50,50);B=np.clip((B[:,keep]-mu[keep])/sd[keep],-50,50)
    D=cdist(A,A,'sqeuclidean');E=cdist(B,A,'sqeuclidean');ds=cdist(H@A,H@A,'sqeuclidean');v=ds[np.triu_indices(len(tr),1)];v=v[v>1e-12];gamma=1/np.median(v) if len(v) else 1.
    K=H@np.exp(-gamma*D)@H.T.toarray();L=J@np.exp(-gamma*E)@H.T.toarray();c=K.mean(0);u=c.mean()
    return K-K.mean(1)[:,None]-c[None,:]+u,L-L.mean(1)[:,None]-c[None,:]+u

def evaluate(m,b,c,d,X,tr,te,a):
    F,H,M,N,ix=m.prep(X['FTIR'],tr,te);g=d['grid'][ix];j=(g>=1120)&(g<=1200);k=(g>=3200)&(g<=3400)
    if not j.any() or not k.any():raise ValueError('Missing spectral window')
    q0=b.gram(np.c_[F[:,~(j|k)],M],np.c_[H[:,~(j|k)],N]);q1=b.gram(F[:,j],H[:,j]);q2=b.gram(F[:,k],H[:,k]);K={s:b.plus(q0,b.scale(q1,u),b.scale(q2,v)) for s,(u,v) in SPEC.items()}
    A,Z,M,N,ix=m.prep(X['Chain'],tr,te);mask=b.gram(M,N);gs=m.groups();groups={'Chain':np.arange(291),'N3':gs['N3'],'N5':gs['N5'],'N3+N5':np.r_[gs['N3'],gs['N5']]}
    for n in ['N3','N5']:
        for tag,fam in [('G','Geometry'),('T','Topology')]:groups[n+tag]=np.intersect1d(gs[n],gs[fam])
    S={};mix={}
    for tag,idx in groups.items():
        z=np.isin(ix,idx);L=b.gram(A[:,z],Z[:,z]);S[tag]=b.plus(L,mask)
        if tag=='N3+N5':mix[tag]=b.plus(c.mixed(A[:,z],Z[:,z],L),mask)
    R=None if a.skip_raw_kernel else raw_kernel(d,tr,te)
    y=d['y'][tr];P={};B={};M={};families={}
    def put(key,fam,p,base=None,ms=None):
        if key in P:raise ValueError('Duplicate candidate '+key)
        P[key]=p;families[key]=fam
        if base is not None:B[key]=base;M[key]=ms
    def pred(g,al=100):return b.dual(*g,y,[float(al)])[float(al)]
    def trace(g):return float(np.trace(g[0]))
    def factor(g,f):return trace(f)/max(trace(g),1e-12)
    base={s:pred(g) for s,g in K.items()}
    for s,p in base.items():put('FTIR/'+s,'FTIR',p)
    def fusion(key,fam,s,parts,al=100,nonlinear=False,raw_w=0.):
        f=K[s];g=f;gm=f
        if raw_w:g=b.plus(g,b.scale(R,raw_w*factor(R,f) if trace(R)>1e-12 else 0));gm=g
        bp=pred(g,al) if raw_w or al!=100 else base[s]
        for tag,w in parts:
            if not w:continue
            h=mix[tag] if nonlinear else S[tag];fac=factor(h,f)
            g=b.plus(g,b.scale(h,w*fac));gm=b.plus(gm,b.scale(mask,w*fac))
        put(key,fam,pred(g,al),bp,pred(gm,al))
    for tag in ['N3+N5','N5','Chain']:
        for w in W:fusion(f'Low/{tag}/{w:g}','Low','Dual',[(tag,w)])
    fusion('Legacy/N3+N5/1','Legacy','Dual',[('N3+N5',1.)])
    for s in SPEC:
        for w in WW:fusion(f'Band/{s}/{w:g}','Band',s,[('N3+N5',w)])
    for w in WW:
        for r in RATIOS:fusion(f'Length/{w:g}/{r:g}','Length','Dual',[('N3',w*r),('N5',w*(1-r))])
        for tag,ws in PROFILES.items():fusion(f'Family/{w:g}/{tag}','Family','Dual',list(zip(SUB,w*np.array(ws))))
    for s in ['Dual','8x2','8x4']:
        for w in [.05,.1]:
            for al in [30,100,300]:fusion(f'Alpha/{s}/{w:g}/{al}','Alpha',s,[('N3+N5',w)],al)
            fusion(f'Mixed/{s}/{w:g}','Mixed',s,[('N3+N5',w)],nonlinear=True)
    if R is not None:
        for s in ['Dual','8x2']:
            for rw in [.025,.1,.3]:
                for w in [0,.1]:fusion(f'Raw/{s}/{rw:g}/{w:g}','Raw',s,[('N3+N5',w)],raw_w=rw)
    return P,B,M,families

def run(m,b,c,folds,d,X,a):
    ids=np.asarray(d['ids'],str);y=d['y'];n=len(y);P={};B={};M={};rec=[];mf={(int(r['seed']),int(r['fold'])):sorted(map(str,r['test_items'])) for r in d['manifest']['outer_folds']} if d.get('manifest') else None
    def save(dst,key,si,te,v):
        z=dst.setdefault(key,np.full((len(a.seeds),n),np.nan))
        if np.isfinite(z[si,te]).any() or not np.isfinite(v).all():raise ValueError('Invalid OOF '+key)
        z[si,te]=v
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(n,int)
        for f,(tr,te) in enumerate(folds(d,seed,a.outer_folds)):
            tr=np.asarray(tr,int);te=np.asarray(te,int);b.checksplit(tr,te,np.arange(n));seen[te]+=1
            if mf is not None and mf.get((seed,f))!=sorted(ids[te].tolist()):raise ValueError('14f fold mismatch')
            print(f'[19e] seed={seed} fold={f+1}/{a.outer_folds}',flush=True);ins=seed*101+17*f+71;pos={int(g):i for i,g in enumerate(tr)};inner={}
            for it,iv in folds(d,ins,a.inner_folds,tr):
                b.checksplit(it,iv,tr);q,_,_,_=evaluate(m,b,c,d,X,it,iv,a);jj=[pos[int(g)] for g in iv]
                for k,p in q.items():
                    z=inner.setdefault(k,np.full(len(tr),np.nan))
                    if np.isfinite(z[jj]).any():raise ValueError('Duplicate inner OOF')
                    z[jj]=p
            if not all(np.isfinite(z).all() for z in inner.values()):raise ValueError('Incomplete inner OOF')
            q,bp,mp,fam=evaluate(m,b,c,d,X,tr,te,a)
            if set(q)!=set(inner):raise ValueError('Candidate mismatch')
            loss={k:float(np.mean((p-y[tr])**2)) for k,p in inner.items()};r={'seed':seed,'fold':f,'test_items':ids[te].tolist(),'train_items':ids[tr].tolist(),'chosen':{}}
            def select(label,keys):
                k=min(keys,key=loss.get);save(P,label,si,te,q[k]);r['chosen'][label]={'arm':k,'inner_MSE':loss[k]};save(B,label,si,te,bp.get(k,q[k]));save(M,label,si,te,mp.get(k,q[k]));return k
            for k in q:save(P,k,si,te,q[k])
            select('Reference/19d block',['Low/N3+N5/0.1','Low/N3+N5/0.3','Legacy/N3+N5/1'])
            names=['FTIR','Low','Band','Length','Family','Alpha','Mixed']+([] if a.skip_raw_kernel else ['Raw'])
            for name in names:select('Nested/'+name,[k for k in q if fam[k]==name])
            select('Nested/Focused',[k for k in q if fam[k] not in ['Legacy','FTIR','Raw']]);select('Nested/Overall',list(q))
            for label,ns in [('Core',['Low','Band','Length','Family']),('Kernel',['Low','Band','Mixed','Alpha'])]:
                ks=[r['chosen']['Nested/'+name]['arm'] for name in ns];save(P,'Mean/'+label,si,te,np.mean([q[k] for k in ks],axis=0));save(B,'Mean/'+label,si,te,np.mean([bp[k] for k in ks],axis=0));save(M,'Mean/'+label,si,te,np.mean([mp[k] for k in ks],axis=0));r['chosen']['Mean/'+label]={'components':ks}
            rec.append(r)
        if not np.all(seen==1):raise ValueError('Incomplete outer coverage')
    if not all(np.isfinite(v).all() for z in [P,B,M] for v in z.values()):raise ValueError('Incomplete OOF')
    return P,B,M,rec

def references(m,d,a,root,P,rec,src,paths):
    if a.self_test:
        P['Reference/19d residual']=P['Reference/19d block'].copy();P['Reference/19c consensus']=P['FTIR/Dual'].copy();return {'status':'synthetic placeholder references'}
    p=Path(a.reference_19d_json or root/'4_latent_19d_outputs'/'4_latent_19d_multiscale_spectral_stacking.json');j=json.loads(p.read_text(encoding='utf-8-sig'))
    if j['experiment']!='4_latent_19d_multiscale_spectral_stacking' or j['target']!=a.target or j['cohort']['Item']!=d['ids'].tolist() or not np.allclose(j['cohort']['actual_log10'],d['y'],atol=1e-7,rtol=0):raise ValueError('19d cohort mismatch')
    for k in ['Dataset_sha256','graphs_sha256','manifest_sha256']:
        if j['source'][k]!=d['source'][k]:raise ValueError('19d source mismatch '+k)
    for k in ['seeds','outer_folds','inner_folds','residual_folds','preprocess']:
        if j['parameters'][k]!=getattr(a,k):raise ValueError('19d protocol mismatch '+k)
    if j['reference_18c_17e']['sha256']!=src['sha256']:raise ValueError('17e source mismatch')
    for tag,pth in paths.items():
        if j['reference_scripts'][tag]['sha256']!=m.sha(pth):raise ValueError(tag+' helper changed')
    old={(r['seed'],r['fold']):r for r in j['outer_folds']}
    for r in rec:
        if sorted(old[r['seed'],r['fold']]['test_items'])!=sorted(r['test_items']):raise ValueError('19d fold mismatch')
    errors={}
    for k,oldk in [('FTIR/Dual','FTIR/Dual'),('Reference/19d block','Block/N3+N5')]:
        diff=float(np.max(abs(P[k]-np.asarray(j['OOF_predictions'][oldk]))));errors[k]=diff
        if diff>1e-6:raise ValueError(f'19d reproduction mismatch {k}: {diff}')
    for k,oldk in [('Reference/19d residual','FixedResidual/Dual/N3+N5'),('Reference/19c consensus','Reference/19c consensus')]:
        z=np.asarray(j['OOF_predictions'][oldk],float)
        if z.shape!=P['FTIR/Dual'].shape or not np.isfinite(z).all():raise ValueError('Invalid reference OOF')
        P[k]=z
    return {'status':'Dual and historical Block independently reproduced; other reference OOF reused','path':str(p),'sha256':m.sha(p),'max_abs_difference':errors}

def summarize(y,P,B,M,a,ids):
    den=np.var(y);idx=np.random.default_rng(1905).integers(0,len(y),size=(a.bootstrap,len(y)));dv=np.var(y[idx],axis=1);S={};D={};keep=np.asarray(ids,str)!='193'
    for k,p in P.items():
        E=(p-y)**2;r=1-E.mean(1)/den;S[k]={'mean_R2':float(r.mean()),'seed_R2':r,'RMSE':float(np.sqrt(E.mean())),'MAE':float(np.abs(p-y).mean()),'R2_excluding_193_metric_only':float(1-E[:,keep].mean()/np.var(y[keep]))}
        refs={'Dual FTIR':P['FTIR/Dual'],'19d block':P['Reference/19d block']}
        if k in B:refs.update({'matched FTIR':B[k],'matched mask':M[k]})
        for name,q in refs.items():
            e=(q-y)**2-E;v=e.mean(0);bt=v[idx].mean(1)/np.where(dv>1e-12,dv,np.nan);D[k+' vs '+name]={'delta_R2':float(v.mean()/den),'CI95':np.nanpercentile(bt,[2.5,97.5]),'positive_seeds':int((e.mean(1)>0).sum()),'improved_items':int((v>0).sum()),'reference_R2':float(1-np.mean((q-y)**2)/den)}
    return S,D

def plot(d,S,D,a,path):
    plt.rcParams.update({'font.size':8.5,'axes.titlesize':10,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85,'legend.fontsize':7,'xtick.labelsize':8,'ytick.labelsize':8,'figure.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(12.6,11.5),layout='constrained');ax=axs.ravel();R=lambda k:S[k]['mean_R2'];ref=R('Reference/19d block');base=R('FTIR/Dual')
    def lines(aa,xx,series,title,xlabel):
        for i,(label,ks) in enumerate(series):aa.plot(xx,[R(k) for k in ks],'-o',ms=3,lw=1.3,label=label,color=COL[i%len(COL)])
        aa.set(title=title,xlabel=xlabel,ylabel='Mean OOF R²');aa.axhline(ref,c=COL[3],ls=':',lw=.9);aa.legend(loc='best')
    def bar(aa,ks,ls,title,color):
        yy=np.arange(len(ks));aa.barh(yy,[R(k) for k in ks],color=color);aa.set(yticks=yy,yticklabels=ls,title=title,xlabel='Mean OOF R²');aa.invert_yaxis();aa.axvline(base,c='#263b49',ls='--',lw=.8);aa.axvline(ref,c=COL[3],ls=':',lw=.9)
    lines(ax[0],W,[(tag,[f'Low/{tag}/{w:g}' for w in W]) for tag in ['N3+N5','N5','Chain']],'a | Low Chain weight','Trace-matched Chain weight')
    bar(ax[1],['FTIR/'+s for s in SPEC],list(SPEC),'b | Spectral weighting',COL[0])
    z=np.array([[R(f'Band/{s}/{w:g}') for w in WW] for s in SPEC]);im=ax[2].imshow(z,aspect='auto',cmap='viridis');ax[2].set(yticks=range(len(SPEC)),yticklabels=list(SPEC),xticks=range(4),xticklabels=[f'{w:g}' for w in WW],title='c | Band × Chain weights',xlabel='Chain weight');fig.colorbar(im,ax=ax[2],shrink=.65,label='R²')
    for i,j in np.ndindex(z.shape):ax[2].text(j,i,f'{z[i,j]:.3f}',ha='center',va='center',fontsize=7,color='white' if z[i,j]<(z.min()+z.max())/2 else 'black')
    lines(ax[3],RATIOS,[(f'w={w:g}',[f'Length/{w:g}/{r:g}' for r in RATIOS]) for w in WW],'d | N3/N5 independent weights','Fraction of Chain weight on N3')
    bar(ax[4],[f'Family/0.1/{v}' for v in PROFILES],list(PROFILES),'e | Geometry / Topology (w=0.1)',COL[1])
    if not a.skip_raw_kernel:lines(ax[5],[.025,.1,.3],[(f'{s}, C={w:g}',[f'Raw/{s}/{rw:g}/{w:g}' for rw in [.025,.1,.3]]) for s in ['Dual','8x2'] for w in [0,.1]],'f | Raw-spectrum group kernel','Raw RBF mean-embedding weight')
    else:lines(ax[5],[30,100,300],[(s,[f'Alpha/{s}/0.1/{al}' for al in [30,100,300]]) for s in ['Dual','8x2','8x4']],'f | Regularization sensitivity','Ridge alpha')
    names=['FTIR','Low','Band','Length','Family','Alpha','Mixed']+([] if a.skip_raw_kernel else ['Raw']);bar(ax[6],['Nested/'+k for k in names],names,'g | Nested family comparison',COL[2])
    ks=['Reference/19d block','Reference/19d residual','Nested/Focused','Nested/Overall','Mean/Core','Mean/Kernel','Mean/Legacy+Core','Mean/Block+Residual'];bar(ax[7],ks,['19d Block','19d residual','Focused','Overall','Core mean','Kernel mean','Legacy+Core','Block+Residual'],'h | Compact consensus',COL[3])
    keys=['Nested/Low','Nested/Band','Nested/Length','Nested/Family','Nested/Focused','Mean/Core','Mean/Legacy+Core'];rr=[D[k+' vs 19d block'] for k in keys];v=np.array([r['delta_R2'] for r in rr]);ci=np.array([r['CI95'] for r in rr]);yy=np.arange(len(v));aa=ax[8];aa.barh(yy,v,color=np.where(v>=0,COL[1],COL[2]));aa.hlines(yy,ci[:,0],ci[:,1],color='#263b49',lw=.9);aa.plot(ci[:,0],yy,'|',c='#263b49');aa.plot(ci[:,1],yy,'|',c='#263b49');aa.axvline(0,c='#777',lw=.8);aa.set(yticks=yy,yticklabels=['Low','Band','Length','Family','Focused','Core mean','Legacy+Core'],title='i | Gain vs 19d block',xlabel='ΔR² (paired 95% CI)');aa.invert_yaxis()
    for aa in ax:aa.set_box_aspect(1);aa.grid(alpha=.13,axis='y');aa.set_axisbelow(True)
    fig.suptitle('4_latent_19e | Focused multiple-kernel optimization'+(' [SYNTHETIC]' if a.self_test else '')+f'\n{len(d["ids"])} polymer Items · {len(a.seeds)} × {a.outer_folds} outer folds · {a.inner_folds} inner folds',fontsize=14,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=parse();root=Path(__file__).resolve().parent;t=time.time();m,mp=imp(a.reference_19a or root/'4_latent_19a_property_learnability_audit.py','stage19e_19a');b,bp=imp(a.reference_19b or root/'4_latent_19b_full_spectrum_conditional_learnability.py','stage19e_19b');c,cp=imp(a.reference_19c or root/'4_latent_19c_performance_first_optimization.py','stage19e_19c')
    with threadpool_limits(limits=a.threads):
        folds,d,src=m.load(a,root);X=m.blocks(d)
        if not a.self_test and (len(d['ids'])!=129 or len(d['X'])!=854 or {k:v.shape[1] for k,v in X.items()}!={'FTIR':714,'RDKit':10,'Polymer':128,'Chain':291}):raise ValueError('Unexpected cohort/dimensions')
        P,B,M,rec=run(m,b,c,folds,d,X,a);audit=references(m,d,a,root,P,rec,src,{'19a':mp,'19b':bp,'19c':cp});P['Mean/Legacy+Core']=.5*(P['Reference/19d block']+P['Mean/Core']);P['Mean/Block+Residual']=.5*(P['Reference/19d block']+P['Reference/19d residual']);S,D=summarize(d['y'],P,B,M,a,d['ids'])
    rank=sorted(S,key=lambda k:S[k]['mean_R2'],reverse=True);report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_18c_17e':src,'reference_scripts':{k:{'path':str(p),'sha256':m.sha(p)} for k,p in [('19a',mp),('19b',bp),('19c',cp)]},'reference_19d_audit':audit,'coverage':d['coverage'],'cohort':{'Item':d['ids'],'actual_log10':d['y'],'n_spectra':len(d['X'])},'raw_dims':{k:v.shape[1] for k,v in X.items()},'spectral_weights':SPEC,'chain_weights':W,'length_ratios':RATIOS,'family_profiles':PROFILES,'family_order':SUB,'summary':S,'paired_contrasts':D,'outer_folds':rec,'OOF_predictions':P,'matched_FTIR_OOF':B,'matched_mask_OOF':M,'exploratory_ranked_arms':rank,'elapsed_seconds':time.time()-t,'caveats':['Same data and manifest reused across stages; outer fixed-grid rankings exploratory, no independent validation.','Numeric preprocessing and trace matching train-fold local. Split Chain blocks retain historical full Chain mask; weights allocate total contribution across blocks, matched mask removes numeric features only.','Raw-spectrum RBF mean embedding averages all pairwise spectrum similarities per Item pair; one label per Item, train-only scaling and bandwidth.','Matched FTIR/mask OOF stored for nested families and committees, not every fixed grid arm. Fixed-grid scores compared to Dual and historical Block.','Historical Block and Dual independently reproduced; historical residual and consensus OOF reused after provenance checks. Fixed means not fit to outer scores.','Bootstrap resamples Items and averages seed errors, descriptive CI without retraining or multiplicity correction. Item193 exclusion metric-only.']}
    out=Path(a.out_dir) if a.out_dir else root/('4_latent_19e_synthetic_outputs' if a.self_test else '4_latent_19e_outputs');out.mkdir(parents=True,exist_ok=True);png=out/f'{NAME}.png';js=out/f'{NAME}.json';plot(d,S,D,a,png);data=json.dumps(m.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(data)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined PNG + JSON exceeds 10 MB')
    js.write_bytes(data)
    for k in rank[:15]:print(f'  {k}: R2={S[k]["mean_R2"]:.6f}',flush=True)
    print(f'[19e] saved {png} + {js} | {(len(data)+png.stat().st_size)/1e6:.3f} MB',flush=True)
    if a.self_test:print('[19e] SELF-TEST PASSED (synthetic only)',flush=True)
if __name__=='__main__':main()
