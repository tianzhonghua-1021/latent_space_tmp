#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_19a | CO2 property-oriented learnability audit.
Reuses fresh 18c data loader, repaired 17e Chain cache and 14f fold manifest.
Polymer-mean FTIR; one log10(CO2) label per Item. All preprocessing, supervised
selection and Ridge hyperparameter selection are train-fold local. Output:
one 600-dpi PNG and compact JSON, combined <10 MB. --self-test is synthetic.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys, time, warnings
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

NAME='4_latent_19a_property_learnability_audit'
VIEWS=('FTIR','RDKit','Polymer','Chain')
METHODS=('PCA','PLS','ElasticNet','Random')
COL=dict(PCA='#4779a9',PLS='#308e85',ElasticNet='#c57d57',Random='#9a9fa5',Full='#8b79a9',Mask='#a4a8ad')
GEOM=('Rg_heavy_A','Rg_mass_A','end_to_end_A','extension_ratio','asphericity','NPR1','NPR2','backbone_Rg_A','backbone_turn_cos','backbone_torsion_cos','backbone_torsion_sin','inter_repeat_contact_fraction_4A')
GM=[f'{x}_{s}' for x in GEOM for s in ('mean','sd')]+['energy_range_per_repeat','energy_sd_per_repeat','heavy_atom_RMSD_mean']
TM=('edge_density','triangles_per_atom','beta0_per_atom','beta1_per_atom','nonlocal_contact_fraction','interrepeat_contact_fraction','interrepeat_triangle_fraction')
TN=[f'r{r:.1f}A_{m}_{s}' for r in (2.,2.5,3.,3.5,4.) for m in TM for s in ('mean','sd')]
CN=[f'N{n}_{v}' for n in (1,3,5) for v in GM]+[f'N{n}_{v}' for n in (1,3,5) for v in TN]

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dims',nargs='+',type=int,default=[2,4,8,16,24]);p.add_argument('--alphas',nargs='+',type=float,default=[1,10,100,1000]);p.add_argument('--enet-alphas',nargs='+',type=float,default=[.01,.05,.1]);p.add_argument('--enet-l1-ratio',type=float,default=.5)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_');p.add_argument('--dpi',type=int,default=600);p.add_argument('--self-test',action='store_true')
    for x in ('input-dir','reference-script','reference-14e','reference-14f','manifest','reference-16a','reference-17e','reference-18c','out-dir','checkpoint','embedding-npz','polymer-embeddings'):p.add_argument('--'+x)
    a=p.parse_args();a.allow_no_manifest=False
    if a.self_test:a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.bootstrap=100;a.dims=[2,4,8];a.alphas=[1,10];a.enet_alphas=[.05];a.dpi=150
    if len(set(a.seeds))!=len(a.seeds) or min(a.outer_folds,a.inner_folds)<2 or min(a.dims+a.alphas+a.enet_alphas+[a.threads,a.bootstrap,a.dpi,a.ftir_dim])<=0 or not 0<a.enet_l1_ratio<=1:p.error('Invalid configuration')
    if a.embedding_npz and a.polymer_embeddings:p.error('Specify only one embedding source')
    a.dims=sorted(set(a.dims));return a

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(a,root):
    if a.self_test:
        rng=np.random.default_rng(19);n=48;z=rng.normal(size=(n,8));y=1.2*z[:,0]-.8*z[:,1]+.5*z[:,2]+.25*rng.normal(size=n)
        F=z@rng.normal(size=(8,714))+.6*rng.normal(size=(n,714));C=z@rng.normal(size=(8,10));S=z@rng.normal(size=(8,128));G=z@rng.normal(size=(8,81));T=z@rng.normal(size=(8,210));G[:3]=np.nan;T[:3]=np.nan;C[:2]=np.nan;G[:,0]=1.;T[:,1]=np.nan
        d=dict(ids=np.array([str(i) for i in range(n)]),y=y,Y=F,C=C,S=S,G=G,T=T,grid=np.linspace(377,4403,714),X=np.repeat(F,3,axis=0),inv=np.repeat(np.arange(n),3),manifest=None,source={'synthetic':True,'RDKit_names':[f'rd_{i}' for i in range(10)]},coverage={'n_items':n,'n_spectra':3*n})
        def folds(d,seed,k,subset=None):
            sub=np.arange(len(d['y'])) if subset is None else np.asarray(subset)
            for tr,te in KFold(k,shuffle=True,random_state=seed).split(sub):yield sub[tr],sub[te]
        return folds,d,{'synthetic':True}
    p=Path(a.reference_18c or root/'4_latent_18c_ftir_wavenumber_recovery_visualization.py')
    if not p.is_file():raise FileNotFoundError(p)
    s=importlib.util.spec_from_file_location('stage19a_18c',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
    if not hasattr(m,'load_data'):raise RuntimeError('Fresh-retest 18c script required; not replot-only version')
    if not a.reference_17e:
        candidate=root/'4_latent_17e_outputs'/'4_latent_17e_recovered_chain_benchmark.json'
        if candidate.is_file():a.reference_17e=str(candidate)
    if not a.checkpoint and not (a.embedding_npz or a.polymer_embeddings):
        candidate=root/'weight'/'1r_a_polymer_encoder.pt'
        if candidate.is_file():a.checkpoint=str(candidate)
    ref,d,src=m.load_data(a,root)
    if d.get('manifest') is None:raise RuntimeError('14f manifest required')
    return ref.folds,d,dict(src,reference_18c=str(p),reference_18c_sha256=sha(p))

def blocks(d):return {'FTIR':np.asarray(d['Y'],float),'RDKit':np.asarray(d['C'],float),'Polymer':np.asarray(d['S'],float),'Chain':np.c_[d['G'],d['T']]}

def prep(X,tr,te):
    # Numeric columns only. Varying missing flags kept separately as matched nuisance controls.
    A=X[tr].copy();B=X[te].copy();ma=~np.isfinite(A);mb=~np.isfinite(B);mk=ma.any(0)&(~ma).any(0);M=ma[:,mk].astype(float);N=mb[:,mk].astype(float)
    ix=np.flatnonzero((~ma).any(0));A=A[:,ix];B=B[:,ix]
    if not len(ix):return A,B,M,N,ix
    med=np.nanmedian(np.where(np.isfinite(A),A,np.nan),axis=0);A=np.where(np.isfinite(A),A,med);B=np.where(np.isfinite(B),B,med);mu=A.mean(0);sd=A.std(0);ok=sd>1e-8*np.maximum(1,np.max(np.abs(A),axis=0))
    return np.clip((A[:,ok]-mu[ok])/sd[ok],-50,50),np.clip((B[:,ok]-mu[ok])/sd[ok],-50,50),M,N,ix[ok]

def std(A,B):
    mu=A.mean(0);sd=A.std(0);sd=np.where(sd>1e-10,sd,1.)
    return np.clip((A-mu)/sd,-50,50),np.clip((B-mu)/sd,-50,50)

def enet_rank(A,y,e,l1):
    yy=(y-y.mean())/max(y.std(),1e-12);m=ElasticNet(alpha=e,l1_ratio=l1,max_iter=15000,tol=1e-4)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always',ConvergenceWarning);m.fit(A,yy)
    v=np.abs(m.coef_);corr=np.abs(A.T@yy)/len(A)
    return np.lexsort((np.arange(len(v)),-corr,-v)),int(np.count_nonzero(v>1e-10)),any(issubclass(x.category,ConvergenceWarning) for x in w)

def reps(X,tr,te,y,seed,a,dims):
    A,B,M,N,ix=prep(X,tr,te);p=A.shape[1];rank=min(p,len(tr)-1,int(np.linalg.matrix_rank(A-A.mean(0))) if p else 0)
    def pack(U,V,meta):return np.c_[U,M],np.c_[V,N],dict(meta,mask_dim=M.shape[1])
    out={('Full',0,None):pack(A,B,{'effective_dim':p}),('Mask',0,None):(M,N,{'effective_dim':0,'mask_dim':M.shape[1]})}
    if rank<1:
        for k in dims:
            for m in METHODS:
                for e in (a.enet_alphas if m=='ElasticNet' else [None]):out[m,k,e]=(M,N,{'effective_dim':0,'selected':[],'mask_dim':M.shape[1]})
        return out
    pc=PCA(n_components=min(max(dims),rank),svd_solver='full').fit(A);P,Q=std(pc.transform(A),pc.transform(B));ro=np.random.default_rng(seed).permutation(p);ranks={e:enet_rank(A,y,e,a.enet_l1_ratio) for e in a.enet_alphas}
    for k in dims:
        kk=min(k,rank);out['PCA',k,None]=pack(P[:,:kk],Q[:,:kk],{'effective_dim':kk,'variance_ratio':float(pc.explained_variance_ratio_[:kk].sum())})
        pls=PLSRegression(n_components=kk,scale=False,max_iter=1000)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always');pls.fit(A,y);U,V=std(pls.transform(A),pls.transform(B))
        out['PLS',k,None]=pack(U,V,{'effective_dim':kk,'warnings':len(w)})
        jj=ro[:kk];out['Random',k,None]=pack(A[:,jj],B[:,jj],{'effective_dim':kk,'selected':ix[jj].tolist()})
        for e,(order,nz,bad) in ranks.items():
            jj=order[:kk];out['ElasticNet',k,e]=pack(A[:,jj],B[:,jj],{'effective_dim':kk,'selected':ix[jj].tolist(),'nonzero':nz,'fallback':max(0,kk-nz),'convergence_warning':bad})
    return out

def ridge_grid(A,B,y,alphas):
    # Centered SVD Ridge with intercept; reuse decomposition for all alpha values.
    if not A.shape[1]:return {a:np.full(len(B),y.mean()) for a in alphas}
    mu=A.mean(0);U,s,Vt=np.linalg.svd(A-mu,full_matrices=False);v=U.T@(y-y.mean());Z=(B-mu)@Vt.T
    return {a:y.mean()+Z@(s/(s*s+a)*v) for a in alphas}

def groups():
    n=np.array(CN);g={f'N{k}':np.flatnonzero(np.char.startswith(n,f'N{k}_')) for k in (1,3,5)};g.update(Geometry=np.arange(81),Topology=np.arange(81,291))
    rules={'Size':lambda s:any(x in s for x in ('Rg_','end_to_end','extension_ratio')),'Shape':lambda s:any(x in s for x in ('asphericity','NPR')),'Backbone angles':lambda s:any(x in s for x in ('backbone_turn','backbone_torsion')),'Conformer variation':lambda s:s.endswith('_sd') or 'RMSD' in s or 'energy_sd' in s,'Contacts':lambda s:'contact' in s or 'triangle' in s or 'edge_density' in s,'Betti numbers':lambda s:'beta0' in s or 'beta1' in s,'Energy':lambda s:'energy_' in s}
    g.update({k:np.array([i for i,s in enumerate(CN) if f(s)],int) for k,f in rules.items()});assert len(CN)==291 and all(len(v)>0 for v in g.values());return g

def family(X,tr,te,a):
    A,B,M,N,ix=prep(X['Chain'],tr,te);F,H,FM,FN,_=prep(X['FTIR'],tr,te)
    if F.shape[1]:
        p=PCA(n_components=min(a.ftir_dim,F.shape[1],len(tr)-1),svd_solver='full').fit(F);F,H=std(p.transform(F),p.transform(H))
    F,H=np.c_[F,FM],np.c_[H,FN]
    def sub(j,cond=False):
        U,V=np.c_[A[:,j],M],np.c_[B[:,j],N];return (np.c_[F,U],np.c_[H,V]) if cond else (U,V)
    j=np.ones(len(ix),bool);out={'Chain/full':sub(j),'Chain/mask':sub(~j),'FTIR+Chain/full':sub(j,True),'FTIR+Chain/mask':sub(~j,True),'FTIR/conditional_base':(F,H)}
    for k,v in groups().items():
        j=np.isin(ix,v);out['Only/'+k]=sub(j);out['Drop/'+k]=sub(~j);out['ConditionalDrop/'+k]=sub(~j,True)
    return out

def run(folds,d,a):
    X=blocks(d);y=np.asarray(d['y'],float);ids=np.asarray(d['ids']).astype(str);n=len(y);ns=len(a.seeds)
    if any(len(v)!=n for v in X.values()) or X['Chain'].shape[1]!=291 or not np.isfinite(y).all():raise ValueError('Invalid aligned cohort')
    if not a.self_test and (n!=129 or len(d['X'])!=854):raise ValueError('Expected 129 Items / 854 spectra')
    mf={(int(r['seed']),int(r['fold'])):sorted(map(str,r['test_items'])) for r in d['manifest']['outer_folds']} if d.get('manifest') else None
    if mf is None and not a.self_test:raise ValueError('No manifest')
    dims={v:sorted(set([k for k in a.dims if k<=X[v].shape[1]]+([X[v].shape[1]] if v=='RDKit' else []))) or [1] for v in VIEWS};P={};records=[];sel={v:Counter() for v in VIEWS};elig={v:Counter() for v in VIEWS}
    def save(k,si,te,q):
        if k not in P:P[k]=np.full((ns,n),np.nan)
        if not np.isfinite(q).all() or np.isfinite(P[k][si,te]).any():raise ValueError('Invalid OOF prediction '+k)
        P[k][si,te]=q
    def accumulate(L,k,q,t):L[k]=L.get(k,0.)+float(np.sum((q-t)**2))
    for si,seed in enumerate(a.seeds):
        seen=np.zeros(n,int)
        for fold,(tr,te) in enumerate(folds(d,seed,a.outer_folds)):
            tr=np.asarray(tr,int);te=np.asarray(te,int)
            if np.intersect1d(tr,te).size or len(tr)+len(te)!=n:raise ValueError('Invalid outer split')
            if mf is not None and mf.get((seed,fold))!=sorted(ids[te].tolist()):raise ValueError(f'14f fold mismatch {seed}/{fold}')
            seen[te]+=1;print(f'[19a] seed={seed} fold={fold+1}/{a.outer_folds} train={len(tr)} test={len(te)}',flush=True)
            fs=seed+1009*fold;ins=seed*101+17*fold+71;inner=list(folds(d,ins,a.inner_folds,tr));L={v:{} for v in VIEWS};FL={}
            if sorted(np.concatenate([iv for _,iv in inner]).tolist())!=sorted(tr.tolist()):raise ValueError('Incomplete inner coverage')
            for j,(it,iv) in enumerate(inner):
                if np.intersect1d(it,iv).size or not set(np.r_[it,iv]).issubset(set(tr)):raise ValueError('Inner leakage')
                for vi,v in enumerate(VIEWS):
                    for k,(A,B,_) in reps(X[v],it,iv,y[it],fs+7919*j+vi*211,a,dims[v]).items():
                        for al,q in ridge_grid(A,B,y[it],a.alphas).items():accumulate(L[v],(*k,al),q,y[iv])
                for k,(A,B) in family(X,it,iv,a).items():
                    for al,q in ridge_grid(A,B,y[it],a.alphas).items():accumulate(FL,(k,al),q,y[iv])
            rec={'seed':seed,'fold':fold,'train_items':ids[tr].tolist(),'test_items':ids[te].tolist(),'views':{},'families':{}}
            for vi,v in enumerate(VIEWS):
                rr=reps(X[v],tr,te,y[tr],fs+vi*211+99991,a,dims[v]);ll=L[v];rec['views'][v]={};rv=rec['views'][v]
                def predict(k,label):
                    A,B,meta=rr[k[:3]];save(f'{v}/{label}',si,te,ridge_grid(A,B,y[tr],[k[3]])[k[3]]);rv[label]={'method':k[0],'requested_dim':k[1],'enet_alpha':k[2],'ridge_alpha':k[3],**meta};return meta
                for m in METHODS+('Full','Mask'):
                    cand=[k for k in ll if k[0]==m];best=min(cand,key=ll.get)
                    for dim in sorted({k[1] for k in cand}):predict(min((k for k in cand if k[1]==dim),key=ll.get),f'{m}/{dim}')
                    meta=predict(best,f'{m}/nested')
                    if m=='ElasticNet':sel[v].update(meta['selected']);elig[v].update(prep(X[v],tr,te)[4].tolist())
                predict(min((k for k in ll if k[0]!='Mask'),key=ll.get),'Selected')
            vb=min(VIEWS,key=lambda v:min(q for k,q in L[v].items() if k[0]!='Mask'));save('Nested/best_single_view',si,te,P[f'{vb}/Selected'][si,te]);rec['selected_view']=vb
            for k,(A,B) in family(X,tr,te,a).items():
                al=min(a.alphas,key=lambda al:FL[k,al]);save(k,si,te,ridge_grid(A,B,y[tr],[al])[al]);rec['families'][k]=al
            records.append(rec)
        if not np.all(seen==1):raise ValueError('Incomplete outer coverage')
    if not all(np.isfinite(p).all() for p in P.values()):raise ValueError('Incomplete OOF predictions')
    return P,records,sel,elig,dims

def summarize(y,P,a):
    den=np.var(y)
    if den<=1e-14:raise ValueError('Constant target')
    S={};D={};ix=np.random.default_rng(1901).integers(0,len(y),size=(a.bootstrap,len(y)));dv=np.var(y[ix],axis=1)
    for k,p in P.items():
        e=p-y;r=1-np.mean(e*e,axis=1)/den;S[k]={'mean_R2':float(r.mean()),'seed_R2':r.tolist(),'RMSE':float(np.sqrt(np.mean(e*e))),'MAE':float(np.mean(np.abs(e)))}
    def delta(label,A,B):
        e=(P[B]-y)**2-(P[A]-y)**2;v=e.mean(0);bt=v[ix].mean(1)/np.where(dv>1e-12,dv,np.nan);D[label]={'delta_R2':float(v.mean()/den),'CI95':np.nanpercentile(bt,[2.5,97.5]).tolist(),'positive_seeds':int(np.sum(e.mean(1)>0))}
    for v in VIEWS:
        for m in ('PLS','ElasticNet','Random'):delta(f'{v}/{m}-PCA',f'{v}/{m}/nested',f'{v}/PCA/nested')
        delta(f'{v}/Selected-Full',f'{v}/Selected',f'{v}/Full/nested');delta(f'{v}/Selected-Mask',f'{v}/Selected',f'{v}/Mask/nested')
    for k in groups():
        delta('Drop/'+k,'Chain/full','Drop/'+k);delta('ConditionalDrop/'+k,'FTIR+Chain/full','ConditionalDrop/'+k);delta('Only/'+k,'Only/'+k,'Chain/mask')
    delta('Chain numeric | FTIR+mask','FTIR+Chain/full','FTIR+Chain/mask');delta('Chain mask | FTIR','FTIR+Chain/mask','FTIR/conditional_base')
    return S,D

def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,float):return round(x,8) if np.isfinite(x) else None
    return x

def plot(d,S,D,stable,dims,a,path):
    plt.rcParams.update({'font.size':8.5,'axes.titlesize':10,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85,'legend.fontsize':7,'xtick.labelsize':8,'ytick.labelsize':8,'figure.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(11.8,11.1),layout='constrained');ax=axs.ravel();R=lambda k:S[k]['mean_R2']
    for i,v in enumerate(VIEWS):
        aa=ax[i];x=dims[v]
        for m in METHODS:aa.plot(x,[R(f'{v}/{m}/{k}') for k in x],'-o',ms=3.5,lw=1.4,color=COL[m],label=m)
        aa.axhline(R(f'{v}/Full/nested'),ls='--',lw=1,color=COL['Full'],label='Full Ridge');aa.axhline(R(f'{v}/Mask/nested'),ls=':',lw=1,color=COL['Mask'],label='Mask only');aa.set(title=f'{chr(97+i)} | {v}: dimension audit',xlabel='Requested numeric dimensions',ylabel='Mean OOF R²',xticks=x);aa.legend(ncol=2)
    aa=ax[4];x=np.arange(4);w=.15
    for j,m in enumerate(METHODS+('Full',)):aa.bar(x+(j-2)*w,[R(f'{v}/{m}/nested') for v in VIEWS],w,color=COL[m],label=m)
    aa.scatter(x,[R(f'{v}/Selected') for v in VIEWS],marker='D',s=16,c='#263b49',label='Nested selected',zorder=5);aa.set(title='e | Nested method comparison',ylabel='Mean OOF R²',xticks=x,xticklabels=VIEWS);aa.legend(ncol=2)
    keys=list(groups());ls=keys[:3];fs=keys[3:];aa=ax[5];x=np.arange(3);aa.bar(x-.18,[R('Only/'+k) for k in ls],.36,color='#d18a5a',label='Only N');aa.bar(x+.18,[R('Drop/'+k) for k in ls],.36,color='#8b79a9',label='Drop N');aa.axhline(R('Chain/full'),color='#263b49',ls='--',lw=1,label='Full Chain');aa.axhline(R('Chain/mask'),color='#9a9fa5',ls=':',lw=1,label='Mask only');aa.set(title='f | Chain length audit',ylabel='Mean OOF R²',xticks=x,xticklabels=ls);aa.legend(ncol=2)
    def gains(aa,ks,prefix,title):
        y=np.arange(len(ks));q=[D[prefix+k] for k in ks];v=np.array([r['delta_R2'] for r in q]);ci=np.array([r['CI95'] for r in q]);aa.barh(y,v,color=np.where(v>=0,'#308e85','#c57d57'),alpha=.8);aa.hlines(y,ci[:,0],ci[:,1],color='#263b49',lw=.85);aa.plot(ci[:,0],y,'|',color='#263b49',ms=4);aa.plot(ci[:,1],y,'|',color='#263b49',ms=4);aa.axvline(0,c='#777777',lw=.8);aa.set(yticks=y,yticklabels=ks,title=title,xlabel='Δ R² (full minus drop)');aa.invert_yaxis()
    gains(ax[6],fs,'Drop/','g | Chain family necessity');gains(ax[7],fs,'ConditionalDrop/','h | Chain necessity given FTIR')
    aa=ax[8];top=stable['Chain'][:10];y=np.arange(len(top));aa.barh(y,[r['frequency_all_folds'] for r in top],color='#d18a5a');aa.set(yticks=y,yticklabels=[r['feature'].replace('inter_repeat','interrep') for r in top],xlim=(0,1),title='i | Chain Elastic Net stability',xlabel='Selection frequency (all outer folds)');aa.tick_params(axis='y',labelsize=6.5);aa.invert_yaxis()
    for aa in ax:aa.set_box_aspect(1);aa.grid(alpha=.14,axis='y');aa.set_axisbelow(True)
    fig.suptitle('4_latent_19a | CO₂ property-oriented learnability'+(' [SYNTHETIC SELF-TEST]' if a.self_test else '')+f'\n{len(d["ids"])} polymer Items · {len(a.seeds)} × {a.outer_folds} outer folds · {a.inner_folds} inner folds',fontsize=14,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def main():
    a=parse();root=Path(__file__).resolve().parent;t=time.time()
    with threadpool_limits(limits=a.threads):
        folds,d,src=load(a,root);print(f'[19a] {len(d["ids"])} Items / {len(d["X"])} spectra; raw dimensions: '+str({k:v.shape[1] for k,v in blocks(d).items()}),flush=True);P,rec,sel,elig,dims=run(folds,d,a);S,D=summarize(d['y'],P,a)
    names={'FTIR':[f'{v:.2f} cm-1' for v in d['grid']],'RDKit':d['source'].get('RDKit_names',[f'RDKit_{i}' for i in range(d['C'].shape[1])]),'Polymer':[f'emb_{i}' for i in range(d['S'].shape[1])],'Chain':CN}
    if any(len(names[k])!=v.shape[1] for k,v in blocks(d).items()):raise ValueError('Feature names mismatch')
    stable={v:[{'feature':names[v][i],'index':i,'count':sel[v][i],'eligible_folds':elig[v][i],'frequency_all_folds':sel[v][i]/len(rec),'frequency_when_eligible':sel[v][i]/elig[v][i]} for i in sorted(sel[v],key=lambda i:(-sel[v][i],i))] for v in VIEWS}
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_18c_17e':src,'coverage':d['coverage'],'cohort':{'Item':d['ids'],'actual_log10':d['y'],'n_spectra':len(d['X']),'spectra_per_polymer':np.bincount(d['inv'],minlength=len(d['ids']))},'raw_dims':{v:len(names[v]) for v in VIEWS},'feature_names':names,'requested_dims':dims,'chain_groups':{k:{'indices':v,'n_features':len(v)} for k,v in groups().items()},'summary':S,'paired_contrasts':D,'elastic_selection_stability':stable,'outer_folds':rec,'OOF_predictions':P,'historical_context_only':{'14g':.403473,'17e':.459933,'18b':.470105},'elapsed_seconds':time.time()-t,'caveats':['Polymer-mean FTIR differs from historical 14g spectrum PCA + statistics recipe. Historical scores are context, not recomputed paired controls.','PCA, PLS and ElasticNet ranking fitted only in training folds. ElasticNet coefficient ranking followed by Ridge; zero-coefficient ties resolved by training covariance. Dimension and alpha selected by inner MSE.','Missing flags appended outside numeric dimension budget; identical across methods within each modality. Family ablations keep all Chain missing flags.','Fixed-dimension curves exploratory; nested selector is selection-strategy estimate. Random uses one reproducible ranking per split, not best of random draws.','Chain groups overlap; drop scores are conditional predictive necessity, not additive attribution or causation.','Paired bootstrap resamples Items and averages seed errors; CIs descriptive, not multiplicity adjusted or including retraining uncertainty.','Frozen Polymer lexical proxy and pretraining overlap limitations remain; Chain represents isolated oligomers, not measured film morphology.']}
    out=Path(a.out_dir) if a.out_dir else root/('4_latent_19a_synthetic_outputs' if a.self_test else '4_latent_19a_outputs');out.mkdir(parents=True,exist_ok=True);png=out/f'{NAME}.png';js=out/f'{NAME}.json';plot(d,S,D,stable,dims,a,png);data=json.dumps(clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    if len(data)+png.stat().st_size>=10_000_000:raise RuntimeError('Combined PNG + JSON exceeds 10 MB')
    js.write_bytes(data)
    for v in VIEWS:print(f'  {v}: '+', '.join(f'{m}={S[f"{v}/{m}/nested"]["mean_R2"]:.4f}' for m in METHODS+('Full',))+f', Selected={S[f"{v}/Selected"]["mean_R2"]:.4f}')
    print(f'[19a] Nested best single view R2={S["Nested/best_single_view"]["mean_R2"]:.6f}; FTIR+Chain={S["FTIR+Chain/full"]["mean_R2"]:.6f}');print(f'[19a] Saved {png} + {js} | {(len(data)+png.stat().st_size)/1e6:.3f} MB',flush=True)
    if a.self_test:print('[19a] SELF-TEST PASSED (synthetic only)',flush=True)

if __name__=='__main__':main()
