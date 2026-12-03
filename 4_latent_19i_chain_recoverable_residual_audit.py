#!/usr/bin/env python3
"""19i: FTIR -> Chain RKHS recovery / residual audit.

Run in the project root. Default: reuse 19h and its existing helper/data files.
Optional --bundle mode (legacy, not exact 19h) requires RAW, Item-aligned arrays:
 item_ids (n,), y (n,) log10 Barrer, ftir (n,p), wavenumbers (p,),
 chain (n,291), chain_names (291,), optionally rdkit (n,d), polymer (n,d),
 historical_folds (n_seeds,n), historical_seeds (n_seeds,),
 fresh_folds (n_seeds,n), fresh_seeds (n_seeds,), cluster_folds (n,) or (n_seeds,n),
 canonical_groups (n,). Missing raw descriptors must remain NaN.
 Optional topology_mask / contacts_mask (291 boolean entries) for exact group definitions.
 Optional CSV manifest: item_id, seed, fold, protocol (historical/fresh/cluster/canonical).
 No prior OOF predictions are used as features. See --help and --self-test.
"""
import argparse, json, os, sys, warnings
from pathlib import Path
from collections import defaultdict


def parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--target',default='CO2',choices=['CO2'])
    p.add_argument('--bundle',type=Path,default=None,help='Optional legacy NPZ input; default uses 19h loader')
    p.add_argument('--manifest',help='19h historical manifest; in bundle mode: long CSV')
    p.add_argument('--fresh-seeds',nargs='+',type=int,default=[19081,19082,19083,19084,19085])
    p.add_argument('--reference-19h-json')
    p.add_argument('--reference-19h')
    for k in ('input-dir','reference-script','reference-14e','reference-14f','reference-16a','reference-17e','reference-18c','reference-19a','reference-19b','reference-19g','reference-19g-json','checkpoint','embedding-npz','polymer-embeddings'):p.add_argument('--'+k)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_');p.add_argument('--recovery-threshold',type=float,default=.3)
    p.add_argument('--skip-reference-check',action='store_true',help='Explicit exploratory run without saved 19h JSON parity check')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026])
    p.add_argument('--outer-folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--out-dir',type=Path,default=None)
    p.add_argument('--protocols',nargs='+',choices=['historical','fresh','cluster','canonical'],default=['historical','fresh','cluster'])
    p.add_argument('--allow-generated-splits',action='store_true',help='Explicitly allow nonhistorical fallback for missing historical fold manifest')
    p.add_argument('--allow-other-cohort',action='store_true')
    p.add_argument('--self-test',action='store_true',help='Synthetic smoke test only; writes no scientific results')
    return p

args=parser().parse_args() if __name__=='__main__' else None
if args is not None:
    for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[v]=str(args.threads)
import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold, GroupKFold
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STEM='4_latent_19i_chain_recoverable_residual_audit'
ALPHA=30.; WEIGHT=.10; GAMMA_MULT=1.; CLIP=50.
# Translator regularization sensitivity grid; fixed alpha=.1, never selected on OOF.
MAP_ALPHAS=(.01,.1,1.,10.)
WINDOWS={'1120–1200':(1120,1200),'1740–1800':(1740,1800),'3200–3400':(3200,3400)}
BASE=['FTIR','FTIR+mask','Full','FTIR+RBF control','FTIR+numeric']
MAPS=['Linear','RBF']
CORE=BASE+[f'{m}/{part}' for m in MAPS for part in ('recoverable','residual','recombined','separate')]
NATIVE=None
COLORS=['#8495a8','#b0a1bf','#c46d48','#7f9b89','#467d9b','#668eab','#cc8866']


def clean(x):
    x=np.asarray(x,dtype=float).copy(); x[~np.isfinite(x)]=np.nan; return x


def fit_z(x):
    x=clean(x)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(x,axis=0)
    med=np.where(np.isfinite(med),med,0.)
    a=np.where(np.isfinite(x),x,med); mu=a.mean(0); sd=a.std(0)
    keep=(sd>1e-8)&np.isfinite(sd)
    return med,mu,sd,keep


def apply_z(x,st):
    med,mu,sd,k=st; a=clean(x); a=np.where(np.isfinite(a),a,med)
    return np.clip((a[:,k]-mu[k])/sd[k],-CLIP,CLIP)


def center_features(a,b):
    mu=a.mean(0);return a-mu,b-mu


def centered_gram(a,b):
    a,b=center_features(a,b);return a@a.T,b@a.T


def center_kernel(k,q):
    cm=k.mean(0); gm=k.mean();return k-cm[None,:]-cm[:,None]+gm,q-q.mean(1,keepdims=True)-cm[None,:]+gm


def dist(a,b): return cdist(a,b,'sqeuclidean')


def rbf(a,b):
    d=dist(a,a); nonzero=d[d>1e-12]; gamma=GAMMA_MULT/(np.median(nonzero) if nonzero.size else 1.)
    k,q=center_kernel(np.exp(-gamma*d),np.exp(-gamma*dist(b,a)));return k,q,float(gamma)


def scale_pair(k,q,target):
    tr=float(np.trace(k)); s=float(target/tr) if tr>1e-12 and target>0 else 0.
    return s*k,s*q,s


def coords(k,q):
    # One outer-training RKHS coordinate system. Test projection only; no test-test kernel.
    e,u=eigh((k+k.T)/2); sel=e>max(1e-10,float(e.max())*1e-10)
    e,u=e[sel],u[:,sel]
    return u*np.sqrt(e), (q@u)/np.sqrt(e)


def krr(k,q,y,alpha=ALPHA):
    if NATIVE is not None:return NATIVE[0].fit((k,q),y,alpha)[0]
    mu=float(y.mean()); a=solve(k+alpha*np.eye(len(k)),y-mu,assume_a='pos');return mu+q@a


def ftir_features(a,b,wn,drop=None):
    if NATIVE is not None:
        m=NATIVE[1]; n=len(a);F,H,_,_,ix=m.prep(np.vstack([a,b]),np.arange(n),np.arange(n,n+len(b)))
        ix=np.asarray(ix,int);v=wn[ix];w=np.ones(len(v));w[(v>=1120)&(v<=1200)]=8;w[(v>=3200)&(v<=3400)]=4
        keep=np.ones(len(v),bool) if drop is None else ~((v>=drop[0])&(v<=drop[1]))
        return F[:,keep]*np.sqrt(w[keep]),H[:,keep]*np.sqrt(w[keep])
    allowed=np.ones(len(wn),bool)
    if drop is not None: allowed&=~((wn>=drop[0])&(wn<=drop[1]))
    st=fit_z(a[:,allowed]); x=apply_z(a[:,allowed],st);z=apply_z(b[:,allowed],st)
    w=np.ones(allowed.sum()); v=wn[allowed]
    w[(v>=1120)&(v<=1200)]=8.; w[(v>=3200)&(v<=3400)]=4.
    return x*np.sqrt(w[st[-1]]),z*np.sqrt(w[st[-1]])


def chain_kernels(a,b,numeric,traceF):
    st=fit_z(a[:,numeric]); x=apply_z(a[:,numeric],st);z=apply_z(b[:,numeric],st)
    lin,_=centered_gram(x,z); k,q,gamma=rbf(x,z)
    # Full centered test self-diagonal, needed to account for unseen RKHS directions.
    raw_train=np.exp(-gamma*dist(x,x)); raw_cross=np.exp(-gamma*dist(z,x))
    test_diag=np.maximum(1.-2*raw_cross.mean(1)+raw_train.mean(),0.)
    k,q,s1=scale_pair(k,q,np.trace(lin))
    # Original all-291 missingness flags, separate linear kernel. Raw binary flags.
    ma=(~np.isfinite(a)).astype(float);mb=(~np.isfinite(b)).astype(float)
    mk,mq=centered_gram(ma,mb)
    comb,cross,s2=scale_pair(k+mk,q+mq,traceF)
    # Numeric and mask components keep EXACT same scales as combined kernel.
    return k*s2,q*s2,mk*s2,mq*s2,comb,cross,gamma,s1,s2,test_diag*s1*s2


def translator_kernel(a,b,wn,mode,drop=None):
    x,z=ftir_features(a,b,wn,drop)
    if mode=='Linear': k,q=centered_gram(x,z)
    else: k,q,_=rbf(x,z)
    # Mean diagonal = 1; fixed relative grid across folds.
    k,q,_=scale_pair(k,q,len(k));return k,q


def map_prediction(k,q,t,alpha):
    m=t.mean(0);return m+q@solve(k+alpha*np.eye(len(k)),t-m,assume_a='pos')


def inner_splits(n,seed,groups=None):
    if groups is None: return list(KFold(n_splits=args.inner_folds,shuffle=True,random_state=seed).split(np.arange(n)))
    # Randomize group codes to break ties where supported, but never split a group.
    if len(np.unique(groups))<args.inner_folds: raise ValueError('Too few independent inner groups')
    return list(GroupKFold(n_splits=args.inner_folds).split(np.arange(n),groups=groups))


def crossfit(a,b,wn,t,tt,mode,seed,groups=None,drop=None):
    """Use same outer coordinate basis in ALL inner folds.
    Predictions are linear combinations of inner-training Chain vectors ONLY.
    Choose alpha by unsupervised OOF coordinate SSE. To avoid alpha selection
    optimism in train features, use fixed predeclared alpha=.1 for cross-fit
    and test, while recording grid scores as sensitivity only.
    """
    splits=inner_splits(len(a),seed,groups)
    preds={v:np.zeros_like(t) for v in MAP_ALPHAS}
    for i,j in splits:
        k,q=translator_kernel(a[i],a[j],wn,mode,drop)
        for v in MAP_ALPHAS: preds[v][j]=map_prediction(k,q,t[i],v)
    loss={str(v):float(np.sum((t-p)**2)) for v,p in preds.items()}
    alpha=.1 # frozen; no outer-label or OOF hyperparameter selection
    train_hat=preds[alpha]
    k,q=translator_kernel(a,b,wn,mode,drop)
    test_hat=map_prediction(k,q,t,alpha)
    return train_hat,test_hat,loss,alpha


def run_fold(d,tr,te,seed,numeric,groups=None,drop=None,decompose=True):
    a,b=d['ftir'][tr],d['ftir'][te]; ca,cb=d['chain'][tr],d['chain'][te]; y=d['y'][tr]
    x,z=ftir_features(a,b,d['wavenumbers'],drop)
    if NATIVE is not None:
        h,m,bmod,g=NATIVE; X=d['native_blocks']; grid=d['wavenumbers']
        pairs,windows,CR,CM,meta=h.build(m,bmod,g,X,grid,tr,te)
        fk,fq=pairs['FTIR B']; s1=meta['chain_rbf_scale'];s2=meta['chain_to_ftir_scale'];gamma=meta['gamma']
        A,Z,M,N,cix=m.prep(X['Chain'],tr,te);ok=np.isin(cix,np.flatnonzero(numeric));A,Z=A[:,ok],Z[:,ok]
        D=dist(A,A);E=dist(Z,A)
        if np.array_equal(numeric,d['full_mask']):
            nk,nq=bmod.scale(CR,s2);mk,mq=bmod.scale(CM,s2);ck,cq=bmod.scale(bmod.plus(CR,CM),s2)
        else:
            # Subset audit: same full gamma, numeric scale and mask, as frozen deletion logic.
            nk,nq=bmod.scale(g.rbf(D,E,gamma),s1*s2);mk,mq=bmod.scale(CM,s2);ck,cq=bmod.plus((nk,nq),(mk,mq))
        raw_train=np.exp(-gamma*D);raw_cross=np.exp(-gamma*E)
        test_diag=np.maximum(1-2*raw_cross.mean(1)+raw_train.mean(),0)*s1*s2
        if drop is not None:
            name=f'{drop[0]}-{drop[1]}'; full_pair=pairs['Model B'];deleted=windows[name]['Model B'];fk,fq=bmod.plus((fk,fq),bmod.plus(deleted,bmod.scale(full_pair,-1)))
        if np.array_equal(numeric,d['full_mask']):
            expected=pairs['Model B'] if drop is None else windows[f'{drop[0]}-{drop[1]}']['Model B']
            assert all(np.allclose(u,v,atol=1e-7,rtol=1e-8) for u,v in zip((fk+WEIGHT*ck,fq+WEIGHT*cq),expected)), '19h kernel reconstruction failed'
    else:
        fk,fq=centered_gram(x,z);tf=np.trace(fk)
        if tf<=0:raise ValueError('No active FTIR columns')
        if drop is not None:
            xf,zf=ftir_features(a,b,d['wavenumbers']);kfull,_=centered_gram(xf,zf);tf=float(np.trace(kfull))
        nk,nq,mk,mq,ck,cq,gamma,s1,s2,test_diag=chain_kernels(ca,cb,numeric,tf)
    # Freeze full Chain scale: controls retain original scale, not independently inflated.
    pred={'FTIR':krr(fk,fq,y),'FTIR+mask':krr(fk+WEIGHT*mk,fq+WEIGHT*mq,y),
          'Full':krr(fk+WEIGHT*ck,fq+WEIGHT*cq,y),'FTIR+numeric':krr(fk+WEIGHT*nk,fq+WEIGHT*nq,y)}
    # Same added numeric-kernel trace as Chain, same alpha, gamma recipe and mask.
    # Also record effective degrees of freedom: matching trace is not matching rank/df.
    rk,rq,_=rbf(x,z);rk,rq,_=scale_pair(rk,rq,np.trace(nk))
    pred['FTIR+RBF control']=krr(fk+WEIGHT*(rk+mk),fq+WEIGHT*(rq+mq),y)
    def df(k):
        e=np.maximum(eigh(k,eigvals_only=True),0);return float(1+np.sum(e/(e+ALPHA)))
    diag={'gamma':gamma,'rbf_scale':s1,'fusion_scale':s2,'df_full':df(fk+WEIGHT*ck),'df_ftir_rbf':df(fk+WEIGHT*(rk+mk))}
    if not decompose:return pred,diag
    t,tt=coords(nk,nq)
    if t.shape[1]==0:raise ValueError('No active Chain numeric kernel directions')
    # Projection reconstructs the exact numeric train/cross kernel up to tolerance.
    if not np.allclose(t@t.T,nk,rtol=1e-6,atol=1e-6) or not np.allclose(tt@t.T,nq,rtol=1e-6,atol=1e-6):
        raise RuntimeError('Chain RKHS reconstruction mismatch')
    diag['rank']=int(t.shape[1]);diag['map']={}
    for mode in MAPS:
        h,hh,loss,alpha=crossfit(a,b,d['wavenumbers'],t,tt,mode,seed,groups,drop)
        r,rr=t-h,tt-hh
        hk,hq=centered_gram(h,hh); ek,eq=centered_gram(r,rr)
        # Keep inherited component scale. Do not normalize weak residuals to full trace.
        basek,baseq=fk+WEIGHT*mk,fq+WEIGHT*mq
        for name,k,q in [('recoverable',hk,hq),('residual',ek,eq),('separate',hk+ek,hq+eq)]:
            pred[f'{mode}/{name}']=krr(basek+WEIGHT*k,baseq+WEIGHT*q,y)
        # Recombine vectors BEFORE constructing kernel: includes cross terms.
        jk,jq=centered_gram(h+r,hh+rr)
        pred[f'{mode}/recombined']=krr(basek+WEIGHT*jk,baseq+WEIGHT*jq,y)
        if not np.allclose(pred[f'{mode}/recombined'],pred['Full'],atol=1e-6):raise RuntimeError('Recombination does not match Full')
        denom=np.sum(tt**2); train_denom=np.sum(t**2)
        unseen_energy=float(np.maximum(test_diag-np.sum(tt**2,axis=1),0.).sum())
        diag['map'][mode]={'test_sse':float(np.sum(rr**2)),'test_sst_train_mean':float(denom),
            'test_full_rkhs_sse':float(np.sum(rr**2))+unseen_energy,'test_full_rkhs_sst':float(denom)+unseen_energy,
            'unseen_rkhs_energy':unseen_energy,'train_oof_sse':float(np.sum(r**2)),'train_sst':float(train_denom),
            'recoverable_trace_ratio':float(np.trace(hk)/np.trace(nk)),
            'residual_trace_ratio':float(np.trace(ek)/np.trace(nk)),
            'cross_trace_ratio':float((np.trace(nk)-np.trace(hk)-np.trace(ek))/np.trace(nk)),
            'alpha':alpha,'alpha_grid_oof_sse':loss,'df_recoverable':df(basek+WEIGHT*hk),'df_residual':df(basek+WEIGHT*ek)}
    return pred,diag


def load_native():
    global NATIVE
    import importlib.util
    root=Path(__file__).resolve().parent
    hp=Path(args.reference_19h) if args.reference_19h else root/'4_latent_19h_overfitting_audit_and_ftir_landscape.py'
    if not hp.exists() and not args.reference_19h:
        candidates=list(root.glob('4_latent_19h_overfitting_audit_and_ftir_landscape(*).py'))
        if len(candidates)==1:hp=candidates[0]
    if not hp.exists():raise FileNotFoundError(f'19h script not found: {hp}; use --reference-19h')
    spec=importlib.util.spec_from_file_location('stage19i_19h',hp);h=importlib.util.module_from_spec(spec);sys.modules[spec.name]=h;spec.loader.exec_module(h)
    m,mp=h.imp(args.reference_19a or root/'4_latent_19a_property_learnability_audit.py','stage19i_19a')
    b,bp=h.imp(args.reference_19b or root/'4_latent_19b_full_spectrum_conditional_learnability.py','stage19i_19b')
    g,gp=h.imp(args.reference_19g or root/'4_latent_19g_kernel_latent_space_interpretation.py','stage19i_19g')
    args.allow_no_manifest=False;args.permutations=200;args.learning_repeats=3;args.dpi=600
    # Existing 19a loader expects the same options passed by 19h, including out_dir.
    folds,raw,src=m.load(args,root);X=m.blocks(raw);n=len(raw['y']);ids=np.asarray(raw['ids'],str)
    if len(set(ids))!=n or not np.isfinite(raw['y']).all():raise ValueError('Invalid Item cohort')
    if n!=129 or len(raw['X'])!=854 or X['FTIR'].shape!=(129,714) or X['Chain'].shape!=(129,291):raise ValueError('Unexpected 19h cohort')
    hist=[(seed,list(folds(raw,seed,args.outer_folds))) for seed in args.seeds]
    fresh=[(seed,list(KFold(args.outer_folds,shuffle=True,random_state=seed).split(raw['y']))) for seed in args.fresh_seeds]
    cl,lab=h.structure_splits(m,X,raw,args)
    native_groups=m.groups();gn={str(k).lower():v for k,v in native_groups.items()}
    def mask(k):
        if k.lower() not in gn:return None
        v=np.asarray(gn[k.lower()]);out=np.zeros(291,bool)
        if v.dtype==bool:
            if v.shape!=(291,):raise ValueError('Invalid group mask '+k)
            return v.copy()
        out[v.astype(int)]=True;return out
    n3,n5=mask('N3'),mask('N5');full=n3|n5
    if n3.sum()!=97 or n5.sum()!=97 or full.sum()!=194:raise ValueError('19a N3/N5 definition mismatch')
    masks={'N3+N5':full,'N3':n3}
    for label in ['Contacts','Topology']:
        v=mask(label)
        if v is not None:masks[label]=v&full
        else:masks[label]=np.zeros(291,bool);warnings.warn(f'{label} not returned by 19a.groups(); skipping rather than guessing indices')
    # Names not required for kernel calculations. Use stable indices, not guessed names.
    d={'item_ids':ids,'y':np.asarray(raw['y'],float),'ftir':X['FTIR'],'chain':X['Chain'],'wavenumbers':np.asarray(raw['grid']), 'chain_names':np.array([f'Chain_col_{i:03d}' for i in range(291)]),'native_blocks':X,'full_mask':full,'native_sets':{'historical':hist,'fresh':fresh,'cluster':cl},'native_source':raw['source'],'native_cache':src,'native_hashes':{k:m.sha(v) for k,v in [('19h',hp),('19a',mp),('19b',bp),('19g',gp)]}}
    NATIVE=(h,m,b,g)
    return d,masks


def verify_native(d,out):
    if args.skip_reference_check:return {'status':'explicitly skipped; exploratory only'}
    root=Path(__file__).resolve().parent;hp=Path(args.reference_19h_json or root/'4_latent_19h_outputs'/'4_latent_19h_overfitting_audit_and_ftir_landscape.json')
    j=json.loads(hp.read_text(encoding='utf-8-sig'))
    if j['experiment']!='4_latent_19h_overfitting_audit_and_ftir_landscape' or j['target']!=args.target:raise ValueError('Wrong 19h reference JSON')
    if j['cohort']['Item']!=d['item_ids'].tolist() or not np.allclose(j['cohort']['actual_log10'],d['y'],atol=1e-7,rtol=0):raise ValueError('19h cohort mismatch')
    for k in ('Dataset_sha256','graphs_sha256','manifest_sha256'):
        if j['source'][k]!=d['native_source'][k]:raise ValueError('19h source changed: '+k)
    if j['reference_18c_17e']['sha256']!=d['native_cache']['sha256']:raise ValueError('19h 17e cache changed')
    for k in ('19a','19b','19g'):
        if j['reference_scripts'][k]['sha256']!=d['native_hashes'][k]:raise ValueError('19h helper changed: '+k)
    for k in ('seeds','fresh_seeds','outer_folds','preprocess'):
        if j['parameters'][k]!=getattr(args,k):raise ValueError('19h protocol changed: '+k)
    errors={}
    for p,v in out.items():
        name={'historical':'Historical','fresh':'Fresh','cluster':'Cluster'}[p];old={(int(z['seed']),int(z['fold'])):z for z in j['fold_metrics'][name]}
        for seed,splits in d['native_sets'][p]:
            for f,(tr,te) in enumerate(splits):
                z=old[seed,f]
                if sorted(z['train_items'])!=sorted(d['item_ids'][tr].tolist()) or sorted(z['test_items'])!=sorted(d['item_ids'][te].tolist()):raise ValueError('19h fold membership changed')
        for k,ref in [('FTIR','FTIR B'),('Full','Model B')]:
            err=float(np.max(np.abs(np.asarray(v['oof'][k])-np.asarray(j['OOF_predictions'][name][ref]))));errors[p+'/'+k]=err
    if max(errors.values())>1e-6:raise ValueError('19h OOF parity failed: '+str(errors))
    return {'status':'exact 19h OOF reproduced within 1e-6','max_abs_difference':errors,'reference_sha256':NATIVE[1].sha(hp)}


def load_bundle():
    if not args.bundle.exists():
        raise FileNotFoundError(f'{args.bundle} not found. Export raw Item-aligned arrays from 19h loader (see module docstring). No guessed paths or fabricated data.')
    with np.load(args.bundle,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    for k in ('item_ids','y','ftir','wavenumbers','chain','chain_names'):
        if k not in d:raise ValueError(f'Missing NPZ key: {k}')
    ids=np.asarray(d['item_ids']).astype(str).ravel(); d['item_ids']=ids;n=len(ids)
    if len(set(ids))!=n:raise ValueError('Duplicate item_ids; aggregate raw spectra by Item first')
    d['y']=np.asarray(d['y'],float).ravel();d['wavenumbers']=np.asarray(d['wavenumbers'],float).ravel()
    d['chain_names']=np.asarray(d['chain_names']).astype(str).ravel()
    for k in ('ftir','chain','rdkit','polymer'):
        if k in d:
            d[k]=clean(d[k]);
            if d[k].ndim!=2 or len(d[k])!=n:raise ValueError(f'{k} not aligned to item_ids')
    if len(d['y'])!=n or not np.isfinite(d['y']).all():raise ValueError('y must be finite log10 Barrer, aligned by Item')
    if d['ftir'].shape[1]!=len(d['wavenumbers']) or not np.isfinite(d['wavenumbers']).all():raise ValueError('Invalid wavenumbers')
    if d['chain'].shape[1]!=len(d['chain_names']) or len(set(d['chain_names']))!=len(d['chain_names']):raise ValueError('Invalid chain_names')
    if not args.allow_other_cohort and (n!=129 or d['ftir'].shape[1]!=714 or d['chain'].shape[1]!=291):raise ValueError('Expected 129 Items x 714 FTIR x 291 Chain; use --allow-other-cohort only for a documented alternative')
    if not args.allow_other_cohort and (d['wavenumbers'].min()<350 or d['wavenumbers'].max()>4500 or d['wavenumbers'].max()<4300):raise ValueError('Unexpected FTIR grid; use cm^-1')
    if np.any(~np.isfinite(d['ftir']).any(1)):raise ValueError('An Item has no FTIR observations')
    return d


def group_masks(names, data=None):
    import re
    s=np.char.lower(names.astype(str))
    n3=np.array([bool(re.search(r'(?:^|[^a-z0-9])n[_-]?3(?:[^0-9]|$)',v)) for v in s]);n5=np.array([bool(re.search(r'(?:^|[^a-z0-9])n[_-]?5(?:[^0-9]|$)',v)) for v in s])
    contact=np.array([any(k in v for k in ('contact','triangle','edge_density','edge density')) for v in s])
    topo=np.array([any(k in v for k in ('topo','betti','beta0','beta1','b0_','b1_','edge_density','triangle','nonlocal_contact','interrepeat_contact','inter_repeat_contact')) for v in s])
    full=n3|n5
    # Geometry has one inter-repeat contact descriptor; avoid confusing it with
    # the topology contact family. Explicit masks from 19h override heuristics.
    topo &= ~np.array([('inter_repeat_contact' in v or 'interrepeat_contact' in v or 'inter-repeat_contact' in v) and not any(k in v for k in ('topo','vr','rips','threshold','radius','2.0','2.5','3.0','3.5','4.0','_r2','_r3','_r4')) for v in s])
    if data is not None:
        for key, target in [('topology_mask', 'topo'),('contacts_mask','contact')]:
            if key in data:
                v=np.asarray(data[key],dtype=bool).ravel()
                if v.shape!=full.shape:raise ValueError(f'{key} must align with chain_names')
                if target=='topo':topo=v
                else:contact=v
    if not args.allow_other_cohort and (full&topo).sum()!=140:
        warnings.warn(f'Topology heuristic found {(full&topo).sum()} rather than 140 N3/N5 columns; secondary Topology audit disabled. Supply exact topology_mask in NPZ.')
        topo=np.zeros_like(full)
    if not args.allow_other_cohort and (n3.sum()!=97 or n5.sum()!=97):raise ValueError(f'N3/N5 must each have 97 columns, got {n3.sum()}/{n5.sum()}; check chain_names')
    if not full.any():raise ValueError('No N3/N5 names detected')
    return {'N3+N5':full,'N3':n3,'Contacts':full&contact,'Topology':full&topo}


def cluster_labels(d,seed):
    if 'rdkit' not in d or 'polymer' not in d:raise ValueError('Cluster split requires cluster_folds or raw rdkit and polymer arrays')
    def block(a,pca=False):
        x=apply_z(a,fit_z(a));
        if pca:x=PCA(n_components=min(24,x.shape[1],len(x)-1),random_state=seed).fit_transform(x)
        return x/max(np.sqrt(np.mean(np.sum(x*x,axis=1))),1e-12)
    x=np.column_stack([block(d['rdkit']),block(d['polymer'],True)])
    return KMeans(n_clusters=args.outer_folds,random_state=seed,n_init=20).fit_predict(x)


def fold_labels(d,protocol,seed):
    n=len(d['y']); key=protocol+'_folds'; sk=protocol+'_seeds'
    if args.manifest:
        tab=pd.read_csv(args.manifest,dtype={'item_id':str});need={'item_id','seed','fold','protocol'}
        if not need.issubset(tab):raise ValueError(f'Manifest columns required: {need}')
        t=tab[(tab.protocol==protocol)&(tab.seed==seed)]
        if len(t):
            if t.item_id.duplicated().any() or set(t.item_id)!=set(d['item_ids']):raise ValueError('Manifest IDs differ from cohort')
            return t.set_index('item_id').loc[d['item_ids'],'fold'].to_numpy(), 'CSV manifest'
    if key in d:
        a=np.asarray(d[key]);
        if a.ndim==1:
            if protocol!='cluster':raise ValueError(f'{key} must specify folds for every seed')
            return a,'NPZ manifest (single cluster partition)'
        seeds=np.asarray(d.get(sk,[])).astype(int);ix=np.flatnonzero(seeds==seed)
        if len(ix)!=1:raise ValueError(f'{key} missing seed {seed} or {sk}')
        return a[ix[0]],'NPZ manifest'
    if protocol=='cluster':return cluster_labels(d,seed),'generated structure clusters; not exact 19h'
    if protocol=='canonical':
        if 'canonical_groups' not in d:raise ValueError('canonical_groups required')
        g=np.asarray(d['canonical_groups']).astype(str); folds=np.empty(n,int)
        # Shuffle unique groups; allocate greedily by group size, stable shuffled ties.
        rng=np.random.default_rng(seed); u,c=np.unique(g,return_counts=True);order=rng.permutation(len(u));order=order[np.argsort(-c[order],kind='stable')];sizes=np.zeros(args.outer_folds,int)
        for i in order:
            j=int(np.argmin(sizes));folds[g==u[i]]=j;sizes[j]+=c[i]
        return folds,'generated canonical group split'
    if protocol=='historical' and not args.allow_generated_splits:raise ValueError('Historical manifest missing; pass --manifest or historical_folds/historical_seeds. Do not relabel new splits as historical.')
    folds=np.empty(n,int);offset=109729 if protocol=='fresh' else 0
    for j,(_,test) in enumerate(KFold(args.outer_folds,shuffle=True,random_state=seed+offset).split(np.arange(n))):folds[test]=j
    return folds,'generated fresh seed offset' if protocol=='fresh' else 'generated substitute (NOT historical)'


def score(y,p):
    return float(1-np.sum((p-y)**2)/max(np.sum((y-y.mean())**2),1e-15))


def metrics(y,p):
    return {'r2':float(np.mean([score(y,x) for x in p])),'rmse':float(np.mean(np.sqrt(np.mean((p-y)**2,axis=1)))), 'mae':float(np.mean(np.abs(p-y))),'seed_r2':[score(y,x) for x in p]}


def boot_delta(y,a,b,inds):
    # Average per-seed R2 difference; paired Item bootstrap (conditional on fixed OOF).
    diff=np.mean((a-y)**2-(b-y)**2,axis=0);den=np.sum((y[inds]-y[inds].mean(1,keepdims=True))**2,axis=1);valid=den>1e-12
    vals=diff[inds[valid]].sum(1)/den[valid];point=float(diff.sum()/np.sum((y-y.mean())**2))
    return {'delta_r2':point,'ci95':[float(x) for x in np.quantile(vals,[.025,.975])] if len(vals) else [None,None]}


def audit(d,masks):
    n=len(d['y']);y=d['y']; rng=np.random.default_rng(9182);inds=rng.integers(0,n,size=(args.bootstrap,n)); allout={}
    for protocol in args.protocols:
        sets=d['native_sets'][protocol] if 'native_sets' in d else None
        seeds=[x[0] for x in sets] if sets is not None else ([19088] if protocol=='cluster' else (args.fresh_seeds if protocol=='fresh' and args.bundle is None and not args.self_test else args.seeds))
        preds={k:np.full((len(seeds),n),np.nan) for k in CORE}
        group_preds={g:{f'{m}/{p}':np.full((len(seeds),n),np.nan) for m in MAPS for p in ('recoverable','residual')}|{'Full':np.full((len(seeds),n),np.nan),'FTIR+mask':np.full((len(seeds),n),np.nan)} for g in ('N3','Contacts','Topology') if masks[g].any()}
        win_preds={w:{k:np.full((len(seeds),n),np.nan) for k in ('FTIR','Full','FTIR+mask','RBF/recoverable','RBF/residual')} for w in WINDOWS}
        # Main decomposition on all protocols; secondary group/window audits on historical and fresh only.
        secondary=protocol in ('historical','fresh')
        fold_records=[];sources=[];fold_rows=[]
        for si,seed in enumerate(tqdm(seeds,desc=f'{protocol}: seeds',unit='seed')):
            if sets is not None:
                labels=np.full(n,-1,int)
                for fi,(tr,te) in enumerate(sets[si][1]):labels[te]=fi
                source='19h original protocol'
            else:labels,source=fold_labels(d,protocol,seed)
            sources.append(source);labels=np.asarray(labels)
            if labels.shape!=(n,) or pd.isna(labels).any() or len(np.unique(labels))!=args.outer_folds:raise ValueError(f'Invalid {protocol} fold labels')
            fold_rows.append(labels.tolist())
            if protocol=='canonical':
                g=np.asarray(d['canonical_groups']).astype(str)
                if any(len(set(labels[g==v]))!=1 for v in np.unique(g)):raise ValueError('Canonical group crosses folds')
            for f in tqdm(np.unique(labels),desc=f'seed {seed}',leave=False,unit='fold'):
                if sets is not None:tr,te=map(lambda v:np.asarray(v,int),sets[si][1][int(f)])
                else:te=np.flatnonzero(labels==f);tr=np.flatnonzero(labels!=f)
                innerg=np.asarray(d['canonical_groups'])[tr] if protocol=='canonical' else (labels[tr] if protocol=='cluster' and len(np.unique(labels[tr]))>=args.inner_folds else None)
                p,diag=run_fold(d,tr,te,seed,masks['N3+N5'],innerg)
                for k in CORE:preds[k][si,te]=p[k]
                fold_records.append({'seed':seed,'fold':str(f),'n_train':len(tr),'n_test':len(te),**diag})
                if secondary:
                    for g,gp in group_preds.items():
                        q,_=run_fold(d,tr,te,seed,masks[g],innerg)
                        for k in gp:gp[k][si,te]=q[k]
                    for w,lim in WINDOWS.items():
                        q,_=run_fold(d,tr,te,seed,masks['N3+N5'],innerg,drop=lim)
                        for k in win_preds[w]:win_preds[w][k][si,te]=q[k]
        if any(not np.isfinite(p).all() for p in preds.values()):raise RuntimeError('Incomplete OOF predictions')
        m={k:metrics(y,v) for k,v in preds.items()};delta={k:boot_delta(y,preds['FTIR+mask'],v,inds) for k,v in preds.items()}
        main_comparisons={f'{k} vs {base}':boot_delta(y,preds[base],preds[k],inds) for k,base in [('Full','FTIR'),('Full','FTIR+mask'),('Full','FTIR+RBF control'),('RBF/residual','RBF/recoverable'),('Linear/residual','Linear/recoverable'),('RBF/separate','Full')]}
        rec={}
        for mode in MAPS:
            v=[f['map'][mode] for f in fold_records];rec[mode]={'test_projected_skill':1-sum(q['test_sse'] for q in v)/max(sum(q['test_sst_train_mean'] for q in v),1e-12),'test_full_rkhs_skill':1-sum(q['test_full_rkhs_sse'] for q in v)/max(sum(q['test_full_rkhs_sst'] for q in v),1e-12),'train_crossfit_skill':1-sum(q['train_oof_sse'] for q in v)/max(sum(q['train_sst'] for q in v),1e-12),**{k:float(np.mean([q[k] for q in v])) for k in ('recoverable_trace_ratio','residual_trace_ratio','cross_trace_ratio')}}
        gg={};ww={}
        if secondary:
            for g,gp in group_preds.items():
                gg[g]={'metrics':{k:metrics(y,v) for k,v in gp.items()},'delta_vs_own_mask':{k:boot_delta(y,gp['FTIR+mask'],v,inds) for k,v in gp.items()}}
            for w,wp in win_preds.items():
                # Interaction of conditional gains in R2, computed as paired SSE differences.
                # Positive = Chain helps more after removing window (predictive substitution candidate).
                full_diff=np.mean((preds['FTIR+mask']-y)**2-(preds['Full']-y)**2,axis=0)
                drop_diff=np.mean((wp['FTIR+mask']-y)**2-(wp['Full']-y)**2,axis=0)
                diff=drop_diff-full_diff;den=np.sum((y[inds]-y[inds].mean(1,keepdims=True))**2,axis=1);valid=den>1e-12;v=diff[inds[valid]].sum(1)/den[valid]
                ww[w]={'metrics':{k:metrics(y,p) for k,p in wp.items()},'chain_gain_after_drop':boot_delta(y,wp['FTIR+mask'],wp['Full'],inds),'conditional_gain_change':{'delta_r2':float(diff.sum()/np.sum((y-y.mean())**2)),'ci95':np.quantile(v,[.025,.975]).tolist()},'decomposition_gain_after_drop':{k:boot_delta(y,wp['FTIR+mask'],wp[k],inds) for k in ('RBF/recoverable','RBF/residual')}}
        allout[protocol]={'split_sources':sources,'folds':fold_rows,'metrics':m,'delta_vs_mask':delta,'comparisons':main_comparisons,'recovery':rec,'group_audit':gg,'window_audit':ww,'fold_diagnostics':fold_records,'oof':{k:np.round(v,7).tolist() for k,v in preds.items()},'group_oof':{g:{k:np.round(v,7).tolist() for k,v in gp.items()} for g,gp in group_preds.items()} if secondary else {},'window_oof':{w:{k:np.round(v,7).tolist() for k,v in wp.items()} for w,wp in win_preds.items()} if secondary else {}}
        print(f"{protocol}: FTIR={m['FTIR']['r2']:.4f}  Full={m['Full']['r2']:.4f}  RBF-rec={m['RBF/recoverable']['r2']:.4f}  RBF-res={m['RBF/residual']['r2']:.4f}",flush=True)
    return allout


def draw(out,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,'axes.titlesize':10,'axes.linewidth':.85,'xtick.major.width':.8,'ytick.major.width':.8,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,3,figsize=(12.6,8.0),constrained_layout=True)
    protocols=list(out); primary='fresh' if 'fresh' in out else protocols[0]; data=out[primary]
    def panel(ax,letter,title):
        ax.set_title(title,loc='left',fontweight='semibold',pad=9);ax.text(-.12,1.04,letter,transform=ax.transAxes,fontsize=13,fontweight='bold');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15,linewidth=.6);ax.set_axisbelow(True)
    ax=axs[0,0]; keys=['FTIR','FTIR+mask','FTIR+RBF control','Full']; x=np.arange(len(protocols));w=.19
    for i,k in enumerate(keys):ax.bar(x+(i-1.5)*w,[out[p]['metrics'][k]['r2'] for p in protocols],w,label=k,color=COLORS[i],edgecolor='white',linewidth=.4)
    ax.set_xticks(x,protocols,rotation=15);ax.set_ylabel('Mean OOF $R^2$');ax.axhline(0,color='.5',lw=.7);ax.legend(fontsize=7,frameon=False);panel(ax,'a','Frozen model and controls')
    ax=axs[0,1]; labels=['Recoverable','Residual','Separate'];x=np.arange(3);w=.32
    for i,m in enumerate(MAPS):ax.bar(x+(i-.5)*w,[data['metrics'][f'{m}/{p.lower()}']['r2'] for p in labels],w,label=m,color=COLORS[4+i])
    for k,style in [('Full','-'),('FTIR+mask','--')]:ax.axhline(data['metrics'][k]['r2'],ls=style,color='.28',lw=1,label=k)
    ax.set_xticks(x,labels,rotation=13);ax.set_ylabel('Mean OOF $R^2$');ax.legend(fontsize=7,frameon=False);panel(ax,'b',f'Chain decomposition ({primary})')
    ax=axs[0,2];x=np.arange(len(protocols));w=.33
    for i,m in enumerate(MAPS):ax.bar(x+(i-.5)*w,[out[p]['recovery'][m]['test_projected_skill'] for p in protocols],w,label=m,color=COLORS[4+i])
    ax.set_xticks(x,protocols,rotation=15);ax.axhline(0,color='.5',lw=.7);ax.set_ylabel('Projected Chain recovery skill');ax.legend(frameon=False);panel(ax,'c','FTIR → Chain recovery')
    ax=axs[1,0]; keys=['Full','FTIR+RBF control','Linear/recoverable','Linear/residual','RBF/recoverable','RBF/residual']; ys=np.arange(len(keys));
    for i,k in enumerate(keys):
        q=data['delta_vs_mask'][k];v=q['delta_r2'];lo,hi=q['ci95'];ax.plot([lo,hi],[i,i],color=COLORS[i],lw=1.5);ax.scatter(v,i,color=COLORS[i],s=28,zorder=3)
    ax.set_yticks(ys,keys,fontsize=8);ax.invert_yaxis();ax.axvline(0,color='.5',ls='--',lw=.8);ax.set_xlabel('Δ $R^2$ vs FTIR + mask');panel(ax,'d','Paired bootstrap (95% CI)')
    ax=axs[1,1]; gg=data['group_audit']; keys=['Full','RBF/recoverable','RBF/residual'];x=np.arange(len(gg));w=.23
    if gg:
        for i,k in enumerate(keys):ax.bar(x+(i-1)*w,[gg[g]['delta_vs_own_mask'][k]['delta_r2'] for g in gg],w,label=k,color=COLORS[2+i])
        ax.set_xticks(x,list(gg),rotation=12);ax.legend(fontsize=7,frameon=False)
    else:ax.text(.5,.5,'Secondary audit not requested',ha='center',transform=ax.transAxes)
    ax.axhline(0,color='.5',lw=.7);ax.set_ylabel('Δ $R^2$ vs matched mask');panel(ax,'e','Chain descriptor groups')
    ax=axs[1,2];ww=data['window_audit'];x=np.arange(len(ww));w=.32
    if ww:
        orig=data['delta_vs_mask']['Full']['delta_r2'];ax.bar(x-w/2,[orig]*len(x),w,label='Full spectrum',color=COLORS[0]);ax.bar(x+w/2,[ww[k]['chain_gain_after_drop']['delta_r2'] for k in ww],w,label='Window removed',color=COLORS[2]);ax.set_xticks(x,list(ww),rotation=20);ax.legend(fontsize=7,frameon=False)
    else:ax.text(.5,.5,'Secondary audit not requested',ha='center',transform=ax.transAxes)
    ax.axhline(0,color='.5',lw=.7);ax.set_ylabel('Conditional Chain Δ $R^2$');ax.set_xlabel('Removed window (cm$^{-1}$)');panel(ax,'f','Spectral-window substitution')
    for ax in axs.ravel():ax.set_box_aspect(.92)
    fig.savefig(path,dpi=600,facecolor='white');plt.close(fig)


def selftest():
    global args
    args.allow_other_cohort=True;args.inner_folds=3;args.outer_folds=3;args.seeds=[40];args.protocols=['fresh','cluster'];args.bootstrap=20
    rng=np.random.default_rng(88);n=36;f=rng.normal(size=(n,35));c=rng.normal(size=(n,12));c[:,0]=f[:,0]+rng.normal(size=n)*.1;c[0,1]=np.nan
    d={'item_ids':np.array([f'Item{i}' for i in range(n)]),'y':f[:,0]+np.nan_to_num(c[:,2])+.2*rng.normal(size=n),'ftir':f,'chain':c,'wavenumbers':np.linspace(800,3500,35),'chain_names':np.array([f'N{j}_{k}' for j in [3,5] for k in ['contact','betti','shape','angle','edge_density','torsion']]),'cluster_folds':np.repeat(np.arange(3),12)}
    masks=group_masks(d['chain_names']);out=audit(d,masks)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        draw(out,Path(tmp)/'test.png'); assert (Path(tmp)/'test.png').stat().st_size>0
        json.dumps(out,allow_nan=False)
    print('SELF-TEST PASSED: synthetic only; no scientific output saved.')


def main():
    if args.threads<1 or args.bootstrap<1 or args.inner_folds<2 or args.outer_folds<3:raise ValueError('Invalid run parameters')
    with threadpool_limits(limits=args.threads):
        if args.self_test:return selftest()
        if args.bundle is None:
            if 'canonical' in args.protocols:raise ValueError('Canonical split requires explicit canonical_groups; use separate legacy bundle audit')
            d,masks=load_native()
        else:d=load_bundle();masks=group_masks(d['chain_names'],d)
        print(f"Items={len(d['y'])}, FTIR={d['ftir'].shape[1]}, Chain={d['chain'].shape[1]}, groups={ {k:int(v.sum()) for k,v in masks.items()} }")
        out=audit(d,masks)
    exact_audit=verify_native(d,out) if NATIVE is not None else {'status':'legacy bundle; not exact 19h'}
    refs={'historical':{'FTIR':.5321,'Full':.6438},'fresh':{'FTIR':.5231,'Full':.6276},'cluster':{'FTIR':.3396,'Full':.4832}}
    parity={p:{k:{'19h_record':v,'19i':out[p]['metrics'][k]['r2'],'difference':out[p]['metrics'][k]['r2']-v} for k,v in refs[p].items()} for p in out if p in refs}
    result={'stage':'19i','revision':'19i-v2-native19h','historical_audit':exact_audit,'source':d.get('native_source'),'reference_scripts_sha256':d.get('native_hashes'),'reference_cache':d.get('native_cache'),'parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'missing_secondary_groups':[k for k,v in masks.items() if not v.any()],'model_B':{'alpha':ALPHA,'chain_weight':WEIGHT,'gamma_multiplier':GAMMA_MULT,'spectral_weights':{'1120-1200':8,'3200-3400':4},'translator_alpha':.1,'translator_alpha_grid_diagnostic':MAP_ALPHAS},'cohort':{'item_ids':d['item_ids'].tolist(),'y_log10_barrer':d['y'].tolist(),'wavenumbers':d['wavenumbers'].tolist(),'chain_names':d['chain_names'].tolist(),'chain_names_are_column_ids':NATIVE is not None,'chain_groups':{k:d['chain_names'][v].tolist() for k,v in masks.items()}},'baseline_parity_descriptive':parity,'baseline_parity_warning':any(abs(q['difference'])>.02 for x in parity.values() for q in x.values()),'protocols':out,'caveats':[
        'Native mode reuses 19h build, 19a prep/load and original historical/fresh/cluster folds; legacy NPZ mode is not an exact continuation. Numeric-only FTIR translator; property baseline retains FTIR masks. Native group subsets inherit full gamma and scales, and full missing mask.',
        'Target Chain coordinates defined in outer-train numerical RKHS with a single scale and basis; test projection uses only test-to-train kernel. Inner mapper uses only inner training targets; outer-train Chain preprocessing is shared across inner folds to define fixed target geometry. Inner diagnostics not independent estimates of the entire target-construction pipeline.',
        'Translator fixed alpha .1 after mean-diagonal normalization; grid diagnostic only. No property-label tuning. Recovered/residual components inherit scales, share mask and fixed property hyperparameters; cross terms are not independent, separate kernel omits cross terms; recombination must match Full.',
        'FTIR+RBF control matches added numeric kernel trace and regularization, not exact effective degrees of freedom. Native group subsets preserve the full Chain gamma, scaling and missingness masks; legacy bundle subsets use their own trace matching. Group contributions overlap.',
        'Window removal holds the Chain scaling fixed to complete-FTIR trace; all spectral/translator fits are redone on retained columns. Conditional gain is model-level substitution, not causal mediation. Window-specific interpretation needs independent confirmation.',
        'Bootstrap fixed OOF Item resampling, not refitting uncertainty; repeated seeds dependent, no multiple comparison correction. Nominal Item splits may share canonical structure; cluster split is internal stress test.',
        'Unrecovered by chosen translators does not imply independent physical information. Recoverable features are functions of FTIR, not extra measurements.'
    ]}
    if args.out_dir is None:args.out_dir=Path(__file__).resolve().parent/'4_latent_19i_outputs'
    args.out_dir=Path(args.out_dir)
    args.out_dir.mkdir(parents=True,exist_ok=True);payload=json.dumps(NATIVE[3].clean(result) if NATIVE is not None else result,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(payload)>10_000_000:raise RuntimeError('JSON exceeds 10 MB; reduce saved arrays explicitly')
    png=args.out_dir/(STEM+'.png');draw(out,png);js=args.out_dir/(STEM+'.json');
    if len(payload)+png.stat().st_size>=10_000_000:raise RuntimeError('PNG + JSON exceed 10 MB')
    js.write_bytes(payload)
    if result['baseline_parity_warning']: print('WARNING: baseline differs from 19h by >0.02 R2 in at least one comparison. Check fold manifests and original preprocessing before interpreting 19i as exact continuation.',flush=True)
    print(f'PNG: {png}\nJSON: {js} ({len(payload)/1e6:.3f} MB)\nBaseline parity: {parity}')

if __name__=='__main__':
    main()
