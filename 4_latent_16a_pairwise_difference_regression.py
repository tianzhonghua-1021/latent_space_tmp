#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_16a | Leakage-safe pairwise difference regression (PADRE-style).
Run from the existing polybench2026 project with the original 14f/14e/13b
helpers and the 14f JSON manifest. Uses the 14g cohort and FTIR/RDKit blocks.
Optional frozen Polymer embeddings: --encoder-mode require (legacy 13d loader)
or --embedding-npz / --polymer-embeddings. No label-optimized 15-series features.
All pairs and anchors are built only inside training folds; no test labels.
Outputs one PNG at 600 dpi and one compact JSON (<10 MB).
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold
from scipy.spatial.distance import cdist
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

NAME='4_latent_16a_pairwise_difference_regression'
KSET=(0,5,15,30)  # 0 means every training polymer; candidates fixed before evaluation
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2','H2','He','N2','O2','CH4'],default='CO2')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026])
    p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--ftir-dim',type=int,default=24)
    p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--iterations',type=int,default=400);p.add_argument('--depth',type=int,default=6)
    p.add_argument('--learning-rate',type=float,default=.05);p.add_argument('--l2',type=float,default=5.)
    p.add_argument('--pair-iterations',type=int,default=200);p.add_argument('--pair-depth',type=int,default=4)
    p.add_argument('--ridge-alpha',type=float,default=10.);p.add_argument('--low-threshold',type=float,default=-2.)
    p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw')
    for k in ['input-dir','reference-script','reference-14e','reference-14f','manifest','out-dir','checkpoint']:
        p.add_argument('--'+k)
    p.add_argument('--encoder-mode',choices=['off','auto','require'],default='off')
    g=p.add_mutually_exclusive_group();g.add_argument('--embedding-npz');g.add_argument('--polymer-embeddings')
    p.add_argument('--embedding-prefix',default='emb_');p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--allow-no-manifest',action='store_true');p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or min(a.outer_folds,a.inner_folds)<2 or min(a.threads,a.ftir_dim,a.polymer_dim,a.bootstrap,a.iterations,a.pair_iterations,a.pair_depth)<1 or a.ridge_alpha<=0:p.error('Invalid configuration')
    if a.self_test:a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.ftir_dim=8;a.polymer_dim=6;a.iterations=15;a.pair_iterations=12;a.bootstrap=100
    return a

def imp(path,name):
    path=Path(path)
    if not path.is_file():raise FileNotFoundError(path)
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def pool(A,inv,n):
    A=np.asarray(A,float); one=A.ndim==1
    if one:A=A[:,None]
    out=np.zeros((n,A.shape[1]));cnt=np.zeros_like(out);ok=np.isfinite(A)
    np.add.at(out,inv,np.where(ok,A,0.));np.add.at(cnt,inv,ok.astype(float))
    out=np.divide(out,cnt,out=np.full_like(out,np.nan),where=cnt>0)
    return out[:,0] if one else out

def load(a,root):
    if a.self_test:
        rng=np.random.default_rng(16);n=36;ids=np.array([f'{i:03d}' for i in range(n)]);inv=np.repeat(np.arange(n),3)
        C=rng.normal(size=(n,12));y=1.4*np.sin(C[:,0])+C[:,1]+.2*rng.normal(size=n)
        X=C[inv]@rng.normal(size=(12,70))+.3*rng.normal(size=(len(inv),70));stats=rng.normal(size=(len(inv),8));S=C@rng.normal(size=(12,16));S[0]=np.nan
        return dict(ids=ids,inv=inv,y=y,X=X,stats=stats,C=C,S=S,ref=None,e=None,source={'synthetic':True},manifest=None)
    f=imp(a.reference_14f or root/'4_latent_14f_residual_learnability_audit.py','stage16a_14f')
    e=f.load_module(Path(a.reference_14e).resolve() if a.reference_14e else root/'4_latent_14e_virtual_descriptor_discovery.py')
    ref,refpath=e.import_reference(root,a.reference_script)
    base=ref.locate_source(root,a.input_dir);meta,link,raw=ref.cohort(base,a.target);X,grid=ref.read_spectra(base,link,meta)
    X=np.asarray(X,float)
    if a.preprocess=='spectrum_zscore':X=ref.row_zscore(X)
    groups=np.array([ref.group_id_string(g) for g in meta.Item]);ids,inv=np.unique(groups,return_inverse=True)
    rowy=np.log10(meta[ref.TARGETS[a.target]].to_numpy(float));y=pool(rowy,inv,len(ids))
    if not np.isfinite(rowy).all() or not np.allclose(y[inv],rowy,atol=1e-9,rtol=0):raise ValueError('Inconsistent polymer labels')
    rd,rdstat=e.chem_features(ref,raw,groups,True)
    if not rd:raise RuntimeError('RDKit feature generation failed: '+str(rdstat))
    C=pool(np.column_stack(list(rd.values())),inv,len(ids));Z=ref.row_zscore(X);cols=[]
    for lo,hi in e.BANDS:
        keep=(grid>=lo)&(grid<hi)
        if keep.any():cols.extend([Z[:,keep].mean(1),Z[:,keep].std(1)])
    stats=np.column_stack(cols)
    mp=Path(a.manifest).resolve() if a.manifest else root/'4_latent_14f_outputs'/'4_latent_14f_residual_learnability_audit.json'
    manifest=json.loads(mp.read_text(encoding='utf-8-sig')) if mp.is_file() else None
    if not manifest and (a.manifest or not a.allow_no_manifest):raise FileNotFoundError(f'14f manifest required: {mp}; --allow-no-manifest is exploratory only')
    if manifest:
        if manifest['target']!=a.target:raise ValueError('14f target mismatch')
        rows=manifest['polymer_predictions'];lookup={str(r['Item']):float(r['actual']) for r in rows}
        if set(lookup)!=set(ids) or any(abs(lookup[g]-v)>1e-5 for g,v in zip(ids,y)):raise ValueError('14f cohort/label mismatch')
        if manifest['cohort']['n_spectra']!=len(X):raise ValueError('14f spectrum count mismatch')
    S=None;si={'status':'off'}
    if a.embedding_npz or a.polymer_embeddings:
        pp=Path(a.embedding_npz or a.polymer_embeddings).resolve()
        if a.embedding_npz:
            with np.load(pp,allow_pickle=False) as z:keys=z['Item'].ravel();mat=z['S']
        else:
            import pandas as pd
            z=pd.read_csv(pp);keys=z.Item.to_numpy();cols=[c for c in z if c.startswith(a.embedding_prefix) and c!='Item'];mat=z[cols].to_numpy(float)
        keys=[ref.group_id_string(k.decode() if isinstance(k,bytes) else k) for k in keys];mat=np.asarray(mat,float)
        if len(set(keys))!=len(keys) or mat.ndim!=2 or mat.shape[0]!=len(keys) or not mat.shape[1]:raise ValueError('Invalid embedding file')
        lookup=dict(zip(keys,mat));S=np.stack([lookup.get(g,np.full(mat.shape[1],np.nan)) for g in ids]);si={'status':'provided','path':str(pp),'sha256':hashfile(pp)}
    elif a.encoder_mode!='off':
        prior=imp(root/'4_latent_13d_identity_property_spectral_information_audit.py','stage16a_13d')
        rawids=np.unique(meta.Item.to_numpy());V,si=prior.load_emb(root,meta,rawids,a)
        if V is not None:
            mapping={ref.group_id_string(g):v for g,v in zip(rawids,V)};S=np.stack([mapping[g] for g in ids])
        elif a.encoder_mode=='require':raise RuntimeError('Polymer embeddings unavailable')
    if S is not None:
        if S.ndim!=2 or len(S)!=len(ids):raise ValueError('Invalid Polymer alignment')
        si['missing_items']=ids[~np.isfinite(S).all(axis=1)].tolist()
        if not np.isfinite(S).all(1).any():raise ValueError('No valid Polymer embeddings')
    source={'synthetic':False,'Bath_root':str(base),'reference_script':str(refpath),'reference_script_sha256':hashfile(refpath),'Dataset_sha256':hashfile(base/'data/bath1709/Dataset.csv'),'graphs_sha256':hashfile(base/'data/bath1709/graphs.csv'),'manifest':str(mp) if manifest else None,'manifest_sha256':hashfile(mp) if manifest else None,'RDKit_names':list(rd),'RDKit_status':rdstat,'Polymer':si}
    return dict(ids=ids,inv=inv,y=y,X=X,stats=stats,C=C,S=S,ref=ref,e=e,source=source,manifest=manifest)

def standard(A,B):
    A=np.asarray(A,float);B=np.asarray(B,float);keep=np.isfinite(A).any(0)
    if not keep.any():raise ValueError('No observed training features')
    A=A[:,keep];B=B[:,keep];med=np.nanmedian(np.where(np.isfinite(A),A,np.nan),axis=0)
    A=np.where(np.isfinite(A),A,med);B=np.where(np.isfinite(B),B,med)
    s=StandardScaler().fit(A);return s.transform(A),s.transform(B)

def pca(A,B,k,seed):
    dim=min(k,len(A)-1,A.shape[1]);p=PCA(n_components=dim,svd_solver='randomized',random_state=seed)
    return standard(p.fit_transform(A),p.transform(B))

def row_idx(d,idx):return np.flatnonzero(np.isin(d['inv'],idx))

def ordered_pool(A,groupidx,idx):
    pos={int(g):i for i,g in enumerate(idx)};inv=np.array([pos[int(g)] for g in groupidx]);return pool(A,inv,len(idx))

def features(d,tr,te,a,seed):
    # Fit FTIR PCA on training spectra, then pool; exactly the 14g feature recipe.
    rt,rv=row_idx(d,tr),row_idx(d,te);X=d['X'];zt,zv=pca(X[rt],X[rv],a.ftir_dim,seed)
    Ft=ordered_pool(np.c_[zt,d['stats'][rt]],d['inv'][rt],tr);Fv=ordered_pool(np.c_[zv,d['stats'][rv]],d['inv'][rv],te)
    F=standard(Ft,Fv);R=standard(d['C'][tr],d['C'][te]);blocks={'FTIR':F,'RDKit':R,'Fusion':tuple(np.c_[F[j],R[j]] for j in (0,1))}
    if d['S'] is not None:
        S=d['S'];st,sv=standard(S[tr],S[te]);st,sv=pca(st,sv,a.polymer_dim,seed)
        # Keep the entire 14f cohort: fold-local median imputation, plus missing flag.
        mt=(~np.isfinite(S[tr]).all(1)).astype(float);mv=(~np.isfinite(S[te]).all(1)).astype(float)
        st,sv=np.c_[st,mt],np.c_[sv,mv];blocks['Polymer']=(st,sv);blocks['All']=tuple(np.c_[F[j],R[j],(st,sv)[j]] for j in (0,1))
    return blocks,(rt,rv,zt,zv)

def cat(a,seed,pair=False):
    # Direct and pair CatBoost have matched hyperparameters; historical Cat uses 14g settings separately.
    return CatBoostRegressor(iterations=a.pair_iterations,depth=a.pair_depth,learning_rate=a.learning_rate,l2_leaf_reg=a.l2,thread_count=a.threads,random_seed=int(seed),verbose=False,allow_writing_files=False)

def pair_matrix(A,B):
    D=A-B;return np.ascontiguousarray(np.c_[A,B,D,np.abs(D)],dtype=np.float32)

def fit_pair(A,y,a,seed):
    n=len(y);i,j=np.where(~np.eye(n,dtype=bool));M=pair_matrix(A[i],A[j]);v=y[i]-y[j]
    return cat(a,seed,True).fit(M,v),len(v)

def candidates(m,A,B,y):
    # Query–train pairs only. Enforce exact antisymmetry by averaging both directions.
    i=np.repeat(np.arange(len(B)),len(A));j=np.tile(np.arange(len(A)),len(B));U=B[i];V=A[j]
    delta=.5*(m.predict(pair_matrix(U,V))-m.predict(pair_matrix(V,U)))
    return (delta+y[j]).reshape(len(B),len(A))

def neighbors(A,B):return np.argsort(cdist(B,A,'sqeuclidean'),axis=1,kind='stable')

def agg(P,order,k):
    if k==0:return P.mean(1)
    return np.take_along_axis(P,order[:,:min(k,P.shape[1])],axis=1).mean(1)

def linear_control(A,B,y,alpha):
    # Sum over ordered differences equals 2*n times centered absolute loss.
    # Match regularization exactly; pair/all-anchor must reproduce direct Ridge.
    n=len(y);i,j=np.where(~np.eye(n,dtype=bool));m=Ridge(alpha=2*n*alpha,fit_intercept=False).fit(A[i]-A[j],y[i]-y[j]);q=y.mean()+(B-A.mean(0))@m.coef_
    r=Ridge(alpha=alpha).fit(A,y).predict(B)
    if not np.allclose(q,r,atol=1e-7,rtol=1e-7):raise AssertionError('Linear difference control mismatch')
    return r,q

def gp(A,B,y):
    k=ConstantKernel(1.,constant_value_bounds='fixed')*Matern(length_scale=np.sqrt(A.shape[1]),length_scale_bounds='fixed',nu=1.5)+WhiteKernel(.3,noise_level_bounds='fixed')
    return GaussianProcessRegressor(kernel=k,optimizer=None,normalize_y=True,alpha=1e-6).fit(A,y).predict(B)

def folds(d,seed,n,subset=None):
    if subset is None:subset=np.arange(len(d['ids']))
    if d['ref'] is None:
        for tr,te in KFold(n,shuffle=True,random_state=seed).split(subset):yield subset[tr],subset[te]
    else:
        rows=row_idx(d,subset);g=d['ids'][d['inv'][rows]]
        for tr,te in d['ref'].cv_splits(g,seed,n,'polymer_group'):
            A=np.unique(d['inv'][rows[np.asarray(tr)]]);B=np.unique(d['inv'][rows[np.asarray(te)]]);assert not np.intersect1d(A,B).size;yield A,B

def metrics(y,p):
    return {'R2':float(1-np.mean((y-p)**2)/np.var(y)) if np.var(y)>1e-14 else None,'RMSE':float(np.sqrt(np.mean((y-p)**2))),'MAE':float(np.mean(np.abs(y-p))),'MSE':float(np.mean((y-p)**2))}

def kn(k):return 'all' if k==0 else str(k)

def run(d,a):
    ids,y=d['ids'],d['y'];views=['FTIR','RDKit','Fusion']+(['Polymer','All'] if d['S'] is not None else [])
    keys=['Historical CatBoost','Historical FTIR ensemble']+[f'{v}/{m}' for v in views for m in ['Ridge','GP','CatBoost','PairLinear','AnchorOnly','PADRE-all','PADRE-5','PADRE-15','PADRE-30','PADRE-tuned','PADRE-blend']]+['Nested/direct','Nested/PADRE']
    P={k:np.full((len(a.seeds),len(y)),np.nan) for k in keys};records=[];mf={(int(r['seed']),int(r['fold'])):r['test_items'] for r in d['manifest']['outer_folds']} if d['manifest'] else None
    for si,seed in enumerate(a.seeds):
        coverage=np.zeros(len(y),int)
        for fold,(tr,te) in enumerate(folds(d,seed,a.outer_folds)):
            print(f'[16a] seed {seed} | fold {fold+1}/{a.outer_folds} | train {len(tr)} test {len(te)}',flush=True)
            assert not np.intersect1d(tr,te).size;coverage[te]+=1
            if mf is not None and sorted(map(str,mf.get((seed,fold),[])))!=sorted(ids[te].tolist()):raise ValueError(f'14f fold mismatch {seed}/{fold}')
            fs=seed+1001*fold;inner_seed=seed*101+17*fold+71
            # Inner selection compares reconstructed absolute predictions, not pair-label metrics.
            losses={v:{k:0. for k in KSET} for v in views};direct_losses={v:{k:0. for k in ('Ridge','GP','CatBoost')} for v in views}
            for j,(it,iv) in enumerate(folds(d,inner_seed,a.inner_folds,tr)):
                b,_=features(d,it,iv,a,inner_seed+j*1093)
                for v,(A,B) in b.items():
                    m,_=fit_pair(A,y[it],a,fs+j+1);Q=candidates(m,A,B,y[it]);order=neighbors(A,B)
                    for k in KSET:losses[v][k]+=float(np.sum((y[iv]-agg(Q,order,k))**2))
                    q={'Ridge':Ridge(alpha=a.ridge_alpha).fit(A,y[it]).predict(B),'GP':gp(A,B,y[it]),'CatBoost':cat(a,fs+j+1).fit(A,y[it]).predict(B)}
                    for k,p in q.items():direct_losses[v][k]+=float(np.sum((y[iv]-p)**2))
            best={v:min(KSET,key=lambda k:losses[v][k]) for v in views};bv=min(views,key=lambda v:losses[v][best[v]]);dv,dm=min(((v,m) for v in views for m in direct_losses[v]),key=lambda x:direct_losses[x[0]][x[1]])
            b,rs=features(d,tr,te,a,fs);rt,rv,zt,zv=rs;yr=y[d['inv'][rt]]
            if d['e'] is not None:historical=d['e'].predict_cat(a,zt.astype(np.float32),zv.astype(np.float32),yr,fs)
            else:historical=CatBoostRegressor(iterations=a.iterations,depth=a.depth,learning_rate=a.learning_rate,l2_leaf_reg=a.l2,thread_count=a.threads,random_seed=fs,verbose=False,allow_writing_files=False).fit(zt,yr).predict(zv)
            hist=ordered_pool(historical,d['inv'][rv],te);P['Historical CatBoost'][si,te]=hist
            anchor_std={};n_pairs={}
            for v,(A,B) in b.items():
                ridge,lin=linear_control(A,B,y[tr],a.ridge_alpha);direct=cat(a,fs).fit(A,y[tr]).predict(B);G=gp(A,B,y[tr]);m,npair=fit_pair(A,y[tr],a,fs);Q=candidates(m,A,B,y[tr]);order=neighbors(A,B)
                out={'Ridge':ridge,'GP':G,'CatBoost':direct,'PairLinear':lin,'AnchorOnly':agg(np.broadcast_to(y[tr],Q.shape),order,best[v])}
                for k in KSET:out['PADRE-'+kn(k)]=agg(Q,order,k)
                out['PADRE-tuned']=out['PADRE-'+kn(best[v])];out['PADRE-blend']=.5*direct+.5*out['PADRE-tuned']
                for k,p in out.items():P[f'{v}/{k}'][si,te]=p
                anchor_std[v]=np.std(Q,axis=1).tolist();n_pairs[v]=npair
            P['Historical FTIR ensemble'][si,te]=.5*(hist+P['FTIR/Ridge'][si,te]);P['Nested/direct'][si,te]=P[f'{dv}/{dm}'][si,te];P['Nested/PADRE'][si,te]=P[f'{bv}/PADRE-tuned'][si,te]
            records.append({'seed':seed,'fold':fold,'train_items':ids[tr].tolist(),'test_items':ids[te].tolist(),'train_ordered_pairs':n_pairs,'selected_k':best,'selected_pair_view':bv,'selected_direct':[dv,dm],'inner_pair_SSE':losses,'inner_direct_SSE':direct_losses,'anchor_prediction_sd':anchor_std,'metrics':{k:metrics(y[te],P[k][si,te]) for k in keys}})
        if not np.all(coverage==1) or any(not np.isfinite(v[si]).all() for v in P.values()):raise AssertionError('Incomplete OOF')
        print(f'[16a] seed {seed}: historical ensemble {metrics(y,P["Historical FTIR ensemble"][si])["R2"]:.4f} | nested direct {metrics(y,P["Nested/direct"][si])["R2"]:.4f} | nested PADRE {metrics(y,P["Nested/PADRE"][si])["R2"]:.4f}',flush=True)
    return views,P,records

def summarize(y,P,a):
    rng=np.random.default_rng(1601);ix=rng.integers(len(y),size=(a.bootstrap,len(y)));var=np.var(y[ix],axis=1);ok=var>1e-12;low=y<a.low_threshold;summary={};H=P['Historical FTIR ensemble']
    for k,p in P.items():
        per=[metrics(y,z) for z in p];err=np.mean((p-y)**2,axis=0);referr=np.mean((H-y)**2,axis=0);diff=referr-err
        q=diff[ix].mean(1)[ok]/var[ok];match=k.split('/')[0]+'/CatBoost' if '/PADRE' in k else 'Nested/direct' if k=='Nested/PADRE' else None
        matched=None
        if match in P:
            dd=np.mean((P[match]-y)**2-(p-y)**2,axis=0);qq=dd[ix].mean(1)[ok]/var[ok];matched={'reference':match,'delta_R2':float(dd.mean()/np.var(y)),'CI95':np.quantile(qq,[.025,.975]).tolist()}
        summary[k]={'mean_R2':float(np.mean([v['R2'] for v in per])),'mean_RMSE':float(np.mean([v['RMSE'] for v in per])),'mean_MAE':float(np.mean([v['MAE'] for v in per])),'per_seed':per,'delta_R2_vs_historical_ensemble':float(diff.mean()/np.var(y)),'CI95_vs_historical_ensemble':np.quantile(q,[.025,.975]).tolist(),'matched_direct_comparison':matched,'positive_seeds_vs_historical':int(np.sum(np.mean((H-y)**2-(p-y)**2,axis=1)>0)),'mean_gain_low':float(diff[low].mean()) if low.any() else None,'mean_gain_other':float(diff[~low].mean()) if (~low).any() else None,'mean_prediction_ensemble':metrics(y,p.mean(0))}
    return summary

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(np.bool_,bool)):return bool(x)
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,(np.floating,float)):return round(float(x),8) if np.isfinite(x) else None
    if isinstance(x,Path):return str(x)
    return x

def plot(report,d,P,path):
    y=d['y'];views=report['views'];s=report['summary'];rec=report['outer_folds'];hist='Historical FTIR ensemble';pair='Nested/PADRE';direct='Nested/direct'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9,'axes.titleweight':'semibold','legend.frameon':False,'savefig.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(13.5,13),layout='constrained');ax=axs.ravel();x=np.arange(len(views));w=.2
    for j,m in enumerate(['Ridge','GP','CatBoost','PADRE-tuned']):ax[0].bar(x+(j-1.5)*w,[s[f'{v}/{m}']['mean_R2'] for v in views],w,label=m,color=COL[j])
    ax[0].axhline(s[hist]['mean_R2'],color='.35',ls='--',lw=1,label='14g-style ensemble');ax[0].set(xticks=x,xticklabels=views,ylabel='Mean seed OOF R²',title='a | Same-view benchmark');ax[0].legend(fontsize=7,ncol=2)
    for j,k in enumerate(KSET):ax[1].bar(x+(j-1.5)*w,[s[f'{v}/PADRE-{kn(k)}']['mean_R2'] for v in views],w,label=kn(k),color=COL[j])
    ax[1].set(xticks=x,xticklabels=views,ylabel='Mean seed OOF R²',title='b | Anchor count sensitivity');ax[1].legend(title='Anchors',fontsize=8,ncol=2)
    names=[hist,direct,pair];ax[2].bar(range(3),[s[k]['mean_R2'] for k in names],color=[COL[4],COL[0],COL[1]],width=.58);ax[2].set(xticks=range(3),xticklabels=['Historical','Direct\nselected','PADRE\nselected'],ylabel='Mean seed OOF R²',title='c | Nested model selection')
    for j,k in enumerate(names):
        yy=[m['R2'] for m in s[k]['per_seed']];ax[2].scatter(j+np.linspace(-.1,.1,len(yy)),yy,c='k',s=15,zorder=3,alpha=.7)
    for j,v in enumerate(views):
        ss=s[v+'/PADRE-tuned']['matched_direct_comparison'];lo,hi=ss['CI95'];ax[3].plot([lo,hi],[j,j],c=COL[1],lw=2);ax[3].scatter(ss['delta_R2'],j,c=COL[1],s=30,zorder=3)
    ax[3].axvline(0,c='.4',ls='--',lw=1);ax[3].set(yticks=x,yticklabels=views,xlabel='ΔR² vs matched direct CatBoost',title='d | Paired polymer bootstrap');ax[3].invert_yaxis()
    for j,k in enumerate([direct,pair]):
        q=P[k].mean(0);ax[4].scatter(y,q,s=18,alpha=.55,c=COL[j],label=k.split('/')[1])
    l=min(y.min(),P[pair].min(),P[direct].min());h=max(y.max(),P[pair].max(),P[direct].max());ax[4].plot([l,h],[l,h],c='.4',ls='--',lw=1);ax[4].set(xlabel='Measured log10 permeability',ylabel='Mean OOF prediction',title='e | Unseen-polymer predictions');ax[4].legend(fontsize=8)
    for j,v in enumerate(views):
        cc=Counter(r['selected_k'][v] for r in rec);bottom=0
        for z,k in enumerate(KSET):
            value=cc[k]/len(rec);ax[5].bar(j,value,bottom=bottom,color=COL[z],width=.6,label=kn(k) if j==0 else None);bottom+=value
    ax[5].set(xticks=x,xticklabels=views,ylabel='Fraction of outer folds',title='f | Inner-selected anchor counts');ax[5].legend(fontsize=8,ncol=2)
    er=np.mean((P[direct]-y)**2-(P[pair]-y)**2,axis=0);order=np.argsort(er);ax[6].bar(np.arange(len(y)),er[order],color=np.where(er[order]>=0,COL[1],COL[2]),width=1);ax[6].axhline(0,c='.4',lw=.8);ax[6].set(xlabel='Polymers sorted by gain',ylabel='Δ squared error',title='g | Distribution of prediction gains')
    low=y<a_threshold(report);xx=np.arange(2); vals=[]
    for k in [hist,direct,pair]:vals.append([np.mean((P[k][:,m]-y[m])**2) if m.any() else np.nan for m in [low,~low]])
    for j,v in enumerate(vals):ax[7].bar(xx+(j-1)*.24,v,.24,color=[COL[4],COL[0],COL[1]][j],label=names[j].split('/')[-1])
    ax[7].set(xticks=xx,xticklabels=['Low P','Other'],ylabel='Mean OOF MSE',title='h | Low-permeability robustness');ax[7].legend(fontsize=7)
    for j,m in enumerate(['AnchorOnly','PADRE-tuned','PADRE-blend']):ax[8].bar(x+(j-1)*.24,[s[f'{v}/{m}']['mean_R2'] for v in views],.24,label=m,color=[COL[4],COL[1],COL[3]][j])
    ax[8].set(xticks=x,xticklabels=views,ylabel='Mean seed OOF R²',title='i | Anchor and ensemble controls');ax[8].legend(fontsize=7)
    for a in ax:
        a.set_box_aspect(1);a.grid(axis='y',alpha=.13);a.set_axisbelow(True);a.tick_params(labelsize=8)
    fig.suptitle(f'4_latent_16a | Pairwise difference regression — {report["target"]}\n{len(y)} polymers · {len(d["X"])} spectra · repeated nested grouped validation'+(' · SYNTHETIC' if report['source']['synthetic'] else ''),fontsize=15,fontweight='bold')
    fig.savefig(path,dpi=600,bbox_inches='tight');plt.close(fig)

def a_threshold(r):return r['parameters']['low_threshold']

def main():
    a=parse();root=Path(__file__).resolve().parent;start=time.time()
    with threadpool_limits(limits=a.threads):
        d=load(a,root);print(f'[16a] {len(d["y"])} polymers / {len(d["X"])} spectra; Polymer={d["S"] is not None}',flush=True)
        views,P,records=run(d,a);summary=summarize(d['y'],P,a)
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'cohort':{'n_polymers':len(d['y']),'n_spectra':len(d['X']),'Item':d['ids'],'actual_log10':d['y'],'spectra_per_polymer':np.bincount(d['inv'])},'views':views,'anchor_candidates':list(KSET),'summary':summary,'outer_folds':records,'OOF_predictions':P,'elapsed_seconds':time.time()-start,'caveats':['Pairs are dependent combinations of training polymers, not independent new measurements.','Pair CatBoost uses [query,anchor,difference,absolute difference]; prediction is antisymmetrized. Only training labels are used as anchors.','Anchor counts and nested view/model choice are selected on reconstructed absolute inner validation errors. Fixed arms are exploratory; no outer winner is a validated selected estimator.','Linear difference/all-anchor control is algebraically equivalent to direct Ridge under matched regularization.','Bootstrap resamples polymers, averaging squared errors across seeds; repeated seeds are dependent. CIs are descriptive, not external validation.','Historical ensemble is recomputed in the 14g feature style; fold identity is checked against 14f, but no claim of exact historical metric replication without checking old output and software versions.','Optional Polymer embeddings must be frozen and not trained using downstream CO2 labels. Missing embeddings are retained with fold-local imputation and a missingness flag; no 15-series label-optimized coordinates.','Low-P threshold is evaluation only.']}
    out=Path(a.out_dir).resolve() if a.out_dir else root/('16a_synthetic_outputs' if a.self_test else '4_latent_16a_outputs');out.mkdir(parents=True,exist_ok=True)
    data=json.dumps(clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8');assert len(data)<10_000_000,'JSON exceeds 10 MB'
    plot(report,d,P,out/f'{NAME}.png');(out/f'{NAME}.json').write_bytes(data)
    print(f'[16a] outputs: {out} | JSON {len(data)/1e6:.3f} MB',flush=True)
    for k in ['Historical FTIR ensemble','Nested/direct','Nested/PADRE']:print(f'  {k}: mean R2={summary[k]["mean_R2"]:.6f}')
    if a.self_test:print('[16a] SELF-TEST PASSED (synthetic only)')

if __name__=='__main__':main()
