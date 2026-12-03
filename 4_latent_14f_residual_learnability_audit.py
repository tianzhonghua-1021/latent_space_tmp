#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""14f: cross-fitted polymer-level residual learning, Bath FTIR.
Run alongside 4_latent_14e_virtual_descriptor_discovery.py and 13b.
Primary protocol matches 14e's string IDs, outer splits and CatBoost baseline.
All residual targets are generated WITHIN outer train; outer test labels are
used only for scoring. Fixed correction strengths and model parameters: no
outer-test-driven model/strength selection. Multiple arms are exploratory.
Optional frozen embeddings must not have been supervised on permeability.
Outputs one PNG and one compact JSON. No source data or model files written.
"""
from __future__ import annotations
import argparse, importlib.util, json, tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor
from tqdm.auto import tqdm

NAME='4_latent_14f_residual_learnability_audit'
COL={'base':'#4779a9','good':'#308e85','bad':'#c57d57','neutral':'#9a9fa5'}

def load_module(path):
    spec=importlib.util.spec_from_file_location('latent14e_ref',path)
    if not path.is_file(): raise FileNotFoundError(path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir'); p.add_argument('--reference-script'); p.add_argument('--reference-14e'); p.add_argument('--out-dir')
    p.add_argument('--target',choices=['CO2','H2','He','N2','O2','CH4'],default='CO2')
    p.add_argument('--seeds',type=int,nargs='+',default=[40,42,123,2025,2026]); p.add_argument('--outer-folds',type=int,default=5); p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--ftir-dim',type=int,default=24); p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw')
    p.add_argument('--iterations',type=int,default=400); p.add_argument('--depth',type=int,default=6); p.add_argument('--learning-rate',type=float,default=.05); p.add_argument('--l2',type=float,default=5.); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--residual-iterations',type=int,default=200); p.add_argument('--ridge-alpha',type=float,default=10.)
    p.add_argument('--models',nargs='+',choices=['ridge','gp','catboost'],default=['ridge','gp','catboost']); p.add_argument('--strengths',type=float,nargs='+',default=[.5,1.])
    p.add_argument('--polymer-embeddings'); p.add_argument('--embedding-prefix',default='emb_'); p.add_argument('--embedding-dim',type=int,default=16)
    p.add_argument('--no-rdkit',action='store_true'); p.add_argument('--bootstrap',type=int,default=1000); p.add_argument('--low-threshold',type=float,default=-2.); p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if min(a.outer_folds,a.inner_folds)<2 or min(a.ftir_dim,a.iterations,a.residual_iterations,a.threads,a.embedding_dim)<1 or a.ridge_alpha<=0 or a.bootstrap<0 or not a.embedding_prefix or not a.strengths or any(not np.isfinite(x) or x<=0 or x>1 for x in a.strengths) or len(set(a.strengths))!=len(a.strengths) or len(set(a.seeds))!=len(a.seeds) or len(set(a.models))!=len(a.models): p.error('Invalid arguments')
    return a

def pool_matrix(X,inv,cnt):
    X=np.asarray(X,dtype=float)
    if X.ndim==1: X=X[:,None]
    out=np.zeros((len(cnt),X.shape[1])); np.add.at(out,inv,np.where(np.isfinite(X),X,0.))
    n=np.zeros_like(out); np.add.at(n,inv,np.isfinite(X).astype(float))
    return np.divide(out,n,out=np.full_like(out,np.nan),where=n>0)

def transform(A,B,max_dim=None,seed=40):
    A=np.asarray(A,dtype=float); B=np.asarray(B,dtype=float)
    keep=np.isfinite(A).any(axis=0)
    if not keep.any(): return np.zeros((len(A),1)),np.zeros((len(B),1))
    A=A[:,keep];B=B[:,keep]
    med=np.array([np.median(col[np.isfinite(col)]) for col in A.T])
    A=np.where(np.isfinite(A),A,med); B=np.where(np.isfinite(B),B,med)
    sc=StandardScaler().fit(A); A=sc.transform(A); B=sc.transform(B)
    if max_dim is not None and A.shape[1]>max_dim:
        p=PCA(n_components=min(max_dim,len(A)-1,A.shape[1]),random_state=seed).fit(A); A=p.transform(A);B=p.transform(B)
        sc=StandardScaler().fit(A); A=sc.transform(A);B=sc.transform(B)
    return A,B

def read_embeddings(ref,a,groups):
    if not a.polymer_embeddings:return None,{'status':'not_provided'}
    path=Path(a.polymer_embeddings).expanduser().resolve(); t=pd.read_csv(path)
    cols=[c for c in t if c.startswith(a.embedding_prefix) and c!='Item']
    if 'Item' not in t or not cols:raise ValueError('Embeddings CSV must contain Item and prefixed embedding columns')
    ids=[ref.group_id_string(g) for g in t.Item]; V=t[cols].to_numpy(dtype=float)
    if len(ids)!=len(set(ids)) or not np.isfinite(V).all():raise ValueError('Duplicate Item or invalid embeddings')
    d=dict(zip(ids,V)); missing=set(groups)-set(ids)
    if missing:raise ValueError(f'Embeddings missing {len(missing)} cohort polymers; require full coverage to avoid incomparable cohorts')
    return np.stack([d[g] for g in groups]),{'status':'ok','path':str(path),'source_dim':len(cols),'sha256':ref.file_hash(path)}

def fit_residual(a,kind,A,B,r,seed):
    if kind=='ridge':m=Ridge(alpha=a.ridge_alpha)
    elif kind=='gp':
        # Fixed smoothness and noise, no label-driven hyperparameter search.
        kernel=ConstantKernel(1.,constant_value_bounds='fixed')*Matern(length_scale=np.sqrt(A.shape[1]),length_scale_bounds='fixed',nu=1.5)+WhiteKernel(.3,noise_level_bounds='fixed')
        m=GaussianProcessRegressor(kernel=kernel,optimizer=None,normalize_y=True,alpha=1e-6)
    else:m=CatBoostRegressor(iterations=a.residual_iterations,depth=3,learning_rate=.03,l2_leaf_reg=10,thread_count=a.threads,random_seed=seed,verbose=False,allow_writing_files=False)
    m.fit(A,r); return np.asarray(m.predict(B),float).ravel()

def met(y,p):return {'R2':float(r2_score(y,p)), 'MSE':float(np.mean((y-p)**2)), 'MAE':float(np.mean(np.abs(y-p)))}

def rho(y,p):
    return float(spearmanr(y,p).statistic) if np.std(y)>1e-12 and np.std(p)>1e-12 else None

def bootstrap(y,b,p,n,seed=20261406):
    if not n:return None
    rng=np.random.default_rng(seed); z=[]
    for _ in range(n):
        i=rng.integers(len(y),size=len(y)); v=np.var(y[i]);
        if v>1e-12:z.append(np.mean((y[i]-b[i])**2-(y[i]-p[i])**2)/v)
    return list(np.quantile(z,[.025,.975])) if z else None

def plot(report,y,avg,path):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9,'figure.dpi':150})
    fig,axs=plt.subplots(2,2,figsize=(12,11),layout='constrained'); ax=axs.ravel(); s=report['summary']; strength=report['primary_strength'];
    keys=[k for k in s if k!='baseline' and s[k]['strength']==strength]; keys=sorted(keys,key=lambda k:s[k]['mean_delta_R2'],reverse=True)
    # Plot best *observed* arm for descriptive diagnostics only, not a selected estimator.
    best=keys[0]; b=avg['baseline']; p=avg[best];
    labels=[k.split('@')[0] for k in keys]; v=[s[k]['mean_delta_R2'] for k in keys]
    yy=np.arange(len(keys));ax[0].barh(yy,v,color=[COL['good'] if x>0 else COL['bad'] for x in v]);ax[0].set_yticks(yy,labels,fontsize=8);ax[0].invert_yaxis();ax[0].axvline(0,c=COL['neutral'],ls='--');ax[0].set_xlabel('Mean paired ΔR² across seeds');ax[0].set_title(f'A | Residual correction (λ={strength:g})',loc='left');
    ax[1].scatter(y-b,(p-b)/strength,c=COL['good'],alpha=.65,s=20); lo=min(np.min(y-b),np.min((p-b)/strength)); hi=max(np.max(y-b),np.max((p-b)/strength));ax[1].plot([lo,hi],[lo,hi],ls='--',c=COL['neutral']);ax[1].axhline(0,c=COL['neutral'],lw=.6);ax[1].set(xlabel='Actual baseline residual',ylabel='Predicted residual',title=f'B | Residual agreement: {best.split("@")[0]}');ax[1].set_box_aspect(1)
    ax[2].scatter(y,b,c=COL['base'],alpha=.55,s=20,label='FTIR baseline');ax[2].scatter(y,p,c=COL['good'],alpha=.55,s=20,label=best.split('@')[0]); lo=min(y.min(),b.min(),p.min());hi=max(y.max(),b.max(),p.max());ax[2].plot([lo,hi],[lo,hi],'--',c=COL['neutral']);ax[2].set(xlabel='Observed log₁₀ permeability',ylabel='Predicted log₁₀ permeability',title='C | OOF polymer predictions');ax[2].set_xlim(lo-.15,hi+.15);ax[2].set_ylim(lo-.15,hi+.15);ax[2].set_aspect('equal',adjustable='box');ax[2].legend(fontsize=8)
    gain=(y-b)**2-(y-p)**2;ax[3].scatter(y,gain,c=np.where(gain>0,COL['good'],COL['bad']),s=22,alpha=.7);ax[3].axhline(0,c=COL['neutral'],ls='--');ax[3].axvline(report['parameters']['low_threshold'],c=COL['neutral'],ls=':');ax[3].set(xlabel='Observed log₁₀ permeability',ylabel='Squared-error improvement',title='D | Polymer-level error correction');ax[3].set_box_aspect(1)
    for x in ax:x.grid(alpha=.12);x.set_axisbelow(True)
    fig.suptitle(f'4_latent_14f | Cross-fitted residual learning | {report["target"]} | {len(y)} polymers\nB–D: highest observed mean ΔR² arm at fixed λ (exploratory, not independent selection)',fontsize=13,fontweight='bold');fig.savefig(path,dpi=210);plt.close(fig)

def main():
    a=args();root=Path(__file__).resolve().parent;e=load_module(Path(a.reference_14e).resolve() if a.reference_14e else root/'4_latent_14e_virtual_descriptor_discovery.py');ref,refpath=e.import_reference(root,a.reference_script)
    tmp=None
    if a.self_test:
        tmp=tempfile.TemporaryDirectory();a.input_dir=str(ref.synth_source(Path(tmp.name)));a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.ftir_dim=10;a.iterations=25;a.residual_iterations=25;a.bootstrap=50
        if not a.out_dir:a.out_dir=str(root/'14f_synthetic_outputs')
    out=Path(a.out_dir).resolve() if a.out_dir else root/'4_latent_14f_outputs';out.mkdir(parents=True,exist_ok=True)
    base=ref.locate_source(root,a.input_dir);meta,link,raw=ref.cohort(base,a.target);X,grid=ref.read_spectra(base,link,meta)
    if a.preprocess=='spectrum_zscore':X=ref.row_zscore(X)
    y=np.log10(meta[ref.TARGETS[a.target]].to_numpy(float));groups=np.array([ref.group_id_string(g) for g in meta.Item]);ids,inv,cnt,yp=e.group_pool(y,groups)
    assert np.max(np.abs(y-yp[inv]))<1e-9
    rd,rdstat=e.chem_features(ref,raw,groups,not a.no_rdkit); rdmat=np.column_stack(list(rd.values())) if rd else None
    emb,embstat=read_embeddings(ref,a,groups)
    # Label-independent spectral statistics, supplementary to fold-local PCA.
    ZX=ref.row_zscore(X); stats=[]
    for low,high in e.BANDS:
        mask=(grid>=low)&(grid<high)
        if mask.any():stats.extend([ZX[:,mask].mean(1),ZX[:,mask].std(1)])
    specstats=np.column_stack(stats) if stats else np.zeros((len(X),1))
    arms=['pred','FTIR']+(['RDKit','FTIR+RDKit'] if rdmat is not None else [])+(['Polymer','multimodal'] if emb is not None else [])
    methods=[f'{arm}/{m}' for arm in arms for m in a.models]; strengths=a.strengths; primary=.5 if .5 in strengths else strengths[0]
    keys=['baseline']+[f'{m}@{l:g}' for m in methods for l in strengths];allp=defaultdict(list); records=[]; per_seed=[]
    # Fixed random polymer-level negative control for residual Ridge; no tuned noise search.
    methods+=['noise/ridge'];keys+= [f'noise/ridge@{l:g}' for l in strengths]
    noise=np.random.default_rng(20261406).normal(size=len(ids));
    print(f'[14f] {len(ids)} polymers / {len(y)} spectra; {len(methods)} residual arms; embeddings={embstat["status"]}; RDKit={rdstat["status"]}')
    for seed in tqdm(a.seeds,desc='Outer seeds'):
        pred={k:np.full(len(ids),np.nan) for k in keys};cov=np.zeros(len(ids),int);rawr={m:np.full(len(ids),np.nan) for m in methods}
        for fold,(tr,te) in enumerate(ref.cv_splits(groups,seed,a.outer_folds,'polymer_group')):
            tr=np.asarray(tr);te=np.asarray(te);assert not set(groups[tr])&set(groups[te]);inner_seed=seed*101+17*fold+71;fitseed=seed+1001*fold
            # 14e-identical outer baseline, no outer test labels in fitting.
            Ztr,Zte,rank=ref.embed_fold(X[tr],X[te],a.ftir_dim,fitseed); assert rank==a.ftir_dim
            bte=e.predict_cat(a,Ztr,Zte,y[tr],fitseed)
            inner=np.full(len(tr),np.nan);covered=np.zeros(len(tr),int)
            for j,(it,iv) in enumerate(ref.cv_splits(groups[tr],inner_seed,a.inner_folds,'polymer_group')):
                assert not set(groups[tr[it]])&set(groups[tr[iv]])
                fs=inner_seed+j*1093;A,B,k=ref.embed_fold(X[tr[it]],X[tr[iv]],a.ftir_dim,fs);assert k==a.ftir_dim
                inner[iv]=e.predict_cat(a,A,B,y[tr[it]],fs);covered[iv]+=1
            assert np.isfinite(inner).all() and np.all(covered==1)
            ti,tinv,tc,ty=e.group_pool(y[tr],groups[tr]); vi,vinv,vc,vy=e.group_pool(y[te],groups[te]);pos=np.searchsorted(ids,vi);tpos=np.searchsorted(ids,ti);cov[pos]+=1
            bt=e.pooled_predictions(inner,tinv,tc);bv=e.pooled_predictions(bte,vinv,vc);r=ty-bt;pred['baseline'][pos]=bv
            P,Q=transform(bt[:,None],bv[:,None]);F,G=transform(pool_matrix(np.column_stack([Ztr,specstats[tr]]),tinv,tc),pool_matrix(np.column_stack([Zte,specstats[te]]),vinv,vc));blocks={'pred':(P,Q),'FTIR':(np.c_[P,F],np.c_[Q,G])};
            if rdmat is not None:
                R,S=transform(pool_matrix(rdmat[tr],tinv,tc),pool_matrix(rdmat[te],vinv,vc));blocks.update({'RDKit':(np.c_[P,R],np.c_[Q,S]),'FTIR+RDKit':(np.c_[P,F,R],np.c_[Q,G,S])})
            if emb is not None:
                U,V=transform(pool_matrix(emb[tr],tinv,tc),pool_matrix(emb[te],vinv,vc),a.embedding_dim,fitseed); blocks['Polymer']=(np.c_[P,U],np.c_[Q,V]);blocks['multimodal']=(np.c_[P,F,R,U],np.c_[Q,G,S,V]) if rdmat is not None else (np.c_[P,F,U],np.c_[Q,G,V])
            N,M=transform(noise[tpos,None],noise[pos,None]);blocks['noise']=(np.c_[P,N],np.c_[Q,M]);
            rec={'seed':seed,'fold':fold,'test_items':vi.tolist(),'n_train_polymers':len(ti),'n_test_polymers':len(vi),'inner_baseline':met(ty,bt),'outer_baseline':met(vy,bv),'arms':{}}
            for method in methods:
                arm,kind=method.split('/');A,B=blocks[arm];rr=fit_residual(a,kind,A,B,r,fitseed);rawr[method][pos]=rr
                for l in strengths:
                    key=f'{method}@{l:g}';pp=bv+l*rr;pred[key][pos]=pp;rec['arms'][key]={'delta_MSE':float(np.mean((vy-bv)**2-(vy-pp)**2))}
            records.append(rec)
        assert np.all(cov==1) and all(np.isfinite(v).all() for v in pred.values())
        sc={k:met(yp,v) for k,v in pred.items()};res=yp-pred['baseline'];rs={m:{'R2':float(r2_score(res,v)),'Spearman':rho(res,v)} for m,v in rawr.items()};per_seed.append({'seed':seed,'metrics':sc,'residual_metrics_unshrunk':rs});
        for k,v in pred.items():allp[k].append(v)
        print(f'[14f] seed {seed}: baseline polymer R2 {sc["baseline"]["R2"]:.4f}')
    avg={k:np.mean(v,axis=0) for k,v in allp.items()};b=avg['baseline'];low=yp<a.low_threshold;summary={'baseline':{'mean_R2':np.mean([s['metrics']['baseline']['R2'] for s in per_seed]),'ensemble_OOF':met(yp,b)}}
    for k in keys[1:]:
        method,ls=k.split('@');l=float(ls);p=avg[k];delta=[s['metrics'][k]['R2']-s['metrics']['baseline']['R2'] for s in per_seed];rr=(p-b)/l;gain=(yp-b)**2-(yp-p)**2
        # Compare each modality against the prediction-only arm with same learner and strength.
        control='pred/'+method.split('/')[1]+'@'+ls
        summary[k]={'strength':l,'mean_R2':np.mean([s['metrics'][k]['R2'] for s in per_seed]),'mean_delta_R2':np.mean(delta),'delta_R2_by_seed':delta,'positive_seed_count':sum(d>0 for d in delta),'ensemble_OOF':met(yp,p),'ensemble_bootstrap_delta_R2_CI95':bootstrap(yp,b,p,a.bootstrap),'ensemble_residual_R2_unshrunk':r2_score(yp-b,rr),'ensemble_residual_Spearman':rho(yp-b,rr),'mean_delta_R2_vs_pred_only_same_model':np.mean([s['metrics'][k]['R2']-s['metrics'][control]['R2'] for s in per_seed]),'n_polymers_improved':int(np.sum(gain>0)),'low_P_mean_delta_MSE':float(np.mean(gain[low])) if low.any() else None,'other_mean_delta_MSE':float(np.mean(gain[~low])) if (~low).any() else None}
    report={'experiment':NAME,'target':a.target,'primary_strength':primary,'parameters':vars(a),'cohort':{'n_polymers':len(ids),'n_spectra':len(y),'n_low_P':int(low.sum())},'provenance':{'13b_SHA256':ref.file_hash(refpath),'Dataset_SHA256':ref.file_hash(base/'data/bath1709/Dataset.csv'),'graphs_SHA256':ref.file_hash(base/'data/bath1709/graphs.csv')},'RDKit':rdstat,'Polymer_embeddings':embstat,'summary':summary,'per_seed':per_seed,'outer_folds':records,'polymer_predictions':[{ 'Item':g,'actual':yp[i], 'predictions':{k:avg[k][i] for k in keys}} for i,g in enumerate(ids)],'caveats':['Fixed strengths and models; all arms exploratory, no best-arm generalization claim.','Outer baseline and inner baseline have different training sizes.','FTIR residual features use outer-train-fitted PCA for train/test coordinates.','Bootstrap on paired seed-averaged OOF predictions, no refit, not simultaneous intervals.','RDKit repeat-unit proxies; optional frozen embeddings require independent provenance.','Low-P subgroup posthoc evaluation only; no labels used for gating.','No claim of causal missing physical factors from residual correlations.']}
    data=json.dumps(e.clean_json(report),ensure_ascii=False,separators=(',',':'),allow_nan=False);assert len(data.encode())<10_000_000
    plot(report,yp,avg,out/f'{NAME}.png');(out/f'{NAME}.json').write_text(data,encoding='utf-8');print('[14f] outputs:',out)
    if a.self_test:print('[14f] SELF-TEST PASSED; synthetic data only')

if __name__=='__main__':main()
