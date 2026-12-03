#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""15b | CO2-only minimum virtual deformation of matched real latent spaces.
Oracle diagnostic, NOT unseen-polymer prediction. Run beside 13b, 13d.
Optional --embedding-npz (Item,S) or --polymer-embeddings CSV (Item,emb_*).
If neither is given, reuse the legacy 13d encoder loader used by 14a.
--without-polymer explicitly permits FTIR/RDKit only. No synthetic substitutes.
All matched spaces use centered PCA scores whitened to population covariance I.
Fixed unit-head and covariance-preserving rotation give analytical minima;
no iterative optimization, arbitrary head scaling or threshold selection.
"""
from __future__ import annotations
import argparse, importlib.util, sys, json, tempfile, hashlib, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAME='4_latent_15b_minimum_virtual_deformation'
COL={'FTIR':'#527DA6','RDKit':'#B88E52','Polymer':'#258879'}

def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2')
    p.add_argument('--input-dir');p.add_argument('--reference-script');p.add_argument('--reference-15a');p.add_argument('--out-dir')
    g=p.add_mutually_exclusive_group();g.add_argument('--embedding-npz');g.add_argument('--polymer-embeddings');g.add_argument('--without-polymer',action='store_true')
    p.add_argument('--embedding-prefix',default='emb_');p.add_argument('--checkpoint');p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--dims',type=int,nargs='+',default=[24]);p.add_argument('--thresholds',type=float,nargs='+',default=[.5,.7,.9,.95]);p.add_argument('--seed',type=int,default=40)
    p.add_argument('--permutations',type=int,default=100);p.add_argument('--threads',type=int,default=4);p.add_argument('--self-test',action='store_true')
    a=p.parse_args();a.encoder_mode='require';a.preprocess='raw';a.seeds=[40,42,123,2025,2026];a.folds=5
    if min(a.dims)<1 or len(set(a.dims))!=len(a.dims) or min(a.thresholds)<=0 or max(a.thresholds)>=1 or len(set(a.thresholds))!=len(a.thresholds) or a.permutations<1 or a.threads<1 or not a.embedding_prefix: p.error('Invalid configuration')
    return a

def imp(path,name):
    if not path.is_file():raise FileNotFoundError(path)
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):return round(float(x),8) if np.isfinite(x) else None
    if isinstance(x,(np.bool_,bool)):return bool(x)
    if isinstance(x,np.integer):return int(x)
    return x

def rho(a,b):
    if np.std(a)<1e-12 or np.std(b)<1e-12:return float('nan')
    return float(spearmanr(a,b).statistic)
def r2(y,p):return 1-np.mean((y-p)**2)/np.var(y)
def rms(z):return float(np.sqrt(np.mean(np.sum(z*z,axis=1))))
def geom(z,y):
    d=pdist(z);dy=pdist(y[:,None]);sq=np.linalg.svd(z-z.mean(0),compute_uv=False)**2;p=sq/sq.sum();q=p[p>1e-15]
    D=np.linalg.norm(z[:,None,:]-z[None,:,:],axis=2);np.fill_diagonal(D,np.inf);nn=np.argsort(D,axis=1)[:,:5]
    return {'distance_property_rho':rho(d,dy),'effective_rank':float(np.exp(-sum(q*np.log(q)))),'knn_gap_ratio':float(np.abs(y[:,None]-y[nn]).mean()/dy.mean())}

def load(a,root,ref):
    tmp=None
    if a.self_test:
        tmp=tempfile.TemporaryDirectory();a.input_dir=str(ref.synth_source(Path(tmp.name)));a.dims=[5];a.permutations=12
    base=ref.locate_source(root,a.input_dir);meta,link,tab=ref.cohort(base,'CO2');X,grid=ref.read_spectra(base,link,meta)
    rawids=meta.Item.to_numpy();groups=np.unique(rawids);ids=np.array([ref.group_id_string(g) for g in groups]);y=np.array([np.log10(meta.loc[rawids==g,'CO2'].iloc[0]) for g in groups]);F=np.stack([X[rawids==g].mean(0) for g in groups])
    if len(set(ids))!=len(ids):raise ValueError('Duplicate normalized Item IDs')
    fp,info=ref.gen_rdkit_fps(tab,groups,enabled=True)
    if not fp:raise RuntimeError(f'RDKit unavailable or no valid SMILES: {info}')
    from rdkit import DataStructs
    valid=np.array([g in fp for g in groups]);C=np.full((len(groups),2048),np.nan)
    for i,g in enumerate(groups):
        if valid[i]:
            row=np.zeros(2048,dtype=np.int8);DataStructs.ConvertToNumpyArray(fp[g],row);C[i]=row
    raw={'FTIR':F,'RDKit':C};si={'status':'explicitly omitted'}
    if a.self_test:
        rng=np.random.default_rng(a.seed);raw['Polymer']=F@rng.normal(size=(F.shape[1],32))+rng.normal(size=(len(F),32));si={'status':'synthetic only'}
    elif a.embedding_npz or a.polymer_embeddings:
        p=Path(a.embedding_npz or a.polymer_embeddings).expanduser().resolve()
        if a.embedding_npz:
            with np.load(p,allow_pickle=False) as f: keys=f['Item'].ravel();S=f['S']
        else:
            t=pd.read_csv(p);cols=[c for c in t if c.startswith(a.embedding_prefix) and c!='Item'];
            if not cols:raise ValueError('No prefixed embedding columns')
            keys=t.Item.to_numpy();S=t[cols].to_numpy(float)
        keys=[ref.group_id_string(g.decode() if isinstance(g,bytes) else g) for g in keys];S=np.asarray(S,float)
        if len(keys)!=len(set(keys)) or S.ndim!=2 or len(keys)!=len(S):raise ValueError('Bad embedding shape or duplicate Items')
        idx={k:i for i,k in enumerate(keys)};raw['Polymer']=np.stack([S[idx[g]] if g in idx else np.full(S.shape[1],np.nan) for g in ids]);si={'status':'provided','file':str(p),'sha256':hashfile(p)}
    elif not a.without_polymer:
        prior=imp(root/'4_latent_13d_identity_property_spectral_information_audit.py','stage15b_13d_encoder')
        S,si=prior.load_emb(root,meta,groups,a)
        if S is None:raise RuntimeError('No frozen embeddings; supply --embedding-npz or --polymer-embeddings, or explicitly --without-polymer')
        S=np.asarray(S,float)
        if S.ndim!=2 or len(S)!=len(ids):raise ValueError('Legacy encoder returned misaligned shape')
        raw['Polymer']=S
    valid=np.logical_and.reduce([np.isfinite(z).all(1) for z in raw.values()]);excluded=ids[~valid].tolist()
    if valid.sum()<15:raise ValueError('Too few matched polymers')
    order=np.argsort(ids[valid]);matched=ids[valid][order];Y=y[valid][order];raw={k:v[valid][order] for k,v in raw.items()}
    p=Path(a.reference_15a) if a.reference_15a else root/'4_latent_15a_outputs'/('4_latent_15a_property_optimal_virtual_latent_space.json')
    checked=False
    if p.is_file() and not a.self_test:
        j=json.loads(p.read_text(encoding='utf-8'));co=j['cohort'];lookup=dict(zip(co['Item'],co['actual_log10']));allids=set(ids)
        if set(lookup)!=allids or any(abs(lookup[i]-v)>1e-6 for i,v in zip(ids,y)):raise ValueError('15a source cohort/labels mismatch')
        checked=True
    elif a.reference_15a and not a.self_test:raise FileNotFoundError(p)
    source={'Bath_root':str(base),'Dataset_sha256':hashfile(base/'data/bath1709/Dataset.csv'),'graphs_sha256':hashfile(base/'data/bath1709/graphs.csv'),'15a_checked':checked,'RDKit':info,'Polymer':si,'n_source_polymers':len(ids),'n_spectra':len(meta),'excluded_Items':excluded,'source_dimensions':{k:v.shape[1] for k,v in raw.items()}}
    return raw,matched,Y,source,tmp

def basis(X,d):
    # PCA of centered raw inputs; all retained PCs are whitened on this oracle cohort.
    p=PCA(n_components=d,svd_solver='full').fit(X);sd=p.singular_values_/np.sqrt(len(X))
    if sd[-1]<=max(sd[0]*1e-8,1e-12):raise ValueError('Requested dimension exceeds effective input rank; use smaller --dims (never pad noise)')
    Z=p.transform(X)/sd;Z-=Z.mean(0)
    assert np.allclose(Z.T@Z/len(Z),np.eye(d),atol=1e-6)
    return Z,p,sd

def minimum(Z,y,t,details=True):
    # y is standardized; Z has zero mean and population covariance I.
    n,d=Z.shape;v=Z.T@y/n;c=float(np.linalg.norm(v));c=min(c,1.);w=v/np.linalg.norm(v) if c>1e-12 else np.eye(d)[0];u=Z@w
    # fixed unit-norm head and fixed zero intercept, exact Euclidean projection of residual onto target ball
    err=y-u;fac=max(0.,1-np.sqrt(1-t)/max(rms(err[:,None]),1e-15));delta1=fac*err[:,None]*w[None,:];z1=Z+delta1
    # covariance-preserving closest subspace rotation, refit linear readout; exact unit variance and zero mean.
    angle=max(0.,np.arcsin(np.sqrt(t))-np.arcsin(c));s=np.sqrt(max(0.,1-c*c))
    if angle>0:
        orth=(y-c*u)/s;unew=np.cos(angle)*u+np.sin(angle)*orth;delta2=(unew-u)[:,None]*w[None,:]
    else:delta2=np.zeros_like(Z)
    z2=Z+delta2;v2=z2.T@y/n;pred2=z2@v2
    assert np.allclose(z2.T@z2/n,np.eye(d),atol=1e-6)
    assert r2(y,z1@w)>=t-1e-7 and r2(y,pred2)>=t-1e-7
    out={'baseline_OLS_R2':c*c,'baseline_unit_R2':r2(y,u),'fixed_unit':{'R2':r2(y,z1@w),'rms_shift':rms(delta1)},'covariance_preserving':{'R2':r2(y,pred2),'rms_shift':rms(delta2),'angle_deg':np.degrees(angle)}}
    if details:
        for key,delta,z,pred in [('fixed_unit',delta1,z1,z1@w),('covariance_preserving',delta2,z2,pred2)]:
            out[key].update({'relative_shift':rms(delta)/np.sqrt(d),'shift_by_Item':np.linalg.norm(delta,axis=1),'signed_shift':delta@w,'geometry_RSA_vs_original':rho(pdist(Z),pdist(z)),'geometry':geom(z,y),'pred_standardized':pred,'delta_rank':int(np.linalg.matrix_rank(delta,tol=1e-7))})
        out.update({'head_unit':w,'baseline_pred':Z@v,'residual':y-Z@v})
    return out

def cv(X,y,d,ids,ref,seed):
    # One row per polymer; reproduce historical string-ID seeded splitter, fit PCA/scaling only on train.
    o=np.full(len(y),np.nan)
    for tr,te in ref.cv_splits(ids,seed,5,'polymer_group'):
        z,p,sd=basis(X[tr],d);b=p.transform(X[te])/sd
        o[te]=Ridge(alpha=10.).fit(z,y[tr]).predict(b)
    if not np.isfinite(o).all():raise ValueError('Invalid OOF predictions')
    return r2(y,o)

def analyze(raw,ids,Y,a,ref):
    y=(Y-Y.mean())/Y.std();rng=np.random.default_rng(a.seed);perms=[rng.permutation(y) for _ in range(a.permutations)];out={}
    for d in a.dims:
        print(f'[15b] {d}D matched-cohort oracle; permutation controls={len(perms)}',flush=True);res={};last=max(a.thresholds)
        for name,X in raw.items():
            Z,p,sd=basis(X,d);steps={str(t):minimum(Z,y,t) for t in sorted(a.thresholds)}
            null={str(t):{'fixed_unit':[],'covariance_preserving':[]} for t in a.thresholds};nullr=[]
            for yp in perms:
                for t in a.thresholds:
                    m=minimum(Z,yp,t,False)
                    for k in null[str(t)]:null[str(t)][k].append(m[k]['rms_shift'])
                nullr.append(m['baseline_OLS_R2'])
            for t in a.thresholds:
                for k,vals in null[str(t)].items():
                    obs=steps[str(t)][k]['rms_shift'];steps[str(t)][k]['permutation_null']={'mean':np.mean(vals),'q025_q975':np.quantile(vals,[.025,.975]),'p_lower':(1+sum(v<=obs+1e-12 for v in vals))/(1+len(vals))}
            # Optional baseline only; never evaluate the oracle-deformed space with CV.
            try:cvvals=[cv(X,Y,d,ids,ref,s) for s in [40,42,123,2025,2026]];cvstatus='ok'
            except ValueError as ex:cvvals=[];cvstatus=str(ex)
            final=steps[str(last)];w=final['head_unit'];delta=final['covariance_preserving']['signed_shift'][:,None]*w[None,:]
            res[name]={'Z_original':Z,'Z_final_covariance_preserving':Z+delta,'delta_final_covariance_preserving':delta,'PCA_raw_scale':sd,'original_geometry':geom(Z,y),'thresholds':steps,'baseline_permuted_OLS_R2':nullr,'baseline_fold_local_Ridge_R2_by_seed':cvvals,'baseline_cv_status':cvstatus}
            print(f'  {name}: oracle OLS R2={final["baseline_OLS_R2"]:.4f}, rotation shift={final["covariance_preserving"]["rms_shift"]:.4f}, CV Ridge={np.mean(cvvals) if cvvals else float("nan"):.4f}',flush=True)
        pairs={}
        for k,l in itertools.combinations(res,2):
            A=res[k];B=res[l];aa=A['thresholds'][str(last)]['covariance_preserving'];bb=B['thresholds'][str(last)]['covariance_preserving'];pairs[k+' vs '+l]={'original_RSA':rho(pdist(A['Z_original']),pdist(B['Z_original'])),'final_RSA':rho(pdist(A['Z_final_covariance_preserving']),pdist(B['Z_final_covariance_preserving'])),'signed_shift_rho':rho(aa['signed_shift'],bb['signed_shift']),'magnitude_shift_rho':rho(aa['shift_by_Item'],bb['shift_by_Item'])}
        out[str(d)]={'modalities':res,'cross_modal':pairs}
    return out

def plot(a,result,ids,Y,path):
    d=a.dims[0];res=result[str(d)]['modalities'];names=list(res);ts=sorted(a.thresholds);t=str(max(ts));x=np.arange(len(names));fig,axs=plt.subplots(2,3,figsize=(12,8),layout='constrained');ax=axs.ravel()
    plt.rcParams.update({'font.size':9})
    for n,r in res.items():
        color=COL[n];s=r['thresholds'];ax[0].plot(ts,[s[str(q)]['covariance_preserving']['rms_shift'] for q in ts],'-o',color=color,label=n);ax[0].plot(ts,[s[str(q)]['fixed_unit']['rms_shift'] for q in ts],'--',color=color,alpha=.8)
        ax[3].plot(ts,[s[str(q)]['covariance_preserving']['geometry_RSA_vs_original'] for q in ts],'-o',color=color,label=n)
        ax[4].scatter(Y,s[t]['covariance_preserving']['shift_by_Item'],s=10,alpha=.7,color=color,label=n)
    ax[0].set(title='A | Minimum deformation',xlabel='Target oracle R²',ylabel='RMS vector shift');ax[0].legend(fontsize=8,title='Solid: covariance-preserving\nDashed: fixed unit head')
    ax[1].bar(x-.17,[res[n]['thresholds'][t]['baseline_OLS_R2'] for n in names],.34,color='#527DA6',label='Oracle OLS');ax[1].bar(x+.17,[np.mean(res[n]['baseline_fold_local_Ridge_R2_by_seed']) if res[n]['baseline_fold_local_Ridge_R2_by_seed'] else np.nan for n in names],.34,color='#9DA5AC',label='OOF Ridge (original only)');ax[1].set(xticks=x,xticklabels=names,title='B | Original space readout',ylabel='R²');ax[1].legend(fontsize=8)
    for i,n in enumerate(names):
        s=res[n]['thresholds'][t]['covariance_preserving'];q=s['permutation_null'];ax[2].bar(i-.17,s['rms_shift'],.34,color=COL[n]);ax[2].bar(i+.17,q['mean'],.34,color='#A8A8A8');ax[2].plot([i+.17,i+.17],q['q025_q975'],color='#555555',lw=1)
    ax[2].set(xticks=x,xticklabels=names,title=f'C | Real vs shuffled labels (R²={t})',ylabel='RMS vector shift');ax[2].legend(handles=[plt.Rectangle((0,0),1,1,color='#258879',label='Real'),plt.Rectangle((0,0),1,1,color='#A8A8A8',label='Shuffled')],fontsize=8)
    ax[3].set(title='D | Geometry retained',xlabel='Target oracle R²',ylabel='Original–deformed distance RSA',ylim=(-.03,1.03));ax[4].set(title='E | Polymer-level deformation',xlabel='Observed log10 CO₂ permeability',ylabel='Covariance-preserving shift');ax[4].legend(fontsize=8)
    for n,r in res.items():
        s=r['thresholds'][t];ax[5].scatter(s['residual'],s['covariance_preserving']['signed_shift'],s=10,alpha=.65,color=COL[n],label=n)
    ax[5].set(title='F | Is deformation just residual coding?',xlabel='Original OLS residual (standardized)',ylabel='Signed shift along head');ax[5].axhline(0,color='grey',lw=.7);ax[5].axvline(0,color='grey',lw=.7)
    for a1 in ax:a1.set_box_aspect(1);a1.grid(alpha=.14);a1.set_axisbelow(True)
    fig.suptitle(f'4_latent_15b | CO₂ minimum virtual deformation | {len(ids)} matched polymers | {d}D\nORACLE coordinates: target-informed, not unseen-polymer prediction',fontsize=13,fontweight='bold');fig.savefig(path,dpi=600);plt.close(fig)

def main():
    a=args();root=Path(__file__).resolve().parent;refpath=Path(a.reference_script) if a.reference_script else root/'4_latent_13b_identity_property_gap_audit.py';ref=imp(refpath,'stage15b_13b')
    with threadpool_limits(limits=a.threads):
        raw,ids,Y,source,tmp=load(a,root,ref);result=analyze(raw,ids,Y,a,ref)
        report={'experiment':NAME,'oracle_only':True,'parameters':vars(a),'cohort':{'Item':ids,'actual_log10':Y,'n_matched':len(ids)},'provenance':source,'analysis':result,'limitations':['All deformation coordinates use true labels. No generalization claim.','Covariance-preserving minimum changes only one supervised direction; a rank-one outcome is mathematical, not a physical discovery.','Fixed-unit head has fixed intercept and norm, and its starting R2 differs from OLS.','All matched spaces use cohort-wide PCA whitening for oracle diagnostics; OOF baseline separately uses training-only PCA and Ridge.','Permutation tails are descriptive; shared cohort, no independent validation.','Missing/invalid modalities are excluded on the common intersection.','Legacy frozen encoder may use Bath-SMILES lexical proxy rather than verified WPSMILES.']}
        blob=json.dumps(clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False)
        if len(blob.encode('utf8'))>=10_000_000:raise ValueError('JSON exceeds 10 MB; reduce dimensions or dimension sweep')
        out=Path(a.out_dir) if a.out_dir else root/('15b_synthetic_outputs' if a.self_test else '4_latent_15b_outputs');out.mkdir(parents=True,exist_ok=True);plot(a,result,ids,Y,out/(NAME+'.png'));(out/(NAME+'.json')).write_text(blob,encoding='utf-8');print(f'[15b] saved {out}; JSON={len(blob.encode("utf8"))/1e6:.3f} MB',flush=True)
        if tmp:tmp.cleanup()
if __name__=='__main__':main()
