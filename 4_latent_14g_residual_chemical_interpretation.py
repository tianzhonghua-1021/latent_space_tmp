#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""14g: chemical interpretation of cross-fitted CO2 residuals.
Run alongside 13b, 14e and 14f. Primary arms reproduce 14f at lambda=0.5.
All fitting, PCA, scalers and residual targets are confined to outer training.
Ablation scores on held-out polymers are exploratory, not model selection.
Outputs exactly one PNG and one compact JSON. No external descriptors required.
"""
from __future__ import annotations
import argparse, json, tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from tqdm.auto import tqdm
import importlib.util

NAME='4_latent_14g_residual_chemical_interpretation'
COL={'base':'#4779a9','good':'#308e85','bad':'#c57d57','neutral':'#9a9fa5','purple':'#8b79a9'}

def load(path):
    if not path.is_file():raise FileNotFoundError(path)
    s=importlib.util.spec_from_file_location('latent14f_ref',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir');p.add_argument('--reference-script');p.add_argument('--reference-14e');p.add_argument('--reference-14f');p.add_argument('--out-dir');p.add_argument('--manifest',help='Optional 14f JSON: assert exact outer test Item lists and baseline predictions')
    p.add_argument('--target',choices=['CO2','H2','He','N2','O2','CH4'],default='CO2');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--iterations',type=int,default=400);p.add_argument('--depth',type=int,default=6);p.add_argument('--learning-rate',type=float,default=.05);p.add_argument('--l2',type=float,default=5.);p.add_argument('--threads',type=int,default=4);p.add_argument('--ridge-alpha',type=float,default=10.);p.add_argument('--residual-iterations',type=int,default=200);p.add_argument('--bootstrap',type=int,default=1000);p.add_argument('--low-threshold',type=float,default=-2.);p.add_argument('--self-test',action='store_true')
    a=p.parse_args();assert min(a.outer_folds,a.inner_folds)>=2 and min(a.ftir_dim,a.iterations,a.threads)>=1 and a.ridge_alpha>0 and a.bootstrap>=0 and len(a.seeds)==len(set(a.seeds));return a

def standard(A,B):
    # Same transform as 14f, but return metadata for coefficient inversion.
    keep=np.isfinite(A).any(axis=0); A=A[:,keep];B=B[:,keep]
    med=np.array([np.median(c[np.isfinite(c)]) for c in A.T]);A=np.where(np.isfinite(A),A,med);B=np.where(np.isfinite(B),B,med)
    sc=StandardScaler().fit(A);return sc.transform(A),sc.transform(B),sc,keep

def embed(A,B,dim,seed):
    p=PCA(n_components=min(dim,len(A)-1,A.shape[1]),svd_solver='randomized',random_state=seed); U=p.fit_transform(A);V=p.transform(B);s=StandardScaler().fit(U);return s.transform(U).astype(np.float32),s.transform(V).astype(np.float32),p,s

def stats_of(X,grid,bands):
    cols=[];names=[]
    for lo,hi in bands:
        mask=(grid>=lo)&(grid<hi)
        if mask.any():
            v=X[:,mask];cols.extend([v.mean(1),v.std(1)]);names.extend([f'{lo}-{hi} mean',f'{lo}-{hi} std'])
    return np.column_stack(cols),names

def aggregate_effect(y,base,full,abl):
    # Positive: dropping the feature worsens corrected property predictions.
    return (y-abl)**2-(y-full)**2

def main():
    a=args();root=Path(__file__).resolve().parent;f=load(Path(a.reference_14f).resolve() if a.reference_14f else root/'4_latent_14f_residual_learnability_audit.py');e=f.load_module(Path(a.reference_14e).resolve() if a.reference_14e else root/'4_latent_14e_virtual_descriptor_discovery.py');ref,refpath=e.import_reference(root,a.reference_script)
    tmp=None
    if a.self_test:
        tmp=tempfile.TemporaryDirectory();a.input_dir=str(ref.synth_source(Path(tmp.name)));a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.ftir_dim=10;a.iterations=25;a.residual_iterations=25;a.bootstrap=50;a.manifest=None
        if not a.out_dir:a.out_dir=str(root/'14g_synthetic_outputs')
    out=Path(a.out_dir).resolve() if a.out_dir else root/'4_latent_14g_outputs';out.mkdir(parents=True,exist_ok=True)
    base=ref.locate_source(root,a.input_dir);meta,link,raw=ref.cohort(base,a.target);X,grid=ref.read_spectra(base,link,meta)
    if a.preprocess=='spectrum_zscore':X=ref.row_zscore(X)
    y=np.log10(meta[ref.TARGETS[a.target]].to_numpy(float));groups=np.array([ref.group_id_string(g) for g in meta.Item]);ids,inv,cnt,yp=e.group_pool(y,groups);assert np.max(np.abs(y-yp[inv]))<1e-9
    rd,rdstat=e.chem_features(ref,raw,groups,True)
    if not rd:raise RuntimeError('14g requires RDKit and valid SMILES; '+str(rdstat))
    rdnames=list(rd);rdmat=np.column_stack(list(rd.values()));specstats,snames=stats_of(ref.row_zscore(X),grid,e.BANDS)
    manifest_path=Path(a.manifest).resolve() if a.manifest else root/'4_latent_14f_outputs'/'4_latent_14f_residual_learnability_audit.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() and not a.self_test else None
    if a.manifest and manifest is None:raise FileNotFoundError(a.manifest)
    if manifest:
        if manifest['target']!=a.target:raise ValueError('14f manifest target mismatch')
        mf={(v['seed'],v['fold']):v['test_items'] for v in manifest['outer_folds']}
    else:mf={}
    lam=.5;keys=['baseline','FTIR residual Ridge','RDKit residual GP','FTIR direct Ridge','RDKit direct GP','FTIR+RDKit direct Ridge','FTIR+RDKit direct GP','FTIR direct GP','RDKit direct Ridge','FTIR Ridge ensemble','RDKit GP ensemble','FTIR+RDKit GP ensemble','pred-only residual Ridge','pred-only residual GP'];allp=defaultdict(list);folds=[];pca_coeff=[];pca_std_effect=[];stat_coeff=[];rd_gain=[];band_gain=[];per_seed=[];rd_fold=[];band_fold=[]
    # Feature ablation removes one block by setting its standardized train and test
    # columns to zero. Retain dimensionality and GP lengthscale, refit on train.
    for seed in tqdm(a.seeds,desc='Outer seeds'):
        pred={k:np.full(len(ids),np.nan) for k in keys};cov=np.zeros(len(ids),int);rg=np.full((len(ids),len(rdnames)),np.nan);bg=np.full((len(ids),len(snames)//2),np.nan)
        for fold,(tr,te) in enumerate(ref.cv_splits(groups,seed,a.outer_folds,'polymer_group')):
            tr=np.asarray(tr);te=np.asarray(te);assert not set(groups[tr])&set(groups[te]);inner_seed=seed*101+17*fold+71;fitseed=seed+1001*fold
            Ztr,Zte,pca,pcs=embed(X[tr],X[te],a.ftir_dim,fitseed);assert Ztr.shape[1]==a.ftir_dim
            bte=e.predict_cat(a,Ztr,Zte,y[tr],fitseed);inner=np.full(len(tr),np.nan);covered=np.zeros(len(tr),int)
            for j,(it,iv) in enumerate(ref.cv_splits(groups[tr],inner_seed,a.inner_folds,'polymer_group')):
                assert not set(groups[tr[it]])&set(groups[tr[iv]]);fs=inner_seed+j*1093;A,B,k=ref.embed_fold(X[tr[it]],X[tr[iv]],a.ftir_dim,fs);assert k==a.ftir_dim;inner[iv]=e.predict_cat(a,A,B,y[tr[it]],fs);covered[iv]+=1
            assert np.isfinite(inner).all() and np.all(covered==1)
            ti,tinv,tc,ty=e.group_pool(y[tr],groups[tr]);vi,vinv,vc,vy=e.group_pool(y[te],groups[te]);pos=np.searchsorted(ids,vi);cov[pos]+=1
            if mf and (seed,fold) not in mf:raise ValueError('14f manifest missing seed/fold')
            if mf and sorted(mf[seed,fold])!=sorted(vi.tolist()):raise ValueError(f'14f fold mismatch: seed {seed} fold {fold}; use same sklearn version and settings')
            bt=e.pooled_predictions(inner,tinv,tc);bv=e.pooled_predictions(bte,vinv,vc);r=ty-bt;pred['baseline'][pos]=bv
            P,Q=f.transform(bt[:,None],bv[:,None]);F,G,fs,keep=standard(f.pool_matrix(np.c_[Ztr,specstats[tr]],tinv,tc),f.pool_matrix(np.c_[Zte,specstats[te]],vinv,vc));assert keep.all()
            R,S,rs,rkeep=standard(f.pool_matrix(rdmat[tr],tinv,tc),f.pool_matrix(rdmat[te],vinv,vc))
            AF,BF=np.c_[P,F],np.c_[Q,G];AR,BR=np.c_[P,R],np.c_[Q,S]
            ridge=Ridge(alpha=a.ridge_alpha).fit(AF,r);rr=ridge.predict(BF);gp=f.fit_residual(a,'gp',AR,BR,r,fitseed)
            pred['FTIR residual Ridge'][pos]=bv+lam*rr;pred['RDKit residual GP'][pos]=bv+lam*gp
            for kind in ['ridge','gp']:
                tag='Ridge' if kind=='ridge' else 'GP'
                pred[f'FTIR direct {tag}'][pos]=f.fit_residual(a,kind,F,G,ty,fitseed);pred[f'RDKit direct {tag}'][pos]=f.fit_residual(a,kind,R,S,ty,fitseed);pred[f'FTIR+RDKit direct {tag}'][pos]=f.fit_residual(a,kind,np.c_[F,R],np.c_[G,S],ty,fitseed);pred[f'pred-only residual {tag}'][pos]=bv+lam*f.fit_residual(a,kind,P,Q,r,fitseed)
            for en,d in [('FTIR Ridge ensemble','FTIR direct Ridge'),('RDKit GP ensemble','RDKit direct GP'),('FTIR+RDKit GP ensemble','FTIR+RDKit direct GP')]:pred[en][pos]=(1-lam)*bv+lam*pred[d][pos]
            # Chain rule: Ridge standardized pooled PCA -> pooled scaled PCs -> input wavenumber.
            # Holds baseline prediction and spectral-stat channels fixed; not total pipeline derivative.
            k=a.ftir_dim;beta=ridge.coef_[1:1+k]/fs.scale_[:k]/pcs.scale_;w=lam*(beta@pca.components_);pca_coeff.append(w);pca_std_effect.append(w*np.std(f.pool_matrix(X[tr],tinv,tc),axis=0));stat_coeff.append(lam*ridge.coef_[1+k:]);
            for col,j in enumerate(np.flatnonzero(rkeep)):
                A=AR.copy();B=BR.copy();A[:,col+1]=0;B[:,col+1]=0;abl=bv+lam*f.fit_residual(a,'gp',A,B,r,fitseed);rg[pos,j]=aggregate_effect(vy,bv,bv+lam*gp,abl)
            for j in range(len(snames)//2):
                A=AF.copy();B=BF.copy();sl=slice(1+k+2*j,1+k+2*j+2);A[:,sl]=0;B[:,sl]=0;abl=bv+lam*f.fit_residual(a,'ridge',A,B,r,fitseed);bg[pos,j]=aggregate_effect(vy,bv,bv+lam*rr,abl)
            rd_fold.append(np.nanmean(rg[pos],axis=0));band_fold.append(np.nanmean(bg[pos],axis=0));folds.append({'seed':seed,'fold':fold,'test_items':vi.tolist(),'metrics':{k:f.met(vy,v[pos]) for k,v in pred.items()},'rdkit_ablation_delta_MSE':dict(zip(rdnames,rd_fold[-1])),'spectral_stat_ablation_delta_MSE':dict(zip(snames[::2],band_fold[-1]))})
        assert np.all(cov==1) and all(np.isfinite(v).all() for v in pred.values());rd_gain.append(rg);band_gain.append(bg)
        per_seed.append({'seed':seed,'metrics':{k:f.met(yp,v) for k,v in pred.items()}})
        for k,v in pred.items():allp[k].append(v)
        print(f'[14g] seed {seed}: baseline={per_seed[-1]["metrics"]["baseline"]["R2"]:.6f}, FTIR residual={per_seed[-1]["metrics"]["FTIR residual Ridge"]["R2"]:.6f}, RDKit residual={per_seed[-1]["metrics"]["RDKit residual GP"]["R2"]:.6f}')
    avg={k:np.mean(v,axis=0) for k,v in allp.items()};b=avg['baseline'];low=yp<a.low_threshold
    if manifest:
        for s in per_seed:
            old=next(x for x in manifest['per_seed'] if x['seed']==s['seed'])['metrics'];pairs={'baseline':'baseline','FTIR residual Ridge':'FTIR/ridge@0.5','RDKit residual GP':'RDKit/gp@0.5'}
            for k,v in pairs.items():
                if abs(s['metrics'][k]['R2']-old[v]['R2'])>2e-5:raise RuntimeError(f'14f replication mismatch {k}, seed {s["seed"]}; compare versions/settings')
    summary={}
    for k,p in avg.items():
        delta=[s['metrics'][k]['R2']-s['metrics']['baseline']['R2'] for s in per_seed];gain=(yp-b)**2-(yp-p)**2;summary[k]={'mean_R2':np.mean([s['metrics'][k]['R2'] for s in per_seed]),'mean_delta_R2':np.mean(delta),'delta_by_seed':delta,'ensemble':f.met(yp,p),'bootstrap_delta_R2_CI95':f.bootstrap(yp,b,p,a.bootstrap),'low_P_mean_gain':np.mean(gain[low]) if low.any() else None,'other_mean_gain':np.mean(gain[~low]) if (~low).any() else None,'other_ensemble_R2':f.met(yp[~low],p[~low])['R2'] if (~low).sum()>1 else None}
    def effects(names,mat,foldmat):
        m=np.asarray(mat); fm=np.asarray(foldmat);return {n:{'mean_delta_MSE':np.nanmean(m[:,:,j]),'positive_fold_fraction':np.mean(fm[np.isfinite(fm[:,j]),j]>0) if np.isfinite(fm[:,j]).any() else None,'mean_by_seed':[np.nanmean(z[:,j]) for z in m],'per_polymer_mean':np.nanmean(m[:,:,j],axis=0).tolist()} for j,n in enumerate(names)}
    pe=np.asarray(pca_std_effect);pw=np.asarray(pca_coeff);st=np.asarray(stat_coeff);rdres=effects(rdnames,rd_gain,rd_fold);bands=effects([s.replace(' mean','') for s in snames[::2]],band_gain,band_fold)
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'cohort':{'n_polymers':len(ids),'n_spectra':len(y)},'provenance':{'13b_SHA256':ref.file_hash(refpath),'Dataset_SHA256':ref.file_hash(base/'data/bath1709/Dataset.csv'),'graphs_SHA256':ref.file_hash(base/'data/bath1709/graphs.csv'),'14f_manifest_checked':bool(manifest),'14f_manifest_path':str(manifest_path) if manifest else None},'RDKit_status':rdstat,'summary':summary,'per_seed':per_seed,'folds':folds,'FTIR_PCA_backprojection':{'grid':grid.tolist(),'mean_signed_raw_coefficient':pw.mean(0),'mean_abs_raw_coefficient':np.abs(pw).mean(0),'mean_signed_1SD_effect':pe.mean(0),'mean_abs_1SD_effect':np.abs(pe).mean(0),'sign_agreement':np.maximum((pe>0).mean(0),(pe<0).mean(0)),'fold_1SD_effects':pe.tolist()},'FTIR_stat_coefficients':{n:{'mean_signed':st[:,j].mean(),'mean_abs':np.abs(st[:,j]).mean(),'positive_fraction':(st[:,j]>0).mean()} for j,n in enumerate(snames)},'FTIR_stat_ablation':bands,'RDKit_GP_ablation':rdres,'polymer_predictions':[{'Item':g,'actual':yp[i],'predictions':{k:v[i] for k,v in avg.items()},'RDKit':{n:f.pool_matrix(rdmat,inv,cnt)[i,j] for j,n in enumerate(rdnames)}} for i,g in enumerate(ids)],'caveats':['Primary correction strength fixed at 0.5, no best-arm selection. Direct and ensemble controls use identical held-out folds and polymer pooling.','PCA backprojection is a partial linear coefficient holding baseline prediction and spectral statistic channels fixed, not a full input gradient. 1SD effects use training polymer spectral SD; correlated wavenumbers prevent causal interpretation.','Window statistics use spectrum z-score; signed standardized coefficients and ablations are separate from PCA backprojection.','Ablations are refit with zeroed columns, same GP dimension and kernel; correlated descriptors can substitute, negative gain is possible. RDKit descriptors are repeat-unit proxies.','Repeated folds and bootstrap are exploratory; no independent cohort or multiple comparison correction. Low-P subset is posthoc evaluation, not a gating feature.','No pretrained embeddings used in this focused 14g audit.']}
    data=json.dumps(e.clean_json(report),ensure_ascii=False,separators=(',',':'),allow_nan=False);assert len(data.encode())<10_000_000
    plot(report,yp,avg,grid,pe,st,snames,rdres,bands,ids,out/f'{NAME}.png');(out/f'{NAME}.json').write_text(data,encoding='utf-8');print('[14g] outputs:',out)
    if a.self_test:print('[14g] SELF-TEST PASSED (synthetic only)')

def plot(report,y,avg,grid,pe,st,snames,rdres,bands,ids,path):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9,'figure.dpi':150});fig,axs=plt.subplots(3,2,figsize=(12,16),layout='constrained');ax=axs.ravel();b=avg['baseline'];s=report['summary']
    keys=sorted(s,key=lambda k:s[k]['mean_R2']);v=[s[k]['mean_R2'] for k in keys];ax[0].barh(range(len(keys)),v,color=[COL['base'] if k=='baseline' else COL['good'] if 'residual' in k else COL['neutral'] for k in keys]);ax[0].set_yticks(range(len(keys)),keys,fontsize=8);ax[0].axvline(s['baseline']['mean_R2'],ls='--',c=COL['base']);ax[0].set(xlabel='Mean polymer OOF R²',title='A | Direct, ensemble and residual controls')
    mu=pe.mean(0);lo,hi=np.quantile(pe,[.25,.75],axis=0);ax[1].fill_between(grid,lo,hi,color=COL['base'],alpha=.18,label='Fold IQR');ax[1].plot(grid,mu,c=COL['base'],lw=1,label='Mean signed effect');ax[1].axhline(0,c=COL['neutral'],ls='--');ax[1].axvspan(3100,3600,color=COL['good'],alpha=.10);ax[1].axvspan(2200,2500,color=COL['bad'],alpha=.08);ax[1].set(xlabel='Wavenumber (cm⁻¹)',ylabel='Correction per training-polymer spectral SD',title='B | PCA partial backprojection');ax[1].legend(fontsize=8);ax[1].invert_xaxis()
    vals=st.mean(0).reshape(-1,2);labs=[n.replace(' mean','') for n in snames[::2]];i=np.arange(len(labs));ax[2].barh(i-.18,vals[:,0],height=.34,color=COL['base'],label='Mean');ax[2].barh(i+.18,vals[:,1],height=.34,color=COL['purple'],label='Spread');ax[2].set_yticks(i,labs);ax[2].axvline(0,c=COL['neutral'],ls='--');ax[2].set(xlabel='Signed correction per standardized feature',title='C | Spectral-statistic Ridge weights');ax[2].legend(fontsize=8)
    def bar(a,res,title):
        n=sorted(res,key=lambda k:res[k]['mean_delta_MSE'] if np.isfinite(res[k]['mean_delta_MSE']) else -np.inf);v=[res[k]['mean_delta_MSE'] for k in n];a.barh(range(len(n)),v,color=[COL['good'] if x>0 else COL['bad'] for x in v]);a.set_yticks(range(len(n)),[x.replace('rd_','') for x in n]);a.axvline(0,c=COL['neutral'],ls='--');a.set(xlabel='Held-out ΔMSE after ablation (positive = useful)',title=title)
    bar(ax[3],rdres,'D | RDKit/GP descriptor ablation');bar(ax[4],bands,'E | FTIR band-statistics ablation')
    for k,c in [('FTIR residual Ridge',COL['good']),('RDKit residual GP',COL['purple'])]:ax[5].scatter(y,(y-b)**2-(y-avg[k])**2,s=20,alpha=.65,c=c,label=k)
    ax[5].axhline(0,c=COL['neutral'],ls='--');ax[5].axvline(report['parameters']['low_threshold'],c=COL['neutral'],ls=':');
    for item in ['159','193']:
        z=np.flatnonzero(ids==item)
        if len(z):i=z[0];ax[5].annotate(item,(y[i],(y[i]-b[i])**2-(y[i]-avg['FTIR residual Ridge'][i])**2),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax[5].set(xlabel='Observed log₁₀ permeability',ylabel='Squared-error improvement',title='F | Polymer-level correction');ax[5].legend(fontsize=8)
    for a in ax:a.set_box_aspect(1);a.grid(alpha=.12);a.set_axisbelow(True)
    fig.suptitle(f'4_latent_14g | Residual chemical interpretation | {report["target"]} | {len(y)} polymers\nMatched 14f protocol, fixed λ=0.5; exploratory attribution',fontsize=14,fontweight='bold');fig.savefig(path,dpi=190);plt.close(fig)

if __name__=='__main__':main()
