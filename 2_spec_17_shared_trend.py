"""2_spec_17 | Train-fold-only shared gas permeability trend and residual study.

Place THIS script in:
 D:/TJU/Automatic experiment/meso_encoder/polybench2026/1112_spec_dataset_branch_outputs/
Prerequisite existing project files at its parent root:
 2_spec_3_polymer_rep_fusion.py, weight/1r_a_polymer_encoder.pt
Inputs are discovered using the exact Stage3 loader used by 2_spec_10-15.
Writes exactly ONE JSON and ONE 600-dpi PNG into its own 2_spec_17_shared_trend/ folder.

Quick smoke: python 2_spec_17_shared_trend.py --fast
Full run: python 2_spec_17_shared_trend.py --seeds 40 42 123 2025 2026 --iterations 400

Study design: independent polymers, not FTIR rows, are analysis units. Gas PCA,
standardization, FTIR PCA, and regressors fit only on outer TRAIN polymers.
PCA sign is fixed to positive sum of gas loadings. Full labels in test fold
are used ONLY for scoring, NEVER for training or factor extraction.
"""
from __future__ import annotations
import argparse, importlib.util, json, platform, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr
from catboost import CatBoostRegressor

GASES = ['He','H2','CO2','N2','O2','CH4']
FSETS = {'FTIR':'FTIR PCA', 'MORGAN':'Morgan FP', 'STAGE1':'Stage1 Transformer',
         'FTIR_STAGE1':'FTIR + Stage1', 'FTIR_MORGAN':'FTIR + Morgan'}
METHODS = ['DIRECT','SHARED','SHARED_RESID']
COLORS = {'FTIR':'#356E9F','MORGAN':'#C18C43','STAGE1':'#468B70',
          'FTIR_STAGE1':'#A76C9B','FTIR_MORGAN':'#D86B54'}

def py_import(path,name):
    if not path.is_file():
        raise FileNotFoundError(f'Required existing Stage3 project script: {path}')
    spec=importlib.util.spec_from_file_location(name,str(path))
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj

def safe_metrics(y,p):
    a=np.asarray(y,float);b=np.asarray(p,float)
    return {'R2':float(r2_score(a,b)) if len(a)>1 and np.var(a)>1e-15 else None,
            'MAE':float(mean_absolute_error(a,b)),
            'RMSE':float(np.sqrt(mean_squared_error(a,b))),'n':int(len(a))}

def fit_predict(train,test,y,seed,args):
    if args.estimator=='ridge':
        from sklearn.linear_model import Ridge
        model=Ridge(alpha=args.ridge_alpha).fit(train,y)
    else:
        model=CatBoostRegressor(iterations=args.iterations,depth=args.depth,
              learning_rate=args.cb_lr,l2_leaf_reg=args.l2,loss_function='RMSE',
              random_seed=int(seed),thread_count=args.threads,verbose=False,
              allow_writing_files=False)
        model.fit(train,y)
    return np.asarray(model.predict(test),float).reshape(-1)

def load_data(root,args):
    import torch
    base=py_import(root/'2_spec_3_polymer_rep_fusion.py','spec17_stage3')
    source=base.find_dataset(root,args.input_dir)
    table=base.prepare_table(source,'CO2')
    table=table.loc[table.SMILES.notna() & table.SMILES.astype(str).str.strip().ne('')].copy()
    if not len(table):raise ValueError('No rows with SMILES')
    ycols=[]
    for gas in GASES:
        if gas not in base.TARGETS:raise KeyError(f'Stage3 TARGETS lacks {gas}')
        col=base.TARGETS[gas]
        if col not in table:raise KeyError(f'Missing gas label {col}')
        ycols.append(col)
    raw=table[ycols].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    keep=np.isfinite(raw).all(axis=1)&(raw>0).all(axis=1)
    removed=int((~keep).sum()); table=table.loc[keep].reset_index(drop=True)
    if len(table)==0:raise ValueError('No complete positive 6-gas labels')
    checkpoint=Path(args.checkpoint).expanduser() if args.checkpoint else root/'weight'/'1r_a_polymer_encoder.pt'
    if not checkpoint.is_file():raise FileNotFoundError(f'Missing Stage1 checkpoint: {checkpoint}')
    dev='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
    if dev=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    X=np.asarray(base.spectral_matrix(source,table),float)
    Z,audit=base.tensor_embeddings(root,table,checkpoint,dev,args.batch_size,'indexed')
    M,invalid=base.morgan_matrix(table)
    Z=np.asarray(Z,float); M=np.asarray(M,float)
    group=table.Item.to_numpy(dtype=int)
    logs=np.log10(table[ycols].to_numpy(float))
    if not all(np.isfinite(t).all() for t in [X,Z,M,logs]):
        raise ValueError('Nonfinite feature or gas targets')
    # Quality control: each repeated row should share exactly the same six gas labels.
    unique=np.unique(group);xx=[];zz=[];mm=[];yy=[];rep=[]
    for g in unique:
        ix=np.flatnonzero(group==g)
        if np.max(np.abs(logs[ix]-logs[ix][0]))>1e-6:
            raise ValueError(f'Conflicting six-gas property labels for Item {g}; refusing silent averaging')
        xx.append(X[ix].mean(axis=0));zz.append(Z[ix].mean(axis=0));
        mm.append(M[ix].mean(axis=0));yy.append(logs[ix][0]);rep.append(len(ix))
    features={'FTIR':np.asarray(xx,float),'STAGE1':np.asarray(zz,float),
              'MORGAN':np.asarray(mm,float)}
    Y=np.asarray(yy,float)
    if len(unique)<20:raise ValueError('Too few polymers for 5fold study')
    return {'features':features,'Y':Y,'items':unique,'replicates':np.asarray(rep),
            'source':str(source),'checkpoint':str(checkpoint),'device':dev,
            'removed_incomplete_rows':removed,'n_spectra':len(table),
            'teacher_audit':audit,'invalid_morgan':invalid}

def factor_fit(ytrain):
    """Train-only standardization and one-component PCA, positive orientation."""
    mu=ytrain.mean(axis=0); sd=ytrain.std(axis=0)
    if np.any(sd<1e-8):raise ValueError('Constant gas target in a training fold')
    yn=(ytrain-mu)/sd
    pca=PCA(n_components=1,svd_solver='full').fit(yn)
    loading=pca.components_[0].copy()
    if loading.sum()<0: loading=-loading
    z=yn@loading
    common=np.outer(z,loading)*sd+mu
    resid=ytrain-common
    return mu,sd,loading,z,resid,float(pca.explained_variance_ratio_[0])

def fold_features(features,tr,te,dim,seed):
    f=features
    # Fit PCA on train polymers only. Avoid spectrum-row weighting.
    scaler=StandardScaler().fit(f['FTIR'][tr]);xtr=scaler.transform(f['FTIR'][tr]);xte=scaler.transform(f['FTIR'][te])
    k=min(dim,len(tr)-1,xtr.shape[1]);pca=PCA(n_components=k,svd_solver='randomized',random_state=seed)
    xtr=pca.fit_transform(xtr);xte=pca.transform(xte)
    xs=StandardScaler().fit(xtr);xtr=xs.transform(xtr);xte=xs.transform(xte)
    # Other encoders are frozen descriptors, standardize using train fold only.
    blocks={'FTIR':(xtr,xte)}
    for kind in ('STAGE1','MORGAN'):
        if kind=='MORGAN':
            blocks[kind]=(f[kind][tr],f[kind][te])
        else:
            sc=StandardScaler().fit(f[kind][tr]);blocks[kind]=(sc.transform(f[kind][tr]),sc.transform(f[kind][te]))
    blocks['FTIR_STAGE1']=(np.c_[blocks['FTIR'][0],blocks['STAGE1'][0]],
                           np.c_[blocks['FTIR'][1],blocks['STAGE1'][1]])
    blocks['FTIR_MORGAN']=(np.c_[blocks['FTIR'][0],blocks['MORGAN'][0]],
                          np.c_[blocks['FTIR'][1],blocks['MORGAN'][1]])
    return blocks,{'ftir_components':int(k),'ftir_evr':float(pca.explained_variance_ratio_.sum())}

def run_cv(data,args):
    Y=data['Y'];n=len(Y);models=list(FSETS)
    preds={s:{m:{meth:np.full((n,6),np.nan) for meth in METHODS} for m in models} for s in args.seeds}
    factor_rows=[];fold_rows=[];diagnostics=[]
    factor_oof={s:{m:{'true':np.full(n,np.nan),'pred':np.full(n,np.nan)} for m in models} for s in args.seeds}
    residual_oof={s:{m:{'true':np.full((n,6),np.nan),'pred':np.full((n,6),np.nan)} for m in models} for s in args.seeds}
    # Each seed permutes polymers only; all modalities and methods receive the same split.
    for seed in args.seeds:
        kf=KFold(n_splits=args.folds,shuffle=True,random_state=seed)
        for fold,(tr,te) in enumerate(kf.split(np.arange(n))):
            assert len(set(tr)&set(te))==0
            mu,sd,loading,z_train,residual,evr=factor_fit(Y[tr]);
            z_test_true=((Y[te]-mu)/sd)@loading # evaluation only, never fit.
            factor_rows.append({'seed':seed,'fold':fold,'explained_variance':evr,
              'loadings':dict(zip(GASES,loading.tolist())), 'n_train':len(tr),'n_test':len(te),
              'train_residual_sd':dict(zip(GASES,np.std(residual,axis=0).tolist())),
              'train_factor_range':[float(z_train.min()),float(z_train.max())]})
            blocks,meta=fold_features(data['features'],tr,te,args.ftir_dim,seed+fold)
            # For reference only: correlation of true test gas vector and observed factor,
            # not used as an input to any model.
            diagnostics.append({'seed':seed,'fold':fold,'true_test_factor_sd':float(z_test_true.std())})
            true_test_residual=Y[te]-(mu+np.outer(z_test_true,loading)*sd)
            for m,(a,b) in blocks.items():
                iz=fit_predict(a,b,z_train,seed+fold*17+101,args)
                factor_oof[seed][m]['true'][te]=z_test_true
                factor_oof[seed][m]['pred'][te]=iz
                residual_oof[seed][m]['true'][te]=true_test_residual
                for j,g in enumerate(GASES):
                    pdir=fit_predict(a,b,Y[tr,j],seed+fold*17+1000+j,args)
                    pres=fit_predict(a,b,residual[:,j],seed+fold*17+2000+j,args)
                    residual_oof[seed][m]['pred'][te,j]=pres
                    shared=mu[j]+sd[j]*loading[j]*iz
                    preds[seed][m]['DIRECT'][te,j]=pdir
                    preds[seed][m]['SHARED'][te,j]=shared
                    preds[seed][m]['SHARED_RESID'][te,j]=shared+pres
                fold_rows.append({'seed':seed,'fold':fold,'model':m,'train':len(tr),'test':len(te),
                                  'gas_pca_evr':evr,**meta})
        for m in models:
            for method in METHODS:
                if not np.isfinite(preds[seed][m][method]).all():
                    raise RuntimeError(f'Incomplete OOF {seed} {m} {method}')
    for seed in args.seeds:
        for m in models:
            if not all(np.isfinite(u).all() for box in (factor_oof[seed][m],residual_oof[seed][m]) for u in box.values()):
                raise RuntimeError('Incomplete shared-factor / residual diagnostic arrays')
    return preds,factor_rows,fold_rows,diagnostics,factor_oof,residual_oof

def evaluate(data,preds,args,factor_oof,residual_oof):
    rows=[];Y=data['Y'];
    for seed in args.seeds:
        for model in FSETS:
            for method in METHODS:
                P=preds[seed][model][method]
                for j,gas in enumerate(GASES):
                    rows.append({'seed':seed,'model':model,'method':method,'target':gas,
                                 **safe_metrics(Y[:,j],P[:,j])})
                rows.append({'seed':seed,'model':model,'method':method,'target':'GAS_MACRO',
                  'R2':float(np.mean([r2_score(Y[:,j],P[:,j]) for j in range(6)])),
                  'MAE':float(np.mean(np.abs(Y-P))),
                  'RMSE':float(np.mean(np.sqrt(np.mean((Y-P)**2,axis=0)))),'n':len(Y)})
    summary=[]
    for (model,method,target),g in pd.DataFrame(rows).groupby(['model','method','target'],sort=False):
        o={'model':model,'method':method,'target':target}
        for metric in ('R2','MAE','RMSE'):
            arr=g[metric].astype(float).to_numpy()
            o[metric]={'mean':float(arr.mean()),'sd':float(arr.std(ddof=1)) if len(arr)>1 else 0.,'n_seeds':len(arr)}
        summary.append(o)
    factor_scores=[];residual_scores=[]
    for seed in args.seeds:
        for model in FSETS:
            f=factor_oof[seed][model]
            factor_scores.append({'seed':seed,'model':model,**safe_metrics(f['true'],f['pred'])})
            r=residual_oof[seed][model]
            for j,gas in enumerate(GASES):
                residual_scores.append({'seed':seed,'model':model,'target':gas,**safe_metrics(r['true'][:,j],r['pred'][:,j]),
                   'residual_variance':float(np.var(r['true'][:,j]))})
    return rows,summary,factor_scores,residual_scores

def pair_bootstrap(data,preds,args):
    # Every polymer resampled once; seeds averaged first (not treated independent).
    Y=data['Y'];rng=np.random.default_rng(args.bootstrap_seed);n=len(Y)
    idx=rng.integers(0,n,(args.bootstrap,n))
    out={}
    for model in FSETS:
        out[model]={}
        for gas_idx,gas in enumerate(GASES):
            differences={}
            for baseline in ('SHARED','DIRECT'):
                a=np.mean([np.abs(preds[s][model][baseline][:,gas_idx]-Y[:,gas_idx]) for s in args.seeds],axis=0)
                b=np.mean([np.abs(preds[s][model]['SHARED_RESID'][:,gas_idx]-Y[:,gas_idx]) for s in args.seeds],axis=0)
                v=a-b; draws=v[idx].mean(axis=1)
                differences[f'SHARED_RESID_vs_{baseline}']={'MAE_gain_positive_better':float(v.mean()),
                    'ci95':np.quantile(draws,[.025,.975]).tolist(),'bootstrap_fraction_gt_zero':float((draws>0).mean())}
            out[model][gas]=differences
    return out

def explanatory(data,args):
    # Descriptive full-data factor diagnostics, NOT used in the prediction pipeline.
    Y=data['Y'];mu,sd,load,z,resid,evr=factor_fit(Y)
    corr=pd.DataFrame(Y,columns=GASES).corr(method='spearman').to_numpy()
    rho={gas:float(spearmanr(z,Y[:,j]).statistic) for j,gas in enumerate(GASES)}
    return {'full_data_descriptive_only':True,'EVR':evr,'loadings':dict(zip(GASES,load.tolist())),
            'gas_spearman':corr.tolist(),'factor_target_spearman':rho,
            'gas_residual_sd':dict(zip(GASES,resid.std(axis=0).tolist())),
            'gas_log_target_sd':dict(zip(GASES,Y.std(axis=0).tolist())),
            'gas_residual_variance_fraction':dict(zip(GASES,(resid.var(axis=0)/Y.var(axis=0)).tolist())),
            'factor_scores_by_item':{str(i):float(v) for i,v in zip(data['items'],z)}}

def make_figure(path,data,preds,factors,summary,desc,args):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11.0,
       'axes.titlesize':12.0,'axes.labelsize':11.5,'xtick.labelsize':10.5,
       'ytick.labelsize':10.5,'axes.linewidth':1.65,'xtick.major.width':1.3,
       'ytick.major.width':1.3,'xtick.major.size':5,'ytick.major.size':5,
       'legend.fontsize':9,'savefig.facecolor':'white'})
    fig,ax=plt.subplots(3,4,figsize=(23,16),constrained_layout=True)
    def style(a):
        for s in a.spines.values():s.set_linewidth(1.65)
        a.tick_params(direction='out',width=1.3)
    for a in ax.ravel():style(a)
    allrows={(r['model'],r['method'],r['target']):r for r in summary}
    Y=data['Y'];first=args.seeds[0];cseq=[COLORS[m] for m in FSETS]
    # A: property matrix
    a=ax[0,0];mat=np.asarray(desc['gas_spearman']);im=a.imshow(mat,cmap='RdBu_r',vmin=-1,vmax=1)
    a.set(xticks=range(6),yticks=range(6),xticklabels=GASES,yticklabels=GASES,title='A  Gas permeability correlations')
    for i in range(6):
        for j in range(6):a.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(mat[i,j])>.7 else 'black')
    fig.colorbar(im,ax=a,fraction=.045,pad=.03)
    # B fold-only EVR
    a=ax[0,1];v=[r['explained_variance'] for r in factors]
    a.hist(v,bins=14,color='#468B70',edgecolor='white');a.axvline(np.mean(v),color='#C65C49',lw=2,ls='--')
    a.set(xlabel='Training-fold PC1 variance explained',ylabel='Count',title='B  Fold-local common-factor stability')
    # C loadings
    a=ax[0,2];loads=np.array([[r['loadings'][g] for g in GASES] for r in factors]);x=np.arange(6)
    a.bar(x,loads.mean(axis=0),color='#356E9F',width=.67);a.errorbar(x,loads.mean(axis=0),yerr=loads.std(axis=0),fmt='none',ecolor='black',capsize=3)
    a.set(xticks=x,xticklabels=GASES,ylabel='PC1 loading',title='C  Gas loadings across folds')
    # D residual variance
    a=ax[0,3];fra=np.array([desc['gas_residual_variance_fraction'][g] for g in GASES]);a.bar(x,fra,color='#D18A4B')
    a.set(xticks=x,xticklabels=GASES,ylabel='Residual / total variance',title='D  Gas-specific unexplained variance')
    # E-G macro aggregate R2 MAE RMSE
    for col,metric,title in [(0,'R2','E  Macro gas R²'),(1,'MAE','F  Macro gas MAE'),(2,'RMSE','G  Macro gas RMSE')]:
        a=ax[1,col];xx=np.arange(len(FSETS));wid=.25
        for i,method in enumerate(METHODS):
            vals=[allrows[(m,method,'GAS_MACRO')][metric]['mean'] for m in FSETS]
            errs=[allrows[(m,method,'GAS_MACRO')][metric]['sd'] for m in FSETS]
            a.bar(xx+(i-1)*wid,vals,width=wid,color=['#7A8FA3','#58A58C','#C4777E'][i],label=method.replace('_','+'))
            a.errorbar(xx+(i-1)*wid,vals,yerr=errs,fmt='none',ecolor='#343434',capsize=2,lw=1)
        a.set(xticks=xx,xticklabels=['FTIR','Morgan','Stage1','F+S1','F+M'],ylabel=metric,title=title)
        if metric=='R2':a.axhline(0,color='#333333',ls='--',lw=1)
        a.tick_params(axis='x',rotation=20)
        if col==0:a.legend(frameon=False,fontsize=8)
    # H per-gas CO2 analogue: full R2 for one chosen feature family
    a=ax[1,3];m='FTIR_STAGE1';wid=.25
    for j,method in enumerate(METHODS):
        a.bar(np.arange(6)+(j-1)*wid,[allrows[(m,method,g)]['R2']['mean'] for g in GASES],width=wid,
           color=['#7A8FA3','#58A58C','#C4777E'][j],label=method.replace('_','+'))
    a.set(xticks=np.arange(6),xticklabels=GASES,ylabel='R²',title='H  FTIR+Stage1: per-gas skill')
    a.axhline(0,color='#333',ls='--',lw=1);a.legend(frameon=False,fontsize=8)
    # I scatter predictions CO2 for chosen model
    a=ax[2,0];j=GASES.index('CO2');m='FTIR_STAGE1'
    for meth,col in [('DIRECT','#356E9F'),('SHARED','#468B70'),('SHARED_RESID','#C4777E')]:
        p=preds[first][m][meth][:,j];a.scatter(Y[:,j],p,s=38,alpha=.58,color=col,label=meth.replace('_','+'),edgecolor='white',lw=.25)
    lo=min(Y[:,j].min(),*(preds[first][m][meth][:,j].min() for meth in METHODS))-.2
    hi=max(Y[:,j].max(),*(preds[first][m][meth][:,j].max() for meth in METHODS))+.2
    a.plot([lo,hi],[lo,hi],'k--',lw=1.2);a.set(xlabel='Observed log₁₀ CO₂',ylabel='Predicted log₁₀ CO₂',title=f'I  CO₂ held-out polymers (seed {first})',xlim=(lo,hi),ylim=(lo,hi));a.legend(frameon=False,fontsize=8)
    # J residual target distributions standardized by each gas
    a=ax[2,1];m='FTIR_STAGE1';
    for gas in ['CO2','N2','CH4']:
        j=GASES.index(gas);p=preds[first][m]['SHARED_RESID'][:,j];a.scatter(Y[:,j],p-Y[:,j],s=38,alpha=.5,label=gas,color={'CO2':'#356E9F','N2':'#D18A4B','CH4':'#468B70'}[gas])
    a.axhline(0,color='#333',ls='--',lw=1);a.set(xlabel='Observed log₁₀ permeability',ylabel='Prediction − observed',title='J  Gas-specific OOF errors');a.legend(frameon=False)
    # K shared+resid vs direct paired MAE (each gas)
    a=ax[2,2];x=np.arange(6)
    for z,m in enumerate(['FTIR','STAGE1','FTIR_STAGE1']):
        gain=[]
        for gas_idx in range(6):
            err_direct=np.mean([np.mean(np.abs(preds[s][m]['DIRECT'][:,gas_idx]-Y[:,gas_idx])) for s in args.seeds])
            err_factor=np.mean([np.mean(np.abs(preds[s][m]['SHARED_RESID'][:,gas_idx]-Y[:,gas_idx])) for s in args.seeds])
            gain.append(err_direct-err_factor)
        a.plot(x,gain,'o-',markersize=8,lw=1.8,color=COLORS[m],label=FSETS[m])
    a.axhline(0,color='#333',ls='--',lw=1)
    a.set(xticks=x,xticklabels=GASES,ylabel='MAE gain vs direct (+ better)',title='K  Value of factor decomposition');a.legend(frameon=False,fontsize=8)
    # L macro cross-feature comparison
    a=ax[2,3];xx=np.arange(len(FSETS));vals=np.array([allrows[(m,'SHARED_RESID','GAS_MACRO')]['R2']['mean'] for m in FSETS]);dirs=np.array([allrows[(m,'DIRECT','GAS_MACRO')]['R2']['mean'] for m in FSETS]);
    a.scatter(dirs,vals,s=95,c=cseq,edgecolors='white',linewidths=.8,zorder=3)
    for i,m in enumerate(FSETS):a.annotate(['FTIR','Morgan','Stage1','F+S1','F+M'][i],(dirs[i],vals[i]),xytext=(5,5),textcoords='offset points',fontsize=9)
    low=min(np.min(dirs),np.min(vals))-.05;high=max(np.max(dirs),np.max(vals))+.05
    a.plot([low,high],[low,high],'k--',lw=1.1)
    a.set(xlabel='Direct macro R²',ylabel='Shared+residual macro R²',title='L  Does factorization help?',xlim=(low,high),ylim=(low,high))
    fig.suptitle(f'2_spec_17 | Shared gas permeability vs gas-specific residuals  •  {len(Y)} polymers  •  {len(args.seeds)} seeds',fontsize=17,fontweight='bold')
    fig.savefig(path,dpi=600,bbox_inches='tight');plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds',nargs='+',type=int,default=[40,42,123]);ap.add_argument('--folds',type=int,default=5)
    ap.add_argument('--iterations',type=int,default=300);ap.add_argument('--depth',type=int,default=6)
    ap.add_argument('--cb-lr',type=float,default=.05);ap.add_argument('--l2',type=float,default=5.)
    ap.add_argument('--threads',type=int,default=4);ap.add_argument('--ftir-dim',type=int,default=24)
    ap.add_argument('--batch-size',type=int,default=64);ap.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    ap.add_argument('--estimator',choices=['catboost','ridge'],default='catboost');ap.add_argument('--ridge-alpha',type=float,default=10.)
    ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--bootstrap-seed',type=int,default=20261112)
    ap.add_argument('--input-dir',default=None);ap.add_argument('--checkpoint',default=None)
    ap.add_argument('--root',default=None,help='Override project root containing 2_spec_3 and weight folder')
    ap.add_argument('--output-dir',default=None,help='Override dedicated output directory')
    ap.add_argument('--fast',action='store_true',help='Use one seed + Ridge probe for rapid pipeline verification')
    args=ap.parse_args()
    if args.fast:args.seeds=[42];args.estimator='ridge';args.bootstrap=200
    if len(set(args.seeds))!=len(args.seeds) or args.folds<2 or args.iterations<1 or args.ftir_dim<1 or args.bootstrap<1:
        ap.error('Invalid seed or numerical options')
    root=Path(args.root).expanduser().resolve() if args.root else Path(__file__).resolve().parent.parent
    output=Path(args.output_dir).expanduser().resolve() if args.output_dir else Path(__file__).resolve().parent/'2_spec_17_shared_trend'
    output.mkdir(parents=True,exist_ok=True)
    data=load_data(root,args)
    if len(data['items'])<args.folds*2:raise RuntimeError('Too few polymers for requested folds')
    print(f'[data] {data["n_spectra"]} spectra, {len(data["items"])} independent polymers; 6 complete gas targets',flush=True)
    pred,factors,fold_rows,diagnostics,factor_oof,residual_oof=run_cv(data,args)
    rows,summary,factor_scores,residual_scores=evaluate(data,pred,args,factor_oof,residual_oof)
    bootstrap=pair_bootstrap(data,pred,args)
    desc=explanatory(data,args)
    report={'stage':'2_spec_17_shared_trend','purpose':'Train-only gas factorization vs direct and residual-aware learning',
      'inputs':{'source':data['source'],'checkpoint':data['checkpoint'],'n_spectra':data['n_spectra'],
                'n_unique_polymers':len(data['items']),'excluded_missing_six_gases':data['removed_incomplete_rows'],
                'replicate_count':{'min':int(data['replicates'].min()),'median':float(np.median(data['replicates'])),'max':int(data['replicates'].max())},
                'invalid_morgan':data['invalid_morgan'],'teacher_audit':data['teacher_audit']},
      'settings':vars(args),'gas_order':GASES,'feature_sets':FSETS,'methods':METHODS,
      'protocol':'Outer shuffled KFold of unique polymer Item IDs (equivalent to polymer-level GroupKFold); all features first averaged within polymer; all PCA and scalers train-fold-only; six gas PCA fit train labels only; no test-target PCA leakage; independent same-split regressors; all errors in log10 Barrer.',
      'descriptive_full_data_NOT_for_model_fit':desc,'train_fold_factors':factors,
      'fold_metadata':fold_rows,'evaluation_runs':rows,'evaluation_summary':summary,
      'factor_prediction_OOF':factor_scores,'gas_residual_prediction_OOF':residual_scores,
      'bootstrap_paired_polymer':bootstrap,'test_factor_diagnostics_only':diagnostics,
      'OOF_factor_and_residual_predictions':{str(seed):{model:{str(int(data['items'][i])):{'factor_truth':float(factor_oof[seed][model]['true'][i]),'factor_pred':float(factor_oof[seed][model]['pred'][i]),
         'residual_truth':dict(zip(GASES,residual_oof[seed][model]['true'][i].tolist())),
         'residual_pred':dict(zip(GASES,residual_oof[seed][model]['pred'][i].tolist()))} for i in range(len(data['items']))} for model in FSETS} for seed in args.seeds},
      'OOF_polymer_predictions':{str(seed):{model:{method:{str(int(data['items'][i])):{gas:{'true':float(data['Y'][i,j]),'pred':float(pred[seed][model][method][i,j])} for j,gas in enumerate(GASES)} for i in range(len(data['items']))} for method in METHODS} for model in FSETS} for seed in args.seeds},
      'limitations':['Factorization is a linear rotation of the six-label target space; it cannot create new predictive information.','Models use a complete six-gas label panel for training polymers; no cross-gas label imputation in test.','Multiple FTIR rows per polymer are averaged, not treated as independent.','Tg/Tm intentionally excluded from gas factor due to their different trends and missingness.','The full-data descriptive PCA is not used during cross validation.','Potential overlap between Stage1 pretraining polymers and evaluation polymers not independently audited.','Bootstrap confidence bounds are descriptive and condition on data and split choices.','This is not external-dataset transfer.'],
      'environment':{'python':platform.python_version(),'numpy':np.__version__}}
    png=output/'2_spec_17_shared_trend.png';js=output/'2_spec_17_shared_trend.json'
    make_figure(png,data,pred,factors,summary,desc,args)
    js.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist() if isinstance(v,np.ndarray) else str(v)),encoding='utf-8')
    print('[saved]',js,'\n[saved]',png,flush=True)
    for m in FSETS:
        row=[next(r for r in summary if r['model']==m and r['method']==meth and r['target']=='GAS_MACRO')['R2']['mean'] for meth in METHODS]
        print(f'{m:13s}: Direct={row[0]:+.3f} Shared={row[1]:+.3f} Shared+Residual={row[2]:+.3f}',flush=True)
if __name__=='__main__':main()
