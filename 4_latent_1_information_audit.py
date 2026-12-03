#!/usr/bin/env python
"""4_latent_1 | Frozen polymer / FTIR information audit (Bath dataset).
Place in polybench2026, beside 2_spec_3_polymer_rep_fusion.py and
1_3_transformer_pretraining.py. Reuses original Stage1 checkpoint interface.
No neural training. Item-level target: repeated spectra are NOT separate labels.
Only one PNG (600 dpi) and one JSON are written to 4_latent_1_outputs.
"""
from __future__ import annotations
import argparse, importlib.util, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

COLORS=['#4276A5','#269487','#C18B47','#8C72AA','#C45B65','#596A76']
MODELS={'structure':'Structure','ftir':'FTIR centroid','joint':'Concatenation',
        'predicted_ftir':'Predicted FTIR','spectral_residual':'FTIR residual',
        'residual_corrected':'Structure + residual correction'}

def load_module(path):
    if not path.is_file(): raise FileNotFoundError(f'Required existing loader: {path}')
    spec=importlib.util.spec_from_file_location('latent1_legacy',path)
    mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod
    spec.loader.exec_module(mod); return mod

def mean_by(x,g,ids):
    return np.stack([x[g==i].mean(axis=0) for i in ids])

def split_group(g,seed,n):
    unique=np.unique(g)
    if len(unique)<n: raise ValueError(f'{len(unique)} groups < {n} folds')
    for a,b in KFold(n_splits=n,shuffle=True,random_state=seed).split(unique):
        tr=np.flatnonzero(np.isin(g,unique[a])); te=np.flatnonzero(np.isin(g,unique[b]))
        assert not set(g[tr]) & set(g[te]); yield tr,te

def read_spectra(source,meta):
    if meta.sid.duplicated().any():
        raise ValueError('Duplicate spectrum IDs after metadata join; audit graphs.csv before analysis.')
    raw=[]
    for sid in meta.sid:
        p=source/'sources/ftir_prior/data'/f'{int(sid)}.csv'
        a=np.loadtxt(p,delimiter=',',ndmin=2)
        if a.shape[1]!=2 or len(a)<2 or not np.isfinite(a).all():
            raise ValueError(f'Invalid spectrum: {p}')
        a=a[np.argsort(a[:,0],kind='stable')]
        # Average repeated wavenumbers, rather than arbitrarily dropping intensities.
        x,ix,c=np.unique(a[:,0],return_inverse=True,return_counts=True)
        y=np.bincount(ix,weights=a[:,1])/c
        if len(x)<2: raise ValueError(f'Insufficient wavenumbers: {p}')
        raw.append((x,y))
    return raw

def fit_grid(raw,rows):
    return np.linspace(min(raw[i][0][0] for i in rows),max(raw[i][0][-1] for i in rows),
                       max(len(raw[i][0]) for i in rows))

def resample(raw,rows,grid):
    # Same nearest-neighbor convention as legacy loader, including constant edge extrapolation.
    out=[]; missing=[]
    for i in rows:
        x,y=raw[i]; j=np.searchsorted(x,grid); r=np.clip(j,0,len(x)-1); l=np.clip(j-1,0,len(x)-1)
        k=np.where(np.abs(grid-x[l])<=np.abs(grid-x[r]),l,r)
        out.append(y[k]); missing.append(np.mean((grid<x[0])|(grid>x[-1])))
    return np.stack(out),np.asarray(missing)

def fit_pca(x,n):
    k=min(n,x.shape[0]-1,x.shape[1]);
    if k<1: raise ValueError('PCA requires >=2 training observations')
    return PCA(n_components=k,svd_solver='full').fit(x)

def spectrum(x):
    a=x-x.mean(0); v=np.linalg.svd(a,compute_uv=False)**2
    v=v[v>max(v.max(initial=0)*1e-12,1e-30)]
    if not len(v): return {'effective_rank':0.,'participation_ratio':0.,'variance_fraction':[]}
    p=v/v.sum()
    return {'effective_rank':float(np.exp(-np.sum(p*np.log(p)))),
            'participation_ratio':float(1/np.sum(p*p)),'variance_fraction':p.tolist()}

def decompose(x,g,ids):
    # Give each Item identical weight, independent of replicate count.
    c=mean_by(x,g,ids); center=c.mean(0)
    within=np.array([np.mean(np.sum((x[g==i]-cc)**2,axis=1)) for i,cc in zip(ids,c)])
    between=np.sum((c-center)**2,axis=1)
    w,b=float(within.mean()),float(between.mean()); tot=w+b
    return {'within':w,'between':b,'within_fraction':w/tot if tot>0 else 0.,
            'between_fraction':b/tot if tot>0 else 0.,'per_item_within_rms':np.sqrt(within).tolist(),
            'per_item_centroid_distance':np.sqrt(between).tolist()}

def ridge(x,y,alpha): return make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x,y)

def reg(x,y,args,seed):
    if args.regressor=='ridge': return ridge(x,y,args.alpha)
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=args.iterations,depth=5,learning_rate=.05,
        loss_function='RMSE',random_seed=seed,thread_count=args.threads,
        verbose=False,allow_writing_files=False).fit(x,y)

def crossfit(z,f,y,g,zt,args,seed):
    # Same inner group partitions for structure->FTIR and structure->target.
    # PCA is fixed from outer training, not fitted on outer test.
    pf=np.full_like(f,np.nan); py=np.full(y.shape,np.nan)
    for j,(a,b) in enumerate(split_group(g,seed,min(args.inner_folds,len(np.unique(g))))):
        pf[b]=ridge(z[a],f[a],args.mapping_alpha).predict(z[b])
        py[b]=reg(z[a],y[a],args,seed+j).predict(z[b])
    if not np.isfinite(pf).all() or not np.isfinite(py).all(): raise RuntimeError('Incomplete inner OOF')
    ft=ridge(z,f,args.mapping_alpha).predict(zt)
    yt=reg(z,y,args,seed).predict(zt)
    return pf,py,ft,yt

def score(y,p):
    return {'R2':float(r2_score(y,p)) if len(y)>1 and np.var(y)>0 else None,
            'MAE':float(mean_absolute_error(y,p)), 'RMSE':float(np.sqrt(mean_squared_error(y,p)))}

def stats(values):
    a=np.asarray([v for v in values if v is not None and np.isfinite(v)],float)
    return {'mean':float(a.mean()) if len(a) else None,'sd':float(a.std(ddof=1)) if len(a)>1 else 0.,'n':int(len(a))}

def descriptive(raw,z,g,ids,y):
    rows=np.arange(len(g)); grid=fit_grid(raw,rows); x,edge=resample(raw,rows,grid)
    # Full-data descriptive geometry ONLY; never used by CV.
    zc=mean_by(z,g,ids); xc=mean_by(x,g,ids)
    dg={'structure':decompose(z,g,ids),'ftir':decompose(x,g,ids),
        'target':decompose(y[:,None],g,ids)}
    # Descriptive PCA axes (fit on equal-weight Item centroids).
    pc=fit_pca(xc,2); xy=pc.transform(x)
    return {'geometry':dg,'structure_spectrum':spectrum(zc),'ftir_centroid_spectrum':spectrum(xc),
            'ftir_rows_spectrum':spectrum(x),'grid_bins':len(grid),'grid_range':[float(grid[0]),float(grid[-1])],
            'edge_extrapolation_mean':float(edge.mean()),'plot_xy':xy}

def run_cv(raw,z,items,ids,item_y,split_ids,args):
    item_z=mean_by(z,items,ids); n=len(ids); all_runs=[]; fold_audit=[]; saved={}
    for seed in args.seeds:
        preds={k:np.full(n,np.nan) for k in MODELS}; map_sse=map_sst=shuffle_sse=0.; components={}
        for fold,(tr,te) in enumerate(split_group(split_ids,seed,args.folds)):
            rows_tr=np.flatnonzero(np.isin(items,ids[tr])); rows_te=np.flatnonzero(np.isin(items,ids[te]))
            grid=fit_grid(raw,rows_tr); xtr,etr=resample(raw,rows_tr,grid); xte,ete=resample(raw,rows_te,grid)
            # Fit spectral PCA on TRAIN Item centroids (equal weighting); transform centroid arrays.
            ftr0=mean_by(xtr,items[rows_tr],ids[tr]); fte0=mean_by(xte,items[rows_te],ids[te])
            fp=fit_pca(ftr0,args.ftir_dim); ftr=fp.transform(ftr0); fte=fp.transform(fte0)
            zp=fit_pca(item_z[tr],args.poly_dim); ztr=zp.transform(item_z[tr]); zte=zp.transform(item_z[te])
            ytr=item_y[tr]; yte=item_y[te]; local=seed+1009*(fold+1)
            pf,py,ft,yt=crossfit(ztr,ftr,ytr,split_ids[tr],zte,args,local)
            rt=ftr-pf; re=fte-ft; yr=ytr-py
            preds['structure'][te]=yt
            preds['ftir'][te]=reg(ftr,ytr,args,local).predict(fte)
            preds['joint'][te]=reg(np.c_[ztr,ftr],ytr,args,local).predict(np.c_[zte,fte])
            preds['predicted_ftir'][te]=reg(pf,ytr,args,local).predict(ft)
            preds['spectral_residual'][te]=reg(rt,ytr,args,local).predict(re)
            preds['residual_corrected'][te]=yt+reg(rt,yr,args,local).predict(re)
            # A shuffled polymer correspondence is a negative control for mapping, not for prediction.
            shuffle=np.random.default_rng(local).permutation(len(tr))
            fs=ridge(ztr,ftr[shuffle],args.mapping_alpha).predict(zte)
            ss=np.sum((fte-ftr.mean(0))**2,axis=0); err=np.sum((fte-ft)**2,axis=0)
            es=np.sum((fte-fs)**2,axis=0)
            map_sse+=err.sum(); map_sst+=ss.sum(); shuffle_sse+=es.sum()
            for k,(a,b,c) in enumerate(zip(err,ss,es)):
                d=components.setdefault(k,[0.,0.,0.]); d[0]+=float(a);d[1]+=float(b);d[2]+=float(c)
            fold_audit.append({'seed':seed,'fold':fold,'train_items':ids[tr].tolist(),'test_items':ids[te].tolist(),
                'train_split_groups':int(len(np.unique(split_ids[tr]))),'test_split_groups':int(len(np.unique(split_ids[te]))),
                'train_grid_bins':len(grid),'train_grid_range':[float(grid[0]),float(grid[-1])],
                'edge_extrapolation_train_mean':float(etr.mean()),'edge_extrapolation_test_mean':float(ete.mean()),
                'ftir_dim':int(ftr.shape[1]),'poly_dim':int(ztr.shape[1]),
                'ftir_pca_explained_variance':float(np.nansum(fp.explained_variance_ratio_)),
                'poly_pca_explained_variance':float(np.nansum(zp.explained_variance_ratio_)),
                'mapping_Q2':float(1-err.sum()/ss.sum()) if ss.sum()>0 else None})
            print(f'[CV] seed={seed} fold={fold+1}/{args.folds} | {len(tr)} train / {len(te)} test Items',flush=True)
        if any(not np.isfinite(v).all() for v in preds.values()): raise RuntimeError('Incomplete OOF predictions')
        record={'seed':seed,'metrics':{k:score(item_y,v) for k,v in preds.items()},
                'mapping_Q2':float(1-map_sse/map_sst) if map_sst>0 else None,
                'shuffled_mapping_Q2':float(1-shuffle_sse/map_sst) if map_sst>0 else None,
                'mapping_Q2_by_PC':[{'PC':k+1,'real':1-a/b if b>0 else None,'shuffled':1-c/b if b>0 else None} for k,(a,b,c) in sorted(components.items())],
                'target_residual_Q2':float(1-np.sum((item_y-preds['residual_corrected'])**2)/np.sum((item_y-preds['structure'])**2)) if np.sum((item_y-preds['structure'])**2)>0 else None,
                'delta_R2_joint_vs_structure':score(item_y,preds['joint'])['R2']-score(item_y,preds['structure'])['R2'] if np.var(item_y)>0 else None}
        all_runs.append(record); saved[str(seed)]={k:v.tolist() for k,v in preds.items()}
    return all_runs,fold_audit,saved

def plot(path,report,xy,items,ids,y):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':12,'axes.titlesize':14,
        'axes.linewidth':1.3,'xtick.major.width':1.2,'ytick.major.width':1.2,'legend.fontsize':10,
        'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    fig,axs=plt.subplots(2,3,figsize=(15.6,9.3),layout='constrained'); a,b,c,d,e,f=axs.flat
    desc=report['descriptive']; geo=desc['geometry']
    for key,label,color in [('structure_spectrum','Structure centroid',COLORS[0]),('ftir_centroid_spectrum','FTIR centroid',COLORS[1]),('ftir_rows_spectrum','FTIR rows',COLORS[2])]:
        q=desc[key]; p=np.array(q['variance_fraction']);
        if len(p): a.plot(np.arange(1,len(p)+1),p,'o-',ms=3,lw=1.5,color=color,label=f"{label} (rank {q['effective_rank']:.1f})")
    a.set(xscale='log',yscale='log',xlabel='Component rank',ylabel='Normalized covariance eigenvalue',title='a  Effective information dimension');a.legend(frameon=False)
    vals=[geo[k]['within_fraction'] for k in ['structure','ftir','target']];xx=np.arange(3)
    b.bar(xx,1-np.array(vals),color=COLORS[0],label='Between Items');b.bar(xx,vals,bottom=1-np.array(vals),color=COLORS[1],label='Within Item')
    b.set(xticks=xx,xticklabels=['Structure','FTIR','Target'],ylim=(0,1.05),ylabel='Variance fraction',title='b  Hierarchical variance'); b.legend(frameon=False,loc='lower left')
    for i,v in enumerate(vals): b.text(i,1.015,f'{v:.1%} within',ha='center',fontsize=9)
    runs=report['runs']; maxpc=min(12,max(len(r['mapping_Q2_by_PC']) for r in runs)); pcs=np.arange(1,maxpc+1)
    for key,label,color in [('real','Paired',COLORS[0]),('shuffled','Shuffled',COLORS[4])]:
        st=[stats([next((x[key] for x in r['mapping_Q2_by_PC'] if x['PC']==i),None) for r in runs]) for i in pcs]
        mu=np.array([s['mean'] if s['mean'] is not None else np.nan for s in st]);sd=np.array([s['sd'] for s in st])
        c.plot(pcs,mu,'o-',color=color,label=label,ms=4);c.fill_between(pcs,mu-sd,mu+sd,color=color,alpha=.13)
    c.axhline(0,color='0.5',ls='--',lw=1);c.set(xlabel='FTIR PCA component rank (fold-local)',ylabel='Held-out mapping $Q^2$',title='c  Structure-to-spectrum predictability');c.legend(frameon=False)
    counts=np.array([np.sum(items==i) for i in ids]); order=np.argsort(counts)[::-1][:min(8,len(ids))]
    d.scatter(xy[:,0],xy[:,1],s=9,color='0.8',alpha=.5)
    for j,k in enumerate(order):
        pts=xy[items==ids[k]];d.scatter(pts[:,0],pts[:,1],s=17,color=COLORS[j%len(COLORS)],alpha=.7,label=f'Item {ids[k]} (n={counts[k]})');m=pts.mean(0);d.scatter(*m,marker='x',s=55,color=COLORS[j%len(COLORS)],linewidths=1.6)
    d.set(xlabel='FTIR PC1 (descriptive)',ylabel='FTIR PC2 (descriptive)',title='d  Within-Item spectral variability');d.legend(frameon=False,ncol=2,fontsize=8)
    keys=list(MODELS);summ=report['summary']; vv=[summ[k]['R2']['mean'] for k in keys]; sd=[summ[k]['R2']['sd'] for k in keys]
    if all(v is not None for v in vv): e.bar(np.arange(len(keys)),vv,yerr=sd,capsize=3,color=COLORS,edgecolor='none')
    else: e.text(.5,.5,'R² undefined (constant target)',ha='center',transform=e.transAxes)
    e.axhline(0,color='0.5',ls='--',lw=1);e.set(xticks=np.arange(len(keys)),xticklabels=['Structure','FTIR','Concat.','Pred. FTIR','FTIR residual','Residual corr.'],ylabel='Item-level OOF $R^2$',title='e  Predictive information probing');e.tick_params(axis='x',rotation=29)
    first=str(report['seeds'][0]); pr=report['oof_predictions'][first];base=np.asarray(pr['structure']);delta=np.asarray(pr['residual_corrected'])-base; truth=y-base
    lo=min(truth.min(),delta.min()); hi=max(truth.max(),delta.max());f.scatter(truth,delta,s=34,color=COLORS[3],alpha=.72,edgecolor='white',linewidth=.35);f.plot([lo,hi],[lo,hi],ls='--',color='0.45',lw=1);f.axhline(0,color='0.7',lw=.8)
    q=report['residual_Q2_summary']['mean']; f.set(xlabel='Observed residual: y − structure OOF',ylabel='Predicted correction from FTIR residual',title='f  Residual information value');f.text(.04,.96,f'Seed {first}\nMean residual Q² = {q:.3f}' if q is not None else f'Seed {first}\nResidual Q² undefined',transform=f.transAxes,va='top',fontsize=10)
    fig.suptitle(f"4_latent_1 | {report['target']} | {len(ids)} Items, {len(items)} spectra | Frozen Stage1 + FTIR",fontsize=17,fontweight='bold')
    fig.savefig(path,dpi=600);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default=None,help='Project directory; default script directory')
    p.add_argument('--input-dir',default=None);p.add_argument('--checkpoint',default=None);p.add_argument('--output-dir',default=None)
    p.add_argument('--target',default='CO2',choices=['CO2','H2','N2','O2','CH4','He'])
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=4)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--poly-dim',type=int,default=32)
    p.add_argument('--alpha',type=float,default=10.);p.add_argument('--mapping-alpha',type=float,default=10.)
    p.add_argument('--regressor',choices=['ridge','catboost'],default='ridge');p.add_argument('--iterations',type=int,default=400);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--group-by',choices=['smiles','item'],default='smiles',help='Keep identical literal SMILES in same fold (default), or reproduce Item split')
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed'); args=p.parse_args()
    if min(args.folds,args.inner_folds)<2 or min(args.ftir_dim,args.poly_dim,args.batch_size,args.threads,args.iterations)<1 or min(args.alpha,args.mapping_alpha)<=0 or len(set(args.seeds))!=len(args.seeds):p.error('Invalid fold count, dimensions, seeds or alpha')
    root=Path(args.root).expanduser().resolve() if args.root else Path(__file__).resolve().parent
    base=load_module(root/'2_spec_3_polymer_rep_fusion.py'); source=base.find_dataset(root,args.input_dir)
    ckpt=Path(args.checkpoint).expanduser().resolve() if args.checkpoint else root/'weight/1r_a_polymer_encoder.pt'
    if not ckpt.is_file(): raise FileNotFoundError(f'Missing checkpoint: {ckpt}')
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else root/'4_latent_1_outputs'
    meta=base.prepare_table(source,args.target); initial=len(meta)
    meta=meta.loc[meta.SMILES.notna() & meta.SMILES.astype(str).str.strip().ne('')].reset_index(drop=True)
    items=meta.Item.to_numpy(dtype=int); ids=np.unique(items); raw_y=meta[base.TARGETS[args.target]].to_numpy(float)
    if not np.isfinite(raw_y).all() or (raw_y<=0).any():raise ValueError('Targets must be positive and finite')
    y=np.log10(raw_y); item_y=mean_by(y[:,None],items,ids).ravel(); counts=np.array([np.sum(items==i) for i in ids])
    var_y=np.array([np.ptp(y[items==i]) for i in ids]);
    if np.any(var_y>1e-10):raise ValueError('Unexpected within-Item target differences; Item-level aggregation policy requires review.')
    item_smiles=[]
    for i in ids:
        sm=meta.loc[meta.Item==i,'SMILES'].astype(str).str.strip().unique()
        if len(sm)!=1:raise ValueError(f'Item {i} has inconsistent SMILES')
        item_smiles.append(sm[0])
    item_smiles=np.asarray(item_smiles); split_ids=item_smiles if args.group_by=='smiles' else ids
    if len(np.unique(split_ids))<max(args.folds,3):raise ValueError('Insufficient independent split groups')
    if np.var(item_y)==0:raise ValueError('Constant target across Items; property probing not identifiable')
    raw=read_spectra(source,meta); z,teacher=base.tensor_embeddings(root,meta,ckpt,args.device,args.batch_size,args.attachment_mode);z=np.asarray(z,float)
    if z.ndim!=2 or len(z)!=len(meta) or not np.isfinite(z).all():raise ValueError('Invalid structural embeddings')
    desc=descriptive(raw,z,items,ids,y);xy=desc.pop('plot_xy')
    runs,folds,oof=run_cv(raw,z,items,ids,item_y,split_ids,args)
    summary={k:{m:stats([r['metrics'][k][m] for r in runs]) for m in ['R2','MAE','RMSE']} for k in MODELS}
    report={'stage':'4_latent_1_information_audit','target':args.target,'target_transform':'log10','source':str(source),'checkpoint':str(ckpt),'parameters':vars(args),'seeds':args.seeds,'n_spectra':len(meta),'n_items':len(ids),'n_removed_missing_smiles':initial-len(meta),'n_unique_literal_smiles':len(np.unique(item_smiles)),
        'n_items_with_multiple_spectra':int(np.sum(counts>1)),'n_items_with_within_target_variation':int(np.sum(var_y>1e-10)),
        'items':[{'Item':int(i),'n_spectra':int(n),'log10_target':float(t),'within_target_range':float(v),'SMILES':s} for i,n,t,v,s in zip(ids,counts,item_y,var_y,item_smiles)],
        'encoder_audit':teacher,'descriptive':desc,'runs':runs,'summary':summary,'folds':folds,'oof_item_order':ids.tolist(),'oof_predictions':oof,
        'mapping_Q2_summary':stats([r['mapping_Q2'] for r in runs]),'shuffled_mapping_Q2_summary':stats([r['shuffled_mapping_Q2'] for r in runs]),'residual_Q2_summary':stats([r['target_residual_Q2'] for r in runs]),'delta_R2_joint_vs_structure':stats([r['delta_R2_joint_vs_structure'] for r in runs]),
        'protocol':'Equal-weight Item-level prediction from all FTIR replicates per Item. Repeated randomized group folds. All prediction-side resampling grids, PCA, scaling and fits use outer training only; inner group cross-fitting constructs training mapping and property residuals. Descriptive plots separately fit full data and never enter CV. Fixed hyperparameters; no model tuning.',
        'warnings':['Bath target is Item-level and shared by replicate spectra. No within-Item target variation is available, so state-specific spectral-property effects cannot be established.',
        'Spectral residual means unexplained by this particular Ridge map and structural embedding, not uniquely identifiable physical information or mutual information.',
        'FTIR centroid uses all available spectra for the held-out Item, so this is a measured-FTIR batch prediction task, NOT polymer-only inference or single-spectrum deployment.',
        'Literal SMILES grouping prevents exact-string leakage only; canonical chemical equivalence and Stage1 pretraining overlap are not audited. Bath SMILES may be proxies for WPSMILES.',
        'Fold-local PC bases differ; component-rank Q2 pools error by ordered rank, not by identical spectral direction. Raw covariance ranks depend on feature scale and sampling.',
        'Nearest-neighbor interpolation uses constant edge extrapolation; see extrapolated fractions. No baseline correction or spectral normalization added.',
        'No alignment is trained in this stage. Evidence of suppression requires an alignment-strength intervention in Stage 4_latent_2.',
        'Seed SD is split sensitivity, not independent confidence intervals. Comparisons with previous row-level CatBoost scores are not direct.'],
        'environment':{'python':platform.python_version(),'numpy':np.__version__}}
    out.mkdir(parents=True,exist_ok=True);stem=f'4_latent_1_{args.target.lower()}_information_audit'; png=out/(stem+'.png'); js=out/(stem+'.json')
    plot(png,report,xy,items,ids,item_y)
    js.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False,default=lambda o:o.tolist() if isinstance(o,np.ndarray) else o.item() if isinstance(o,np.generic) else str(o)),encoding='utf-8')
    print(json.dumps({'png':str(png),'json':str(js),'R2':{k:v['R2']['mean'] for k,v in summary.items()},'mapping_Q2':report['mapping_Q2_summary'],'residual_Q2':report['residual_Q2_summary']},indent=2))

if __name__=='__main__': main()
