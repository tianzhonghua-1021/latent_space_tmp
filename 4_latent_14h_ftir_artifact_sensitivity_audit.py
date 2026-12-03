#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""14h | FTIR artifact sensitivity under matched unseen-polymer CV.
Run alongside 13b, 14e, 14f. Uses 14g or 14f JSON as a strict fold manifest.
Mask before PCA and before normalization of the retained statistics channel.
No external test labels for preprocessing, fitting or parameter selection.
All arms are predeclared sensitivity tests, not independently selected models.
Outputs one PNG + one compact JSON. --self-test uses synthetic data only.
"""
from __future__ import annotations
import argparse, json, tempfile
from pathlib import Path
from collections import defaultdict
import importlib.util
import numpy as np
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

NAME='4_latent_14h_ftir_artifact_sensitivity_audit'
COL={'CatBoost':'#4779a9','Direct Ridge':'#8b79a9','Ridge ensemble':'#9a9fa5','Residual Ridge':'#308e85'}
METHODS=list(COL)
MODES={'raw':'Raw','mask_narrow':'Mask 2300–2400','mask_broad':'Mask 2200–2500','mask_high':'Mask 3600–4000','mask_combined':'Combined mask','sham_mask':'Sham 2500–2600','stats_narrow':'Stats-only narrow','stats_broad':'Stats-only broad','detrend':'Quadratic detrend','sg_derivative':'SG first derivative'}
MASKS={'mask_narrow':[(2300,2400)],'mask_broad':[(2200,2500)],'mask_high':[(3600,4000)],'mask_combined':[(2200,2500),(3600,4000)],'sham_mask':[(2500,2600)],'stats_narrow':[(2300,2400)],'stats_broad':[(2200,2500)]}

def load(path):
    if not path.is_file():raise FileNotFoundError(path)
    s=importlib.util.spec_from_file_location('latent14h_ref',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def args():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('input-dir','reference-script','reference-14e','reference-14f','manifest','out-dir'):p.add_argument('--'+n)
    p.add_argument('--target',choices=['CO2','H2','He','N2','O2','CH4'],default='CO2')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--iterations',type=int,default=400);p.add_argument('--depth',type=int,default=6);p.add_argument('--learning-rate',type=float,default=.05);p.add_argument('--l2',type=float,default=5.);p.add_argument('--threads',type=int,default=4);p.add_argument('--ridge-alpha',type=float,default=10.);p.add_argument('--bootstrap',type=int,default=1000);p.add_argument('--low-threshold',type=float,default=-2.);p.add_argument('--sg-width',type=float,default=100.,help='approximate SG window width in cm^-1');p.add_argument('--modes',nargs='+',choices=list(MODES),default=list(MODES));p.add_argument('--self-test',action='store_true');p.add_argument('--allow-no-manifest',action='store_true',help='explicit opt-in for a new unverified cohort/split')
    a=p.parse_args()
    if min(a.outer_folds,a.inner_folds)<2 or min(a.iterations,a.ftir_dim,a.threads)<1 or a.ridge_alpha<=0 or a.sg_width<=0 or a.bootstrap<0 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid CV/model settings')
    a.modes=list(dict.fromkeys(['raw']+a.modes));return a

def retain(grid,intervals):
    k=np.ones(len(grid),dtype=bool)
    for lo,hi in intervals:k &= ~((grid>=lo)&(grid<hi))
    return k

def channels(X,grid,mode,ref,bands,sg_width):
    # Row-local operations only. For mask modes, remove points (not zero fill).
    k=retain(grid,MASKS.get(mode,[]));meta={'mask_ranges':MASKS.get(mode,[]),'n_masked':int((~k).sum())}
    if mode=='detrend':
        t=(grid-grid.mean())/max(np.ptp(grid),1e-12);A=np.column_stack([np.ones(len(t)),t,t*t]);V=X-(X@np.linalg.pinv(A).T)@A.T;meta['polynomial_order']=2
    elif mode=='sg_derivative':
        spacing=float(np.median(np.abs(np.diff(grid))))
        if not np.allclose(np.abs(np.diff(grid)),spacing,rtol=.01,atol=.01):raise ValueError('SG derivative requires approximately uniform grid')
        w=max(5,int(round(sg_width/spacing)));w+=1-w%2;w=min(w,len(grid) if len(grid)%2 else len(grid)-1)
        V=savgol_filter(X,w,3,deriv=1,delta=float(np.median(np.diff(grid))),axis=1,mode='interp');meta.update({'sg_points':w,'sg_order':3,'sg_width_actual_cm_inverse':(w-1)*spacing})
    else:V=X
    # stats-only masking deliberately retains original raw PCA pathway.
    pca_X=V if mode.startswith('stats_') else V[:,k]
    stats_X=ref.row_zscore(V[:,k]);g=grid[k];stats=[];names=[]
    for lo,hi in bands:
        m=(g>=lo)&(g<hi)
        if m.sum()>=2:
            stats.extend([stats_X[:,m].mean(1),stats_X[:,m].std(1)]);names.extend([f'{lo}-{hi} mean',f'{lo}-{hi} std'])
    if not stats:raise ValueError('No retained spectral windows')
    meta.update({'pca_grid_points':pca_X.shape[1],'stats_grid_points':len(g),'stats_features':names})
    return pca_X,np.column_stack(stats),meta

def plot(report,y,ids,avg,out):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85})
    modes=report['parameters']['modes'];lab=[MODES[m] for m in modes];summ=report['summary'];q=np.arange(len(modes));fig,axs=plt.subplots(3,2,figsize=(12,16),layout='constrained');ax=axs.ravel()
    mat=np.array([[summ[m][v]['mean_R2'] for v in METHODS] for m in modes]);im=ax[0].imshow(mat,aspect='auto',cmap='viridis');ax[0].set_xticks(range(4),['CatBoost','Direct\nRidge','Ridge\nensemble','Residual\nRidge']);ax[0].set_yticks(q,lab)
    for i in range(len(modes)):
        for j in range(4):ax[0].text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',color='white' if mat[i,j]<(mat.min()+mat.max())/2 else 'black',fontsize=8)
    fig.colorbar(im,ax=ax[0],shrink=.65,label='Mean polymer R²');ax[0].set_title('A | Matched CV performance',loc='left')
    for j,v in enumerate(['CatBoost','Ridge ensemble','Residual Ridge']):ax[1].barh(q+(j-1)*.23,[summ[m][v]['delta_R2_vs_raw_mean'] for m in modes],height=.21,color=COL[v],label=v)
    ax[1].set_yticks(q,lab);ax[1].invert_yaxis();ax[1].axvline(0,c='#999999',ls='--');ax[1].set_xlabel('Mean paired ΔR² vs raw, same learner');ax[1].legend(fontsize=8);ax[1].set_title('B | Preprocessing sensitivity',loc='left')
    k='Residual Ridge';v=np.array([summ[m][k]['delta_R2_vs_raw_by_seed'] for m in modes]);limit=max(.01,np.max(np.abs(v)));im=ax[2].imshow(v,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit);ax[2].set_xticks(range(len(report['parameters']['seeds'])),report['parameters']['seeds']);ax[2].set_yticks(q,lab)
    for i in range(len(modes)):
        for j in range(v.shape[1]):ax[2].text(j,i,f'{v[i,j]:+.02f}',ha='center',va='center',fontsize=8,color='white' if abs(v[i,j])>.6*limit else '#263238')
    fig.colorbar(im,ax=ax[2],shrink=.65,label='ΔR² vs raw');ax[2].set_title('C | Residual sensitivity across seeds',loc='left')
    raw=avg['raw'][k];low=y<report['parameters']['low_threshold'];sub=['low_P','other'];
    for j,s in enumerate(sub):
        vals=[summ[m][k]['subgroup_delta_MSE_vs_raw'][s] for m in modes];ax[3].barh(q+(j-.5)*.32,[np.nan if z is None else z for z in vals],height=.30,label=f'{s} (n={int((low if j==0 else ~low).sum())})',color=['#c57d57','#308e85'][j])
    ax[3].set_yticks(q,lab);ax[3].invert_yaxis();ax[3].axvline(0,c='#999999',ls='--');ax[3].set_xlabel('Mean squared-error gain vs raw residual');ax[3].legend(fontsize=8);ax[3].set_title('D | Low-P vs other polymers',loc='left')
    focus=[i for i,g in enumerate(ids) if g in ('159','193','107','160')];focus=list(np.argsort(y)[:4]) if report['parameters']['self_test'] else (focus or list(np.argsort(y)[:4]));focus=sorted(focus,key=lambda i:y[i]);
    for j,i in enumerate(focus):ax[4].plot(q,[avg[m][k][i] for m in modes],marker='o',ms=4,label=f'Item {ids[i]}');ax[4].axhline(y[i],ls=':',lw=.85,c=ax[4].lines[-1].get_color(),alpha=.6)
    ax[4].set_xticks(q,lab,rotation=50,ha='right',fontsize=8);ax[4].set_ylabel('Predicted log₁₀ P (dotted: actual)');ax[4].legend(fontsize=8);ax[4].set_title('E | Low-P prediction trajectories',loc='left')
    selected=[m for m in ('raw','mask_narrow','mask_broad') if m in modes];colors=['#4779a9','#308e85','#c57d57'];allv=[y]
    for m,c in zip(selected,colors):p=avg[m][k];allv.append(p);ax[5].scatter(y,p,s=15,alpha=.58,c=c,label=MODES[m])
    lo=min(np.min(z) for z in allv)-.1;hi=max(np.max(z) for z in allv)+.1;ax[5].plot([lo,hi],[lo,hi],'--',c='#999999');ax[5].set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Observed log₁₀ P',ylabel='Predicted log₁₀ P');ax[5].set_aspect('equal',adjustable='box');ax[5].legend(fontsize=8);ax[5].set_title('F | OOF predictions after CO₂ masking',loc='left')
    for x in ax:
        x.set_box_aspect(1);x.set_axisbelow(True)
        if x not in (ax[0],ax[2]):x.grid(alpha=.12)
    fig.suptitle(f'4_latent_14h | FTIR artifact sensitivity | {report["target"]} | {len(y)} polymers\nMatched polymer-disjoint CV; fixed λ=0.5; exploratory contrasts',fontsize=13,fontweight='bold');fig.savefig(out,dpi=210,bbox_inches='tight',pad_inches=.15);plt.close(fig)

def main():
    a=args();root=Path(__file__).resolve().parent;f=load(Path(a.reference_14f).resolve() if a.reference_14f else root/'4_latent_14f_residual_learnability_audit.py');e=f.load_module(Path(a.reference_14e).resolve() if a.reference_14e else root/'4_latent_14e_virtual_descriptor_discovery.py');ref,refpath=e.import_reference(root,a.reference_script)
    tmp=None
    if a.self_test:
        tmp=tempfile.TemporaryDirectory();a.input_dir=str(ref.synth_source(Path(tmp.name)));a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.ftir_dim=10;a.iterations=15;a.bootstrap=50;a.manifest=None
    out=Path(a.out_dir).resolve() if a.out_dir else root/('14h_synthetic_outputs' if a.self_test else '4_latent_14h_outputs');out.mkdir(parents=True,exist_ok=True)
    base=ref.locate_source(root,a.input_dir);meta,link,_=ref.cohort(base,a.target);X,grid=ref.read_spectra(base,link,meta);y=np.log10(meta[ref.TARGETS[a.target]].to_numpy(float));groups=np.array([ref.group_id_string(g) for g in meta.Item]);ids,inv,cnt,yp=e.group_pool(y,groups);assert np.max(np.abs(y-yp[inv]))<1e-9
    prov={'13b_SHA256':ref.file_hash(refpath),'Dataset_SHA256':ref.file_hash(base/'data/bath1709/Dataset.csv'),'graphs_SHA256':ref.file_hash(base/'data/bath1709/graphs.csv')}
    candidates=[root/'4_latent_14g_outputs'/'4_latent_14g_residual_chemical_interpretation.json',root/'4_latent_14f_outputs'/'4_latent_14f_residual_learnability_audit.json'];mp=Path(a.manifest).resolve() if a.manifest else next((p for p in candidates if p.is_file()),None)
    if a.self_test:mp=None
    if mp is None and not (a.self_test or a.allow_no_manifest):raise FileNotFoundError('14g/14f manifest not found; supply --manifest or explicitly --allow-no-manifest')
    manifest=json.loads(mp.read_text(encoding='utf-8')) if mp else None;mf={}
    if manifest:
        if manifest['target']!=a.target:raise ValueError('Manifest target mismatch')
        for key,val in prov.items():
            if manifest.get('provenance',{}).get(key)!=val:raise ValueError('Manifest provenance mismatch: '+key)
        recs=manifest.get('folds',manifest.get('outer_folds',[]));mf={(z['seed'],z['fold']):sorted(z['test_items']) for z in recs}
        if not mf:raise ValueError('Manifest missing fold IDs')
        oldp=manifest.get('parameters',{})
        for key in ('outer_folds','inner_folds','ftir_dim','iterations','depth','learning_rate','l2','ridge_alpha'):
            if key in oldp and oldp[key]!=getattr(a,key):raise ValueError('Manifest parameter mismatch: '+key)
        if oldp.get('preprocess','raw')!='raw':raise ValueError('Expected raw FTIR manifest')
    prepared={m:channels(X,grid,m,ref,e.BANDS,a.sg_width) for m in a.modes};allp={m:defaultdict(list) for m in a.modes};records=[];per_seed=[]
    for seed in tqdm(a.seeds,desc='Outer seeds'):
        pred={m:{v:np.full(len(ids),np.nan) for v in METHODS} for m in a.modes};cov=np.zeros(len(ids),int)
        for fold,(tr,te) in enumerate(ref.cv_splits(groups,seed,a.outer_folds,'polymer_group')):
            tr=np.asarray(tr);te=np.asarray(te);assert not set(groups[tr])&set(groups[te]);ins=seed*101+17*fold+71;fs=seed+1001*fold
            ti,tinv,tc,ty=e.group_pool(y[tr],groups[tr]);vi,vinv,vc,vy=e.group_pool(y[te],groups[te]);pos=np.searchsorted(ids,vi);cov[pos]+=1
            if mf and mf.get((seed,fold))!=sorted(vi.tolist()):raise ValueError(f'Manifest mismatch seed={seed} fold={fold}')
            rec={'seed':seed,'fold':fold,'test_items':vi.tolist(),'metrics':{}};cache={}
            for mode in a.modes:
                V,stats,_=prepared[mode];pkey='raw' if mode.startswith('stats_') else mode
                if pkey not in cache:
                    Ztr,Zte,k=ref.embed_fold(V[tr],V[te],a.ftir_dim,fs);assert k==a.ftir_dim
                    bv=e.pooled_predictions(e.predict_cat(a,Ztr,Zte,y[tr],fs),vinv,vc);inner=np.full(len(tr),np.nan);seen=np.zeros(len(tr),int)
                    for j,(it,iv) in enumerate(ref.cv_splits(groups[tr],ins,a.inner_folds,'polymer_group')):
                        assert not set(groups[tr[it]])&set(groups[tr[iv]]);iseed=ins+j*1093;A,B,k=ref.embed_fold(V[tr[it]],V[tr[iv]],a.ftir_dim,iseed);assert k==a.ftir_dim;inner[iv]=e.predict_cat(a,A,B,y[tr[it]],iseed);seen[iv]+=1
                    assert np.isfinite(inner).all() and np.all(seen==1);bt=e.pooled_predictions(inner,tinv,tc);cache[pkey]=(Ztr,Zte,bt,bv)
                Ztr,Zte,bt,bv=cache[pkey];P,Q=f.transform(bt[:,None],bv[:,None]);F,G=f.transform(f.pool_matrix(np.c_[Ztr,stats[tr]],tinv,tc),f.pool_matrix(np.c_[Zte,stats[te]],vinv,vc));direct=f.fit_residual(a,'ridge',F,G,ty,fs);r=f.fit_residual(a,'ridge',np.c_[P,F],np.c_[Q,G],ty-bt,fs);values={'CatBoost':bv,'Direct Ridge':direct,'Ridge ensemble':.5*(bv+direct),'Residual Ridge':bv+.5*r}
                rec['metrics'][mode]={v:f.met(vy,p) for v,p in values.items()}
                for v,p in values.items():pred[mode][v][pos]=p
            records.append(rec)
        assert np.all(cov==1);sc={m:{v:f.met(yp,p) for v,p in d.items()} for m,d in pred.items()};per_seed.append({'seed':seed,'metrics':sc})
        for m,d in pred.items():
            for v,p in d.items():assert np.isfinite(p).all();allp[m][v].append(p)
        print(f'[14h] seed {seed}: raw CatBoost={sc["raw"]["CatBoost"]["R2"]:.6f}, raw residual={sc["raw"]["Residual Ridge"]["R2"]:.6f}')
    avg={m:{v:np.mean(p,axis=0) for v,p in d.items()} for m,d in allp.items()};low=yp<a.low_threshold;summary={}
    for m in a.modes:
        summary[m]={}
        for v in METHODS:
            p=avg[m][v];b=avg['raw'][v];gain=(yp-b)**2-(yp-p)**2;d=[s['metrics'][m][v]['R2']-s['metrics']['raw'][v]['R2'] for s in per_seed];g=[s['metrics'][m][v]['R2']-s['metrics'][m]['CatBoost']['R2'] for s in per_seed]
            summary[m][v]={'mean_R2':np.mean([s['metrics'][m][v]['R2'] for s in per_seed]),'ensemble_OOF':f.met(yp,p),'delta_R2_vs_raw_mean':np.mean(d),'delta_R2_vs_raw_by_seed':d,'positive_seed_count_vs_raw':sum(x>0 for x in d),'delta_R2_vs_same_preprocess_CatBoost_mean':np.mean(g),'bootstrap_delta_R2_vs_raw_CI95':f.bootstrap(yp,b,p,a.bootstrap,seed=20261408),'subgroup_delta_MSE_vs_raw':{'low_P':np.mean(gain[low]) if low.any() else None,'other':np.mean(gain[~low]) if (~low).any() else None},'n_improved_vs_raw':int((gain>0).sum())}
    # Reproduce raw arms at matched seeds before accepting a comparison. Allow small numerical differences only.
    if manifest:
        names={'CatBoost':'baseline','Residual Ridge':'FTIR residual Ridge' if 'folds' in manifest else 'FTIR/ridge@0.5','Direct Ridge':'FTIR direct Ridge','Ridge ensemble':'FTIR Ridge ensemble'};old={z['seed']:z['metrics'] for z in manifest['per_seed']}
        for s in per_seed:
            for v,k in names.items():
                if k in old[s['seed']]:
                    delta=abs(s['metrics']['raw'][v]['R2']-old[s['seed']][k]['R2'])
                    if delta>5e-5:raise ValueError(f'Raw control not reproduced: {v}, seed {s["seed"]}, |delta|={delta:.6g}')
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'cohort':{'n_polymers':len(ids),'n_spectra':len(y),'n_low_P':int(low.sum())},'provenance':{**prov,'manifest_path':str(mp) if mp else None,'manifest_checked':bool(manifest),'raw_control_checked':bool(manifest)},'preprocessing':{m:prepared[m][2] for m in a.modes},'summary':summary,'per_seed':per_seed,'folds':records,'polymer_predictions':[{'Item':g,'actual':yp[i],'predictions':{m:{v:avg[m][v][i] for v in METHODS} for m in a.modes}} for i,g in enumerate(ids)],'caveats':['Mask sensitivity does not identify atmospheric versus intrinsic absorption. Sham mask is adjacent, equal nominal width, not guaranteed chemically inert.','Polynomial detrending and derivative are sensitivity transformations, not validated instrument corrections.','Masked statistics are renormalized using retained points; stats-only leaves raw PCA intact.','PCA and scalers fit only within relevant training fold; lambda fixed at 0.5.','Bootstrap on paired seed-averaged polymer OOF predictions, no refitting or multiplicity adjustment. Low-P subgroup defined using labels only for posthoc reporting.','All arms exploratory on same dataset; no independent best-arm performance claim.']}
    payload=json.dumps(e.clean_json(report),ensure_ascii=False,separators=(',',':'),allow_nan=False);assert len(payload.encode())<10_000_000
    plot(report,yp,ids,avg,out/f'{NAME}.png');(out/f'{NAME}.json').write_text(payload,encoding='utf-8');print('[14h] outputs:',out)
    if a.self_test:print('[14h] SELF-TEST PASSED (synthetic only)')
if __name__=='__main__':main()
