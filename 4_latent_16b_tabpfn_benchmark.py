#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4_latent_16b | TabPFN for unseen-polymer permeability prediction.
Run next to 4_latent_16a_pairwise_difference_regression.py in polybench2026.
Reuses the exact 16a data, feature preprocessing, group splits and classical
baseline recipe. No PADRE training, no encoder fine-tuning, no oracle latents.
Requires tabpfn==10.2.0 for the default (v3.5) model. Local inference only.
--self-test uses a clearly labelled Ridge stand-in; --self-test --real-tabpfn
uses the actual installed TabPFN and synthetic data instead.
Outputs one 600-dpi PNG and one JSON (<10 MB).
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, importlib.metadata, json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

NAME='4_latent_16b_tabpfn_benchmark'
BASE='Historical FTIR ensemble'
DIRECT='Nested/direct'
PFN='Nested/TabPFN'
BLEND='Nested/Blend'
MODELS=('Ridge','GP','CatBoost')
COL={'Ridge':'#4779a9','GP':'#8b79a9','CatBoost':'#c57d57','TabPFN':'#308e85','Blend':'#6498a4','hist':'#969ca4'}

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2','H2','He','N2','O2','CH4'],default='CO2')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--iterations',type=int,default=400);p.add_argument('--depth',type=int,default=6);p.add_argument('--learning-rate',type=float,default=.05);p.add_argument('--l2',type=float,default=5.)
    p.add_argument('--pair-iterations',type=int,default=200,help='16a direct CatBoost iterations (no pairs in 16b)');p.add_argument('--pair-depth',type=int,default=4,help='16a direct CatBoost depth')
    p.add_argument('--ridge-alpha',type=float,default=10.);p.add_argument('--low-threshold',type=float,default=-2.)
    p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw')
    for k in ['input-dir','reference-script','reference-14e','reference-14f','reference-16a','manifest','out-dir','checkpoint']:
        p.add_argument('--'+k)
    p.add_argument('--encoder-mode',choices=['off','auto','require'],default='require')
    g=p.add_mutually_exclusive_group();g.add_argument('--embedding-npz');g.add_argument('--polymer-embeddings')
    p.add_argument('--embedding-prefix',default='emb_');p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--allow-no-manifest',action='store_true')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--n-estimators',type=int,default=4)
    p.add_argument('--tabpfn-model-path',help='Explicit local checkpoint; otherwise pinned library default v3.5')
    p.add_argument('--self-test',action='store_true');p.add_argument('--real-tabpfn',action='store_true',help='Use real TabPFN even in synthetic self-test')
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or min(a.outer_folds,a.inner_folds)<2 or min(a.threads,a.ftir_dim,a.polymer_dim,a.bootstrap,a.iterations,a.pair_iterations,a.pair_depth,a.n_estimators)<1 or a.ridge_alpha<=0:p.error('Invalid configuration')
    if a.self_test:a.seeds=[40];a.outer_folds=3;a.inner_folds=2;a.ftir_dim=8;a.polymer_dim=6;a.iterations=15;a.pair_iterations=12;a.bootstrap=100;a.n_estimators=1
    return a

def load_ref(a,root):
    path=Path(a.reference_16a).resolve() if a.reference_16a else root/'4_latent_16a_pairwise_difference_regression.py'
    if not path.is_file():raise FileNotFoundError(f'Keep the original 16a script beside 16b: {path}')
    spec=importlib.util.spec_from_file_location('stage16b_ref16a',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m,path

class PFNModel:
    def __init__(self,a):
        self.a=a;self.mock=a.self_test and not a.real_tabpfn
        if self.mock:
            self.info={'backend':'Ridge stand-in, NOT TabPFN','synthetic_only':True};return
        try:
            import torch
            from tabpfn import TabPFNRegressor
        except ImportError as exc:raise ImportError('Install with python -m pip install "tabpfn==10.2.0"') from exc
        version=importlib.metadata.version('tabpfn')
        if version!='10.2.0':raise RuntimeError(f'Expected tabpfn==10.2.0, got {version}. Pin the package for reproducibility.')
        torch.set_num_threads(a.threads)
        self.cls=TabPFNRegressor
        self.device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
        if self.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but torch.cuda.is_available() is False; use --device cpu')
        modelpath=Path(a.tabpfn_model_path).expanduser().resolve() if a.tabpfn_model_path else None
        if modelpath and not modelpath.is_file():raise FileNotFoundError(modelpath)
        self.modelpath=modelpath
        self.info={'backend':'local TabPFNRegressor','tabpfn_version':version,'torch_version':str(torch.__version__),'device':self.device,'n_estimators':a.n_estimators,'checkpoint':str(modelpath) if modelpath else 'library default (v3.5, tabpfn 10.2.0)','checkpoint_sha256':None,'gpu':torch.cuda.get_device_name(0) if self.device=='cuda' else None}
        if modelpath:
            h=hashlib.sha256()
            with modelpath.open('rb') as f:
                for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
            self.info['checkpoint_sha256']=h.hexdigest()
    def predict(self,A,B,y,seed):
        if self.mock:return Ridge(alpha=2.).fit(A,y).predict(B)
        kw=dict(device=self.device,n_estimators=self.a.n_estimators,random_state=int(seed))
        if self.modelpath:kw['model_path']=str(self.modelpath)
        model=self.cls(**kw)
        p=np.asarray(model.fit(np.asarray(A,np.float32),np.asarray(y,float)).predict(np.asarray(B,np.float32)),float).reshape(-1)
        if p.shape!=(len(B),) or not np.isfinite(p).all():raise RuntimeError('TabPFN returned invalid predictions')
        return p

def direct(ref,A,B,y,a,seed):
    return {'Ridge':Ridge(alpha=a.ridge_alpha).fit(A,y).predict(B),'GP':ref.gp(A,B,y),'CatBoost':ref.cat(a,seed).fit(A,y).predict(B)}

def validate_split(tr,te,subset):
    if np.intersect1d(tr,te).size or not np.array_equal(np.sort(np.r_[tr,te]),np.sort(subset)) or len(np.unique(tr))!=len(tr) or len(np.unique(te))!=len(te):raise AssertionError('Invalid train/test group partition')

def run(ref,d,a,backend):
    ids,y=d['ids'],d['y'];views=['FTIR','RDKit','Fusion']+(['Polymer','All'] if d['S'] is not None else [])
    keys=['Historical CatBoost',BASE]+[f'{v}/{m}' for v in views for m in (*MODELS,'TabPFN','Blend')]+[DIRECT,PFN,BLEND,'Historical+TabPFN']
    P={k:np.full((len(a.seeds),len(y)),np.nan) for k in keys};records=[]
    mf={(int(r['seed']),int(r['fold'])):r['test_items'] for r in d['manifest']['outer_folds']} if d['manifest'] else None
    allidx=np.arange(len(y))
    for si,seed in enumerate(a.seeds):
        coverage=np.zeros(len(y),int)
        for fold,(tr,te) in enumerate(ref.folds(d,seed,a.outer_folds)):
            print(f'[16b] seed {seed} | fold {fold+1}/{a.outer_folds} | train {len(tr)} test {len(te)}',flush=True)
            validate_split(tr,te,allidx);coverage[te]+=1
            if mf is not None and sorted(map(str,mf.get((seed,fold),[])))!=sorted(ids[te].tolist()):raise ValueError(f'14f fold mismatch {seed}/{fold}')
            fs=seed+1001*fold;inner_seed=seed*101+17*fold+71
            losses={v:{m:0. for m in (*MODELS,'TabPFN')} for v in views};icov=np.zeros(len(y),int)
            for j,(it,iv) in enumerate(ref.folds(d,inner_seed,a.inner_folds,tr)):
                validate_split(it,iv,tr);icov[iv]+=1
                blocks,_=ref.features(d,it,iv,a,inner_seed+j*1093)
                for v,(A,B) in blocks.items():
                    q=direct(ref,A,B,y[it],a,fs+j+1);q['TabPFN']=backend.predict(A,B,y[it],fs+j+1)
                    for m,p in q.items():losses[v][m]+=float(np.sum((y[iv]-p)**2))
            if not np.all(icov[tr]==1) or np.any(icov[te]):raise AssertionError('Invalid inner OOF coverage')
            dv,dm=min(((v,m) for v in views for m in MODELS),key=lambda z:losses[z[0]][z[1]])
            pv=min(views,key=lambda v:losses[v]['TabPFN'])
            best_direct={v:min(MODELS,key=lambda m:losses[v][m]) for v in views}
            blocks,rs=ref.features(d,tr,te,a,fs);rt,rv,zt,zv=rs;yr=y[d['inv'][rt]]
            if d['e'] is not None:hist=d['e'].predict_cat(a,zt.astype(np.float32),zv.astype(np.float32),yr,fs)
            else:
                from catboost import CatBoostRegressor
                hist=CatBoostRegressor(iterations=a.iterations,depth=a.depth,learning_rate=a.learning_rate,l2_leaf_reg=a.l2,thread_count=a.threads,random_seed=fs,verbose=False,allow_writing_files=False).fit(zt,yr).predict(zv)
            P['Historical CatBoost'][si,te]=ref.ordered_pool(hist,d['inv'][rv],te)
            for v,(A,B) in blocks.items():
                q=direct(ref,A,B,y[tr],a,fs);q['TabPFN']=backend.predict(A,B,y[tr],fs);q['Blend']=.5*(q['TabPFN']+q[best_direct[v]])
                for m,p in q.items():P[f'{v}/{m}'][si,te]=p
            P[BASE][si,te]=.5*(P['Historical CatBoost'][si,te]+P['FTIR/Ridge'][si,te]);P[DIRECT][si,te]=P[f'{dv}/{dm}'][si,te];P[PFN][si,te]=P[f'{pv}/TabPFN'][si,te];P[BLEND][si,te]=.5*(P[DIRECT][si,te]+P[PFN][si,te]);P['Historical+TabPFN'][si,te]=.5*(P[BASE][si,te]+P[PFN][si,te])
            records.append({'seed':seed,'fold':fold,'train_items':ids[tr].tolist(),'test_items':ids[te].tolist(),'selected_direct':[dv,dm],'selected_tabpfn_view':pv,'selected_direct_by_view':best_direct,'inner_SSE':losses,'metrics':{k:ref.metrics(y[te],P[k][si,te]) for k in keys}})
        if not np.all(coverage==1) or any(not np.isfinite(p[si]).all() for p in P.values()):raise AssertionError('Incomplete OOF')
        print(f'[16b] seed {seed}: '+ ' | '.join(f'{k} {ref.metrics(y,P[k][si])["R2"]:.4f}' for k in [BASE,DIRECT,PFN,BLEND,'Historical+TabPFN']),flush=True)
    return views,P,records

def summarize(ref,y,P,a):
    rng=np.random.default_rng(1602);ix=rng.integers(len(y),size=(a.bootstrap,len(y)));vv=np.var(y[ix],axis=1);ok=vv>1e-12;low=y<a.low_threshold
    if not ok.any() or np.var(y)<=1e-12:raise ValueError('Target variance too small')
    def compare(p,b):
        diff=np.mean((b-y)**2-(p-y)**2,axis=0);q=diff[ix].mean(1)[ok]/vv[ok]
        return {'delta_R2':float(diff.mean()/np.var(y)),'CI95':np.quantile(q,[.025,.975]).tolist(),'positive_seeds':int(np.sum(np.mean((b-y)**2-(p-y)**2,axis=1)>0))}
    summary={}
    for k,p in P.items():
        per=[ref.metrics(y,q) for q in p];diff=np.mean((P[BASE]-y)**2-(p-y)**2,axis=0)
        matched={m:compare(p,P[f'{k.split("/")[0]}/{m}']) for m in MODELS} if k.endswith('/TabPFN') and not k.startswith('Nested/') else ({DIRECT:compare(p,P[DIRECT])} if k in (PFN,BLEND) else None)
        summary[k]={'mean_R2':float(np.mean([r['R2'] for r in per])),'mean_RMSE':float(np.mean([r['RMSE'] for r in per])),'mean_MAE':float(np.mean([r['MAE'] for r in per])),'per_seed':per,'vs_historical':compare(p,P[BASE]),'matched_direct_comparisons':matched,'mean_prediction_ensemble':ref.metrics(y,p.mean(0)),'mean_MSE_low':float(np.mean((p[:,low]-y[low])**2)) if low.any() else None,'mean_MSE_other':float(np.mean((p[:,~low]-y[~low])**2)) if (~low).any() else None,'gain_vs_historical_by_polymer':diff}
    return summary

def plot(report,d,P,path):
    y=d['y'];views=report['views'];s=report['summary'];rec=report['outer_folds'];x=np.arange(len(views))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9,'axes.titleweight':'semibold','legend.frameon':False,'savefig.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(13.5,13),layout='constrained');ax=axs.ravel();w=.19
    for j,m in enumerate((*MODELS,'TabPFN')):ax[0].bar(x+(j-1.5)*w,[s[f'{v}/{m}']['mean_R2'] for v in views],w,label=m,color=COL[m])
    ax[0].axhline(s[BASE]['mean_R2'],color='.35',ls='--',lw=1,label='Historical');ax[0].set(xticks=x,xticklabels=views,ylabel='Mean seed OOF R²',title='a | Same-view benchmark');ax[0].legend(fontsize=7,ncol=2)
    for j,m in enumerate(('TabPFN','Blend')):ax[1].bar(x+(j-.5)*.32,[s[f'{v}/{m}']['mean_R2'] for v in views],.32,label=m,color=COL[m])
    ax[1].axhline(s[BASE]['mean_R2'],color='.35',ls='--',lw=1);ax[1].set(xticks=x,xticklabels=views,ylabel='Mean seed OOF R²',title='b | Fixed-view ensembles');ax[1].legend(fontsize=8)
    names=[BASE,DIRECT,PFN,BLEND,'Historical+TabPFN'];labels=['Historical','Direct','TabPFN','Direct+\nTabPFN','Historical+\nTabPFN'];colors=[COL['hist'],COL['Ridge'],COL['TabPFN'],COL['Blend'],COL['GP']]
    ax[2].bar(range(len(names)),[s[k]['mean_R2'] for k in names],color=colors,width=.62)
    for j,k in enumerate(names):ax[2].scatter(j+np.linspace(-.1,.1,len(s[k]['per_seed'])),[r['R2'] for r in s[k]['per_seed']],c='k',s=14,zorder=3,alpha=.7)
    ax[2].set(xticks=range(len(names)),xticklabels=labels,ylabel='Mean seed OOF R²',title='c | Nested model selection')
    ci_names=[f'{v}/TabPFN' for v in views]+[PFN]
    for j,k in enumerate(ci_names):
        q=s[k]['vs_historical'];lo,hi=q['CI95'];ax[3].plot([lo,hi],[j,j],c=COL['TabPFN'],lw=2);ax[3].scatter(q['delta_R2'],j,c=COL['TabPFN'],s=26,zorder=3)
    ax[3].axvline(0,c='.4',ls='--',lw=1);ax[3].set(yticks=range(len(ci_names)),yticklabels=views+['Nested'],xlabel='ΔR² vs historical ensemble',title='d | Paired polymer bootstrap');ax[3].invert_yaxis()
    for k,c,l in [(BASE,COL['hist'],'Historical'),(PFN,COL['TabPFN'],'Nested TabPFN')]:ax[4].scatter(y,P[k].mean(0),s=18,alpha=.6,c=c,label=l)
    lo=min(y.min(),P[PFN].min(),P[BASE].min());hi=max(y.max(),P[PFN].max(),P[BASE].max());ax[4].plot([lo,hi],[lo,hi],c='.4',ls='--',lw=1);ax[4].set(xlabel='Measured log10 permeability',ylabel='Mean OOF prediction',title='e | Unseen-polymer predictions');ax[4].legend(fontsize=8)
    cnt=Counter(r['selected_tabpfn_view'] for r in rec);ax[5].bar(x,[cnt[v]/len(rec) for v in views],color=COL['TabPFN']);ax[5].set(xticks=x,xticklabels=views,ylim=(0,1),ylabel='Fraction of outer folds',title='f | Inner-selected TabPFN view')
    er=np.mean((P[BASE]-y)**2-(P[PFN]-y)**2,axis=0);o=np.argsort(er);ax[6].bar(np.arange(len(y)),er[o],color=np.where(er[o]>=0,COL['TabPFN'],COL['CatBoost']),width=1);ax[6].axhline(0,c='.4',lw=.8);ax[6].set(xlabel='Polymers sorted by gain',ylabel='Δ squared error',title='g | Per-polymer gain vs historical')
    low=y<report['parameters']['low_threshold'];xx=np.arange(2)
    for j,(k,c,l) in enumerate(zip(names[:3],colors[:3],labels[:3])):
        vals=[np.mean((P[k][:,mask]-y[mask])**2) if mask.any() else np.nan for mask in (low,~low)];ax[7].bar(xx+(j-1)*.24,vals,.24,color=c,label=l)
    ax[7].set(xticks=xx,xticklabels=['Low P','Other'],ylabel='Mean OOF MSE',title='h | Low-permeability robustness');ax[7].legend(fontsize=7)
    for j,m in enumerate(MODELS):ax[8].bar(x+(j-1)*.24,[s[f'{v}/TabPFN']['matched_direct_comparisons'][m]['delta_R2'] for v in views],.24,label='vs '+m,color=COL[m])
    ax[8].axhline(0,c='.4',lw=.8);ax[8].set(xticks=x,xticklabels=views,ylabel='ΔR²',title='i | Matched feature comparisons');ax[8].legend(fontsize=7)
    for aa in ax:aa.set_box_aspect(1);aa.grid(axis='y',alpha=.13);aa.set_axisbelow(True);aa.tick_params(labelsize=8)
    flag=' · SYNTHETIC STAND-IN (NOT TABPFN)' if report['tabpfn']['backend'].startswith('Ridge') else ' · SYNTHETIC' if report['source']['synthetic'] else ''
    fig.suptitle(f'4_latent_16b | TabPFN benchmark — {report["target"]}\n{len(y)} polymers · {len(d["X"])} spectra · repeated nested grouped validation'+flag,fontsize=15,fontweight='bold');fig.savefig(path,dpi=600,bbox_inches='tight');plt.close(fig)

def main():
    a=parse();root=Path(__file__).resolve().parent;start=time.time();ref,refpath=load_ref(a,root);backend=PFNModel(a)
    with threadpool_limits(limits=a.threads):
        d=ref.load(a,root);print(f'[16b] {len(d["y"])} polymers / {len(d["X"])} spectra | {backend.info}',flush=True)
        views,P,records=run(ref,d,a,backend);summary=summarize(ref,d['y'],P,a)
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_16a':{'path':str(refpath),'sha256':ref.hashfile(refpath)},'tabpfn':backend.info,'cohort':{'n_polymers':len(d['y']),'n_spectra':len(d['X']),'Item':d['ids'],'actual_log10':d['y'],'spectra_per_polymer':np.bincount(d['inv'])},'views':views,'summary':summary,'outer_folds':records,'OOF_predictions':P,'elapsed_seconds':time.time()-start,'caveats':['All scaling/PCA and inner selection are confined to each training fold; target is log10 permeability.','TabPFN uses polymer-pooled features identical to 16a; no downstream fine-tuning.','Historical ensemble is recalculated from 16a recipe; check its numerical reproduction against 16a JSON.','Nested choices use absolute inner OOF SSE; blend weights fixed at 0.5. Fixed-view arms are exploratory, not outer-test-selected estimators.','Bootstrap resamples polymers and averages squared errors over seeds; repeated folds are dependent and not external validation.','Missing structural observations are handled as in 16a. Polymer embeddings must be frozen, never supervised with downstream target labels.','Low-P threshold for evaluation only. No use of label-optimized Stage 15 coordinates.','Synthetic stand-in self-test is not a real TabPFN test.']}
    out=Path(a.out_dir).resolve() if a.out_dir else root/('16b_synthetic_outputs' if a.self_test else '4_latent_16b_outputs');out.mkdir(parents=True,exist_ok=True)
    data=json.dumps(ref.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8');assert len(data)<10_000_000,'JSON exceeds 10 MB'
    plot(report,d,P,out/f'{NAME}.png');(out/f'{NAME}.json').write_bytes(data)
    print(f'[16b] outputs: {out} | JSON {len(data)/1e6:.3f} MB',flush=True)
    for k in [BASE,DIRECT,PFN,BLEND,'Historical+TabPFN']:print(f'  {k}: mean R2={summary[k]["mean_R2"]:.6f}')
    if a.self_test:print('[16b] SELF-TEST PASSED (synthetic '+('Ridge stand-in, NOT TabPFN' if backend.mock else 'actual TabPFN')+')')

if __name__=='__main__':main()
