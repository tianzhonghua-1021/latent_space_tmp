#!/usr/bin/env python
"""Stage 4_latent_4: modality-specific metric calibration for Bath FTIR/CO2.
Run alongside 4_latent_1, 4_latent_2, 4_latent_2c, 4_latent_3b and 2_spec_3.
No alignment or encoder training. Nested grouped CV. One PNG and compact JSON.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, importlib.util
from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_4_modality_specific_metric_learning'

def load(path,name):
    if not path.is_file(): raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','input-dir','checkpoint','audit-json','output-dir'):p.add_argument('--'+key)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    p.add_argument('--policy',choices=['D3_recovered','D4_mask_D','D5_mask_CD'],default='D4_mask_D')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--taus',nargs='+',type=float,default=[0,.25,.5,.75,1]);p.add_argument('--betas',nargs='+',type=float,default=[.25,.5,.75]);p.add_argument('--alphas',nargs='+',type=float,default=[.01,.1,1,10]);p.add_argument('--gammas',nargs='+',type=float,default=[.25,1,4])
    for key,val in {'folds':5,'inner-folds':4,'threads':4,'ftir-dim':24,'poly-dim':32,'batch-size':64,'dpi':600}.items():p.add_argument('--'+key,type=int,default=val)
    p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed');p.add_argument('--self-test',action='store_true')
    a=p.parse_args();a.alpha=10.;a.kernel_alpha=1.;a.mapping_alpha=10.;a.regressor='ridge';a.iterations=400
    for k in ('taus','betas','alphas','gammas','seeds'):
        vs=getattr(a,k)
        if len(vs)!=len(set(vs)) or not np.isfinite(vs).all():p.error('Duplicate or invalid '+k)
    if not {0.,1.}.issubset(a.taus) or not all(0<=v<=1 for v in a.taus) or .5 not in a.betas or not all(0<v<1 for v in a.betas):p.error('taus must include 0,1; betas must include .5 and be strictly interior')
    if min(a.alphas+a.gammas)<=0 or min(a.folds,a.inner_folds)<2 or min(a.threads,a.batch_size,a.dpi,a.ftir_dim,a.poly_dim)<1:p.error('Invalid positive parameters')
    a.taus.sort();a.betas.sort();return a

def sm(v):
    x=np.asarray(v,float);return {'mean':round(float(x.mean()),7),'sd':round(float(x.std(ddof=1)),7) if len(x)>1 else 0.,'per_seed':x.round(7).tolist()}

def partial(x,z,t):
    """Center and scale coordinates using training centroid variance ONLY.
    Zero-variance coordinates use divisor one (as in the previous audit).
    At tau=0, unchanged directional geometry; at tau=1, standardization.
    """
    mu=x.mean(0);sd=x.std(0);sd=np.where(sd>1e-10,sd,1.)
    return (x-mu)/sd**t,(z-mu)/sd**t

def distances(x,z):return cdist(x,x,'sqeuclidean'),cdist(z,x,'sqeuclidean')
def median(d):
    v=d[np.triu_indices(len(d),1)];v=v[v>1e-12];return float(np.median(v)) if len(v) else 1.
def norm(d):return tuple(x/median(d[0]) for x in d)
def mix(s,f,b):return tuple(b*x+(1-b)*y for x,y in zip(s,f))
def add(s,f):return tuple(x+y for x,y in zip(s,f))
def gram(d,g):return tuple(np.exp(-g*x) for x in d)
def solve(k,y,alpha):
    mu=y.mean();A=k[0].copy();A.flat[::len(A)+1]+=alpha
    return k[1]@cho_solve(cho_factor(A,lower=True,check_finite=False),y-mu,check_finite=False)+mu

def features(a,a1,a2,a2c,a3b,raw,items,ids,tr,te,z,allow):
    f=a2c.fold_features(a1,a2,raw,items,ids,tr,te,z,allow,a,a.ftir_dim)
    s,se=f['zt'][f['mt']],f['ze'][f['me']];x,xe=f['fct'][f['mt']],f['fce'][f['me']]
    ds={t:norm(distances(*partial(s,se,t))) for t in a.taus};df={t:norm(distances(*partial(x,xe,t))) for t in a.taus}
    out={('s',t):d for t,d in ds.items()};out.update({('f',t):d for t,d in df.items()})
    # Historical concatenation: exact Stage3b block scaling + one joint median.
    for mode in ('iso','coordinate'):
        d1=distances(*a3b.scale_pair(s,se,mode));d2=distances(*a3b.scale_pair(x,xe,mode));out[('concat',mode)]=norm(add(d1,d2))
        t=0. if mode=='iso' else 1.
        for v,w in zip(norm(d1),ds[t]):np.testing.assert_allclose(v,w,rtol=1e-8,atol=1e-8)
        for v,w in zip(norm(d2),df[t]):np.testing.assert_allclose(v,w,rtol=1e-8,atol=1e-8)
    for ts,tf,b in product(a.taus,a.taus,a.betas):out[('joint',ts,tf,b)]=mix(ds[ts],df[tf],b)
    # Distance diagnostics for primary geometry; no target dependence.
    def rel(d,e):return float(np.linalg.norm(d[0]-e[0])/max(np.linalg.norm(e[0]),1e-12))
    geo={'structure':{str(t):rel(ds[t],ds[0.]) for t in a.taus},'FTIR':{str(t):rel(df[t],df[0.]) for t in a.taus}}
    return out,geo

def families(a):
    """Each family is a nested selection rule, never picked using outer labels."""
    sc=[('s',t) for t in a.taus];fc=[('f',t) for t in a.taus];jc=[('joint',s,f,b) for s,f,b in product(a.taus,a.taus,a.betas)]
    d={'S_iso':[('s',0.)],'S_coord':[('s',1.)],'F_iso':[('f',0.)],'F_coord':[('f',1.)],'S_tuned':sc,'F_tuned':fc,'Best_unimodal_inner':sc+fc,'Concat_iso':[('concat','iso')],'Concat_coord':[('concat','coordinate')],
       'Balanced_iso':[('joint',0.,0.,.5)],'Balanced_coord':[('joint',1.,1.,.5)],'Mixed_fixed':[('joint',0.,1.,.5)],'Mixed_reverse':[('joint',1.,0.,.5)],
       'Mixed_beta':[('joint',0.,1.,b) for b in a.betas], 'Tied_tau':[q for q in jc if q[1]==q[2]],'Independent_equal_beta':[q for q in jc if q[3]==.5],'Independent_metric':jc}
    for t in a.taus:
        d[f'S_tau_{t:g}']=[('s',t)];d[f'F_tau_{t:g}']=[('f',t)]
    # Descriptive outer-grid sensitivity: each cell tunes beta, alpha, gamma inside.
    for s,f in product(a.taus,a.taus):d[f'grid_{s:g}_{f:g}']=[('joint',s,f,b) for b in a.betas]
    return d

def tune(inner,keys,a):
    # Evaluate every unique geometry/bandwidth/alpha only once per fold.
    # Cache only loss scalars; avoid large persistent arrays.
    losses={};n=sum(len(yv) for _,_,yv in inner)
    if not n:raise ValueError('No matched inner validation samples')
    for key in keys:
        for g in a.gammas:
            ls=np.zeros(len(a.alphas))
            for D,yt,yv in inner:
                if len(yv)==0:continue
                K=gram(D[key],g)
                for i,al in enumerate(a.alphas):
                    er=yv-solve(K,yt,al);ls[i]+=er@er
            for al,l in zip(a.alphas,ls):losses[(key,g,al)]=float(l/n)
    return losses

def choose(losses,keys,a):
    # deterministic ties favor larger alpha, then stable key order
    return min(((k,g,al) for k in keys for g in a.gammas for al in a.alphas),key=lambda c:(round(losses[c],12),-c[2],str(c)))

def run(a,a1,a2,a2c,a3b,ids,grades,y,counts,policies,raw,items,embs,groups):
    pop,allow,version=policies[a.policy];allow=pop&allow;trusted=allow&np.isin(grades,['A','B']);allidx=np.flatnonzero(pop);fs=families(a);keys=sorted(set(q for vs in fs.values() for q in vs),key=str)
    metrics=defaultdict(lambda:defaultdict(list));sel=defaultdict(Counter);param=defaultdict(Counter);geo=defaultdict(list);hashes=[];eq=0.;total=0
    for seed in a.seeds:
        preds={k:np.full(len(ids),np.nan) for k in fs};fold_hash=hashlib.sha256();sg=defaultdict(list)
        for fold,(tr0,te0) in enumerate(a1.split_group(groups[allidx],seed,a.folds)):
            tr=np.sort(allidx[tr0]);te=np.sort(allidx[te0]);assert not set(groups[tr])&set(groups[te]);fold_hash.update(np.asarray(ids[te],dtype='<i8').tobytes());inner=[]
            for it,iv in a1.split_group(groups[tr],seed+1009*(fold+1),a.inner_folds):
                tt=np.sort(tr[it]);vv=np.sort(tr[iv]);assert not set(groups[tt])&set(groups[vv]);assert not set(groups[tt])&set(groups[te]);assert not set(groups[vv])&set(groups[te])
                if not allow[vv].any():continue
                D,_=features(a,a1,a2,a2c,a3b,raw,items,ids,tt,vv,embs[version],allow);inner.append((D,y[tt[allow[tt]]],y[vv[allow[vv]]]))
            loss=tune(inner,keys,a);D,G=features(a,a1,a2,a2c,a3b,raw,items,ids,tr,te,embs[version],allow);yt=y[tr[allow[tr]]];ev=te[allow[te]]
            choices={name:choose(loss,ks,a) for name,ks in fs.items()};cache={}
            for name,(key,g,al) in choices.items():
                c=(key,g,al)
                if c not in cache:cache[c]=solve(gram(D[key],g),yt,al)
                preds[name][ev]=cache[c]
                if not name.startswith(('grid_','S_tau_','F_tau_')):
                    sel[name][f'{key};gamma={g:g};alpha={al:g}']+=1
                    if key[0]=='joint':
                        for lab,v in zip(('tau_s','tau_f','beta'),key[1:]):param[name+'/'+lab][str(v)]+=1
                        param[name+'/tau_pair'][f'{key[1]:g},{key[2]:g}']+=1
                    elif key[0] in ('s','f'):param[name+'/modality'][key[0]]+=1;param[name+'/tau'][str(key[1])]+=1
            # Exact duplicate controls: endpoint metrics and fixed-grid equivalent rules.
            for k1,k2 in [('S_iso','S_tau_0'),('S_coord','S_tau_1'),('F_iso','F_tau_0'),('F_coord','F_tau_1')]:
                if len(ev):eq=max(eq,float(np.max(np.abs(preds[k1][ev]-preds[k2][ev]))))
            for mod,d in G.items():
                for t,v in d.items():sg[mod,t].append(v)
            total+=1;print(f'[CV] seed={seed}, fold={fold+1}/{a.folds}, geometries={len(keys)}',flush=True)
        hashes.append(fold_hash.hexdigest())
        for name,p in preds.items():
            if not np.isfinite(p[allow]).all():raise RuntimeError('Missing OOF prediction '+name)
            for scope,m in [('trusted',trusted),('allowed',allow)]:
                for k,v in a1.score(y[m],p[m]).items():metrics[scope,name][k].append(v)
        for k,v in sg.items():geo[k].append(float(np.mean(v)))
    if eq>1e-9:raise AssertionError('Endpoint prediction check failed')
    M={scope:{name:{k:sm(v) for k,v in mm.items()} for (sc,name),mm in metrics.items() if sc==scope} for scope in ('trusted','allowed')}
    comparisons=[('Independent_metric','Best_unimodal_inner'),('Independent_metric','Concat_coord'),('Independent_metric','Tied_tau'),('Independent_metric','Independent_equal_beta'),('Independent_metric','Mixed_beta'),('Mixed_fixed','Balanced_coord'),('Mixed_fixed','Mixed_reverse'),('Mixed_beta','Mixed_fixed'),('Concat_coord','Best_unimodal_inner'),('Tied_tau','Best_unimodal_inner')]
    delta={}
    for scope,m in M.items():
        r=lambda n,k:np.asarray(m[n][k]['per_seed']);dd={}
        for u,v in comparisons:dd[u+' vs '+v]={'R2':sm(r(u,'R2')-r(v,'R2')),'MAE_improvement':sm(r(v,'MAE')-r(u,'MAE'))}
        # Retrospective oracle is descriptive only, not a deployable selector.
        for u in ('Independent_metric','Concat_coord','Mixed_beta'):
            dd[u+' vs retrospective_best_unimodal']={'R2':sm(r(u,'R2')-np.maximum(r('S_tuned','R2'),r('F_tuned','R2'))),'MAE_improvement':sm(np.minimum(r('S_tuned','MAE'),r('F_tuned','MAE'))-r(u,'MAE'))}
        delta[scope]=dd
    # Keep grid only as compact R2 per-cell summaries for primary cohort.
    grid={k[5:]:v['R2'] for k,v in M['trusted'].items() if k.startswith('grid_')}
    for scope in M:
        for k in list(M[scope]):
            if k.startswith('grid_'):del M[scope][k]
    return {'coverage':{'all_items':int(pop.sum()),'all_spectra':int(counts[pop].sum()),'matched_items':int(allow.sum()),'matched_spectra':int(counts[allow].sum()),'trusted_test_items':int(trusted.sum()),'groups':int(len(np.unique(groups[pop])))},'metrics':M,'paired_delta':delta,'tau_grid_exploratory':grid,'geometry':{m:{t:sm(v) for (mm,t),v in geo.items() if mm==m} for m in ('structure','FTIR')},'selected_hyperparameters':{k:dict(v) for k,v in sel.items()},'parameter_frequencies':{k:dict(v) for k,v in param.items()},'checks':{'outer_folds':total,'endpoint_distance_equivalence_to_3b':True,'max_endpoint_prediction_difference':eq,'group_split_hashes_per_seed':hashes,'nested_group_isolation':True}}

def plot(path,r,a):
    plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.linewidth':1.35,'font.family':'DejaVu Sans','legend.fontsize':9})
    fig,axs=plt.subplots(3,3,figsize=(16,11),constrained_layout=True);ax=axs.ravel();m=r['metrics']['trusted'];d=r['paired_delta']['trusted'];p=r['parameter_frequencies'];cs=['#406D9B','#228577','#BE8844','#8D73AD','#B75C61','#637580']
    def bar(b,keys,labels=None,metric='R2',vals=None):
        vv=vals if vals is not None else [m[k][metric] for k in keys];b.bar(range(len(vv)),[v['mean'] for v in vv],yerr=[v['sd'] for v in vv],capsize=3,color=[cs[i%len(cs)] for i in range(len(vv))]);b.set_xticks(range(len(vv)),labels or keys,rotation=28,ha='right');b.axhline(0,color='.5',lw=.8);b.set_ylabel('OOF $R^2$' if metric=='R2' else metric)
    bar(ax[0],['S_iso','S_coord','S_tuned','F_iso','F_coord','F_tuned','Best_unimodal_inner'],['S iso','S coord','S tuned','F iso','F coord','F tuned','Inner best'])
    for mod,c in [('S',cs[0]),('F',cs[1])]:
        v=[m[f'{mod}_tau_{t:g}']['R2'] for t in a.taus];ax[1].errorbar(a.taus,[z['mean'] for z in v],yerr=[z['sd'] for z in v],marker='o',capsize=3,color=c,label=mod)
    ax[1].set(xlabel='Whitening exponent $\\tau$',ylabel='OOF $R^2$');ax[1].legend()
    for mod,c in [('structure',cs[0]),('FTIR',cs[1])]:
        v=[r['geometry'][mod][str(t)] for t in a.taus];ax[2].errorbar(a.taus,[z['mean'] for z in v],yerr=[z['sd'] for z in v],marker='o',capsize=3,color=c,label=mod)
    ax[2].set(xlabel='Whitening exponent $\\tau$',ylabel='Relative distance change');ax[2].legend()
    names=['Concat_iso','Concat_coord','Balanced_iso','Balanced_coord','Mixed_fixed','Mixed_reverse','Mixed_beta','Tied_tau','Independent_equal_beta','Independent_metric'];labels=['Concat iso','Concat coord','Balanced iso','Balanced coord','Mixed fixed','Reverse mixed','Mixed + beta','Tied tau','Ind. tau / beta=.5','Ind. metric'];bar(ax[3],names,labels);ax[3].axhline(m['Best_unimodal_inner']['R2']['mean'],ls='--',color='.25',label='Inner best unimodal');ax[3].legend()
    mat=np.array([[r['tau_grid_exploratory'][f'{s:g}_{f:g}']['mean'] for f in a.taus] for s in a.taus]);im=ax[4].imshow(mat,cmap='viridis',aspect='auto');fig.colorbar(im,ax=ax[4],shrink=.8,label='OOF $R^2$');ax[4].set_xticks(range(len(a.taus)),[f'{t:g}' for t in a.taus]);ax[4].set_yticks(range(len(a.taus)),[f'{t:g}' for t in a.taus]);ax[4].set(xlabel='$\\tau_f$',ylabel='$\\tau_s$')
    if len(a.taus)<=6:
        for i,j in product(range(len(a.taus)),repeat=2):ax[4].text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',color='white' if mat[i,j]<(mat.min()+mat.max())/2 else 'black',fontsize=9)
    h=np.array([[p['Independent_metric/tau_pair'].get(f'{s:g},{f:g}',0) for f in a.taus] for s in a.taus]);im=ax[5].imshow(h,cmap='Blues',aspect='auto');fig.colorbar(im,ax=ax[5],shrink=.8,label='Outer fold selections');ax[5].set_xticks(range(len(a.taus)),[f'{t:g}' for t in a.taus]);ax[5].set_yticks(range(len(a.taus)),[f'{t:g}' for t in a.taus]);ax[5].set(xlabel='$\\tau_f$',ylabel='$\\tau_s$')
    if len(a.taus)<=6:
        for i,j in product(range(len(a.taus)),repeat=2):ax[5].text(j,i,str(h[i,j]),ha='center',va='center',color='white' if h[i,j]>h.max()/2 else 'black')
    for i,n in enumerate(('Mixed_beta','Tied_tau','Independent_metric')):
        v=p[n+'/beta'];counts=np.array([v.get(str(b),0) for b in a.betas]);ax[6].bar(np.arange(len(a.betas))+(i-1)*.25,counts/max(1,counts.sum()),.24,color=cs[i],label=n.replace('_',' '))
    ax[6].set_xticks(range(len(a.betas)),[f'{b:g}' for b in a.betas]);ax[6].set(xlabel='Structure distance weight $\\beta$',ylabel='Selection frequency');ax[6].legend()
    pairs=[('Independent_metric','Best_unimodal_inner'),('Independent_metric','Concat_coord'),('Independent_metric','Tied_tau'),('Independent_metric','Independent_equal_beta'),('Mixed_fixed','Mixed_reverse'),('Concat_coord','Best_unimodal_inner')];lab=['Ind. − unimodal','Ind. − concat','Ind. − tied','Ind. − equal beta','Mixed − reverse','Concat − unimodal'];bar(ax[7],[],lab,vals=[d[u+' vs '+v]['R2'] for u,v in pairs],metric='Paired ΔR²')
    bar(ax[8],['S_tuned','F_tuned','Best_unimodal_inner','Concat_coord','Mixed_beta','Independent_metric'],['S tuned','F tuned','Inner best','Concat coord','Mixed + beta','Ind. metric'],metric='MAE')
    titles=['Matched unimodal probes','Partial-whitening response','Metric geometry change','Fusion ablations','Outer grid (exploratory)','Nested tau selections','Nested modality weights','Paired intervention effects','Absolute prediction error']
    for i,b in enumerate(ax):b.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='medium');b.spines[['top','right']].set_visible(False);b.set_axisbelow(True);b.grid(axis='y',alpha=.15) if i not in (4,5) else None
    fig.suptitle(f'4_latent_4 | CO2 | Modality-specific metric calibration | {a.policy}\nMatched training cohort; A+B test; nested grouped CV; mean ± SD across seeds',fontsize=16,fontweight='bold');fig.savefig(path,dpi=a.dpi,bbox_inches='tight');plt.close(fig)

def self_test(a,a1,a2,a2c,a3b):
    rng=np.random.default_rng(42);n=60;ids=np.arange(1,n+1);grades=np.array(['A']*55+['C']*3+['D']*2);groups=ids.copy();groups[1]=groups[0];allow=grades!='D';pop=np.ones(n,bool);counts=np.full(n,2);items=np.repeat(ids,2);z=rng.normal(size=(n,12));y=z[:,0]+.4*z[:,1]**2+rng.normal(size=n)*.2
    a.ftir_dim=6;a.poly_dim=8;a.folds=3;a.inner_folds=2;a.seeds=[40,42];a.taus=[0.,.5,1.];a.betas=[.25,.5,.75];a.alphas=[.1,1.];a.gammas=[.5,1.];a.dpi=100
    grid=np.linspace(500,4000,80);mix=rng.normal(size=(12,80));raw=[(grid,z[i]@mix+rng.normal(size=80)*.1) for i in range(n) for _ in range(2)]
    return run(a,a1,a2,a2c,a3b,ids,grades,y,counts,{a.policy:(pop,allow,'corr')},raw,items,{'corr':z},groups)

def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_4_self_test_outputs' if a.self_test else '4_latent_4_outputs')
    a1=load(root/'4_latent_1_information_audit.py','latent1_4');a2=load(root/'4_latent_2_alignment_strength_sweep.py','latent2_4');a2c=load(root/'4_latent_2c_corrected_structure_ablation.py','latent2c_4');a3b=load(root/'4_latent_3b_kernel_geometry_audit.py','latent3b_4')
    torch.set_num_threads(a.threads);device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    with threadpool_limits(limits=a.threads):
        if a.self_test:r=self_test(a,a1,a2,a2c,a3b);source={'synthetic':True}
        else:
            ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';audit=json.loads(ap.read_text(encoding='utf-8-sig'))
            if audit['target']!=a.target:raise ValueError('Audit target mismatch')
            base=load(root/'2_spec_3_polymer_rep_fusion.py','legacy_4');records,ids,grades,y,counts,policies,raw,items,embs,groups,src=a2c.read_inputs(root,a,audit,a1,a2,base,device)
            source={'audit_sha256':a2c.sha(ap),'checkpoint':src['checkpoint'],'checkpoint_sha256':src['encoder']['corr']['checkpoint_sha256'],'source':src['source']};r=run(a,a1,a2,a2c,a3b,ids,grades,y,counts,policies,raw,items,embs,groups)
    report={'stage':STAGE,'target':a.target,'target_transform':'log10','config':vars(a),'source':source,**r,'protocol':{'scope':'Matched structure-allowed train/test Items; A+B primary evaluation. All training spectra including masked structures can enter fold-local FTIR PCA only. Same split construction as 3b; no alignment.','metric':'z_j / train_sd_j**tau in fold-local PCA coordinates; per-block squared distances divided by training median positive pair distance. Joint beta*Ds+(1-beta)*Df. Beta is a relative normalized distance weight, not physical information fraction. Concat controls reproduce 3b scaling and pooled median.','selection':'Inner pooled Item MSE selects alpha/gamma and geometry; Best_unimodal_inner selects modality and tau jointly without outer labels. All joint beta values strictly interior; pure unimodal controls tuned separately. Tied and independent tau families use same candidate beta/gamma/alpha grids. Outer grid descriptive only; never selects primary model.','limitations':['Single target/data set, name-derived structures provisional. Repeated CV seeds dependent; SD descriptive. Nested CV controls tuning leakage but does not eliminate selection instability or repeated research use of the dataset.','Metric calibration is low-dimensional grid search, not learned full Mahalanobis metric. Positive fusion gain is predictive complementarity, not information-theoretic synergy.','No OOF vectors or matrices saved; rerun for sample-level diagnostics.']}}
    out.mkdir(parents=True,exist_ok=True);stem='4_latent_4_co2_modality_specific_metric_learning';plot(out/(stem+'.png'),report,a);path=out/(stem+'.json');path.write_text(json.dumps(a2.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');print(f'[done] {path} ({path.stat().st_size/1024:.1f} KiB)',flush=True)
if __name__=='__main__':main()
