#!/usr/bin/env python
"""Kernel geometry audit for Bath FTIR / CO2. Nested grouped CV; compact JSON.
Run beside the previous 4_latent_1, 2, 2c, 3 and 2_spec_3 scripts.
No source changes. All predictive preprocessing and tuning are fold-local.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import importlib.util

STAGE='4_latent_3b_kernel_geometry_audit'
GEOMS=('raw','paired','shuffled','random')
SCALES=('iso','coordinate')
POLICIES=('D3_recovered','D4_mask_D','D5_mask_CD')

def load(path,name):
    if not path.is_file(): raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','input-dir','checkpoint','audit-json','output-dir'):p.add_argument('--'+key)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    p.add_argument('--policy',choices=POLICIES,default='D4_mask_D');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--alphas',nargs='+',type=float,default=[.01,.1,1.,10.]);p.add_argument('--gammas',nargs='+',type=float,default=[.25,1.,4.]);p.add_argument('--weight-step',type=int,default=4,help='Simplex grid denominator; 4 means 0.25 increments')
    for k,v in {'folds':5,'inner-folds':4,'threads':4,'ftir-dim':24,'poly-dim':32,'batch-size':64,'shared-dim':4,'epochs':200,'dpi':600,'rotation-controls':3}.items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--alignment-lambda',type=float,default=1.);p.add_argument('--learning-rate',type=float,default=.02);p.add_argument('--skip-aligned',action='store_true');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed');p.add_argument('--self-test',action='store_true')
    a=p.parse_args();a.alpha=10.;a.kernel_alpha=1.;a.mapping_alpha=10.;a.regressor='ridge';a.iterations=400
    if min(a.folds,a.inner_folds)<2 or min(a.threads,a.batch_size,a.epochs,a.dpi,a.weight_step,a.rotation_controls)<1 or not 0<a.shared_dim<a.ftir_dim<=a.poly_dim or not all(np.isfinite(x) and x>0 for x in a.alphas+a.gammas+[a.learning_rate]) or not np.isfinite(a.alignment_lambda) or a.alignment_lambda<=0 or len(set(a.seeds))!=len(a.seeds) or len(set(a.alphas))!=len(a.alphas) or len(set(a.gammas))!=len(a.gammas):p.error('Invalid parameters')
    return a

def scale_pair(x,z,mode):
    mu=x.mean(0);x=x-mu;z=z-mu
    if mode=='iso':sd=max(float(np.sqrt(np.mean(x*x))),1e-12)
    else:
        sd=x.std(0);sd=np.where(sd>1e-10,sd,1.)
    return x/sd,z/sd

def dist(x,z):return cdist(x,x,'sqeuclidean'),cdist(z,x,'sqeuclidean')
def med(d):
    v=d[np.triu_indices(len(d),1)];v=v[v>1e-12];return float(np.median(v)) if len(v) else 1.
def normalize(d):
    m=med(d[0]);return tuple(v/m for v in d)
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def kernel(d,g):return tuple(np.exp(-g*v) for v in d)
def combine(ks,w):return tuple(sum(wi*k[j] for wi,k in zip(w,ks)) for j in (0,1))
def solve(k,y,alpha,center=True):
    # Intercept estimated by centering target; historical fixed control is uncentered.
    mu=float(y.mean()) if center else 0.;A=k[0].copy();A.flat[::len(A)+1]+=alpha
    return k[1]@cho_solve(cho_factor(A,lower=True,check_finite=False),y-mu,check_finite=False)+mu

def gram_corr(a,b):
    x=a[np.triu_indices(len(a),1)];y=b[np.triu_indices(len(b),1)]
    return float(np.corrcoef(x,y)[0,1]) if np.std(x)>1e-12 and np.std(y)>1e-12 else 0.
def orth(rng,d):
    q,r=np.linalg.qr(rng.normal(size=(d,d)));return q*np.where(np.diag(r)>=0,1.,-1.)

def get_distances(f,a,a2,a2c,a3,device,seed):
    """Return only matched, structurally allowed Item-level distances.
    FTIR preprocessing/reconstruction may still use all outer/inner training Items.
    Random rotations and shuffled pairings learned without targets.
    """
    mt,me=f['mt'],f['me'];rng=np.random.default_rng(seed)
    raw=(f['zt'][mt],f['ze'][me],f['fct'][mt],f['fce'][me]);b=a3.bases(f,a2,a.shared_dim)
    perm=rng.permutation(mt.sum());sh=a3.bases(f,a2,a.shared_dim,perm)
    geoms={'raw':raw,'paired':(b['S'][mt],b['E'][me],b['C'][mt],b['D'][me]),'shuffled':(sh['S'][mt],sh['E'][me],sh['C'][mt],sh['D'][me])}
    # Multiple independent random bases; their fixed predictions averaged only at reporting,
    # not ensembled. Keep distinct models for honest rotation variability.
    for j in range(a.rotation_controls):
        qs=orth(rng,raw[0].shape[1]);qf=orth(rng,raw[2].shape[1]);geoms[f'random{j+1}']=(raw[0]@qs,raw[1]@qs,raw[2]@qf,raw[3]@qf)
    if not a.skip_aligned:
        for name,bb,pp in [('paired_aligned',b,None),('shuffled_aligned',sh,perm)]:
            tr,te,*_=a3.apply_shared(a2c,f,bb,a.shared_dim,a.alignment_lambda,'centroid',a,device,pp)
            geoms[name]=(bb['S'][mt],bb['E'][me],tr[mt],te[me])
    out={};fixed={};diag={}
    for g,(s,t,x,z) in geoms.items():
        for mode in SCALES:
            st,se=scale_pair(s,t,mode);ft,fe=scale_pair(x,z,mode);ds=dist(st,se);df=dist(ft,fe)
            # For concatenation, one joint bandwidth; block kernels use separate median distances.
            out[g,mode]={'s':normalize(ds),'f':normalize(df),'joint':normalize(add(ds,df))}
            fixed[g,mode]={'s':kernel(ds,1/st.shape[1]),'f':kernel(df,1/ft.shape[1]),'joint':kernel(add(ds,df),1/(st.shape[1]+ft.shape[1]))}
    for (g,mode),d in out.items():
        ref=out['raw',mode];diag[g,mode]=dict(joint_distance_corr=gram_corr(d['joint'][0],ref['joint'][0]),joint_relative_change=float(np.linalg.norm(d['joint'][0]-ref['joint'][0])/max(np.linalg.norm(ref['joint'][0]),1e-12)),kernel_alignment=gram_corr(kernel(d['s'],1)[0],kernel(d['f'],1)[0]))
        if mode=='iso' and not g.endswith('_aligned'):
            for k in d:
                for u,v in zip(d[k],out['raw','iso'][k]):
                    if not np.allclose(u,v,rtol=1e-8,atol=1e-8):raise AssertionError(f'Isotropic rotation invariance failed: {g}/{k}')
    return out,fixed,diag

def specs(a):
    """A model maps to (geometry, scaling, kernel type, candidate weight tuples)."""
    r={}; unit={'s':(1.,0.,0.),'f':(0.,1.,0.),'product':(0.,0.,1.),'additive':(.5,.5,0.)}
    for g in ['raw','paired','shuffled']+[f'random{i+1}' for i in range(a.rotation_controls)]+([] if a.skip_aligned else ['paired_aligned','shuffled_aligned']):
        for mode in SCALES:
            for k in ('s','f','joint'):
                # Unimodal controls in all bases, not just the raw basis.
                r[f'{g}/{mode}/{k}']=(g,mode,k,[None])
    n=a.weight_step;wa=[(i/n,1-i/n,0.) for i in range(n+1)];wm=[(i/n,j/n,(n-i-j)/n) for i in range(n+1) for j in range(n-i+1)]
    for mode in SCALES:
        for k in ('additive','product','mkl_add','mkl_interaction'):
            r[f'raw/{mode}/{k}']=('raw',mode,k,wa if k=='mkl_add' else wm if k=='mkl_interaction' else [unit[k]])
    return r

def make_gram(d,kind,gamma,w):
    if kind in ('s','f','joint'):return kernel(d[kind],gamma)
    ks,kf=kernel(d['s'],gamma),kernel(d['f'],gamma);kp=tuple(x*y for x,y in zip(ks,kf))
    return combine((ks,kf,kp),w)

def candidates(s,a):return [(al,ga,w) for w in s[3] for ga in a.gammas for al in a.alphas]
def zkey(t):return f'a={t[0]:g},g={t[1]:g}'+('' if t[2] is None else ',w='+ '/'.join(f'{v:g}' for v in t[2]))

def tune(inner,models,a):
    # Sum squared errors across inner validation Items; every Item has equal weight.
    best={}
    for name,(g,mode,kind,ws) in models.items():
        cs=candidates((g,mode,kind,ws),a);loss=np.zeros(len(cs));n=0
        for D,yt,yv in inner:
            d=D[g,mode];n+=len(yv);cache={}
            for i,(al,ga,w) in enumerate(cs):
                key=(ga,w)
                if key not in cache:cache[key]=make_gram(d,kind,ga,w)
                p=solve(cache[key],yt,al);loss[i]+=np.sum((yv-p)**2)
        # Favor stronger regularization for genuinely tied scores, then deterministic ordering.
        idx=min(range(len(cs)),key=lambda i:(round(float(loss[i]/n),12),-cs[i][0],i));best[name]=cs[idx]
    return best

def summary(values):
    x=np.asarray(values,float);return {'mean':round(float(x.mean()),7),'sd':round(float(x.std(ddof=1)),7) if len(x)>1 else 0.,'per_seed':[round(float(v),7) for v in x]}

def run(a,a1,a2,a2c,a3,ids,grades,y,counts,policies,raw,items,embs,groups,device):
    pop,allow,version=policies[a.policy];allowed=pop&allow;trusted=allowed&np.isin(grades,['A','B']);models=specs(a);allidx=np.flatnonzero(pop)
    metrics=defaultdict(lambda:defaultdict(list));selection=defaultdict(Counter);geom=defaultdict(list);invariance=0.;splithashes=[];weights=defaultdict(list)
    def features(tr,te,seed):
        tr=np.sort(tr);te=np.sort(te);assert not set(groups[tr])&set(groups[te]);f=a2c.fold_features(a1,a2,raw,items,ids,tr,te,embs[version],allow,a,a.ftir_dim)
        D,F,G=get_distances(f,a,a2,a2c,a3,device,seed);return D,F,G,y[tr[allow[tr]]],y[te[allow[te]]],te[allow[te]]
    for seed in a.seeds:
        preds=defaultdict(lambda:np.full(len(ids),np.nan));sd=defaultdict(list);fold_hash=hashlib.sha256()
        for fold,(tr0,te0) in enumerate(a1.split_group(groups[allidx],seed,a.folds)):
            tr=allidx[tr0];te=allidx[te0];fold_hash.update(np.asarray(ids[te],dtype='<i8').tobytes());inner=[]
            for j,(it,iv) in enumerate(a1.split_group(groups[tr],seed+1009*(fold+1),a.inner_folds)):
                d,_,_,yt,yv,_=features(tr[it],tr[iv],seed*100000+fold*100+j)
                if len(yv):inner.append((d,yt,yv))
            if not inner:raise RuntimeError('No allowed inner validation items')
            best=tune(inner,models,a);D,F,G,yt,yv,ev=features(tr,te,seed*100000+fold*100+99)
            for name,(g,mode,kind,_) in models.items():
                al,ga,w=best[name];preds[name][ev]=solve(make_gram(D[g,mode],kind,ga,w),yt,al);selection[name][zkey(best[name])]+=1
                if name.endswith('/mkl_add') or name.endswith('/mkl_interaction'):weights[name].append(w)
                if kind in ('s','f','joint'):
                    # Stage3-style fixed hyperparameters and no target centering; matched train cohort.
                    preds['fixed/'+name][ev]=solve(F[g,mode][kind],yt,1.,False)
            for (g,mode),v in G.items():
                for k,x in v.items():sd[g,mode,k].append(x)
            for g,mode in D:
                if mode=='iso' and not g.endswith('_aligned'):
                    for kind in ('s','f','joint'):
                        diff=np.max(np.abs(preds[f'{g}/iso/{kind}'][ev]-preds[f'raw/iso/{kind}'][ev]));invariance=max(invariance,float(diff))
                        if diff>1e-6:raise AssertionError('Tuned isotropic prediction changed under rotation')
            print(f'[CV] seed={seed} fold={fold+1}/{a.folds} | {len(models)} tuned models',flush=True)
        splithashes.append(fold_hash.hexdigest())
        for name,p in preds.items():
            if not np.isfinite(p[allowed]).all():raise RuntimeError(f'Missing OOF: {name}')
            for scope,m in [('trusted',trusted),('allowed',allowed)]:
                for k,v in a1.score(y[m],p[m]).items():metrics[scope,name][k].append(v)
        for k,v in sd.items():geom[k].append(float(np.mean(v)))
    result={scope:{name:{k:summary(v) for k,v in mm.items()} for (sc,name),mm in metrics.items() if sc==scope} for scope in ('trusted','allowed')}
    delta={}
    for scope,m in result.items():
        def diff(x,z):return summary(np.array(m[x]['R2']['per_seed'])-np.array(m[z]['R2']['per_seed']))
        dd={}
        for g,mode,kind,ws in models.values():
            if kind!='joint':continue
            name=f'{g}/{mode}/joint';s=np.array(m[f'{g}/{mode}/s']['R2']['per_seed']);f=np.array(m[f'{g}/{mode}/f']['R2']['per_seed']);j=np.array(m[name]['R2']['per_seed']);dd[name+' vs best unimodal']=summary(j-np.maximum(s,f));dd[name+' vs raw same scale']=diff(name,f'raw/{mode}/joint')
        for mode in SCALES:
            for k in ('additive','product','mkl_add','mkl_interaction'):
                name=f'raw/{mode}/{k}';s=np.array(m[f'raw/{mode}/s']['R2']['per_seed']);f=np.array(m[f'raw/{mode}/f']['R2']['per_seed']);j=np.array(m[name]['R2']['per_seed']);dd[name+' vs best unimodal']=summary(j-np.maximum(s,f));dd[name+' vs concat']=diff(name,f'raw/{mode}/joint')
            dd[f'{mode}: interaction MKL vs additive MKL']=diff(f'raw/{mode}/mkl_interaction',f'raw/{mode}/mkl_add')
            dd[f'{mode}: paired vs shuffled']=diff(f'paired/{mode}/joint',f'shuffled/{mode}/joint')
            if not a.skip_aligned:
                for g in ('paired','shuffled'):dd[f'{g}/{mode}: aligned vs rotation']=diff(f'{g}_aligned/{mode}/joint',f'{g}/{mode}/joint')
        delta[scope]=dd
    return {'coverage':{'all_items':int(pop.sum()),'all_spectra':int(counts[pop].sum()),'matched_items':int(allowed.sum()),'matched_spectra':int(counts[allowed].sum()),'trusted_test_items':int(trusted.sum()),'groups':int(len(np.unique(groups[pop])))},'metrics':result,'paired_delta_R2':delta,'geometry':{f'{g}/{m}/{k}':summary(v) for (g,m,k),v in geom.items()},'selected_hyperparameters':{k:dict(v) for k,v in selection.items()},'mkl_weights_mean':{k:np.mean(v,axis=0).round(6).tolist() for k,v in weights.items()},'mkl_weight_order':['structure','FTIR','product'],'checks':{'max_isotropic_prediction_error':invariance,'group_split_hashes_per_seed':splithashes,'nested_group_isolation':True}}

def plot(path,r,a):
    plt.rcParams.update({'font.size':10,'axes.titlesize':12,'axes.linewidth':1.2,'font.family':'DejaVu Sans','legend.fontsize':8});fig,axs=plt.subplots(3,3,figsize=(15,10),constrained_layout=True);ax=axs.ravel();m=r['metrics']['trusted'];d=r['paired_delta_R2']['trusted'];colors=['#406D9B','#228577','#BE8844','#8D73AD','#B75C61','#637580']
    def bar(axis,labels,values,metric='R2',direct=False):
        vv=[(x if direct else m[x][metric]) for x in values];axis.bar(np.arange(len(vv)),[v['mean'] for v in vv],yerr=[v['sd'] for v in vv],color=[colors[i%len(colors)] for i in range(len(vv))],capsize=3);axis.set_xticks(np.arange(len(vv)),labels,rotation=25,ha='right');axis.axhline(0,color='.5',lw=.8);axis.set_ylabel('Paired Δ$R^2$' if direct else 'Item OOF $R^2$' if metric=='R2' else metric)
    bar(ax[0],['S iso','F iso','Joint iso','S coord','F coord','Joint coord'],[f'raw/{s}/{k}' for s in SCALES for k in ('s','f','joint')]);
    gs=['raw','paired','shuffled']+[f'random{i+1}' for i in range(a.rotation_controls)];xx=np.arange(len(gs))
    for j,s in enumerate(SCALES):
        v=[m[f'{g}/{s}/joint']['R2'] for g in gs];ax[1].bar(xx+(j-.5)*.36,[z['mean'] for z in v],.35,yerr=[z['sd'] for z in v],capsize=2,color=colors[j],label=s)
    ax[1].set_xticks(xx,gs,rotation=25,ha='right');ax[1].set_ylabel('OOF $R^2$');ax[1].legend();ax[1].axhline(0,color='.5',lw=.8)
    for j,s in enumerate(SCALES):
        v=[r['geometry'][f'{g}/{s}/joint_relative_change'] for g in gs];ax[2].bar(xx+(j-.5)*.36,[z['mean'] for z in v],.35,yerr=[z['sd'] for z in v],color=colors[j],capsize=2,label=s)
    ax[2].set_xticks(xx,gs,rotation=25,ha='right');ax[2].set_ylabel('Relative distance matrix change');ax[2].legend()
    gs2=['raw','paired','shuffled']+([] if a.skip_aligned else ['paired_aligned','shuffled_aligned']);bar(ax[3],gs2,[f'fixed/{g}/coordinate/joint' for g in gs2]);bar(ax[4],['Structure','FTIR','Concat','Additive','Product','MKL add','MKL + int'],[f'raw/iso/{k}' for k in ('s','f','joint','additive','product','mkl_add','mkl_interaction')]);bar(ax[5],['Structure','FTIR','Concat','Additive','Product','MKL add','MKL + int'],[f'raw/coordinate/{k}' for k in ('s','f','joint','additive','product','mkl_add','mkl_interaction')]);
    names=[f'raw/{s}/{k}' for s in SCALES for k in ('joint','mkl_add','mkl_interaction')];bar(ax[6],['Iso concat','Iso MKL add','Iso MKL int','Coord concat','Coord MKL add','Coord MKL int'],[d[n+' vs best unimodal'] for n in names],direct=True)
    names=list(r['mkl_weights_mean']);bottom=np.zeros(len(names));
    for j,k in enumerate(r['mkl_weight_order']):
        h=np.array([r['mkl_weights_mean'][n][j] for n in names]);ax[7].bar(np.arange(len(names)),h,bottom=bottom,color=colors[j],label=k);bottom+=h
    ax[7].set_xticks(np.arange(len(names)),[n.replace('raw/','').replace('/mkl_',' ') for n in names],rotation=25,ha='right');ax[7].set_ylabel('Mean selected weight');ax[7].set_ylim(0,1.05);ax[7].legend()
    labels=['Paired vs shuffled iso','Paired vs shuffled coord','Interaction vs additive iso','Interaction vs additive coord'];keys=['iso: paired vs shuffled','coordinate: paired vs shuffled','iso: interaction MKL vs additive MKL','coordinate: interaction MKL vs additive MKL'];
    if not a.skip_aligned:labels+=['Aligned vs paired iso','Aligned vs paired coord'];keys+=['paired/iso: aligned vs rotation','paired/coordinate: aligned vs rotation']
    bar(ax[8],labels,[d[k] for k in keys],direct=True)
    titles=['Matched nonlinear baselines','Rotation × scaling','Distance geometry change','Historical fixed RBF control','Isotropic kernel fusion','Coordinate-scaled kernel fusion','Gain over matched unimodal','Nested MKL weight selection','Paired intervention effects']
    for i,b in enumerate(ax):b.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='medium');b.spines[['top','right']].set_visible(False);b.grid(axis='y',alpha=.15);b.set_axisbelow(True)
    fig.suptitle(f'4_latent_3b | CO2 | Kernel geometry audit | {a.policy}\nMatched training cohort; common A+B test; nested grouped CV; SD across seeds',fontweight='bold',fontsize=15);fig.savefig(path,dpi=a.dpi,bbox_inches='tight');plt.close(fig)

def self_test(a,a1,a2,a2c,a3):
    # Synthetic raw spectra and embeddings; exercise original preprocessing and nested CV.
    import inspect
    rng=np.random.default_rng(42);n=60;ids=np.arange(1,n+1);grades=np.array(['A']*55+['C']*3+['D']*2);groups=ids.copy();groups[1]=groups[0];allow=grades!='D';pop=np.ones(n,bool);counts=np.full(n,2);items=np.repeat(ids,2);z=rng.normal(size=(n,12));y=z[:,0]+.4*z[:,1]**2+rng.normal(size=n)*.2
    a.ftir_dim=6;a.poly_dim=8;a.shared_dim=2;a.folds=3;a.inner_folds=2;a.seeds=[40];a.alphas=[.1,1.];a.gammas=[.5,1.];a.weight_step=2;a.epochs=3;a.rotation_controls=2;a.dpi=80
    grid=np.linspace(500,4000,80);mix=rng.normal(size=(12,80));raw=[(grid,z[i]@mix+rng.normal(size=80)*.1) for i in range(n) for _ in range(2)]
    policies={a.policy:(pop,allow,'corr')};return run(a,a1,a2,a2c,a3,ids,grades,y,counts,policies,raw,items,{'corr':z},groups,'cpu')

def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_3b_self_test_outputs' if a.self_test else '4_latent_3b_outputs')
    a1=load(root/'4_latent_1_information_audit.py','latent1_3b');a2=load(root/'4_latent_2_alignment_strength_sweep.py','latent2_3b');a2c=load(root/'4_latent_2c_corrected_structure_ablation.py','latent2c_3b');a3=load(root/'4_latent_3_shared_private_decomposition.py','latent3_3b');torch.set_num_threads(a.threads)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    with threadpool_limits(limits=a.threads):
        if a.self_test:r=self_test(a,a1,a2,a2c,a3);source={'synthetic':True}
        else:
            ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json';audit=json.loads(ap.read_text(encoding='utf-8-sig'));assert audit['target']==a.target
            base=load(root/'2_spec_3_polymer_rep_fusion.py','legacy_3b');records,ids,grades,y,counts,policies,raw,items,embs,groups,src=a2c.read_inputs(root,a,audit,a1,a2,base,device)
            source={'audit_sha256':a2c.sha(ap),'checkpoint':src['checkpoint'],'checkpoint_sha256':src['encoder']['corr']['checkpoint_sha256'],'source':src['source']};r=run(a,a1,a2,a2c,a3,ids,grades,y,counts,policies,raw,items,embs,groups,device)
    report={'stage':STAGE,'target':a.target,'target_transform':'log10','config':vars(a),'source':source,**r,'protocol':{'scope':'All tuned and fixed predictors trained and scored on identical structure-allowed Items within each fold. A+B primary evaluation, allowed cohort secondary. Masked D (or C+D) spectra can contribute to FTIR preprocessing and alignment reconstruction, not supervised probes. No fallback in matched audit.','preprocessing':'Recompute spectrum grid, PCA, SVD, rotations, scaling and bandwidth in EVERY inner and outer training fold. Outer and inner union group isolation.','kernels':'Squared distances normalized by training median positive pair distance, one joint bandwidth for concatenation; separate block bandwidths for additive/product/MKL. Product = RBF of summed separately normalized block distances, not independent proof of synergy. Isotropic scalar per block, coordinate scaling per feature.','tuning':'Inner grouped CV minimizes pooled validation MSE; outer OOF only evaluation. Fixed controls reproduce previous alpha=1 gamma=1/d uncentered kernel model convention on matched cohort. Tuned models center y. MKL weights nonnegative simplex grid incl unimodal endpoints. One shared gamma multiplier for normalized block distances.','rotations':'Paired/shuffled cross covariance SVD and independently sampled orthogonal bases. Random controls separate, no ensembling. Optional k-dimensional aligned variants isolate training intervention from rotation.','limitations':['Repeated CV seeds dependent; SD descriptive.','Name-derived structures provisional; single dataset and target.','Best unimodal comparison uses per-seed max of matching tuned baselines; not information-theoretic synergy.','Kernel weights not physical information fractions.','No OOF predictions or large arrays saved; paired deltas computed in memory.']}}
    out.mkdir(parents=True,exist_ok=True);stem='4_latent_3b_co2_kernel_geometry_audit';plot(out/(stem+'.png'),report,a);path=out/(stem+'.json');path.write_text(json.dumps(a2.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8');print(f'[done] {path} ({path.stat().st_size/1024:.1f} KiB)',flush=True)
if __name__=='__main__':main()
