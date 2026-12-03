#!/usr/bin/env python
"""6a | Bath CO2: dual-modal chemical semantic probing (one PNG + one JSON).
Reuse 4b D4 item features and 5a RDKit descriptors; no CO2 model fitting.
Optional NPZ controls: ids, random_transformer, morgan (raw item embeddings).
All fitted transformations/probes are outer-train-local. Run --self-test standalone.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys, warnings
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_6a_dual_modal_semantic_probe'
STEM='4_latent_6a_co2_dual_modal_semantic_probe'
EPS=1e-10
FOCUS=['aromatic_atom_frac','conjugated_bond_frac','ring_atom_frac','aliphatic_CH2','carbonyl','ester','amide','ether','backbone_atom_frac','backbone_rotatable_frac','hbd_per_heavy','tpsa_per_heavy']
SHORT=['Aromatic','Conjugated','Ring','CH2','Carbonyl','Ester','Amide','Ether','Backbone','Rotatable','HBD','TPSA']
COL=['#406D9B','#228577','#BE8844','#8D73AD','#B75C61','#637580','#999999']
LABEL={'S':'Polymer','F':'PCA-FTIR','S_noise':'S Gaussian','F_noise':'F Gaussian','F_rp':'FTIR random proj.','S_random':'Random Transformer*','Morgan':'Morgan*','Mean':'Train mean'}

def load(path,name):
    if not path.exists(): raise FileNotFoundError(f'Required upstream script: {path}')
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,np.ndarray) and x.ndim==0:return clean(x.item())
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.bool_):return bool(x)
    return x

def avg(x,axis=0):
    x=np.asarray(x,float); n=np.isfinite(x).sum(axis);return np.divide(np.nansum(x,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)

def stat(x):
    x=np.asarray(x,float);v=x[np.isfinite(x)];return {'mean':float(v.mean()) if len(v) else np.nan,'sd':float(v.std(ddof=1)) if len(v)>1 else (0. if len(v) else np.nan),'n':len(v),'per_seed':x.tolist()}

def standard(pair):
    x,z=(np.asarray(t,float) for t in pair);mu=x.mean(0);sd=x.std(0);sd=np.where(sd>EPS,sd,1.);return (x-mu)/sd,(z-mu)/sd

def eligible(x,smart,a):
    pos=(x>EPS).sum(0);neg=(x<=EPS).sum(0);ok=(x.std(0)>EPS)&(pos>=a.min_positive);ok[:smart]&=neg[:smart]>=a.min_positive;return ok

def pearson(x,y):
    x=np.asarray(x,float)-np.mean(x);y=np.asarray(y,float)-np.mean(y);den=np.linalg.norm(x)*np.linalg.norm(y);return float(x@y/den) if den>EPS else np.nan

def cka(x,y):
    x=x-x.mean(0);y=y-y.mean(0);den=np.linalg.norm(x.T@x,'fro')*np.linalg.norm(y.T@y,'fro');return float(np.linalg.norm(x.T@y,'fro')**2/den) if den>EPS else np.nan

def rsa(x,y):return pearson(rankdata(pdist(x)),rankdata(pdist(y)))

def centroids(x,g):
    _,inv=np.unique(g,return_inverse=True);out=np.zeros((inv.max()+1,x.shape[1]));np.add.at(out,inv,x);return out/np.bincount(inv)[:,None]

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','input-dir','checkpoint','audit-json','output-dir','reference-json','control-npz'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--attachment-mode',choices=['indexed','raw'],default='indexed')
    p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--dims',nargs='+',type=int,default=[4,8,12])
    for k,v in {'folds':5,'inner-folds':4,'threads':4,'batch-size':64,'poly-dim':32,'ftir-dim':24,'min-positive':5,'dpi':600,'random-controls':3,'permutations':100,'bootstrap':2000}.items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--probe-alpha',type=float,default=10.);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    # 4b compatibility attributes, identical to the preceding stage where relevant.
    a.skip_historical=True;a.skip_krr=False;a.iterations=400;a.alpha=10.;a.mapping_alpha=10.;a.regressor='ridge';a.strengths=[0.,.1,.25,.5,.75,1.]
    a.alphas=[.1,1,10];a.gammas=[.25,1,4];a.fg_weights=[.1,.25,.5];a.beta=.75;a.cca_dim=4;a.cca_reg=.25;a.control_alpha=10.;a.betas=[.25,.5,.75];a.f_weights=[.1,.25,.5];a.stability_repeats=4
    if a.folds<2 or min(a.threads,a.batch_size,a.poly_dim,a.ftir_dim,a.min_positive,a.dpi,a.random_controls,a.permutations,a.bootstrap)<1 or a.probe_alpha<=0 or len(set(a.seeds))!=len(a.seeds):p.error('Invalid parameters')
    return a

def optional_controls(a,d):
    out={};meta={'status':'not supplied','note':'Pretraining-specific gain cannot be established without a same-architecture random encoder control. Morgan needs the same polymer structures.'}
    if not a.control_npz:return out,meta
    with np.load(a.control_npz,allow_pickle=False) as z:
        ids=np.asarray(z['ids']).astype(str); wanted=np.asarray(d.ids).astype(str)
        if ids.ndim!=1 or len(set(ids))!=len(ids):raise ValueError('control NPZ ids must be unique and 1D')
        lookup={k:i for i,k in enumerate(ids)}
        if not set(wanted)<=set(lookup):raise ValueError('control NPZ missing matched item IDs')
        ix=[lookup[k] for k in wanted]
        for key,name in [('random_transformer','S_random'),('morgan','Morgan')]:
            if key in z:
                v=np.asarray(z[key],float)
                if v.ndim!=2 or len(v)!=len(ids) or v.shape[1]<1 or not np.isfinite(v).all():raise ValueError(f'Invalid control array {key}')
                out[name]=v[ix]
    if not out:raise ValueError('NPZ must contain random_transformer and/or morgan')
    return out,{'status':'provided; external construction not verified','path':str(Path(a.control_npz).resolve()),'shapes':{n:v.shape for n,v in out.items()},'note':'Verify that random Transformer has identical architecture/tokenization/pooling and no training; Morgan from same repeat units. PCA dimension matching is fold-local.'}

def fit_control(v,it,ie,k):
    x,z=v[it],v[ie]
    if x.shape[1]>k:
        pc=PCA(n_components=min(k,len(x)-1),svd_solver='full').fit(x);x,z=pc.transform(x),pc.transform(z)
    return standard((x,z))

def fold_data(b,d,a,tr,te):
    f=d.features(tr,te,a,'item');it=np.searchsorted(d.ids,f['ti']);ie=np.searchsorted(d.ids,f['vi'])
    assert np.array_equal(d.ids[it],f['ti']) and np.array_equal(d.ids[ie],f['vi'])
    assert len(np.unique(it))==len(it) and len(np.unique(ie))==len(ie)
    assert not set(d.groups[it])&set(d.groups[ie]);assert not set(it)&set(ie)
    for k in ('s','v'):
        assert len(f[k][0])==len(it) and len(f[k][1])==len(ie) and all(np.isfinite(x).all() for x in f[k])
    grid=b.grid(d.raw,tr);xt=b.agg(b.resample(d.raw,tr,grid),d.items[tr],f['ti']);xe=b.agg(b.resample(d.raw,te,grid),d.items[te],f['vi'])
    xt,xe=np.asarray(xt,float),np.asarray(xe,float)
    assert xt.shape==(len(it),len(grid)) and xe.shape==(len(ie),len(grid)) and np.isfinite(xt).all() and np.isfinite(xe).all()
    # Check the raw spectral branch uses the very same train PCA basis as upstream.
    raw_pc=b.pca(xt,a.ftir_dim);xp=raw_pc.transform(xt);ep=raw_pc.transform(xe);v=standard(f['v']);q=standard((xp,ep));verified=False
    if q[0].shape==v[0].shape:
        sign=np.where(np.sum(q[0]*v[0],axis=0)<0,-1.,1.)
        verified=bool(np.allclose(q[0]*sign,v[0],rtol=1e-5,atol=1e-7) and np.allclose(q[1]*sign,v[1],rtol=1e-5,atol=1e-7))
    if not verified:raise ValueError('FTIR PCA basis mismatch: raw FTIR control cannot be compared to upstream F. Inspect grid/resample/agg/pca and d.features.')
    return f,it,ie,xt,xe,verified

def probe(pair,x,smart,a):
    model=Ridge(alpha=a.probe_alpha).fit(pair[0],x);r=model.predict(pair[1]);bt=(x[:,:smart]>EPS).astype(float)
    binary=Ridge(alpha=a.probe_alpha).fit(pair[0],bt).predict(pair[1]) if smart else np.empty((len(r),0));return r,binary

def geom(S,F,C,g,rng,nperm):
    x,y,c=(centroids(v,g) for v in (S,F,C));ng=len(x)
    if ng<4:return {'groups':ng,'CKA':np.nan,'RSA':np.nan,'CKA_null':np.nan,'RSA_null':np.nan,'CKA_null95':np.nan,'RSA_null95':np.nan,'S_CKA':np.nan,'F_CKA':np.nan,'S_RSA':np.nan,'F_RSA':np.nan}
    cka_null=[];rsa_null=[];xr=rankdata(pdist(x));yr=rankdata(pdist(y));i,j=np.triu_indices(ng,1);dist=np.zeros((ng,ng));dist[i,j]=yr;dist[j,i]=yr
    for _ in range(nperm):
        z=rng.permutation(ng);cka_null.append(cka(x,y[z]));rsa_null.append(pearson(xr,dist[z[i],z[j]]))
    return {'groups':ng,'CKA':cka(x,y),'RSA':pearson(xr,yr),'CKA_null':avg(cka_null),'RSA_null':avg(rsa_null),'CKA_null95':float(np.nanquantile(cka_null,.95)) if np.isfinite(cka_null).any() else np.nan,'RSA_null95':float(np.nanquantile(rsa_null,.95)) if np.isfinite(rsa_null).any() else np.nan,'S_CKA':cka(x,c),'F_CKA':cka(y,c),'S_RSA':rsa(x,c),'F_RSA':rsa(y,c)}

def scores(X,pred,binpred,mask,smart,a):
    J=X.shape[1];res={k:np.full(J,np.nan) for k in ['R2','MAE','Spearman','AUROC','AUPRC','Prevalence']}
    for j in range(J):
        m=mask[:,j]&np.isfinite(pred[:,j]);x=X[m,j];y=pred[m,j]
        if len(x)<max(6,2*a.min_positive) or np.std(x)<=EPS or (x>EPS).sum()<a.min_positive or (j<smart and (x<=EPS).sum()<a.min_positive):continue
        res['R2'][j]=1-np.sum((x-y)**2)/np.sum((x-x.mean())**2);res['MAE'][j]=np.mean(np.abs(x-y));res['Spearman'][j]=pearson(rankdata(x),rankdata(y))
        if j<smart:
            t=(x>EPS).astype(int);s=binpred[m,j];res['Prevalence'][j]=t.mean()
            if np.isfinite(s).all():res['AUROC'][j]=roc_auc_score(t,s);res['AUPRC'][j]=average_precision_score(t,s)
    return res

def bootstrap_deltas(X,groups,runs,comparisons,a):
    # Resample whole union groups, using identical draws for all seeds/modalities.
    _,gi=np.unique(groups,return_inverse=True);G=gi.max()+1;J=X.shape[1];rng=np.random.default_rng(68317)
    w=rng.multinomial(G,np.full(G,1/G),size=a.bootstrap).astype(float)
    vals={k:[] for k in {n for pair in comparisons for n in pair}}
    for pred,valid in runs:
        def grouped(v):
            q=np.zeros((G,J));np.add.at(q,gi,v);return q
        n=w@grouped(valid.astype(float));sx=w@grouped(np.where(valid,X,0));sx2=w@grouped(np.where(valid,X*X,0));tss=sx2-np.divide(sx*sx,n,out=np.zeros_like(n),where=n>0)
        for k in vals:
            ss=w@grouped(np.where(valid,(X-pred[k])**2,0));r=np.divide(ss,tss,out=np.full_like(ss,np.nan),where=(tss>EPS)&(n>=max(6,2*a.min_positive)));vals[k].append(1-r)
    ans={}
    for u,v in comparisons:
        delta=avg(np.asarray(vals[u])-np.asarray(vals[v])); macro=avg(delta,axis=1)
        def ci(t):
            t=np.asarray(t,float);t=t[np.isfinite(t)];return {'lo':np.quantile(t,.025) if len(t) else np.nan,'hi':np.quantile(t,.975) if len(t) else np.nan,'valid_draws':len(t)}
        ans[u+' minus '+v]={'concept':[ci(delta[:,j]) for j in range(J)],'macro':ci(macro)}
    return ans

def run(b,p,d,X,a,extra):
    N,J=X.shape;smart=len(p.SMARTS);trusted=np.asarray(d.trusted,bool);allruns=[];metricruns=[];bootruns=[];foldlog=[];hashes={};georuns=[];support=[]
    assert smart<=J and np.array_equal(np.sort(d.ids),d.ids) and len(np.unique(d.ids))==N
    for seed in a.seeds:
        rng=np.random.default_rng(seed);pred={};binary={};valid=np.zeros((N,J),bool);seen=np.zeros(N,int);h=hashlib.sha256();gf=[]
        for fold,(tr,te) in enumerate(b.splits(d.rg,seed,a.folds)):
            assert not set(d.rg[tr])&set(d.rg[te]) and not set(d.items[tr])&set(d.items[te]);h.update(np.asarray(te,dtype='<i8').tobytes())
            f,it,ie,xt,xe,verified=fold_data(b,d,a,tr,te);seen[ie]+=1;x=X[it];ok=eligible(x,smart,a);valid[ie]=ok
            S,F=standard(f['s']),standard(f['v']);pairs={'S':S,'F':F};frng=np.random.default_rng(seed+1009*(fold+1));temporary={}
            for k,v in extra.items():pairs[k]=fit_control(v,it,ie,S[0].shape[1])
            for rep in range(a.random_controls):
                for name,dim in [('S_noise',S[0].shape[1]),('F_noise',F[0].shape[1])]:
                    v=frng.normal(size=(N,dim));temporary[f'{name}_{rep}']=standard((v[it],v[ie]))
                # Matched rank random orthonormal projection of the same raw FTIR grid.
                if xt.shape[1]<F[0].shape[1]:raise ValueError('FTIR grid dimension smaller than PCA rank')
                Q=np.linalg.qr(frng.normal(size=(xt.shape[1],F[0].shape[1])),mode='reduced')[0];temporary[f'F_rp_{rep}']=standard((xt@Q,xe@Q))
            predictions={k:probe(v,x,smart,a) for k,v in {**pairs,**temporary}.items()}
            predictions['Mean']=(np.broadcast_to(x.mean(0),(len(ie),J)),np.broadcast_to((x[:,:smart]>EPS).mean(0),(len(ie),smart)))
            for k,(v,z) in predictions.items():
                pred.setdefault(k,np.full((N,J),np.nan))[ie]=v;binary.setdefault(k,np.full((N,smart),np.nan))[ie]=z
            m=trusted[ie];c=standard((x,X[ie]))[1];geo=geom(S[1][m],F[1][m],c[m][:,ok],d.groups[ie][m],frng,a.permutations) if m.sum()>=4 and ok.any() else {'groups':len(np.unique(d.groups[ie][m]))};gf.append(geo)
            foldlog.append({'seed':seed,'fold':fold+1,'train_items':len(it),'test_items':len(ie),'trusted_test_items':int(m.sum()),'train_groups':len(np.unique(d.groups[it])),'test_groups':len(np.unique(d.groups[ie])),'eligible_concepts':ok,'S_dim':S[0].shape[1],'F_dim':F[0].shape[1],'control_dims':{k:v[0].shape[1] for k,v in pairs.items()},'spectral_basis_verified':verified,'geometry':geo})
            print(f'seed {seed} fold {fold+1}/{a.folds} | trusted={m.sum()} | concepts={ok.sum()}/{J} | CKA={geo.get("CKA",np.nan):.3f}',flush=True)
        if not np.all(seen==1):raise AssertionError('Each matched item must appear in test exactly once per seed')
        hkey=str(seed);hashes[hkey]=h.hexdigest();valid &= trusted[:,None]
        for k,v in pred.items():assert np.isfinite(v[trusted]).all(),f'OOF missing: {k}'
        rr={k:scores(X,v,binary[k],valid,smart,a) for k,v in pred.items()}
        # Random-control metrics are averaged over independent replicates, not predictions.
        # Bootstrap below uses individual control replicates and averages their R2 deltas.
        for name in ['S_noise','F_noise','F_rp']:
            rr[name]={m:avg([rr[f'{name}_{i}'][m] for i in range(a.random_controls)]) for m in rr['S']}
        shown=['S','F','S_noise','F_noise','F_rp','Mean']+list(extra)
        metricruns.append({k:rr[k] for k in shown});allruns.append(rr)
        # Fix common concept eligibility at original OOF support before resampling.
        mask=valid&np.isfinite(rr['S']['R2'])[None,:]&np.isfinite(rr['F']['R2'])[None,:]
        bootruns.append((pred,mask));support.append(valid.sum(0));georuns.append({k:avg([v.get(k,np.nan) for v in gf]) for k in ['CKA','RSA','CKA_null','RSA_null','CKA_null95','RSA_null95','S_CKA','F_CKA','S_RSA','F_RSA']})
    keys=list(metricruns[0]);metrics={k:{m:{name:stat([r[k][m][j] for r in metricruns]) for j,name in enumerate(p.NAMES)} for m in metricruns[0][k]} for k in keys}
    macros={k:{m:stat([avg(r[k][m]) for r in metricruns]) for m in ['R2','AUROC','AUPRC','Spearman']} for k in keys}
    comps=[('S','F')]+[('S',f'S_noise_{i}') for i in range(a.random_controls)]+[('F',f'F_rp_{i}') for i in range(a.random_controls)]+[('F',f'F_noise_{i}') for i in range(a.random_controls)]+[('S',k) for k in extra]
    boot=bootstrap_deltas(X,np.asarray(d.groups),bootruns,comps,a)
    # Primary paired contrast + optional matched encoder/Morgan contrasts; per-replicate CI for noise controls.
    delta={}
    for u,v in [('S','F'),('S','S_noise'),('F','F_noise'),('F','F_rp')]+[('S',k) for k in extra]:
        dd=np.asarray([r[u]['R2']-r[v]['R2'] for r in metricruns]);delta[u+' minus '+v]={'per_concept':{name:stat(dd[:,j]) for j,name in enumerate(p.NAMES)},'macro':stat(avg(dd,axis=1))}
    return {'metrics':metrics,'macro_metrics':macros,'paired_delta_R2':delta,'group_bootstrap_R2_delta':boot,'geometry':{k:stat([r[k] for r in georuns]) for k in georuns[0]},'fold_log':foldlog,'concept_support':{n:{'trusted_positive':int(((X[:,j]>EPS)&trusted).sum()),'trusted_negative':int(((X[:,j]<=EPS)&trusted).sum()),'eligible_OOF_items':support and [int(s[j]) for s in support]} for j,n in enumerate(p.NAMES)},'checks':{'partition_hashes':hashes,'structure_overlap':0,'complete_item_oof':True,'spectral_basis_verified_folds':sum(q['spectral_basis_verified'] for q in foldlog),'spectral_total_folds':len(foldlog)}}

def reference(root,a,r):
    if a.self_test:return {'status':'synthetic'}
    name='4_latent_5b_2_co2_property_relevant_shared_private_audit.json';path=Path(a.reference_json).resolve() if a.reference_json else root/'4_latent_5b_2_outputs'/name
    if not path.exists() and not a.reference_json:path=root/name
    if not path.exists():
        if a.reference_json:raise FileNotFoundError(path)
        return {'status':'reference not found','expected':str(path)}
    j=json.loads(path.read_text(encoding='utf-8-sig'));old=j.get('checks',{}).get('partition_hashes',{});new=r['checks']['partition_hashes'];matches={k:old[k]==v for k,v in new.items() if k in old}
    if not all(matches.values()):raise ValueError('Partition mismatch vs 5b_2: '+str(matches))
    cfg=j.get('config',{});same=all(cfg.get(k)==getattr(a,k) for k in ['poly_dim','ftir_dim','folds','attachment_mode','probe_alpha','min_positive']);diff={}
    for k in ['S','F']:
        for n,v in r['metrics'][k]['R2'].items():
            prior=j.get('chemical_decoding',{}).get(k,{}).get(n,{}).get('mean');now=v['mean']
            if prior is not None and np.isfinite(now):diff[k+'/'+n]=now-prior
    return {'status':'matched' if len(matches)==len(new) else 'partial/no matching seed IDs','path':str(path),'partition_matches':matches,'same_core_config':same,'probe_R2_delta_vs_5b_2':diff,'note':'Eligibility includes explicit held-out support checks; exact metric reproduction not assumed.'}

def plot(r,p,a,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8,'savefig.facecolor':'white','figure.facecolor':'white'})
    fig,axes=plt.subplots(3,4,figsize=(23,14),layout='constrained');ax=axes.ravel();M=r['metrics'];G=r['geometry'];D=r['paired_delta_R2'];K=list(M);F=[n for n in FOCUS if n in p.NAMES] or list(p.NAMES[:12]);lab=[SHORT[FOCUS.index(n)] if n in FOCUS else n for n in F];B=[n for n in F if n in p.NAMES[:len(p.SMARTS)]] or list(p.NAMES[:len(p.SMARTS)][:12]);bl=[SHORT[FOCUS.index(n)] if n in FOCUS else n for n in B]
    def hm(axis,metric,ns,labels,lo,hi):
        if not ns:axis.text(.5,.5,'No binary concepts',ha='center',transform=axis.transAxes);return
        z=np.array([[M[k][metric][n]['mean'] for k in K] for n in ns],float);c=plt.get_cmap('RdBu_r' if lo<0 else 'YlGnBu').copy();c.set_bad('#eeeeee');im=axis.imshow(np.ma.masked_invalid(z),aspect='auto',vmin=lo,vmax=hi,cmap=c);axis.set_xticks(range(len(K)),[LABEL[k] for k in K],rotation=45,ha='right');axis.set_yticks(range(len(ns)),labels);fig.colorbar(im,ax=axis,shrink=.7,label=metric)
    hm(ax[0],'R2',F,lab,-1,1);hm(ax[1],'AUROC',B,bl,0,1);hm(ax[2],'AUPRC',B,bl,0,1)
    macros=r['macro_metrics'];xx=np.arange(len(K));ax[3].bar(xx,[macros[k]['R2']['mean'] for k in K],yerr=np.nan_to_num([macros[k]['R2']['sd'] for k in K]),color=[COL[i%len(COL)] for i in xx],capsize=3);ax[3].set_xticks(xx,[LABEL[k] for k in K],rotation=40,ha='right');ax[3].set_ylabel('Macro OOF R²');ax[3].axhline(0,color='.5')
    dd=D['S minus F']['per_concept'];ci=r['group_bootstrap_R2_delta']['S minus F']['concept'];yy=np.arange(len(F));
    for i,n in enumerate(F):
        v=dd[n]['mean'];q=ci[p.NAMES.index(n)];ax[4].plot([q['lo'],q['hi']],[i,i],color=COL[0],lw=1.5);ax[4].scatter(v,i,color=COL[0] if v>=0 else COL[1],s=28,zorder=3)
    ax[4].set_yticks(yy,lab);ax[4].invert_yaxis();ax[4].axvline(0,color='.4',ls='--');ax[4].set_xlabel('Polymer − FTIR ΔR² | group bootstrap 95%')
    x=np.array([M['S']['R2'][n]['mean'] for n in p.NAMES]);y=np.array([M['F']['R2'][n]['mean'] for n in p.NAMES]);m=np.isfinite(x)&np.isfinite(y);ax[5].scatter(x[m],y[m],s=30,color=COL[0],alpha=.65);lo=min(-.05,np.min(np.r_[x[m],y[m]]) if m.any() else 0);ax[5].plot([lo,1],[lo,1],ls='--',color='.5');ax[5].axhline(0,color='.8');ax[5].axvline(0,color='.8');ax[5].set(xlabel='Polymer OOF R²',ylabel='FTIR OOF R²');
    for n in F:
        j=p.NAMES.index(n)
        if m[j]:ax[5].annotate(SHORT[FOCUS.index(n)] if n in FOCUS else n,(x[j],y[j]),fontsize=7,xytext=(3,3),textcoords='offset points')
    for i,metric in enumerate(['CKA','RSA']):
        axis=ax[6+i];keys=[metric,metric+'_null',metric+'_null95','S_'+metric,'F_'+metric];axis.bar(range(5),[G[k]['mean'] for k in keys],yerr=np.nan_to_num([G[k]['sd'] for k in keys]),color=[COL[0],COL[6],COL[6],COL[2],COL[1]],capsize=3);axis.set_xticks(range(5),['S–F','Shuffle','Shuffle 95%','S–Chem','F–Chem'],rotation=35,ha='right');axis.set_ylabel(metric+' (held-out group centroids)');axis.axhline(0,color='.5')
    support=r['concept_support'];ax[8].barh(yy,[support[n]['trusted_positive'] for n in F],color=COL[0],label='> 0');ax[8].barh(yy,[support[n]['trusted_negative'] for n in F],left=[support[n]['trusted_positive'] for n in F],color='#d5dbe1',label='≤ 0');ax[8].set_yticks(yy,lab);ax[8].invert_yaxis();ax[8].set_xlabel('Trusted items');ax[8].legend()
    for i,(k,q) in enumerate(D.items()):
        v=np.asarray(q['macro']['per_seed'],float);ax[9].scatter(i+np.linspace(-.12,.12,len(v)),v,s=25,color=COL[i%len(COL)]);ax[9].plot([i-.2,i+.2],[q['macro']['mean']]*2,color='black')
    ax[9].set_xticks(range(len(D)),[k.replace(' minus ',' − ') for k in D],rotation=35,ha='right');ax[9].axhline(0,color='.5');ax[9].set_ylabel('Paired seed macro ΔR²')
    # Compare AP against its own prevalence on identical OOF labels.
    if B:
        w=.25;z=np.arange(len(B));
        for i,k in enumerate(['S','F','Mean']):ax[10].bar(z+(i-1)*w,[M[k]['AUPRC'][n]['mean']-M[k]['Prevalence'][n]['mean'] for n in B],w,label=LABEL[k],color=COL[i])
        ax[10].set_xticks(z,bl,rotation=40,ha='right');ax[10].legend();ax[10].axhline(0,color='.5');ax[10].set_ylabel('AUPRC − prevalence')
    else:ax[10].text(.5,.5,'No binary concepts',ha='center',transform=ax[10].transAxes)
    ax[11].axis('off');c=r['coverage'];ch=r['checks'];lines=[f"Items / groups: {c['matched_items']} / {c['groups']}",f"Trusted A+B items: {c['AB_test_items']}",f"CV: {a.folds} folds × {len(a.seeds)} seeds",f"Latent dimensions: S={a.poly_dim} / F={a.ftir_dim}",f"Ridge alpha={a.probe_alpha:g}; bootstrap={a.bootstrap}",f"FTIR PCA verified: {ch['spectral_basis_verified_folds']}/{ch['spectral_total_folds']}",f"5b_2 partitions: {r['reference_5b_2_check']['status']}",f"External controls: {r['external_controls']['status']}",'No CO2 target used by probes.','No pretraining-specific claim without random encoder.','Seed SD / conditional bootstrap ≠ independent trials.','CKA/RSA ≠ chemical or causal equivalence.'];ax[11].text(.02,.98,'\n'.join(lines),va='top',transform=ax[11].transAxes,fontsize=10,linespacing=1.55)
    titles=['Chemical count / descriptor decoding','SMARTS presence AUROC','SMARTS presence AUPRC','Macro semantic decoding','Paired concept advantage','Shared vs modality-specific decoding','Linear representation alignment','Distance geometry alignment','Concept support','Paired control comparisons','Binary decoding over prevalence','Audit and limitations']
    for i,z in enumerate(ax):z.set_title(f'{chr(97+i)}  {titles[i]}',loc='left',fontweight='bold');z.spines[['top','right']].set_visible(False)
    fig.suptitle('4_latent_6a | CO2 cohort | Dual-modal chemical semantic probing\nD4 matched | A+B evaluation | frozen features | grouped OOF'+(' | SYNTHETIC' if a.self_test else ''),fontsize=19,fontweight='bold');fig.savefig(path,dpi=a.dpi);plt.close(fig)

def synthetic(a):
    from types import SimpleNamespace
    rng=np.random.default_rng(735);N=120;groups=np.arange(N)//2;ids=np.arange(N);C=rng.normal(size=(60,8))[groups]+.1*rng.normal(size=(N,8));X=np.column_stack([(C[:,:4]>.15).astype(float),np.maximum(C[:,4:]+1.5,0)])
    S=C@rng.normal(size=(8,18))+.7*rng.normal(size=(N,18));raw=C@rng.normal(size=(8,48))+.9*rng.normal(size=(N,48));d=SimpleNamespace(ids=ids,groups=groups,rg=groups,items=ids,raw=raw,trusted=np.arange(N)%7!=0)
    def pc(x,k):return PCA(n_components=k,svd_solver='full').fit(x)
    def features(tr,te,a,mode):
        s=pc(S[tr],a.poly_dim);f=pc(raw[tr],a.ftir_dim);return {'ti':ids[tr],'vi':ids[te],'s':(s.transform(S[tr]),s.transform(S[te])),'v':(f.transform(raw[tr]),f.transform(raw[te]))}
    d.features=features
    def splits(g,seed,k):
        u=np.random.default_rng(seed).permutation(np.unique(g))
        for test in np.array_split(u,k):
            m=np.isin(g,test);yield np.flatnonzero(~m),np.flatnonzero(m)
    def agg(x,items,wanted):return np.array([x[items==i].mean(0) for i in wanted])
    b=SimpleNamespace(splits=splits,grid=lambda raw,tr:np.linspace(400,4000,raw.shape[1]),resample=lambda raw,ix,g:raw[ix],agg=agg,pca=pc)
    p=SimpleNamespace(NAMES=['carbonyl','ester','amide','ether','aromatic_atom_frac','ring_atom_frac','backbone_atom_frac','tpsa_per_heavy'],SMARTS=['carbonyl','ester','amide','ether'],chemistry_tests=lambda:{'synthetic':True})
    return b,p,d,X

def main():
    a=parse();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent
    print(f'[{STAGE}] v1.0',flush=True)
    ap=Path(a.audit_json).resolve() if a.audit_json else root/'4_latent_2b_1_outputs/4_latent_2b_1_co2_extended_annotation_recovery.json'
    if not ap.exists() and not a.audit_json:ap=root/ap.name
    a.audit_json=str(ap)
    if a.self_test:
        a.seeds=[40,42];a.folds=3;a.poly_dim=10;a.ftir_dim=10;a.min_positive=3;a.random_controls=2;a.permutations=25;a.bootstrap=100;a.dpi=100;a.threads=2
    with threadpool_limits(limits=a.threads):
        if a.self_test:b,p,d,X=synthetic(a);source={'synthetic':True,'note':'Standalone mock of 4b/5a contracts; not an upstream integration test.'}
        else:
            b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','base4b6a');p=load(root/'4_latent_5a_chemical_latent_probing.py','probe5a6a');d,_,source=b.read(a,root);X,_=p.read_descriptors(ap,d.ids)
        X=np.asarray(X,float);assert X.shape==(len(d.ids),len(p.NAMES)) and np.isfinite(X).all()
        extra,meta=optional_controls(a,d);r=run(b,p,d,X,a,extra)
    r.update(stage=STAGE,revision='v1.0',target='RDKit chemical concepts; CO2 matched cohort only',config=vars(a),source=source,external_controls=meta,coverage={'matched_items':len(d.ids),'spectra':len(d.raw),'groups':len(np.unique(d.groups)),'AB_test_items':int(np.sum(d.trusted)),'descriptors':len(p.NAMES),'SMARTS_concepts':len(p.SMARTS)},descriptor_names=list(p.NAMES),SMARTS_names=list(p.NAMES[:len(p.SMARTS)]),chemistry_checks=p.chemistry_tests(),protocol={
      'cohort':'Reuse 4b D4 item features, union grouping, same outer splits; all eligible training items, trusted A+B test items. CO2 is cohort designation only, not a probe target. Frozen upstream structure features S and PCA FTIR F.',
      'probe':'Fixed Ridge alpha 10 by default, common standardization fit on outer train. Predict original counts/descriptors; separate Ridge scores trained on SMARTS presence (count > EPS). First len(SMARTS) descriptor ordering follows 5b_2. No outer tuning. Binary scores not calibrated probabilities.',
      'eligibility':'Train mask follows 5b_2: variation, sufficient positives, sufficient negatives for SMARTS. OOF metrics require support and variance in pooled trusted items. Same concept-specific mask across models. R2 is unbounded below; heatmap clips to [-1,1], JSON retains raw values. Macro averages eligible concepts equally and seed SD is descriptive.',
      'controls':'Independent Gaussian item features of matched dimensions, raw FTIR random orthonormal projections of matched rank, plus fold train mean / prevalence. Random controls averaged at metric level across replicates, not ensembling or choosing the best. Optional random Transformer and Morgan arrays require external provenance; train-only PCA if dimension exceeds S. A Gaussian control is not a randomly initialized encoder.',
      'geometry':'Linear CKA and Spearman RSA on standardized held-out union-group centroids, no pooling across inconsistent fold coordinate bases. Same test groups and per-fold shuffled pairing null; summary equal-fold then equal-seed mean. Chemical geometry uses train-standardized eligible descriptors; no probe is used for CKA/RSA. Shuffle 95% is averaged foldwise null quantile, not an inferential threshold for aggregate. CKA finite-sample bias not eliminated.',
      'bootstrap':'Paired union-group resampling of fixed OOF residuals, common group draws across seeds and models. Per-concept R2 and macro delta percentile interval; skips draws with insufficient variation/support. Conditional on fitted models/partitions, not full retraining or independent trials; no multiple-comparison adjusted significance. Random controls have per-replicate bootstrap contrasts.',
      'spectral':'Train raw grid, aggregate item spectra; verify both train and test FTIR PCA scores up to component sign/scale/offset before constructing random projection control. Failure stops rather than mixing representations.',
      'limits':'Decoding establishes accessible information, not causal chemical explanation. Shared decoding and CKA/RSA do not establish identical concepts. No structure-to-spectrum mapping or CO2 property optimization in 6a. Without random encoder matched control, no attribution to pretraining specifically. RDKit semantics depend on upstream structure annotation fidelity.'})
    r['reference_5b_2_check']=reference(root,a,r)
    out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_6a_self_test_outputs' if a.self_test else '4_latent_6a_outputs');out.mkdir(parents=True,exist_ok=True);j=out/(STEM+'.json');im=out/(STEM+'.png');plot(r,p,a,im);j.write_text(json.dumps(clean(r),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(f'[done] {j} ({j.stat().st_size/1024:.1f} KiB)\n{im}',flush=True)
if __name__=='__main__':main()
