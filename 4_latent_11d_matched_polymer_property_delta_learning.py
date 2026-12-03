#!/usr/bin/env python3
"""11d: signed matched-polymer permeability changes; endpoint-disjoint CV.
Primary input: 11c JSON + original upstream data/checkpoint for native S.
--cached-geometry is an explicitly diagnostic distance-PCA reconstruction mode.
One PNG + compact JSON; no physical labels, no supervised test transformations.
"""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, hashlib, importlib.util, itertools, json, sys
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STAGE='4_latent_11d_matched_polymer_property_delta_learning'
PREV='4_latent_11c_matched_polymer_latent_change_audit'
EPS=1e-12
SPACES=['C','S','F','CS','CF','SF','CSF','R','CSR','Fraw']
ALPHAS=(.01,.1,1.,10.)
GAMMAS=(.25,1.,4.)
COLORS=['#406d9b','#228577','#bd8842']

def load(p,n):
    p=Path(p);s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m

def plain(x):
    if isinstance(x,np.ndarray):return plain(x.tolist())
    if isinstance(x,np.generic):return plain(x.item())
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    if isinstance(x,float):return round(x,8) if np.isfinite(x) else None
    return x

def locate(root,explicit,rel,name):
    if explicit:return Path(explicit).resolve()
    p=root/rel/name;return p if p.is_file() else root/name

def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def args():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','reference-11c','output-dir','input-dir','checkpoint','audit-json'):p.add_argument('--'+k)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--threads',type=int,default=4);p.add_argument('--poly-dim',type=int,default=32);p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--dpi',type=int,default=300);p.add_argument('--translator-alpha',type=float,default=1.);p.add_argument('--cat-iterations',type=int,default=150);p.add_argument('--skip-catboost',action='store_true');p.add_argument('--cached-geometry',action='store_true',help='Diagnostic only: train-fold distance PCA of cached native S distances; no checkpoint required.');p.add_argument('--grade-a-only',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.folds<3 or a.inner_folds<2 or len(set(a.seeds))!=len(a.seeds) or min(a.threads,a.poly_dim,a.ftir_dim,a.bootstrap,a.dpi,a.translator_alpha,a.cat_iterations)<=0:p.error('Invalid config')
    return a

def read_inputs(a,root):
    p=locate(root,a.reference_11c,'4_latent_11c_outputs',PREV+'.json');j=json.loads(p.read_text(encoding='utf-8-sig'));g=np.asarray(j['group_ids'],int);y=np.asarray(j['CO2_log10_reference'],float);C=np.asarray(j['rdkit_raw_group_descriptors'],float);F=np.asarray(j['group_FTIR_measured'],float);grid=np.asarray(j['spectral_grid'],float)
    if j['stage']!=PREV or j['config']['target']!=a.target or j['checks'].get('synthetic_representations') or j['reference_11b']['status']!='matched':raise ValueError('Need real, matched 11c result')
    pairs=[q for q in j['matched_pairs'] if q['type']=='strict_single_site' and not q['match']['ambiguous_transform'] and (q['both_grade_A'] or not a.grade_a_only)]
    E=np.asarray([[q['i'],q['j']] for q in pairs],int);assert len(np.unique(np.sort(E,axis=1),axis=0))==len(E) and np.all(E[:,0]!=E[:,1]);assert all(q['same_backbone'] and g[q['i']]==q['group_A'] and g[q['j']]==q['group_B'] and not j['group_metadata'][q['i']]['ambiguous_group'] and not j['group_metadata'][q['j']]['ambiguous_group'] for q in pairs)
    np.testing.assert_allclose(y[E[:,1]]-y[E[:,0]],[q['delta_log10_CO2'] for q in pairs],rtol=0,atol=3e-7)
    D=np.asarray(j['alternate_distances']['S_full_native'],float)
    source={'reference_11c':str(p),'sha256':hashfile(p),'upstream_hashes':{k:j['source'].get(k) for k in ['audit_sha256','checkpoint_sha256']},'11c_checks':j['checks'],'raw_C_F_origin':'11c group-level pre-PCA arrays, seven-decimal serialization','source_mode':'cached distance PCA diagnostic' if a.cached_geometry else 'native pretrained S reload'}
    if a.cached_geometry:
        S=None;assert D.shape==(len(g),len(g));assert np.allclose(D,D.T) and np.allclose(np.diag(D),0)
    else:
        # Match exactly the original 11c loader and aggregate the same group IDs.
        u=load(root/'4_latent_7a_task_specific_latent_sensitivity.py','up7a11d');b=load(root/'4_latent_4b_paper_benchmark_reassessment.py','up4b11d')
        opts=dict(j['config']);opts.update(device=a.device,threads=a.threads,root=str(root),skip_historical=True,self_test=False)
        opts['audit_json']=str(locate(root,a.audit_json,'4_latent_2b_1_outputs','4_latent_2b_1_co2_extended_annotation_recovery.json'))
        # If supplied use explicit overrides, otherwise let historical loader discover local paths.
        opts['checkpoint']=a.checkpoint;opts['input_dir']=a.input_dir
        old=argparse.Namespace(**opts);d,_,src=b.read(old,root);Y,lsrc=u.read_labels(d,src,old);common,cov=u.coverage(d,Y,old.gases);ids=d.ids[common];ig=d.groups[common]
        assert np.array_equal(np.unique(ig),g) and list(ids)==j['source']['coverage']['common_item_ids']
        for k in ['audit_sha256','checkpoint_sha256']:assert src[k]==j['source'][k],k
        assert lsrc['sha256']==j['source']['label_source']['sha256']
        S=np.stack([np.asarray(d.emb[common])[ig==k].mean(0) for k in g]);yy=np.array([np.asarray(d.y[common])[ig==k].mean() for k in g]);np.testing.assert_allclose(yy,y,atol=3e-7,rtol=0)
        if not np.isfinite(S).all():raise ValueError('Native transformer embeddings unexpectedly nonfinite')
        np.testing.assert_allclose(cdist(S,S),D,rtol=2e-5,atol=2e-5);source['native_distance_match']=True
    return C,S,F,D,y,g,grid,pairs,source

def synthetic():
    rng=np.random.default_rng(1);n=60;C=rng.normal(size=(n,10));S=rng.normal(size=(n,35));grid=np.arange(600.,3601.,5.);f=rng.normal(size=(n,5));basis=rng.normal(size=(5,len(grid)));F=f@basis+.15*rng.normal(size=(n,len(grid)));y=.5*C[:,0]+1.2*f[:,0]+.1*rng.normal(size=n);g=np.arange(n);pairs=[]
    for i in range(n):
        for k in (1,2,5):
            j=(i+k)%n
            if i<j:pairs.append({'i':i,'j':j,'group_A':i,'group_B':j,'transform':'synthetic '+str(k),'match':{'attachment_environment':'synthetic'},'both_grade_A':True})
    return C,S,F,cdist(S,S),y,g,grid,pairs,{'source_mode':'synthetic'}

def fit_pca(X,t,e,k=None,standard=False):
    x=X[t];z=X[e];mask=np.isfinite(x).sum(0)>=2;cols=np.flatnonzero(mask);x=x[:,mask];z=z[:,mask];med=np.nanmedian(np.where(np.isfinite(x),x,np.nan),0);x=np.where(np.isfinite(x),x,med);z=np.where(np.isfinite(z),z,med);keep=x.std(0)>1e-10;cols=cols[keep];x=x[:,keep];z=z[:,keep];mu=x.mean(0);x=x-mu;z=z-mu
    if not len(cols):raise ValueError('No variable features')
    if k is not None:
        p=PCA(n_components=min(k,len(t)-1,len(cols)),svd_solver='full').fit(x);x=p.transform(x);z=p.transform(z);B=p.components_.T
    else:B=np.eye(len(cols)) if standard else None
    if standard:
        sd=np.maximum(x.std(0),1e-10);x=x/sd;z=z/sd;B=B/sd if B is not None else None
    scale=max(np.sqrt(np.mean(np.sum(x*x,1))),EPS);x=x/scale;z=z/scale
    return x,z,({'cols':cols,'B':B/scale} if B is not None else None)

def distance_pca(D,t,e,k):
    # Classical PCA from *training* centered Gram. Test coordinates are
    # Nyström/out-of-sample projection from test-to-train distances only.
    A=D[np.ix_(t,t)]**2;B=D[np.ix_(e,t)]**2;row=A.mean(1);grand=A.mean();G=-.5*(A-row[:,None]-row[None,:]+grand);H=-.5*(B-B.mean(1)[:,None]-row[None,:]+grand)
    w,V=np.linalg.eigh(G);idx=np.argsort(w)[::-1];idx=idx[w[idx]>max(w.max()*1e-9,1e-10)][:k];w=w[idx];V=V[:,idx];x=V*np.sqrt(w);z=H@V/np.sqrt(w);q=max(np.sqrt(np.mean(np.sum(x*x,1))),EPS);return x/q,z/q,None

def edges_in(E,nodes):return np.flatnonzero(np.isin(E,nodes).all(1))

def split_edges(E,k,seed):
    """Cover every edge once: within-block and between-block test cells.
    Train excludes union of the two selected blocks, including unused nodes.
    Partition chosen by topology only, never y."""
    nodes=np.unique(E);rng=np.random.default_rng(seed);best=None;bestscore=-np.inf
    for _ in range(180):
        blocks=np.array_split(rng.permutation(nodes),k);lab={v:i for i,b in enumerate(blocks) for v in b};labels=np.array([[lab[v] for v in row] for row in E]);lo=labels.min(1);hi=labels.max(1);cells=[]
        for i,j in itertools.combinations_with_replacement(range(k),2):
            ve=np.flatnonzero((lo==i)&(hi==j));tr=np.flatnonzero(~np.isin(labels,[i,j]).any(1))
            if len(ve):cells.append((tr,ve,(i,j)))
        mn=min(len(x[0]) for x in cells);score=mn-.01*np.std([len(x[1]) for x in cells]);
        if score>bestscore:bestscore=score;best=(cells,blocks)
        if mn>=max(12,int(.23*len(E))):break
    cells,blocks=best
    if min(len(x[0]) for x in cells)<8:raise ValueError('Too few training edges; increase --folds or use more pairs')
    assert np.array_equal(np.sort(np.concatenate([v for _,v,_ in cells])),np.arange(len(E)))
    return cells,blocks

def inner_splits(E,tr,k,seed):
    rng=np.random.default_rng(seed);nodes=np.unique(E[tr]);ret=[];seen=set()
    for _ in range(2000):
        m=max(4,int(round(.38*len(nodes))));held=rng.choice(nodes,m,replace=False);a=tr[~np.isin(E[tr],held).any(1)];b=tr[np.isin(E[tr],held).all(1)];key=tuple(b)
        if len(a)>=5 and len(b)>=3 and key not in seen:
            seen.add(key);ret.append((a,b))
            if len(ret)==k:return ret
    raise ValueError('Cannot form endpoint-separated inner validation; increase --folds or cohort')

def diffs(z,ids,E):
    lookup={v:i for i,v in enumerate(ids)};ix=np.array([[lookup[v] for v in row] for row in E]);return z[ix[:,1]]-z[ix[:,0]]

def linear_map(x,y,alpha):
    if len(x)==0:return np.zeros((x.shape[1],y.shape[1]))
    return x.T@solve(x@x.T+alpha*np.eye(len(x)),y,assume_a='pos') if x.shape[1]>len(x) else solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@y,assume_a='pos')

def rms(x):return max(np.sqrt(np.mean(np.sum(x*x,1))),EPS)

def feature_set(C,S,F,D,E,tr,te,a):
    t=np.unique(E[tr]);v=np.unique(E[te]);assert not np.intersect1d(t,v).size
    maps={};zs={};ze={};xt={};xe={};sc={}
    for name,X,k,standard in [('C',C,None,True),('S',S,a.poly_dim,False),('F',F,a.ftir_dim,False)]:
        z,q,mp=distance_pca(D,t,v,k) if name=='S' and S is None else fit_pca(X,t,v,k,standard)
        zs[name]=z;ze[name]=q;d=diffs(z,t,E[tr]);e=diffs(q,v,E[te]);s=rms(d);xt[name]=d/s;xe[name]=e/s;sc[name]=s;maps[name]=mp
    p,q,_=fit_pca(F,t,v,None,False);d=diffs(p,t,E[tr]);e=diffs(q,v,E[te]);s=rms(d);xt['Fraw']=d/s;xe['Fraw']=e/s
    # In each training residual, exclude every pair touching either endpoint.
    # The fold's unsupervised PCA basis is fixed for consistent residual coordinates.
    # Outer test coordinates never enter fitting, including the translator.
    x=np.c_[xt['C'],xt['S']]/np.sqrt(2);z=np.c_[xe['C'],xe['S']]/np.sqrt(2);ft=xt['F'];fe=xe['F'];mp=linear_map(x,ft,a.translator_alpha);pred=z@mp
    cf=np.zeros_like(ft);sizes=[]
    for i,row in enumerate(E[tr]):
        ok=~np.isin(E[tr],row).any(1);sizes.append(int(ok.sum()));cf[i]=x[i]@linear_map(x[ok],ft[ok],a.translator_alpha)
    r=ft-cf;re=fe-pred;s=rms(r);xt['R']=r/s;xe['R']=re/s;sc['R']=s
    transfer={}
    for k in ['C','S','CS']:
        l,z0=(x,z) if k=='CS' else (xt[k],xe[k]);pr=z0@linear_map(l,ft,a.translator_alpha);transfer[k]=(float(np.sum((fe-pr)**2)),float(np.sum(fe**2)))
    for k in ['CS','CF','SF','CSF','CSR']:
        xt[k]=np.column_stack([xt[i] for i in k])/np.sqrt(len(k));xe[k]=np.column_stack([xe[i] for i in k])/np.sqrt(len(k))
    return xt,xe,{'Fmap':maps['F'],'scales':sc,'transfer':transfer,'train_nodes':t,'test_nodes':v,'min_residual_map_edges':min(sizes),'zs':zs,'ze':ze}

def odd_kernel(x,z,gamma):
    # Positive semidefinite odd projection of RBF; exact antisymmetry.
    return .5*(np.exp(-gamma*cdist(z,x,'sqeuclidean'))-np.exp(-gamma*cdist(z,-x,'sqeuclidean')))

def fit_predict(x,z,y,model,param,a,seed):
    if model=='Ridge':
        w=linear_map(x,y[:,None],param[0])[:,0];return z@w,w
    if model=='KRR':
        al,ga=param;K=odd_kernel(x,x,ga);K=(K+K.T)/2;w=solve(K+al*np.eye(len(x)),y,assume_a='pos');return odd_kernel(x,z,ga)@w,None
    from catboost import CatBoostRegressor
    yy=np.r_[y,-y];xx=np.r_[x,-x];m=CatBoostRegressor(iterations=a.cat_iterations,depth=3,learning_rate=.05,l2_leaf_reg=5,random_seed=int(seed)%2147483647,thread_count=1,verbose=False,allow_writing_files=False).fit(xx,yy)
    return (m.predict(z)-m.predict(-z))/2,None

def metric(y,p):
    d=np.sum(y*y);s=np.sum((y-p)**2);var=np.sum((y-y.mean())**2);nz=np.abs(y)>1e-10
    return {'zero_skill':1-s/max(d,EPS),'R2':1-s/max(var,EPS),'MAE':np.mean(abs(y-p)),'RMSE':np.sqrt(np.mean((y-p)**2)),'direction_accuracy':np.mean((np.sign(y[nz])==np.sign(p[nz]))) if nz.any() else np.nan,'signed_spearman':spearmanr(y,p).statistic if np.std(p)>EPS else np.nan}

def boot(y,p,q,E,a,seed=202611):
    # Node/pigeonhole bootstrap: pairs receive product of endpoint multiplicities.
    # Same node weights across seeds; no iid edge or seed resampling.
    ns=np.unique(E);index=np.searchsorted(ns,E);rng=np.random.default_rng(seed);w=rng.multinomial(len(ns),np.ones(len(ns))/len(ns),size=a.bootstrap);w=w[:,index[:,0]]*w[:,index[:,1]];d=(q-y[None,:])**2-(p-y[None,:])**2;d=d.mean(0);den=w@(y*y);v=(w@d)/np.where(den>EPS,den,np.nan);return {'gain':float(d.sum()/max((y*y).sum(),EPS)),'CI95':np.nanpercentile(v,[2.5,97.5]),'positive_seeds':int(np.sum(np.sum((q-y)**2-(p-y)**2,1)>0))}

def attribution(w,key,info,xt,nwave):
    if key=='F':v=w/info['scales']['F']
    elif key=='R':v=w/(info['scales']['R']*info['scales']['F'])
    elif key in ('CSF','CSR'):
        n=xt['F' if key=='CSF' else 'R'].shape[1];v=w[-n:]/np.sqrt(3)/info['scales']['F'];v=v/(info['scales']['R'] if key=='CSR' else 1)
    else:return None
    mp=info['Fmap'];r=np.zeros(nwave);r[mp['cols']]=mp['B']@v;return r

def run(C,S,F,D,y,g,grid,pairs,a,source):
    E=np.array([[q['i'],q['j']] for q in pairs],int);dy=y[E[:,1]]-y[E[:,0]];ns=len(a.seeds);ne=len(E);models=['Ridge','KRR']+([] if a.skip_catboost else ['CatBoost']);keys=[m+'|'+k for m in models for k in SPACES]+['zero','transform_mean']+['absoluteRidge|'+k for k in ['C','S','F','CSF']];pred={k:np.full((ns,ne),np.nan) for k in keys};counts=np.zeros((ns,ne),int);transfer=defaultdict(list);maps=defaultdict(list);folds=[];params=Counter();transform=[q['transform']+' @ '+q['match']['attachment_environment'] for q in pairs];grids={'Ridge':[(a0,) for a0 in ALPHAS],'KRR':list(itertools.product(ALPHAS,GAMMAS))}
    for si,seed in enumerate(a.seeds):
        cells,blocks=split_edges(E,a.folds,seed)
        for fi,(tr,te,cell) in enumerate(cells):
            inn=inner_splits(E,tr,a.inner_folds,seed*1000+fi);assert not np.intersect1d(E[tr],E[te]).size;assert all(not np.intersect1d(E[it],E[iv]).size and np.isin(it,tr).all() and np.isin(iv,tr).all() for it,iv in inn);loss={(m,k):np.zeros(len(grids[m])) for m in grids for k in SPACES}
            for it,iv in inn:
                X,Z,_=feature_set(C,S,F,D,E,it,iv,a)
                for k in SPACES:
                    for m in grids:
                        for pi,par in enumerate(grids[m]):
                            pp,_=fit_predict(X[k],Z[k],dy[it],m,par,a,seed);loss[m,k][pi]+=np.sum((pp-dy[iv])**2)
            X,Z,info=feature_set(C,S,F,D,E,tr,te,a);frec={'seed':seed,'cell':cell,'held_out_blocks_group_ids':g[np.concatenate([blocks[z] for z in sorted(set(cell))])],'train_pairs':tr,'test_pairs':te,'train_group_ids':g[info['train_nodes']],'test_group_ids':g[info['test_nodes']],'inner_pairs':[{'train':it,'validation':iv} for it,iv in inn],'min_residual_map_edges':info['min_residual_map_edges'],'params':{}}
            for k in SPACES:
                for m in models:
                    par=grids[m][int(np.argmin(loss[m,k]))] if m in grids else ()
                    pp,w=fit_predict(X[k],np.r_[Z[k],-Z[k]],dy[tr],m,par,a,seed+fi);pp,rev=np.split(pp,2);np.testing.assert_allclose(pp,-rev,atol=1e-9,rtol=1e-9);name=m+'|'+k;pred[name][si,te]=pp;frec['params'][name]=par;params[name+'|'+str(par)]+=1
                    if m=='Ridge' and k in ('F','R','CSF','CSR'):
                        r=attribution(w,k,info,X,len(grid));maps[k].append((len(te),r))
            # Absolute-property model difference: fit once on unique train endpoints,
            # never on either held-out endpoint; fixed regularization explicit.
            t,v=info['train_nodes'],info['test_nodes'];zs=info['zs'];ze=info['ze']
            for k in ['C','S','F','CSF']:
                x=np.column_stack([zs[i] for i in k])/np.sqrt(len(k));z=np.column_stack([ze[i] for i in k])/np.sqrt(len(k));m=Ridge(alpha=1.).fit(x,y[t]);pred['absoluteRidge|'+k][si,te]=diffs(m.predict(z)[:,None],v,E[te]).ravel()
            means=defaultdict(list)
            for i in tr:means[transform[i]].append(dy[i])
            pred['zero'][si,te]=0;pred['transform_mean'][si,te]=[np.mean(means[transform[i]]) if means[transform[i]] else 0. for i in te];frec['known_transform_test_pairs']=sum(bool(means[transform[i]]) for i in te)
            for k,(err,den) in info['transfer'].items():transfer[k].append({'seed':seed,'cell':cell,'sse':err,'zero_sse':den})
            counts[si,te]+=1;folds.append(frec)
        print(f'[11d] seed {seed}: {len(cells)} outer cells, {ne} test edges covered',flush=True)
    assert np.all(counts==1) and all(np.isfinite(p).all() for p in pred.values())
    scores={};subsets={'all':np.ones(ne,bool),'grade_A':np.array([q['both_grade_A'] for q in pairs],bool)}
    for k,p in pred.items():
        ms=[metric(dy,v) for v in p];scores[k]={'mean':{n:np.nanmean([s[n] for s in ms]) if np.isfinite([s[n] for s in ms]).any() else np.nan for n in ms[0]},'per_seed':ms,'grade_A':{n:np.nanmean([metric(dy[subsets['grade_A']],v[subsets['grade_A']])[n] for v in p]) for n in ['zero_skill','MAE','direction_accuracy']} if subsets['grade_A'].sum()>1 else {}}
    gain={}
    for m in models:
        for k,b in [('F','C'),('F','S'),('CSF','CS'),('CSR','CS'),('CSR','CSF'),('R','F'),('Fraw','F')]:gain[m+'|'+k+'-'+b]=boot(dy,pred[m+'|'+k],pred[m+'|'+b],E,a)
    mm={}
    for k,vs in maps.items():
        wt=np.array([v[0] for v in vs]);W=np.array([v[1] for v in vs]);norm=np.linalg.norm(W,axis=1);Wn=W/np.maximum(norm[:,None],EPS);energy=np.average(Wn**2,axis=0,weights=wt);signed=np.average(Wn,axis=0,weights=wt);mm[k]={'energy':energy,'mean_signed_unit_weight':signed,'signed_agreement':np.average(np.sign(Wn),axis=0,weights=wt),'median_abs_weight':np.median(abs(W),axis=0),'fold_count':len(vs),'top_wavenumbers':grid[np.argsort(energy)[-12:][::-1]]}
    tskill={k:{'pooled_zero_skill':1-sum(x['sse'] for x in v)/max(sum(x['zero_sse'] for x in v),EPS),'per_seed':[1-sum(x['sse'] for x in v if x['seed']==s)/max(sum(x['zero_sse'] for x in v if x['seed']==s),EPS) for s in a.seeds]} for k,v in transfer.items()}
    # Transformation-specific performance: no independent significance claims.
    summary={}
    for k,n in Counter(transform).most_common():
        if n<3:continue
        ix=np.flatnonzero(np.array(transform)==k);summary[k]={'n':len(ix),'endpoints':len(np.unique(E[ix])),'pair_indices':ix,'mean_observed_delta':dy[ix].mean(),'MAE':{m:float(np.mean(abs(pred[m][:,ix]-dy[ix]))) for m in ['Ridge|C','Ridge|S','Ridge|F','KRR|C','KRR|S','KRR|F','Ridge|CSR']}}
    return {'stage':STAGE,'revision':'v1.0','config':vars(a),'source':source,'group_ids':g,'pair_count':ne,'endpoint_count':len(np.unique(E)),'pairs':[{k:q.get(k) for k in ['i','j','group_A','group_B','transform','both_grade_A']}|{'environment':q['match']['attachment_environment']} for q in pairs],'observed_delta':dy,'models':models,'spaces':SPACES,'metrics':scores,'paired_gains':gain,'spectral_transfer':tskill,'spectral_grid':grid,'spectral_attribution':mm,'transformation_summary':summary,'OOF_predictions':pred,'outer_cells':folds,'parameter_counts':dict(params),'checks':{'endpoint_disjoint_outer_and_inner':True,'each_pair_once_per_seed':True,'all_predictions_finite':True,'antisymmetry_checked_all_delta_models':True,'min_train_pairs':min(len(x['train_pairs']) for x in folds),'min_test_pairs':min(len(x['test_pairs']) for x in folds),'min_residual_map_pairs':min(x['min_residual_map_edges'] for x in folds),'cached_geometry_diagnostic':a.cached_geometry,'n_outer_cells':len(folds)},'protocol':{'splits':'Five blocks of matched polymer endpoints; all nonempty unordered block pairs evaluated. Within block test uses 80% nodes for training, cross-block test uses 60% before dropping isolated nodes. Each edge once per seed; train excludes both held-out blocks; inner validation repeated endpoint holdouts, topology only. Not historical 5-fold absolute-property partitions.','models':'Ridge/KRR nested SSE alpha/gamma; fixed CatBoost depth3 with plus/minus augmentation. Predictions antisymmetric; zero is no property change. Transformation mean from training only (zero if unseen). AbsoluteRidge fits node logP alpha=1 then differences, not tuned. Fraw retained as full spectrum comparator.','residual':'Ridge delta translator C+S to F, fixed alpha. Each training edge residual removes all training edges touching either endpoint from translator regression, but shares training-only unsupervised PCA/scales; outer test never fits any transform. R is prediction residual, not orthogonal or statistically independent private info.','preprocessing':'Train-endpoint median imputation, active columns, native PCA32/24, C z-score; equal block RMS on train-node and train-pair differences. Cached diagnostic uses train-centered native distance Gram, possible prior full-cohort imputation/column filtering and rounded distances, no global PCA scores used.','metrics':'Zero-skill uses sum squared true oriented delta as denominator; conventional R2 depends on arbitrary orientation. MAE log10 Barrer, sign accuracy excluding observed ties, predicted zero counted incorrect. All 129 edges weighted equally; grade A descriptive sensitivity on same fits.','bootstrap':'Fixed-OOF endpoint multinomial bootstrap, product endpoint multiplicities, shared weights across seeds. Approximate dependent-edge uncertainty, no full refit, no multiplicity correction, not independent evidence.','attribution':'Fold Ridge coefficients mapped to original wavenumbers through local PCA/scales, holding other inputs fixed; squared unit directions pooled by test edge count, signed mean and sign agreement. Model sensitivity, not peak response or causal mechanism.','limits':'Matched graph candidates are observational, not experimental controlled modifications. Spectra and permeability nominally identity paired, not same specimen. Dominant families and shared endpoints; no extrapolation to new chemistry or external validation. Fixed CatBoost is not optimized.'}}

def plot(r,path,dpi):
    m=r['metrics'];models=r['models'];spaces=r['spaces'];p=r['OOF_predictions'];y=r['observed_delta'];fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();fig.suptitle('4_latent_11d | Matched polymer property-delta learning',fontsize=17,fontweight='bold')
    def title(i,s):ax[i].set_title(chr(97+i)+'  '+s,loc='left',fontweight='bold')
    def heat(i,metric0):
        title(i,metric0+' | endpoint-disjoint');a=np.array([[m[md+'|'+k]['mean'][metric0] for md in models] for k in spaces]);im=ax[i].imshow(a,aspect='auto',cmap='RdBu_r' if metric0!='MAE' else 'viridis_r',vmin=min(0,a.min()) if metric0!='MAE' else None,vmax=max(.01,a.max()));ax[i].set_xticks(range(len(models)),models);ax[i].set_yticks(range(len(spaces)),spaces)
        for j,k in itertools.product(range(len(spaces)),range(len(models))):ax[i].text(k,j,f'{a[j,k]:.2f}',ha='center',va='center',fontsize=8)
        fig.colorbar(im,ax=ax[i],fraction=.045)
    title(0,'Matched edges / coverage');sizes=[len(q['train_pairs']) for q in r['outer_cells']];ts=[len(q['test_pairs']) for q in r['outer_cells']];ax[0].boxplot([sizes,ts]);ax[0].set_xticks([1,2],['Train edges','Test edges']);ax[0].text(.03,.97,f"{r['pair_count']} pairs / {r['endpoint_count']} endpoints\n{len(r['outer_cells'])} cells; all edges covered",transform=ax[0].transAxes,va='top',fontsize=9)
    heat(1,'zero_skill');heat(2,'MAE');heat(3,'direction_accuracy')
    title(4,'Signed delta prediction | Ridge');colors=COLORS
    for k,c in zip(['C','S','F'],colors):ax[4].scatter(y,p['Ridge|'+k].mean(0),s=14,alpha=.55,label=k,color=c)
    lim=max(np.max(abs(y)),.1);ax[4].plot([-lim,lim],[-lim,lim],'k--',lw=.8);ax[4].set(xlabel='Observed Δlog10 P',ylabel='Mean OOF prediction');ax[4].legend(fontsize=8)
    title(5,'Spectral delta recovery');t=r['spectral_transfer'];ax[5].bar(list(t),[v['pooled_zero_skill'] for v in t.values()],color=COLORS);ax[5].axhline(0,color='k',lw=.7);ax[5].set_ylabel('Held-out ΔFTIR skill')
    title(6,'Conditional spectral increment');g=r['paired_gains'];rows=[(md+' '+k,g[md+'|'+k]) for md in models for k in ['CSF-CS','CSR-CS','CSR-CSF']]
    for i,(k,v) in enumerate(rows):l,h=v['CI95'];ax[6].plot([l,h],[i,i],color=COLORS[i//3]);ax[6].plot(v['gain'],i,'o',color=COLORS[i//3],ms=4)
    ax[6].set_yticks(range(len(rows)),[k for k,_ in rows],fontsize=8);ax[6].invert_yaxis();ax[6].axvline(0,color='.4');ax[6].set_xlabel('Δ zero-skill (node bootstrap)')
    title(7,'Direct delta vs absolute regression');kk=['C','S','F','CSF'];x=np.arange(len(kk));ax[7].bar(x-.18,[m['Ridge|'+k]['mean']['zero_skill'] for k in kk],.36,label='Direct Δ Ridge');ax[7].bar(x+.18,[m['absoluteRidge|'+k]['mean']['zero_skill'] for k in kk],.36,label='Absolute Ridge → Δ');ax[7].set_xticks(x,kk);ax[7].axhline(0,color='k',lw=.7);ax[7].legend(fontsize=8)
    title(8,'FTIR property sensitivity');grid=r['spectral_grid'];
    for k,v in r['spectral_attribution'].items():ax[8].plot(grid,v['energy'],label=k,lw=1.2)
    ax[8].invert_xaxis();ax[8].set(xlabel='cm⁻¹',ylabel='Normalized squared coefficient');ax[8].legend(fontsize=8)
    title(9,'FTIR signed coefficient directions');
    for k in ['F','CSR']:ax[9].plot(grid,r['spectral_attribution'][k]['mean_signed_unit_weight'],label=k)
    ax[9].axhline(0,color='.5',lw=.6);ax[9].invert_xaxis();ax[9].set_xlabel('cm⁻¹');ax[9].legend(fontsize=8)
    title(10,'Repeated edits | MAE');tr=list(r['transformation_summary'].items())[:5];
    if tr:
        x=np.arange(len(tr));
        for i,k in enumerate(['Ridge|C','Ridge|S','Ridge|F']):ax[10].bar(x+(i-1)*.24,[v['MAE'][k] for _,v in tr],.24,label=k.split('|')[1],color=COLORS[i])
        ax[10].set_xticks(x,[k.split(' @ ')[0]+f"\n(n={v['n']})" for k,v in tr],rotation=25,ha='right',fontsize=8);ax[10].legend(fontsize=8)
    else:ax[10].text(.5,.5,'No repeated edit n ≥ 3',ha='center',transform=ax[10].transAxes)
    title(11,'Protocol / limits');ax[11].axis('off');c=r['checks'];lines=[f"{r['pair_count']} pairs / {r['endpoint_count']} endpoints",f"{len(r['config']['seeds'])} seeds; {r['config']['folds']} endpoint blocks",f"Outer cells: {c['n_outer_cells']}; inner {r['config']['inner_folds']}",f"Min train/test edges: {c['min_train_pairs']}/{c['min_test_pairs']}",f"Min cross-fit translator edges: {c['min_residual_map_pairs']}",'Every pair once per seed; endpoints isolated','Ridge/KRR nested; CatBoost fixed','Odd prediction: f(-ΔZ)=-f(ΔZ)','R: cross-fitted spectral prediction residual','Node bootstrap; exploratory, unadjusted','Ridge maps: sensitivity, not band assignment','Nominal identity pairing; no causal claim',f"Input: {r['source']['source_mode']}"];ax[11].text(0,.97,'\n'.join(lines),va='top',fontsize=9.4,transform=ax[11].transAxes)
    fig.savefig(path,dpi=dpi);plt.close(fig)

def main():
    a=args();root=Path(a.root).resolve() if a.root else Path(__file__).resolve().parent;out=Path(a.output_dir).resolve() if a.output_dir else root/('4_latent_11d_self_test_outputs' if a.self_test else '4_latent_11d_cached_diagnostic_outputs' if a.cached_geometry else '4_latent_11d_outputs');out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=a.threads):
        C,S,F,D,y,g,grid,pairs,source=synthetic() if a.self_test else read_inputs(a,root)
        print(f'[11d] {len(pairs)} pairs / {len(np.unique([[q["i"],q["j"]] for q in pairs]))} endpoints; {source["source_mode"]}',flush=True)
        r=run(C,S,F,D,y,g,grid,pairs,a,source)
        payload=json.dumps(plain(r),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8');
        if len(payload)>=10_000_000:raise ValueError(f'JSON {len(payload)} exceeds 10 MB; reduce seeds or detail')
        path=out/(STAGE+'.json');tmp=path.with_suffix('.json.tmp');tmp.write_bytes(payload);tmp.replace(path);plot(r,out/(STAGE+'.png'),a.dpi);print(f'[done] {path} ({len(payload)/1e6:.3f} MB)',flush=True)
if __name__=='__main__':main()
