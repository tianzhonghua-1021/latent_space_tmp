#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2d2: nonlinear manifold geometry, with matched 2d reference."""
import argparse, json, hashlib, warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
NAME='5_latent_2d2_nonlinear_manifold_geometry'; DPI=600
PALETTE=['#458A74','#018B38','#D9A421','#F5A216','#57AF37','#41B9C1','#008B8B','#4E5689','#6A8EC9','#652884','#8A7355','#CC5B45','#848484','#F42320','#B46DA9']
NAMES=['FTIR','RDKit','Polymer','Chain','FTIR center']; COLORS=dict(zip(NAMES,[PALETTE[i] for i in [5,4,9,3,11]])); INK=PALETTE[7]; GRAY=PALETTE[12]
EDGES=[0,650,900,1200,1500,1800,2200,2500,2800,3100,3600,4000,np.inf]; BANDS=['<650','650-900','900-1200','1200-1500','1500-1800','1800-2200','2200-2500','2500-2800','2800-3100','3100-3600','3600-4000','>=4000']; WAVE=r'Wavenumber (cm$^{-1}$)'

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.bool_):return bool(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x

def load(a):
    raw=a.input_json.read_bytes();j=json.loads(raw.decode('utf-8-sig'));c=j['cohort'];s=j['source'];ids=np.array(c['item_ids'],str);ix=np.array(c['common_indices'],int);y=np.array(c['actual_log10_barrer'],float)
    if j['experiment']!='5_latent_1a_data_space_audit' or j['target']!=a.target or s['mode']!='fresh_from_original_sources' or s['historical_result_files_read']!=[]:raise ValueError('Require fresh 1a JSON')
    if len(set(ids))!=len(ids) or len(set(ix))!=len(ix) or np.any((ix<0)|(ix>=len(ids))) or ids[ix].tolist()!=c['common_item_ids'] or len(y)!=len(ids) or not np.isfinite(y[ix]).all():raise ValueError('Invalid alignment')
    A={k:np.array(j['reconstructed_Item_blocks'][k],float) for k in NAMES[:4]};grid=np.array(j['FTIR_grid_cm1'],float)
    for k,v in A.items():
        if v.shape!=(len(ids),j['coverage'][k]['raw_dim']) or np.isinf(v).any():raise ValueError('Invalid '+k)
    if len(grid)!=A['FTIR'].shape[1] or not np.isfinite(grid).all() or np.any(np.diff(grid)<=0):raise ValueError('Invalid grid')
    names={'FTIR':[f'{w:.8g}' for w in grid],'RDKit':s['RDKit_names'],'Polymer':[f'emb_{i}' for i in range(A['Polymer'].shape[1])],'Chain':s['chain']['geometry_names']+s['chain']['topology_names']}
    if any(len(names[k])!=v.shape[1] for k,v in A.items()):raise ValueError('Feature name mismatch')
    canon={str(r['Item']):r['canonical_psmiles'] for r in s['chain']['Item_audit']};g=np.array([canon.get(k) or 'Item:'+k for k in ids[ix]],str)
    A={k:v[ix] for k,v in A.items()};A['FTIR center']=A['FTIR'];names['FTIR center']=names['FTIR']
    return ids[ix],y[ix],g,A,grid,names,float(j['parameters']['min_column_coverage']),{'input_json':str(a.input_json.resolve()),'sha256':hashlib.sha256(raw).hexdigest(),'historical_4_latent_outputs_read':[]}

def corr(x,y):
    x=np.asarray(x)-np.mean(x);y=np.asarray(y)-np.mean(y);d=np.linalg.norm(x)*np.linalg.norm(y);return float(x@y/d) if d>1e-12 else np.nan

def splits(g,seeds,n):
    keys,inv=np.unique(g,return_inverse=True);counts=np.bincount(inv)
    if len(keys)<n:raise ValueError('Too few groups')
    for s in seeds:
        rng=np.random.default_rng(s);order=rng.permutation(len(keys));order=order[np.argsort(-counts[order],kind='stable')];bins=[[] for _ in range(n)];sizes=np.zeros(n,int)
        for q in order:
            k=int(rng.choice(np.flatnonzero(sizes==sizes.min())));bins[k].append(q);sizes[k]+=counts[q]
        for k,b in enumerate(bins):
            test=np.isin(inv,b);tr=np.flatnonzero(~test);te=np.flatnonzero(test);assert not set(g[tr])&set(g[te]);yield s,k,tr,te

def metrics(y,p):return {'pearson':corr(y,p),'spearman':corr(rankdata(y),rankdata(p)),'R2':1-np.sum((y-p)**2)/np.sum((y-y.mean())**2),'MAE':np.mean(abs(y-p))}

def style(a):
    try:font_manager.findfont('Arial',fallback_to_default=False);f='Arial'
    except ValueError:
        if not a.allow_font_fallback:raise RuntimeError('Arial not installed; install Arial or use --allow-font-fallback for diagnostics')
        f='DejaVu Sans';warnings.warn('Diagnostic font fallback: '+f)
    plt.rcParams.update({'font.family':f,'font.sans-serif':[f],'mathtext.fontset':'custom','mathtext.rm':f,'mathtext.it':f+':italic','mathtext.bf':f+':bold','mathtext.sf':f,'mathtext.default':'regular','axes.unicode_minus':False,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.titlecolor':INK,'font.size':10,'axes.titlesize':12,'legend.fontsize':8});return f


from rdkit import Chem
SMARTS={k:Chem.MolFromSmarts(v) for k,v in {'ester':'[CX3](=[OX1])[OX2]','amide':'[CX3](=[OX1])[NX3]','carbonate':'[OX2][CX3](=[OX1])[OX2]'}.items()}

def family(smiles):
    """Target-blind mutually exclusive repeat-unit rules. Shortest anchor path
    approximates backbone; not a comprehensive polymer taxonomy."""
    m=Chem.MolFromSmiles(smiles)
    if m is None:return 'Unassigned'
    d=[a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum()==0]
    if len(d)!=2:return 'Unassigned'
    path=list(Chem.GetShortestPath(m,*d))[1:-1]; b=set(path)
    if not path:return 'Unassigned'
    matches={k:m.GetSubstructMatches(v) for k,v in SMARTS.items()}
    # Backbone functional group requires both carbonyl carbon and heteroatom on path.
    if any({t[0],t[2]}<=b for t in matches['amide']):return 'Polyamide'
    if any({t[0],t[1],t[3]}<=b for t in matches['carbonate']):return 'Polycarbonate'
    if any({t[0],t[2]}<=b for t in matches['ester']):return 'Polyester'
    if len(path)==2 and all(m.GetAtomWithIdx(i).GetAtomicNum()==6 and not m.GetAtomWithIdx(i).GetIsAromatic() for i in path):
        for c,_,o in matches['ester']:
            for i in path:
                if c not in b and m.GetBondBetweenAtoms(i,c) is not None:
                    methyl=any(n.GetIdx() not in b and n.GetIdx()!=c and n.GetAtomicNum()==6 and n.GetTotalNumHs()==3 for n in m.GetAtomWithIdx(i).GetNeighbors())
                    return 'Methacrylate' if methyl else 'Acrylate-type'
        if any(o not in b and any(m.GetBondBetweenAtoms(i,o) is not None for i in path) for c,_,o in matches['ester']):return 'Vinyl ester'
        if any(n.GetIsAromatic() and n.GetIdx() not in b for i in path for n in m.GetAtomWithIdx(i).GetNeighbors()):return 'Styrenic'
        return 'Other vinyl'
    if any(m.GetAtomWithIdx(i).GetAtomicNum()==8 for i in path):return 'Other O-backbone'
    return 'Other backbone'

from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage
from sklearn.manifold import TSNE, trustworthiness
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import inspect

DIMS=[2,4,8,16]; K=5; REG=.1; MAX_JSON=10_000_000
SHORT=['FTIR','RDKit','Polymer','Chain','FTIR cen.']
METHODS=['Full','PCA','t-SNE','UMAP']; EMB=['PCA','t-SNE','UMAP']
FAMILY_MARKERS=['o','s','^','D','v','P','X','<','>','h','*']
DESC_SEEDS=[40,42,123]; PARAMS=[5,15,30]

def preprocess(A,tr,standard,coverage):
    B=A[tr]; ix=np.flatnonzero(np.isfinite(B).mean(0)>=coverage);B=B[:,ix]
    if not len(ix):raise ValueError('No eligible features')
    med=np.nanmedian(B,0); B=np.where(np.isfinite(B),B,med);mu=B.mean(0);sd=B.std(0)
    keep=sd>1e-12*np.maximum(np.abs(B).max(0),1.);ix,med,mu,sd=ix[keep],med[keep],mu[keep],sd[keep]
    if not len(ix):raise ValueError('No varying features')
    return (np.where(np.isfinite(A[:,ix]),A[:,ix],med)-mu)/(sd if standard else 1.)

def pcfit(Z,tr,k):
    mu=Z[tr].mean(0);_,s,v=np.linalg.svd(Z[tr]-mu,full_matrices=False);r=int((s>s[0]*max(Z[tr].shape)*np.finfo(float).eps).sum());
    if k>r:return None
    return (Z-mu)@v[:k].T

def groups_matrix(g):
    keys,idx=np.unique(g,return_inverse=True);H=np.eye(len(keys))[idx].T;H/=H.sum(1,keepdims=True);return keys,H

def umapfit(X,k,seed,nn):
    # Lazy import permits --replot-json without umap-learn installed.
    from umap import UMAP
    return UMAP(n_components=k,n_neighbors=min(nn,len(X)-1),min_dist=.1,metric='euclidean',random_state=int(seed),transform_seed=int(seed),n_jobs=1,init='spectral',n_epochs=300,low_memory=True).fit(X)

def tsnefit(X,seed,p):
    kw={'max_iter':1000} if 'max_iter' in inspect.signature(TSNE).parameters else {'n_iter':1000}
    return TSNE(n_components=2,perplexity=min(p,len(X)-1),init='pca',learning_rate='auto',random_state=seed,n_jobs=1,**kw).fit_transform(X)

def nnset(X,k=K):
    d=cdist(X,X);np.fill_diagonal(d,np.inf);return np.argsort(d,axis=1,kind='stable')[:,:k]

def overlap(a,b):return np.mean([len(set(x)&set(y))/len(x) for x,y in zip(a,b)])

def rogi(X,y):
    """Operational ROGI: complete-linkage clusters at normalized distances;
    y min-max normalized; 2* integral of population SD reduction on [0,1].
    Integrates exactly between merge distances. Equal weight per structure group.
    """
    d=pdist(X);mx=d.max(initial=0);yr=np.ptp(y)
    if mx<=0 or yr<=0:return 0.
    z=(y-y.min())/yr;n=len(z);L=linkage(d/mx,method='complete');w=np.ones(2*n-1);s=np.zeros(2*n-1);s[:n]=z;mu=z.mean();m2=np.sum(z*z)/n;initial=np.std(z);last=0.;area=0.
    for i,(aa,bb,t,_) in enumerate(L):
        a,b=int(aa),int(bb);t=float(np.clip(t,0,1));area+=(t-last)*(initial-np.sqrt(max(0,m2-mu*mu)));q=n+i;w[q]=w[a]+w[b];s[q]=s[a]+s[b];m2+=(s[q]**2/w[q]-s[a]**2/w[a]-s[b]**2/w[b])/n;last=t
    return float(2*(area+(1-last)*initial))

def describe(X,Z,y,f,base):
    q=nnset(Z);gaps=abs(y[:,None]-y[q]);return dict(trust=1. if Z is X else trustworthiness(X,Z,n_neighbors=K),overlap=overlap(base,q),gap=gaps.mean(),cliff=(gaps>=1).mean(),family_purity=(f[:,None]==f[q]).mean(),rogi=rogi(Z,y))

def validate_ref(a,ids,y,g,source,fs):
    raw=a.reference_2d.read_bytes();r=json.loads(raw.decode('utf-8-sig'));c=r['cohort'];p=r['parameters']
    if r['experiment']!='5_latent_2d_nonlinear_property_geometry' or r['target']!=a.target or r['source']['sha256']!=source['sha256'] or c['item_ids']!=ids.tolist() or c['canonical_group']!=g.tolist() or not np.array_equal(c['actual_log10_barrer'],y):raise ValueError('2d input/cohort mismatch')
    if p['seeds']!=a.seeds or p['folds']!=a.folds or p['dimension']!=4 or p['neighbor_k']!=K or p['ridge_fraction']!=REG or p['cliff_threshold_log10']!=1:raise ValueError('2d settings mismatch')
    if len(r['folds'])!=len(fs) or any((v['seed'],v['fold'],v['train_indices'],v['test_indices'])!=(s,f,tr.tolist(),te.tolist()) for v,(s,f,tr,te) in zip(r['folds'],fs)):raise ValueError('2d folds mismatch')
    source['reference_2d']=str(a.reference_2d.resolve());source['reference_2d_sha256']=hashlib.sha256(raw).hexdigest();return r

def analyze(a,ids,y,g,A,grid,names,coverage,source):
    fs=list(splits(g,a.seeds,a.folds));ref=validate_ref(a,ids,y,g,source,fs);n=len(y);ns=len(a.seeds);si={s:i for i,s in enumerate(a.seeds)};keys,H=groups_matrix(g);gy=H@y;fam=np.array([family(k) for k in keys]);_,inv=np.unique(g,return_inverse=True)
    W=np.random.default_rng(271828).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=a.bootstrap)[:,inv].astype(float);den=W@(y*y)-(W@y)**2/W.sum(1);den=np.where(den>1e-12,den,np.nan);sst=np.sum((y-y.mean())**2)
    def summary(v):
        v=np.asarray(v);z=v.mean(0);return {'mean':z.mean(),'ci95':np.nanpercentile(W@z/W.sum(1),[2.5,97.5])}
    def prediction(p):
        assert np.isfinite(p).all();m=[metrics(y,x) for x in p];e=(p-y)**2;return {'R2':{'mean':1-e.mean(0).sum()/sst,'ci95':np.nanpercentile(1-W@e.mean(0)/den,[2.5,97.5]),'by_seed':[v['R2'] for v in m]},'MAE':summary(abs(p-y)),'pearson':{'mean':np.mean([v['pearson'] for v in m])},'spearman':{'mean':np.mean([v['spearman'] for v in m])}}
    def delta(p,q):
        z=((q-y)**2-(p-y)**2).mean(0);return {'R2':{'mean':z.sum()/sst,'ci95':np.nanpercentile(W@z/den,[2.5,97.5])},'MAE':summary(abs(p-y)-abs(q-y))}
    def arr():return np.full((ns,n),np.nan)
    panels={'maps':{},'descriptive':{},'stability':{},'oof_dim':{},'joint':{},'joint_delta':{}};spaces={};oof={}
    for space in NAMES:
        print('Processing',space,flush=True)
        Z=preprocess(A[space],np.arange(n),space!='FTIR center',coverage);X=H@Z;base=nnset(X);idx=np.arange(len(X));p2=pcfit(X,idx,2);t2=tsnefit(X,42,15);u2=umapfit(X,2,42,15).embedding_;maps={'PCA':p2,'t-SNE':t2,'UMAP':u2};desc={'Full':describe(X,X,gy,fam,base)};desc.update({m:describe(X,v,gy,fam,base) for m,v in maps.items()});stab={}
        for m,fun in [('t-SNE',lambda seed,p:tsnefit(X,seed,p)),('UMAP',lambda seed,p:umapfit(X,2,seed,p).embedding_)]:
            anchor=nnset(maps[m]);vals=[]
            for seed,p in [(40,15),(123,15),(42,5),(42,30)]:
                z=fun(seed,p);vals.append(dict(seed=seed,parameter=p,overlap=overlap(anchor,nnset(z)),gap=describe(X,z,gy,fam,base)['gap']))
            stab[m]=vals
        panels['maps'][space]=maps;panels['descriptive'][space]=desc;panels['stability'][space]=stab
        run={f'{m}{k}':{q:arr() for q in ['prediction','knn','gap','cliff','rho']} for m in ['PCA','UMAP'] for k in DIMS};skipped=set();audit=[]
        for s,f,tr,te in fs:
            j=si[s];Z=preprocess(A[space],tr,space!='FTIR center',coverage);kg,G=groups_matrix(g[tr]);train_y=y[tr];gty=G@train_y;diff=abs(y[te,None]-gty[None,:]);foldrow={'seed':s,'fold':f,'rank':int(np.linalg.matrix_rank(Z[tr])),'umap':{}}
            for k in DIMS:
                pc=pcfit(Z,tr,k);u=umapfit(Z[tr],k,s,15);ue=np.asarray(u.transform(Z[te]));ut=np.asarray(u.embedding_);foldrow['umap'][str(k)]={'n_neighbors':min(15,len(tr)-1),'train_sd':ut.std(0)}
                for m,T,E in [('PCA',None if pc is None else pc[tr],None if pc is None else pc[te]),('UMAP',ut,ue)]:
                    key=f'{m}{k}';a0=run[key]
                    if T is None:skipped.add(key);continue
                    if not np.isfinite(T).all() or not np.isfinite(E).all():raise ValueError('Nonfinite embedding '+space+' '+key)
                    mu=T.mean(0);T=T-mu;E=E-mu;U,S,V=np.linalg.svd(T,full_matrices=False);alpha=REG*S[0]**2
                    if alpha<=1e-14:raise ValueError('Degenerate embedding '+key)
                    beta=V.T@((S/(S*S+alpha))*(U.T@(train_y-train_y.mean())));a0['prediction'][j,te]=train_y.mean()+E@beta
                    d=cdist(E,G@T);order=np.argsort(d,axis=1,kind='stable')[:,:K];gap=np.take_along_axis(diff,order,axis=1);a0['gap'][j,te]=gap.mean(1);a0['cliff'][j,te]=(gap>=1).mean(1);a0['knn'][j,te]=gty[order].mean(1);a0['rho'][j,te]=[corr(rankdata(x),rankdata(v)) for x,v in zip(d,diff)]
            audit.append(foldrow);print(f'  seed {s} fold {f+1}/{a.folds}',flush=True)
        R={};refspace=ref['spaces'][space];refoof=ref['oof']['spaces'][space]
        for key,v in run.items():
            if key in skipped:continue
            R[key]={'prediction':prediction(v['prediction']),'knn':prediction(v['knn']),'gap':summary(v['gap']),'cliff':summary(v['cliff']),'rho':summary(v['rho'])}
        joint={'prediction':{k:refspace['prediction'][k] for k in ['Linear','RBF_1','PCA4','PLS4','KPCA4','KPLS4']},'geometry':{k:refspace['geometry'][k] for k in ['Full','PCA4','PLS4','KPCA4','KPLS4']}}
        joint['prediction']['UMAP4']=R['UMAP4']['prediction'];joint['geometry']['UMAP4']={k:R['UMAP4'][k] for k in ['gap','cliff','rho','knn']};joint['random']=ref['random_reference']
        deltas={}
        for m in ['PCA4','PLS4','KPLS4']:
            d=delta(run['UMAP4']['prediction'],np.array(refoof['predictions'][m]));d.update({q:summary(run['UMAP4'][q]-np.array(refoof['geometry'][m][q])) for q in ['gap','cliff','rho']});deltas[m]=d
        deltas['Full']={q:summary(run['UMAP4'][q]-np.array(refoof['geometry']['Full'][q])) for q in ['gap','cliff','rho']}
        for m in ['Linear','RBF_1']:deltas[m]=delta(run['UMAP4']['prediction'],np.array(refoof['predictions'][m]))
        # Matched PCA4 sanity check against 2d (reference predictions rounded to 6 decimals).
        if 'PCA4' in R and abs(R['PCA4']['prediction']['R2']['mean']-refspace['prediction']['PCA4']['R2']['mean'])>1e-7:raise ValueError('PCA4 prediction baseline mismatch: '+space)
        panels['oof_dim'][space]=R;panels['joint'][space]=joint;panels['joint_delta'][space]=deltas;spaces[space]={'fold_audit':audit,'skipped_pca':sorted(skipped)};oof[space]={k:v for k,v in run.items() if k not in skipped}
    return dict(experiment=NAME,target=a.target,source=source,parameters=dict(seeds=a.seeds,folds=a.folds,bootstrap=a.bootstrap,bootstrap_seed=271828,threads=a.threads,min_column_coverage=coverage,dimensions=DIMS,neighbor_k=K,umap_neighbors=15,umap_min_dist=.1,umap_epochs=300,tsne_perplexity=15,description_seed=42,description_seed_sensitivity=DESC_SEEDS,description_parameter_sensitivity=PARAMS,ridge_fraction=REG,dpi=DPI,max_json_bytes=MAX_JSON),cohort=dict(item_ids=ids,actual_log10_barrer=y,canonical_group=g,n_items=n,n_canonical_groups=len(keys),map_group_keys=keys,map_group_property=gy,map_group_family=fam),folds=[dict(seed=s,fold=f,test_indices=te) for s,f,tr,te in fs],spaces=spaces,oof=oof,panel_data=panels,plot_style=dict(palette=PALETTE,figsize=[20,16],dpi=DPI,font='Arial'),limitations=['Descriptive maps use canonical-group centroids, equal weight per group; target is coloring only. OOF models use Items with canonical-group-held-out splits matching 2d.','t-SNE has no held-out transform and is descriptive only. UMAP is unsupervised; fit on train only, transform test separately. No test-driven parameter selection.','PCA dimensions exceeding training rank are omitted. UMAP dimensions are embedding coordinates, not intrinsic dimensions.','Ridge lambda=0.1*largest training score Gram eigenvalue, same rule as 2d but not identical degrees of freedom.','ROGI uses complete linkage, max-distance normalization and min-max target normalization; compare within this cohort, sensitive to extremes.','Paired group bootstrap on fixed OOF outputs; no model refit or multiplicity correction. Reference 2d OOF arrays rounded to six decimals.','Family assignment uses 2e anchor-path rules; miscellaneous classes are not homogeneous chemical families.','2D maps and trustworthiness cannot establish existence of a physical manifold.'])

def draw(r,path):
    p=r['panel_data'];c=r['cohort'];y=np.asarray(c['map_group_property']);f=np.asarray(c['map_group_family']);fig,axs=plt.subplots(5,5,figsize=(20,16),layout='constrained');ax=axs.ravel();cmap=LinearSegmentedColormap.from_list('property',[PALETTE[8],PALETTE[5],PALETTE[4],PALETTE[2],PALETTE[11],PALETTE[9]]);heat=LinearSegmentedColormap.from_list('heat',['#FFFFFF',PALETTE[5],INK]);div=LinearSegmentedColormap.from_list('div',[PALETTE[11],'#FFFFFF',PALETTE[0]])
    def title(a,i,t):a.set_title(f'({chr(97+i)}) {t}',loc='left',fontsize=10,fontweight='bold')
    fams=sorted(set(f),key=lambda k:(-np.sum(f==k),k));top=fams[:5];labels=top+(['Other / mixed'] if len(fams)>5 else []);fm=np.array([v if v in top else 'Other / mixed' for v in f]);handles=[Line2D([],[],color=GRAY,marker=FAMILY_MARKERS[j],linestyle='None',markersize=5,label=m) for j,m in enumerate(labels)]
    for i,m in enumerate(EMB):
        for j,s in enumerate(NAMES):
            a=ax[i*5+j];title(a,i*5+j,f'{SHORT[j]}: {m}');z=np.asarray(p['maps'][s][m]);
            for k,label in enumerate(labels):
                q=fm==label;sc=a.scatter(z[q,0],z[q,1],c=y[q],vmin=y.min(),vmax=y.max(),cmap=cmap,marker=FAMILY_MARKERS[k],s=20,linewidths=.25,edgecolors='white',alpha=.9)
            a.set_aspect('equal',adjustable='datalim');a.set_xticks([]);a.set_yticks([]);a.set_xlabel(f'{m} 1');a.set_ylabel(f'{m} 2');a.spines[['top','right']].set_visible(False);a.spines[['left','bottom']].set_color('#CCCCCC')
    fig.colorbar(sc,ax=list(ax[:15]),shrink=.7,pad=.008,label=r'CO$_2$ log$_{10}$ permeability (Barrer)')
    try:fig.legend(handles=handles,loc='outside lower center',ncol=len(handles),frameon=False,title='Chemical family (marker; miscellaneous grouped for display)')
    except ValueError:fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=len(handles),frameon=False,title='Chemical family (marker; miscellaneous grouped for display)')
    def matrix(i,t,rows,data,cm=heat,vmin=None,vmax=None,fmt='.2f',cb=None):
        a=ax[i];title(a,i,t);v=np.asarray(data,float);im=a.imshow(v,aspect='auto',cmap=cm,vmin=vmin,vmax=vmax);a.set_xticks(range(5),SHORT,rotation=27,ha='right');a.set_yticks(range(len(rows)),rows,fontsize=8)
        finite=v[np.isfinite(v)];lo=im.norm.vmin;hi=im.norm.vmax
        for q in range(v.shape[0]):
            for j in range(v.shape[1]):
                if np.isfinite(v[q,j]):
                    a.text(j,q,format(v[q,j],fmt),ha='center',va='center',fontsize=7,color='white' if im.norm(v[q,j])>.78 or (cm is div and im.norm(v[q,j])<.15) else INK)
                else:a.text(j,q,'-',ha='center',va='center',fontsize=7,color=GRAY)
        fig.colorbar(im,ax=a,shrink=.76,pad=.02,label=cb);return a
    def desc(q,methods=METHODS):return [[p['descriptive'][s][m][q] for s in NAMES] for m in methods]
    matrix(15,'2D trustworthiness / overlap',[f'{m} T' for m in EMB]+[f'{m} O' for m in EMB],desc('trust',EMB)+desc('overlap',EMB),vmin=0,vmax=1)
    matrix(16,'Descriptive 5-NN property gap',METHODS,desc('gap'),cb=r'log$_{10}$ Barrer')
    matrix(17,'Descriptive ROGI / cliff fraction',[f'{m} R' for m in METHODS]+[f'{m} C' for m in METHODS],desc('rogi')+desc('cliff'),vmin=0,vmax=1)
    matrix(18,'Descriptive family purity',METHODS,desc('family_purity'),vmin=0,vmax=1)
    stabrows=[(m,i) for m in ['t-SNE','UMAP'] for i in range(4)];matrix(19,'2D neighbor stability',[f'{m} {p["stability"][NAMES[0]][m][i]["seed"]}/{p["stability"][NAMES[0]][m][i]["parameter"]}' for m,i in stabrows],[[p['stability'][s][m][i]['overlap'] for s in NAMES] for m,i in stabrows],vmin=0,vmax=1,cb='5-NN overlap')
    def dim(metric):return [[p['oof_dim'][s].get(f'{m}{k}',{}).get('prediction',{}).get(metric,{}).get('mean',np.nan) for s in NAMES] for m in ['PCA','UMAP'] for k in DIMS]
    rowdim=[f'{m}-{k}' for m in ['PCA','UMAP'] for k in DIMS];v=np.asarray(dim('R2'));lim=max(.4,np.nanmax(abs(v)));matrix(20,r'Held-out $R^2$ by dimension',rowdim,v,div,-lim,lim);matrix(21,'Held-out MAE by dimension',rowdim,dim('MAE'),cb=r'log$_{10}$ Barrer')
    jointmethods=['Linear','RBF_1','PCA4','PLS4','KPCA4','KPLS4','UMAP4'];v=np.array([[p['joint'][s]['prediction'][m]['R2']['mean'] for s in NAMES] for m in jointmethods]);lim=max(.4,np.nanmax(abs(v)));matrix(22,r'Joint 2d / 2d2: OOF $R^2$',jointmethods,v,div,-lim,lim)
    gm=['Full','PCA4','PLS4','KPCA4','KPLS4','UMAP4'];matrix(23,'Joint 2d / 2d2: 5-NN gap',gm,[[p['joint'][s]['geometry'][m]['gap']['mean'] for s in NAMES] for m in gm],cb=r'log$_{10}$ Barrer')
    a=ax[24];title(a,24,'UMAP4 minus supervised spaces');a.axhline(0,color=GRAY,ls='--',lw=.8);a.set_xticks(range(5),SHORT,rotation=27,ha='right');a.set_ylabel(r'Paired 5-NN gap change');a.grid(axis='y',alpha=.15)
    for m,k,col in [('PLS4',-.13,PALETTE[0]),('KPLS4',.13,PALETTE[9])]:
        for j,s in enumerate(NAMES):
            q=p['joint_delta'][s][m]['gap'];a.vlines(j+k,*q['ci95'],color=col);a.scatter(j+k,q['mean'],color=col,s=19)
        a.plot([],[],'o',color=col,label=m)
    a.legend(frameon=False,fontsize=8);a.spines[['top','right']].set_visible(False)
    fig.suptitle(f"5_latent | Stage 2d2: Nonlinear manifold geometry | {c['n_items']} Items / {c['n_canonical_groups']} groups\n2D maps: descriptive | Bottom row: grouped held-out evaluation",fontsize=15,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--input-json',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'));p.add_argument('--reference-2d',type=Path,default=Path('5_latent_2d_outputs/5_latent_2d_nonlinear_property_geometry.json'));p.add_argument('--out-dir',type=Path,default=Path('5_latent_2d2_outputs'));p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--replot-json',type=Path);a=p.parse_args()
    if a.threads<1 or a.folds<2 or a.bootstrap<20 or not a.seeds or len(set(a.seeds))!=len(a.seeds):p.error('Invalid configuration')
    font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png')
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Wrong JSON')
        draw(r,png);return
    try:import umap
    except ImportError:raise SystemExit('Install umap-learn in the active environment: python -m pip install umap-learn')
    with threadpool_limits(limits=a.threads):r=analyze(a,*load(a))
    r['parameters']['font_actual']=font;r['parameters']['umap_version']=getattr(umap,'__version__','unknown');r=clean(r)
    def round_oof(v):
        if isinstance(v,dict):return {k:round_oof(z) for k,z in v.items()}
        if isinstance(v,list):return [round_oof(z) for z in v]
        if isinstance(v,float):return round(v,6)
        return v
    r['oof']=round_oof(r['oof']);payload=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(payload)>MAX_JSON:raise RuntimeError(f'JSON size {len(payload)} exceeds {MAX_JSON}; refuse oversized output')
    draw(r,png);(a.out_dir/(NAME+'.json')).write_bytes(payload);print(f'Saved {len(payload)/1e6:.3f} MB JSON and {DPI} DPI PNG in {a.out_dir.resolve()}')
if __name__=='__main__':main()
