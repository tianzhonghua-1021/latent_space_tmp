#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2f: multi-property geometry, common cohort; no 4_latent dependencies."""
import argparse, json, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import rankdata
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
NAME='5_latent_2f_multi_property_geometry'; DPI=600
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


KS=[1,2,4,8,16,32,64]; SHORT=['FTIR','RDKit','Polymer','Chain','FTIR cen.']; METHODS=['PCA','PLS','PLS_direct']; MC={'PCA':PALETTE[8],'PLS':PALETTE[0],'PLS_direct':PALETTE[9]}; TOL_R2=.05; TOL_MAE=.05

def pls_basis(X,yc,S,max_k):
    """Orthogonal basis of the PLS1 Krylov spaces K_k(X'X,X'y).
    Reorthogonalized Arnoldi on the diagonal Gram matrix in PCA coordinates.
    The unpenalized least-squares fit in this space equals PLS1 regression.
    No response from held-out samples is used.
    """
    b=X.T@yc; n=np.linalg.norm(b)
    if n<=1e-14:return np.empty((X.shape[1],0))
    q=b/n; gram=(S/S[0])**2; Q=[]
    for _ in range(min(max_k,len(S))):
        Q.append(q); B=np.column_stack(Q); v=gram*q
        for __ in range(2):v-=B@(B.T@v)
        nv=np.linalg.norm(v)
        if nv<1e-12:break
        q=v/nv
    return np.column_stack(Q)

def prepare(A,y,tr,te,standard,coverage,reg):
    B=A[tr]; ix=np.flatnonzero(np.isfinite(B).mean(0)>=coverage); B=B[:,ix]
    if not len(ix):raise ValueError('No eligible features')
    med=np.nanmedian(B,0); B=np.where(np.isfinite(B),B,med); mu=B.mean(0); sd=B.std(0)
    keep=sd>1e-12*np.maximum(np.abs(B).max(0),1.); ix=ix[keep]; med=med[keep]; mu=mu[keep]; sd=sd[keep]; B=B[:,keep]
    if not len(ix):raise ValueError('No varying features')
    sc=sd if standard else np.ones(len(sd)); Z=(B-mu)/sc
    allz=(np.where(np.isfinite(A[:,ix]),A[:,ix],med)-mu)/sc
    U,S,V=np.linalg.svd(Z,full_matrices=False); r=int((S>S[0]*max(Z.shape)*np.finfo(float).eps).sum()); U,S,V=U[:,:r],S[:r],V[:r]
    if not r:raise ValueError('Zero rank')
    X=U*S; allpc=allz@V.T; E=allpc[te]; ym=y[tr].mean(); yc=y[tr]-ym; alpha=reg*S[0]**2; beta=(X.T@yc)/(S*S+alpha)
    Q=pls_basis(X,yc,S,4); return X,E,allpc,yc,ym,alpha,beta,S,Q,ix,sc,V,allz

MULT=[.25,1.,4.]; REG=.1; DIM=4; KNN=5; CLIFF=1.; MAX_JSON=10_000_000
GEOM=['Full','PCA4','PLS4','KPCA4','KPLS4']; MC=dict(zip(GEOM,[PALETTE[12],PALETTE[8],PALETTE[0],PALETTE[3],PALETTE[9]]))

def kernel_features(Z,tr,mult):
    D=cdist(Z[tr],Z[tr],metric='sqeuclidean'); d=D[np.triu_indices(len(tr),1)];d=d[d>0]
    if not len(d):raise ValueError('No positive training distances')
    gamma=mult/np.median(d);K=np.exp(-gamma*D);col=K.mean(0);grand=K.mean();Kc=K-col[None,:]-col[:,None]+grand
    ev,U=np.linalg.eigh((Kc+Kc.T)*.5);ev=ev[::-1];U=U[:,::-1];keep=ev>ev[0]*len(tr)*np.finfo(float).eps;ev=ev[keep];U=U[:,keep]
    if len(ev)<DIM:raise ValueError('Insufficient RBF rank')
    cross=np.exp(-gamma*cdist(Z,Z[tr],metric='sqeuclidean'));cross=cross-cross.mean(1,keepdims=True)-col[None,:]+grand
    return (cross@U)/np.sqrt(ev),ev,gamma

def ridge_scores(X,E,yc,ym,alpha,Q=None):
    if Q is not None:X=X@Q;E=E@Q
    return ym+E@np.linalg.solve(X.T@X+alpha*np.eye(X.shape[1]),X.T@yc)


TARGET_COLUMNS={'CO2':'CO2','H2':'H2','He':'He (Barrer)','N2':'N2','O2':'O2','CH4':'CH4'}
DIMS=[1,2,4,8,16,32,64]; TOL_R2=.05; TOL_MAE=.05

def norm_id(v):
    if pd.isna(v):raise ValueError('Missing Item identifier')
    s=str(v).strip()
    if s.endswith('.0') and s[:-2].isdigit():s=s[:-2]
    return s

def load_multi(a):
    ids,y,g,A,grid,names,coverage,source=load(a)
    j=json.loads(a.input_json.read_text(encoding='utf-8-sig'))
    candidates=[Path(j['source']['Bath_root'])/'data/bath1709/Dataset.csv',Path('2_spec_stage1_reproduction/data/bath1709/Dataset.csv'),Path('2_spec_stage0_preparation/data/bath1709/Dataset.csv'),Path('data/bath1709/Dataset.csv')]
    path=a.dataset_csv or next((p for p in candidates if p.is_file()),None)
    if path is None:raise FileNotFoundError('Original Dataset.csv not found; supply --dataset-csv PATH')
    raw=path.read_bytes(); h=hashlib.sha256(raw).hexdigest(); match=h==j['source']['Dataset_sha256']
    if not match and not a.allow_dataset_hash_mismatch:raise ValueError('Dataset hash differs from 1a; verify source or use --allow-dataset-hash-mismatch. CO2 alignment is always checked.')
    df=pd.read_csv(path,dtype={'Item':str}); df['Item']=df['Item'].map(norm_id)
    if df['Item'].duplicated().any():raise ValueError('Duplicate Item in target CSV')
    df=df.set_index('Item').reindex(ids)
    props=a.properties; Y=[]; counts=[]
    for p in props:
        col=TARGET_COLUMNS[p]
        if col not in df:raise ValueError(f'Missing column {col!r}; available: {list(df.columns)}')
        v=pd.to_numeric(df[col],errors='coerce').to_numpy(float); ok=np.isfinite(v)&(v>0); z=np.full(len(v),np.nan); z[ok]=np.log10(v[ok]);Y.append(z);counts.append(int(ok.sum()))
    Y=np.column_stack(Y)
    if not np.isfinite(Y[:,0]).all() or not np.allclose(Y[:,0],y,atol=1e-8,rtol=0):raise ValueError('Original CSV CO2 values do not match 1a Item labels')
    keep=np.isfinite(Y).all(1)
    if len(np.unique(g[keep]))<20:raise ValueError(f'Only {len(np.unique(g[keep]))} common canonical groups; at least 20 required. Choose fewer gases.')
    source.update(dataset_csv=str(path.resolve()),dataset_sha256=h,dataset_hash_matches_1a=match,property_columns={p:TARGET_COLUMNS[p] for p in props},label_units='Barrer; log10 transformed',base_item_count=len(ids))
    audit=dict(base_items=len(ids),per_property_valid_items=counts,common_items=int(keep.sum()),excluded_ids=ids[~keep],properties=props)
    return ids[keep],Y[keep],g[keep],{k:v[keep] for k,v in A.items()},coverage,source,audit

def analyze_multi(a,ids,Y,g,A,coverage,source,audit):
    props=a.properties; m=len(props); n=len(ids); ns=len(a.seeds); si={s:i for i,s in enumerate(a.seeds)}; fs=list(splits(g,a.seeds,a.folds)); keys,inv=np.unique(g,return_inverse=True)
    if np.any(Y.std(0)<1e-12):raise ValueError('Constant target on common cohort')
    W=np.random.default_rng(271828).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=a.bootstrap)[:,inv].astype(float); wsum=W.sum(1)
    den=W@(Y*Y)-(W@Y)**2/wsum[:,None]; den=np.where(den>1e-12,den,np.nan)
    def arr():return np.full((ns,n,m),np.nan)
    def ci(x):return np.nanpercentile(x,[2.5,97.5]) if np.isfinite(x).any() else [np.nan,np.nan]
    def summary(z):
        z=np.mean(z,axis=0);return dict(mean=float(z.mean()),ci95=ci(W@z/wsum))
    def pred(z,t):
        if not np.isfinite(z).all():return None
        y=Y[:,t]; e=(z-y)**2; abs_e=abs(z-y); by=[metrics(y,p) for p in z]; out={k:dict(mean=np.mean([v[k] for v in by]),by_seed=[v[k] for v in by]) for k in by[0]};out['R2']['ci95']=ci(1-W@e.mean(0)/den[:,t]);out['MAE']['ci95']=summary(abs_e)['ci95'];return out
    def delta(z,ref,t):
        if not np.isfinite(z).all() or not np.isfinite(ref).all():return None
        y=Y[:,t]; d=((ref-y)**2-(z-y)**2).mean(0);return dict(R2=dict(mean=float(d.sum()/np.sum((y-y.mean())**2)),ci95=ci(W@d/den[:,t])),MAE=summary(abs(z-y)-abs(ref-y)))
    def valid_k(P,full,t):
        for k,z in P.items():
            d=delta(z[:,:,t],full[:,:,t],t)
            if d and d['R2']['ci95'][0]>=-TOL_R2 and d['MAE']['ci95'][1]<=TOL_MAE:return k
        return None
    out={}; oof={}; panels={'a':audit,'b':dict(properties=props,pearson=np.corrcoef(Y.T),spearman=np.corrcoef(np.column_stack([rankdata(Y[:,t]) for t in range(m)]).T))}
    random_gap=arr()
    for s,f,tr,te in fs:
        _,gi=np.unique(g[tr],return_inverse=True);H=np.eye(gi.max()+1)[gi].T;H/=H.sum(1,keepdims=True); gy=H@Y[tr]; diff=abs(Y[te,None,:]-gy[None,:,:]); random_gap[si[s],te]=diff.mean(1)
    for sp in NAMES:
        full=arr(); rbf=arr(); PCA={k:arr() for k in DIMS};PLS={k:arr() for k in DIMS}; transfer=np.full((ns,n,m,m),np.nan); gap0=arr();gap4=arr();cliff0=arr();cliff4=arr();cos=[];scorecor=[]; fold_audit=[]
        for s,f,tr,te in fs:
            q=si[s]; X,E,allpc,_,_,alpha,_,S,_,ix,sc,V,Z=prepare(A[sp],Y[:,0],tr,te,sp!='FTIR center',coverage,REG)
            yc=Y[tr]-Y[tr].mean(0);ym=Y[tr].mean(0);B=(X.T@yc)/(S[:,None]**2+alpha); full[q,te]=ym+E@B
            norm=np.linalg.norm(B,axis=0); bn=np.divide(B,norm,out=np.full_like(B,np.nan),where=norm>1e-12);cos.append(bn.T@bn);scorecor.append(np.corrcoef((E@B).T))
            F,ev,gamma=kernel_features(Z,tr,1);T=F[tr];lam=REG*ev[0];rbf[q,te]=ym+F[te]@((T.T@yc)/(ev[:,None]+lam))
            qs=[pls_basis(X,yc[:,t],S,max(DIMS)) for t in range(m)]
            for k in DIMS:
                if k<=len(S):PCA[k][q,te]=ym+E[:,:k]@B[:k]
                for t,Q in enumerate(qs):
                    if k<=Q.shape[1]:PLS[k][q,te,t]=ridge_scores(X,E,yc[:,t],ym[t],alpha,Q[:,:k])
            _,gi=np.unique(g[tr],return_inverse=True);H=np.eye(gi.max()+1)[gi].T;H/=H.sum(1,keepdims=True);gy=H@Y[tr];diff=abs(Y[te,None,:]-gy[None,:,:]);nn=np.argsort(cdist(Z[te],H@Z[tr]),axis=1,kind='stable')[:,:5];d=np.take_along_axis(diff,nn[:,:,None],axis=1);gap0[q,te]=d.mean(1);cliff0[q,te]=(d>=1).mean(1)
            for src,Q in enumerate(qs):
                if Q.shape[1]<4:continue
                Q4=Q[:,:4]
                for tgt in range(m):transfer[q,te,src,tgt]=ridge_scores(X,E,yc[:,tgt],ym[tgt],alpha,Q4)
                z=allpc@Q4;nn=np.argsort(cdist(z[te],H@z[tr]),axis=1,kind='stable')[:,:5];d=np.take_along_axis(diff[:,:,src],nn,axis=1);gap4[q,te,src]=d.mean(1);cliff4[q,te,src]=(d>=1).mean(1)
            fold_audit.append(dict(seed=s,fold=f,rank=len(S),pls_rank=[Q.shape[1] for Q in qs],gamma=gamma,alpha=alpha))
        own={};trans={}; transfer_delta={}
        for t,p in enumerate(props):
            own[p]=dict(Linear=pred(full[:,:,t],t),RBF=pred(rbf[:,:,t],t),RBF_vs_linear=delta(rbf[:,:,t],full[:,:,t],t),PCA={k:pred(z[:,:,t],t) for k,z in PCA.items()},PLS={k:pred(z[:,:,t],t) for k,z in PLS.items()},PCA_first_passing=valid_k(PCA,full,t),PLS_first_passing=valid_k(PLS,full,t),geometry=dict(full_gap=summary(gap0[:,:,t]),pls4_gap=summary(gap4[:,:,t]) if np.isfinite(gap4[:,:,t]).all() else None,random_gap=summary(random_gap[:,:,t]),full_cliff=summary(cliff0[:,:,t]),pls4_cliff=summary(cliff4[:,:,t]) if np.isfinite(cliff4[:,:,t]).all() else None,normalized_gap_change=summary((gap4[:,:,t]-gap0[:,:,t])/random_gap[:,:,t]) if np.isfinite(gap4[:,:,t]).all() and (random_gap[:,:,t]>0).all() else None))
            trans[p]={src:pred(transfer[:,:,i,t],t) for i,src in enumerate(props)}
            transfer_delta[p]={src:delta(transfer[:,:,i,t],transfer[:,:,t,t],t) for i,src in enumerate(props)}
        out[sp]=dict(own=own,transfer_target_source=trans,transfer_vs_own=transfer_delta,direction_cosine=dict(median=np.nanmedian(cos,0),q10=np.nanpercentile(cos,10,axis=0),q90=np.nanpercentile(cos,90,axis=0),by_fold=cos),heldout_score_correlation=dict(median=np.nanmedian(scorecor,0),by_fold=scorecor),fold_audit=fold_audit)
        oof[sp]=dict(Linear=full,RBF=rbf,PCA4=PCA[4],PLS4=PLS[4],transfer=transfer,full_gap=gap0,pls4_gap=gap4)
        print(sp,[(p,round(own[p]['Linear']['R2']['mean'],3),own[p]['PLS_first_passing']) for p in props],flush=True)
    for i,sp in enumerate(NAMES):panels[chr(99+i)]=dict(space=sp,properties=props,**out[sp]['direction_cosine'])
    pairs=[(p,'CO2') for p in props[1:]]+[('CO2',p) for p in props[1:]] # target, source
    def getdelta(sp,t,s):
        v=out[sp]['transfer_vs_own'][t][s];return v['R2'] if v else None
    panels['h']=dict(rows=NAMES,columns=[f'{s} -> {t}' for t,s in pairs],values=[[getdelta(sp,t,s) for t,s in pairs] for sp in NAMES])
    panels['i']=dict(rows=NAMES,columns=props,values=[[out[sp]['own'][p]['RBF_vs_linear']['R2'] for p in props] for sp in NAMES],linear=[[out[sp]['own'][p]['Linear']['R2']['mean'] for p in props] for sp in NAMES],rbf=[[out[sp]['own'][p]['RBF']['R2']['mean'] for p in props] for sp in NAMES])
    for letter,method in [('j','PCA'),('k','PLS')]:panels[letter]=dict(rows=NAMES,columns=props,values=[[out[sp]['own'][p][method+'_first_passing'] for p in props] for sp in NAMES])
    panels['l']=dict(rows=NAMES,columns=props,values=[[out[sp]['own'][p]['geometry']['normalized_gap_change'] for p in props] for sp in NAMES])
    return dict(experiment=NAME,target='CO2',source=source,parameters=dict(properties=props,seeds=a.seeds,folds=a.folds,bootstrap=a.bootstrap,bootstrap_seed=271828,threads=a.threads,dimensions=DIMS,ridge_fraction=REG,gamma_multiplier=1,neighbor_k=5,cliff_threshold_log10=1,retention_R2=TOL_R2,retention_MAE=TOL_MAE,min_column_coverage=coverage,dpi=DPI,max_json_bytes=MAX_JSON),cohort=dict(item_ids=ids,canonical_group=g,properties=props,actual_log10_barrer=Y,n_items=n,n_canonical_groups=len(keys)),coverage=audit,folds=[dict(seed=s,fold=f,test_indices=te) for s,f,tr,te in fs],spaces=out,oof=dict(axis_order='seed,item,property (transfer: seed,item,source,target)',spaces=oof),panel_data=panels,plot_style=dict(palette=PALETTE,space_colors=COLORS,dpi=DPI,font='Arial'),limitations=['Cohort is conditional on CO2 and 1a common representation coverage; complete cases across requested gases. Not a comparison of gas-specific maximum cohorts.','Ridge and PLS directions fitted within training folds, same features and scale within each representation. Cosine is coefficient-space signed cosine, descriptive fold median, not independent confidence interval.','Cross-property transfer uses source-label PLS4 basis and target-label training-only Ridge calibration; not zero-shot prediction. Own PLS4 is matched baseline.','RBF median bandwidth and regularization fixed as 2d; equal relative regularization not equal effective complexity.','Retention is first tested k with paired 95% lower Delta R2 >= -0.05 and upper Delta MAE <= 0.05. Diagnostic, not intrinsic dimension or formal simultaneous equivalence test.','Bootstrap resamples canonical groups over fixed OOF predictions; no refit or multiplicity correction.','Gap change normalized by query-specific random training-group expected gap. Negative indicates improvement.','CO2 results may change because common cohort differs from previous stages.'])

def draw(r,path):
    p=r['panel_data']; props=r['cohort']['properties']; fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained'); ax=axs.ravel()
    div=LinearSegmentedColormap.from_list('project_div',[PALETTE[0],'#FFFFFF',PALETTE[11]]); seq=LinearSegmentedColormap.from_list('project_seq',['#FFFFFF',PALETTE[5],PALETTE[7]])
    def title(i,t):
        a=ax[i];a.set_title(f'({chr(97+i)}) {t}',loc='left',fontweight='bold',fontsize=11);a.spines[['top','right']].set_visible(False);return a
    def heat(a,v,rows,cols,lo,hi,cmap,fmt='.2f',annot=None):
        v=np.array(v,float);cmap=cmap.copy();cmap.set_bad('#E5E5E5');im=a.imshow(np.ma.masked_invalid(v),vmin=lo,vmax=hi,cmap=cmap,aspect='auto');a.set_xticks(range(len(cols)),cols,rotation=35,ha='right');a.set_yticks(range(len(rows)),rows);fig.colorbar(im,ax=a,fraction=.047,pad=.03)
        for i in range(len(rows)):
            for j in range(len(cols)):
                val=v[i,j];s=(annot[i][j] if annot is not None else format(val,fmt)) if np.isfinite(val) else '--'; dark=np.isfinite(val) and (val-lo)/(hi-lo)>.75 if cmap.name=='project_seq' else np.isfinite(val) and abs(val-(hi+lo)/2)>.65*(hi-lo)/2
                a.text(j,i,s,ha='center',va='center',fontsize=7 if len(cols)>6 else 9,color='white' if dark else INK)
    a=title(0,'Target coverage');z=p['a'];x=np.arange(len(props));a.bar(x,z['per_property_valid_items'],color=PALETTE[0]);a.axhline(z['common_items'],color=PALETTE[11],ls='--',label=f"Common: {z['common_items']}");a.axhline(z['base_items'],color=GRAY,ls=':',label=f"1a: {z['base_items']}");a.set_xticks(x,props);a.set_ylabel('Items');a.set_ylim(0,z['base_items']*1.13);a.legend(frameon=False)
    a=title(1,'Target Spearman correlation');heat(a,p['b']['spearman'],props,props,-1,1,div)
    for i,sp in enumerate(NAMES):
        a=title(i+2,SHORT[i]+': property direction cosine');heat(a,p[chr(99+i)]['median'],props,props,-1,1,div)
    for i,letter,ttl in [(7,'h',r'Cross-property PLS4: $\Delta R^2$'),(8,'i',r'RBF vs linear: $\Delta R^2$'),(11,'l','PLS4 vs full: normalized 5-NN gap')]:
        a=title(i,ttl);z=p[letter];v=[[q['mean'] if q is not None else np.nan for q in row] for row in z['values']];vals=np.asarray(v,float);finite=vals[np.isfinite(vals)];lim=max(.05,float(np.max(abs(finite)))) if finite.size else 1.;labels=[]
        for row in z['values']:
            labels.append([('--' if q is None else f"{q['mean']:.2f}"+('*' if q['ci95'][0] is not None and q['ci95'][1] is not None and (q['ci95'][0]>0 or q['ci95'][1]<0) else '')) for q in row])
        heat(a,v,SHORT,z['columns'],-lim,lim,div if letter=='l' else div.reversed(),annot=labels);a.set_xlabel('* paired 95% interval excludes zero')
    for i,letter,method in [(9,'j','PCA'),(10,'k','PLS')]:
        a=title(i,method+': first passing dimension');z=p[letter];heat(a,z['values'],SHORT,props,0,max(DIMS),seq,fmt='.0f');a.set_xlabel('-- = no tested dimension passed')
    fig.suptitle(f"5_latent | Stage 2f: Multi-property geometry | {r['cohort']['n_items']} common Items / {r['cohort']['n_canonical_groups']} groups",fontsize=17,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=['CO2'],default='CO2',help='1a anchor target');p.add_argument('--properties',nargs='+',choices=list(TARGET_COLUMNS),default=['CO2','H2']);p.add_argument('--dataset-csv',type=Path);p.add_argument('--allow-dataset-hash-mismatch',action='store_true');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--input-json',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'));p.add_argument('--out-dir',type=Path,default=Path('5_latent_2f_outputs'));p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--replot-json',type=Path);a=p.parse_args()
    if a.threads<1 or a.folds<2 or a.bootstrap<20 or not a.seeds or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0:p.error('Invalid configuration')
    if len(a.properties)<2 or len(set(a.properties))!=len(a.properties) or a.properties[0]!='CO2':p.error('--properties must start with CO2 and include at least one other distinct gas')
    font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png')
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Wrong JSON')
        draw(r,png);return
    with threadpool_limits(limits=a.threads):r=analyze_multi(a,*load_multi(a))
    r['parameters']['font_actual']=font;r=clean(r)
    def compact(v):
        if isinstance(v,dict):return {k:compact(z) for k,z in v.items()}
        if isinstance(v,list):return [compact(z) for z in v]
        if isinstance(v,float):return round(v,6)
        return v
    r['oof']=compact(r['oof']);payload=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(payload)>MAX_JSON:raise RuntimeError(f'JSON size {len(payload)} exceeds {MAX_JSON}; choose fewer gases')
    draw(r,png);(a.out_dir/(NAME+'.json')).write_bytes(payload);print(f'Saved {len(payload)/1e6:.3f} MB JSON and 600 DPI PNG in {a.out_dir.resolve()}')
if __name__=='__main__':main()
