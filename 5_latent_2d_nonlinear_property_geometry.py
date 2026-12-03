#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2d: nonlinear property geometry."""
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
NAME='5_latent_2d_nonlinear_property_geometry'; DPI=600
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

def analyze(a,ids,y,g,A,grid,names,coverage,source):
    fs=list(splits(g,a.seeds,a.folds));ns=len(a.seeds);n=len(y);si={s:i for i,s in enumerate(a.seeds)};keys,inv=np.unique(g,return_inverse=True)
    if a.reference_2c:
        ref=json.loads(a.reference_2c.read_text(encoding='utf-8-sig'));c=ref['cohort']
        if ref['experiment']!='5_latent_2c_property_neighborhood_geometry' or ref['target']!=a.target or ref['source']['sha256']!=source['sha256'] or c['item_ids']!=ids.tolist() or c['canonical_group']!=g.tolist():raise ValueError('2c reference mismatch')
        if len(ref['folds'])!=len(fs) or any((v['seed'],v['fold'],v['train_indices'],v['test_indices'])!=(s,f,tr.tolist(),te.tolist()) for v,(s,f,tr,te) in zip(ref['folds'],fs)):raise ValueError('2c fold mismatch')
        source['reference_2c']=str(a.reference_2c.resolve())
    W=np.random.default_rng(271828).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=a.bootstrap)[:,inv].astype(float);den=W@(y*y)-(W@y)**2/W.sum(1);den=np.where(den>1e-12,den,np.nan)
    def arr():return np.full((ns,n),np.nan)
    def ci(b):return np.nanpercentile(b,[2.5,97.5]) if np.isfinite(b).any() else [np.nan,np.nan]
    def pack(mean,b):return dict(mean=float(mean),ci95=ci(b))
    def summ(v):
        ok=np.isfinite(v);ct=ok.sum(0);z=np.divide(np.where(ok,v,0).sum(0),ct,out=np.zeros(n),where=ct>0);d=W@(ct>0).astype(float);b=np.divide(W@z,d,out=np.full(len(W),np.nan),where=d>0);return pack(z[ct>0].mean() if (ct>0).any() else np.nan,b)
    def pred(p):
        assert np.isfinite(p).all();ms=[metrics(y,v) for v in p];o={k:dict(mean=np.mean([m[k] for m in ms]),by_seed=[m[k] for m in ms]) for k in ms[0]};o['R2']['ci95']=ci(1-W@np.mean((p-y)**2,0)/den);o['MAE']['ci95']=summ(abs(p-y))['ci95'];return o
    def delta(p,q,metric):
        if metric=='R2':
            v=np.mean((q-y)**2-(p-y)**2,0);return pack(v.sum()/np.sum((y-y.mean())**2),W@v/den)
        return summ(abs(p-y)-abs(q-y))
    fg=[];rg=arr();rc=arr();rp=arr()
    for s,f,tr,te in fs:
        kg,gi=np.unique(g[tr],return_inverse=True);H=np.eye(len(kg))[gi].T;H/=H.sum(1,keepdims=True);gy=H@y[tr];diff=abs(y[te,None]-gy[None,:]);j=si[s]
        if len(kg)<KNN:raise ValueError('Too few training groups')
        rg[j,te]=diff.mean(1);rc[j,te]=(diff>=CLIFF).mean(1);rp[j,te]=gy.mean();fg.append((kg,H,gy,diff))
    random=dict(gap=summ(rg),cliff=summ(rc),knn=pred(rp));spaces={};oof={};panels={}
    for i,space in enumerate(NAMES):
        P={k:arr() for k in ['Linear','RBF_0.25','RBF_1','RBF_4','PCA4','PLS4','KPCA4','KPLS4']};G={m:{k:arr() for k in ['gap','cliff','rho','knn']} for m in GEOM};audit=[]
        for (s,f,tr,te),(kg,H,gy,diff) in zip(fs,fg):
            X,E,allpc,yc,ym,alpha,beta,S,Q,ix,sc,V,Z=prepare(A[space],y,tr,te,space!='FTIR center',coverage,REG);j=si[s]
            if Q.shape[1]<DIM:raise ValueError('Insufficient linear PLS rank')
            P['Linear'][j,te]=ym+E@beta
            P['PCA4'][j,te]=ridge_scores(X[:,:DIM],E[:,:DIM],yc,ym,alpha)
            P['PLS4'][j,te]=ridge_scores(X,E,yc,ym,alpha,Q[:,:DIM]);coords={'Full':Z,'PCA4':allpc[:,:DIM],'PLS4':allpc@Q[:,:DIM]};fa=dict(seed=s,fold=f,linear_alpha=alpha,linear_rank=len(S),rbf=[])
            for mult in MULT:
                F,ev,gamma=kernel_features(Z,tr,mult);T=F[tr];test=F[te];lam=REG*ev[0];tag=f'RBF_{mult:g}'
                P[tag][j,te]=ridge_scores(T,test,yc,ym,lam);fa['rbf'].append(dict(multiplier=mult,gamma=gamma,alpha=lam,rank=len(ev),top4_variance=ev[:DIM].sum()/ev.sum()))
                if mult==1:
                    B=pls_basis(T,yc,np.sqrt(ev),DIM)
                    if B.shape[1]<DIM:raise ValueError('Insufficient kernel PLS rank')
                    P['KPCA4'][j,te]=ridge_scores(T[:,:DIM],test[:,:DIM],yc,ym,lam);P['KPLS4'][j,te]=ridge_scores(T,test,yc,ym,lam,B);coords.update(KPCA4=F[:,:DIM],KPLS4=F@B)
            for m,Z0 in coords.items():
                dist=cdist(Z0[te],H@Z0[tr]);order=np.argsort(dist,axis=1,kind='stable');top=order[:,:KNN];gap=np.take_along_axis(diff,top,1);v=G[m];v['gap'][j,te]=gap.mean(1);v['cliff'][j,te]=(gap>=CLIFF).mean(1);v['knn'][j,te]=gy[top].mean(1);v['rho'][j,te]=[corr(rankdata(d),rankdata(t)) for d,t in zip(dist,diff)]
            audit.append(fa)
        M={k:pred(v) for k,v in P.items()};geo={m:dict(gap=summ(v['gap']),cliff=summ(v['cliff']),rho=summ(v['rho']),knn=pred(v['knn'])) for m,v in G.items()};comparisons={k:{met:delta(P[k],P['Linear'],met) for met in ['R2','MAE']} for k in P if k!='Linear'}
        contrasts={m:{k:summ(G[m][k]-G['PLS4'][k]) for k in ['gap','cliff','rho']} for m in ['KPCA4','KPLS4']};spaces[space]=dict(prediction=M,vs_linear=comparisons,geometry=geo,geometry_vs_PLS4=contrasts,fold_audit=audit)
        oof[space]=dict(predictions=P,geometry=G)
        panels[chr(97+i)]=dict(space=space,multipliers=MULT,RBF=[M[f'RBF_{m:g}']['R2'] for m in MULT],Linear=M['Linear']['R2'],KPLS4=M['KPLS4']['R2'])
        print(space,'R2 linear/RBF:',round(M['Linear']['R2']['mean'],4),round(M['RBF_1']['R2']['mean'],4),flush=True)
    for letter,metric in [('f','R2'),('g','MAE')]:panels[letter]=dict(values={s:spaces[s]['vs_linear']['RBF_1'][metric] for s in NAMES},reference='RBF gamma median vs Linear')
    panels['h']=dict(values={s:spaces[s]['geometry_vs_PLS4'] for s in NAMES},metric='gap')
    for letter,metric in [('i','cliff'),('j','rho')]:panels[letter]=dict(values={s:{m:spaces[s]['geometry'][m][metric] for m in GEOM} for s in NAMES},random=random.get(metric))
    panels['k']=dict(values={s:{m:spaces[s]['geometry'][m]['knn']['R2'] for m in GEOM} for s in NAMES},random=random['knn']['R2'])
    panels['l']=dict(values={s:{m:spaces[s]['prediction'][m]['R2'] for m in ['PCA4','PLS4','KPCA4','KPLS4','Linear','RBF_1']} for s in NAMES})
    return dict(experiment=NAME,target=a.target,source=source,parameters=dict(seeds=a.seeds,folds=a.folds,bootstrap=a.bootstrap,bootstrap_seed=271828,threads=a.threads,min_column_coverage=coverage,ridge_fraction=REG,gamma_multipliers=MULT,dimension=DIM,neighbor_k=KNN,cliff_threshold_log10=CLIFF,dpi=DPI,font_requested='Arial',max_json_bytes=MAX_JSON),cohort=dict(item_ids=ids,actual_log10_barrer=y,canonical_group=g,n_items=n,n_canonical_groups=len(keys)),folds=[dict(seed=s,fold=f,train_indices=tr,test_indices=te) for s,f,tr,te in fs],spaces=spaces,random_reference=random,oof=dict(axis_order='seed,item',spaces=oof),panel_data=panels,plot_style=dict(palette=PALETTE,space_colors=COLORS,geometry_colors=MC,dpi=DPI,font='Arial',figsize=[19,13]),limitations=['All preprocessing and supervised projections fit only on training folds. Canonical grouping excludes identical repeat-unit SMILES but not whole families.','Centered linear and RBF kernel Ridge use lambda=0.1 times largest training kernel eigenvalue; equal relative penalty does not guarantee equal effective degrees of freedom.','Gamma multiplier 1 is primary; 0.25 and 4 are sensitivity only, never selected on test folds.','Unprojected RBF point-to-point RKHS distance is monotonic in Euclidean distance; KPCA4/KPLS4 may change geometry. These use training-span orthonormal coordinates without whitening.','Neighbor metrics use held-out Item queries and training canonical-group centroids, group mean targets, same as 2c.','PLS/KPLS are Krylov subspace constructions; no claim of intrinsic dimension or nonlinear physical mechanism.','Paired group bootstrap of fixed OOF values across seeds; no refitting or multiple comparison adjustment.','Cliff is operational threshold of 1 log10 unit, not a chemical activity-cliff definition. No full bootstrap replicates or redundant feature matrices saved.'])

def draw(r,path):
    p=r['panel_data'];fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();titles=[f'{s}: kernel bandwidth sensitivity' for s in SHORT]+['RBF minus linear: prediction gain','RBF minus linear: MAE change','5-NN gap vs linear PLS4','5-NN property cliff fraction','Distance vs property-gap rank','5-NN prediction (diagnostic)','4D linear vs nonlinear prediction']
    for i,t in enumerate(titles):
        ax[i].set_title(f'({chr(97+i)}) {t}',loc='left',fontweight='bold',fontsize=11);ax[i].spines[['top','right']].set_visible(False);ax[i].spines[['bottom','left']].set_color('#CCCCCC');ax[i].set_axisbelow(True);ax[i].grid(axis='y',alpha=.13,color=GRAY)
    def point(a,x,z,c,marker='o'):
        if z['mean'] is not None:
            if all(v is not None for v in z['ci95']):a.vlines(x,*z['ci95'],color=c,lw=1.2)
            a.scatter(x,z['mean'],color=c,s=25,zorder=3,marker=marker)
    def ref(a,z,color=GRAY,lab=None):
        if z is not None:
            a.axhline(z['mean'],color=color,ls='--',lw=1,label=lab);a.axhspan(*z['ci95'],color=color,alpha=.07)
    def labels(a):a.set_xticks(range(5),SHORT,rotation=25)
    ry=r'Mean OOF $R^2$';gap=r'Change in gap (log$_{10}$ Barrer)'
    for i in range(5):
        a=ax[i];z=p[chr(97+i)];ref(a,z['Linear'],PALETTE[8],'Linear');x=np.arange(3);v=z['RBF'];a.plot(x,[t['mean'] for t in v],color=PALETTE[0],lw=1.5,label='RBF')
        for j,t in enumerate(v):point(a,j,t,PALETTE[0])
        point(a,1,z['KPLS4'],PALETTE[9],'D');a.plot([],[],'D',color=PALETTE[9],label='KPLS4 (median)');a.axhline(0,color=GRAY,ls=':',lw=.8);a.set_xticks(x,['0.25','1','4']);a.set_xlabel('Gamma multiplier');a.set_ylabel(ry)
        if i==0:a.legend(frameon=False,fontsize=8)
    # Shared y scale for all five bandwidth panels.
    ylim=[ax[i].get_ylim() for i in range(5)]
    for a in ax[:5]:a.set_ylim(min(v[0] for v in ylim),max(v[1] for v in ylim))
    for i,k,yl in [(5,'f',r'Paired $\Delta R^2$'),(6,'g',r'Paired $\Delta$ MAE (log$_{10}$ Barrer)')]:
        a=ax[i];a.axhline(0,color=GRAY,ls='--');labels(a);a.set_ylabel(yl)
        for j,s in enumerate(NAMES):point(a,j,p[k]['values'][s],COLORS[s])
    a=ax[7];a.axhline(0,color=GRAY,ls='--');labels(a);a.set_ylabel(gap)
    for q,m in enumerate(['KPCA4','KPLS4']):
        for j,s in enumerate(NAMES):point(a,j+(q-.5)*.18,p['h']['values'][s][m]['gap'],MC[m])
        a.plot([],[],'o',color=MC[m],label=m)
    a.legend(frameon=False);a.text(.02,.98,'Negative = closer in property',va='top',transform=a.transAxes,fontsize=8)
    for i,k,yl in [(8,'i','Fraction with gap >= 1 log unit'),(9,'j','Mean query-wise Spearman r'),(10,'k',ry)]:
        a=ax[i];z=p[k];ref(a,z['random'],PALETTE[11],'Random expectation')
        if z['random'] is None:a.axhline(0,color=GRAY,ls='--')
        for q,m in enumerate(GEOM):
            for j,s in enumerate(NAMES):point(a,j+(q-2)*.14,z['values'][s][m],MC[m])
            a.plot([],[],'o',color=MC[m],label=m)
        labels(a);a.set_ylabel(yl);a.legend(frameon=False,fontsize=7,ncol=2)
        if k=='i':a.set_ylim(0,1)
    a=ax[11];z=p['l'];labels(a);a.set_ylabel(ry);a.axhline(0,color=GRAY,ls='--')
    for q,m in enumerate(['PCA4','PLS4','KPCA4','KPLS4','Linear','RBF_1']):
        c=MC.get(m,PALETTE[7] if m=='Linear' else PALETTE[11]);marker='o' if q<4 else 'D'
        for j,s in enumerate(NAMES):point(a,j+(q-2.5)*.13,z['values'][s][m],c,marker)
        a.plot([],[],marker,color=c,label=m)
    a.legend(frameon=False,fontsize=7,ncol=2)
    fig.suptitle(f"5_latent | Stage 2d: Nonlinear property geometry | {r['cohort']['n_items']} matched Items",fontsize=17,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--input-json',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'));p.add_argument('--reference-2c',type=Path);p.add_argument('--out-dir',type=Path,default=Path('5_latent_2d_outputs'));p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--replot-json',type=Path);a=p.parse_args()
    if a.threads<1 or a.folds<2 or a.bootstrap<20 or not a.seeds or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0:p.error('Invalid configuration')
    font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png')
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Wrong JSON')
        draw(r,png);return
    with threadpool_limits(limits=a.threads):r=analyze(a,*load(a))
    r['parameters']['font_actual']=font;r=clean(r)
    # Save exact panel values; compact only non-plot OOF arrays (6 decimal places).
    def round_oof(v):
        if isinstance(v,dict):return {k:round_oof(z) for k,z in v.items()}
        if isinstance(v,list):return [round_oof(z) for z in v]
        if isinstance(v,float):return round(v,6)
        return v
    r['oof']=round_oof(r['oof']);payload=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(payload)>MAX_JSON:raise RuntimeError(f'JSON size {len(payload)} exceeds {MAX_JSON}; refuse oversized output')
    draw(r,png);(a.out_dir/(NAME+'.json')).write_bytes(payload);print(f'Saved {len(payload)/1e6:.3f} MB JSON and 600 DPI PNG in {a.out_dir.resolve()}')
if __name__=='__main__':main()
