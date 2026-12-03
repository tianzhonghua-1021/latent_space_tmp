#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2b: global linear property subspaces; PCA vs PLS1 (Krylov), grouped CV."""
import argparse, json, hashlib, warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
NAME='5_latent_2b_global_linear_property_subspace'; DPI=600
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

def unit(v):
    n=np.linalg.norm(v);return v/n if n>1e-12 else np.zeros_like(v)

def fit(A,y,standard,coverage,reg):
    ix=np.flatnonzero(np.isfinite(A).mean(0)>=coverage)
    if not len(ix):raise ValueError('No eligible features')
    B=A[:,ix];med=np.nanmedian(B,0);B=np.where(np.isfinite(B),B,med);mu=B.mean(0);sd=B.std(0);keep=sd>1e-12*np.maximum(np.abs(B).max(0),1.)
    ix=ix[keep];med=med[keep];mu=mu[keep];sd=sd[keep];B=B[:,keep]
    if not len(ix):raise ValueError('No varying features')
    scale=sd if standard else np.ones(len(sd));Z=(B-mu)/scale;ym=y.mean();U,S,V=np.linalg.svd(Z,full_matrices=False);rank=int((S>S[0]*max(Z.shape)*np.finfo(float).eps).sum());U,S,V=U[:,:rank],S[:rank],V[:rank]
    sign=np.where(V[np.arange(rank),np.argmax(abs(V),axis=1)]<0,-1.,1.);V*=sign[:,None];U*=sign;alpha=reg*S[0]**2;coef=V.T@((S/(S*S+alpha))*(U.T@(y-ym)));v=unit(coef);var=S*S/np.sum(S*S);energy=(V@v)**2
    if np.linalg.norm(coef)<=1e-12:raise ValueError('Degenerate direction')
    return dict(ix=ix,median=med,mean=mu,scale=scale,intercept=ym,alpha=alpha,coef=coef,variance=var,energy=energy,axis_variance=np.sum(energy*var),pc_corr=np.array([corr(U[:,k]*S[k],y) for k in range(rank)]),fitted=ym+Z@coef)

def predict(f,A):
    B=A[:,f['ix']];B=np.where(np.isfinite(B),B,f['median']);return f['intercept']+((B-f['mean'])/f['scale'])@f['coef']

def direction(f,base,d):
    # Full-data reference scaling ONLY for post-hoc geometric comparison.
    v=np.zeros(d);v[f['ix']]=f['coef']/f['scale'];sc=np.ones(d);sc[base['ix']]=base['scale'];return unit(v*sc)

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
    Q=pls_basis(X,yc,S,max(KS)); return X,E,allpc,yc,ym,alpha,beta,S,Q,ix,sc,V

def orth(X):
    X=X-X.mean(0); U,S,_=np.linalg.svd(X,full_matrices=False)
    if not len(S) or S[0]<=1e-14:return U[:,:0]
    return U[:,S>S[0]*max(X.shape)*np.finfo(float).eps]

def overlap(A,B):
    return float(np.sum((A.T@B)**2)/min(A.shape[1],B.shape[1])) if min(A.shape[1],B.shape[1]) else np.nan

def analyze(a,ids,y,g,A,grid,names,coverage,source):
    fs=list(splits(g,a.seeds,a.folds)); si={s:i for i,s in enumerate(a.seeds)}; n=len(y); ns=len(si)
    # Optional verification of exact cohort and fold agreement with Stage 2a.
    if a.reference_2a:
        raw=a.reference_2a.read_bytes(); ref=json.loads(raw); c=ref['cohort']; pars=ref['parameters']
        if ref['experiment']!='5_latent_2a_property_effective_dimensionality' or ref['target']!=a.target or c['item_ids']!=ids.tolist() or c['canonical_group']!=g.tolist() or not np.array_equal(c['actual_log10_barrer'],y) or ref['source']['sha256']!=source['sha256'] or pars['ridge_fraction']!=a.ridge_fraction:raise ValueError('2a reference cohort/config mismatch')
        if len(ref['folds'])!=len(fs) or any((z['seed'],z['fold'],z['train_indices'],z['test_indices'])!=(s,f,tr.tolist(),te.tolist()) for z,(s,f,tr,te) in zip(ref['folds'],fs)):raise ValueError('2a reference folds mismatch')
        source['reference_2a']={'path':str(a.reference_2a.resolve()),'sha256':hashlib.sha256(raw).hexdigest(),'purpose':'verify identical cohort, folds and ridge only'}
    keys,inv=np.unique(g,return_inverse=True); W=np.random.default_rng(271828).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=a.bootstrap)[:,inv]; den=W@(y*y)-(W@y)**2/W.sum(1); den=np.where(den>1e-12,den,np.nan)
    def ci(v):return np.nanpercentile(v,[2.5,97.5])
    def summarize(p):
        if not np.isfinite(p).all():raise ValueError('Incomplete OOF predictions')
        ms=[metrics(y,v) for v in p];out={q:dict(mean=np.mean([d[q] for d in ms]),by_seed=[d[q] for d in ms]) for q in ['R2','MAE','pearson','spearman']}
        for q,b in [('R2',1-(W@np.mean((p-y)**2,axis=0))/den),('MAE',(W@np.mean(abs(p-y),axis=0))/W.sum(1))]:out[q].update(bootstrap=b,ci95=ci(b))
        return out
    results={};preds={};training={};stability={};mean=np.full((ns,n),np.nan)
    for s,f,tr,te in fs:mean[si[s],te]=y[tr].mean()
    baseline=summarize(mean)
    for k in NAMES:
        cache=[prepare(A[k],y,tr,te,k!='FTIR center',coverage,a.ridge_fraction) for s,f,tr,te in fs]; rmin=min(len(t[7]) for t in cache); pmin=min(t[8].shape[1] for t in cache); dims=[q for q in KS if q<=min(rmin,pmin)]
        if not dims:raise ValueError('No valid PLS directions: '+k)
        P={'Full':np.full((ns,n),np.nan)}; audit=[]; bases={m:{q:[] for q in dims} for m in METHODS[:2]}; directions={m:{q:[] for q in dims} for m in METHODS[:2]}
        for m in METHODS:
            for q in dims:P[f'{m}:{q}']=np.full((ns,n),np.nan)
        for (s,f,tr,te),(X,E,allpc,yc,ym,alpha,beta,S,Q,ix,sc,V) in zip(fs,cache):
            j=si[s]; P['Full'][j,te]=ym+E@beta; fullscore=X@beta; fullnorm=fullscore@fullscore; rec=dict(seed=s,fold=f,rank=len(S),pls_rank=Q.shape[1],alpha=alpha,feature_indices=ix,feature_scale=sc,dimensions={})
            for q in dims:
                B=Q[:,:q]; T=X@B; Et=E@B; G=T.T@T; rhs=T.T@yc
                b=np.linalg.solve(G+alpha*np.eye(q),rhs); bd=np.linalg.lstsq(T,yc,rcond=None)[0]
                P[f'PCA:{q}'][j,te]=ym+E[:,:q]@beta[:q]; P[f'PLS:{q}'][j,te]=ym+Et@b; P[f'PLS_direct:{q}'][j,te]=ym+Et@bd
                qa=orth(X[:,:q]);qb=orth(T)
                def retained(U):return float(np.sum((U.T@fullscore)**2)/fullnorm) if fullnorm>1e-20 else np.nan
                rec['dimensions'][str(q)]=dict(PCA_variance=np.sum(S[:q]**2)/np.sum(S*S),PLS_variance=np.sum((S[:,None]*B)**2)/np.sum(S*S),PCA_full_score_fraction=retained(qa),PLS_full_score_fraction=retained(qb),PCA_PLS_train_score_overlap=overlap(qa,qb))
                for m,scoremat,co in [('PCA',allpc[:,:q],beta[:q]),('PLS',allpc@B,b)]:
                    bases[m][q].append(orth(scoremat));directions[m][q].append(unit(scoremat@co-(scoremat@co).mean()))
            audit.append(rec)
        res={key:summarize(v) for key,v in P.items()};full=res['Full']; criterion={}; first={}; stab={}
        for key,z in res.items():
            for metric in ['R2','MAE']:
                v=z[metric];b=full[metric];v['delta_full']={'mean':v['mean']-b['mean'],'ci95':ci(v['bootstrap']-b['bootstrap'])}
        for m in METHODS:
            criterion[m]=[]
            for q in dims:
                z=res[f'{m}:{q}'];dr=z['R2']['delta_full'];dm=z['MAE']['delta_full'];criterion[m].append(dict(k=q,passes=bool(dr['ci95'][0]>=-TOL_R2 and dm['ci95'][1]<=TOL_MAE and z['R2']['mean']>0 and full['R2']['mean']>0)))
            good=[v['k'] for v in criterion[m] if v['passes']];first[m]=min(good) if good else None
        # Compare across all distinct training folds on a common unlabeled reference cohort.
        # These are descriptive geometry diagnostics, not held-out stability estimates.
        for m in METHODS[:2]:
            stab[m]={}
            for q in dims:
                bs=bases[m][q]; ds=directions[m][q]; pairs=[(i,j) for i in range(len(bs)) for j in range(i+1,len(bs))]; ov=np.array([overlap(bs[i],bs[j]) for i,j in pairs]); co=np.array([ds[i]@ds[j] for i,j in pairs]);stab[m][str(q)]=dict(subspace_overlap=ov,predictive_score_cosine=co,fold_pairs=pairs,overlap_median=np.nanmedian(ov),overlap_p10_p90=np.nanpercentile(ov,[10,90]),cosine_median=np.nanmedian(co),cosine_p10_p90=np.nanpercentile(co,[10,90]))
        results[k]=dict(min_rank=rmin,min_pls_rank=pmin,tested_k=dims,metrics=res,criterion=criterion,first_passing_tested_k=first);preds[k]=P;training[k]=audit;stability[k]=stab
        print(k,'rank',rmin,'PLS rank',pmin,'full R2',round(full['R2']['mean'],4),'first passing',first,flush=True)
    def curve(k,m,metric='R2'):
        z=results[k];q=z['tested_k'];v=[z['metrics'][f'{m}:{j}'][metric] for j in q];return dict(k=q,mean=[x['mean'] for x in v],ci95=[x['ci95'] for x in v])
    def contrast(k,k1,k2,metric='R2'):
        z=results[k]['metrics'];
        if k1 not in z or k2 not in z:return None
        u,v=z[k1][metric],z[k2][metric];return dict(mean=u['mean']-v['mean'],ci95=ci(u['bootstrap']-v['bootstrap']))
    pd={chr(97+i):dict(space=k,curves={m:curve(k,m) for m in METHODS},full=results[k]['metrics']['Full']['R2']['mean'],mean_baseline=baseline['R2']['mean']) for i,k in enumerate(NAMES)}
    pd['f']=dict(spaces=NAMES,k=KS,matrix=[[contrast(k,f'PLS:{q}',f'PCA:{q}')['mean'] if q in results[k]['tested_k'] else None for q in KS] for k in NAMES])
    pd['g']=dict(spaces=NAMES,k=4,contrasts={k:contrast(k,'PLS:4','PCA:4') for k in NAMES})
    pd['h']=dict(spaces=NAMES,k=8,contrasts={k:{m:contrast(k,f'{m}:8','Full') for m in METHODS[:2]} for k in NAMES})
    pd['i']=dict(spaces=NAMES,k=8,contrasts={k:{m:contrast(k,f'{m}:8','Full','MAE') for m in METHODS[:2]} for k in NAMES})
    pd['j']=dict(spaces=NAMES,methods=METHODS,first_passing_k={k:results[k]['first_passing_tested_k'] for k in NAMES},max_tested_k={k:max(results[k]['tested_k']) for k in NAMES},R2_tolerance=TOL_R2,MAE_tolerance=TOL_MAE)
    pd['k']=dict(spaces=NAMES,k=4,stability={k:{m:stability[k][m].get('4') for m in METHODS[:2]} for k in NAMES})
    pd['l']=dict(spaces=NAMES,k=4,geometry={k:{z:np.mean([v['dimensions']['4'][z] for v in training[k]]) if 4 in results[k]['tested_k'] else None for z in ['PCA_variance','PLS_variance','PCA_full_score_fraction','PLS_full_score_fraction']} for k in NAMES})
    return dict(experiment=NAME,target=a.target,source=source,parameters=dict(seeds=a.seeds,folds=a.folds,bootstrap=a.bootstrap,ridge_fraction=a.ridge_fraction,min_column_coverage=coverage,dimensions=KS,dpi=DPI,threads=a.threads,font_requested='Arial',bootstrap_seed=271828),cohort=dict(item_ids=ids,actual_log10_barrer=y,canonical_group=g,n_items=n,n_canonical_groups=len(keys)),folds=[dict(seed=s,fold=f,train_indices=tr,test_indices=te) for s,f,tr,te in fs],spaces=results,training_fold_geometry=training,stability=stability,oof=dict(axis_order='seed,item',predictions=preds,mean_baseline=mean,mean_baseline_metrics=baseline),panel_data=pd,plot_style=dict(palette=PALETTE,space_colors=COLORS,method_colors=MC,dpi=DPI,font='Arial',figsize=[19,13]),limitations=['PLS1 Krylov basis computed with reorthogonalization; PCA and PLS Ridge share the full-space penalty in orthonormal feature coordinates; no latent score rescaling. PLS_direct is unpenalized PLS1 and not a matched-penalty comparison.','All feature preprocessing, PCA, PLS and regression fit on outer training data only; fixed k, no selected-model performance claim.','Bootstrap resamples canonical groups using fixed OOF predictions, not full refits.','First passing k is descriptive, not formal equivalence or an independently validated dimension selection.','Stability uses a common reference cohort including held-out feature vectors only, with overlapping training folds; descriptive, not independent validation.','One scalar target; compact linear supervised projection does not establish intrinsic property dimension or chemical causality.'])

def draw(r,path):
    from matplotlib.colors import LinearSegmentedColormap
    p=r['panel_data'];fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel()
    titles=[f'{k}: supervised vs PCA' for k in SHORT]+[r'PLS Ridge minus PCA Ridge ($\Delta R^2$)',r'4D PLS vs PCA ($\Delta R^2$)',r'8D vs full ($\Delta R^2$)','8D vs full (MAE change)','First passing tested dimension','4D score-space stability','4D training information retention']
    for i,t in enumerate(titles):
        ax[i].set_title(f'({chr(97+i)}) {t}',loc='left',fontweight='bold',fontsize=11);ax[i].spines[['top','right']].set_visible(False);ax[i].spines[['bottom','left']].set_color('#CCCCCC');ax[i].set_axisbelow(True)
    vals=[v for i in range(5) for m in METHODS for v in p[chr(97+i)]['curves'][m]['mean']]+[v for i in range(5) for m in METHODS[:2] for ci in p[chr(97+i)]['curves'][m]['ci95'] for v in ci if v is not None];lo=min(-.1,min(vals)-.04);hi=max(.45,max(vals)+.04)
    for i,k in enumerate(NAMES):
        z=p[chr(97+i)];a=ax[i]
        for m,label,ls in [('PCA','PCA + Ridge','-'),('PLS','PLS + Ridge','-'),('PLS_direct','PLS (unpenalized)',':')]:
            c=z['curves'][m];a.plot(c['k'],c['mean'],marker='o',ls=ls,ms=3,lw=1.5,color=MC[m],label=label)
            if m!='PLS_direct':
                ci=np.asarray(c['ci95'],float);a.fill_between(c['k'],ci[:,0],ci[:,1],color=MC[m],alpha=.09)
        a.axhline(z['full'],ls='--',color=INK,lw=1.0,label='Full Ridge');a.axhline(z['mean_baseline'],ls=':',color=GRAY,lw=.9,label='Mean');a.set_xscale('log',base=2);a.set_xticks(KS,[str(q) for q in KS]);a.set_xlim(.85,75)
        if lo<-1:a.set_yscale('symlog',linthresh=.5)
        a.set_ylim(lo,hi);a.set_ylabel(r'Mean OOF $R^2$');a.set_xlabel('Number of components');a.grid(axis='y',alpha=.13,color=GRAY)
        if i==0:a.legend(frameon=False,ncol=2,fontsize=7)
    z=p['f'];v=np.asarray(z['matrix'],float);lim=max(.1,np.nanmax(abs(v)));cm=LinearSegmentedColormap.from_list('delta',[PALETTE[11],'#FFFFFF',PALETTE[0]]);cm.set_bad('#EEEEEE');im=ax[5].imshow(v,cmap=cm,vmin=-lim,vmax=lim,aspect='auto');ax[5].set_xticks(range(len(KS)),KS);ax[5].set_yticks(range(5),SHORT);ax[5].set_xlabel('Number of components')
    for i in range(5):
        for j in range(len(KS)):
            if np.isfinite(v[i,j]):ax[5].text(j,i,f'{v[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(v[i,j])>.7*lim else INK)
    fig.colorbar(im,ax=ax[5],shrink=.8)
    def point(a,x,d,c):
        if d is None:return
        v=d['mean'];l,h=d['ci95'];a.vlines(x,l,h,color=c,lw=1.4);a.scatter(x,v,color=c,s=28,zorder=3)
    for i,key in [(6,'g'),(7,'h'),(8,'i')]:
        a=ax[i];z=p[key];a.axhline(0,color=GRAY,ls='--',lw=.9)
        for j,k in enumerate(NAMES):
            if key=='g':point(a,j,z['contrasts'][k],COLORS[k])
            else:
                for m,off in [('PCA',-.13),('PLS',.13)]:point(a,j+off,z['contrasts'][k][m],MC[m])
        if key!='g':
            a.axhline(-TOL_R2 if key=='h' else TOL_MAE,color=GRAY,ls=':',lw=.9)
            for m in METHODS[:2]:a.plot([],[],'o',color=MC[m],label=m+' + Ridge')
            a.legend(frameon=False,fontsize=7)
        a.set_xticks(range(5),SHORT,rotation=25);a.set_ylabel(r'Paired mean $\Delta R^2$ (95% interval)' if key!='i' else 'Paired MAE change (95% interval)');a.grid(axis='y',alpha=.13,color=GRAY)
    a=ax[9];z=p['j'];x=np.arange(5)
    for j,m in enumerate(METHODS):
        for i,k in enumerate(NAMES):
            q=z['first_passing_k'][k][m];pos=i+(j-1)*.23
            if q is None:a.scatter(pos,z['max_tested_k'][k],marker='x',color=MC[m],s=30)
            else:a.bar(pos,q,.21,color=MC[m]);a.text(pos,q,str(q),ha='center',va='bottom',fontsize=7)
        a.bar([],[],color=MC[m],label=m.replace('_',' '))
    a.set_xticks(x,SHORT,rotation=25);a.set_ylim(0,max(KS)*1.25);a.set_ylabel('Number of components');a.legend(frameon=False,fontsize=7);a.text(.02,.98,'95% paired bounds; x = none',transform=a.transAxes,va='top',fontsize=8)
    a=ax[10];z=p['k']
    for j,k in enumerate(NAMES):
        for m,off in [('PCA',-.13),('PLS',.13)]:
            d=z['stability'][k][m]
            if d is not None:point(a,j+off,dict(mean=d['overlap_median'],ci95=d['overlap_p10_p90']),MC[m])
    for m in METHODS[:2]:a.plot([],[],'o',color=MC[m],label=m)
    a.set_xticks(x,SHORT,rotation=25);a.set_ylim(0,1.05);a.set_ylabel('Mean squared cosine (median; 10-90%)');a.legend(frameon=False,fontsize=8)
    a=ax[11];z=p['l'];spec=[('PCA_variance',MC['PCA'],'PCA variance',.45),('PLS_variance',MC['PLS'],'PLS variance',.45),('PCA_full_score_fraction',MC['PCA'],'PCA fitted score',1),('PLS_full_score_fraction',MC['PLS'],'PLS fitted score',1)]
    for j,(key,c,lab,alpha) in enumerate(spec):a.bar(x+(j-1.5)*.19,[np.nan if z['geometry'][k][key] is None else z['geometry'][k][key] for k in NAMES],.18,color=c,alpha=alpha,label=lab)
    a.set_xticks(x,SHORT,rotation=25);a.set_ylim(0,1.08);a.set_ylabel('Fraction retained (train only)');a.legend(frameon=False,fontsize=7,ncol=2)
    fig.suptitle(f"5_latent | Stage 2b: Global linear property subspaces | {r['cohort']['n_items']} matched Items",fontsize=17,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--ridge-fraction',type=float,default=.1);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--input-json',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'));p.add_argument('--reference-2a',type=Path,help='Optional 2a JSON to verify identical cohort and folds');p.add_argument('--out-dir',type=Path,default=Path('5_latent_2b_outputs'));p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--replot-json',type=Path);a=p.parse_args()
    if a.threads<1 or a.folds<2 or a.bootstrap<20 or len(set(a.seeds))!=len(a.seeds) or not np.isfinite(a.ridge_fraction) or a.ridge_fraction<=0 or min(a.seeds)<0:p.error('Invalid configuration')
    font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png')
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Wrong JSON')
        draw(r,png);return
    with threadpool_limits(limits=a.threads):r=analyze(a,*load(a))
    r['parameters']['font_actual']=font;r=clean(r);draw(r,png);(a.out_dir/(NAME+'.json')).write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');print('Saved',a.out_dir.resolve())
if __name__=='__main__':main()
