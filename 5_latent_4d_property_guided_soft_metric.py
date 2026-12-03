#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5_latent 4d: single-space property-guided soft metric learning.
Reuse unchanged 3e. All feature transforms, Ridge axes and model selection are
training-fold local. No multimodal fusion, historical 4_latent weights or deletion.
"""
from __future__ import annotations
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAME='5_latent_4d_property_guided_soft_metric'
PARENT='5_latent_3e_property_aligned_latent_manifold.py'
EPS=1e-12
MODELS=['HD Linear','HD RBF','Ridge1 Linear','Ridge1 RBF','Soft Linear','Soft RBF','Nested selected']
KERNELS=['Linear','RBF']

def parent():
    p=Path(__file__).resolve().with_name(PARENT)
    if not p.is_file(): raise FileNotFoundError('Place unchanged 3e beside 4d: '+str(p))
    s=importlib.util.spec_from_file_location('stage3e',p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def parse(e):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--input-1a',type=Path);p.add_argument('--input-3a',type=Path);p.add_argument('--input-3e',type=Path);p.add_argument('--out-dir',type=Path)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=e.SEEDS)
    p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--teacher-folds',type=int,default=3)
    p.add_argument('--alphas',nargs='+',type=float,default=e.ALPHAS);p.add_argument('--gamma-factors',nargs='+',type=float,default=[.125,.5,1.,2.,8.]);p.add_argument('--weights',nargs='+',type=float,default=[2,4,8,16,32]);p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--scaling-mode',choices=['stable','original'],default='stable');p.add_argument('--scale-floor-relative',type=float,default=.001);p.add_argument('--z-limit',type=float,default=5.)
    p.add_argument('--plot-dpi',type=int,default=600);p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--replot-json',type=Path)
    a=p.parse_args();a.root=a.root.resolve();a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json';a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json';a.out_dir=a.out_dir or a.root/('5_latent_4d_self_test_outputs' if a.self_test else '5_latent_4d_outputs')
    if min(a.threads,a.outer_folds-1,a.inner_folds-1,a.teacher_folds-1)<1 or a.bootstrap<0 or a.plot_dpi<72 or not 0<a.scale_floor_relative<=1 or a.z_limit<=0: p.error('Invalid settings')
    if len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not np.isfinite(a.alphas+a.gamma_factors+a.weights).all() or min(a.alphas+a.gamma_factors)<=0 or min(a.weights)<=1: p.error('Invalid grid/seeds; soft weights must exceed 1')
    a.alphas=sorted(set(a.alphas));a.gamma_factors=sorted(set(a.gamma_factors));a.weights=sorted(set(a.weights));return a

def ridge_alpha(X,y,g,ix,coverage,a,e,seed,nfold):
    loss=np.zeros(len(a.alphas));nf=min(nfold,len(np.unique(g[ix])))
    for tr,va in e.splits(g,ix,nf,seed):
        Z,T=e.prepare(X,tr,va,coverage,a)['hd'];p=e.ridge_path(Z@Z.T,T@Z.T,y[tr],a.alphas)[0];loss+=((p-y[va,None])**2).sum(0)
    return a.alphas[int(loss.argmin())]

def components(X,y,g,tr,te,coverage,a,e,seed,nfold):
    q=e.prepare(X,tr,te,coverage,a);Z,T=q['hd'];alpha=ridge_alpha(X,y,g,tr,coverage,a,e,seed,nfold)
    du=e.ridge_path(Z@Z.T,T@Z.T,y[tr],[alpha])[1][:,0];w=Z.T@du;norm=np.linalg.norm(w)
    if norm<=EPS: raise ValueError('Degenerate Ridge direction')
    w=e.orient(w/norm,Z,y[tr]);u=Z@w;v=T@w;R=Z-np.outer(u,w);S=T-np.outer(v,w)
    assert np.allclose(R@w,0,atol=1e-9) and np.allclose(S@w,0,atol=1e-9)
    return Z,T,u,v,R,S,{'ridge_alpha':alpha,'axis_energy':float(np.mean(u*u)),'feature_dim':Z.shape[1],'test_clipped_fraction':q['stability_audit']['test_clipped_fraction']}

def metric_views(c,weights):
    Z,T,u,v,R,S,_=c;out=[]
    # r is a multiplier of squared distance/linear-kernel contribution, not amplitude.
    # Normalization preserves mean squared training norm; r=1 is exactly the original HD.
    ep=np.mean(u*u);er=np.mean(np.sum(R*R,axis=1));total=ep+er
    if ep<=EPS:raise ValueError('Zero axis energy')
    for r in [1.,*weights,None]:
        if r==1.:U,V=Z,T;frac=ep/total
        elif r is None:U,V=u[:,None]/np.sqrt(ep),v[:,None]/np.sqrt(ep);frac=1.
        else:
            scale=np.sqrt((r*ep+er)/total);U=np.c_[np.sqrt(r)*u,R]/scale;V=np.c_[np.sqrt(r)*v,S]/scale;frac=r*ep/(r*ep+er)
        assert np.isclose(np.mean(np.sum(U*U,axis=1)),total,atol=1e-8)
        out.append((U,V,float(frac)))
    return out

def paths(U,V,y,a,e):
    lin=e.ridge_path(U@U.T,V@U.T,y,a.alphas)[0].T[None,:,:]
    rbf=np.stack([e.ridge_path(*e.rbf_matrices(U,V,f)[:2],y,a.alphas)[0].T for f in a.gamma_factors])
    return [lin,rbf]

def predict(U,V,y,k,gi,ai,a,e):
    K,C=(U@U.T,V@U.T) if k==0 else e.rbf_matrices(U,V,a.gamma_factors[gi])[:2]
    return e.ridge_path(K,C,y,[a.alphas[ai]])[0][:,0]

def ad(U,V,g):
    # Each training group's reference distance is its nearest distinct group.
    # One value per group (median across Items) prevents duplicate-group inflation.
    D=cdist(U,U);D[g[:,None]==g[None,:]]=np.inf;tr=D.min(1);ref=np.sort([np.median(tr[g==x]) for x in np.unique(g)])
    if not np.isfinite(ref).all():raise ValueError('Invalid AD training reference')
    dist=cdist(V,U).min(1);pct=np.searchsorted(ref,dist,side='right')/len(ref)
    return pct,dist,np.quantile(ref,[.5,.75,.9,.95])

def subset_metrics(y,p,mask):
    yy=y[mask];pp=p[mask];den=np.sum((yy-yy.mean())**2) if len(yy) else 0
    if not len(yy):return [np.nan]*3
    return [1-np.sum((yy-pp)**2)/den if den>EPS else np.nan,np.mean(abs(yy-pp)),np.mean((yy-pp)**2)]

def ad_summary(y,p,score,tail,e):
    # p [seed,space,model,item]; score same shape. Common masks from HD for matched comparisons.
    ns,nj,nm,n=p.shape;cuts=[.25,.5,.75,.9,.95,1.];risk=np.full((ns,nj,nm,len(cuts),3),np.nan);cov=np.zeros((ns,nj,len(cuts)));ownrisk=np.full_like(risk,np.nan);owncov=np.zeros((ns,nj,nm,len(cuts)))
    quart=np.full((ns,nj,nm,4,3),np.nan);qn=np.zeros((ns,nj,4),int);tm=np.full((ns,nj,nm,3,3),np.nan);tn=np.zeros((ns,3),int)
    err=p-y;se=err**2;share=np.zeros((nj,nm,3));top=np.argsort(-se[:,:,6,:].mean(0),axis=1);influence=np.full((ns,nj,nm,5,3),np.nan);drops=[0,1,3,5,10];rho=np.full((ns,nj,nm),np.nan);bias=np.full((ns,nj,nm,3),np.nan)
    for s in range(ns):
        for j in range(nj):
            ref=score[s,j,0];qb=np.minimum(np.floor(ref*4).astype(int),3)
            for i,c in enumerate(cuts):
                mask=ref<=c;cov[s,j,i]=mask.mean()
                for m in range(nm):
                    risk[s,j,m,i]=subset_metrics(y,p[s,j,m],mask);own=score[s,j,m]<=c;owncov[s,j,m,i]=own.mean();ownrisk[s,j,m,i]=subset_metrics(y,p[s,j,m],own)
            for k in range(4):
                mask=qb==k;qn[s,j,k]=mask.sum()
                for m in range(nm):quart[s,j,m,k]=subset_metrics(y,p[s,j,m],mask)
            for m in range(nm):
                rho[s,j,m]=e.rho(score[s,j,m],abs(err[s,j,m]));
                for k in range(3):
                    mask=tail[s]==k;tm[s,j,m,k]=subset_metrics(y,p[s,j,m],mask);bias[s,j,m,k]=err[s,j,m,mask].mean() if mask.any() else np.nan
                for k,d in enumerate(drops):influence[s,j,m,k]=subset_metrics(y,p[s,j,m],~np.isin(np.arange(n),top[j,:d]))
        tn[s]=np.bincount(tail[s],minlength=3)
    for k in range(3):share[:,:,k]=(se*(tail[:,None,None,:]==k)).sum((0,3))/np.maximum(se.sum((0,3)),EPS)
    return {'thresholds':cuts,'metric_order':['R2','MAE','MSE'],'common_HD_coverage':e.mean_sd(cov),'common_HD_risk':e.mean_sd(risk),'own_coverage':e.mean_sd(owncov),'own_risk':e.mean_sd(ownrisk),'common_HD_quartiles':e.mean_sd(quart),'quartile_counts':qn,'target_metrics':e.mean_sd(tm),'target_bias':e.mean_sd(bias),'target_counts':tn,'target_SSE_share':share,'AD_error_rho':e.mean_sd(rho),'item_SSE_share':se.sum(0)/np.maximum(se.sum((0,3))[:,:,None],EPS),'top_nested_item_indices':top[:,:10],'excluded_counts':drops,'posthoc_influence':e.mean_sd(influence),'limitations':['AD percentile is based on group-excluded training nearest-neighbor distances in fold-local transformed space; not calibrated uncertainty. Common HD masks compare identical Items; own masks differ.','Target bins use training target 10th/90th percentiles but measured held-out labels to assign bins; diagnostic only.','High-error omissions are retrospective, not validation. Subset R2 changes its denominator. Counts are seed-Item observations, not independent samples.']}

def reference(d,a,e,folds,p):
    path=a.input_3e or a.root/'5_latent_3e_outputs/5_latent_3e_property_aligned_latent_manifold.json'
    if a.self_test or not path.is_file():
        if a.input_3e and not path.is_file():raise FileNotFoundError(path)
        return None
    r=e.read(path);c=r['cohort'];params=r['parameters'];keys=['seeds','outer_folds','inner_folds','alphas','gamma_factors','scaling_mode','scale_floor_relative','z_limit']
    match=r['experiment']=='5_latent_3e_property_aligned_latent_manifold' and c['item_ids']==d['ids'].tolist() and c['canonical_groups']==d['groups'].tolist() and np.allclose(c['CO2_log10_barrer'],d['y']) and all(r['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a']) and all(params[k]==getattr(a,k) for k in keys) and np.array_equal(r['oof']['outer_fold_id'],folds)
    if not match:
        if a.input_3e:raise ValueError('Explicit 3e reference mismatch')
        return {'path':str(path),'matched':False,'reason':'Cohort, settings or folds differ'}
    old=np.asarray(r['oof']['predictions'])[:,:,[8,0],:];delta=np.max(abs(old-p[:,:,:2,:]),axis=(0,1,3));return {'path':str(path),'sha256':e.sha(path),'matched':True,'HD_max_abs_oof_difference':delta,'HD_exact_match':bool(np.max(delta)<1e-7)}

def fit(d,a,e):
    y=d['y'];g=d['groups'];n=len(y);ns=len(a.seeds);nj=len(e.SPACES);nw=len(a.weights)+2;nr=len(a.weights);na=len(a.alphas);ng=len(a.gamma_factors)
    pred=np.full((ns,nj,len(MODELS),n),np.nan);sweep=np.full((ns,nj,2,nw,n),np.nan);score=np.full_like(pred,np.nan);dist=np.full_like(pred,np.nan);folds=np.full((ns,n),-1,int);tail=np.full((ns,n),-1,int);recs=[];fractions=[];choices=np.zeros((nj,2,nr),int);nested_counts=np.zeros((nj,6),int)
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(e.splits(g,np.arange(n),a.outer_folds,seed)):
            print(f'[4d] seed={seed} fold={fi+1}/{a.outer_folds}',flush=True);folds[si,te]=fi;lo,hi=np.quantile(y[tr],[.1,.9]);tail[si,te]=np.where(y[te]<lo,0,np.where(y[te]>hi,2,1));rec={'seed':seed,'fold':fi,'train_indices':tr,'test_indices':te,'target_tail_thresholds':[lo,hi],'spaces':[]};fr=[]
            for j,X in enumerate(d['A']):
                loss=[np.zeros((nw,1,na)),np.zeros((nw,ng,na))];cov=d['coverage'][j]
                inner_seed=seed*1009+fi*37+17
                for ii,(it,iv) in enumerate(e.splits(g,tr,a.inner_folds,inner_seed)):
                    c=components(X,y,g,it,iv,cov,a,e,seed*100003+fi*1009+ii*37+23,a.teacher_folds)
                    for wi,(U,V,_) in enumerate(metric_views(c,a.weights)):
                        for k,P in enumerate(paths(U,V,y[it],a,e)):loss[k][wi]+=np.sum((P-y[iv][None,None,:])**2,axis=2)
                c=components(X,y,g,tr,te,cov,a,e,inner_seed,a.inner_folds);views=metric_views(c,a.weights);fr.append([v[2] for v in views]);opts=[];ads={}
                for k in range(2):
                    for wi,(U,V,_) in enumerate(views):
                        gi,ai=np.unravel_index(loss[k][wi].argmin(),loss[k][wi].shape);sweep[si,j,k,wi,te]=predict(U,V,y[tr],k,gi,ai,a,e)
                    for m,wi_set in [(k,[0]),(k+2,[nw-1]),(k+4,list(range(1,nw-1)))]:
                        wi=min(wi_set,key=lambda w:loss[k][w].min());gi,ai=np.unravel_index(loss[k][wi].argmin(),loss[k][wi].shape);val=loss[k][wi,gi,ai]/len(tr)
                        pred[si,j,m,te]=sweep[si,j,k,wi,te];U,V,frac=views[wi]
                        if wi not in ads:ads[wi]=ad(U,V,g[tr])
                        pct,dd,thr=ads[wi];score[si,j,m,te]=pct;dist[si,j,m,te]=dd
                        if m>=4:choices[j,k,wi-1]+=1
                        opts.append({'model_index':m,'weight_index':wi,'weight':([1.,*a.weights,None][wi]),'axis_only':wi==nw-1,'kernel':KERNELS[k],'alpha':a.alphas[ai],'gamma_factor':a.gamma_factors[gi] if k else None,'inner_mse':val,'axis_energy_fraction':frac,'AD_reference_quantiles':thr})
                # Model selection among all 6 is evaluated independently in outer test.
                best=min(opts,key=lambda v:(v['inner_mse'],v['model_index']));m=best['model_index'];nested_counts[j,m]+=1;pred[si,j,6,te]=pred[si,j,m,te];score[si,j,6,te]=score[si,j,m,te];dist[si,j,6,te]=dist[si,j,m,te]
                rec['spaces'].append({'space':e.SPACES[j],'axis_fit':c[-1],'choices':sorted(opts,key=lambda z:z['model_index']),'nested_selected':m,'sweep_inner_mse':[v.min((1,2))/len(tr) for v in loss]})
            fractions.append(fr);recs.append(rec)
    assert np.isfinite(pred).all() and np.isfinite(sweep).all() and np.isfinite(score).all() and np.isfinite(dist).all() and np.all(folds>=0) and np.all(tail>=0)
    met=np.array([[[e.metrics(y,z) for z in space] for space in s] for s in pred]);sm=np.array([[[[e.metrics(y,z) for z in ker] for ker in space] for space in s] for s in sweep]);cts=[]
    for i,j in [(4,0),(5,1),(4,2),(5,3),(6,0),(6,1)]:
        delta=met[:,:,i,0]-met[:,:,j,0];cts.append({'label':MODELS[i]+' - '+MODELS[j],'mean':delta.mean(0),'sd':e.mean_sd(delta)['sd'],'CI':e.group_boot(y,g,pred[:,:,i,:],pred[:,:,j,:],a.bootstrap)})
    params={k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','teacher_folds','alphas','gamma_factors','weights','bootstrap','scaling_mode','scale_floor_relative','z_limit']}
    return {'experiment':NAME,'revision':'1','target':a.target,'source':d['source'],'parent_sha256':e.sha(Path(__file__).with_name(PARENT)),'reference_3e':reference(d,a,e,folds,pred),'parameters':params,'cohort':{'item_ids':d['ids'],'canonical_groups':g,'CO2_log10_barrer':y,'n_items':n,'n_canonical_groups':len(np.unique(g))},'panel_data':{'spaces':e.SPACES,'models':MODELS,'kernels':KERNELS,'weight_labels':['1']+[f'{w:g}' for w in a.weights]+['Axis only'],'weight_values':[1.,*a.weights,None],'metric_order':['R2','MAE','Spearman'],'metrics_per_seed':met,'metrics':e.mean_sd(met),'sweep_metrics_per_seed':sm,'sweep_metrics':e.mean_sd(sm),'contrasts':cts,'axis_energy_fraction':e.mean_sd(fractions),'soft_weight_counts':choices,'nested_selection_counts':nested_counts,'AD':ad_summary(y,pred,score,tail,e)},'oof':{'predictions':pred,'sweep_predictions':sweep,'AD_percentile':score,'nearest_distance':dist,'target_tail_bin':tail,'outer_fold_id':folds},'outer_folds':recs,'plot_style':{'font':'Arial','dpi':a.plot_dpi,'palette':e.PALETTE},'limitations':['Single-space experiments only; no multimodal fusion.','Soft metric scales squared distance along a fold-local Ridge axis; residual coordinates retained. RMS normalization keeps training total energy fixed; gamma uses training median distance.','Fixed-weight sweeps are descriptive OOF comparisons, not a license to choose weights on outer results. Soft models tune weights in inner CV; nested selected also chooses representation and kernel.','Ridge axis alpha selected with sub-inner grouped linear CV; outer axis fitted using outer-training CV. No validation labels used for feature transforms.','Linear soft weighting changes regularization geometry, not linear hypothesis class. RBF weighting changes neighborhoods.','Bootstrap is conditional on fixed OOF predictions; same cohort reused across stages, not independent external validation.']}

def draw(r,out):
    p=r['panel_data'];style=r['plot_style'];C=style['palette'];short=['FTIR full','Fine core','Fine full','RDKit','Polymer','Chain'];x=np.arange(6);m=np.asarray(p['metrics']['mean'],float);sd=np.asarray(p['metrics']['sd'],float);sw=np.asarray(p['sweep_metrics']['mean'],float);ss=np.asarray(p['sweep_metrics']['sd'],float);labs=p['weight_labels'];W=len(labs);xx=np.arange(W);mc=[C[0],C[1],C[2],C[3],C[4],C[5],'#263754'];hatches=['','','//','//','xx','xx','..'];dpi=style['dpi'];adp=p['AD'];ink='#3C5488'
    def save(fig,suffix):
        path=out/(NAME+suffix+'.png');fig.savefig(path,dpi=dpi,facecolor='white');plt.close(fig);return path
    def grouped(ax,metric,label):
        width=.82/len(MODELS)
        for k in range(len(MODELS)):
            ax.bar(x+(k-3)*width,m[:,k,metric],width*.96,color=mc[k],edgecolor='white',linewidth=.45,hatch=hatches[k],yerr=sd[:,k,metric],error_kw={'ecolor':ink,'elinewidth':.6,'capsize':1.5},label=MODELS[k])
        ax.set_xticks(x,short,rotation=30,ha='right');ax.set_ylabel(label);ax.grid(axis='y',alpha=.16);ax.axhline(0,color=ink,lw=.6)
    fig,axes=plt.subplots(3,3,figsize=(16,12),layout='constrained');ax=axes.ravel()
    for i,label in enumerate([r'OOF $R^2$',r'MAE (log$_{10}$ Barrer)','Spearman rho']):
        grouped(ax[i],i,label);ax[i].set_title(f'({chr(97+i)}) {label}',loc='left')
    ax[0].axhline(.7,ls=':',color=C[0],lw=.7);ax[0].legend(fontsize=6,ncol=2,frameon=False)
    for k in range(2):
        z=p['contrasts'][k];a=ax[3+k];v=np.asarray(z['mean']);a.bar(x,v,color=C);ci=z['CI']
        if ci is not None:
            for j,(l,h) in enumerate(ci):a.vlines(j,l,h,color=ink,lw=1);a.hlines([l,h],j-.08,j+.08,color=ink,lw=.8)
        a.axhline(0,color=ink,lw=.7);a.set_xticks(x,short,rotation=30,ha='right');a.set_ylabel(r'Paired $\Delta R^2$');a.set_title(f'({chr(100+k)}) Soft - HD | {KERNELS[k]}',loc='left');a.grid(axis='y',alpha=.15)
    a=ax[5];fr=np.asarray(p['axis_energy_fraction']['mean']);fs=np.asarray(p['axis_energy_fraction']['sd']);
    for j in range(6):a.plot(xx,fr[j],marker='o',ms=3,color=C[j],label=short[j]);a.fill_between(xx,fr[j]-fs[j],fr[j]+fs[j],color=C[j],alpha=.07)
    a.set_xticks(xx,labs,rotation=30,ha='right');a.set_ylabel('Training energy along axis');a.set_ylim(0,1.05);a.set_title('(f) Effective axis energy',loc='left');a.legend(frameon=False,fontsize=7,ncol=2)
    counts=np.asarray(p['soft_weight_counts']);cm=matplotlib.colors.LinearSegmentedColormap.from_list('count',['white',C[3]])
    for k in range(2):
        a=ax[6+k];z=counts[:,k];im=a.imshow(z,aspect='auto',cmap=cm,vmin=0,vmax=max(1,counts.max()));a.set_xticks(range(W-2),labs[1:-1]);a.set_yticks(x,short);a.set_xlabel('Squared-axis weight ratio');a.set_title(f'({chr(103+k)}) Selected weights | {KERNELS[k]}',loc='left');
        for i,j in np.ndindex(z.shape):a.text(j,i,str(z[i,j]),ha='center',va='center',color='white' if z[i,j]>.6*max(1,counts.max()) else ink)
    a=ax[8];z=np.asarray(p['nested_selection_counts']);a.imshow(z,aspect='auto',cmap=cm,vmin=0,vmax=max(1,z.max()));a.set_xticks(range(6),['HD L','HD R','R1 L','R1 R','Soft L','Soft R'],rotation=30,ha='right');a.set_yticks(x,short);a.set_title('(i) Nested model selection',loc='left')
    for i,j in np.ndindex(z.shape):a.text(j,i,str(z[i,j]),ha='center',va='center',color='white' if z[i,j]>.6*max(1,z.max()) else ink)
    fig.suptitle(f"5_latent | Stage 4d: Property-guided soft metric | {r['cohort']['n_items']} Items / {r['cohort']['n_canonical_groups']} groups\nSingle-space nested grouped validation | error bars: seed SD; contrasts: conditional group CI",fontsize=15,fontweight='bold');paths=[save(fig,'')]
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for j,a in enumerate(axes.ravel()):
        for k,col in enumerate([C[0],C[3]]):
            v=sw[j,k,:,0];s=ss[j,k,:,0];a.plot(xx,v,marker='o',color=col,label=KERNELS[k]);a.fill_between(xx,v-s,v+s,color=col,alpha=.13);a.axhline(m[j,4+k,0],ls='--',lw=.8,color=col,alpha=.8,label=f'{KERNELS[k]} nested soft')
        a.axhline(0,color=ink,lw=.6);a.axhline(.7,color=C[0],ls=':',lw=.7);a.set_xticks(xx,labs,rotation=30,ha='right');a.set_xlabel('Squared-axis weight ratio');a.set_ylabel(r'OOF $R^2$');a.set_title(f'({chr(97+j)}) {short[j]}',loc='left');a.grid(alpha=.15)
        if j==0:a.legend(frameon=False,fontsize=7)
    fig.suptitle('5_latent | Stage 4d: Fixed-ratio response curves\nEach fixed ratio has inner-tuned alpha/gamma; dashed lines: inner-selected soft ratios',fontsize=15,fontweight='bold');paths.append(save(fig,'_weight_sweep'))
    fig,axes=plt.subplots(3,3,figsize=(15,12),layout='constrained');ax=axes.ravel();risk=np.asarray(adp['common_HD_risk']['mean'],float);rs=np.asarray(adp['common_HD_risk']['sd'],float);cov=np.asarray(adp['common_HD_coverage']['mean'],float)
    for j,a in enumerate(ax[:6]):
        for k in [0,1,4,5,6]:
            v=risk[j,k,:,0];s=rs[j,k,:,0];a.plot(100*cov[j],v,marker='o',ms=3,color=mc[k],label=MODELS[k]);a.fill_between(100*cov[j],v-s,v+s,color=mc[k],alpha=.08)
        a.axhline(0,color=ink,lw=.6);a.axhline(.7,ls=':',color=C[0],lw=.7);a.set_xlabel('Retained OOF coverage (%)');a.set_ylabel(r'Subset $R^2$');a.set_title(f'({chr(97+j)}) {short[j]} | common HD AD',loc='left');a.grid(alpha=.15)
        if j==0:a.legend(frameon=False,fontsize=7)
    a=ax[6];quart=np.asarray(adp['common_HD_quartiles']['mean'],float);qs=np.asarray(adp['common_HD_quartiles']['sd'],float)
    for j in range(6):a.plot(np.arange(4),quart[j,6,:,1],marker='o',color=C[j],label=short[j]);a.fill_between(np.arange(4),quart[j,6,:,1]-qs[j,6,:,1],quart[j,6,:,1]+qs[j,6,:,1],color=C[j],alpha=.07)
    a.set_xticks(range(4),['Q1 near','Q2','Q3','Q4 far']);a.set_ylabel('Nested MAE (log10 Barrer)');a.set_title('(g) Error by training-reference AD',loc='left');a.legend(frameon=False,fontsize=7,ncol=2)
    a=ax[7];sh=np.asarray(adp['target_SSE_share'])[:,6];bottom=np.zeros(6)
    for k,(col,label) in enumerate(zip([C[0],C[2],C[1]],['Low tail','Central','High tail'])):a.bar(x,100*sh[:,k],bottom=bottom,color=col,label=label);bottom+=100*sh[:,k]
    a.set_xticks(x,short,rotation=30,ha='right');a.set_ylabel('Nested SSE share (%)');a.set_title('(h) Target extreme contribution',loc='left');a.legend(frameon=False,fontsize=7)
    a=ax[8];inf=np.asarray(adp['posthoc_influence']['mean'],float);isd=np.asarray(adp['posthoc_influence']['sd'],float);dd=adp['excluded_counts']
    for j in range(6):a.errorbar(dd,inf[j,6,:,0],yerr=isd[j,6,:,0],color=C[j],marker='o',ms=3,capsize=2,label=short[j]);
    a.axhline(.7,ls=':',color=C[0],lw=.7);a.set_xlabel('Highest-error Items omitted (post hoc)');a.set_ylabel(r'Subset $R^2$');a.set_title('(i) Error influence (not validation)',loc='left');a.legend(frameon=False,fontsize=7,ncol=2)
    fig.suptitle('5_latent | Stage 4d: Applicability domain and extreme-value audit\nTraining-group reference percentiles | common HD masks within each space | error bars: seed SD',fontsize=15,fontweight='bold');paths.append(save(fig,'_application_domain'));return paths

def main():
    e=parent();a=parse(e);font=e.style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=e.read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Not a 4d JSON')
    else:
        with threadpool_limits(limits=a.threads):r=fit(e.synthetic() if a.self_test else e.load(a),a,e)
    r['plot_style'].update(font_actual=font,dpi=a.plot_dpi);r=e.clean(r);buf=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(buf)>10_000_000:raise ValueError(f'JSON exceeds 10 MB: {len(buf)} bytes; not truncated')
    for path in draw(r,a.out_dir):print(path)
    if not a.replot_json:
        jp=a.out_dir/(NAME+'.json');jp.write_bytes(buf);print(jp)
    print('JSON bytes:',len(buf));print('Mean OOF R2:')
    for space,z in zip(r['panel_data']['spaces'],r['panel_data']['metrics']['mean']):print(space,dict(zip(MODELS,np.round(np.asarray(z)[:,0],4))))
    print('3e reference:',r.get('reference_3e'))

if __name__=='__main__':main()
