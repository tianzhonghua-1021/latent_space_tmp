#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5_latent Stage 4a: nested grouped property-guided multimodal fusion.
Requires the unchanged Stage 3e Python script in the same directory.
All supervised directions, preprocessing and hyperparameters are fold-local.
"""
from __future__ import annotations
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.spatial.distance import pdist, cdist

NAME='5_latent_4a_property_guided_multimodal_fusion'
PARENT=Path(__file__).resolve().with_name('5_latent_3e_property_aligned_latent_manifold.py')
spec=importlib.util.spec_from_file_location('stage3e',PARENT)
if spec is None or spec.loader is None or not PARENT.is_file():
    raise FileNotFoundError(f'Place the original 3e script beside 4a: {PARENT}')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
SPACES=e.SPACES; SHORT=e.SHORT; COLORS=e.PALETTE; EPS=e.EPS
STRATEGIES=['A: HD','B: PCA3','C: Ridge1','D: Active1','E: Ridge1 + residual HD']
HATCHES=['','///','xx']; LEARNERS=['Ridge','RBF-KRR','CatBoost']

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--input-1a',type=Path);p.add_argument('--input-3a',type=Path);p.add_argument('--input-3e',type=Path);p.add_argument('--out-dir',type=Path)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=e.SEEDS)
    p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3);p.add_argument('--teacher-folds',type=int,default=3)
    p.add_argument('--alphas',nargs='+',type=float,default=e.ALPHAS);p.add_argument('--gamma-factors',nargs='+',type=float,default=[.125,.5,1.,2.,8.]);p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--learners',nargs='+',choices=LEARNERS,default=LEARNERS);p.add_argument('--residual-weight',type=float,default=.5,help='Fixed residual block energy fraction in E; not tuned on outer tests')
    p.add_argument('--cat-depths',nargs='+',type=int,default=[3,5]);p.add_argument('--cat-iterations',nargs='+',type=int,default=[150,400]);p.add_argument('--cat-learning-rate',type=float,default=.03)
    p.add_argument('--scaling-mode',choices=['stable','original'],default='stable');p.add_argument('--scale-floor-relative',type=float,default=.001);p.add_argument('--z-limit',type=float,default=5.)
    p.add_argument('--plot-dpi',type=int,default=600);p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--replot-json',type=Path)
    a=p.parse_args();a.root=a.root.resolve();a.input_1a=a.input_1a or a.root/'5_latent_1a_outputs/5_latent_1a_data_space_audit.json';a.input_3a=a.input_3a or a.root/'5_latent_3a_outputs/5_latent_3a_common_scale_geometry.json';a.out_dir=a.out_dir or a.root/('5_latent_4a_self_test_outputs' if a.self_test else '5_latent_4a_outputs')
    if min(a.threads,a.outer_folds-1,a.inner_folds-1,a.teacher_folds-1)<1 or a.bootstrap<0 or a.plot_dpi<72 or not 0<a.residual_weight<1 or not 0<a.scale_floor_relative<=1 or a.z_limit<=0: p.error('Invalid settings')
    if not a.seeds or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or not np.isfinite(a.alphas+a.gamma_factors).all() or min(a.alphas+a.gamma_factors)<=0 or len(set(a.learners))!=len(a.learners):p.error('Invalid grid/seeds/learners')
    if not np.isfinite(a.cat_learning_rate) or a.cat_learning_rate<=0 or min(a.cat_depths+a.cat_iterations)<1:p.error('Invalid CatBoost settings')
    a.alphas=sorted(set(a.alphas));a.gamma_factors=sorted(set(a.gamma_factors));return a

def normalize(U,V):
    """Equal training RMS energy per block, not equal individual coordinate SD."""
    mu=U.mean(0);U=U-mu;V=V-mu
    norm=np.sqrt(np.mean(np.sum(U*U,axis=1)))
    if norm<=EPS:return np.zeros_like(U),np.zeros_like(V),0.
    return U/norm,V/norm,float(norm)

def views(d,tr,te,a,teacher_seed,check=False):
    """Fit every view on tr only; tune teachers exclusively inside tr.
    Test labels are never read by this function. Same normalized coordinate
    system as 3e for direction construction, then equal-energy fusion scaling.
    """
    y=d['y'];g=d['groups'];blocks=[[] for _ in STRATEGIES];audit=[];base=[];scores=[]
    for j,X in enumerate(d['A']):
        q=e.prepare(X,tr,te,d['coverage'][j],a);Z,T=q['hd']
        sub=min(a.teacher_folds,len(set(g[tr])))
        h,l,ll,_,_=e.tune_teacher(X,y,g,tr,d['coverage'][j],a,teacher_seed,sub)
        b=e.coordinates(Z,T,y[tr],a.gamma_factors[h],a.alphas[l],a.alphas[ll]);w=b['w'];u=b['u']
        R=Z-np.outer(Z@w,w);S=T-np.outer(T@w,w)
        assert np.max(abs(R@w))<1e-8 and np.max(abs(S@w))<1e-8
        candidates=[(Z,T),(Z@b['P'][:3].T,T@b['P'][:3].T),(Z@w[:,None],T@w[:,None]),(Z@u[:,None],T@u[:,None])]
        scales=[]
        for k,(U,V) in enumerate(candidates):
            U,V,scale=normalize(U,V);blocks[k].append((U,V));scales.append(scale)
        U,V=blocks[2][-1];R,S,rscale=normalize(R,S);r=a.residual_weight
        blocks[4].append((np.c_[np.sqrt(1-r)*U,np.sqrt(r)*R],np.c_[np.sqrt(1-r)*V,np.sqrt(r)*S]))
        audit.append({'space':SPACES[j],'n_features':Z.shape[1],'teacher_alpha':a.alphas[l],'teacher_gamma_factor':a.gamma_factors[h],'ridge_alpha':a.alphas[ll],'view_rms':scales,'residual_rms':rscale,'clipped_test_fraction':q['stability_audit']['test_clipped_fraction']})
        base.append([b['linear_pred'],b['hd_pred']]);scores.append(np.stack([blocks[2][-1][1][:,0],blocks[3][-1][1][:,0]]))
    result=[]
    for z in blocks:
        U=np.concatenate([v[0] for v in z],axis=1)/np.sqrt(len(z));V=np.concatenate([v[1] for v in z],axis=1)/np.sqrt(len(z));result.append((U,V))
    return result,audit,np.asarray(base),np.asarray(scores)

def configs(a,learner):
    if learner=='Ridge':return [{'alpha':v} for v in a.alphas]
    if learner=='RBF-KRR':return [{'alpha':v,'gamma_factor':f} for f in a.gamma_factors for v in a.alphas]
    return [{'depth':v,'iterations':i} for v in a.cat_depths for i in a.cat_iterations]

def path_predictions(U,V,y,a,learner,seed):
    if learner=='Ridge':return e.ridge_path(U@U.T,V@U.T,y,a.alphas)[0].T
    if learner=='RBF-KRR':
        return np.concatenate([e.ridge_path(*e.rbf_matrices(U,V,f)[:2],y,a.alphas)[0].T for f in a.gamma_factors],axis=0)
    from catboost import CatBoostRegressor
    out=[]
    # Reuse tree prefixes within each depth to reduce compute. No validation set or early stopping.
    for depth in a.cat_depths:
        m=CatBoostRegressor(depth=depth,iterations=max(a.cat_iterations),learning_rate=a.cat_learning_rate,loss_function='RMSE',random_seed=seed%(2**31-1),thread_count=a.threads,verbose=False,allow_writing_files=False,l2_leaf_reg=3.)
        m.fit(U,y)
        for i in a.cat_iterations:out.append(m.predict(V,ntree_end=i))
    return np.asarray(out)

def predict(U,V,y,a,learner,config,seed):
    if learner=='Ridge':return e.ridge_path(U@U.T,V@U.T,y,[config['alpha']])[0][:,0]
    if learner=='RBF-KRR':return e.ridge_path(*e.rbf_matrices(U,V,config['gamma_factor'])[:2],y,[config['alpha']])[0][:,0]
    from catboost import CatBoostRegressor
    m=CatBoostRegressor(**config,learning_rate=a.cat_learning_rate,loss_function='RMSE',random_seed=seed%(2**31-1),thread_count=a.threads,verbose=False,allow_writing_files=False,l2_leaf_reg=3.)
    m.fit(U,y);return m.predict(V)

def reference(d,a,folds,base):
    p=a.input_3e or a.root/'5_latent_3e_outputs/5_latent_3e_property_aligned_latent_manifold.json'
    if a.self_test:return None
    if not p.is_file():
        if a.input_3e:raise FileNotFoundError(p)
        print('No 3e reference: single-space baselines recomputed, not verified against 3e.',flush=True);return None
    j=e.read(p);par=j['parameters'];c=j['cohort']
    keys=['seeds','outer_folds','inner_folds','alphas','gamma_factors','scaling_mode','scale_floor_relative','z_limit']
    if j['experiment']!='5_latent_3e_property_aligned_latent_manifold' or c['item_ids']!=d['ids'].tolist() or c['canonical_groups']!=d['groups'].tolist() or not np.allclose(c['CO2_log10_barrer'],d['y']) or not all(j['source'][k]['sha256']==d['source'][k]['sha256'] for k in ['1a','3a']) or not all(par[k]==getattr(a,k) for k in keys) or not np.array_equal(j['oof']['outer_fold_id'],folds):raise ValueError('3e reference does not match current data/splits/settings; use matching reference or move it outside default path')
    old=np.asarray(j['oof']['predictions'])[:,:, [8,0],:];delta=float(np.max(abs(old-base)))
    if delta>1e-7:raise ValueError(f'3e HD predictions differ: {delta}')
    return {'path':str(p.resolve()),'sha256':e.sha(p),'folds_match':True,'HD_Ridge_RBF_max_abs_prediction_difference':delta,'previous_metrics':j['panel_data']['metrics']['mean']}

def fit(d,a):
    y=d['y'];g=d['groups'];n=len(y);ns=len(a.seeds);nl=len(a.learners);nm=len(STRATEGIES)
    pred=np.full((ns,nm,nl,n),np.nan);base=np.full((ns,6,2,n),np.nan);scores=np.full((ns,6,2,n),np.nan);selected=np.full((ns,n),np.nan);folds=np.full((ns,n),-1,int);null=np.full((ns,n),np.nan);recs=[]
    for si,seed in enumerate(a.seeds):
        for fi,(tr,te) in enumerate(e.splits(g,np.arange(n),a.outer_folds,seed)):
            print(f'[4a] seed {seed} | outer {fi+1}/{a.outer_folds}',flush=True);folds[si,te]=fi;null[si,te]=y[tr].mean()
            losses=[[np.zeros(len(configs(a,l))) for l in a.learners] for _ in STRATEGIES]
            # Fit representation maps on each inner-training fold. Sub-inner teacher
            # CV is fully inside that fold; outer and inner validation labels are unseen.
            for ii,(it,iv) in enumerate(e.splits(g,tr,a.inner_folds,seed*1009+fi*37+17)):
                maps,_,_,_=views(d,it,iv,a,seed*100003+fi*1009+ii*37+23)
                for m,(U,V) in enumerate(maps):
                    for l,learner in enumerate(a.learners):
                        pp=path_predictions(U,V,y[it],a,learner,seed*1009+fi*37+ii)
                        losses[m][l]+=np.sum((pp-y[iv][None,:])**2,axis=1)
            # Refit on outer train, teacher grid selected on exactly the 3e inner split.
            # Use inner-fold count rather than sub-inner count for this outer teacher.
            from copy import copy
            aa=copy(a);aa.teacher_folds=a.inner_folds
            maps,audit,bb,ss=views(d,tr,te,aa,seed*1009+fi*37+17)
            base[si][:,:,te]=bb;scores[si][:,:,te]=ss
            choices=[];best=(np.inf,0,0)
            for m,(U,V) in enumerate(maps):
                for l,learner in enumerate(a.learners):
                    idx=int(np.argmin(losses[m][l]));c=configs(a,learner)[idx];loss=float(losses[m][l][idx]/len(tr))
                    pred[si,m,l,te]=predict(U,V,y[tr],a,learner,c,seed*1009+fi*37+29)
                    choices.append({'strategy':STRATEGIES[m],'learner':learner,'hyperparameters':c,'inner_mse':loss,'feature_dim':U.shape[1]})
                    if loss<best[0]:best=(loss,m,l)
            selected[si,te]=pred[si,best[1],best[2],te]
            recs.append({'seed':seed,'fold':fi,'train_indices':tr,'test_indices':te,'outer_teacher_audit':audit,'choices':choices,'nested_selected':{'strategy':STRATEGIES[best[1]],'learner':a.learners[best[2]],'inner_mse':best[0]}})
    if not all(np.isfinite(v).all() for v in [pred,base,scores,selected,null]) or np.any(folds<0):raise RuntimeError('Incomplete OOF')
    ref=reference(d,a,folds,base)
    met=np.asarray([[[e.metrics(y,p) for p in z] for z in s] for s in pred]);bm=np.asarray([[[e.metrics(y,p) for p in z] for z in s] for s in base]);selm=np.asarray([e.metrics(y,v) for v in selected]);nmets=np.asarray([e.metrics(y,v) for v in null])
    contrasts=[]
    # Within-learner paired comparisons, no cherry-picked learner or dimension.
    for i,j in [(2,0),(2,1),(3,2),(4,2),(4,0)]:
        delta=met[:,i,:,0]-met[:,j,:,0]
        contrasts.append({'label':f'{STRATEGIES[i][0]} - {STRATEGIES[j][0]}','mean':delta.mean(0),'seed_sd':delta.std(0,ddof=1 if ns>1 else 0),'wins':(delta>0).sum(0),'CI':e.group_boot(y,g,pred[:,i],pred[:,j],a.bootstrap)})
    # Predeclared Fine full HD Ridge comparator, not the retrospectively best single model.
    fine=base[:,2,0,:];against=e.group_boot(y,g,pred.reshape(ns,nm*nl,n),np.repeat(fine[:,None,:],nm*nl,axis=1),a.bootstrap)
    dims=np.array([[rec['choices'][m*nl]['feature_dim'] for m in range(nm)] for rec in recs]);counts=np.zeros((nm,nl),int)
    for rec in recs:
        q=rec['nested_selected'];counts[STRATEGIES.index(q['strategy']),a.learners.index(q['learner'])]+=1
    params={k:getattr(a,k) for k in ['seeds','outer_folds','inner_folds','teacher_folds','alphas','gamma_factors','bootstrap','learners','residual_weight','cat_depths','cat_iterations','cat_learning_rate','scaling_mode','scale_floor_relative','z_limit']}
    return {'experiment':NAME,'revision':'1','target':a.target,'source':d['source'],'reference_3e':ref,'parent_script_sha256':e.sha(PARENT),'parameters':params,'cohort':{'item_ids':d['ids'],'canonical_groups':g,'CO2_log10_barrer':y,'n_items':n,'n_canonical_groups':len(set(g))},'panel_data':{'strategies':STRATEGIES,'learners':a.learners,'spaces':SPACES,'metric_order':['R2','MAE','Spearman'],'metrics_per_seed':met,'metrics':e.mean_sd(met),'single_space_metrics_per_seed':bm,'single_space_metrics':e.mean_sd(bm),'single_space_model_order':['HD Ridge','HD RBF'],'nested_selected_metrics_per_seed':selm,'nested_selected_metrics':e.mean_sd(selm),'null_metrics':e.mean_sd(nmets),'paired_contrasts':contrasts,'vs_fine_full_hd_ridge_CI':None if against is None else against.reshape(nm,nl,2),'feature_dim_mean':dims.mean(0),'feature_dim_min':dims.min(0),'feature_dim_max':dims.max(0),'nested_selection_counts':counts,'ridge_axis_score_alignment':e.mean_sd([e.matrix(s[:,0,:]) for s in scores]),'active_axis_score_alignment':e.mean_sd([e.matrix(s[:,1,:]) for s in scores])},'oof':{'predictions':pred,'single_space_predictions':base,'axis_scores':scores,'nested_selected_predictions':selected,'training_mean_predictions':null,'outer_fold_id':folds},'outer_folds':recs,'plot_style':{'font':'Arial','dpi':a.plot_dpi,'palette':COLORS,'hatch_linewidth':.8},'limitations':['Same cohort reused throughout 3a-3f; internal validation, not independent external confirmation.','All six views, including overlapping full/fine spectra, have equal total training RMS energy; overlapping views are not independent modalities.','E uses fixed 50:50 (default) energy allocation within each modality between Ridge1 and all orthogonal residual coordinates. E is not dimensionality reduction; Ridge1 plus full residual spans the original space, with a changed distance metric.','Ridge1 and Active1 are supervised maps fitted only inside the training split. Inner validation teachers tuned inside sub-inner training splits.','Reported configuration-specific OOF estimates are exploratory; the nested-selected prediction is the estimate for selection among A-E and learners.','Conditional group bootstrap resamples fixed OOF predictions, not refitted models. Prior 4_latent R2=0.64 is not a matched baseline and is not used in tuning.','CatBoost uses concatenated coordinates; equal RMS scaling does not ensure equal tree-feature importance.']}

def contrast_color(color):
    rgb=np.array(matplotlib.colors.to_rgb(color));lum=rgb@np.array([.2126,.7152,.0722]);return 'white' if lum<.50 else '#263754'

def bars(ax,values,sd,labels,colors,hatches,legend, ylabel):
    values=np.asarray(values);sd=np.asarray(sd);ng,nl=values.shape;x=np.arange(ng);w=.78/nl
    for j in range(nl):
        for i,c in enumerate(colors):
            ax.bar(x[i]+(j-(nl-1)/2)*w,values[i,j],width=w*.93,color=c,edgecolor=contrast_color(c),linewidth=.4,hatch=hatches[j],yerr=sd[i,j],error_kw={'ecolor':'#263754','capsize':2,'elinewidth':.7})
    ax.set_xticks(x,labels,rotation=30,ha='right');ax.set_ylabel(ylabel);ax.axhline(0,color='#8491B4',lw=.7);ax.grid(axis='y',alpha=.16)
    ax.legend(handles=[Patch(facecolor='#3C5488',edgecolor='white',hatch=h,label=l) for h,l in zip(hatches,legend)],loc='best',frameon=False)

def draw(r,path):
    p=r['panel_data'];v=np.asarray(p['metrics']['mean']);s=np.asarray(p['metrics']['sd']);learn=p['learners'];hs=[HATCHES[LEARNERS.index(l)] for l in learn];strategies=p['strategies'];labs=['A HD','B PCA3','C Ridge1','D Active1','E Ridge1+res.'];sc=[COLORS[i] for i in [0,1,2,3,5]];n=len(learn)
    plt.rcParams['hatch.linewidth']=.8
    fig,axes=plt.subplots(3,3,figsize=(14,11),layout='constrained');axs=axes.ravel()
    for i,(met,label) in enumerate([(0,'OOF R2'),(1,'OOF MAE (log10 Barrer)'),(2,'OOF Spearman rho')]):
        bars(axs[i],v[:,:,met],s[:,:,met],labs,sc,hs,learn,label);axs[i].set_title(f'({chr(97+i)}) Fusion {label}',loc='left')
    b=np.asarray(p['single_space_metrics']['mean']);bs=np.asarray(p['single_space_metrics']['sd']);bars(axs[3],b[:,:,0],bs[:,:,0],SHORT,COLORS,['','///'],['HD Ridge','HD RBF'],'OOF R2');axs[3].set_title('(d) Single-space reference',loc='left')
    axs[0].axhline(b[2,0,0],ls='--',color=COLORS[2],lw=1,label='Fine full Ridge');axs[0].axhline(0.5,ls=':',color='#8491B4',lw=.8)
    ax=axs[4];ct=p['paired_contrasts'];x=np.arange(len(ct));w=.78/n
    for l in range(n):
        xx=x+(l-(n-1)/2)*w;vv=np.asarray([q['mean'][l] for q in ct]);c=COLORS[[3,0,2][LEARNERS.index(learn[l])]]
        ax.bar(xx,vv,w*.9,color=c,edgecolor=contrast_color(c),hatch=hs[l],label=learn[l]);
        for k,q in enumerate(ct):
            if q['CI'] is not None:
                lo,hi=q['CI'][l];ax.vlines(xx[k],lo,hi,color='#263754',lw=.8);ax.hlines([lo,hi],xx[k]-.04,xx[k]+.04,color='#263754',lw=.8)
    ax.axhline(0,color='#8491B4');ax.set_xticks(x,[q['label'] for q in ct]);ax.set_ylabel('Paired delta R2');ax.set_title('(e) Paired contrasts (conditional group CI)',loc='left');ax.legend(frameon=False)
    ax=axs[5];means=np.asarray(p['feature_dim_mean']);ax.bar(np.arange(5),means,color=sc);ax.set_yscale('log');ax.set_xticks(range(5),labs,rotation=30,ha='right');ax.set_ylabel('Input dimension (log scale)');ax.set_title('(f) Fusion input dimensionality',loc='left')
    for i,val in enumerate(means):ax.text(i,val*1.07,f'{val:.0f}',ha='center',fontsize=8)
    ax=axs[6];y=np.asarray(r['cohort']['CO2_log10_barrer']);pr=np.asarray(r['oof']['nested_selected_predictions']);ax.scatter(np.tile(y,len(pr)),pr.ravel(),s=10,alpha=.28,c=COLORS[3]);lo=min(y.min(),pr.min());hi=max(y.max(),pr.max());ax.plot([lo,hi],[lo,hi],ls='--',color=COLORS[0],lw=.8);ax.set_xlabel('Measured log10 CO2 (Barrer)');ax.set_ylabel('OOF predicted log10 CO2');ax.set_title(f"(g) Nested-selected R2 = {p['nested_selected_metrics']['mean'][0]:.3f}",loc='left')
    ax=axs[7];counts=np.asarray(p['nested_selection_counts']);im=ax.imshow(counts,cmap=matplotlib.colors.LinearSegmentedColormap.from_list('selection',['#ffffff',COLORS[3]]),aspect='auto');ax.set_xticks(range(n),learn,rotation=25,ha='right');ax.set_yticks(range(5),labs);ax.set_title('(h) Inner-CV selection counts',loc='left')
    for i,j in np.ndindex(counts.shape):ax.text(j,i,str(counts[i,j]),ha='center',va='center',color='white' if counts[i,j]>.55*counts.max() else '#263754')
    ax=axs[8];m=np.asarray(p['ridge_axis_score_alignment']['mean']);im=ax.imshow(m,vmin=-1,vmax=1,cmap=matplotlib.colors.LinearSegmentedColormap.from_list('align',[COLORS[3],'#ffffff',COLORS[0]]));ax.set_xticks(range(6),SHORT,rotation=45,ha='right');ax.set_yticks(range(6),SHORT);ax.set_title('(i) OOF Ridge1 score alignment',loc='left')
    for i,j in np.ndindex(m.shape):ax.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(m[i,j])>.72 else '#263754')
    fig.colorbar(im,ax=ax,shrink=.8);fig.suptitle(f"5_latent | Stage 4a: Property-guided multimodal fusion | {r['cohort']['n_items']} Items / {r['cohort']['n_canonical_groups']} groups\nNested grouped validation | equal-energy blocks | error bars: seed SD unless marked CI",fontsize=14,fontweight='bold');fig.savefig(path,dpi=r['plot_style']['dpi'],bbox_inches='tight');plt.close(fig)

def main():
    a=parse();font=e.style(a);a.out_dir.mkdir(parents=True,exist_ok=True)
    if a.replot_json:
        r=e.read(a.replot_json)
        if r['experiment']!=NAME:raise ValueError('Not a 4a JSON')
    else:
        with threadpool_limits(limits=a.threads):r=fit(e.synthetic() if a.self_test else e.load(a),a)
    r['plot_style'].update(font_actual=font,dpi=a.plot_dpi);r=e.clean(r);buf=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    if len(buf)>e.LIMIT:raise ValueError(f'JSON exceeds 10 MB: {len(buf)} bytes; not truncated')
    png=a.out_dir/(NAME+'.png');jp=a.out_dir/(NAME+'.json');draw(r,png)
    if not a.replot_json:jp.write_bytes(buf)
    print(f'JSON bytes: {len(buf)}');print(png);print(a.replot_json or jp)
    for k,v in zip(STRATEGIES,r['panel_data']['metrics']['mean']):print(k,dict(zip(r['panel_data']['learners'],np.round(np.asarray(v)[:,0],4))))
    print('Nested-selected R2:',r['panel_data']['nested_selected_metrics']['mean'][0])
if __name__=='__main__':main()
