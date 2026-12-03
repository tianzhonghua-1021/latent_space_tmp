#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1f: cross-representation information distribution. Fresh 1a data, grouped CV, no tuning."""
import argparse, json, hashlib, warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
NAME='5_latent_1f_representation_comparison'; DPI=600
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


def analyze(a,ids,y,g,A,grid,names,coverage,source):
    n=len(y);m=len(NAMES);ns=len(a.seeds);si={s:i for i,s in enumerate(a.seeds)}
    U={};Z={};base={};full={}
    for k in NAMES:
        f=base[k]=fit(A[k],y,k!='FTIR center',coverage,a.ridge_fraction)
        v=A[k][:,f['ix']];v=np.where(np.isfinite(v),v,f['median']);Z[k]=(v-f['mean'])/f['scale']
        u,s,_=np.linalg.svd(Z[k],full_matrices=False);U[k]=u[:,:len(f['variance'])];full[k]=f['fitted']
    gram=[Z[k]@Z[k].T for k in NAMES];gram=[v/np.linalg.norm(v,'fro') for v in gram]
    cka=np.array([[np.sum(v*w) for w in gram] for v in gram])
    k5=min(5,*[U[k].shape[1] for k in NAMES]);k10=min(10,*[U[k].shape[1] for k in NAMES])
    overlap=np.array([[np.linalg.norm(U[i][:,:k5].T@U[j][:,:k5],'fro')**2/k5 for j in NAMES] for i in NAMES])
    def energy(u,v):return (u.T@unit(v-v.mean()))**2
    def cm(v):return np.array([[corr(i,j) for j in v] for i in v])
    own={k:{'pc':np.arange(1,U[k].shape[1]+1),'score_energy':np.cumsum(energy(U[k],full[k])),'coefficient_energy':np.cumsum(base[k]['energy']),'variance':np.cumsum(base[k]['variance'])} for k in NAMES}
    cross=np.array([[np.sum(energy(U[j][:,:k10],full[i])) for j in NAMES] for i in NAMES])
    P=np.full((ns,m,n),np.nan);T=np.full((ns,m,m,n),np.nan);B=np.full((ns,n),np.nan);folds=[]
    # Teacher score is learned using training labels only. Student never sees test labels or test teacher scores during fitting.
    for seed,fold,tr,te in splits(g,a.seeds,a.folds):
        s=si[seed];B[s,te]=y[tr].mean();folds.append(dict(seed=seed,fold=fold,train_indices=tr,test_indices=te))
        models=[fit(A[k][tr],y[tr],k!='FTIR center',coverage,a.ridge_fraction) for k in NAMES]
        for i,k in enumerate(NAMES):P[s,i,te]=predict(models[i],A[k][te])
        for i,k in enumerate(NAMES):
            teacher=predict(models[i],A[k][tr]);T[s,i,i,te]=P[s,i,te]
            for j,l in enumerate(NAMES):
                if i==j:continue
                f=fit(A[l][tr],teacher,l!='FTIR center',coverage,a.ridge_fraction);T[s,i,j,te]=predict(f,A[l][te])
        print(f'Seed {seed} fold {fold+1} complete',flush=True)
    if not all(np.isfinite(v).all() for v in [P,T,B]):raise ValueError('Incomplete OOF arrays')
    pred=np.array([cm(p) for p in P]);res=np.array([cm(y[None,:]-p) for p in P]);rr=np.empty((ns,m,m));r2=np.empty_like(rr)
    for s in range(ns):
        for i in range(m):
            for j in range(m):
                v=P[s,i];w=T[s,i,j];rr[s,i,j]=corr(v,w);den=np.sum((v-v.mean())**2);r2[s,i,j]=1-np.sum((v-w)**2)/den if den>1e-12 else np.nan
    mets={k:[metrics(y,P[s,i]) for s in range(ns)] for i,k in enumerate(NAMES)};mets['Mean']=[metrics(y,p) for p in B]
    def heat(mat,**kw):return {'labels':NAMES,'matrix':mat,**kw}
    pd={'a':heat(cka),'b':heat(overlap,k=k5,random_expectation=k5/(n-1)),'c':{'curves':own},'d':{'labels':NAMES,'PC1_variance':[base[k]['variance'][0] for k in NAMES],'property_axis_variance':[base[k]['axis_variance'] for k in NAMES]},'e':heat(cm([full[k] for k in NAMES])),'f':heat(pred.mean(0),by_seed=pred),'g':heat(res.mean(0),by_seed=res),'h':heat(cross,k=k10,rows='Property score source',columns='PCA space'),'i':heat(rr.mean(0),by_seed=rr,rows='Teacher',columns='Student',diagonal='Self reference'),'j':heat(r2.mean(0),by_seed=r2,rows='Teacher',columns='Student',diagonal='Self reference'),'k':{'labels':NAMES,'pearson':[[v['pearson'] for v in mets[k]] for k in NAMES],'spearman':[[v['spearman'] for v in mets[k]] for k in NAMES]},'l':{'labels':NAMES+['Mean'],'R2':[[v['R2'] for v in mets[k]] for k in NAMES+['Mean']]}}
    for panel in ['k','l']:
        for metric in ['pearson','spearman','R2']:
            if metric in pd[panel]:
                v=np.asarray(pd[panel][metric]);pd[panel][metric+'_summary']={'mean':v.mean(1),'min':v.min(1),'max':v.max(1)}
    return {'experiment':NAME,'target':a.target,'source':source,'parameters':{'seeds':a.seeds,'folds':a.folds,'ridge_fraction':a.ridge_fraction,'min_column_coverage':coverage,'dpi':DPI,'threads':a.threads,'font_requested':'Arial'},'cohort':{'n_items':n,'item_ids':ids,'actual_log10_barrer':y,'canonical_group':g,'n_canonical_groups':len(set(g))},'spaces':{k:{'fit':base[k],'feature_names':names[k],'PCA_item_basis':U[k],'full_property_score':full[k],'metrics_by_seed':mets[k]} for k in NAMES},'folds':folds,'oof':{'space_order':NAMES,'predictions_seed_space_item':P,'teacher_student_seed_teacher_student_item':T,'mean_baseline_seed_item':B,'mean_baseline_metrics':mets['Mean']},'panel_data':pd,'plot_style':{'palette':PALETTE,'space_colors':COLORS,'dpi':DPI,'font':'Arial','wavenumber_label':WAVE,'figsize':[19,13],'sequential':['#FFFFFF',PALETTE[5],PALETTE[7]],'diverging':[PALETTE[0],'#FFFFFF',PALETTE[11]]},'limitations':['a-e,h are full-cohort descriptive analyses; f,g,i-l are held-out diagnostics with train-only preprocessing.','Teacher/student recovery targets model predictions, not actual property. Diagonal is self-reference, not student fitting.','Pooled OOF correlations can reflect fold effects; seed ranges are descriptive, not independent confidence intervals.','High residual agreement does not establish shared mechanisms; low agreement does not prove complementarity.','No comparable replicate-based identity analysis for single-vector structure representations.','Centered FTIR is a preprocessing sensitivity comparison, not a fifth modality. Canonical-group holdout is not chemical-family holdout.']}

def draw(r,path):
    from matplotlib.colors import LinearSegmentedColormap
    p=r['panel_data'];fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();short=['FTIR','RDKit','Polymer','Chain','FTIR cen.'];x=np.arange(5)
    titles=['Representation geometry (linear CKA)',f"Top-{p['b']['k']} PCA score overlap",'Property score in own PCA space','Variance of property axis','All-data property score agreement','OOF property score agreement','OOF residual agreement','Cross-space PCA score projection','Held-out teacher score recovery (r)',r'Held-out teacher score recovery ($R^2$)','Held-out property association',r'Held-out $R^2$ (diagnostic)']
    for i,t in enumerate(titles):
        ax[i].set_title(f'({chr(97+i)}) {t}',loc='left',fontweight='bold',fontsize=11);ax[i].spines[['top','right']].set_visible(False);ax[i].spines[['bottom','left']].set_color('#CCCCCC');ax[i].set_axisbelow(True)
    seq=LinearSegmentedColormap.from_list('seq',r['plot_style']['sequential']);div=LinearSegmentedColormap.from_list('div',r['plot_style']['diverging'])
    def heat(i,key,signed=False):
        z=p[key];v=np.asarray(z['matrix'],float);im=ax[i].imshow(v,cmap=div if signed else seq,vmin=-1 if signed else 0,vmax=1);ax[i].set_xticks(x,short,rotation=35,ha='right');ax[i].set_yticks(x,short)
        for row in range(len(x)):
            for col in range(len(x)):
                val=v[row,col];ax[i].text(col,row,'--' if not np.isfinite(val) else f'{val:.2f}',ha='center',va='center',fontsize=9,color='white' if abs(val)>.78 else INK)
        fig.colorbar(im,ax=ax[i],shrink=.77,pad=.02)
        if key in ['i','j']:ax[i].set(xlabel='Student (diagonal = self)',ylabel='Teacher')
        if key=='h':ax[i].set(xlabel=f"Top-{z['k']} PCA space",ylabel='Property score source')
        if key=='j':ax[i].set_xlabel('Student (colors clipped at -1)')
    heat(0,'a');heat(1,'b');ax[1].set_xlabel(f"Random reference = {p['b']['random_expectation']:.3f}")
    for k in NAMES:
        z=p['c']['curves'][k];ax[2].plot(z['pc'],z['score_energy'],label=k,color=COLORS[k],lw=1.7)
    ax[2].set(xlabel='Number of PCs',ylabel='Fraction of property score energy',ylim=(0,1.04),xlim=(1,30));ax[2].axhline(.9,ls='--',color=GRAY,lw=.8);ax[2].legend(frameon=False)
    z=p['d'];ax[3].bar(x-.18,z['PC1_variance'],.36,color=PALETTE[2],label='PC1');ax[3].bar(x+.18,z['property_axis_variance'],.36,color=PALETTE[9],label='Property axis');ax[3].set_xticks(x,short,rotation=25);ax[3].set_ylabel('Fraction of total variance');ax[3].legend(frameon=False)
    for i,key in [(4,'e'),(5,'f'),(6,'g'),(7,'h'),(8,'i'),(9,'j')]:heat(i,key,key!='h')
    def bars(i,key,metric,off,width,color,label=None):
        z=p[key][metric+'_summary'];v=np.asarray(z['mean']);ax[i].bar(np.arange(len(v))+off,v,width,color=color,label=label,yerr=np.maximum(0,np.array([v-np.asarray(z['min']),np.asarray(z['max'])-v])),capsize=2)
    bars(10,'k','pearson',-.18,.34,PALETTE[0],'Pearson');bars(10,'k','spearman',.18,.34,PALETTE[8],'Spearman');ax[10].set_xticks(x,short,rotation=25);ax[10].set_ylabel('Mean OOF correlation');ax[10].legend(frameon=False);ax[10].axhline(0,color=GRAY,lw=.8)
    bars(11,'l','R2',0,.67,[COLORS[k] for k in NAMES]+[GRAY]);ax[11].set_xticks(np.arange(6),short+['Mean'],rotation=25);ax[11].set_ylabel(r'Mean OOF $R^2$');ax[11].axhline(0,color=GRAY,lw=.8)
    for i in [2,3,10,11]:ax[i].grid(axis='y',alpha=.14,color=GRAY)
    fig.suptitle(f"5_latent | Stage 1f: Cross-representation information | {r['cohort']['n_items']} matched Items",fontsize=17,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--ridge-fraction',type=float,default=.1);p.add_argument('--input-json',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'));p.add_argument('--out-dir',type=Path,default=Path('5_latent_1f_outputs'));p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--replot-json',type=Path);a=p.parse_args()
    if a.threads<1 or a.folds<2 or len(set(a.seeds))!=len(a.seeds) or not np.isfinite(a.ridge_fraction) or a.ridge_fraction<=0:p.error('Invalid configuration')
    font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png')
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Wrong JSON')
        draw(r,png);return
    with threadpool_limits(limits=a.threads):r=analyze(a,*load(a))
    r['parameters']['font_actual']=font;r=clean(r);draw(r,png);(a.out_dir/(NAME+'.json')).write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');print('Saved',a.out_dir.resolve())
if __name__=='__main__':main()
