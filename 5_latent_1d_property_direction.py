#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1d: linear CO2 property directions. Fresh 1a data only; fixed ridge; grouped CV."""
import argparse, json, hashlib, warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
NAME='5_latent_1d_property_direction'; DPI=600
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

def analyze(a,ids,y,g,A,grid,names,coverage,source):
    cv=list(splits(g,a.seeds,a.folds));si={s:i for i,s in enumerate(a.seeds)};spaces={};pd={};baseline=np.full((len(si),len(y)),np.nan)
    for s,k,tr,te in cv:baseline[si[s],te]=y[tr].mean()
    for k,X in A.items():
        base=fit(X,y,k!='FTIR center',coverage,a.ridge_fraction);d=X.shape[1];ref=direction(base,base,d);P=np.full_like(baseline,np.nan);ds=[];records=[]
        for s,f,tr,te in cv:
            z=fit(X[tr],y[tr],k!='FTIR center',coverage,a.ridge_fraction);P[si[s],te]=predict(z,X[te]);v=direction(z,base,d);ds.append(v);records.append({'seed':s,'fold':f,'train_indices':tr,'test_indices':te,'fit':{q:z[q] for q in ['ix','median','mean','scale','intercept','alpha','coef']},'reference_coordinate_direction':v})
        if not np.isfinite(P).all():raise ValueError('OOF incomplete')
        ds=np.array(ds);m=[metrics(y,p) for p in P];avg=P.mean(0);spaces[k]={'fit':base,'feature_names':names[k],'property_direction':ref,'raw_coordinate_coefficient':np.bincount(base['ix'],weights=base['coef']/base['scale'],minlength=d),'fold_direction_quantiles':np.quantile(ds,[.1,.5,.9],axis=0),'fold_cosines':ds@ref,'folds':records,'oof_predictions':P,'oof_metrics_by_seed':m,'oof_mean_prediction':avg,'descriptive_metrics':metrics(y,base['fitted'])};print(k,'OOF Pearson',round(np.mean([v['pearson'] for v in m]),3),flush=True)
    pd['a']={k:{'pc':np.arange(1,min(30,len(z['fit']['pc_corr']))+1),'abs_r':abs(z['fit']['pc_corr'][:30])} for k,z in spaces.items()}
    pd['b']={k:{'pc':np.arange(1,len(z['fit']['energy'])+1),'energy_cumulative':np.cumsum(z['fit']['energy']),'variance_cumulative':np.cumsum(z['fit']['variance'])} for k,z in spaces.items()}
    pd['c']={'labels':NAMES,'PC1_variance':[spaces[k]['fit']['variance'][0] for k in NAMES],'property_axis_variance':[spaces[k]['fit']['axis_variance'] for k in NAMES]}
    pd['d']={'labels':NAMES,'descriptive_pearson':[spaces[k]['descriptive_metrics']['pearson'] for k in NAMES],**{q:[[v[q] for v in spaces[k]['oof_metrics_by_seed']] for k in NAMES] for q in ['pearson','spearman']}}
    for panel,k in [('e','FTIR'),('f','FTIR center')]:
        z=spaces[k];pd[panel]={'wavenumber':grid,'direction':z['property_direction'],'q10':z['fold_direction_quantiles'][0],'median':z['fold_direction_quantiles'][1],'q90':z['fold_direction_quantiles'][2]}
    masks=[(grid>=l)&(grid<h) for l,h in zip(EDGES[:-1],EDGES[1:])];gf=np.array([m.mean() for m in masks]);be={k:np.array([np.sum(spaces[k]['property_direction'][m]**2) for m in masks]) for k in ['FTIR','FTIR center']};pd['g']={'bands':BANDS,'grid_fraction':gf,'energy':be};pd['h']={'bands':BANDS,'enrichment':{k:np.divide(v,gf,out=np.full_like(v,np.nan),where=gf>0) for k,v in be.items()}}
    pd['i']={'labels':NAMES,'cosines':{k:spaces[k]['fold_cosines'] for k in NAMES}}
    pd['j']={'labels':NAMES+['Mean baseline'],'R2':[[v['R2'] for v in spaces[k]['oof_metrics_by_seed']] for k in NAMES]+[[metrics(y,p)['R2'] for p in baseline]]}
    for panel,k in [('k','FTIR'),('l','FTIR center')]:
        p=spaces[k]['oof_mean_prediction'];pd[panel]={'item_ids':ids,'actual':y,'predicted':p,'diagonal':[min(y.min(),p.min()),max(y.max(),p.max())],'metrics':metrics(y,p)}
    return {'experiment':NAME,'target':a.target,'source':source,'parameters':{'seeds':a.seeds,'folds':a.folds,'ridge_fraction':a.ridge_fraction,'min_column_coverage':coverage,'dpi':DPI,'font_requested':'Arial'},'cohort':{'n_items':len(ids),'item_ids':ids,'actual_log10_barrer':y,'canonical_group':g,'n_canonical_groups':len(set(g))},'spaces':spaces,'FTIR_grid_cm1':grid,'baseline_oof_predictions':baseline,'panel_data':pd,'plot_style':{'palette':PALETTE,'space_colors':COLORS,'dpi':DPI,'wavenumber_label':WAVE},'limitations':['Fixed Ridge alpha = 0.1 times largest training XTX eigenvalue by default; no tuning.','Full-cohort directions/PC correlations descriptive; OOF preprocessing refit in training folds.','Canonical repeat-unit duplicates grouped together; not a chemical-family holdout.','Repeated seeds and fold ranges descriptive, not independent confidence intervals.','Coefficients not reconstructed spectra or causal importance; centered and standardized directions in different units.','Item-mean spectra cannot test within-Item property changes. 1e must harmonize 1c cohort and coordinate scaling before comparing directions.']}

def style(a):
    try:font_manager.findfont('Arial',fallback_to_default=False);f='Arial'
    except ValueError:
        if not a.allow_font_fallback:raise RuntimeError('Arial not installed; install Arial or use --allow-font-fallback for diagnostics')
        f='DejaVu Sans';warnings.warn('Diagnostic font fallback: '+f)
    plt.rcParams.update({'font.family':f,'font.sans-serif':[f],'mathtext.fontset':'custom','mathtext.rm':f,'mathtext.it':f+':italic','mathtext.bf':f+':bold','mathtext.sf':f,'mathtext.default':'regular','axes.unicode_minus':False,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.titlecolor':INK,'font.size':10,'axes.titlesize':12,'legend.fontsize':8});return f

def draw(r,path):
    p=r['panel_data'];fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();x=np.arange(5);short=['FTIR','RDKit','Polymer','Chain','FTIR cen.'];titles=['PC-property association','Property direction in PCA basis','Variance of property direction','Held-out property association','Standardized FTIR direction','Centered FTIR direction','FTIR band coefficient energy','Band energy enrichment','Fold direction stability','Held-out R2 (diagnostic)','FTIR: held-out property axis','Centered FTIR: held-out property axis']
    for i,t in enumerate(titles):
        ax[i].set_title(f'({chr(97+i)}) {t}',loc='left',fontweight='bold');ax[i].spines[['top','right']].set_visible(False);ax[i].spines[['bottom','left']].set_color('#CCCCCC');ax[i].grid(axis='y',alpha=.14,color=GRAY);ax[i].set_axisbelow(True)
    for k in NAMES:
        z=p['a'][k];ax[0].plot(z['pc'],z['abs_r'],color=COLORS[k],label=k,marker='.',ms=3,lw=1.3);z=p['b'][k];ax[1].plot(z['pc'],z['energy_cumulative'],color=COLORS[k],label=k,lw=1.7)
    ax[0].set(xlabel='PC index',ylabel='Absolute Pearson r',ylim=(0,1.03));ax[1].set(xlabel='Number of PCs',ylabel='Cumulative squared coefficient',ylim=(0,1.04))
    for i in [0,1]:ax[i].legend(frameon=False)
    z=p['c'];ax[2].bar(x-.18,z['PC1_variance'],.36,color=PALETTE[2],label='PC1');ax[2].bar(x+.18,z['property_axis_variance'],.36,color=PALETTE[9],label='Property axis');ax[2].set_ylabel('Fraction of total variance');ax[2].set_xticks(x,short,rotation=20);ax[2].legend(frameon=False)
    z=p['d']
    for off,key,col in [(-.2,'pearson',PALETTE[0]),(.2,'spearman',PALETTE[8])]:
        v=np.array(z[key],float);m=v.mean(1);ax[3].bar(x+off,m,.32,color=col,label='OOF '+key,yerr=np.maximum(0,np.vstack([m-v.min(1),v.max(1)-m])),capsize=2)
    ax[3].scatter(x,z['descriptive_pearson'],marker='D',s=20,color=PALETTE[11],label='All-data fit',zorder=4);ax[3].set_xticks(x,short,rotation=20);ax[3].set_ylabel('Correlation');ax[3].legend(frameon=False);ax[3].axhline(0,color=GRAY,lw=.8)
    for i,key,k in [(4,'e','FTIR'),(5,'f','FTIR center')]:
        z=p[key];w=z['wavenumber'];ax[i].fill_between(w,z['q10'],z['q90'],color=COLORS[k],alpha=.2,label='Fold 10-90%');ax[i].plot(w,z['median'],color=GRAY,ls='--',lw=.8,label='Fold median');ax[i].plot(w,z['direction'],color=COLORS[k],lw=1.2,label='All-data axis');ax[i].invert_xaxis();ax[i].set(xlabel=WAVE,ylabel='Signed unit coefficient');ax[i].legend(frameon=False);ax[i].axhline(0,color=GRAY,lw=.6)
    for i,key in [(6,'g'),(7,'h')]:
        z=p[key];xx=np.arange(len(z['bands']));vals=z['energy'] if key=='g' else z['enrichment'];mult=100 if key=='g' else 1
        if key=='g':ax[i].bar(xx-.25,np.array(z['grid_fraction'])*100,.25,color=GRAY,label='Grid fraction')
        for off,k in zip([0,.25] if key=='g' else [-.17,.17],['FTIR','FTIR center']):ax[i].bar(xx+off,np.array(vals[k],float)*mult,.25 if key=='g' else .34,color=COLORS[k],label=k)
        if key=='h':ax[i].axhline(1,color=GRAY,ls='--',lw=.8)
        ax[i].set_xticks(xx,z['bands'],rotation=55,ha='right');ax[i].set_ylabel('Coefficient energy (%)' if key=='g' else 'Energy / grid fraction');ax[i].legend(frameon=False)
    z=p['i'];bp=ax[8].boxplot([z['cosines'][k] for k in NAMES],patch_artist=True)
    for b,k in zip(bp['boxes'],NAMES):b.set_facecolor(COLORS[k]);b.set_alpha(.7)
    for key in ['medians','whiskers','caps']:
        for o in bp[key]:o.set_color(INK)
    ax[8].set_xticks(x+1,short,rotation=20);ax[8].set(ylabel='Signed cosine to full axis',ylim=(-1.05,1.05))
    v=np.array(p['j']['R2']);m=v.mean(1);xx=np.arange(len(m));ax[9].bar(xx,m,color=[COLORS[k] for k in NAMES]+[GRAY],yerr=np.maximum(0,np.vstack([m-v.min(1),v.max(1)-m])),capsize=3);ax[9].axhline(0,color=GRAY,lw=.8);ax[9].set_xticks(xx,short+['Mean'],rotation=25);ax[9].set_ylabel(r'OOF $R^2$ (mean across seeds)')
    for i,key,k in [(10,'k','FTIR'),(11,'l','FTIR center')]:
        z=p[key];ax[i].scatter(z['actual'],z['predicted'],s=23,color=COLORS[k],alpha=.8,edgecolors='white',linewidths=.3);ax[i].plot(z['diagonal'],z['diagonal'],ls='--',color=GRAY,lw=1);ax[i].set(xlabel=r'Actual log$_{10}$ permeability (Barrer)',ylabel=r'OOF log$_{10}$ permeability (Barrer)');ax[i].text(.03,.96,f"r = {z['metrics']['pearson']:.2f}\nMAE = {z['metrics']['MAE']:.2f}",transform=ax[i].transAxes,va='top')
    fig.suptitle(f"5_latent | Stage 1d: Property directions | {r['cohort']['n_items']} matched Items",fontsize=17,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--ridge-fraction',type=float,default=.1);p.add_argument('--input-json',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'));p.add_argument('--out-dir',type=Path,default=Path('5_latent_1d_outputs'));p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--replot-json',type=Path);a=p.parse_args()
    if a.threads<1 or a.folds<2 or len(set(a.seeds))!=len(a.seeds) or not np.isfinite(a.ridge_fraction) or a.ridge_fraction<=0:p.error('Invalid configuration')
    font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png')
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Wrong JSON')
        draw(r,png);return
    with threadpool_limits(limits=a.threads):r=analyze(a,*load(a))
    r['parameters']['font_actual']=font;r=clean(r);draw(r,png);(a.out_dir/(NAME+'.json')).write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');print('Saved',a.out_dir.resolve())
if __name__=='__main__':main()
