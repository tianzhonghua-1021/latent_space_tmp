#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2a: property effective dimensionality; grouped CV, fixed Ridge, paired bootstrap."""
import argparse, json, hashlib, warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
NAME='5_latent_2a_property_effective_dimensionality'; DPI=600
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


KS=[1,2,4,8,16,32,64]; METHODS=['Top','Low','Remove','Random']; SHORT=['FTIR','RDKit','Polymer','Chain','FTIR cen.']; MC=dict(zip(METHODS,[PALETTE[0],PALETTE[9],PALETTE[11],PALETTE[8]])); TOL_R2=.05; TOL_MAE=.05

def basis(A,y,tr,te,standard,coverage,reg):
    B=A[tr]; ix=np.flatnonzero(np.isfinite(B).mean(0)>=coverage); B=B[:,ix]
    if not len(ix):raise ValueError('No eligible features')
    med=np.nanmedian(B,0); B=np.where(np.isfinite(B),B,med); mu=B.mean(0); sd=B.std(0)
    keep=sd>1e-12*np.maximum(np.abs(B).max(0),1.); ix=ix[keep]; med=med[keep]; mu=mu[keep]; sd=sd[keep]; B=B[:,keep]
    if not len(ix):raise ValueError('No varying features')
    sc=sd if standard else np.ones(len(sd)); Z=(B-mu)/sc; H=A[te][:,ix]; H=(np.where(np.isfinite(H),H,med)-mu)/sc
    U,S,V=np.linalg.svd(Z,full_matrices=False); r=int((S>S[0]*max(Z.shape)*np.finfo(float).eps).sum()); U,S,V=U[:,:r],S[:r],V[:r]
    ym=y[tr].mean(); yc=y[tr]-ym; X=U*S; E=H@V.T; alpha=reg*S[0]**2; beta=(X.T@yc)/(S*S+alpha)
    return X,E,yc,ym,alpha,beta,S,ix

def analyze(a,ids,y,g,A,grid,names,coverage,source):
    fs=list(splits(g,a.seeds,a.folds)); si={s:i for i,s in enumerate(a.seeds)}; n=len(y); ns=len(si); R=a.random_repeats
    keys,inv=np.unique(g,return_inverse=True); W=np.random.default_rng(271828).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=a.bootstrap)[:,inv]; den=W@(y*y)-(W@y)**2/W.sum(1);den=np.where(den>1e-12,den,np.nan)
    def ci(v):return np.nanpercentile(v,[2.5,97.5])
    def summarize(p):
        if not np.isfinite(p).all():raise ValueError('Incomplete OOF predictions')
        ms=[[metrics(y,v) for v in row] for row in p]; out={}
        for q in ['R2','MAE','pearson','spearman']:
            v=np.array([[d[q] for d in row] for row in ms]); out[q]={'mean':np.mean(v),'by_seed':np.mean(v,1),'by_seed_replicate':v}
        # Paired bootstrap: canonical groups with replacement; fixed OOF predictions.
        for q,b in [('R2',1-(W@np.mean((p-y)**2,axis=(0,1)))/den),('MAE',(W@np.mean(abs(p-y),axis=(0,1)))/W.sum(1))]:out[q].update(bootstrap=b,ci95=ci(b))
        return out
    results={}; preds={}; training={}; mean=np.full((ns,1,n),np.nan)
    for s,f,tr,te in fs:mean[si[s],0,te]=y[tr].mean()
    baseline=summarize(mean)
    for i,k in enumerate(NAMES):
        cache=[basis(A[k],y,tr,te,k!='FTIR center',coverage,a.ridge_fraction) for s,f,tr,te in fs]; rmin=min(len(t[6]) for t in cache); dims=[q for q in KS if q<=rmin]; rem=[q for q in dims if q<rmin]
        P={'Full':np.full((ns,1,n),np.nan)}; audit=[]
        for m in METHODS:
            for q in (rem if m=='Remove' else dims):P[f'{m}:{q}']=np.full((ns,R if m=='Random' else 1,n),np.nan)
        for (s,f,tr,te),(X,E,yc,ym,alpha,beta,S,ix) in zip(fs,cache):
            j=si[s]; rank=len(S); P['Full'][j,0,te]=ym+E@beta; var=S*S; score=(S*beta)**2
            audit.append(dict(seed=s,fold=f,rank=rank,alpha=alpha,feature_indices=ix,variance_fraction=np.cumsum(var)/var.sum(),fitted_score_fraction=np.cumsum(score)/max(score.sum(),1e-30)))
            for q in dims:
                P[f'Top:{q}'][j,0,te]=ym+E[:,:q]@beta[:q];P[f'Low:{q}'][j,0,te]=ym+E[:,-q:]@beta[-q:]
                if q in rem:P[f'Remove:{q}'][j,0,te]=ym+E[:,q:]@beta[q:]
            for rep in range(R):
                rng=np.random.default_rng(np.random.SeedSequence([s,f,i,rep,20261202]));Q,_=np.linalg.qr(rng.normal(size=(rank,max(dims)))); XR=X@Q;ER=E@Q;G=XR.T@XR;rhs=XR.T@yc
                for q in dims:
                    b=np.linalg.solve(G[:q,:q]+alpha*np.eye(q),rhs[:q]);P[f'Random:{q}'][j,rep,te]=ym+ER[:,:q]@b
        res={key:summarize(v) for key,v in P.items()};full=res['Full']; criterion=[]
        for key,z in res.items():
            for metric in ['R2','MAE']:
                v=z[metric];b=full[metric];v['delta_full']={'mean':v['mean']-b['mean'],'ci95':ci(v['bootstrap']-b['bootstrap'])}
        for q in dims:
            z=res[f'Top:{q}'];dr=z['R2']['delta_full'];dm=z['MAE']['delta_full'];criterion.append(dict(k=q,passes=bool(dr['ci95'][0]>=-TOL_R2 and dm['ci95'][1]<=TOL_MAE and z['R2']['mean']>0 and full['R2']['mean']>0)))
        good=[v['k'] for v in criterion if v['passes']];results[k]=dict(min_rank=rmin,tested_k=dims,remove_k=rem,metrics=res,criterion=criterion,first_passing_tested_k=min(good) if good else None);preds[k]=P;training[k]=audit
        print(k,'rank',rmin,'full R2',round(full['R2']['mean'],4),'first passing k',min(good) if good else None,flush=True)
    def curve(k,m,metric='R2'):
        z=results[k];q=z['remove_k'] if m=='Remove' else z['tested_k'];v=[z['metrics'][f'{m}:{j}'][metric] for j in q];return dict(k=q,mean=[x['mean'] for x in v],ci95=[x['ci95'] for x in v])
    def contrast(k,k1,k2):
        z=results[k]['metrics'];
        if k1 not in z or k2 not in z:return None
        u,v=z[k1]['R2'],z[k2]['R2'];return dict(mean=u['mean']-v['mean'],ci95=ci(u['bootstrap']-v['bootstrap']))
    pd={chr(97+i):dict(space=k,curves={m:curve(k,m) for m in METHODS},full=results[k]['metrics']['Full']['R2']['mean'],mean_baseline=baseline['R2']['mean']) for i,k in enumerate(NAMES)}
    pd['f']=dict(spaces=NAMES,curves={k:curve(k,'Top','MAE') for k in NAMES},full={k:results[k]['metrics']['Full']['MAE']['mean'] for k in NAMES},mean_baseline=baseline['MAE']['mean'])
    pd['g']=dict(spaces=NAMES,k=KS,matrix=[[results[k]['metrics'][f'Top:{q}']['R2']['delta_full']['mean'] if q in results[k]['tested_k'] else None for q in KS] for k in NAMES])
    for key,k1,k2 in [('h','Top:8','Full'),('i','Remove:8','Full'),('j','Top:8','Random:8')]:pd[key]=dict(spaces=NAMES,k=8,contrasts={k:contrast(k,k1,k2) for k in NAMES})
    pd['k']=dict(spaces=NAMES,first_passing_k=[results[k]['first_passing_tested_k'] for k in NAMES],max_tested_k=[max(results[k]['tested_k']) for k in NAMES],R2_tolerance=TOL_R2,MAE_tolerance=TOL_MAE)
    pd['l']=dict(spaces=NAMES,k=8,variance_fraction=[np.mean([z['variance_fraction'][7] for z in training[k]]) if results[k]['min_rank']>=8 else None for k in NAMES],fitted_score_fraction=[np.mean([z['fitted_score_fraction'][7] for z in training[k]]) if results[k]['min_rank']>=8 else None for k in NAMES])
    return dict(experiment=NAME,target=a.target,source=source,parameters=dict(seeds=a.seeds,folds=a.folds,bootstrap=a.bootstrap,random_repeats=R,ridge_fraction=a.ridge_fraction,min_column_coverage=coverage,dimensions=KS,dpi=DPI,threads=a.threads,font_requested='Arial',bootstrap_seed=271828),cohort=dict(item_ids=ids,actual_log10_barrer=y,canonical_group=g,n_items=n,n_canonical_groups=len(keys)),folds=[dict(seed=s,fold=f,train_indices=tr,test_indices=te) for s,f,tr,te in fs],spaces=results,training_fold_geometry=training,oof=dict(axis_order='seed, random replicate (1 for deterministic), item',predictions=preds,mean_baseline=mean,mean_baseline_metrics=baseline),panel_data=pd,plot_style=dict(palette=PALETTE,space_colors=COLORS,method_colors=MC,dpi=DPI,font='Arial',figsize=[19,13]),limitations=['Train-only preprocessing and PCA. Same full-space Ridge alpha within each fold.','Low = bottom k nonzero PCs; Remove = all PCs except top k; Random = uniform orthonormal basis in train-supported row space.','Random metrics average separately scored draws, not ensemble predictions.','Paired canonical group bootstrap of fixed OOF predictions; not full refit uncertainty.','First passing k is descriptive, not formal equivalence or a validated model selection; no multiplicity correction. Tolerances 0.05 R2 and 0.05 log10 Barrer MAE are pragmatic choices.','Linear Ridge results do not establish intrinsic dimension; canonical group holdout is not family holdout.'])

def draw(r,path):
    from matplotlib.colors import LinearSegmentedColormap
    p=r['panel_data'];fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel()
    titles=[f'{k}: dimension vs prediction' for k in SHORT]+['Top-PC MAE',r'Top-PC $R^2$ minus full',r'Top-8 vs full ($\Delta R^2$)',r'Remove top-8 vs full ($\Delta R^2$)',r'Top-8 vs random-8 ($\Delta R^2$)','First passing tested dimension','Top-8 training geometry']
    for i,t in enumerate(titles):ax[i].set_title(f'({chr(97+i)}) {t}',loc='left',fontweight='bold',fontsize=11);ax[i].spines[['top','right']].set_visible(False);ax[i].spines[['bottom','left']].set_color('#CCCCCC');ax[i].set_axisbelow(True)
    def xstyle(a):a.set_xscale('log',base=2);a.set_xticks(KS,[str(q) for q in KS]);a.set_xlim(.85,75);a.set_xlabel('k (PCs or directions)');a.grid(axis='y',alpha=.13,color=GRAY)
    vals=[v for i in range(5) for m in METHODS for v in p[chr(97+i)]['curves'][m]['mean']]+[v for i in range(5) for ci in p[chr(97+i)]['curves']['Top']['ci95'] for v in ci if v is not None]+[p[chr(97+i)]['full'] for i in range(5)];lo=min(-.1,min(vals)-.04);hi=max(.45,max(vals)+.04)
    for i,k in enumerate(NAMES):
        z=p[chr(97+i)];a=ax[i]
        for m in METHODS:
            c=z['curves'][m];a.plot(c['k'],c['mean'],'o-',ms=3,lw=1.6,color=MC[m],label=m)
            if m=='Top':
                ci=np.asarray(c['ci95'],float);a.fill_between(c['k'],ci[:,0],ci[:,1],color=MC[m],alpha=.14)
        a.axhline(z['full'],ls='--',color=INK,lw=1.1,label='Full');a.axhline(z['mean_baseline'],ls=':',color=GRAY,lw=1,label='Mean');xstyle(a);a.set_ylim(lo,hi);a.set_ylabel(r'Mean OOF $R^2$')
        if i==0:a.legend(frameon=False,ncol=2,fontsize=8)
    z=p['f'];a=ax[5]
    for k in NAMES:
        c=z['curves'][k];a.plot(c['k'],c['mean'],'o-',ms=3,color=COLORS[k],label=k);a.axhline(z['full'][k],color=COLORS[k],ls=':',lw=.8)
    xstyle(a);a.set_ylabel('Mean OOF MAE (log10 Barrer)');a.legend(frameon=False,fontsize=7);a.axhline(z['mean_baseline'],ls='--',color=GRAY,lw=.8)
    z=p['g'];v=np.asarray(z['matrix'],float);lim=max(.1,np.nanmax(abs(v)));cm=LinearSegmentedColormap.from_list('delta',[PALETTE[11],'#FFFFFF',PALETTE[0]]);cm.set_bad('#EEEEEE');im=ax[6].imshow(v,cmap=cm,vmin=-lim,vmax=lim,aspect='auto');ax[6].set_xticks(range(len(KS)),KS);ax[6].set_yticks(range(5),SHORT);ax[6].set_xlabel('Top k PCs')
    for i in range(5):
        for j in range(len(KS)):
            if np.isfinite(v[i,j]):ax[6].text(j,i,f'{v[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(v[i,j])>.7*lim else INK)
    fig.colorbar(im,ax=ax[6],shrink=.8)
    for i,key in [(7,'h'),(8,'i'),(9,'j')]:
        a=ax[i];z=p[key];a.axhline(0,color=GRAY,ls='--',lw=.9)
        for j,k in enumerate(NAMES):
            d=z['contrasts'][k]
            if d is None:continue
            v=d['mean'];l,h=d['ci95'];a.vlines(j,l,h,color=COLORS[k],lw=1.5);a.scatter(j,v,color=COLORS[k],s=30,zorder=3)
        if key=='h':a.axhline(-TOL_R2,color=GRAY,ls=':',lw=.9)
        a.set_xticks(range(5),SHORT,rotation=25);a.set_ylabel(r'Paired mean $\Delta R^2$ (95% interval)');a.grid(axis='y',alpha=.13,color=GRAY)
    z=p['k'];a=ax[10]
    for j,k in enumerate(NAMES):
        v=z['first_passing_k'][j];mx=z['max_tested_k'][j]
        if v is None:a.scatter(j,mx,marker='x',color=GRAY,s=55);a.text(j,mx,'none',fontsize=8,va='bottom',ha='center')
        else:a.bar(j,v,color=COLORS[k],width=.6);a.text(j,v,f'{v}',ha='center',va='bottom',fontsize=9)
    a.set_xticks(range(5),SHORT,rotation=25);a.set_ylabel('Number of PCs');a.set_ylim(0,max(KS)*1.25);a.text(.02,.98,r'$\Delta R^2\geq-0.05$, $\Delta$MAE$\leq0.05$'+'\n95% paired bounds; x = none',transform=a.transAxes,va='top',fontsize=8)
    z=p['l'];a=ax[11];x=np.arange(5);a.bar(x-.18,np.asarray(z['variance_fraction'],float),.36,color=PALETTE[2],label='Variance');a.bar(x+.18,np.asarray(z['fitted_score_fraction'],float),.36,color=PALETTE[9],label='Fitted score');a.set_xticks(x,SHORT,rotation=25);a.set_ylim(0,1.08);a.set_ylabel('Fraction retained (train only)');a.legend(frameon=False)
    fig.suptitle(f"5_latent | Stage 2a: Property effective dimensionality | {r['cohort']['n_items']} matched Items",fontsize=17,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--ridge-fraction',type=float,default=.1);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--random-repeats',type=int,default=20);p.add_argument('--input-json',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'));p.add_argument('--out-dir',type=Path,default=Path('5_latent_2a_outputs'));p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--replot-json',type=Path);a=p.parse_args()
    if a.threads<1 or a.folds<2 or a.bootstrap<20 or a.random_repeats<1 or len(set(a.seeds))!=len(a.seeds) or not np.isfinite(a.ridge_fraction) or a.ridge_fraction<=0 or min(a.seeds)<0:p.error('Invalid configuration')
    font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png')
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Wrong JSON')
        draw(r,png);return
    with threadpool_limits(limits=a.threads):r=analyze(a,*load(a))
    r['parameters']['font_actual']=font;r=clean(r);draw(r,png);(a.out_dir/(NAME+'.json')).write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');print('Saved',a.out_dir.resolve())
if __name__=='__main__':main()
