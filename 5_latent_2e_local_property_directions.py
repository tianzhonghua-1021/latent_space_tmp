#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2e: local property directions."""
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
NAME='5_latent_2e_local_property_directions'; DPI=600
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
from itertools import combinations

REG=.1; MAX_JSON=10_000_000; MIN_GROUPS=10; MIN_TRAIN=8
SHORT=['FTIR','RDKit','Polymer','Chain','FTIR cen.']
METHODS=['Global','Family mean','Shared slope','Local slope']; MC=dict(zip(METHODS,[PALETTE[8],GRAY,PALETTE[0],PALETTE[9]]))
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

def preprocess(A,tr,standard,coverage):
    B=A[tr]; ix=np.flatnonzero(np.isfinite(B).mean(0)>=coverage); B=B[:,ix]; med=np.nanmedian(B,axis=0);B=np.where(np.isfinite(B),B,med);mu=B.mean(0);sd=B.std(0);keep=sd>1e-12*np.maximum(np.abs(B).max(0),1.);ix,med,mu,sd=ix[keep],med[keep],mu[keep],sd[keep]
    if not len(ix):raise ValueError('No varying features')
    Z=(np.where(np.isfinite(A[:,ix]),A[:,ix],med)-mu)/(sd if standard else 1.)
    U,S,V=np.linalg.svd(Z[tr],full_matrices=False);r=int((S>S[0]*max(Z[tr].shape)*np.finfo(float).eps).sum());return Z@V[:r].T

def ridge(X,y):
    # All callers provide centered training X and y.
    U,S,V=np.linalg.svd(X,full_matrices=False)
    if not len(S) or S[0]<1e-12:return np.zeros(X.shape[1]),0.
    alpha=REG*S[0]**2;return V.T@((S/(S*S+alpha))*(U.T@y)),alpha

def cosine(a,b):
    d=np.linalg.norm(a)*np.linalg.norm(b);return float(a@b/d) if d>1e-14 else np.nan

def stat(v):
    v=np.asarray(v,float);v=v[np.isfinite(v)];return dict(median=np.median(v),q10=np.quantile(v,.1),q90=np.quantile(v,.9),n=len(v)) if len(v) else dict(median=None,q10=None,q90=None,n=0)

def bootweights(groups,mask,B,seed=271828):
    # A fixed query group is resampled as a unit; same weights across methods/seeds.
    ix=np.flatnonzero(mask);keys,inv=np.unique(groups[ix],return_inverse=True);rng=np.random.default_rng(seed); counts=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=B);return ix,counts[:,inv].astype(float)

def metric_summary(y,arr,ix,W):
    Y=y[ix];P=arr[:,ix];err=P-Y; e2=(err**2).mean(0);ea=abs(err).mean(0);n=W.sum(1);sst=W@(Y**2)-(W@Y)**2/n
    bR=np.divide(W@e2,sst,out=np.full(len(W),np.nan),where=sst>1e-14);bR=1-bR;bM=(W@ea)/n
    den=np.sum((Y-Y.mean())**2);R=1-e2.sum()/den if den>1e-14 else np.nan
    return {'R2':{'mean':R,'ci95':np.nanquantile(bR,[.025,.975])},'MAE':{'mean':ea.mean(),'ci95':np.quantile(bM,[.025,.975])}},bR,bM

def analyze(a,ids,y,g,A,grid,names,coverage,source):
    n=len(ids);S=len(a.seeds);fams=np.array([family(z) for z in g]);allf=sorted(set(fams));counts={f:len(set(g[fams==f])) for f in allf};eligible=[f for f in allf if counts[f]>=a.min_groups and f!='Unassigned' and not f.startswith('Other ')];fs=list(splits(g,a.seeds,a.folds));seedix={s:i for i,s in enumerate(a.seeds)}
    # Predeclare availability by structural groups alone, common to all spaces.
    valid=np.zeros((S,n),bool);audit=[]
    for s,k,tr,te in fs:
        act=[f for f in eligible if len(set(g[tr][fams[tr]==f]))>=a.min_train_groups]
        valid[seedix[s],te]=np.isin(fams[te],act);audit.append(dict(seed=s,fold=k,active_families=act,train_indices=tr,test_indices=te))
    mask=valid.all(0);fsel=[f for f in eligible if len(set(g[mask&(fams==f)]))>=2];mask &= np.isin(fams,fsel)
    if not mask.any():raise ValueError('No families pass group thresholds on all seeds; inspect cohort or lower explicit thresholds')
    print('Family independent group counts:',counts,'Eligible:',fsel,'Matched queries:',mask.sum(),flush=True)
    F=len(fsel);ix,W=bootweights(g,mask,a.bootstrap);per={f:bootweights(g,mask&(fams==f),a.bootstrap) for f in fsel};spaces={};oof={};panels={}
    panels['a']=dict(families=allf,groups=[counts[f] for f in allf],items=[int((fams==f).sum()) for f in allf],eligible=[f in fsel for f in allf],minimum=a.min_groups)
    panels['b']=dict(families=allf,values=[y[fams==f] for f in allf],eligible=[f in fsel for f in allf])
    for si,space in enumerate(NAMES):
        P={m:np.full((S,n),np.nan) for m in METHODS};transfer=np.full((F,S,n),np.nan);angles=[];stabs={f:[] for f in fsel};local_global=[];alphas=[]
        for (s,k,tr,te),fa in zip(fs,audit):
            j=seedix[s];X=preprocess(A[space],tr,space!='FTIR center',coverage);yt=y[tr];global_b,ga=ridge(X[tr]-X[tr].mean(0),yt-yt.mean());P['Global'][j,te]=yt.mean()+(X[te]-X[tr].mean(0))@global_b
            act=[f for f in fa['active_families'] if f in fsel];local={};xs=[];ys=[]
            for f in act:
                q=tr[fams[tr]==f];mu=X[q].mean(0);ym=y[q].mean();xx=X[q]-mu;yy=y[q]-ym;bb,alpha=ridge(xx,yy);local[f]=(mu,ym,bb);xs.append(xx);ys.append(yy);alphas.append(dict(seed=s,fold=k,family=f,alpha=alpha,n_train_items=len(q),n_train_groups=len(set(g[q]))))
                # Common feature-only anchor cohort, same family, no evaluation claim.
                stabs[f].append((X[fams==f]@bb).tolist())
            if not xs:continue
            shared,sa=ridge(np.vstack(xs),np.concatenate(ys));M=np.full((F,F),np.nan);lg=np.full(F,np.nan)
            for fi,f in enumerate(fsel):
                if f not in local:continue
                mu,ym,b=local[f];lg[fi]=cosine(b,shared)
                for hi,h in enumerate(fsel):
                    if h in local:M[fi,hi]=cosine(b,local[h][2])
                q=te[fams[te]==f];P['Family mean'][j,q]=ym;P['Shared slope'][j,q]=ym+(X[q]-mu)@shared;P['Local slope'][j,q]=ym+(X[q]-mu)@b
                # Transfer source slope to destination's training mean/intercept; no target labels.
                for hi,h in enumerate(fsel):
                    if h in local:transfer[hi,j,q]=ym+(X[q]-mu)@local[h][2]
            angles.append(M);local_global.append(lg)
        if any(not np.isfinite(v[:,mask]).all() for v in P.values()):raise ValueError('Incomplete matched OOF predictions')
        M={};bs={}
        for m,v in P.items():M[m],br,bm=metric_summary(y,v,ix,W);bs[m]=(br,bm)
        def diff(m,base,metric):
            p=0 if metric=='R2' else 1;return dict(mean=M[m][metric]['mean']-M[base][metric]['mean'],ci95=np.nanquantile(bs[m][p]-bs[base][p],[.025,.975]))
        D={m:{met:diff(m,'Shared slope',met) for met in ['R2','MAE']} for m in METHODS if m!='Shared slope'}
        Fmetrics={};TM=np.full((F,F),np.nan);TN=np.zeros((F,F),int)
        for fi,f in enumerate(fsel):
            qi,w=per[f];mm={};bm={}
            for m,v in P.items():mm[m],_,bm[m]=metric_summary(y,v,qi,w)
            Fmetrics[f]=dict(metrics=mm,local_minus_shared_MAE=dict(mean=mm['Local slope']['MAE']['mean']-mm['Shared slope']['MAE']['mean'],ci95=np.quantile(bm['Local slope']-bm['Shared slope'],[.025,.975])))
            for hi,h in enumerate(fsel):
                v=transfer[hi][:,qi];ok=np.isfinite(v)&np.isfinite(P['Local slope'][:,qi]);TN[hi,fi]=ok.sum()
                if ok.all():TM[hi,fi]=np.mean(abs(v-y[qi])-abs(P['Local slope'][:,qi]-y[qi]))
        # fold angle summary; no pairwise significance claim.
        ang=np.array(angles);angle_stats=[[stat(ang[:,i,j]) for j in range(F)] for i in range(F)];ls=np.array(local_global);stability={f:stat([corr(np.asarray(x),np.asarray(z)) for x,z in combinations(stabs[f],2)]) for f in fsel};sharedcos={f:stat(ls[:,i]) for i,f in enumerate(fsel)}
        spaces[space]=dict(metrics=M,vs_shared=D,per_family=Fmetrics,angle_stats=angle_stats,score_stability=stability,local_shared_cosine=sharedcos,transfer_MAE_minus_local=TM,transfer_n_seed_item=TN,fold_local_alpha=alphas)
        oof[space]={m:np.round(v,6) for m,v in P.items()};panels[chr(99+si)]=dict(space=space,families=fsel,matrix=[[t['median'] for t in row] for row in angle_stats],stats=angle_stats)
        print(space,'matched R2 global/shared/local:',*[round(M[m]['R2']['mean'],3) for m in ['Global','Shared slope','Local slope']],flush=True)
    panels['h']=dict(families=fsel,stability={s:spaces[s]['score_stability'] for s in NAMES},local_shared_cosine={s:spaces[s]['local_shared_cosine'] for s in NAMES})
    panels['i']=dict(values={s:spaces[s]['metrics'] for s in NAMES},metric='R2');panels['j']=dict(values={s:spaces[s]['vs_shared']['Local slope']['MAE'] for s in NAMES})
    panels['k']=dict(families=fsel,values={s:[spaces[s]['per_family'][f]['local_minus_shared_MAE'] for f in fsel] for s in NAMES})
    panels['l']=dict(space='FTIR center',families=fsel,matrix=spaces['FTIR center']['transfer_MAE_minus_local'],n=spaces['FTIR center']['transfer_n_seed_item'])
    return dict(experiment=NAME,target=a.target,source=source,parameters=dict(seeds=a.seeds,folds=a.folds,bootstrap=a.bootstrap,bootstrap_seed=271828,ridge_fraction=REG,min_groups=a.min_groups,min_train_groups=a.min_train_groups,min_column_coverage=coverage,threads=a.threads,dpi=DPI,max_json_bytes=MAX_JSON),cohort=dict(item_ids=ids,actual_log10_barrer=y,canonical_group=g,family=fams,n_items=n,n_canonical_groups=len(set(g)),eligible_families=fsel,matched_query_mask=mask,n_matched_queries=int(mask.sum()),n_matched_query_groups=len(set(g[mask]))),folds=audit,spaces=spaces,oof=dict(axis_order='seed,item',predictions=oof),panel_data=panels,plot_style=dict(palette=PALETTE,space_colors=COLORS,method_colors=MC,dpi=DPI,font='Arial',figsize=[19,13]),limitations=['Family classification uses shortest repeat-unit anchor path, SMARTS and fixed precedence; heuristic, not a validated full taxonomy. Acrylate-type may include alpha-substituted non-methyl compounds; Other labels heterogeneous and excluded from local modeling. Family counts use canonical groups, not spectra.','Eligible family threshold is structural only; queries must have an eligible local model in every seed; all methods compared on identical subset. No family left out entirely; this is unseen canonical group within known family, not extrapolation to new chemistry families.','Shared slope uses pooled within-family centered training data from the same eligible families as local models. Global uses all training items. Family mean and shared/local intercept use destination training family mean. Each slope uses lambda=0.1 times its own largest Gram eigenvalue; unequal effective degrees of freedom.','Angles compare slopes in a common training-fold coordinate system, signed cosine; differences can arise from noise, covariance, regularization, or real heterogeneity. Stability uses all feature-only anchors within a family, overlapping training sets; descriptive, not independent validation.','Transfer uses other family slope and destination train intercept/centroid; destination calibration is not zero-shot family transfer.','Group bootstrap resamples fixed OOF predictions across seeds, no refitting; intervals unadjusted, exploratory. Family-specific results have small counts. No model tuning.'])

def draw(r,path):
    p=r['panel_data'];fs=p['h']['families'];F=len(fs);fig,axs=plt.subplots(3,4,figsize=(19,13),layout='constrained');ax=axs.ravel();titles=['Chemical family coverage','CO2 by chemical family']+[f'{s}: local slope cosine' for s in SHORT]+['Local score-space stability','Matched held-out prediction','Local minus shared slope MAE','Within-family MAE change','Centered FTIR: slope transfer']
    for i,t in enumerate(titles):
        ax[i].set_title(f'({chr(97+i)}) {t}',loc='left',fontweight='bold',fontsize=11);ax[i].spines[['top','right']].set_visible(False);ax[i].spines[['bottom','left']].set_color('#CCCCCC');ax[i].set_axisbelow(True)
    def point(a,x,z,c):
        if z['mean'] is None:return
        if all(v is not None for v in z['ci95']):a.vlines(x,*z['ci95'],color=c,lw=1.1)
        a.scatter(x,z['mean'],color=c,s=25,zorder=3)
    def heat(a,M,xl,yl,lim,label):
        from matplotlib.colors import LinearSegmentedColormap
        cm=LinearSegmentedColormap.from_list('div',[PALETTE[0],'#FFFFFF',PALETTE[11]]);cm.set_bad('#EEEEEE');M=np.array(M,float);im=a.imshow(M,cmap=cm,vmin=-lim,vmax=lim,aspect='auto');a.set_xticks(range(len(xl)),xl,rotation=40,ha='right',fontsize=8);a.set_yticks(range(len(yl)),yl,fontsize=8);fig.colorbar(im,ax=a,shrink=.78,label=label)
        for i,j in np.ndindex(M.shape):
            if np.isfinite(M[i,j]):a.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',fontsize=8,color=INK if abs(M[i,j])<.7*lim else 'white')
    z=p['a'];x=np.arange(len(z['families']));c=[PALETTE[0] if b else GRAY for b in z['eligible']];ax[0].bar(x,z['groups'],color=c);ax[0].axhline(z['minimum'],color=PALETTE[3],ls='--',label='Min groups');ax[0].set_xticks(x,z['families'],rotation=45,ha='right',fontsize=8);ax[0].set_ylabel('Canonical groups');ax[0].legend(frameon=False)
    z=p['b'];bp=ax[1].boxplot(z['values'],patch_artist=True,showfliers=True);ax[1].set_xticks(np.arange(1,len(c)+1),z['families'],rotation=45,ha='right',fontsize=8);ax[1].set_ylabel(r'log$_{10}$ permeability (Barrer)');
    for b,col in zip(bp['boxes'],c):b.set_facecolor(col);b.set_alpha(.65)
    for i in range(2,7):heat(ax[i],p[chr(97+i)]['matrix'],fs,fs,1.,'Signed cosine')
    a=ax[7];a.axhline(0,color=GRAY,ls='--');a.set_xticks(range(5),SHORT,rotation=25);a.set_ylabel('Score correlation (median; 10-90%)');a.set_ylim(-1.05,1.05)
    for j,f in enumerate(fs):
        c=PALETTE[[0,8,9,3,11,5,4,10,14][j%9]]
        for i,s in enumerate(NAMES):
            z=p['h']['stability'][s][f];xx=i+(j-(F-1)/2)*min(.16,.7/max(F,1));
            if z['median'] is not None:a.vlines(xx,z['q10'],z['q90'],color=c);a.scatter(xx,z['median'],color=c,s=20)
        a.plot([],[],'o',color=c,label=f)
    a.legend(frameon=False,fontsize=7,ncol=2,loc='lower right')
    a=ax[8];a.axhline(0,color=GRAY,ls='--');a.set_xticks(range(5),SHORT,rotation=25);a.set_ylabel(r'Mean OOF $R^2$')
    for j,m in enumerate(METHODS):
        for i,s in enumerate(NAMES):point(a,i+(j-1.5)*.16,p['i']['values'][s][m]['R2'],MC[m])
        a.plot([],[],'o',color=MC[m],label=m)
    a.legend(frameon=False,fontsize=7,ncol=2)
    a=ax[9];a.axhline(0,color=GRAY,ls='--');a.set_xticks(range(5),SHORT,rotation=25);a.set_ylabel(r'Paired MAE change (log$_{10}$ Barrer)')
    for i,s in enumerate(NAMES):point(a,i,p['j']['values'][s],COLORS[s])
    a.text(.02,.98,'Negative = local better',transform=a.transAxes,va='top',fontsize=8)
    mm=[[z['mean'] for z in p['k']['values'][s]] for s in NAMES];lim=max(.05,np.nanmax(np.abs(np.array(mm,float))));heat(ax[10],mm,fs,SHORT,lim,'Local - shared MAE')
    z=p['l'];lim=max(.05,np.nanmax(np.abs(np.array(z['matrix'],float))));heat(ax[11],z['matrix'],fs,fs,lim,'Transfer - local MAE');ax[11].set_xlabel('Destination family');ax[11].set_ylabel('Source slope family')
    for i in [0,1,7,8,9]:ax[i].grid(axis='y',alpha=.13,color=GRAY)
    fig.suptitle(f"5_latent | Stage 2e: Local property directions | {r['cohort']['n_matched_queries']} matched eligible Items",fontsize=17,fontweight='bold');fig.savefig(path,dpi=DPI,facecolor='white');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--threads',type=int,default=4);p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--folds',type=int,default=5);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--min-groups',type=int,default=MIN_GROUPS);p.add_argument('--min-train-groups',type=int,default=MIN_TRAIN);p.add_argument('--input-json',type=Path,default=Path('5_latent_1a_outputs/5_latent_1a_data_space_audit.json'));p.add_argument('--out-dir',type=Path,default=Path('5_latent_2e_outputs'));p.add_argument('--allow-font-fallback',action='store_true');p.add_argument('--replot-json',type=Path);a=p.parse_args()
    if a.threads<1 or a.folds<2 or a.bootstrap<20 or not a.seeds or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or a.min_train_groups<3 or a.min_groups<a.min_train_groups:p.error('Invalid configuration')
    font=style(a);a.out_dir.mkdir(parents=True,exist_ok=True);png=a.out_dir/(NAME+'.png')
    if a.replot_json:
        r=json.loads(a.replot_json.read_text(encoding='utf-8-sig'))
        if r['experiment']!=NAME:raise ValueError('Wrong JSON')
        draw(r,png);return
    with threadpool_limits(limits=a.threads):r=analyze(a,*load(a))
    r['parameters']['font_actual']=font;r=clean(r);payload=json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(payload)>MAX_JSON:raise RuntimeError(f'JSON size {len(payload)} exceeds {MAX_JSON}')
    draw(r,png);(a.out_dir/(NAME+'.json')).write_bytes(payload);print(f'Saved {len(payload)/1e6:.3f} MB JSON and 600 DPI PNG in {a.out_dir.resolve()}')
if __name__=='__main__':main()
