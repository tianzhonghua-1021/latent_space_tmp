#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""19h: frozen-model overfitting audit + five-row FTIR information landscape.
One Item, one label; all prediction preprocessing is training-fold local.
Requires 19a, 19b, 19g and the existing project data dependencies.
Historical model selection bias cannot be removed by re-splitting the same data.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from threadpoolctl import threadpool_limits
import importlib.util, sys

NAME='4_latent_19h_overfitting_audit_and_ftir_landscape'
COL=['#4779a9','#308e85','#c57d57','#8b79a9','#9a9fa5']
MODELS={'FTIR A':(0,10,False),'FTIR B':(0,30,False),'Model A':(.05,10,False),'Model B':(.1,30,False),'A N5-drop':(.05,10,True)}
PRIMARY=['Model A','Model B','A N5-drop']
WINDOWS={'860-920':(860,920),'1120-1200':(1120,1200),'1740-1800':(1740,1800),'2200-2280':(2200,2280),'2800-3000':(2800,3000),'3200-3400':(3200,3400)}
FRACTIONS=[.25,.5,.75,1.]

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=['CO2'],default='CO2');p.add_argument('--seeds',nargs='+',type=int,default=[40,42,123,2025,2026]);p.add_argument('--fresh-seeds',nargs='+',type=int,default=[19081,19082,19083,19084,19085]);p.add_argument('--outer-folds',type=int,default=5);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--permutations',type=int,default=200);p.add_argument('--learning-repeats',type=int,default=3);p.add_argument('--dpi',type=int,default=600);p.add_argument('--self-test',action='store_true')
    p.add_argument('--ftir-dim',type=int,default=24);p.add_argument('--polymer-dim',type=int,default=24);p.add_argument('--encoder-mode',choices=['require'],default='require');p.add_argument('--preprocess',choices=['raw','spectrum_zscore'],default='raw');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--embedding-prefix',default='emb_');p.add_argument('--recovery-threshold',type=float,default=.3)
    for k in ('input-dir','reference-script','reference-14e','reference-14f','manifest','reference-16a','reference-17e','reference-18c','reference-19a','reference-19b','reference-19g','reference-19g-json','checkpoint','embedding-npz','polymer-embeddings','out-dir'):p.add_argument('--'+k)
    a=p.parse_args();a.allow_no_manifest=False
    if a.self_test:a.seeds=[40,42];a.fresh_seeds=[19081,19082];a.outer_folds=3;a.inner_folds=2;a.permutations=12;a.bootstrap=100;a.learning_repeats=2
    if min(a.threads,a.bootstrap,a.permutations,a.learning_repeats,a.dpi)<1 or min(a.outer_folds,a.inner_folds)<2 or not -1<a.recovery_threshold<1: p.error('Invalid options')
    if len(set(a.seeds))!=len(a.seeds) or len(set(a.fresh_seeds))!=len(a.fresh_seeds) or set(a.seeds)&set(a.fresh_seeds):p.error('Seeds must be unique and disjoint')
    return a

def imp(path,name):
    path=Path(path).resolve();spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m,path

def metrics(y,p):
    e=np.asarray(p)-y;v=np.var(y);return {'R2':float(1-np.mean(e**2)/v) if v>1e-12 else None,'RMSE':float(np.sqrt(np.mean(e**2))),'MAE':float(np.mean(abs(e)))}

def summarize(y,p):
    v=[metrics(y,q) for q in p];return {'mean_R2':float(np.mean([r['R2'] for r in v])),'seed_R2':[r['R2'] for r in v],'RMSE':float(np.sqrt(np.mean((p-y)**2))),'MAE':float(np.mean(abs(p-y))),'seed_R2_sd':float(np.std([r['R2'] for r in v],ddof=1)) if len(v)>1 else None}

def build(m,b,g,X,grid,tr,te):
    F,H,FM,FN,ix=m.prep(X['FTIR'],tr,te);w=np.ones(len(ix));j=(grid[ix]>=1120)&(grid[ix]<=1200);k=(grid[ix]>=3200)&(grid[ix]<=3400);w[j]=8;w[k]=4
    KF=b.plus(b.gram(np.c_[F[:,~(j|k)],FM],np.c_[H[:,~(j|k)],FN]),b.scale(b.gram(F[:,j],H[:,j]),8),b.scale(b.gram(F[:,k],H[:,k]),4))
    A,Z,M,N,cix=m.prep(X['Chain'],tr,te);groups=m.groups();selected=np.r_[groups['N3'],groups['N5']];ok=np.isin(cix,selected);A,Z,cix=A[:,ok],Z[:,ok],cix[ok]
    D=cdist(A,A,'sqeuclidean');E=cdist(Z,A,'sqeuclidean');dd=D[np.triu_indices(len(A),1)];dd=dd[dd>1e-12];gamma=1/np.median(dd) if len(dd) else 0.
    CL=b.gram(A,Z);CM=b.gram(M,N);R=g.rbf(D,E,gamma);s=np.trace(CL[0])/max(np.trace(R[0]),1e-12);CR=b.scale(R,s);KC=b.plus(CR,CM);t=np.trace(KF[0])/max(np.trace(KC[0]),1e-12)
    n3=np.isin(cix,groups['N3']);R3=g.rbf(cdist(A[:,n3],A[:,n3],'sqeuclidean'),cdist(Z[:,n3],A[:,n3],'sqeuclidean'),gamma);KC3=b.plus(b.scale(R3,s),CM)
    pairs={key:b.plus(KF,b.scale(KC3 if drop else KC,cw*t)) for key,(cw,alpha,drop) in MODELS.items()}
    # Exact 19g ablation: preserve all original Chain scale factors, gamma and missingness mask.
    windows={}
    for name,(lo,hi) in WINDOWS.items():
        q=(grid[ix]>=lo)&(grid[ix]<=hi);drop=b.gram(F[:,q]*np.sqrt(w[q]),H[:,q]*np.sqrt(w[q]));windows[name]={key:b.plus(pairs[key],b.scale(drop,-1)) for key in ('Model A','Model B')}
    return pairs,windows,CR,CM,{'gamma':gamma,'chain_rbf_scale':s,'chain_to_ftir_scale':t,'chain_numeric_dim':len(cix),'chain_mask_dim':M.shape[1]}

def fit(pair,y,alpha):
    K,J=pair;ev,U=np.linalg.eigh((K+K.T)*.5);ev=np.maximum(ev,0);B=(U/(ev+alpha))@U.T;B=B-B.mean(1)[:,None];operator=J@B+1/len(y);pred=operator@y;train=y.mean()+K@B@y;df=1+np.sum(ev/(ev+alpha));return pred,train,float(df),operator

def recovery_pairs(m,b,X,tr,te,a,CR,CM):
    out={'Chain RBF':CR,'Chain mask':CM}
    for key,dim in [('RDKit',10),('Polymer',a.polymer_dim)]:
        A,Z,M,N,_=m.prep(X[key],tr,te);r=min(dim,A.shape[1],len(tr)-1)
        if r and key=='Polymer':
            p=PCA(n_components=r,svd_solver='full').fit(A);A,Z=m.std(p.transform(A),p.transform(Z))
        out['RDKit' if key=='RDKit' else 'Pre-trained Polymer']=b.gram(A,Z);out[key+' mask']=b.gram(M,N)
    return out

def eval_protocol(name,sets,m,b,g,X,d,a,extra=False):
    y=np.asarray(d['y']);n=len(y);ids=np.asarray(d['ids'],str);grid=np.asarray(d['grid']);P={k:np.full((len(sets),n),np.nan) for k in MODELS};records=[];operators=[];recovery={};abl={};LC={};LTrain={};leave={};Y=X['FTIR']
    for si,(seed,splits) in enumerate(sets):
        seen=np.zeros(n,int)
        for fi,(tr,te) in enumerate(splits):
            tr=np.asarray(tr,int);te=np.asarray(te,int);b.checksplit(tr,te,np.arange(n));seen[te]+=1
            print(f'[19h] {name} seed={seed} fold={fi+1} ntrain={len(tr)} ntest={len(te)}',flush=True)
            pairs,windows,CR,CM,meta=build(m,b,g,X,grid,tr,te);rec={'seed':int(seed),'fold':fi,'train_items':ids[tr],'test_items':ids[te],'models':{},**meta};ops={}
            for key,pair in pairs.items():
                al=MODELS[key][1];q,pt,df,op=fit(pair,y[tr],al);P[key][si,te]=q;ops[key]=op;rec['models'][key]={'train':metrics(y[tr],pt),'test':metrics(y[te],q),'effective_df_including_intercept':df,'df_fraction':df/len(tr)}
            records.append(rec)
            if not extra:continue
            operators.append((si,tr,te,ops))
            Ytr=Y[tr].copy();med=np.nanmedian(np.where(np.isfinite(Ytr),Ytr,np.nan),axis=0);med=np.where(np.isfinite(med),med,0);Ytr=np.where(np.isfinite(Ytr),Ytr,med)
            for label,q in recovery_pairs(m,b,X,tr,te,a,CR,CM).items():
                v=g.translate(q,Ytr,alpha=.1);recovery.setdefault(label,np.full((len(sets),n,len(grid)),np.nan))[si,te]=v
            for window,arms in windows.items():
                for key,q in arms.items():abl.setdefault(key+'/'+window,np.full((len(sets),n),np.nan))[si,te]=fit(q,y[tr],MODELS[key][1])[0]
            for rep in range(a.learning_repeats):
                order=np.random.default_rng(1908000+si*1000+fi*30+rep).permutation(tr)
                for frac in FRACTIONS:
                    it=order[:max(5,int(round(frac*len(tr))))] if frac<1 else tr
                    sub=pairs if frac==1 else build(m,b,g,X,grid,it,te)[0]
                    for key in PRIMARY:
                        q,pt,df,_=fit(sub[key],y[it],MODELS[key][1]);lc_key=(key,frac);LC.setdefault(lc_key,np.full((len(sets),a.learning_repeats,n),np.nan))[si,rep,te]=q;LTrain.setdefault(lc_key,[]).append({'seed':seed,'fold':fi,'repeat':rep,'n_train':len(it),'R2':metrics(y[it],pt)['R2'],'RMSE':metrics(y[it],pt)['RMSE'],'df':df})
            # True refit after excluding Item 193, not merely removing its metric contribution.
            it=tr[ids[tr]!='193'];iv=te[ids[te]!='193']
            if len(iv):
                sub=pairs if len(it)==len(tr) and len(iv)==len(te) else build(m,b,g,X,grid,it,iv)[0]
                for key in PRIMARY:leave.setdefault(key,np.full((len(sets),n),np.nan))[si,iv]=fit(sub[key],y[it],MODELS[key][1])[0]
        assert np.all(seen==1)
    assert all(np.isfinite(v).all() for v in P.values())
    return P,records,operators,recovery,abl,LC,LTrain,leave

def structure_splits(m,X,d,a):
    # Cohort-wide X-only grouping defines an intentionally hard internal shift test.
    # These coordinates are used ONLY to define folds, never to train the predictor.
    n=len(d['y']);idx=np.arange(n);A,_,_,_,_=m.prep(X['RDKit'],idx,idx);B,_,_,_,_=m.prep(X['Polymer'],idx,idx)
    if B.shape[1]:B=PCA(n_components=min(24,B.shape[1],n-1),svd_solver='full').fit_transform(B)
    C=np.c_[A/max(np.linalg.norm(A),1e-12),B/max(np.linalg.norm(B),1e-12)]
    lab=KMeans(n_clusters=a.outer_folds,random_state=19088,n_init=20).fit_predict(C)
    if len(np.unique(lab))!=a.outer_folds:raise ValueError('Degenerate structure clusters')
    return [(19088,[(idx[lab!=k],idx[lab==k]) for k in sorted(set(lab))])],lab

def check_history(m,d,a,root,src,paths,P,rec,R):
    if a.self_test:return {'status':'synthetic only'}
    p=Path(a.reference_19g_json or root/'4_latent_19g_outputs'/'4_latent_19g_kernel_latent_space_interpretation.json');j=json.loads(p.read_text(encoding='utf-8-sig'))
    if j['experiment']!='4_latent_19g_kernel_latent_space_interpretation' or j['target']!=a.target or j['cohort']['Item']!=np.asarray(d['ids'],str).tolist() or not np.allclose(j['cohort']['actual_log10'],d['y'],atol=1e-7,rtol=0):raise ValueError('19g cohort mismatch')
    for k in ['Dataset_sha256','graphs_sha256','manifest_sha256']:
        if j['source'][k]!=d['source'][k]:raise ValueError('Source mismatch: '+k)
    for k in ['seeds','outer_folds','preprocess']:
        if j['parameters'][k]!=getattr(a,k):raise ValueError('Protocol mismatch: '+k)
    if j['reference_18c_17e']['sha256']!=src['sha256']:raise ValueError('17e cache mismatch')
    for k,p0 in paths.items():
        if k in j['reference_scripts'] and j['reference_scripts'][k]['sha256']!=m.sha(p0):raise ValueError('Changed helper: '+k)
    old={(r['seed'],r['fold']):r for r in j['outer_folds']}
    for r in rec:
        q=old[r['seed'],r['fold']]
        for k in ['train_items','test_items']:
            if sorted(q[k])!=sorted(r[k]):raise ValueError('Historical fold mismatch')
    lookup={'Model A':'A/Full','Model B':'B/Full','A N5-drop':'A/Chain drop/N5','FTIR A':'A/FTIR only','FTIR B':'B/FTIR only'};err={k:float(np.max(abs(P[k]-np.asarray(j['OOF_predictions'][v])))) for k,v in lookup.items()}
    oldr=np.asarray(j['spectral_recovery']['Chain RBF numeric']['R2_wavenumber'],float);newr=R['Chain RBF'];err['Chain RBF recovery']=float(np.nanmax(abs(oldr-newr)))
    if max(err.values())>1e-6:raise ValueError('Historical reproduction failed: '+str(err))
    return {'status':'reproduced 19g OOF and Chain RBF recovery (19g reproduced 19f)','max_abs_difference':err,'sha256':m.sha(p)}

def paired(y,p,q,idx):
    delta=((q-y)**2-(p-y)**2).mean(0);den=np.var(y[idx],axis=1);z=np.divide(delta[idx].mean(1),den,out=np.full(len(idx),np.nan),where=den>1e-12);return {'delta_R2':float(delta.mean()/np.var(y)),'CI95':np.nanpercentile(z,[2.5,97.5]),'positive_seeds':int((np.mean((q-y)**2-(p-y)**2,axis=1)>0).sum())}

def absolute_ci(y,p,idx):
    den=np.var(y[idx],axis=1);num=((p-y)**2).mean(0)[idx].mean(1);z=1-np.divide(num,den,out=np.full(len(idx),np.nan),where=den>1e-12);return np.nanpercentile(z,[2.5,97.5])

def permutations(y,ops,ns,nperm,P):
    rng=np.random.default_rng(19089);Y=np.array([rng.permutation(y) for _ in range(nperm)]).T;out={}
    for key in PRIMARY:
        pp=np.full((ns,len(y),nperm),np.nan)
        for si,tr,te,operators in ops:pp[si,te,:]=operators[key]@Y[tr,:]
        assert np.isfinite(pp).all();null=1-np.mean((pp-Y[None,:,:])**2,axis=(0,1))/np.var(y);obs=summarize(y,P[key])['mean_R2'];out[key]={'null_R2':null,'mean':float(null.mean()),'p95':float(np.percentile(null,95)),'observed_R2':obs,'empirical_p':float((1+sum(null>=obs))/(1+nperm))}
    return out

def draw_landscape(ax,grid,R,sens,a,g):
    rows=['Full FTIR','RDKit','Pre-trained Polymer','Chain RBF','CO₂-sensitive'];colors=['#c8cdd2','#4f81bd','#8f79b6','#d18a5a','#27877f'];step=float(np.median(np.diff(grid)));xmin=grid.min()-step/2;xmax=grid.max()+step/2;intervals={}
    for i,label in enumerate(rows):
        ax.barh(i,xmax-xmin,left=xmin,height=.27,color='#e8eaec',edgecolor='none')
        if i==0:ax.barh(i,xmax-xmin,left=xmin,height=.27,color=colors[i],edgecolor='none');continue
        if i<4:
            runs=g.runs(grid,R[label],a.recovery_threshold);intervals[label]=runs
            for lo,hi,n in runs:
                ax.barh(i,hi-lo+step,left=lo-step/2,height=.27,color=colors[i],edgecolor='none')
                if hi-lo>=65:ax.text((lo+hi)/2,i-.20,f'{lo:.0f}–{hi:.0f}',ha='center',va='bottom',fontsize=7,color=colors[i])
        else:
            for label2,v in sens.items():
                lo,hi=WINDOWS[label2];status=v['status'];
                if status=='none':continue
                solid=status=='both_positive_CI';c='#27877f' if solid else '#a7d6d0';ax.barh(i,hi-lo,left=lo,height=.31,color=c,edgecolor='#27877f',lw=.5);ax.text((lo+hi)/2,i+.24,label2,ha='center',va='top',fontsize=7,color='#237a73')
    ax.set(yticks=np.arange(5),yticklabels=rows,ylim=(4.65,-.65),xlim=(xmax,xmin),xlabel='Wavenumber (cm⁻¹)',title='g | FTIR information landscape — three structure views + CO₂ sensitivity');ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
    ax.legend(handles=[Patch(facecolor='#808b96',label=f'Recovery: OOF R² ≥ {a.recovery_threshold:g}, ≥3 consecutive points'),Patch(facecolor='#27877f',label='CO₂: both A/B 95% CI > 0'),Patch(facecolor='#a7d6d0',edgecolor='#27877f',label='CO₂: positive loss, weaker CI evidence')],loc='upper center',bbox_to_anchor=(.5,-.22),ncol=3,frameon=False,fontsize=8)
    return intervals

def plot(d,a,g,S,rec,L,perm,R,sens,uq,path):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'normal','axes.linewidth':.9,'legend.fontsize':8})
    fig=plt.figure(figsize=(13.5,12.3),layout='constrained');gs=fig.add_gridspec(3,3,height_ratios=[1,1,.9]);ax=[fig.add_subplot(gs[i,j]) for i in range(2) for j in range(3)];land=fig.add_subplot(gs[2,:]);x=np.arange(len(PRIMARY));w=.24
    for i,protocol in enumerate(['Historical','Fresh','Cluster']):ax[0].bar(x+(i-1)*w,[S[protocol][k]['mean_R2'] for k in PRIMARY],w,color=COL[i],label=protocol)
    ax[0].set(xticks=x,xticklabels=PRIMARY,title='a | Internal generalization',ylabel='OOF R²');ax[0].legend()
    for i,k in enumerate(PRIMARY):
        rr=[r['models'][k] for r in rec];ax[1].boxplot([[z['train']['RMSE'] for z in rr],[z['test']['RMSE'] for z in rr]],positions=[i*3,i*3+1],widths=.7,patch_artist=True,boxprops={'facecolor':COL[i],'alpha':.65},medianprops={'color':'black'},showfliers=True)
    ax[1].set(xticks=[0,1,3,4,6,7],xticklabels=['Tr','Te']*3,title='b | Train vs test error',ylabel='Fold RMSE (log₁₀)');ax[1].text(.5,-.18,'Model A       Model B       A N5-drop',transform=ax[1].transAxes,ha='center',fontsize=8)
    for i,k in enumerate(PRIMARY):
        rr=[r['models'][k]['df_fraction'] for r in rec];ax[2].boxplot(rr,positions=[i],widths=.6,patch_artist=True,boxprops={'facecolor':COL[i],'alpha':.7},medianprops={'color':'black'})
    ax[2].set(xticks=x,xticklabels=PRIMARY,title='c | Effective degrees of freedom',ylabel='df / n_train',ylim=(0,1.05))
    for i,k in enumerate(PRIMARY):
        v=[L[k][str(f)] for f in FRACTIONS];ax[3].plot(FRACTIONS,[z['OOF_R2'] for z in v],'-o',color=COL[i],label=k);ax[3].plot(FRACTIONS,[z['mean_train_R2'] for z in v],'--',color=COL[i],alpha=.65)
    ax[3].set(title='d | Learning curves',xlabel='Training fraction',ylabel='R² (solid: OOF; dashed: train)',xticks=FRACTIONS);ax[3].legend()
    for i,k in enumerate(PRIMARY):
        ax[4].hist(perm[k]['null_R2'],bins=18,histtype='step',color=COL[i],lw=1.4,label=k);ax[4].axvline(perm[k]['observed_R2'],color=COL[i],ls='--',lw=1.1)
    ax[4].set(title='e | Label permutation',xlabel='OOF R² (dashed: observed)',ylabel='Count');ax[4].legend()
    for i,k in enumerate(PRIMARY):ax[5].scatter(uq[k]['prediction_sd'],uq[k]['item_RMSE'],s=12,alpha=.48,color=COL[i],label=k)
    ax[5].set(title='f | Split variability vs error',xlabel='OOF prediction SD (log₁₀)',ylabel='Item RMSE (log₁₀)');ax[5].legend()
    for aa in ax:aa.grid(axis='y',alpha=.12);aa.set_axisbelow(True);aa.set_box_aspect(.92)
    intervals=draw_landscape(land,np.asarray(d['grid']),R,sens,a,g);fig.suptitle('4_latent_19h | Overfitting risk and FTIR information landscape'+(' [SYNTHETIC]' if a.self_test else '')+f'\n{len(d["ids"])} polymer Items · frozen 19f/19g models · no property hyperparameter search',fontweight='bold',fontsize=15);fig.savefig(path,dpi=a.dpi);plt.close(fig);return intervals

def main():
    a=parse();root=Path(__file__).resolve().parent;start=time.time();m,mp=imp(a.reference_19a or root/'4_latent_19a_property_learnability_audit.py','stage19h_19a');b,bp=imp(a.reference_19b or root/'4_latent_19b_full_spectrum_conditional_learnability.py','stage19h_19b');g,gp=imp(a.reference_19g or root/'4_latent_19g_kernel_latent_space_interpretation.py','stage19h_19g')
    with threadpool_limits(limits=a.threads):
        folds,d,src=m.load(a,root);X=m.blocks(d);y=np.asarray(d['y']);ids=np.asarray(d['ids'],str);n=len(y);assert len(np.unique(ids))==n and np.isfinite(y).all()
        if not a.self_test and (n!=129 or len(d['X'])!=854 or X['FTIR'].shape[1]!=714 or X['Chain'].shape[1]!=291):raise ValueError('Unexpected cohort')
        hist=[(s,list(folds(d,s,a.outer_folds))) for s in a.seeds];fresh=[(s,list(KFold(a.outer_folds,shuffle=True,random_state=s).split(y))) for s in a.fresh_seeds];cl,lab=structure_splits(m,X,d,a)
        P,rec,ops,T,abl,LC,LT,leave=eval_protocol('Historical',hist,m,b,g,X,d,a,True);R={k:g.spectral_r2(X['FTIR'],v) for k,v in T.items()};audit=check_history(m,d,a,root,src,{'19a':mp,'19b':bp},P,rec,R)
        F,fr,*_=eval_protocol('Fresh',fresh,m,b,g,X,d,a);C,cr,*_=eval_protocol('Cluster',cl,m,b,g,X,d,a)
        idx=np.random.default_rng(19080).integers(0,n,(a.bootstrap,n));S={label:{k:{**summarize(y,v),'absolute_R2_CI95_fixed_OOF':absolute_ci(y,v,idx)} for k,v in pp.items()} for label,pp in [('Historical',P),('Fresh',F),('Cluster',C)]};sens={}
        for name in WINDOWS:
            contrast={k:paired(y,P[k],abl[k+'/'+name],idx) for k in ('Model A','Model B')};both=all(v['CI95'][0]>0 for v in contrast.values());positive=all(v['delta_R2']>0 for v in contrast.values());sens[name]={'status':'both_positive_CI' if both else 'positive_loss' if positive else 'none','contrasts':contrast}
        perm=permutations(y,ops,len(hist),a.permutations,P);L={k:{} for k in PRIMARY};uq={};ex={}
        for k in PRIMARY:
            for f in FRACTIONS:
                v=LC[k,f];assert np.isfinite(v).all();z=LT[k,f];s=1-np.mean((v-y)**2,axis=2)/np.var(y);L[k][str(f)]={'OOF_R2':float(s.mean()),'OOF_R2_by_seed_repeat':s,'mean_train_R2':float(np.mean([r['R2'] for r in z if r['R2'] is not None])),'mean_train_RMSE':float(np.mean([r['RMSE'] for r in z])),'mean_n_train':float(np.mean([r['n_train'] for r in z])),'train_fold_records':z}
            sd=P[k].std(0,ddof=1) if len(P[k])>1 else np.zeros(n);err=np.sqrt(np.mean((P[k]-y)**2,0));uq[k]={'prediction_sd':sd,'item_RMSE':err,'spearman_sd_error':float(spearmanr(sd,err).statistic),'median_sd':float(np.median(sd))}
            keep=ids!='193';assert np.isfinite(leave[k][:,keep]).all();ex[k]={'metric_only':summarize(y[keep],P[k][:,keep]),'refit_without_193':summarize(y[keep],leave[k][:,keep]),'item_present':bool((~keep).any())}
    out=Path(a.out_dir) if a.out_dir else root/('4_latent_19h_synthetic_outputs' if a.self_test else '4_latent_19h_outputs');out.mkdir(parents=True,exist_ok=True);png=out/(NAME+'.png');js=out/(NAME+'.json');intervals=plot(d,a,g,S,rec,L,perm,R,sens,uq,png)
    report={'experiment':NAME,'target':a.target,'parameters':vars(a),'source':d['source'],'reference_18c_17e':src,'reference_scripts':{k:{'path':str(p),'sha256':m.sha(p)} for k,p in [('19a',mp),('19b',bp),('19g',gp)]},'historical_audit':audit,'cohort':{'Item':ids,'actual_log10':y,'n_spectra':len(d['X'])},'frozen_models':MODELS,'summary':S,'fold_metrics':{'Historical':rec,'Fresh':fr,'Cluster':cr},'structure_cluster_labels':lab,'learning_curves':L,'permutation':perm,'split_variability':uq,'exclude_193':ex,'FTIR_grid':d['grid'],'spectral_recovery':{k:{'R2_wavenumber':v,'mean_R2':float(np.nanmean(v)),'intervals':g.runs(d['grid'],v,a.recovery_threshold),'window_R2':{name:float(np.nanmean(v[(d['grid']>=lo)&(d['grid']<=hi)])) for name,(lo,hi) in WINDOWS.items()}} for k,v in R.items()},'landscape_intervals':intervals,'CO2_sensitivity':sens,'OOF_predictions':{'Historical':P,'Fresh':F,'Cluster':C},'elapsed_seconds':time.time()-start,'caveats':['A/B and N5-drop are post-selected on historical data; fresh folds and structure-cluster tests are internal only, not independent validation.','Cluster groups are defined on whole-cohort unlabeled RDKit/Polymer inputs only; predictor transforms fitted on training fold. Clusters are not experimentally assigned chemical families.','N5-drop retains full Chain mask and original gamma and scale, exactly as 19g.','Learning curves use nested random subsets of each outer training set; dashed train fold mean R2 is not directly comparable to pooled OOF R2.','Permutation tests fixed kernels/models, not the full adaptive search history; p values descriptive.','Fixed-OOF bootstrap does not capture retraining/selection uncertainty. Split SD is not calibrated predictive uncertainty.','Recovery uses 19g direct raw 714D target, numeric-only views, trace-normalized KRR alpha=.1; RDKit full numeric, Polymer fold PCA24 then standardization, Chain full N3+N5 RBF. No masks in displayed views. Mask controls in JSON. Not numerically identical to 18c PCA-target protocol.','CO2 sensitivity row shows frozen A/B conditional deletion loss with both CIs positive or both point estimates positive; threshold is NOT spectral recovery R2. No multiplicity correction; overlapping windows/feature groups not additive.','Full FTIR row is availability, not a self-reconstruction score. No causal claims.']}
    data=json.dumps(g.clean(report),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode();assert len(data)+png.stat().st_size<10_000_000,'Combined PNG + JSON exceeds 10 MB';js.write_bytes(data)
    print('[19h]',audit,flush=True)
    for k in PRIMARY:print(k, {p:round(S[p][k]['mean_R2'],5) for p in S},flush=True)
    print(f'[19h] saved {png} + {js} | {(len(data)+png.stat().st_size)/1e6:.3f} MB',flush=True)
    if a.self_test:print('[19h] SELF-TEST PASSED (synthetic only)',flush=True)
if __name__=='__main__':main()
